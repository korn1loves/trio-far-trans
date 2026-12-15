"""Prepare and run the paired Dev100 constrained-ranker experiment."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import zipfile

from dev_model_e_artem import data
from dev_position_f_artem import bundle as f_bundle, design, environment, evaluate, runtime
from final_ranker_artem import checkpoints as cp, runtime as shared
from ranker_artem import adapter as frozen, ranker
from .backend import ConstrainedGenerator
from .constraint import POLICY, require

F_SHA256 = 'ebdc273fccb9c8cc7502e3b0276ecc1328e511bc6f9cfa889b807b75d141bae8'
ARMS = {'G_original': 'C_matched', 'H_shuffled': 'F_shuffled'}
CONFIRMATION = 'RUN DEV100 CONSTRAINED G/H'


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def json_lines(blob):
    return [json.loads(line) for line in blob.splitlines()]


def prepare_files(c_archive, f_archive, data_dir):
    require(frozen.sha256_file(f_archive) == F_SHA256, 'Wrong completed experiment F archive')
    files, historical, saved_rows, reference = data.archived_inputs(c_archive)
    inputs, prompts, protocol, _ = data.from_files(files)
    truth = data.development_truth(data_dir, inputs.users, protocol)
    evaluation = data.reference_evaluation(inputs, protocol, truth, historical, saved_rows, reference)
    evaluation_bytes = json_bytes(evaluation)
    result = {f'inputs/{name}': value for name, value in files.items()}
    result['evaluation/development.json'] = evaluation_bytes
    with zipfile.ZipFile(f_archive) as archive:
        require(archive.testzip() is None, 'Experiment F archive CRC failure')
        benchmarks = json.loads(archive.read('comparison/comparison.json'))['arms']
        for baseline in ARMS.values():
            parent = json.loads(archive.read(f'{baseline}/preparation_manifest.json'))
            expected = parent['experiment']
            require(parent['experiment_sha256'] == frozen.canonical_hash(expected), 'Experiment F identity mismatch')
            require(expected['source']['evaluation_sha256'] == data.sha(evaluation_bytes), 'Frozen F evaluation mismatch')
            job = design.make_job(inputs, prompts, reference, expected['source'], baseline)
            require(expected == job.manifest['experiment'], 'Reconstructed F preparation differs')
            requests = archive.read(f'{baseline}/prompts.jsonl')
            require(requests == shared.jsonl_bytes(shared.prompt_records(job)), 'Exact saved F prompt parity failed')
            result[f'reference/{baseline}/preparation_manifest.json'] = json_bytes(parent)
            result[f'reference/{baseline}/prompts.jsonl'] = requests
            result[f'reference/{baseline}/rendered_prompts.jsonl'] = archive.read(f'{baseline}/rendered_prompts.jsonl')

            scores, fallback, records = [], 0, {}
            responses = json_lines(archive.read(f'{baseline}/responses.jsonl'))
            require(len(responses) == len(inputs.users), 'Incomplete saved F responses')
            for request, response in zip(shared.prompt_records(job), responses, strict=True):
                uid = request['user_id']
                require(response['request'] == request, 'Archived response request differs')
                validated = ranker.response_or_fallback(inputs.inputs[uid], response['raw_response'],
                                                        inference_error=response['inference_error'])
                require(all(response[k] == v for k, v in validated.items()), 'Archived validation differs')
                score = frozen.starter.ndcg10(response['ranking'], truth[uid])
                records[uid] = {'ndcg_at_10': score, 'fallback': response['fallback']}
                scores.append({'relevant_count': len(truth[uid]), 'ndcg_at_10': score})
                fallback += response['fallback']
            require(frozen.starter.aggregate(scores) == benchmarks[baseline]['served_including_canonical_fallback']
                    and fallback == benchmarks[baseline]['runtime']['fallback_count'], 'Archived F score differs')
            result[f'reference/{baseline}/scores.json'] = json_bytes(records)
    return result


def load_jobs(root):
    root = Path(root)
    inputs, prompts, _, reference = data.load_inputs(root / 'inputs')
    manifest = json.loads((root / 'bundle_manifest.json').read_bytes())['sha256']
    gh_sources = {}
    for filename in ('constraint.py', 'backend.py', 'experiment.py'):
        name = f'dev_constrained_gh_sergei/{filename}'
        digest = frozen.sha256_file(root / name)
        require(manifest[name] == digest, f'Constrained source differs from bundle: {filename}')
        require(frozen.sha256_file(Path(__file__).with_name(filename)) == digest,
                f'Loaded constrained source differs from bundle: {filename}')
        gh_sources[name] = digest
    jobs = {}
    for arm, baseline in ARMS.items():
        folder = root / 'reference' / baseline
        saved = json.loads((folder / 'preparation_manifest.json').read_bytes())
        expected = saved['experiment']
        job = design.make_job(inputs, prompts, reference, expected['source'], baseline)
        require(saved['experiment_sha256'] == job.digest and expected == job.manifest['experiment'],
                'Saved F configuration changed')
        require((folder / 'prompts.jsonl').read_bytes() == shared.jsonl_bytes(shared.prompt_records(job)),
                'Saved F prompt bytes changed')
        require(data.sha((root / 'evaluation/development.json').read_bytes()) == expected['source']['evaluation_sha256'],
                'Saved evaluation changed')
        # Stable across restarts. Record new treatment identity for durable attempts.
        specification = {**expected, 'arm': arm, 'parent_experiment_sha256': job.digest,
                         'parent_results_sha256': F_SHA256, 'constraint_policy': POLICY,
                         'constrained_source_sha256': gh_sources}
        job.manifest = {'status': 'PREPARED / G-H NOT RUN', 'created_at_utc': saved['created_at_utc'],
                        'experiment': specification, 'experiment_sha256': frozen.canonical_hash(specification),
                        'model_calls': 0, 'tokenization_performed': False}
        jobs[arm] = job
    return jobs


def check_tokenizer(root, jobs, tokenizer):
    """Use only the pinned tokenizer and compare with the saved C/F rendered inputs."""
    from .constraint import RankingConstraint
    from final_ranker_artem import sampling
    eos = sampling.CALL_OVERRIDES['eos_token_id']
    maxima = {}
    for arm, job in jobs.items():
        archived = json_lines((Path(root) / 'reference' / ARMS[arm] / 'rendered_prompts.jsonl').read_bytes())
        require(len(archived) == len(job.data.users), 'Missing archived rendered prompts')
        max_input, max_output = 0, 0
        for uid, original in zip(job.data.users, archived, strict=True):
            prompt = job.prompts[uid]
            rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                     add_generation_prompt=True, enable_thinking=False)
            length = len(tokenizer.encode(rendered, add_special_tokens=False))
            require(original == {'user_id': uid, 'rendered_prompt': rendered, 'input_tokens': length,
                                 'context_overflow': False}, 'Tokenization or chat prompt differs from C/F')
            grammar = RankingConstraint(tokenizer, job.data.inputs[uid].candidate_ids, eos, 512)
            max_input, max_output = max(max_input, length), max(max_output, grammar.max_tokens)
        maxima[arm] = {'users': len(archived), 'max_input_tokens': max_input, 'max_output_bound': max_output}
    return maxima


def score_pair(root, jobs, runs):
    root = Path(root)
    labels = json.loads((root / 'evaluation/development.json').read_bytes())['truth']
    baselines = {a: json.loads((root / 'reference' / a / 'scores.json').read_bytes()) for a in ARMS.values()}
    measured, summary = {}, {}
    for arm, job in jobs.items():
        state, _, records = runtime.verify_complete(job, runs[arm])
        for record in records.values():
            evidence = record['generation']
            require(evidence['constraint_policy'] == POLICY and
                    (evidence['constraint_applied'] is True or record['inference_error'] is not None),
                    'Missing per-call constrained decoding audit')
            require(not record['fallback'] or record['inference_error'] is not None,
                    'A completed grammar response failed strict validation')
        measured[arm] = {uid: {'ndcg_at_10': frozen.starter.ndcg10(r['ranking'], set(labels[uid])),
                               'fallback': r['fallback']} for uid, r in records.items()}
        metrics = frozen.starter.aggregate([{'relevant_count': len(labels[u]), **r}
                                            for u, r in measured[arm].items()])
        summary[arm] = {'metrics': metrics, 'runtime': state['summary']}
    scores = baselines | measured
    users = next(iter(jobs.values())).data.users
    rows = {uid: {arm: scores[arm][uid] for arm in scores} for uid in users}

    def contrast(weights):
        values = {u: sum(weight * rows[u][arm]['ndcg_at_10'] for arm, weight in weights.items()) for u in users}
        return {'all': evaluate.bootstrap([values[u] for u in users]),
                'nonempty': evaluate.bootstrap([values[u] for u in users if labels[u]])}

    return {'status': 'MEASURED DEV100 G/H', 'arms': summary,
            'contrasts': {'G_minus_C': contrast({'G_original': 1, 'C_matched': -1}),
                          'H_minus_F1': contrast({'H_shuffled': 1, 'F_shuffled': -1}),
                          'H_minus_G': contrast({'H_shuffled': 1, 'G_original': -1}),
                          'constraint_by_order_interaction': contrast(
                              {'H_shuffled': 1, 'G_original': -1, 'F_shuffled': -1, 'C_matched': 1})},
            'per_user': rows}


def run(root, local, persistent, *, confirmation):
    require(confirmation == CONFIRMATION, 'Explicit Dev100 G/H launch required')
    root, local, persistent = map(Path, (root, local, persistent))
    runtime.separate_paths([root, local, persistent])
    jobs = load_jobs(root)
    first = jobs['G_original']
    report = environment.gpu_check(first)
    persistent.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    backend = ConstrainedGenerator(historical_supplied=first.reference['backend_metadata']['effective_generation_config'],
                                   device='cuda', precision='float16', allow_download=False)
    runtime.check_backend(first, backend)
    require(all(p.device.type == 'cuda' and (not p.is_floating_point() or p.dtype == backend.torch.float16)
                for p in backend.model.parameters()), 'Expected CUDA FP16 parameters')
    require(getattr(backend.model.config, 'quantization_config', None) is None, 'Quantization is forbidden')
    report['tokenizer_preflight'] = check_tokenizer(root, jobs, backend.tokenizer)
    cp.atomic_json(persistent / 'gh_environment.json', report)
    runs = {a: local / a for a in jobs}
    for arm, job in jobs.items():
        directory, store = runs[arm], persistent / ('checkpoints_' + arm)
        if not directory.exists():
            if store.exists():
                runtime.restore(store, directory)
            else:
                shared.initialize(job, directory)
        if not (directory / 'preflight.json').exists():
            runtime.preflight(job, directory, backend)
        runtime.execute(job, directory, store, backend, confirmation=runtime.CONFIRMATION)
    comparison = local / 'comparison'
    comparison.mkdir(exist_ok=True)
    result = score_pair(root, jobs, runs)
    cp.atomic_json(comparison / 'comparison.json', result)
    result_zip = persistent / 'Trio_Dev100_GH_RESULTS.zip'
    if result_zip.exists():
        with zipfile.ZipFile(result_zip) as archive:
            require(archive.testzip() is None and json.loads(archive.read('comparison/comparison.json')) == result,
                    'Existing results archive differs from the verified run')
    else:
        with zipfile.ZipFile(result_zip, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(local.rglob('*')):
                if path.is_file():
                    archive.write(path, path.relative_to(local).as_posix())
    return {'results': str(result_zip), 'sha256': frozen.sha256_file(result_zip), 'arms': result['arms']}


def prepare(c_archive, f_archive, data_dir, output):
    output = Path(output)
    require(not output.exists() and output.parent.is_dir(), 'Use a fresh bundle path')
    files = prepare_files(c_archive, f_archive, data_dir)
    source = Path(__file__).resolve().parents[1]
    code_files = set(f_bundle.SOURCES) | {
        f'dev_constrained_gh_sergei/{name}' for name in
        ('__init__.py', 'backend.py', 'constraint.py', 'experiment.py', 'README.md', 'test_constraint.py')
    }
    files.update({name: (source / name).read_bytes() for name in code_files})
    files['bundle_manifest.json'] = json_bytes({'schema_version': 1, 'sha256': {n: data.sha(b) for n, b in files.items()}})
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in sorted(files.items()):
            archive.writestr(name, value)
    with zipfile.ZipFile(output) as archive:
        require(archive.testzip() is None and all(archive.read(n) == value for n, value in files.items()),
                'Created bundle failed verification')
    return {'bundle': str(output), 'sha256': frozen.sha256_file(output), 'bytes': output.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    for flag in ('c-archive', 'f-archive', 'data-dir', 'output'):
        prep.add_argument('--' + flag, type=Path, required=True)
    go = commands.add_parser('run')
    for flag in ('root', 'local', 'persistent'):
        go.add_argument('--' + flag, type=Path, required=True)
    go.add_argument('--confirmation', required=True)
    args = vars(parser.parse_args())
    command = args.pop('command')
    print(json.dumps((prepare if command == 'prepare' else run)(**args), indent=2))


if __name__ == '__main__':
    main()

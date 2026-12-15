"""Prepare/verify a Dev100-only F transfer; never instantiate an ML backend."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile

from ranker_artem import adapter as frozen
from final_ranker_artem import checkpoints as cp, runtime as shared
from dev_model_e_artem import data
from . import design, runtime

CHECKPOINTS = ('859f3cd141c88953331d2920a8f1f70a3c53ef6b', '3f7188d1ae5a23a821c8ffb0017cc09381a9499f')
OWN = ('__init__.py', 'audit.py', 'design.py', 'runtime.py', 'evaluate.py', 'environment.py', 'bundle.py',
       'test_f.py', 'Colab_F.ipynb', 'requirements-colab.txt', 'README.md', 'VALIDATION.md')
DEPENDENCIES = ('ranker_artem/adapter.py', 'ranker_artem/ranker.py', 'ranker_artem/runtime.py', 'starter/starter.py',
                'final_ranker_artem/__init__.py', 'final_ranker_artem/adapter.py', 'final_ranker_artem/validate.py',
                'final_ranker_artem/runtime.py', 'final_ranker_artem/checkpoints.py', 'final_ranker_artem/sampling.py',
                'final_ranker_artem/test_sampling.py', 'final_ranker_artem/transformers_4576_resolver.txt',
                'final_ranker_artem/requirements-colab.txt',
                'dev_model_e_artem/__init__.py', 'dev_model_e_artem/data.py')
SOURCES = tuple('dev_position_f_artem/' + n for n in OWN) + DEPENDENCIES
MEMBERS = {*SOURCES, *(f'inputs/{n}' for n in data.INPUT_FILES), 'evaluation/development.json',
           'prepared/permutations.jsonl', 'evidence/historical_c_failure.json', 'bundle_manifest.json',
           *(f'prepared/{a}/{n}' for a in design.ARMS for n in ('preparation_manifest.json', 'prompts.jsonl'))}


def provenance(evaluation_sha256):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(runtime.ROOT), *args])
    commit = git('rev-parse', 'HEAD').decode().strip()
    for checkpoint in CHECKPOINTS:
        git('merge-base', '--is-ancestor', checkpoint, commit)
    hashes = {}
    for name in SOURCES:
        digest = frozen.sha256_file(runtime.ROOT / name)
        frozen.require(data.sha(git('show', f'{commit}:{name}')) == digest, f'Commit intended F source before packaging: {name}')
        hashes[name] = digest
    return {'implementation_commit': commit, 'audited_checkpoints': list(CHECKPOINTS),
            'source_sha256': hashes, 'evaluation_sha256': evaluation_sha256}


def historical_case(c_archive, inputs):
    frozen.require(frozen.sha256_file(c_archive) == data.ARCHIVE_SHA256, 'Wrong historical C archive')
    with zipfile.ZipFile(c_archive) as archive:
        records = [json.loads(line) for line in archive.read('qwen_run/responses.jsonl').splitlines()]
    record = next(r for r in records if r['fallback'])
    uid = record['request']['user_id']
    canonical = inputs.inputs[uid].candidate_ids
    raw = record['raw_response'] or ''
    return {'scope': 'REAL HISTORICAL JUNE DEV C FAILURE; CONTEXT ONLY; not a new F result',
            'selection_rule': 'first fallback in original archived protocol order', 'archive_sha256': data.ARCHIVE_SHA256,
            'user_id': uid, 'raw_response': record['raw_response'], 'failure_reason': record['failure_reason'],
            'inference_error': record['inference_error'], 'canonical_fallback': record['ranking'],
            'fallback_original_and_presented_positions': list(range(1, 11)),
            'recognized_raw_candidate_positions': [{'ISIN': isin, 'original_position': i, 'presented_position': i}
                                                   for i, isin in enumerate(canonical, 1) if isin in raw],
            'candidate_ids_in_original_order': list(canonical), 'new_matched_results': 'NOT RUN',
            'historical_runtime_context_only': {
                'users': len(records), 'generation_seconds': sum(r['generation'].get('seconds') or 0 for r in records),
                'input_tokens': sum(r['generation'].get('input_tokens') or 0 for r in records),
                'output_tokens': sum(r['generation'].get('output_tokens') or 0 for r in records)}}


def verify_files(files):
    frozen.require(set(files) == MEMBERS, 'Unexpected/missing F bundle members')
    manifest = json.loads(files['bundle_manifest.json'])
    frozen.require(manifest['status'] == 'PREPARED / F NOT RUN'
                   and set(manifest['sha256']) == MEMBERS - {'bundle_manifest.json'}, 'F bundle manifest coverage mismatch')
    for name, value in files.items():
        cp.safe_name(name)
        if name != 'bundle_manifest.json':
            frozen.require(data.sha(value) == manifest['sha256'][name], f'F bundle checksum mismatch: {name}')
    inputs, prompts, protocol, reference = data.from_files({n: files[f'inputs/{n}'] for n in data.INPUT_FILES})
    frozen.require(files['prepared/permutations.jsonl'] == shared.jsonl_bytes(design.permutation_records(inputs)), 'Frozen permutation mismatch')
    evaluation = json.loads(files['evaluation/development.json'])
    truth = evaluation['truth']
    frozen.require(evaluation['users'] == list(inputs.users) and evaluation['protocol_hash'] == data.PROTOCOL_HASH
                   and evaluation['truth_sha256'] == data.TRUTH_HASH
                   and frozen.canonical_hash([[u, sorted(truth[u])] for u in inputs.users]) == data.TRUTH_HASH
                   and sum(bool(truth[u]) for u in inputs.users) == 11, 'Require exact June Dev100 truth only')
    jobs = {}
    for arm in design.ARMS:
        saved = json.loads(files[f'prepared/{arm}/preparation_manifest.json'])
        source = saved['experiment']['source']
        frozen.require(set(source['source_sha256']) == set(SOURCES), 'F source inventory mismatch')
        for name, digest in source['source_sha256'].items():
            frozen.require(data.sha(files[name]) == digest, f'Bundled source mismatch: {name}')
        frozen.require(data.sha(files['evaluation/development.json']) == source['evaluation_sha256'], 'June truth checksum mismatch')
        job = design.make_job(inputs, prompts, reference, source, arm)
        frozen.require(job.manifest['experiment'] == saved['experiment'] and job.digest == saved['experiment_sha256']
                       and files[f'prepared/{arm}/prompts.jsonl'] == shared.jsonl_bytes(shared.prompt_records(job)), 'F arm prompt/design mismatch')
        jobs[arm] = job
    frozen.require(jobs[design.ARMS[0]].manifest['experiment']['source'] == jobs[design.ARMS[1]].manifest['experiment']['source'], 'Unmatched source')
    return {'verified': True, 'status': 'PREPARED / F NOT RUN', 'users': 100, 'nonempty_truth_users': 11,
            'empty_truth_users': 89, 'candidate_count': 50, 'exact_archived_control_prompts': 100,
            'candidate_membership_and_attributes_invariant': True, 'only_candidate_assets_order_changed': True,
            'permutations_sha256': data.sha(files['prepared/permutations.jsonl']),
            'canonical_candidate_sha256': data.CANDIDATE_HASH,
            'arm_experiment_sha256': {a: j.digest for a, j in jobs.items()},
            'source_commit': source['implementation_commit'], 'members': len(files),
            'actual_model_calls': 0, 'permutation_policy': design.POLICY}


def verify(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        frozen.require(len(names) == len(set(names)) and archive.testzip() is None, 'F ZIP duplicates/CRC failure')
        result = verify_files({n: archive.read(n) for n in names})
    return dict(result, zip_sha256=frozen.sha256_file(path), zip_bytes=Path(path).stat().st_size, zip_crc_valid=True)


def build(c_archive, data_dir, output_dir, zip_path, notebook_path, invocation):
    output_dir, zip_path, notebook_path = map(Path, (output_dir, zip_path, notebook_path))
    for path in (output_dir, zip_path, notebook_path):
        frozen.require(path.parent.is_dir() and not path.exists() and not path.resolve().is_relative_to(runtime.ROOT),
                       'Fresh external F outputs required')
    input_files, rankings, saved, reference = data.archived_inputs(c_archive)
    inputs, prompts, protocol, _ = data.from_files(input_files)
    truth = data.development_truth(data_dir, inputs.users, protocol)
    evaluation = data.reference_evaluation(inputs, protocol, truth, rankings, saved, reference)
    evaluation_bytes = (json.dumps(evaluation, ensure_ascii=False, indent=2) + '\n').encode()
    source = provenance(data.sha(evaluation_bytes))
    files = {n: (runtime.ROOT / n).read_bytes() for n in SOURCES}
    files.update({f'inputs/{n}': v for n, v in input_files.items()})
    files['evaluation/development.json'] = evaluation_bytes
    files['prepared/permutations.jsonl'] = shared.jsonl_bytes(design.permutation_records(inputs))
    files['evidence/historical_c_failure.json'] = (json.dumps(historical_case(c_archive, inputs), ensure_ascii=False, indent=2) + '\n').encode()
    for arm in design.ARMS:
        job = design.make_job(inputs, prompts, reference, source, arm)
        job.manifest['invocation_command'] = invocation
        files[f'prepared/{arm}/prompts.jsonl'] = shared.jsonl_bytes(shared.prompt_records(job))
        files[f'prepared/{arm}/preparation_manifest.json'] = (json.dumps(job.manifest, ensure_ascii=False, indent=2) + '\n').encode()
    manifest = {'status': 'PREPARED / F NOT RUN', 'schema_version': 1, 'source_commit': source['implementation_commit'],
                'created_at_utc': shared.utc(), 'invocation_command': invocation,
                'sha256': {n: data.sha(v) for n, v in files.items()}}
    files['bundle_manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    verify_files(files)
    output_dir.mkdir()
    for name, value in files.items():
        path = output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    for arm in design.ARMS:
        runtime.load_job(output_dir, arm)
    with zipfile.ZipFile(zip_path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(output_dir / name, name)
    notebook_path.write_bytes(files['dev_position_f_artem/Colab_F.ipynb'])
    return dict(verify(zip_path), staging_directory=str(output_dir), notebook_path=str(notebook_path),
                notebook_sha256=frozen.sha256_file(notebook_path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build', 'verify'))
    parser.add_argument('--zip-path', type=Path, required=True)
    for name in ('c-archive', 'data-dir', 'output-dir', 'notebook-path'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'verify':
        result = verify(args.zip_path)
    else:
        frozen.require(all(x is not None for x in (args.c_archive, args.data_dir, args.output_dir, args.notebook_path)), 'Provide all F build paths')
        invocation = shlex.join([sys.executable, '-B', '-m', 'dev_position_f_artem.bundle', *(sys.argv[1:] if argv is None else argv)])
        result = build(args.c_archive, args.data_dir, args.output_dir, args.zip_path, args.notebook_path, invocation)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()

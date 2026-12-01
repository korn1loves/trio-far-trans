"""Distinct D jobs using frozen HW2 generation, validation and checkpoint helpers."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time

from ranker_artem import adapter, ranker, runtime as original
from . import ablation, evidence


ORIGINAL_OUTPUTS = ('baseline', 'session2_baseline', 'session2_ranker_artem_ab',
                    'session3_ranker_artem_ab_check', 'session3_ranker_artem_prepared')


def protected_inventory():
    """Existing HW2 code/results, shared instructions and .DS_Store are read-only."""
    files = [adapter.ROOT / name for name in ('.DS_Store', '.gitignore', 'README.md')]
    for folder in ('ranker_artem', 'starter'):
        files += [path for path in (adapter.ROOT / folder).rglob('*')
                  if path.is_file() and '__pycache__' not in path.parts
                  and (not path.is_relative_to(adapter.OUTPUT_ROOT)
                       or path.relative_to(adapter.OUTPUT_ROOT).parts[0] in ORIGINAL_OUTPUTS)]
    return {path.relative_to(adapter.ROOT).as_posix(): adapter.sha256_file(path)
            for path in sorted(set(files)) if path.is_file()}


def assert_protected(inventory):
    for name, digest in inventory.items():
        adapter.require(adapter.sha256_file(adapter.ROOT / name) == digest,
                        f'Protected HW2 file changed: {name}')


def fresh_output(output_dir, resume=False):
    path, root = Path(output_dir).resolve(), adapter.OUTPUT_ROOT.resolve()
    adapter.require(root.is_dir() and path != root and path.is_relative_to(root),
                    'Output must be a child of existing ignored starter/outputs/')
    adapter.require(not any(path.is_relative_to(root / name) for name in ORIGINAL_OUTPUTS),
                    'Original HW2 output directories and their children are protected')
    for parent in path.parents:
        if parent == root:
            break
        adapter.require(not (parent / 'run_state.json').exists()
                        and not (parent / 'experiment_manifest.json').exists(),
                        'Do not nest a new output directory inside an existing experiment')
    adapter.require(path.is_dir() if resume else not path.exists(),
                    'Resume requires an existing D run; new runs require a fresh directory')
    if resume:
        state_path = path / 'run_state.json'
        adapter.require(state_path.is_file(), 'Resume needs a D run state')
        adapter.require(original.read_json(state_path)['experiment'].get('method') == ablation.METHOD_D,
                        'Cannot resume original C or classical outputs as D')
    return path


def job_specification(bundle, reference, prompts, test_only):
    job = original.job_specification(bundle, prompts, 'cuda', 'float16', test_only)
    job['original_ranker_code_sha256'] = job.pop('code_sha256')
    sources = sorted(Path(__file__).parent.glob('*.py')) + [Path(__file__).parent / 'README.md']
    job.update(schema_version=2, method=ablation.METHOD_D, ablation=ablation.VARIANT,
               base_hw2_commit=evidence.HW2_COMMIT,
               reference_c_experiment_sha256=reference.state['experiment_sha256'],
               reference_c_archive_sha256=reference.report['archive_sha256'],
               reference_c_backend_metadata=reference.state['backend_metadata'],
               non_name_features_sha256=ablation.non_name_features_hash(bundle.users, bundle.inputs),
               truth_sha256=ablation.truth_hash(bundle),
               code_sha256={path.name: adapter.sha256_file(path) for path in sources})
    return job


def initialize(bundle, reference, output_dir, job, prompts, integrity, resume):
    state = original.initialize_run(bundle, output_dir, job, prompts, resume)
    if not resume:
        original.atomic_json(output_dir / 'reference_c_verification.json', reference.report)
        original.atomic_json(output_dir / 'ablation_integrity.json', integrity)
        original.atomic_json(output_dir / 'protected_hw2_files.json', protected_inventory())
        with (output_dir / 'masked_candidates.jsonl').open('w', encoding='utf-8') as stream:
            for uid in bundle.users:
                stream.write(json.dumps(adapter.candidate_record(uid, ablation.masked_input(bundle.inputs[uid])),
                                        ensure_ascii=False) + '\n')
        for name in ('reference_c_verification.json', 'ablation_integrity.json',
                     'protected_hw2_files.json', 'masked_candidates.jsonl'):
            state['prepared_artifact_sha256'][name] = adapter.sha256_file(output_dir / name)
        original.atomic_json(output_dir / 'run_state.json', state)
    assert_protected(original.read_json(output_dir / 'protected_hw2_files.json'))
    return state


def verify_inventory(output_dir):
    path = output_dir / 'artifact_inventory.json'
    adapter.require(path.is_file(), 'Missing completed artifact inventory')
    adapter.require((output_dir / 'artifact_inventory.sha256').read_text().strip() == adapter.sha256_file(path),
                    'Artifact inventory checksum mismatch')
    saved = original.read_json(path)['sha256']
    adapter.require(set(saved) == set(finalized_inventory(output_dir)), 'Completed artifact inventory coverage mismatch')
    for name, digest in saved.items():
        adapter.require(adapter.sha256_file(output_dir / name) == digest, f'Completed artifact changed: {name}')


def finalized_inventory(output_dir):
    return {path.relative_to(output_dir).as_posix(): adapter.sha256_file(path)
            for path in sorted(output_dir.rglob('*')) if path.is_file()
            and path.name not in ('run.lock', 'artifact_inventory.json', 'artifact_inventory.sha256')
            and not path.name.endswith('.tmp')}


def write_inventory(output_dir):
    files = finalized_inventory(output_dir)
    original.atomic_json(output_dir / 'artifact_inventory.json',
                         {'scope': 'all finalized files except lock, temporary files and this inventory/sidecar',
                          'sha256': files})
    # The inventory is external to the experiment manifest to avoid self-hashing.
    temporary = output_dir / 'artifact_inventory.sha256.tmp'
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(adapter.sha256_file(output_dir / 'artifact_inventory.json') + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output_dir / 'artifact_inventory.sha256')


def preflight_versions(expected):
    """Inference-only preflight; no tokenizer/model is needed to check packages."""
    adapter.require(platform.python_version() == expected['hardware']['python'], 'C/D Python version mismatch')
    versions = {'torch': expected['torch_version'], 'transformers': expected['transformers_version'],
                **expected['optional_dependency_versions']}
    for name, version in versions.items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        adapter.require(installed == version, f'C/D dependency mismatch: {name}: {installed} != {version}')


def finalize(bundle, output_dir, state, records, predictions, per_user, metrics, test_only):
    status = 'TEST ONLY' if test_only else 'MEASURED'
    rows = []
    adapter.require([record['request']['user_id'] for record in records] == bundle.users,
                    'Final response user order/coverage mismatch')
    for uid, record in zip(bundle.users, records):
        ranking = adapter.starter.validate_ranking(record['ranking'], bundle.inputs[uid].candidate_ids)
        predictions[uid][ablation.METHOD_D] = ranking
        relevant = bundle.truth.get(uid, set()) & set(bundle.protocol['eligible_assets'])
        rows.append({'user_id': uid, 'method': ablation.METHOD_D, 'relevant_count': len(relevant),
                     'ndcg_at_10': adapter.starter.ndcg10(ranking, relevant)})
    metrics[ablation.METHOD_D] = adapter.starter.aggregate(rows)
    per_user += rows
    ranker.verify_saved_results(bundle, predictions, per_user, metrics)
    with (output_dir / 'responses.jsonl').open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    ranker.write_csv(output_dir / 'predictions.csv', ['method', 'user_id', 'rank', 'ISIN'],
                     ({'method': method, 'user_id': uid, 'rank': rank, 'ISIN': isin}
                      for uid in bundle.users for method, ranking in predictions[uid].items()
                      for rank, isin in enumerate(ranking, 1)))
    ranker.write_csv(output_dir / 'per_user.csv', ['user_id', 'method', 'relevant_count', 'ndcg_at_10'], per_user)
    result = {'status': status, 'protocol_hash': bundle.protocol['protocol_hash'],
              'experiment_sha256': state['experiment_sha256'], 'methods': metrics,
              'method_status': {method: status for method in metrics},
              'custom_failures': [{'user_id': record['request']['user_id'], 'error': record['failure_reason']}
                                  for record in records if record['fallback']],
              'excluded_rows': bundle.excluded_rows,
              'note': ('TEST ONLY: injected generator; no measured D result.' if test_only else
                       'Name-masked Qwen plus unchanged canonical latest-buy fallback; development results.')}
    original.atomic_json(output_dir / 'metrics.json', result)
    state.update(status='TEST ONLY' if test_only else 'COMPLETE', llm_status=status,
                 completed_users=len(records), last_error=None, metrics=metrics,
                 fallback_count=sum(record['fallback'] for record in records),
                 invalid_response_count=sum(record['fallback'] and record['inference_error'] is None for record in records),
                 inference_error_count=sum(record['inference_error'] is not None for record in records),
                 actual_model_calls=0 if test_only else sum(record['generation'].get('model_generate_called', False) for record in records),
                 input_tokens=sum(record['generation'].get('input_tokens') or 0 for record in records),
                 output_tokens=sum(record['generation'].get('output_tokens') or 0 for record in records),
                 token_count_missing_users=sum(record['generation'].get('input_tokens') is None or
                                               record['generation'].get('output_tokens') is None for record in records),
                 summed_generation_seconds=sum(record['generation'].get('seconds') or 0 for record in records),
                 timing_scope='original per-response generation times; cached replay is not new inference',
                 output_sha256={name: adapter.sha256_file(output_dir / name) for name in
                                ('responses.jsonl', 'predictions.csv', 'per_user.csv', 'metrics.json')})
    assert_protected(original.read_json(output_dir / 'protected_hw2_files.json'))
    original.atomic_json(output_dir / 'run_state.json', state)
    original.atomic_json(output_dir / 'experiment_manifest.json', state)
    write_inventory(output_dir)
    return result


def run(bundle, reference, output_dir, *, prepare_only=False, resume=False, generator=None,
        allow_download=False):
    """An injected generator always binds a separate TEST ONLY experiment identity."""
    output_dir = fresh_output(output_dir, resume)
    test_only = generator is not None
    if not test_only:
        adapter.require(reference.report['verified'] and reference.state['experiment_sha256'] == evidence.C_EXPERIMENT_SHA256,
                        'Real D requires verified completed C evidence')
    started = time.perf_counter()
    integrity = ablation.assert_cohort(bundle, reference)
    prompts = {uid: ablation.build_prompt(bundle.inputs[uid]) for uid in bundle.users}
    predictions, per_user, metrics = ranker.evaluate(bundle.users, bundle.inputs, bundle.baselines,
                                                    bundle.truth, bundle.protocol['eligible_assets'])
    ranker.verify_saved_results(bundle, predictions, per_user, metrics)
    job = job_specification(bundle, reference, prompts, test_only)
    if not resume:
        output_dir.mkdir(parents=True, exist_ok=False)
    with original.exclusive_run(output_dir):
        state = initialize(bundle, reference, output_dir, job, prompts, integrity, resume)
        if prepare_only:
            adapter.require(state['status'] == 'PREPARED', 'Cannot relabel an inference run as PREPARED')
            state.setdefault('preparation_seconds', time.perf_counter() - started)
            original.atomic_json(output_dir / 'run_state.json', state)
            return state
        if state['backend_metadata'] is not None:
            adapter.require(adapter.canonical_hash(state['backend_metadata']) == state['backend_metadata_sha256'],
                            'Backend metadata checksum mismatch')
            if not test_only:
                evidence.verify_backend(state['backend_metadata'], reference.state['backend_metadata'])
        records = {}
        for uid in bundle.users:
            request = original.request_descriptor(uid, bundle.inputs[uid], prompts[uid], state['experiment_sha256'])
            record = original.cached_record(output_dir, request, bundle.inputs[uid], state['backend_metadata_sha256'])
            if record is not None:
                adapter.require(record['status'] == ('TEST ONLY' if test_only else 'MODEL RESPONSE'), 'Cached status mismatch')
                if record['inference_error'] is None:
                    original.validate_generation(record['generation'], test_only)
                    adapter.require(record['raw_response'] == record['generation']['text']
                                    and request['prompt'] in record['generation']['rendered_prompt'], 'Cached generation mismatch')
                records[uid] = record
        pending = [uid for uid in bundle.users if uid not in records]
        if state['status'] in ('COMPLETE', 'TEST ONLY'):
            adapter.require(not pending, 'Completed run missing durable responses')
            verify_inventory(output_dir)
            return original.read_json(output_dir / 'metrics.json')
        state.update(status='INCOMPLETE', llm_status='TEST ONLY' if test_only else 'INCOMPLETE',
                     completed_users=len(records), metrics=None)
        original.atomic_json(output_dir / 'run_state.json', state)
        inference_started = time.perf_counter()
        try:
            if pending:
                if generator is None:
                    preflight_versions(reference.state['backend_metadata'])
                    generator = original.LocalGenerator(device='cuda', precision='float16', allow_download=allow_download)
                metadata = copy.deepcopy(generator.metadata)
                differences = {} if test_only else evidence.verify_backend(metadata, reference.state['backend_metadata'])
                if state['backend_metadata'] is not None:
                    adapter.require(state['backend_metadata'] == metadata, 'Resume backend/hardware/dependency mismatch')
                metadata_hash = adapter.canonical_hash(metadata)
                state.update(backend_metadata=metadata, backend_metadata_sha256=metadata_hash,
                             host_differences_from_c=differences)
                original.atomic_json(output_dir / 'run_state.json', state)
                if differences:
                    print('Recorded host differences from C:', json.dumps(differences, sort_keys=True))
                with (output_dir / 'invocations.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'status': 'TEST ONLY' if test_only else 'INFERENCE',
                                             'resumed_users': len(records), 'pending_users': len(pending),
                                             'model_load_seconds': getattr(generator, 'load_seconds', None),
                                             'allow_download_requested': allow_download,
                                             'backend_metadata_sha256': metadata_hash}) + '\n')
                for uid in pending:
                    request = original.request_descriptor(uid, bundle.inputs[uid], prompts[uid], state['experiment_sha256'])
                    record = original.completed_record(request, bundle.inputs[uid], generator, metadata_hash, test_only)
                    original.atomic_json(original.cache_path(output_dir, uid),
                                         {'record': record, 'record_sha256': adapter.canonical_hash(record)})
                    records[uid] = record
                    state['completed_users'] = len(records)
                    original.atomic_json(output_dir / 'run_state.json', state)
            with (output_dir / 'invocations.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'status': 'TEST ONLY' if test_only else 'INFERENCE',
                                         'event': 'recommendation_loop_finished',
                                         'seconds': time.perf_counter() - inference_started,
                                         'scope': 'this invocation: model startup, tokenization, generation, validation and checkpoints; excludes preparation/final output writing'}) + '\n')
            return finalize(bundle, output_dir, state, [records[uid] for uid in bundle.users],
                            predictions, per_user, metrics, test_only)
        except BaseException as error:
            state.update(status='INCOMPLETE', completed_users=len(records), metrics=None,
                         last_error=f'{type(error).__name__}: {error}')
            original.atomic_json(output_dir / 'run_state.json', state)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('verify-c', 'prepare', 'infer'))
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--baseline-dir', type=Path, default=adapter.DEFAULT_BASELINE)
    parser.add_argument('--c-archive', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', choices=('cuda',), default='cuda')
    parser.add_argument('--precision', choices=('float16',), default='float16')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--allow-download', action='store_true', help='Later infer only: explicitly permit pinned model download')
    args = parser.parse_args(argv)
    if args.command != 'infer' and args.allow_download:
        parser.error('--allow-download is only valid for infer')
    if args.command == 'verify-c' and (args.output_dir is not None or args.resume):
        parser.error('verify-c is read-only and has no output/resume directory')
    if args.command != 'verify-c' and args.output_dir is None:
        parser.error('--output-dir is required for prepare/infer')
    if args.command != 'verify-c':
        fresh_output(args.output_dir, args.resume)
    bundle = adapter.load_experiment(args.data_dir, args.baseline_dir)
    reference = evidence.load_c(bundle, args.c_archive)
    if args.command == 'verify-c':
        print(json.dumps({key: value for key, value in reference.report.items() if key != 'member_sha256'}, indent=2))
        return reference.report
    state = run(bundle, reference, args.output_dir, prepare_only=args.command == 'prepare',
                resume=args.resume, allow_download=args.allow_download)
    if args.command == 'prepare':
        print(f'PREPARED: {len(bundle.users)} D prompts; Qwen D NOT RUN; no tokenizer/model loaded')
    else:
        adapter.starter.print_summary(state)
    print('experiment_sha256', state['experiment_sha256'])
    return state


if __name__ == '__main__':
    main()

"""Read-only ZIP/directory evidence verification. No extraction or ML imports."""
from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

from ranker_artem import adapter, ranker, runtime as original
from . import ablation


C_EXPERIMENT_SHA256 = '4055c9e2176b4472fe3defc1aca4df7d58dbc33463f92b2c8acfb42dbe5cfb42'
HW2_COMMIT = 'd8f25b5df1680de53f61dc0e06e7b9cf2b00e990'


@contextmanager
def read_members(source):
    """Return bytes and SHA256 for every member; never extract an archive."""
    source = Path(source)
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            adapter.require(len(names) == len(set(names)), 'Duplicate ZIP member')
            adapter.require(archive.testzip() is None, 'ZIP CRC failure')
            members = {name: archive.read(name) for name in names if not name.endswith('/')}
        yield members, adapter.sha256_file(source)
    else:
        adapter.require(source.is_dir(), f'Evidence not found: {source}')
        members = {path.relative_to(source).as_posix(): path.read_bytes()
                   for path in source.rglob('*') if path.is_file()}
        yield members, None


def json_bytes(value):
    return json.loads(value.decode('utf-8'))


def json_lines(value):
    return [json.loads(line) for line in value.decode('utf-8').splitlines() if line.strip()]


def csv_rows(value):
    return list(csv.DictReader(io.StringIO(value.decode('utf-8-sig'), newline='')))


@dataclass
class VerifiedRun:
    state: dict
    users: list
    prompts: dict
    candidates: dict
    records: dict
    metrics: dict
    report: dict


def verify_backend(metadata, expected):
    """Full effective decoding config and software/GPU identity must match C.

    Host kernel/CPU count are reported differences, not model-setting changes.
    Within one D run, resumption still requires the entire metadata to match.
    """
    keys = ('backend', 'model', 'model_revision', 'resolved_model_revision', 'tokenizer_revision',
            'tokenizer_class', 'chat_template_sha256', 'torch_version', 'transformers_version',
            'optional_dependency_versions', 'precision', 'seed', 'enable_thinking', 'batch_size',
            'context_limit', 'effective_generation_config', 'eval_mode', 'inference_mode',
            'cudnn_deterministic', 'deterministic_algorithms_enforced')
    for key in keys:
        adapter.require(metadata.get(key) == expected.get(key), f'C/D backend mismatch: {key}')
    for key in ('python', 'device', 'gpu_name', 'gpu_total_memory_bytes', 'cuda_version', 'compute_capability'):
        adapter.require(metadata['hardware'].get(key) == expected['hardware'].get(key),
                        f'C/D hardware mismatch: {key}')
    return {key: {'C': expected['hardware'].get(key), 'D': metadata['hardware'].get(key)}
            for key in sorted(set(metadata['hardware']) | set(expected['hardware']))
            if metadata['hardware'].get(key) != expected['hardware'].get(key)}


def verify_run(bundle, source, *, method=ranker.METHOD_C, test_only=False):
    """Recompute every ranking/metric; verify hashes, caches, request and user order."""
    with read_members(source) as (members, archive_hash):
        matches = [name for name in members if name == 'experiment_manifest.json'
                   or name.endswith('/experiment_manifest.json')]
        adapter.require(len(matches) == 1, 'Require exactly one completed experiment manifest')
        prefix = matches[0][:-len('experiment_manifest.json')]

        def raw(name):
            adapter.require(not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts,
                            'Unsafe artifact name')
            return members[prefix + name]

        def data(name):
            return json_bytes(raw(name))

        state = data('experiment_manifest.json')
        adapter.require(state == data('run_state.json'), 'Manifest/state mismatch')
        expected_status = 'TEST ONLY' if test_only else 'COMPLETE'
        adapter.require(state['status'] == expected_status
                        and state['llm_status'] == ('TEST ONLY' if test_only else 'MEASURED'),
                        'Evidence is not a completed measured run (or explicitly TEST ONLY)')
        job, digest = state['experiment'], state['experiment_sha256']
        adapter.require(adapter.canonical_hash(job) == digest, 'Experiment hash mismatch')
        adapter.require(job['execution_kind'] == ('TEST ONLY' if test_only else 'REAL MODEL'),
                        'Execution kind mismatch')
        for name, value in {**state['prepared_artifact_sha256'], **state['output_sha256']}.items():
            adapter.require(hashlib.sha256(raw(name)).hexdigest() == value, f'Artifact checksum: {name}')
        if method == ablation.METHOD_D:
            inventory_raw = raw('artifact_inventory.json')
            adapter.require(raw('artifact_inventory.sha256').decode().strip() == hashlib.sha256(inventory_raw).hexdigest(),
                            'Artifact inventory checksum mismatch')
            inventory = json_bytes(inventory_raw)['sha256']
            finalized_names = {name[len(prefix):] for name in members if name.startswith(prefix)
                               and name[len(prefix):] not in ('run.lock', 'artifact_inventory.json', 'artifact_inventory.sha256')
                               and not name.endswith('.tmp')}
            adapter.require(set(inventory) == finalized_names, 'Final artifact inventory coverage mismatch')
            for name, value in inventory.items():
                adapter.require(hashlib.sha256(raw(name)).hexdigest() == value, f'Inventory checksum: {name}')
        protocol = data('protocol.json')
        adapter.require(protocol == bundle.protocol == state['baseline_protocol'], 'Protocol/universe mismatch')
        adapter.require(raw('protocol.json') == (bundle.baseline_dir / 'protocol.json').read_bytes(),
                        'Protocol bytes mismatch')
        adapter.require(job['protocol_hash'] == bundle.protocol['protocol_hash']
                        and job['canonical_ordered_candidate_sha256'] == adapter.candidate_list_hash(bundle.users, bundle.inputs)
                        and job['candidate_policy'] == adapter.CANDIDATE_POLICY and job['candidate_count'] == 50,
                        'Protocol/candidate hash mismatch')
        adapter.require(job['baseline_artifact_sha256'] == bundle.baseline_artifact_sha256,
                        'Baseline artifact provenance mismatch')
        adapter.require(job['starter_py_sha256'] == adapter.sha256_file(adapter.STARTER_PATH),
                        'Starter source changed')
        source_root = adapter.ROOT / ('ranker_artem' if method == ranker.METHOD_C else 'session3_ranker_artem')
        for name, value in job['code_sha256'].items():
            adapter.require(adapter.sha256_file(source_root / name) == value, f'Source changed: {name}')
        if method == ablation.METHOD_D:
            for name, value in job['original_ranker_code_sha256'].items():
                adapter.require(adapter.sha256_file(adapter.ROOT / 'ranker_artem' / name) == value,
                                f'Original HW2 source changed: {name}')
            adapter.require(job['method'] == method and job['ablation'] == ablation.VARIANT,
                            'D method identity mismatch')
            adapter.require(job['truth_sha256'] == ablation.truth_hash(bundle)
                            and job['non_name_features_sha256'] == ablation.non_name_features_hash(bundle.users, bundle.inputs),
                            'D labels/features mismatch')
            adapter.require(json_lines(raw('masked_candidates.jsonl')) == [
                adapter.candidate_record(uid, ablation.masked_input(bundle.inputs[uid])) for uid in bundle.users],
                'Masked candidate record mismatch')
            reference_report = data('reference_c_verification.json')
            adapter.require(reference_report['verified']
                            and reference_report['experiment_sha256'] == job['reference_c_experiment_sha256']
                            and reference_report['archive_sha256'] == job['reference_c_archive_sha256']
                            and reference_report['truth_sha256'] == job['truth_sha256'],
                            'D reference verification mismatch')
        requests = json_lines(raw('prompts.jsonl'))
        candidates = json_lines(raw('canonical_candidates.jsonl'))
        records = json_lines(raw('responses.jsonl'))
        for rows, key in ((requests, lambda row: row['user_id']),
                          (candidates, lambda row: row['user_id']),
                          (records, lambda row: row['request']['user_id'])):
            adapter.require([key(row) for row in rows] == bundle.users, 'User coverage/order mismatch')
        adapter.require(candidates == [adapter.candidate_record(uid, bundle.inputs[uid]) for uid in bundle.users],
                        'Historical candidate records mismatch')
        metadata = state['backend_metadata']
        metadata_hash = adapter.canonical_hash(metadata)
        adapter.require(metadata_hash == state['backend_metadata_sha256'], 'Backend checksum mismatch')
        adapter.require(job['model'] == original.MODEL_ID and job['model_revision'] == original.REVISION
                        and job['tokenizer_revision'] == original.REVISION and job['generation'] == original.GENERATION
                        and job['seed'] == 42 and not job['enable_thinking'] and job['batch_size'] == 1
                        and job['total_token_budget'] == 8192 and job['device_requested'] == 'cuda'
                        and job['precision_requested'] == 'float16', 'Inference specification mismatch')
        if not test_only:
            adapter.require(metadata['model'] == original.MODEL_ID and metadata['model_revision'] == original.REVISION
                            and metadata['resolved_model_revision'] == original.REVISION
                            and metadata['tokenizer_revision'] == original.REVISION
                            and metadata['precision'] == 'float16' and metadata['hardware']['gpu_name'] == 'Tesla T4'
                            and metadata['hardware']['device'] == 'cuda' and metadata['seed'] == 42
                            and metadata['transformers_version'] == '4.57.6'
                            and metadata['torch_version'] == '2.14.1+cu130'
                            and metadata['batch_size'] == 1 and not metadata['enable_thinking']
                            and metadata['context_limit'] == 8192, 'Measured C/D environment mismatch')
            for key, value in original.GENERATION.items():
                adapter.require(metadata['effective_generation_config'][key] == value, f'Decoding mismatch: {key}')
        predictions, per_user, metrics = ranker.evaluate(bundle.users, bundle.inputs, bundle.baselines,
                                                        bundle.truth, bundle.protocol['eligible_assets'])
        ranker.verify_saved_results(bundle, predictions, per_user, metrics)
        prompt_fn = ranker.build_prompt if method == ranker.METHOD_C else ablation.build_prompt
        scores = []
        for uid, request, record in zip(bundle.users, requests, records):
            item = bundle.inputs[uid]
            expected_request = original.request_descriptor(uid, item, prompt_fn(item), digest)
            adapter.require(request == expected_request == record['request'], 'Prompt/request mismatch')
            adapter.require(record['backend_metadata_sha256'] == metadata_hash, 'Response backend mismatch')
            adapter.require(record['status'] == ('TEST ONLY' if test_only else 'MODEL RESPONSE'), 'Response status mismatch')
            cached = data('responses/' + adapter.canonical_hash(uid) + '.json')
            adapter.require(cached['record'] == record and cached['record_sha256'] == adapter.canonical_hash(record),
                            'Durable response checksum/content mismatch')
            expected = ranker.response_or_fallback(item, record['raw_response'], inference_error=record['inference_error'])
            adapter.require(all(record[key] == value for key, value in expected.items()), 'Validation/fallback mismatch')
            if record['inference_error'] is None:
                original.validate_generation(record['generation'], test_only)
                adapter.require(record['raw_response'] == record['generation']['text'], 'Raw response mismatch')
                adapter.require(request['prompt'] in record['generation']['rendered_prompt'], 'Rendered prompt mismatch')
            predictions[uid][method] = record['ranking']
            truth = bundle.truth.get(uid, set()) & set(bundle.protocol['eligible_assets'])
            scores.append({'user_id': uid, 'method': method, 'relevant_count': len(truth),
                           'ndcg_at_10': adapter.starter.ndcg10(record['ranking'], truth)})
        adapter.require(job['prompt_sha256_in_user_order'] == [row['prompt_sha256'] for row in requests],
                        'Ordered prompt hashes mismatch')
        metrics[method] = adapter.starter.aggregate(scores)
        result = data('metrics.json')
        adapter.require(result['status'] == ('TEST ONLY' if test_only else 'MEASURED')
                        and result['methods'] == state['metrics'] == metrics
                        and result['protocol_hash'] == protocol['protocol_hash']
                        and result['experiment_sha256'] == digest, 'Full-precision metric mismatch')
        adapter.require(result['method_status'] == {name: result['status'] for name in metrics},
                        'Method statuses mismatch')
        saved_predictions = csv_rows(raw('predictions.csv'))
        expected_predictions = [{'method': name, 'user_id': uid, 'rank': str(position), 'ISIN': isin}
                                for uid in bundle.users for name, ranking in predictions[uid].items()
                                for position, isin in enumerate(ranking, 1)]
        adapter.require(saved_predictions == expected_predictions, 'Saved predictions mismatch')
        expected_scores = {(row['user_id'], row['method']): row for row in per_user + scores}
        saved_scores = csv_rows(raw('per_user.csv'))
        adapter.require(len(saved_scores) == len(expected_scores), 'Per-user score coverage mismatch')
        seen = set()
        for row in saved_scores:
            key = row['user_id'], row['method']
            adapter.require(key not in seen and key in expected_scores, 'Duplicate/unknown per-user score')
            seen.add(key)
            expected = expected_scores[key]
            adapter.require(int(row['relevant_count']) == expected['relevant_count']
                            and float(row['ndcg_at_10']) == expected['ndcg_at_10'], 'Per-user metric mismatch')
        failures = [{'user_id': uid, 'error': record['failure_reason']}
                    for uid, record in zip(bundle.users, records) if record['fallback']]
        adapter.require(result['custom_failures'] == failures, 'Failure log mismatch')
        totals = {'completed_users': len(records), 'fallback_count': sum(r['fallback'] for r in records),
                  'invalid_response_count': sum(r['fallback'] and r['inference_error'] is None for r in records),
                  'inference_error_count': sum(r['inference_error'] is not None for r in records),
                  'actual_model_calls': 0 if test_only else sum(r['generation'].get('model_generate_called', False) for r in records),
                  'input_tokens': sum(r['generation'].get('input_tokens') or 0 for r in records),
                  'output_tokens': sum(r['generation'].get('output_tokens') or 0 for r in records),
                  'summed_generation_seconds': sum(r['generation'].get('seconds') or 0 for r in records),
                  'token_count_missing_users': sum(r['generation'].get('input_tokens') is None or
                                                  r['generation'].get('output_tokens') is None for r in records)}
        adapter.require(all(state[key] == value for key, value in totals.items()), 'Response totals mismatch')
        cache_members = [name for name in members if name.startswith(prefix + 'responses/') and name.endswith('.json')]
        adapter.require(len(cache_members) == len(bundle.users), 'Unexpected durable response coverage')
        report = {'verified': True, 'method': method, 'archive_sha256': archive_hash,
                  'experiment_sha256': digest, **totals,
                  'truth_sha256': ablation.truth_hash(bundle),
                  'non_name_features_sha256': ablation.non_name_features_hash(bundle.users, bundle.inputs),
                  'member_sha256': {name: hashlib.sha256(value).hexdigest() for name, value in sorted(members.items())}}
        return VerifiedRun(state, list(bundle.users), {row['user_id']: row['prompt'] for row in requests},
                           {row['user_id']: row for row in candidates},
                           {row['request']['user_id']: row for row in records}, metrics, report)


def load_c(bundle, source):
    reference = verify_run(bundle, source)
    adapter.require(reference.state['experiment_sha256'] == C_EXPERIMENT_SHA256, 'Unexpected C experiment')
    adapter.require((reference.state['actual_model_calls'], reference.state['invalid_response_count'],
                     reference.state['fallback_count'], reference.state['inference_error_count']) == (100, 17, 17, 0),
                    'Original C counts mismatch')
    with read_members(source) as (members, _):
        adapter.require(members['COMMIT.txt'].decode().strip() == HW2_COMMIT, 'C commit mismatch')
        adapter.require(members['RUN_STATUS.txt'].decode().strip() == 'COMPLETE', 'C archive status mismatch')
        smoke = json_bytes(members['gpu_smoke_artem.json'])
        adapter.require(smoke['git_commit'] == HW2_COMMIT and smoke['backend_metadata'] == reference.state['backend_metadata'],
                        'Smoke metadata mismatch')
        adapter.require(smoke['candidate_hash'] == reference.state['experiment']['canonical_ordered_candidate_sha256'],
                        'Smoke candidate hash mismatch')
        adapter.require(smoke['model'] == original.MODEL_ID and smoke['model_revision'] == original.REVISION
                        and smoke['candidate_policy'] == adapter.CANDIDATE_POLICY
                        and smoke['prompt_sha256'] == adapter.canonical_hash(reference.prompts[bundle.users[0]]),
                        'Smoke model/prompt mismatch')
        ranker.validate_response(smoke['response_text'], bundle.inputs[bundle.users[0]])
        adapter.require(smoke['valid_json_ranking'] is True and smoke['failure_reason'] is None,
                        'Smoke validation status mismatch')
        for invocation in json_lines(members['qwen_run/invocations.jsonl']):
            adapter.require(invocation['backend_metadata_sha256'] == reference.state['backend_metadata_sha256'],
                            'Invocation backend checksum mismatch')
    return reference

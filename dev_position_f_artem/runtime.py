"""Gated Dev F execution using audited C sampling and durable shared checkpoints."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import time
import uuid

from ranker_artem import adapter as frozen, ranker, runtime as original
from final_ranker_artem import checkpoints as cp, runtime as shared, sampling
from dev_model_e_artem import data
from . import design

CONFIRMATION = 'RUN DEV100 POSITION F MATCHED PAIR'
ROOT = Path(__file__).resolve().parents[1]


def load_job(root, arm):
    root = Path(root)
    inputs, prompts, _, reference = data.load_inputs(root / 'inputs')
    saved = original.read_json(root / f'prepared/{arm}/preparation_manifest.json')
    source = saved['experiment']['source']
    for name, digest in source['source_sha256'].items():
        frozen.require(frozen.sha256_file(root / cp.safe_name(name)) == digest, f'F source changed: {name}')
    job = design.make_job(inputs, prompts, reference, source, arm)
    frozen.require(saved['experiment'] == job.manifest['experiment'] and saved['experiment_sha256'] == job.digest,
                   'F preparation identity mismatch')
    frozen.require((root / f'prepared/{arm}/prompts.jsonl').read_bytes() == shared.jsonl_bytes(shared.prompt_records(job)),
                   'F prepared prompts changed')
    frozen.require((root / 'prepared/permutations.jsonl').read_bytes() == shared.jsonl_bytes(design.permutation_records(inputs)),
                   'Frozen permutations changed')
    job.manifest = saved
    return job


def separate_paths(paths):
    values = [Path(p).resolve() for p in paths]
    for i, a in enumerate(values):
        for b in values[i + 1:]:
            frozen.require(not a.is_relative_to(b) and not b.is_relative_to(a), 'All arm extraction/run/store paths must be disjoint')


def initialize(job, directory):
    frozen.require(job.data.kind in ('DEV F', 'TEST ONLY'), 'No official execution')
    arm = job.manifest['experiment']['arm']
    frozen.require(Path(directory).name == f'dev100_position_f_{arm}' if job.data.kind == 'DEV F'
                   else Path(directory).name.startswith('TEST_ONLY_F'), 'Separate named F run directory required')
    return shared.initialize(job, directory)


def check_backend(job, backend):
    if job.data.kind != 'TEST ONLY':
        frozen.require(isinstance(backend, sampling.HistoricalSamplingGenerator), 'Audited HistoricalSamplingGenerator required')
        frozen.require(backend.metadata['hardware']['gpu_name'] == 'Tesla T4', 'Tesla T4 required')
    return shared.check_backend(job, backend.metadata)


def load_backend(job, report_path, *, confirmation):
    frozen.require(job.data.kind == 'DEV F' and confirmation == CONFIRMATION, 'Explicit F approval required before GPU model loading')
    # Shared loader is artifact-only: no official candidate/label readers are called.
    backend = shared.load_backend(job, report_path)
    check_backend(job, backend)
    return backend


def save_preflight(job, directory, backend, rendered, lengths):
    check_backend(job, backend)
    result = shared.save_preflight(job, directory, backend, rendered, lengths,
                                   {'probe': 'tokenization only; no generation or forward call'})
    return result


def preflight(job, directory, backend):
    state = shared.verify_local_identity(job, directory)
    frozen.require(state['status'] == 'PREPARED', 'Preflight must precede inference')
    rendered, lengths = {}, {}
    for uid in job.data.users:
        text = backend.tokenizer.apply_chat_template([{'role': 'user', 'content': job.prompts[uid]}],
                                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
        rendered[uid] = text
        lengths[uid] = len(backend.tokenizer(text, add_special_tokens=False, truncation=False)['input_ids'])
    return save_preflight(job, directory, backend, rendered, lengths)


def inspect(job, directory):
    state = shared.verify_local_identity(job, directory)
    if not (Path(directory) / 'preflight.json').exists():
        frozen.require(not any((Path(directory) / 'attempts').iterdir())
                       and not any((Path(directory) / 'responses').iterdir()), 'Attempt/response without preflight')
        return state, {}, {}
    report, rendered = shared.verify_preflight(job, directory)
    if state['backend_metadata'] is not None:
        frozen.require(state['backend_metadata'] == report['backend_metadata']
                       and state['backend_metadata_sha256'] == report['backend_metadata_sha256'], 'Persisted backend mismatch')
    records = shared.completed_records(job, directory, state, rendered)
    if job.data.kind == 'DEV F':
        expected = sampling.expected_resolved(job.reference['backend_metadata']['effective_generation_config'])
        for record in records.values():
            sampling.verify_evidence(record['generation'], expected, inference_error=record['inference_error'])
    return state, report, records


def restore(store, directory):
    result = cp.restore(store, directory)
    for folder in ('attempts', 'responses'):
        (Path(directory) / folder).mkdir(exist_ok=True)
    return result


def method(job):
    return ('TEST ONLY::' if job.data.kind == 'TEST ONLY' else '') + job.manifest['experiment']['arm']


def verify_complete(job, directory):
    directory = Path(directory)
    state, report, records = inspect(job, directory)
    frozen.require(state['status'] == 'COMPLETE' and tuple(records) == job.data.users, 'All matched users must have terminal records')
    raw = (directory / 'artifact_inventory.json').read_bytes()
    frozen.require((directory / 'artifact_inventory.sha256').read_text().strip() == data.sha(raw)
                   and json.loads(raw)['sha256'] == shared.inventory(directory), 'F final inventory mismatch')
    frozen.require([json.loads(line) for line in (directory / 'responses.jsonl').read_bytes().splitlines()]
                   == list(records.values()), 'Aggregate responses differ from durable records')
    with (directory / 'predictions.csv').open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        frozen.require(reader.fieldnames == ['method', 'user_id', 'rank', 'ISIN'], 'F prediction header mismatch')
        expected = [{'method': method(job), 'user_id': u, 'rank': str(i), 'ISIN': isin}
                    for u in job.data.users for i, isin in enumerate(records[u]['ranking'], 1)]
        frozen.require(list(reader) == expected, 'F predictions differ from durable served records')
    frozen.require(original.read_json(directory / 'runtime_summary.json') == state['summary'], 'F summary mismatch')
    return state, report, records


def finalize(job, directory, state, records):
    directory = Path(directory)
    ordered = [records[u] for u in job.data.users]
    (directory / 'responses.jsonl').write_bytes(shared.jsonl_bytes(ordered))
    with (directory / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        writer.writerows((method(job), u, i, isin) for u in job.data.users for i, isin in enumerate(records[u]['ranking'], 1))
    summary = {'execution_kind': job.data.kind, 'arm': job.manifest['experiment']['arm'], 'users': len(ordered),
               'valid_response_count': sum(not r['fallback'] for r in ordered),
               'fallback_count': sum(r['fallback'] for r in ordered),
               'fallback_rate': sum(r['fallback'] for r in ordered) / len(ordered),
               'inference_error_count': sum(r['inference_error'] is not None for r in ordered),
               'actual_model_calls': sum(r['generation'].get('model_generate_called') is True for r in ordered),
               'sampling_verified_model_calls': sum(r['generation'].get('generation_resolution_verified') is True for r in ordered),
               'input_tokens': sum(r['generation'].get('input_tokens') or 0 for r in ordered),
               'output_tokens': sum(r['generation'].get('output_tokens') or 0 for r in ordered),
               'generation_seconds': sum(r['generation'].get('seconds') or 0 for r in ordered),
               'active_wall_seconds': sum(state['invocation_wall_seconds']),
               'model_loading_seconds': sum(state['model_load_seconds']),
               'missing_measurement_users': sum(any(r['generation'].get(k) is None for k in ('input_tokens', 'output_tokens', 'seconds')) for r in ordered),
               'timing_scope': 'generation: decoding/prefill per request; active wall: inference invocations including per-request checkpoint I/O; excludes loading, preflight, finalization/publication and resume gaps',
               'ended_at_utc': shared.utc()}
    if job.data.kind == 'DEV F':
        frozen.require(summary['actual_model_calls'] == summary['sampling_verified_model_calls'], 'Every actual call must be sampling verified')
    cp.atomic_json(directory / 'runtime_summary.json', summary)
    state.update(status='COMPLETE', completed_users=len(ordered), last_error=None, summary=summary)
    shared.state_write(directory, state)
    cp.atomic_json(directory / 'experiment_manifest.json', {'preparation': job.manifest, 'state': state,
                                                          'preflight': original.read_json(directory / 'preflight.json')})
    cp.atomic_json(directory / 'artifact_inventory.json', {'sha256': shared.inventory(directory)})
    (directory / 'artifact_inventory.sha256').write_text(frozen.sha256_file(directory / 'artifact_inventory.json') + '\n')
    verify_complete(job, directory)
    return summary


def execute(job, directory, store, backend, *, confirmation):
    frozen.require(job.data.kind in ('DEV F', 'TEST ONLY'), 'No official execution')
    frozen.require(confirmation == ('TEST ONLY' if job.data.kind == 'TEST ONLY' else CONFIRMATION), 'Explicit F inference confirmation required')
    directory, store = Path(directory), Path(store)
    separate_paths([directory, store])
    with original.exclusive_run(directory), cp.persistent_writer(store):
        state, report, records = inspect(job, directory)
        cp.inspect_store(store, job.digest, directory)
        if state['status'] == 'COMPLETE':
            verify_complete(job, directory)
            return state['summary']
        frozen.require(bool(report), 'Tokenization preflight required')
        check_backend(job, backend)
        frozen.require(backend.metadata == report['backend_metadata'], 'Resume/preflight backend changed')
        state.update(status='INCOMPLETE', last_error=None, backend_metadata=copy.deepcopy(backend.metadata),
                     backend_metadata_sha256=frozen.canonical_hash(backend.metadata))
        if not hasattr(backend, '_f_load_id'):
            backend._f_load_id = uuid.uuid4().hex
        if backend._f_load_id not in state.setdefault('recorded_model_load_ids', []):
            state['recorded_model_load_ids'].append(backend._f_load_id)
            state['model_load_seconds'].append(getattr(backend, 'load_seconds', 0.0))
        shared.state_write(directory, state)
        started, cache = time.perf_counter(), {}
        try:
            shared.append_invocation(directory, {'event': 'START', 'at_utc': shared.utc(), 'experiment_sha256': job.digest})
            for uid in job.data.users:
                if uid in records:
                    continue
                request = shared.request_for(job, uid)  # candidate_ids remain CANONICAL
                cp.write_record(shared.record_path(directory, 'attempts', uid),
                                {'request': request, 'backend_metadata_sha256': state['backend_metadata_sha256'], 'started_at_utc': shared.utc()})
                cp.publish_locked(directory, store, cache)  # persist attempt BEFORE generate
                record = original.completed_record(request, job.data.inputs[uid], backend,
                                                   state['backend_metadata_sha256'], job.data.kind == 'TEST ONLY')
                if job.data.kind == 'DEV F':
                    sampling.verify_evidence(record['generation'], sampling.expected_resolved(
                        job.reference['backend_metadata']['effective_generation_config']), inference_error=record['inference_error'])
                cp.write_record(shared.record_path(directory, 'responses', uid), record)
                records[uid] = record
                state['completed_users'] = len(records)
                shared.state_write(directory, state)
                cp.publish_locked(directory, store, cache)
                if 'RuntimeError' in (record['inference_error'] or ''):
                    raise RuntimeError('One canonical error fallback retained; stop before further users')
            state['invocation_wall_seconds'].append(time.perf_counter() - started)
            result = finalize(job, directory, state, {u: records[u] for u in job.data.users})
            cp.publish_locked(directory, store, cache)
            return result
        except BaseException as error:
            state.update(status='INCOMPLETE', last_error=f'{type(error).__name__}: {error}', completed_users=len(records))
            state['invocation_wall_seconds'].append(time.perf_counter() - started)
            shared.append_invocation(directory, {'event': 'FAILED', 'error': state['last_error']})
            shared.state_write(directory, state)
            raise

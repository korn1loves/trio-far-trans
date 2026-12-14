"""Artifact-only official C preparation and gated sequential inference.

Preparation uses only the standard library. The sole real model backend is the
development LocalGenerator with the audited official sampling adapter, loaded in Colab.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import shlex
import sys
import time
import uuid

from ranker_artem import adapter as frozen, ranker, runtime as original
from . import adapter, checkpoints as cp, validate, sampling


STAGE2_COMMIT = '47d6fc2f92c8987642e64275421a835de7f866d8'
CANDIDATE_ARCHIVE_SHA256 = '613d3a287a066bab2247361b56c407e8707830a9bc0ec71959b495b490350757'
CANDIDATE_MANIFEST_SHA256 = 'f5c1218431f7e41d00491d0b8182e5d6e3184b3fff1ae223c0e93e75ca46fe97'
HISTORICAL_INPUT_SHA256 = '914ef83415f8e9dcc43477b550baf71728dfa5a20e72d8591749dfeee73c2807'
REFERENCE_SHA256 = '99ee1e353854e24e7ed9f768a64f375570e531a408d35bbc747bbf99ae5e7083'
FROZEN_RUNTIME_SHA256 = '96493d34c465f0c88a64e7c284edad2fd645a371ded6dea60aab2eaee2283895'
CONFIRMATION = 'RUN OFFICIAL GSB433 C SAMPLING'
PREPARED_FILES = ('prompts.jsonl', 'preparation_manifest.json', 'frozen_config.json')
MODEL_SETTINGS = {'method': ranker.METHOD_C, 'model': original.MODEL_ID,
                  'model_revision': original.REVISION, 'tokenizer_revision': original.REVISION,
                  'precision': 'float16', 'seed': 42, 'batch_size': 1, 'enable_thinking': False,
                  'context_limit': 8192, 'generation': sampling.GENERATION,
                  'generation_policy': sampling.POLICY, 'generation_call_kwargs': sampling.CALL_OVERRIDES,
                  'historical_sampling_audit': sampling.AUDIT,
                  'quantization': None, 'prompt_truncation': False,
                  'validation': 'native JSON array of ten unique original candidate ISIN strings',
                  'fallback': 'canonical latest-buy first ten; no regeneration or ID repair'}


@dataclass
class Inputs:
    users: tuple
    inputs: dict
    eligible: tuple
    kind: str
    candidate_identity: dict


@dataclass
class Job:
    data: Inputs
    prompts: dict
    manifest: dict
    reference: dict

    @property
    def digest(self):
        return self.manifest['experiment_sha256']


class UncertainAttempt(RuntimeError):
    """An attempt exists without a durable response: never retry or synthesize it."""


def utc():
    return datetime.now(timezone.utc).isoformat()


def verify_reference(reference):
    adapter.require(frozen.canonical_hash(reference) == REFERENCE_SHA256, 'Archived C full configuration mismatch')
    adapter.require(reference['generation'] == original.GENERATION, 'Frozen generation knobs changed')
    adapter.require(frozen.sha256_file(adapter.ROOT / 'ranker_artem/runtime.py') == FROZEN_RUNTIME_SHA256,
                    'Frozen LocalGenerator source changed')


def load_candidates(directory):
    directory = Path(directory)
    report = validate.validate_artifacts(directory)
    adapter.require(report['manifest_sha256'] == CANDIDATE_MANIFEST_SHA256
                    and report['historical_input_sha256'] == HISTORICAL_INPUT_SHA256
                    and report['implementation_commit'] == STAGE2_COMMIT, 'Accepted Stage 2 candidate identity mismatch')
    manifest = original.read_json(directory / 'candidate_manifest.json')
    users = adapter.parse_users((directory / 'users.txt').read_bytes(), 433)
    eligible = tuple(manifest['eligible_asset_ids'])
    inputs = validate.decode_candidate_files((directory / 'canonical_candidates.csv').read_bytes(),
                                             (directory / 'canonical_candidates.jsonl').read_bytes(),
                                             users, set(eligible), adapter.CUTOFF)
    return Inputs(users, inputs, eligible, 'OFFICIAL',
                  {'manifest_sha256': report['manifest_sha256'], 'historical_input_sha256': HISTORICAL_INPUT_SHA256,
                   'ordered_candidate_sha256': adapter.CANDIDATES_SHA256,
                   'protocol_sha256': adapter.PROTOCOL_SHA256, 'users_sha256': adapter.USERS_SHA256})


def make_job(data, reference, provenance, golden):
    if data.kind == 'OFFICIAL':
        verify_reference(reference)
    else:
        adapter.require(data.kind == 'TEST ONLY' and all(u.startswith('SYNTHETIC-') for u in data.users),
                        'Synthetic data must be explicitly isolated and labelled')
    adapter.require(tuple(data.inputs) == data.users and len(data.users) == len(set(data.users)), 'Input user order mismatch')
    prompts = {}
    for uid in data.users:
        item = data.inputs[uid]
        adapter.require(list(item.candidate_ids) == list(ranker.frequency_recency_scores(item))
                        == [c['ISIN'] for c in ranker.prompt_payload(item)['candidate_assets']], 'A/B/C order mismatch')
        prompts[uid] = ranker.build_prompt(item)
    specification = {'schema_version': 1, 'execution_kind': data.kind, 'settings': copy.deepcopy(MODEL_SETTINGS),
                     'candidate_identity': data.candidate_identity,
                     'ordered_candidate_sha256': frozen.candidate_list_hash(data.users, data.inputs),
                     'historical_input_sha256': adapter.feature_hash(data.users, data.inputs),
                     'users': list(data.users), 'prompt_sha256_in_user_order': [frozen.canonical_hash(prompts[u]) for u in data.users],
                     'reference_sha256': frozen.canonical_hash(reference), 'source': provenance,
                     'golden_development_prompts': golden}
    manifest = {'status': 'PREPARED / QWEN NOT RUN' if data.kind == 'OFFICIAL' else 'TEST ONLY',
                'created_at_utc': utc(), 'experiment': specification,
                'experiment_sha256': frozen.canonical_hash(specification),
                'tokenization_performed': False, 'model_calls': 0}
    return Job(data, prompts, manifest, reference)


def prompt_records(job):
    return [request_for(job, u) for u in job.data.users]


def request_for(job, uid):
    return dict(original.request_descriptor(uid, job.data.inputs[uid], job.prompts[uid], job.digest),
                execution_kind=job.data.kind)


def prediction_method(job):
    return ranker.METHOD_C if job.data.kind == 'OFFICIAL' else 'TEST ONLY::' + ranker.METHOD_C


def jsonl_bytes(records):
    return ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n' for r in records).encode()


def prepare(directory, data, reference, provenance, golden, invocation):
    directory = Path(directory)
    adapter.require(directory.parent.is_dir() and not directory.exists(), 'Preparation requires a fresh directory')
    job = make_job(data, reference, provenance, golden)
    directory.mkdir()
    (directory / 'prompts.jsonl').write_bytes(jsonl_bytes(prompt_records(job)))
    cp.atomic_json(directory / 'frozen_config.json', reference)
    job.manifest.update(invocation_command=invocation,
                        prepared_artifact_sha256={name: frozen.sha256_file(directory / name)
                                                 for name in ('prompts.jsonl', 'frozen_config.json')})
    cp.atomic_json(directory / 'preparation_manifest.json', job.manifest)
    return job


def load_job(candidate_dir, prepared_dir, source_root=None):
    prepared_dir = Path(prepared_dir)
    data = load_candidates(candidate_dir)
    reference = original.read_json(prepared_dir / 'frozen_config.json')
    saved = original.read_json(prepared_dir / 'preparation_manifest.json')
    spec = saved['experiment']
    for name, digest in spec['source']['source_sha256'].items():
        adapter.require(frozen.sha256_file(Path(source_root or adapter.ROOT) / cp.safe_name(name)) == digest,
                        f'Prepared source code changed: {name}')
    job = make_job(data, reference, spec['source'], spec['golden_development_prompts'])
    adapter.require(job.manifest['experiment'] == spec and job.digest == saved['experiment_sha256'],
                    'Preparation identity mismatch')
    for name, digest in saved['prepared_artifact_sha256'].items():
        adapter.require(name in ('prompts.jsonl', 'frozen_config.json')
                        and frozen.sha256_file(prepared_dir / name) == digest, f'Prepared artifact changed: {name}')
    adapter.require((prepared_dir / 'prompts.jsonl').read_bytes() == jsonl_bytes(prompt_records(job)), 'Prepared prompts changed')
    adapter.require(spec['golden_development_prompts']['matched_prompts'] == 100, 'Missing complete golden regression')
    job.manifest = saved
    return job


def differences(expected, actual, prefix=''):
    if isinstance(expected, dict) and isinstance(actual, dict):
        result = {}
        for key in sorted(set(expected) | set(actual)):
            result.update(differences(expected.get(key), actual.get(key), f'{prefix}.{key}' if prefix else key))
        return result
    return {} if expected == actual else {prefix: {'development': expected, 'current': actual}}


def environment_report(reference):
    expected = reference['backend_metadata']
    versions = {'python': platform.python_version(),
                **{name: original.LocalGenerator._installed_version(name) for name in
                   ('torch', 'transformers', 'tokenizers', 'huggingface-hub', 'safetensors', 'numpy')}}
    target = {'python': expected['hardware']['python'], 'torch': expected['torch_version'],
              'transformers': expected['transformers_version'], **expected['optional_dependency_versions']}
    blockers = [f'{name}: {versions[name]} != recorded {value}' for name, value in target.items()
                if name != 'python' and versions[name] != value]
    if platform.python_version_tuple()[:2] != tuple(expected['hardware']['python'].split('.')[:2]):
        blockers.append('Python major/minor differs from recorded development environment')
    import subprocess
    try:
        gpu_driver_report = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
            text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        gpu_driver_report = f'Unavailable: {error}'
    return {'versions': versions, 'development_differences': differences(target, versions),
            'gpu_driver_report': gpu_driver_report, 'blockers': blockers}


def check_backend(job, metadata):
    if job.data.kind == 'TEST ONLY':
        adapter.require(metadata.get('backend') == 'fake_test_not_model', 'TEST ONLY requires fake backend')
        return differences(job.reference['backend_metadata'], metadata)
    expected = job.reference['backend_metadata']
    keys = ('backend', 'model', 'model_revision', 'resolved_model_revision', 'tokenizer_revision',
            'tokenizer_class', 'chat_template_sha256', 'precision', 'seed', 'enable_thinking',
            'batch_size', 'context_limit', 'eval_mode', 'inference_mode',
            'cudnn_deterministic', 'deterministic_algorithms_enforced', 'torch_version',
            'transformers_version', 'optional_dependency_versions')
    for key in keys:
        adapter.require(metadata.get(key) == expected[key], f'Frozen backend incompatibility: {key}')
    supplied = expected['effective_generation_config']
    actual = sampling.expected_resolved(supplied)
    adapter.require(metadata.get('historical_supplied_generation_config') == supplied, 'Historical supplied configuration mismatch')
    adapter.require(metadata.get('effective_generation_config') == actual, 'Frozen backend incompatibility: effective_generation_config')
    adapter.require(metadata.get('historical_call_resolved_preview') == actual, 'Historical resolver preview mismatch')
    adapter.require(metadata.get('generation_policy') == sampling.POLICY
                    and metadata.get('generation_call_kwargs') == sampling.CALL_OVERRIDES
                    and metadata.get('historical_sampling_audit') == sampling.AUDIT, 'Sampling policy evidence mismatch')
    for key, value in sampling.NATIVE_EXPECTED.items():
        adapter.require(metadata.get('native_generation_config', {}).get(key) == value, f'Native generation configuration mismatch: {key}')
    for key in ('device', 'gpu_name', 'cuda_version', 'compute_capability'):
        adapter.require(metadata['hardware'][key] == expected['hardware'][key], f'GPU/runtime incompatibility: {key}')
    return differences(expected, metadata)


def load_backend(job, report_path):
    report = environment_report(job.reference)
    cp.atomic_json(report_path, report)
    adapter.require(not report['blockers'], 'Environment blockers; inspect environment_check.json before loading model')
    backend = sampling.HistoricalSamplingGenerator(
        historical_supplied=job.reference['backend_metadata']['effective_generation_config'],
        device='cuda', precision='float16', allow_download=False)
    diff = differences(job.reference['backend_metadata'], backend.metadata)
    cp.atomic_json(report_path, dict(report, backend_metadata=backend.metadata, development_differences=diff))
    check_backend(job, backend.metadata)
    adapter.require(all(not p.is_floating_point() or p.dtype == backend.torch.float16 for p in backend.model.parameters()),
                    'Model parameters are not explicitly FP16')
    adapter.require(all(p.device.type == 'cuda' for p in backend.model.parameters()), 'CPU offloading is forbidden')
    adapter.require(not getattr(backend.model, 'is_loaded_in_4bit', False)
                    and not getattr(backend.model, 'is_loaded_in_8bit', False)
                    and getattr(backend.model.config, 'quantization_config', None) is None, 'Quantization is forbidden')
    return backend


def initialize(job, directory):
    directory = Path(directory).resolve()
    # Keep every official/synthetic run out of protected implementations/artifacts.
    adapter.require(not directory.is_relative_to(adapter.ROOT) and directory.parent.is_dir(), 'Use an external local run directory')
    adapter.require(not directory.exists(), 'New run requires a fresh directory')
    directory.mkdir()
    (directory / 'attempts').mkdir()
    (directory / 'responses').mkdir()
    (directory / 'prompts.jsonl').write_bytes(jsonl_bytes(prompt_records(job)))
    cp.atomic_json(directory / 'preparation_manifest.json', job.manifest)
    cp.atomic_json(directory / 'frozen_config.json', job.reference)
    state = {'schema_version': 1, 'status': 'PREPARED', 'execution_kind': job.data.kind,
             'experiment_sha256': job.digest, 'created_at_utc': utc(), 'completed_users': 0,
             'backend_metadata': None, 'backend_metadata_sha256': None, 'last_error': None,
             'invocation_wall_seconds': [], 'model_load_seconds': []}
    cp.atomic_json(directory / 'run_state.json', {'payload': state, 'sha256': frozen.canonical_hash(state)})
    return state


def state_write(directory, state):
    cp.atomic_json(Path(directory) / 'run_state.json', {'payload': state, 'sha256': frozen.canonical_hash(state)})


def record_path(directory, folder, uid):
    return Path(directory) / folder / (frozen.canonical_hash(uid) + '.json')


def verify_local_identity(job, directory):
    directory = Path(directory)
    state = cp.read_record(directory / 'run_state.json')
    adapter.require(state['experiment_sha256'] == job.digest and state['execution_kind'] == job.data.kind,
                    'Resume experiment/configuration/source identity mismatch')
    adapter.require(original.read_json(directory / 'preparation_manifest.json') == job.manifest,
                    'Local preparation changed')
    adapter.require(original.read_json(directory / 'frozen_config.json') == job.reference, 'Local frozen configuration changed')
    adapter.require((directory / 'prompts.jsonl').read_bytes() == jsonl_bytes(prompt_records(job)), 'Local prompts changed')
    return state


def save_preflight(job, directory, backend, rendered, lengths, memory):
    diff = check_backend(job, backend.metadata)
    adapter.require(tuple(rendered) == tuple(lengths) == job.data.users, 'Preflight user order mismatch')
    adapter.require(all(type(lengths[u]) is int and lengths[u] > 0 and type(rendered[u]) is str
                        and job.prompts[u] in rendered[u] for u in job.data.users), 'Invalid rendered preflight data')
    records = [{'user_id': u, 'rendered_prompt': rendered[u], 'input_tokens': lengths[u],
                'context_overflow': lengths[u] + 512 > 8192} for u in job.data.users]
    Path(directory, 'rendered_prompts.jsonl').write_bytes(jsonl_bytes(records))
    result = {'status': 'PREFLIGHT ONLY / NO GENERATION', 'execution_kind': job.data.kind,
              'experiment_sha256': job.digest, 'backend_metadata': backend.metadata,
              'backend_metadata_sha256': frozen.canonical_hash(backend.metadata),
              'development_environment_differences': diff, 'memory_probe': memory,
              'users': len(records), 'max_input_tokens': max(lengths.values()),
              'context_overflow_users': sum(r['context_overflow'] for r in records),
              'rendered_prompts_sha256': frozen.sha256_file(Path(directory) / 'rendered_prompts.jsonl'),
              'model_generate_calls': 0}
    cp.atomic_json(Path(directory) / 'preflight.json', result)
    state = verify_local_identity(job, directory)
    state['preflight_sha256'] = frozen.sha256_file(Path(directory) / 'preflight.json')
    state_write(directory, state)
    return result


def preflight(job, directory, backend):
    """Tokenize all prompts; one forward-only KV-memory probe, never generate()."""
    check_backend(job, backend.metadata)
    adapter.require(job.data.kind == 'OFFICIAL', 'Real GPU preflight requires official job')
    state = verify_local_identity(job, directory)
    with original.exclusive_run(Path(directory)):
        adapter.require(state['status'] == 'PREPARED', 'Preflight must precede attempts')
        rendered, lengths = {}, {}
        for uid in job.data.users:
            text = backend.tokenizer.apply_chat_template([{'role': 'user', 'content': job.prompts[uid]}],
                                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = backend.tokenizer(text, add_special_tokens=False, truncation=False)['input_ids']
            rendered[uid], lengths[uid] = text, len(ids)
        fits = [u for u in job.data.users if lengths[u] + 512 <= 8192]
        adapter.require(bool(fits), 'All prompts overflow; stop preflight rather than publish mass fallback')
        uid = max(fits, key=lengths.get)
        torch = backend.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        batch = backend.tokenizer(rendered[uid], return_tensors='pt', add_special_tokens=False, truncation=False).to('cuda')
        started = time.perf_counter()
        with torch.inference_mode():
            output = backend.model(**batch, use_cache=True)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        free, total = torch.cuda.mem_get_info()
        config = backend.model.config
        head_dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
        reserve = config.num_hidden_layers * config.num_key_value_heads * head_dim * 2 * 2 * 512
        memory = {'probe': 'longest fitting official prompt; forward only, use_cache=True',
                  'input_tokens': lengths[uid], 'peak_allocated_bytes': peak, 'free_bytes_at_probe': free,
                  'total_bytes': total, 'additional_512_token_kv_estimate_bytes': reserve,
                  'seconds': time.perf_counter() - started,
                  'limitation': 'prefill measured; generation-time memory fit remains unmeasured'}
        del output, batch
        torch.cuda.empty_cache()
        adapter.require(free > reserve + 64 * 1024 * 1024, 'Insufficient measured memory headroom for 512-token KV reserve')
        return save_preflight(job, directory, backend, rendered, lengths, memory)


def verify_preflight(job, directory):
    directory = Path(directory)
    state = verify_local_identity(job, directory)
    adapter.require(state.get('preflight_sha256') == frozen.sha256_file(directory / 'preflight.json'),
                    'Preflight report checksum mismatch')
    report = original.read_json(directory / 'preflight.json')
    adapter.require(report['experiment_sha256'] == job.digest and report['execution_kind'] == job.data.kind,
                    'Preflight experiment mismatch')
    check_backend(job, report['backend_metadata'])
    adapter.require(frozen.canonical_hash(report['backend_metadata']) == report['backend_metadata_sha256'], 'Preflight backend checksum mismatch')
    raw = (directory / 'rendered_prompts.jsonl').read_bytes()
    adapter.require(adapter.sha256_bytes(raw) == report['rendered_prompts_sha256'], 'Rendered prompts changed')
    rows = [json.loads(line) for line in raw.splitlines()]
    adapter.require([r['user_id'] for r in rows] == list(job.data.users), 'Rendered user order mismatch')
    return report, {r['user_id']: r for r in rows}


def inspect_run(job, directory):
    """Reject uncertain/corrupt attempts before constructing a new backend."""
    state = verify_local_identity(job, directory)
    log = Path(directory) / 'invocations.jsonl'
    if log.exists():
        for line in log.read_bytes().splitlines():
            adapter.require(isinstance(json.loads(line), dict), 'Malformed invocation log')
    if (Path(directory) / 'preflight.json').exists():
        report, rendered = verify_preflight(job, directory)
        if state['backend_metadata'] is not None:
            adapter.require(state['backend_metadata'] == report['backend_metadata']
                            and state['backend_metadata_sha256'] == report['backend_metadata_sha256'], 'Persisted backend mismatch')
        records = completed_records(job, directory, state, rendered)
        return dict(state, durable_completed_users=len(records))
    adapter.require(not any((Path(directory) / 'attempts').iterdir()), 'Attempts exist without preflight')
    return state


def completed_records(job, directory, state, rendered):
    records, expected_attempts, expected_responses = {}, set(), set()
    for uid in job.data.users:
        request = request_for(job, uid)
        attempt_path, response_path = record_path(directory, 'attempts', uid), record_path(directory, 'responses', uid)
        if attempt_path.exists():
            expected_attempts.add(attempt_path.name)
            attempt = cp.read_record(attempt_path)
            adapter.require(attempt['request'] == request and attempt['backend_metadata_sha256'] == state['backend_metadata_sha256'],
                            'Attempt identity mismatch')
            if not response_path.exists():
                raise UncertainAttempt(f'Unresolved in-flight request for user {uid}; stop, preserve evidence; no retry or synthetic completion')
        elif response_path.exists():
            raise ValueError('Response has no durable attempt')
        else:
            continue
        expected_responses.add(response_path.name)
        record = cp.read_record(response_path)
        adapter.require(record['request'] == request and record['backend_metadata_sha256'] == state['backend_metadata_sha256']
                        and record['status'] == ('TEST ONLY' if job.data.kind == 'TEST ONLY' else 'MODEL RESPONSE'),
                        'Response identity mismatch')
        result = ranker.response_or_fallback(job.data.inputs[uid], record['raw_response'], inference_error=record['inference_error'])
        adapter.require(all(record[k] == v for k, v in result.items()), 'Served validation/fallback mismatch')
        if job.data.kind == 'OFFICIAL':
            sampling.verify_evidence(record['generation'], sampling.expected_resolved(
                job.reference['backend_metadata']['effective_generation_config']), inference_error=record['inference_error'])
        if record['inference_error'] is None:
            original.validate_generation(record['generation'], job.data.kind == 'TEST ONLY')
            adapter.require(record['raw_response'] == record['generation']['text'], 'Raw response/evidence mismatch')
        text = record['generation'].get('rendered_prompt')
        adapter.require(text is None or text == rendered[uid]['rendered_prompt'], 'Generated rendered prompt changed')
        adapter.require(record['generation'].get('input_tokens') in (None, rendered[uid]['input_tokens']), 'Generated token count mismatch')
        records[uid] = record
    for folder, expected in (('attempts', expected_attempts), ('responses', expected_responses)):
        adapter.require({p.name for p in (Path(directory) / folder).iterdir() if not p.name.endswith('.tmp')} == expected,
                        f'Unexpected {folder} files')
    return records


def append_invocation(directory, value):
    path = Path(directory) / 'invocations.jsonl'
    import os
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def validate_predictions(job, path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        adapter.require(reader.fieldnames == ['method', 'user_id', 'rank', 'ISIN'], 'Prediction header mismatch')
        rows = list(reader)
    adapter.require(len(rows) == len(job.data.users) * 10, 'Prediction row count mismatch')
    for index, uid in enumerate(job.data.users):
        block = rows[index * 10:(index + 1) * 10]
        adapter.require(all(r['method'] == prediction_method(job) and r['user_id'] == uid
                            and r['rank'] == str(rank) for rank, r in enumerate(block, 1)), 'Prediction method/user/rank order mismatch')
        ids = [r['ISIN'] for r in block]
        ranker.validate_response(json.dumps(ids), job.data.inputs[uid])
        adapter.require(set(ids) <= set(job.data.eligible), 'Ineligible prediction')
    return {'execution_kind': job.data.kind, 'users': len(job.data.users), 'prediction_rows': len(rows),
            'method': prediction_method(job), 'predictions_sha256': frozen.sha256_file(path), 'valid': True}


def inventory(directory):
    return {name: frozen.sha256_file(path) for name, path in cp.local_files(directory).items()
            if name not in ('artifact_inventory.json', 'artifact_inventory.sha256')}


def verify_final(job, directory):
    state = verify_local_identity(job, directory)
    adapter.require(state['status'] == 'COMPLETE', 'Run is not complete')
    raw = (Path(directory) / 'artifact_inventory.json').read_bytes()
    adapter.require((Path(directory) / 'artifact_inventory.sha256').read_text().strip() == adapter.sha256_bytes(raw), 'Final inventory checksum mismatch')
    adapter.require(json.loads(raw)['sha256'] == inventory(directory), 'Final artifact inventory mismatch')
    report, rendered = verify_preflight(job, directory)
    adapter.require(state['backend_metadata'] == report['backend_metadata'], 'Final backend mismatch')
    records = completed_records(job, directory, state, rendered)
    adapter.require(tuple(records) == job.data.users, 'Missing terminal records')
    ordered = [records[u] for u in job.data.users]
    adapter.require([json.loads(line) for line in (Path(directory) / 'responses.jsonl').read_bytes().splitlines()] == ordered,
                    'Aggregate responses differ from durable records')
    summary = original.read_json(Path(directory) / 'fallback_error_summary.json')
    for key, value in (('users', len(ordered)), ('fallback_count', sum(r['fallback'] for r in ordered)),
                       ('invalid_response_count', sum(r['fallback'] and r['inference_error'] is None for r in ordered)),
                       ('inference_error_count', sum(r['inference_error'] is not None for r in ordered))):
        adapter.require(summary[key] == value, f'Final summary mismatch: {key}')
    if job.data.kind == 'OFFICIAL':
        calls = sum(r['generation'].get('model_generate_called') is True for r in ordered)
        verified = sum(r['generation'].get('generation_resolution_verified') is True for r in ordered)
        adapter.require(summary['actual_model_calls'] == calls == verified
                        == summary['sampling_verified_model_calls'], 'Final sampling evidence counts mismatch')
    manifest = original.read_json(Path(directory) / 'experiment_manifest.json')
    adapter.require(manifest['run_state'] == state and manifest['experiment'] == job.manifest
                    and manifest['preflight'] == report and state['summary'] == summary, 'Final manifest mismatch')
    result = validate_predictions(job, Path(directory) / 'predictions.csv')
    with (Path(directory) / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    adapter.require([r['ISIN'] for r in rows] == [isin for uid in job.data.users for isin in records[uid]['ranking']],
                    'Predictions differ from served response records')
    return result


def finalize(job, directory, state, records):
    directory = Path(directory)
    adapter.require(tuple(records) == job.data.users, 'Every user needs a terminal record')
    ordered = [records[u] for u in job.data.users]
    (directory / 'responses.jsonl').write_bytes(jsonl_bytes(ordered))
    with (directory / 'predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        writer.writerows((prediction_method(job), uid, rank, isin) for uid in job.data.users
                         for rank, isin in enumerate(records[uid]['ranking'], 1))
    summary = {'execution_kind': job.data.kind, 'users': len(ordered),
               'valid_response_count': sum(not r['fallback'] for r in ordered),
               'invalid_response_count': sum(r['fallback'] and r['inference_error'] is None for r in ordered),
               'inference_error_count': sum(r['inference_error'] is not None for r in ordered),
               'fallback_count': sum(r['fallback'] for r in ordered),
               'failures': [{'user_id': r['request']['user_id'], 'inference_error': r['inference_error'],
                             'failure_reason': r['failure_reason']} for r in ordered if r['fallback']],
               'actual_model_calls': 0 if job.data.kind == 'TEST ONLY' else sum(r['generation'].get('model_generate_called', False) for r in ordered),
               'sampling_verified_model_calls': sum(r['generation'].get('generation_resolution_verified') is True for r in ordered),
               'summed_generation_seconds': sum(r['generation'].get('seconds') or 0 for r in ordered),
               'generation_timing_missing_users': sum(r['generation'].get('seconds') is None for r in ordered),
               'input_tokens': sum(r['generation'].get('input_tokens') or 0 for r in ordered),
               'output_tokens': sum(r['generation'].get('output_tokens') or 0 for r in ordered),
               'token_count_missing_users': sum(r['generation'].get('input_tokens') is None
                                                or r['generation'].get('output_tokens') is None for r in ordered),
               'model_loading_seconds': sum(state['model_load_seconds']),
               'total_invocation_wall_seconds': sum(state['invocation_wall_seconds']),
               'elapsed_wall_seconds_since_first_inference_invocation':
                   (datetime.now(timezone.utc) - datetime.fromisoformat(state['first_inference_started_at_utc'])).total_seconds(),
               'wall_clock_scope': 'active invocation sum through loop completion; elapsed wall includes resume gaps; both exclude offline preparation/preflight and final archive creation',
               'ended_at_utc': utc()}
    cp.atomic_json(directory / 'fallback_error_summary.json', summary)
    state.update(status='COMPLETE', completed_users=len(ordered), last_error=None, summary=summary)
    state_write(directory, state)
    cp.atomic_json(directory / 'experiment_manifest.json', {'execution_kind': job.data.kind, 'experiment': job.manifest,
                   'run_state': state, 'preflight': original.read_json(directory / 'preflight.json')})
    cp.atomic_json(directory / 'artifact_inventory.json', {'execution_kind': job.data.kind, 'sha256': inventory(directory)})
    (directory / 'artifact_inventory.sha256').write_text(frozen.sha256_file(directory / 'artifact_inventory.json') + '\n')
    return verify_final(job, directory)


def execute(job, directory, snapshot_root, *, backend=None, confirmation=None, invocation='Python API'):
    directory, snapshot_root = Path(directory), Path(snapshot_root)
    adapter.require((job.data.kind == 'TEST ONLY') == (confirmation == 'TEST ONLY'), 'Real and TEST ONLY execution must remain separate')
    if job.data.kind == 'OFFICIAL':
        adapter.require(confirmation == CONFIRMATION, 'Explicit official run-confirmation setting required')
    adapter.require(not snapshot_root.resolve().is_relative_to(directory.resolve())
                    and not directory.resolve().is_relative_to(snapshot_root.resolve()), 'Keep local run and persistent store separate')
    with original.exclusive_run(directory), cp.persistent_writer(snapshot_root):
        snapshot_cache = {}
        state = verify_local_identity(job, directory)
        cp.inspect_store(snapshot_root, job.digest, directory)
        if state['status'] == 'COMPLETE':
            return verify_final(job, directory)
        report, rendered = verify_preflight(job, directory)
        if state['backend_metadata'] is not None:
            adapter.require(state['backend_metadata'] == report['backend_metadata']
                            and state['backend_metadata_sha256'] == report['backend_metadata_sha256'], 'Persisted backend mismatch')
        records = completed_records(job, directory, state, rendered)
        pending = [u for u in job.data.users if u not in records]
        started = time.perf_counter()
        state.setdefault('first_inference_started_at_utc', utc())
        state.update(status='INCOMPLETE', completed_users=len(records), last_error=None)
        state_write(directory, state)
        try:
            append_invocation(directory, {'event': 'START', 'started_at_utc': utc(), 'command': invocation,
                                         'execution_kind': job.data.kind, 'experiment_sha256': job.digest,
                                         'completed_users_before': len(records), 'pending_users': len(pending)})
            if pending:
                if backend is None:
                    adapter.require(job.data.kind == 'OFFICIAL', 'Synthetic execution needs an injected fake generator')
                    backend = load_backend(job, directory / 'environment_check.json')
                if job.data.kind == 'OFFICIAL':
                    adapter.require(isinstance(backend, sampling.HistoricalSamplingGenerator), 'Official execution requires the audited historical-sampling generator')
                diff = check_backend(job, backend.metadata)
                adapter.require(backend.metadata == report['backend_metadata'], 'Resume/preflight backend changed')
                if state['backend_metadata'] is not None:
                    adapter.require(state['backend_metadata'] == backend.metadata, 'Resume backend identity changed')
                state.update(backend_metadata=copy.deepcopy(backend.metadata),
                             backend_metadata_sha256=frozen.canonical_hash(backend.metadata))
                if not hasattr(backend, '_official_load_id'):
                    backend._official_load_id = uuid.uuid4().hex
                load_ids = state.setdefault('recorded_model_load_ids', [])
                if backend._official_load_id not in load_ids:
                    load_ids.append(backend._official_load_id)
                    state['model_load_seconds'].append(getattr(backend, 'load_seconds', 0.0))
                state_write(directory, state)
                append_invocation(directory, {'event': 'BACKEND_READY', 'at_utc': utc(), 'execution_kind': job.data.kind,
                                             'backend_metadata_sha256': state['backend_metadata_sha256'],
                                             'model_load_seconds': getattr(backend, 'load_seconds', None),
                                             'model_load_id': backend._official_load_id,
                                             'development_environment_differences': diff})
                for uid in pending:
                    request = request_for(job, uid)
                    cp.write_record(record_path(directory, 'attempts', uid),
                                    {'request': request, 'backend_metadata_sha256': state['backend_metadata_sha256'],
                                     'started_at_utc': utc(), 'status': 'STARTED'})
                    # Durable Drive marker BEFORE generate: restoration can never
                    # silently lose a started request and then repeat it.
                    cp.publish_locked(directory, snapshot_root, snapshot_cache)
                    record = original.completed_record(request, job.data.inputs[uid], backend,
                                                       state['backend_metadata_sha256'], job.data.kind == 'TEST ONLY')
                    if job.data.kind == 'OFFICIAL':
                        sampling.verify_evidence(record['generation'], sampling.expected_resolved(
                            job.reference['backend_metadata']['effective_generation_config']), inference_error=record['inference_error'])
                    cp.write_record(record_path(directory, 'responses', uid), record)
                    records[uid] = record
                    state['completed_users'] = len(records)
                    state_write(directory, state)
                    cp.publish_locked(directory, snapshot_root, snapshot_cache)
                    error = record['inference_error'] or ''
                    if 'RuntimeError' in error:
                        raise RuntimeError('Backend/runtime failure served once using frozen fallback; stop before further users and inspect evidence')
            elapsed = time.perf_counter() - started
            append_invocation(directory, {'event': 'LOOP_FINISHED', 'at_utc': utc(), 'seconds': elapsed,
                                         'execution_kind': job.data.kind, 'terminal_users': len(records)})
            state['invocation_wall_seconds'].append(elapsed)
            result = finalize(job, directory, state, {u: records[u] for u in job.data.users})
            cp.publish_locked(directory, snapshot_root, snapshot_cache)
            return result
        except BaseException as error:
            state.update(status='INCOMPLETE', completed_users=len(records), last_error=f'{type(error).__name__}: {error}')
            state['invocation_wall_seconds'].append(time.perf_counter() - started)
            append_invocation(directory, {'event': 'FAILED', 'at_utc': utc(), 'error': state['last_error'],
                                         'execution_kind': job.data.kind, 'terminal_users': len(records)})
            state_write(directory, state)
            # Persistence errors propagate. Never erase attempts, fabricate results
            # or continue to the next user after a failed durability boundary.
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('init', 'preflight', 'infer', 'validate', 'restore'))
    parser.add_argument('--candidate-dir', type=Path)
    parser.add_argument('--prepared-dir', type=Path)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--snapshot-root', type=Path)
    parser.add_argument('--confirm')
    args = parser.parse_args(argv)
    if args.command == 'restore':
        adapter.require(args.snapshot_root is not None, 'restore needs --snapshot-root')
        result = cp.restore(args.snapshot_root, args.run_dir)
    else:
        adapter.require(args.candidate_dir is not None and args.prepared_dir is not None, 'Provide artifact-only inputs')
        job = load_job(args.candidate_dir, args.prepared_dir)
        if args.command == 'init':
            result = initialize(job, args.run_dir)
        elif args.command == 'preflight':
            adapter.require(inspect_run(job, args.run_dir)['status'] == 'PREPARED', 'Preflight must precede attempts')
            backend = load_backend(job, args.run_dir / 'environment_check.json')
            result = preflight(job, args.run_dir, backend)
        elif args.command == 'infer':
            adapter.require(args.snapshot_root is not None, 'infer needs --snapshot-root')
            command = shlex.join([sys.executable, '-B', '-m', 'final_ranker_artem.runtime', *(sys.argv[1:] if argv is None else argv)])
            result = execute(job, args.run_dir, args.snapshot_root, confirmation=args.confirm, invocation=command)
        else:
            result = verify_final(job, args.run_dir)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()

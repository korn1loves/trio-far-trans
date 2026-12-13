"""Matched E runtime. No official cohort or official execution path is used."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import platform
import time

from ranker_artem import adapter as frozen, ranker, runtime as original
from final_ranker_artem import checkpoints as cp, runtime as shared
from . import data, environment, generation


METHOD = 'qwen3_4b_instruct_2507_latest_buy_reranker'
MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
CONFIRMATION = 'RUN DEV100 MODEL E V2'
ROOT = Path(__file__).resolve().parents[1]


def spec():
    value = original.read_json(Path(__file__).with_name('model_spec.json'))
    frozen.require(value['method'] == METHOD and value['model'] == MODEL and value['revision'] == REVISION
                   and value['generation'] == original.GENERATION
                   and value['experiment_revision'] == generation.POLICY
                   and value['generation_call_overrides'] == generation.CALL_OVERRIDES, 'Frozen E model settings changed')
    return value


def make_job(inputs, prompts, reference, source):
    frozen.require(inputs.kind in ('DEV E', 'TEST ONLY'), 'No official cohort accepted by E')
    frozen.require(tuple(prompts) == inputs.users and all(prompts[u] == ranker.build_prompt(inputs.inputs[u]) for u in inputs.users),
                   'E unrendered prompt must equal archived C')
    if inputs.kind == 'DEV E':
        frozen.require(len(inputs.users) == 100 and frozen.candidate_list_hash(inputs.users, inputs.inputs) == data.CANDIDATE_HASH,
                       'Require matched Dev100 candidate membership/order')
    else:
        frozen.require(all(u.startswith('SYNTHETIC-') for u in inputs.users), 'Synthetic users must be labelled')
    config = spec()
    details = {'method': METHOD, 'execution_kind': inputs.kind, 'model_spec': config,
               'experiment_revision': generation.POLICY,
               'comparison_decoding_matched': False,
               'historical_c_decoding_audit': 'Archived completed-run log evidences sampling overrides; greedy is not established. See GENERATION_AUDIT.md. C results are unchanged.',
               'native_model_configuration_differences_from_c': shared.differences(config['c_native_model_config'], config['native_model_config']),
               'input_identity': inputs.candidate_identity,
               'users': list(inputs.users), 'ordered_candidate_sha256': frozen.candidate_list_hash(inputs.users, inputs.inputs),
               'prompt_sha256_in_user_order': [frozen.canonical_hash(prompts[u]) for u in inputs.users],
               'source': source, 'reference_sha256': frozen.canonical_hash(reference)}
    manifest = {'status': 'PREPARED / E NOT RUN' if inputs.kind == 'DEV E' else 'TEST ONLY',
                'created_at_utc': shared.utc(), 'experiment': details,
                'experiment_sha256': frozen.canonical_hash(details), 'model_calls': 0, 'tokenization_performed': False}
    return shared.Job(inputs, prompts, manifest, {'backend_metadata': reference['backend_metadata'], 'model_spec': config})


def load_job(root):
    root = Path(root)
    inputs, prompts, _, reference = data.load_inputs(root / 'inputs')
    manifest = original.read_json(root / 'prepared/preparation_manifest.json')
    source = manifest['experiment']['source']
    for name, digest in source['source_sha256'].items():
        frozen.require(frozen.sha256_file(root / cp.safe_name(name)) == digest, f'E source changed: {name}')
    job = make_job(inputs, prompts, reference, source)
    frozen.require(job.manifest['experiment'] == manifest['experiment'] and job.digest == manifest['experiment_sha256'], 'E preparation identity mismatch')
    frozen.require((root / 'prepared/prompts.jsonl').read_bytes() == shared.jsonl_bytes(shared.prompt_records(job)), 'Prepared E prompts changed')
    job.manifest = manifest
    return job


class LocalGeneratorE(original.LocalGenerator):
    """E v2 uses explicit generate kwargs; seed/template/budget/validation stay frozen."""
    def __init__(self):
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
        from huggingface_hub import try_to_load_from_cache

        config = spec()
        frozen.require(torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(), 'Tesla T4 required')
        self.torch, self.device = torch, 'cuda'
        self._seed()
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        kwargs = {'revision': REVISION, 'local_files_only': True, 'trust_remote_code': False}
        for name, digest in config['metadata_file_sha256'].items():
            path = try_to_load_from_cache(MODEL, name, revision=REVISION)
            frozen.require(isinstance(path, str) and frozen.sha256_file(path) == digest, f'Pinned E metadata changed/missing: {name}')
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, **kwargs)
        self.model.to('cuda').eval()  # no device_map, offloading or quantization
        self.load_seconds = time.perf_counter() - started
        self.load_peak_allocated_bytes = torch.cuda.max_memory_allocated()
        self.load_peak_reserved_bytes = torch.cuda.max_memory_reserved()
        frozen.require(self.model.config._commit_hash == REVISION
                       and self.tokenizer.init_kwargs.get('_commit_hash') in (None, REVISION), 'E revision mismatch')
        frozen.require(frozen.canonical_hash(self.tokenizer.chat_template) == config['chat_template_sha256'], 'Native E template mismatch')
        frozen.require(all(p.device.type == 'cuda' and (not p.is_floating_point() or p.dtype == torch.float16)
                           for p in self.model.parameters()), 'E requires all model parameters on CUDA in FP16')
        frozen.require(not getattr(self.model, 'is_loaded_in_4bit', False) and not getattr(self.model, 'is_loaded_in_8bit', False)
                       and getattr(self.model.config, 'quantization_config', None) is None, 'Quantization forbidden')
        native = config['native_generation_config']
        frozen.require(self.tokenizer.pad_token_id == native['pad_token_id']
                       and self.model.generation_config.eos_token_id == native['eos_token_id'], 'Native E EOS/PAD mismatch')
        effective = dict(native, **config['generation'])
        self.generation_config = GenerationConfig(**effective)
        props = torch.cuda.get_device_properties(0)
        self.metadata = {'backend': 'transformers_qwen_E', 'model': MODEL, 'model_revision': REVISION,
                         'resolved_model_revision': self.model.config._commit_hash, 'tokenizer_revision': REVISION,
                         'tokenizer_class': type(self.tokenizer).__name__, 'chat_template_sha256': config['chat_template_sha256'],
                         'native_generation_config': native, 'effective_generation_config': self.generation_config.to_dict(),
                         'native_model_config': config['native_model_config'],
                         'torch_version': torch.__version__, 'transformers_version': transformers.__version__,
                         'optional_dependency_versions': {n: self._installed_version(n) for n in ('tokenizers', 'huggingface-hub', 'safetensors', 'numpy')},
                         'precision': 'float16', 'seed': 42, 'batch_size': 1, 'enable_thinking': False,
                         'native_non_thinking': True, 'context_limit': 8192, 'quantization': None, 'cpu_offloading': False,
                         'eval_mode': True, 'inference_mode': True, 'cudnn_deterministic': True,
                         'deterministic_algorithms_enforced': False,
                         'generation_policy': generation.POLICY,
                         'generation_call_kwargs': generation.CALL_OVERRIDES,
                         'preview_resolved_generation_config': generation.preview(self.model, self.generation_config, native),
                         'hardware': {'platform': platform.platform(), 'python': platform.python_version(),
                                      'machine': platform.machine(), 'device': 'cuda', 'gpu_name': props.name,
                                      'gpu_total_memory_bytes': props.total_memory, 'compute_capability': list(torch.cuda.get_device_capability()),
                                      'cuda_version': torch.version.cuda}}

    def generate(self, prompt):
        evidence = {'rendered_prompt': None, 'input_tokens': None, 'output_tokens': None,
                    'seconds': None, 'model_generate_called': False,
                    'peak_cuda_memory_allocated_bytes': None, 'peak_cuda_memory_reserved_bytes': None,
                    'generation_call_kwargs': copy.deepcopy(generation.CALL_OVERRIDES),
                    'generation_resolution_verified': False, 'generation_resolver_calls': 0}
        started = None
        try:
            rendered = self.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            evidence['rendered_prompt'] = rendered
            inputs = self.tokenizer(rendered, return_tensors='pt', add_special_tokens=False, truncation=False)
            n = inputs['input_ids'].shape[1]
            evidence['input_tokens'] = n
            if n + 512 > 8192:
                raise ValueError('Prompt plus 512 reserved output tokens exceeds 8192; candidates are never truncated')
            inputs = inputs.to(self.device)
            self._seed()
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()
            native = spec()['native_generation_config']
            evidence['pre_call_resolved_generation_config'] = generation.preview(self.model, self.generation_config, native)
            started = time.perf_counter()
            with generation.verify_actual_resolution(self.model, evidence, native), self.torch.inference_mode():
                evidence['model_generate_called'] = True
                outputs = self.model.generate(**inputs, generation_config=self.generation_config, **generation.CALL_OVERRIDES)
            if not evidence['generation_resolution_verified']:
                raise RuntimeError('model.generate bypassed the verified generation-config resolver; stop')
            self.torch.cuda.synchronize()
            evidence['seconds'] = time.perf_counter() - started
            evidence['peak_cuda_memory_allocated_bytes'] = self.torch.cuda.max_memory_allocated()
            evidence['peak_cuda_memory_reserved_bytes'] = self.torch.cuda.max_memory_reserved()
            tokens = outputs[0, n:]
            evidence['output_tokens'] = len(tokens)
            frozen.require(n + len(tokens) <= 8192 and len(tokens) <= 512, 'Backend exceeded fixed generation budget')
            return dict(evidence, text=self.tokenizer.decode(tokens, skip_special_tokens=True))
        except (ValueError, RuntimeError, TimeoutError) as error:
            if started is not None and evidence['seconds'] is None:
                evidence['seconds'] = time.perf_counter() - started
            self.torch.cuda.empty_cache()
            raise original.GenerationFailure(f'{type(error).__name__}: {error}', evidence) from error


def check_backend(job, metadata):
    if job.data.kind == 'TEST ONLY':
        frozen.require(metadata.get('backend') == 'fake_test_not_model', 'Fake backend required for TEST ONLY')
        return
    config = job.reference['model_spec']
    frozen.require(metadata.get('generation_policy') == generation.POLICY
                   and metadata.get('generation_call_kwargs') == generation.CALL_OVERRIDES, 'E v2 call policy missing')
    for key, value in {'model': MODEL, 'model_revision': REVISION, 'tokenizer_revision': REVISION,
                       'resolved_model_revision': REVISION, 'chat_template_sha256': config['chat_template_sha256'],
                       'precision': 'float16', 'seed': 42, 'batch_size': 1, 'context_limit': 8192,
                       'enable_thinking': False, 'native_non_thinking': True, 'quantization': None,
                       'cpu_offloading': False, 'eval_mode': True, 'inference_mode': True}.items():
        frozen.require(metadata.get(key) == value, f'E backend setting mismatch: {key}')
    expected = dict(config['generation'], **{k: config['native_generation_config'][k] for k in ('bos_token_id', 'eos_token_id', 'pad_token_id')})
    for key, value in expected.items():
        frozen.require(metadata['effective_generation_config'][key] == value, f'E generation setting mismatch: {key}')
    frozen.require(metadata['hardware']['gpu_name'] == 'Tesla T4' and metadata['hardware']['device'] == 'cuda', 'E requires Tesla T4')


def initialize(job, directory):
    path = Path(directory)
    frozen.require((path.name.startswith('dev100_e_') and path.name.endswith('_v2'))
                   if job.data.kind == 'DEV E' else path.name.startswith('TEST_ONLY_E'),
                   'Use a fresh physically separate dev100_e_*_v2 run directory')
    return shared.initialize(job, path)


def inspect(job, directory):
    state = shared.verify_local_identity(job, directory)
    if (Path(directory) / 'smoke/attempt.json').exists() and not (Path(directory) / 'smoke/response.json').exists():
        raise shared.UncertainAttempt('Uncertain synthetic smoke attempt; stop without regeneration')
    if not (Path(directory) / 'preflight.json').exists():
        frozen.require(not any((Path(directory) / 'attempts').iterdir()), 'Development attempts without preflight')
        return state, {}, {}
    report = original.read_json(Path(directory) / 'preflight.json')
    frozen.require(state.get('preflight_sha256') == frozen.sha256_file(Path(directory) / 'preflight.json')
                   and report['experiment_sha256'] == job.digest, 'E preflight checksum/identity mismatch')
    if job.data.kind == 'DEV E':
        frozen.require(frozen.sha256_file(Path(directory) / 'smoke/response.json') == report['synthetic_smoke']['response_sha256'],
                       'Synthetic smoke record changed')
        smoke_record = cp.read_record(Path(directory) / 'smoke/response.json')
        generation.verify_evidence(smoke_record['generation'], job.reference['model_spec']['native_generation_config'])
    check_backend(job, report['backend_metadata'])
    frozen.require(state['backend_metadata'] == report['backend_metadata']
                   and state['backend_metadata_sha256'] == report['backend_metadata_sha256'], 'E persisted backend mismatch')
    raw = (Path(directory) / 'rendered_prompts.jsonl').read_bytes()
    frozen.require(data.sha(raw) == report['rendered_prompts_sha256'], 'E rendered prompt checksum mismatch')
    rows = [json.loads(line) for line in raw.splitlines()]
    frozen.require([r['user_id'] for r in rows] == list(job.data.users), 'E rendered order mismatch')
    rendered = {r['user_id']: r for r in rows}
    records = shared.completed_records(job, directory, state, rendered)
    if job.data.kind == 'DEV E':
        for record in records.values():
            generation.verify_evidence(record['generation'], job.reference['model_spec']['native_generation_config'])
    return state, report, records


def restore(store, directory):
    result = cp.restore(store, directory)
    for folder in ('attempts', 'responses'):
        (Path(directory) / folder).mkdir(exist_ok=True)
    return result


def inspect_store(job, store, directory):
    inventory = cp.inspect_store(store, job.digest, directory)
    if inventory is not None:
        for name, digest in inventory['sha256'].items():
            if name.startswith('smoke/'):
                path = Path(directory) / cp.safe_name(name)
                frozen.require(path.is_file() and frozen.sha256_file(path) == digest,
                               'Local smoke ledger is behind/differs from persistent evidence; restore latest, never retry')
    return inventory


def publish(directory, store, state, cache, phase='inference'):
    started = time.perf_counter()
    name = cp.publish_locked(directory, store, cache)
    seconds = time.perf_counter() - started
    state.setdefault('checkpoint_seconds' if phase == 'inference' else 'preflight_checkpoint_seconds', []).append(seconds)
    shared.append_invocation(directory, {'event': 'CHECKPOINT', 'snapshot': name, 'seconds': seconds,
                                         'execution_kind': state['execution_kind'], 'phase': phase})
    shared.state_write(directory, state)


def save_preflight(job, directory, backend, rendered, lengths, smoke):
    check_backend(job, backend.metadata)
    rows = [{'user_id': u, 'rendered_prompt': rendered[u], 'input_tokens': lengths[u],
             'context_overflow': lengths[u] + 512 > 8192} for u in job.data.users]
    (Path(directory) / 'rendered_prompts.jsonl').write_bytes(shared.jsonl_bytes(rows))
    report = {'experiment_sha256': job.digest, 'execution_kind': job.data.kind,
              'backend_metadata': backend.metadata, 'backend_metadata_sha256': frozen.canonical_hash(backend.metadata),
              'differences_from_c': shared.differences(job.reference['backend_metadata'], backend.metadata),
              'context_overflow_users': sum(r['context_overflow'] for r in rows), 'max_input_tokens': max(lengths.values()),
              'rendered_prompts_sha256': frozen.sha256_file(Path(directory) / 'rendered_prompts.jsonl'), 'synthetic_smoke': smoke}
    cp.atomic_json(Path(directory) / 'preflight.json', report)
    state = shared.verify_local_identity(job, directory)
    state.update(preflight_sha256=frozen.sha256_file(Path(directory) / 'preflight.json'),
                 backend_metadata=copy.deepcopy(backend.metadata), backend_metadata_sha256=frozen.canonical_hash(backend.metadata))
    shared.state_write(directory, state)
    return report


def render_prompts(job, backend):
    rendered, lengths = {}, {}
    for uid in job.data.users:
        text = backend.tokenizer.apply_chat_template([{'role': 'user', 'content': job.prompts[uid]}],
                                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
        rendered[uid] = text
        lengths[uid] = len(backend.tokenizer(text, add_special_tokens=False, truncation=False)['input_ids'])
    return rendered, lengths


def preflight(job, directory, store, backend, tokenized=None):
    """Tokenize dev prompts; generate only on an isolated synthetic smoke input."""
    frozen.require(job.data.kind == 'DEV E', 'Real smoke requires Dev100 E')
    check_backend(job, backend.metadata)
    directory, store = Path(directory), Path(store)
    with original.exclusive_run(directory), cp.persistent_writer(store):
        state, report, _ = inspect(job, directory)
        inspect_store(job, store, directory)
        if report:
            frozen.require(report['backend_metadata'] == backend.metadata, 'Preflight backend changed on resume')
            return report  # never regenerate completed smoke
        frozen.require(state['status'] == 'PREPARED', 'Smoke preflight must precede development inference')
        rendered, lengths = render_prompts(job, backend) if tokenized is None else tokenized
        frozen.require(tuple(rendered) == tuple(lengths) == job.data.users, 'Token-length check order mismatch')
        # Synthetic longest-budget input: no real user, asset or label is used.
        def smoke_item(padding):
            return frozen.RankerInput(data.CUTOFF, tuple(frozen.Candidate(
                f'SYNTHETIC-E-{i:04d}', 'Synthetic smoke ' + ' x' * padding, '2021-01-01',
                1 if i < 3 else 0, '2021-05-31' if i < 3 else None, 1) for i in range(50)))
        low, high, chosen = 0, 200, None
        while low <= high:
            middle = (low + high) // 2
            item = smoke_item(middle)
            prompt = ranker.build_prompt(item)
            chat = backend.tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                         add_generation_prompt=True, enable_thinking=False)
            n = len(backend.tokenizer(chat, add_special_tokens=False, truncation=False)['input_ids'])
            if n + 512 <= 8192:
                chosen, low = (item, prompt, n), middle + 1
            else:
                high = middle - 1
        frozen.require(chosen is not None, 'Synthetic smoke cannot fit fixed context')
        item, prompt, n = chosen
        smoke_dir = directory / 'smoke'
        smoke_dir.mkdir(exist_ok=True)
        cache = {}
        if not (smoke_dir / 'response.json').exists():
            cp.write_record(smoke_dir / 'attempt.json', {'status': 'SYNTHETIC SMOKE STARTED', 'experiment_sha256': job.digest,
                                                        'prompt': prompt, 'input_tokens': n})
            publish(directory, store, state, cache, phase='synthetic_preflight')
            request = {'user_id': 'SYNTHETIC-SMOKE', 'prompt': prompt, 'experiment_sha256': job.digest}
            record = original.completed_record(request, item, backend, frozen.canonical_hash(backend.metadata), False)
            cp.write_record(smoke_dir / 'response.json', record)
            publish(directory, store, state, cache, phase='synthetic_preflight')
        record = cp.read_record(smoke_dir / 'response.json')
        frozen.require(record['inference_error'] is None, 'Synthetic GPU smoke failed; stop without changing settings')
        generation.verify_evidence(record['generation'], job.reference['model_spec']['native_generation_config'])
        expected = ranker.response_or_fallback(item, record['raw_response'])
        frozen.require(record['request']['prompt'] == prompt and all(record[k] == value for k, value in expected.items()),
                       'Synthetic smoke validation mismatch')
        frozen.require(record['backend_metadata_sha256'] == frozen.canonical_hash(backend.metadata), 'Completed smoke backend changed')
        smoke = {'scope': 'SYNTHETIC SMOKE ONLY; excluded from Dev100 metrics/calls', 'input_tokens': n,
                 'valid_output': not record['fallback'], 'generation': record['generation'],
                 'response_sha256': frozen.sha256_file(smoke_dir / 'response.json'),
                 'limitation': 'native EOS may stop before 512 output tokens; full official feasibility remains a separate team decision'}
        result = save_preflight(job, directory, backend, rendered, lengths, smoke)
        publish(directory, store, shared.verify_local_identity(job, directory), cache, phase='synthetic_preflight')
        return result


def method(job):
    return METHOD if job.data.kind == 'DEV E' else 'TEST ONLY::' + METHOD


def verify_complete(job, directory):
    state, report, records = inspect(job, directory)
    frozen.require(state['status'] == 'COMPLETE' and tuple(records) == job.data.users, 'E run is not complete')
    raw = (Path(directory) / 'artifact_inventory.json').read_bytes()
    frozen.require((Path(directory) / 'artifact_inventory.sha256').read_text().strip() == data.sha(raw)
                   and json.loads(raw)['sha256'] == shared.inventory(directory), 'E final inventory mismatch')
    with (Path(directory) / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        frozen.require(reader.fieldnames == ['method', 'user_id', 'rank', 'ISIN'], 'E CSV header mismatch')
        rows = list(reader)
    expected = [{'method': method(job), 'user_id': u, 'rank': str(rank), 'ISIN': isin}
                for u in job.data.users for rank, isin in enumerate(records[u]['ranking'], 1)]
    frozen.require(rows == expected, 'E predictions differ from durable served records')
    return state, report, records


def finalize(job, directory, state, records):
    directory = Path(directory)
    ordered = [records[u] for u in job.data.users]
    (directory / 'responses.jsonl').write_bytes(shared.jsonl_bytes(ordered))
    with (directory / 'predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        writer.writerows((method(job), u, rank, isin) for u in job.data.users for rank, isin in enumerate(records[u]['ranking'], 1))
    summary = {'execution_kind': job.data.kind, 'users': len(ordered),
               'valid_responses': sum(not r['fallback'] for r in ordered),
               'invalid_responses': sum(r['fallback'] and r['inference_error'] is None for r in ordered),
               'fallback_count': sum(r['fallback'] for r in ordered),
               'fallback_rate': sum(r['fallback'] for r in ordered) / len(ordered),
               'inference_errors': sum(r['inference_error'] is not None for r in ordered),
               'actual_model_calls': 0 if job.data.kind == 'TEST ONLY' else sum(r['generation'].get('model_generate_called', False) for r in ordered),
               'generation_seconds': sum(r['generation'].get('seconds') or 0 for r in ordered),
               'loading_seconds': sum(state['model_load_seconds']), 'active_wall_seconds': sum(state['invocation_wall_seconds']),
               'checkpoint_seconds': sum(state.get('checkpoint_seconds', [])),
               'preflight_checkpoint_seconds': sum(state.get('preflight_checkpoint_seconds', [])),
               'checkpoint_timing_scope': 'measured inference attempt/response snapshots; excludes final publication and separately recorded smoke',
               'input_tokens': sum(r['generation'].get('input_tokens') or 0 for r in ordered),
               'output_tokens': sum(r['generation'].get('output_tokens') or 0 for r in ordered),
               'missing_measurement_users': sum(r['generation'].get('seconds') is None or r['generation'].get('input_tokens') is None
                                                or r['generation'].get('output_tokens') is None for r in ordered),
               'gpu_memory_measurement_missing_users': sum(r['generation'].get('peak_cuda_memory_allocated_bytes') is None
                                                          or r['generation'].get('peak_cuda_memory_reserved_bytes') is None for r in ordered),
               'peak_allocated_bytes': max((r['generation'].get('peak_cuda_memory_allocated_bytes') or 0 for r in ordered), default=0),
               'peak_reserved_bytes': max((r['generation'].get('peak_cuda_memory_reserved_bytes') or 0 for r in ordered), default=0),
               'ended_at_utc': shared.utc(), 'first_inference_started_at_utc': state['first_inference_started_at_utc']}
    from datetime import datetime, timezone
    summary['elapsed_wall_seconds'] = (datetime.now(timezone.utc) - datetime.fromisoformat(state['first_inference_started_at_utc'])).total_seconds()
    summary['end_to_end_wall_seconds'] = (datetime.now(timezone.utc) - datetime.fromisoformat(state['created_at_utc'])).total_seconds()
    summary['end_to_end_scope'] = 'run initialization through terminal finalization, including loading/smoke/preflight/manual pauses/resume gaps; excludes offline packaging and results export'
    summary['timing_scope'] = 'active inference invocations include checkpoint overhead; elapsed includes resume gaps; smoke/preflight and final packaging are separate'
    smoke = original.read_json(directory / 'preflight.json')['synthetic_smoke']
    summary['synthetic_smoke'] = smoke
    summary['loading_peak_allocated_bytes'] = max(state.get('loading_peak_allocated_bytes', [0]))
    summary['loading_peak_reserved_bytes'] = max(state.get('loading_peak_reserved_bytes', [0]))
    for short, key in (('allocated', 'peak_cuda_memory_allocated_bytes'), ('reserved', 'peak_cuda_memory_reserved_bytes')):
        summary[f'peak_dev_{short}_bytes'] = summary[f'peak_{short}_bytes']
        summary[f'peak_{short}_bytes'] = max(summary[f'peak_{short}_bytes'], smoke.get('generation', {}).get(key) or 0,
                                              summary[f'loading_peak_{short}_bytes'])
    cp.atomic_json(directory / 'runtime_summary.json', summary)
    state.update(status='COMPLETE', completed_users=len(ordered), last_error=None)
    shared.state_write(directory, state)
    cp.atomic_json(directory / 'experiment_manifest.json', {'preparation': job.manifest, 'state': state,
                                                          'runtime_summary': summary, 'preflight': original.read_json(directory / 'preflight.json')})
    cp.atomic_json(directory / 'artifact_inventory.json', {'execution_kind': job.data.kind, 'sha256': shared.inventory(directory)})
    (directory / 'artifact_inventory.sha256').write_text(frozen.sha256_file(directory / 'artifact_inventory.json') + '\n')
    verify_complete(job, directory)
    return summary


def execute(job, directory, store, backend, *, confirmation, invocation='Python API'):
    frozen.require(confirmation == ('TEST ONLY' if job.data.kind == 'TEST ONLY' else CONFIRMATION), 'Explicit E inference confirmation required')
    directory, store = Path(directory), Path(store)
    frozen.require(not directory.resolve().is_relative_to(store.resolve()) and not store.resolve().is_relative_to(directory.resolve()),
                   'Separate E local run and persistent store')
    with original.exclusive_run(directory), cp.persistent_writer(store):
        state, report, records = inspect(job, directory)
        inspect_store(job, store, directory)
        if state['status'] == 'COMPLETE':
            verify_complete(job, directory)
            return original.read_json(directory / 'runtime_summary.json')
        frozen.require(bool(report), 'Complete native token checks and synthetic smoke preflight first')
        if job.data.kind == 'DEV E':
            frozen.require(isinstance(backend, LocalGeneratorE), 'DEV E requires the pinned E backend')
        check_backend(job, backend.metadata)
        frozen.require(backend.metadata == report['backend_metadata'], 'E resume backend changed')
        pending = [u for u in job.data.users if u not in records]
        started = time.perf_counter()
        state.setdefault('first_inference_started_at_utc', shared.utc())
        state.update(status='INCOMPLETE', last_error=None)
        import uuid
        if not hasattr(backend, '_e_load_id'):
            backend._e_load_id = uuid.uuid4().hex
        ids = state.setdefault('recorded_model_load_ids', [])
        if backend._e_load_id not in ids:
            ids.append(backend._e_load_id)
            state['model_load_seconds'].append(getattr(backend, 'load_seconds', 0.0))
            state.setdefault('loading_peak_allocated_bytes', []).append(getattr(backend, 'load_peak_allocated_bytes', 0))
            state.setdefault('loading_peak_reserved_bytes', []).append(getattr(backend, 'load_peak_reserved_bytes', 0))
        shared.state_write(directory, state)
        cache = {}
        try:
            shared.append_invocation(directory, {'event': 'START', 'at_utc': shared.utc(), 'command': invocation,
                                                 'execution_kind': job.data.kind, 'pending_users': len(pending)})
            for uid in pending:
                request = shared.request_for(job, uid)
                cp.write_record(shared.record_path(directory, 'attempts', uid),
                                {'request': request, 'backend_metadata_sha256': state['backend_metadata_sha256'], 'started_at_utc': shared.utc()})
                publish(directory, store, state, cache)
                record = original.completed_record(request, job.data.inputs[uid], backend, state['backend_metadata_sha256'], job.data.kind == 'TEST ONLY')
                cp.write_record(shared.record_path(directory, 'responses', uid), record)
                records[uid] = record
                state['completed_users'] = len(records)
                shared.state_write(directory, state)
                publish(directory, store, state, cache)
                if 'RuntimeError' in (record['inference_error'] or ''):
                    raise RuntimeError('E backend failure: one frozen error fallback retained; stop before further users')
            state['invocation_wall_seconds'].append(time.perf_counter() - started)
            summary = finalize(job, directory, state, records)
            cp.publish_locked(directory, store, cache)  # final publication excluded from timing to avoid self-measurement loops
            return summary
        except BaseException as error:
            state.update(status='INCOMPLETE', last_error=f'{type(error).__name__}: {error}', completed_users=len(records))
            state['invocation_wall_seconds'].append(time.perf_counter() - started)
            shared.append_invocation(directory, {'event': 'FAILED', 'error': state['last_error'], 'execution_kind': job.data.kind})
            shared.state_write(directory, state)
            raise

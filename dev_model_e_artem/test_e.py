"""E tests: isolated fake generators, small metadata stubs, June-only integration."""
from __future__ import annotations

import ast
from contextlib import ExitStack, nullcontext
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ranker_artem import adapter as frozen, ranker, runtime as original
from final_ranker_artem import checkpoints as cp, runtime as shared
from . import bundle, data, environment, evaluate, runtime, generation, history


def synthetic(count=3):
    users = tuple(f'SYNTHETIC-E-USER-{i}' for i in range(count))
    ids = tuple(f'SYNTHETIC-E-ASSET-{i:04d}' for i in range(60))
    item = frozen.RankerInput(data.CUTOFF, tuple(frozen.Candidate(i, 'Synthetic E', '2020-01-01', 0, None, 1) for i in ids[:50]))
    inputs = shared.Inputs(users, {u: item for u in users}, ids, 'TEST ONLY', {'status': 'TEST ONLY'})
    truth = {u: [ids[20]] if u == users[0] else [] for u in users}
    rankings = {u: list(ids[:10]) for u in users}
    metrics = frozen.starter.aggregate([{'relevant_count': len(truth[u]), 'ndcg_at_10': frozen.starter.ndcg10(rankings[u], set(truth[u]))} for u in users])
    evaluation = {'scope': 'TEST ONLY', 'users': list(users), 'truth': truth, 'c_rankings': rankings, 'c_metrics': metrics}
    raw = json.dumps(evaluation).encode()
    source = {'implementation_commit': 'TEST ONLY', 'source_sha256': {}, 'evaluation_sha256': data.sha(raw)}
    job = runtime.make_job(inputs, {u: ranker.build_prompt(item) for u in users}, {'backend_metadata': {'backend': 'fake_test_not_model', 'version': 1}}, source)
    return job, raw


class Fake:
    metadata = {'backend': 'fake_test_not_model', 'version': 1}
    load_seconds = 0.1

    def __init__(self, actions=()):
        self.actions, self.calls = iter(actions), []

    def generate(self, prompt):
        self.calls.append(prompt)
        action = next(self.actions, None)
        if isinstance(action, BaseException):
            raise action
        ids = [r['ISIN'] for r in json.loads(prompt.split('\n', 1)[1])['candidate_assets']]
        text = json.dumps(ids[20:30]) if action is None else action
        return {'text': text, 'rendered_prompt': 'TEST E\n' + prompt, 'input_tokens': 100, 'output_tokens': 20,
                'seconds': 0.001, 'model_generate_called': False,
                'peak_cuda_memory_allocated_bytes': None, 'peak_cuda_memory_reserved_bytes': None}


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='TEST_ONLY_E_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / 'TEST_ONLY_E_RUN'
        self.store = self.root / 'TEST_ONLY_E_STORE'
        self.job, self.eval_bytes = synthetic()
        runtime.initialize(self.job, self.run)
        self.fake = Fake()
        runtime.save_preflight(self.job, self.run, self.fake,
                               {u: 'TEST E\n' + self.job.prompts[u] for u in self.job.data.users},
                               {u: 100 for u in self.job.data.users}, {'status': 'TEST ONLY'})

    def execute(self, fake=None):
        return runtime.execute(self.job, self.run, self.store, fake or self.fake, confirmation='TEST ONLY')

    def test_native_spec_and_matched_greedy_settings(self):
        spec = runtime.spec()
        self.assertEqual(len(spec['revision']), 40)
        self.assertEqual(spec['generation'], original.GENERATION)
        self.assertEqual(spec['execution']['precision'], 'float16')
        self.assertEqual(spec['native_generation_config']['bos_token_id'], 151643)
        self.assertEqual(spec['native_generation_config']['eos_token_id'], [151645, 151643])
        self.assertTrue(spec['native_non_thinking'])

    def test_all_prompts_delegate_to_frozen_c(self):
        self.assertTrue(all(self.job.prompts[u] == ranker.build_prompt(self.job.data.inputs[u]) for u in self.job.data.users))

    def test_complete_replay_and_original_fallback_policy(self):
        summary = self.execute(Fake(['not JSON', TimeoutError('TEST timeout')]))
        self.assertEqual((summary['valid_responses'], summary['invalid_responses'], summary['inference_errors'], summary['fallback_count']), (1, 1, 1, 2))
        first = cp.read_record(shared.record_path(self.run, 'responses', self.job.data.users[0]))
        self.assertEqual(first['ranking'], ranker.control_a(self.job.data.inputs[self.job.data.users[0]]))
        fake = Fake()
        self.execute(fake)
        self.assertEqual(fake.calls, [])

    def test_completed_results_are_test_only_and_metrics_are_paired(self):
        self.execute()
        labels = self.root / 'TEST_ONLY_LABELS.json'
        labels.write_bytes(self.eval_bytes)
        comparison = evaluate.export(self.job, self.run, labels, self.root / 'TEST_ONLY_COMPARISON')
        self.assertEqual(comparison['status'], 'TEST ONLY')
        self.assertEqual((comparison['improved_users'], comparison['worsened_users'], comparison['tied_users']), (1, 0, 2))
        self.assertEqual(comparison['selection']['decision'], 'RETAIN_C')
        result = evaluate.results_archive(self.job, self.run, self.root / 'TEST_ONLY_COMPARISON', self.root / 'TEST_ONLY_RESULTS.zip')
        self.assertEqual(len(result['sha256']), 64)

    def test_no_truth_or_official_pipeline_access_during_inference(self):
        with ExitStack() as stack:
            for obj, name in ((frozen, 'load_experiment'), (frozen.starter, 'load_data'), (frozen.starter, 'ndcg10'),
                              (shared, 'load_candidates'), (shared, 'execute'), (data, 'development_truth')):
                stack.enter_context(patch.object(obj, name, side_effect=AssertionError('Forbidden inference access')))
            stack.enter_context(patch.dict(sys.modules, {'torch': None, 'transformers': None}))
            self.execute()

    def test_uncertain_attempt_cannot_be_retried_or_completed(self):
        with self.assertRaises(KeyboardInterrupt):
            self.execute(Fake([KeyboardInterrupt()]))
        fake = Fake()
        with self.assertRaises(shared.UncertainAttempt):
            self.execute(fake)
        self.assertEqual(fake.calls, [])
        self.assertFalse((self.run / 'predictions.csv').exists())
        restored = self.root / 'TEST_ONLY_E_RESTORED'
        runtime.restore(self.store, restored)
        with self.assertRaises(shared.UncertainAttempt):
            runtime.inspect(self.job, restored)

    def test_uncertain_smoke_stops_even_before_preflight(self):
        (self.run / 'smoke').mkdir()
        cp.write_record(self.run / 'smoke/attempt.json', {'status': 'TEST ONLY'})
        with self.assertRaisesRegex(shared.UncertainAttempt, 'smoke'):
            runtime.inspect(self.job, self.run)

    def test_persistent_smoke_ledger_cannot_be_rolled_back(self):
        (self.run / 'smoke').mkdir()
        path = self.run / 'smoke/attempt.json'
        cp.write_record(path, {'status': 'TEST ONLY smoke attempt'})
        with original.exclusive_run(self.run), cp.persistent_writer(self.store):
            cp.publish_locked(self.run, self.store)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'smoke ledger is behind'):
            runtime.inspect_store(self.job, self.store, self.run)

    def test_global_runtime_failure_stops_after_one_error_fallback(self):
        fake = Fake([RuntimeError('TEST GPU lost')])
        with self.assertRaisesRegex(RuntimeError, 'stop before further users'):
            self.execute(fake)
        self.assertEqual(len(fake.calls), 1)
        self.assertFalse((self.run / 'predictions.csv').exists())

    def test_persistence_failure_prevents_generation(self):
        with patch.object(cp, 'publish_locked', side_effect=OSError('TEST disk error')), self.assertRaises(OSError):
            self.execute()
        self.assertEqual(self.fake.calls, [])

    def test_corrupted_response_and_preflight_rejected(self):
        self.execute()
        path = shared.record_path(self.run, 'responses', self.job.data.users[0])
        payload = original.read_json(path)
        payload['payload']['ranking'].reverse()
        cp.atomic_json(path, payload)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            runtime.inspect(self.job, self.run)

    def test_pending_resume_uses_only_unattempted_users(self):
        second = shared.record_path(self.run, 'attempts', self.job.data.users[1])
        write = cp.write_record
        def stop(path, value):
            if Path(path) == second:
                raise KeyboardInterrupt()
            write(path, value)
        with patch.object(cp, 'write_record', side_effect=stop), self.assertRaises(KeyboardInterrupt):
            self.execute()
        fake = Fake()
        self.execute(fake)
        self.assertEqual(len(fake.calls), 2)

    def test_concurrent_writer_and_mixed_confirmations_rejected(self):
        with original.exclusive_run(self.run), self.assertRaises(ValueError):
            self.execute()
        with self.assertRaises(ValueError):
            runtime.execute(self.job, self.run, self.store, self.fake, confirmation=runtime.CONFIRMATION)

    def test_evaluation_requires_complete_run_and_unchanged_truth(self):
        path = self.root / 'TEST_ONLY_EVAL.json'
        path.write_bytes(self.eval_bytes)
        with self.assertRaises(ValueError):
            evaluate.export(self.job, self.run, path, self.root / 'TEST_ONLY_EVAL_OUTPUT')
        self.execute()
        path.write_bytes(self.eval_bytes + b' ')
        with self.assertRaisesRegex(ValueError, 'truth artifact changed'):
            evaluate.export(self.job, self.run, path, self.root / 'TEST_ONLY_EVAL_OUTPUT')


class IntegrationSynthetic(unittest.TestCase):
    def test_complete_matched_synthetic_100_user_run(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_E_100_') as directory:
            root = Path(directory)
            job, _ = synthetic(100)
            run, store, fake = root / 'TEST_ONLY_E_RUN', root / 'TEST_ONLY_E_STORE', Fake()
            runtime.initialize(job, run)
            runtime.save_preflight(job, run, fake, {u: 'TEST E\n' + job.prompts[u] for u in job.data.users},
                                   {u: 100 for u in job.data.users}, {'status': 'TEST ONLY'})
            summary = runtime.execute(job, run, store, fake, confirmation='TEST ONLY')
            self.assertEqual((summary['users'], summary['actual_model_calls']), (100, 0))
            self.assertEqual(len(fake.calls), 100)
            self.assertEqual(len((run / 'predictions.csv').read_bytes().splitlines()), 1001)
            self.assertIn(b'TEST ONLY::', (run / 'predictions.csv').read_bytes())
            self.assertGreaterEqual(summary['checkpoint_seconds'], 0)
            restored = root / 'TEST_ONLY_E_RESTORED'
            runtime.restore(store, restored)
            runtime.verify_complete(job, restored)


class PolicyTests(unittest.TestCase):
    def test_strict_selection_and_team_gate(self):
        self.assertEqual(evaluate.selection(data.C_SCORE, valid=True)['decision'], 'RETAIN_C')
        self.assertEqual(evaluate.selection(data.C_SCORE + 1e-8, valid=False)['decision'], 'RETAIN_C')
        self.assertEqual(evaluate.selection(data.C_SCORE + 1e-8, valid=True, feasible=False)['decision'], 'RETAIN_C')
        result = evaluate.selection(data.C_SCORE + 1e-8, valid=True, feasible=True)
        self.assertEqual(result['decision'], 'TEAM_REVIEW_REQUIRED')
        self.assertFalse(result['automatic_official_model_replacement'])

    def test_pip_plan_cannot_replace_torch_cuda_or_nvidia(self):
        for name in ('torch', 'triton', 'nvidia-cudnn-cu12', 'cuda-runtime'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                environment.validate_plan({'install': [{'metadata': {'name': name}}]})
        self.assertEqual(environment.validate_plan({'install': [{'metadata': {'name': 'transformers'}}]}), ['transformers'])

    def test_pip_guard_stops_before_installation(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_E_PIP_') as directory:
            def dry_run(command, **kwargs):
                path = Path(command[command.index('--report') + 1])
                path.write_text(json.dumps({'install': [{'metadata': {'name': 'torch'}}]}))
            with patch.object(environment, 'versions', return_value={'torch': '2.8.0+cu126'}), \
                    patch.object(environment.subprocess, 'run', side_effect=dry_run) as pip, self.assertRaises(ValueError):
                environment.setup('TEST ONLY requirements', directory, install=True)
            self.assertEqual(pip.call_count, 1)

    def test_package_mismatches_are_reported_without_importing_torch(self):
        reference = {'backend_metadata': {'hardware': {'python': '3.13.16'}, 'torch_version': '2.14.1+cu130',
                                         'transformers_version': '4.57.6', 'optional_dependency_versions': {}}}
        current = {'python': '3.12.0', 'torch': '2.8.0+cu126', 'transformers': '4.57.6',
                   'tokenizers': '0.22.2', 'huggingface-hub': '0.36.2', 'safetensors': '0.5.0', 'numpy': '2.0.0'}
        with patch.object(environment, 'versions', return_value=current), patch.dict(sys.modules, {'torch': None}):
            report = environment.check(reference)
        self.assertEqual(report['blockers'], [])
        self.assertIn('torch', report['differences_from_c'])

    def test_notebook_syntax_numbering_and_both_generation_gates(self):
        notebook = original.read_json(Path(__file__).with_name('Colab_E_v2.ipynb'))
        code = {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
        self.assertEqual(set(code), {f'c{i}' for i in range(1, 13)})
        for name, value in code.items():
            compile(value, name, 'exec')
        self.assertIn('RUN_SYNTHETIC_SMOKE = False', code['c8'])
        self.assertIn("CONFIRM_E = ''", code['c9'])
        calls = [node for i in range(1, 8) for node in ast.walk(ast.parse(code[f'c{i}'])) if isinstance(node, ast.Call)]
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr in ('generate', 'execute', 'preflight') for n in calls))

    def test_cli_help_needs_no_ml_libraries(self):
        script = "import sys; sys.modules.update({'torch':None,'transformers':None}); from dev_model_e_artem import bundle; bundle.main(['--help'])"
        result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True,
                                cwd=runtime.ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_v2_paths_and_existing_cache_are_explicit(self):
        notebook = original.read_json(Path(__file__).with_name('Colab_E_v2.ipynb'))
        code = {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
        self.assertIn('/content/dev100_e_run_v2', code['c2'])
        self.assertIn('dev100_e_checkpoints_v2', code['c2'])
        self.assertIn('/content/drive/MyDrive/dev_model_e_artem/hf_e_cache', code['c2'])
        self.assertIn('local_files_only=True', code['c5'])
        self.assertEqual(runtime.spec()['experiment_revision'], generation.POLICY)

    def test_historical_capture_preserves_raw_files_and_is_idempotent(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_E_HISTORY_') as directory:
            root = Path(directory)
            old = root / 'v1_run'
            old.mkdir()
            (old / 'smoke.json').write_bytes(b'TEST ONLY historical smoke')
            before = (old / 'smoke.json').read_bytes()
            report = history.capture_v1(old, root / 'missing_store', root / 'v1_evidence.zip')
            self.assertTrue(report['crc_valid'])
            self.assertEqual(history.capture_v1(old, root / 'missing_store', root / 'v1_evidence.zip'), report)
            self.assertEqual((old / 'smoke.json').read_bytes(), before)


class Batch(dict):
    def __init__(self, length=4):
        super().__init__(input_ids=SimpleNamespace(shape=(1, length)))
    def to(self, device):
        return self


class Output:
    def __getitem__(self, key):
        return ([99] * 4 + [1, 2])[key[1]]


class BackendStubs(unittest.TestCase):
    def test_pinned_fp16_native_configuration_and_original_generate(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_E_BACKEND_') as directory:
            path = Path(directory) / 'fake-metadata.json'
            path.write_bytes(b'TEST ONLY')
            config = copy.deepcopy(runtime.spec())
            config['metadata_file_sha256'] = {k: frozen.sha256_file(path) for k in config['metadata_file_sha256']}
            config['chat_template_sha256'] = frozen.canonical_hash('TEST E TEMPLATE')
            tokenizer = Mock()
            tokenizer.init_kwargs = {'_commit_hash': runtime.REVISION}
            tokenizer.chat_template, tokenizer.pad_token_id = 'TEST E TEMPLATE', 151643
            tokenizer.apply_chat_template.return_value = 'TEST E RENDERED'
            tokenizer.return_value = Batch()
            tokenizer.decode.return_value = 'TEST E OUTPUT'
            model = Mock()
            model.config = SimpleNamespace(_commit_hash=runtime.REVISION, quantization_config=None)
            model.is_loaded_in_4bit = model.is_loaded_in_8bit = False
            model.to.return_value = model.eval.return_value = model
            model.parameters.return_value = [SimpleNamespace(device=SimpleNamespace(type='cuda'), dtype='FP16', is_floating_point=lambda: True)]
            from .test_generation import Config, RESOLVER
            from types import MethodType
            model.generation_config = Config(**config['native_generation_config'])
            model._prepare_generation_config = MethodType(RESOLVER, model)
            def real_generate_stub(**kwargs):
                supplied = kwargs.pop('generation_config')
                control = kwargs.pop('use_model_defaults')
                model._prepare_generation_config(supplied, use_model_defaults=control, **kwargs)
                return Output()
            model.generate.side_effect = real_generate_stub
            torch = SimpleNamespace(__version__='TEST TORCH', float16='FP16', manual_seed=Mock(), inference_mode=lambda: nullcontext(),
                                    backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=True, deterministic=False)),
                                    version=SimpleNamespace(cuda='TEST CUDA'),
                                    cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda: 'Tesla T4', manual_seed_all=Mock(),
                                                         synchronize=Mock(), reset_peak_memory_stats=Mock(), current_device=lambda: 0,
                                                         max_memory_allocated=lambda: 100, max_memory_reserved=lambda: 200,
                                                         get_device_properties=lambda i: SimpleNamespace(name='Tesla T4', total_memory=16000000000),
                                                         get_device_capability=lambda: (7, 5), empty_cache=Mock()))
            transformers = SimpleNamespace(__version__='TEST TRANSFORMERS', AutoTokenizer=Mock(), AutoModelForCausalLM=Mock(), GenerationConfig=Config)
            transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
            transformers.AutoModelForCausalLM.from_pretrained.return_value = model
            with patch.object(runtime, 'spec', return_value=config), patch.dict(sys.modules, {'torch': torch, 'transformers': transformers,
                    'huggingface_hub': SimpleNamespace(try_to_load_from_cache=lambda *a, **k: str(path))}):
                backend = runtime.LocalGeneratorE()
                response = backend.generate('TEST PROMPT')
                tokenizer.return_value = Batch(7681)
                with self.assertRaises(original.GenerationFailure) as overflow:
                    backend.generate('TEST OVERFLOW')
                self.assertEqual(overflow.exception.evidence['input_tokens'], 7681)
                self.assertFalse(overflow.exception.evidence['model_generate_called'])
            kwargs = transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
            self.assertEqual(kwargs['torch_dtype'], 'FP16')
            self.assertEqual(kwargs['revision'], runtime.REVISION)
            self.assertTrue(kwargs['local_files_only'])
            self.assertNotIn('device_map', kwargs)
            self.assertEqual(backend.generation_config.to_dict()['bos_token_id'], 151643)
            self.assertFalse(backend.generation_config.to_dict()['do_sample'])
            self.assertEqual(response['peak_cuda_memory_reserved_bytes'], 200)
            self.assertTrue(response['generation_resolution_verified'])
            self.assertEqual(response['resolved_generation_mode'], 'greedy_search')
            for key, value in generation.CALL_OVERRIDES.items():
                self.assertEqual(model.generate.call_args.kwargs[key], value)
            model.generate.assert_called_once()
            self.assertEqual(tokenizer.apply_chat_template.call_count, 2)
            self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs['enable_thinking'])


class JuneLabelPolicy(unittest.TestCase):
    def test_boundaries_duplicates_negative_ids_and_future_invariance(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_E_LABEL_POLICY_') as directory:
            root = Path(directory)
            user, assets = 'SYNTHETIC-E-USER', ['SYNTHETIC-A', 'SYNTHETIC-B', 'SYNTHETIC-C']
            expected = {user: set(assets[:2])}
            digest = frozen.canonical_hash([[user, sorted(expected[user])]])
            def write(mutate):
                rows = [[user, assets[0], '1', 'Buy', '2021-06-01', '1'],
                        [user, assets[1], '1', 'Buy', '2021-06-30', '2'],
                        [user, assets[2], '-1', 'Buy', '2021-06-15', '1'],
                        [user, assets[2], '2', 'Buy', '2021-05-31', '1'],
                        [user, assets[2], '3', 'Buy', '2021-07-01', '1'],
                        [user, assets[2], 'NOT_AN_ID' if mutate else '4', 'Sell' if mutate else 'Buy', '2021-09-01', '1']]
                rows.append(list(rows[0]))
                path = root / 'transactions.csv'
                with path.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['customerID', 'ISIN', 'transactionID', 'transactionType', 'timestamp', 'units'])
                    writer.writerows(rows)
                return {'cutoff': data.CUTOFF, 'end_exclusive': data.END, 'eligible_assets': assets,
                        'source_sha256': {'transactions.csv': frozen.sha256_file(path)}}
            with patch.object(data, 'TRUTH_HASH', digest):
                self.assertEqual(data.development_truth(root, (user,), write(False)), expected)
                self.assertEqual(data.development_truth(root, (user,), write(True)), expected)


@unittest.skipUnless(os.environ.get('DEV_E_INTEGRATION') == '1', 'Set DEV_E_INTEGRATION=1 for June-only archive/source checks')
class ArchivedDevelopment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files, cls.rankings, cls.saved, cls.reference = data.archived_inputs(Path.home() / 'Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip')
        cls.inputs, cls.prompts, cls.protocol, _ = data.from_files(cls.files)

    def test_all_100_archived_prompt_strings_features_and_order(self):
        self.assertEqual(len(self.inputs.users), 100)
        self.assertEqual(frozen.candidate_list_hash(self.inputs.users, self.inputs.inputs), data.CANDIDATE_HASH)
        self.assertEqual(len(self.prompts), 100)
        self.assertEqual(self.protocol['cutoff'], '2021-06-01')

    def test_c_exact_june_ground_truth_and_full_precision_metrics(self):
        truth = data.development_truth(Path.home() / 'Project/data/FAR-Trans', self.inputs.users, self.protocol)
        result = data.reference_evaluation(self.inputs, self.protocol, truth, self.rankings, self.saved, self.reference)
        self.assertEqual(result['c_metrics']['ndcg_at_10'], data.C_SCORE)
        self.assertEqual(result['c_metrics']['ndcg_at_10_nonempty'], 0.2879662420110309)
        self.assertEqual(result['c_metrics']['nonempty_truth_users'], 11)

    def test_reordered_or_modified_archived_inputs_rejected(self):
        changed = dict(self.files)
        changed['canonical_candidates.jsonl'] = b'\n'.join(reversed(changed['canonical_candidates.jsonl'].splitlines()))
        with self.assertRaises(ValueError):
            data.from_files(changed)

    def test_c_completed_invocation_log_evidences_overrides_not_greedy(self):
        with zipfile.ZipFile(Path.home() / 'Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip') as archive:
            log = archive.read('gpu_inference.log').decode()
            state = json.loads(archive.read('qwen_run/experiment_manifest.json'))
            records = [json.loads(line) for line in archive.read('qwen_run/responses.jsonl').splitlines()]
        warning = "{'do_sample': True, 'temperature': 0.6, 'top_p': 0.95, 'bos_token_id': 151643}"
        self.assertEqual(log.count(warning), 2)
        self.assertIn(warning, log.split('--- RESUMING QWEN EXPERIMENT ---')[1])
        self.assertFalse(state['backend_metadata']['effective_generation_config']['do_sample'])
        self.assertEqual(state['backend_metadata']['transformers_version'], '4.57.6')
        self.assertEqual(len(records), 100)
        self.assertTrue(all('resolved_generation_config' not in r['generation'] for r in records))


if __name__ == '__main__':
    unittest.main()

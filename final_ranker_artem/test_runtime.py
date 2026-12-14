"""Runtime/snapshot tests use isolated SYNTHETIC data and never real generation."""
from __future__ import annotations

from contextlib import ExitStack
import ast
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from ranker_artem import adapter as frozen, ranker, runtime as original
from . import adapter, bundle, checkpoints as cp, runtime, sampling


def synthetic_job(count=3):
    users = tuple(f'SYNTHETIC-RUNTIME-{i}' for i in range(count))
    ids = tuple(f'SYNTHETIC-ASSET-{i:04d}' for i in range(60))
    item = frozen.RankerInput(adapter.CUTOFF, tuple(
        frozen.Candidate(isin, f'SYNTHETIC name {i}', '2020-01-01', int(i < 3),
                         '2021-08-31' if i < 3 else None, 4) for i, isin in enumerate(ids[:50])))
    data = runtime.Inputs(users, {u: item for u in users}, ids, 'TEST ONLY', {'fixture': 'SYNTHETIC ONLY'})
    reference = {'backend_metadata': {'backend': 'fake_test_not_model', 'version': 1},
                 'generation': copy.deepcopy(original.GENERATION)}
    return runtime.make_job(data, reference, {'implementation_commit': 'TEST ONLY', 'source_sha256': {}},
                            {'matched_prompts': 0, 'status': 'TEST ONLY'})


class FakeGenerator:
    metadata = {'backend': 'fake_test_not_model', 'version': 1}
    load_seconds = 0.125

    def __init__(self, actions=()):
        self.actions = iter(actions)
        self.calls = []

    def generate(self, prompt):
        self.calls.append(prompt)
        action = next(self.actions, None)
        if isinstance(action, BaseException):
            raise action
        ids = [r['ISIN'] for r in json.loads(prompt.split('\n', 1)[1])['candidate_assets']]
        if action is None:
            action = json.dumps(ids[20:30])
        return {'text': action, 'rendered_prompt': 'SYNTHETIC CHAT\n' + prompt,
                'input_tokens': 100, 'output_tokens': 20, 'seconds': 0.001,
                'model_generate_called': False, 'peak_cuda_memory_allocated_bytes': None}


class RuntimeContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='TEST_ONLY_final_runtime_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run_dir = self.root / 'TEST_ONLY_RUN'
        self.store = self.root / 'TEST_ONLY_SNAPSHOTS'
        self.job = synthetic_job()
        runtime.initialize(self.job, self.run_dir)
        self.fake = FakeGenerator()
        self.save_preflight()

    def save_preflight(self):
        return runtime.save_preflight(self.job, self.run_dir, self.fake,
                                      {u: 'SYNTHETIC CHAT\n' + self.job.prompts[u] for u in self.job.data.users},
                                      {u: 100 for u in self.job.data.users}, {'status': 'TEST ONLY; no GPU probe'})

    def execute(self, fake=None, **kwargs):
        return runtime.execute(self.job, self.run_dir, self.store, backend=fake or self.fake,
                               confirmation='TEST ONLY', **kwargs)

    def test_synthetic_success_and_completed_replay_without_calls(self):
        result = self.execute()
        self.assertEqual(result['prediction_rows'], 30)
        self.assertTrue(result['method'].startswith('TEST ONLY::'))
        replay = FakeGenerator()
        with patch.object(runtime, 'load_backend', side_effect=AssertionError('must not load')):
            self.execute(replay)
        self.assertEqual(replay.calls, [])
        self.assertEqual(cp.read_record(self.run_dir / 'run_state.json')['status'], 'COMPLETE')
        self.assertEqual(runtime.original.read_json(self.run_dir / 'fallback_error_summary.json')['actual_model_calls'], 0)

    def test_strict_invalid_and_timeout_fallbacks(self):
        ids = list(self.job.data.inputs[self.job.data.users[0]].candidate_ids)
        for action in ('invalid', '```json\n' + json.dumps(ids[:10]) + '\n```',
                       json.dumps([ids[0]] * 10), json.dumps(ids[:9] + ['OUTSIDE'])):
            result = ranker.response_or_fallback(self.job.data.inputs[self.job.data.users[0]], action)
            self.assertTrue(result['fallback'])
            self.assertEqual(result['ranking'], ids[:10])
        self.execute(FakeGenerator(['invalid', TimeoutError('SYNTHETIC timeout')]))
        summary = original.read_json(self.run_dir / 'fallback_error_summary.json')
        self.assertEqual((summary['valid_response_count'], summary['invalid_response_count'],
                          summary['inference_error_count'], summary['fallback_count']), (1, 1, 1, 2))

    def test_context_overflow_frozen_fallback(self):
        failure = original.GenerationFailure('Prompt plus 512 exceeds 8192',
                                              {'input_tokens': 7681, 'model_generate_called': False})
        # A true token-count preflight agrees with the overflow evidence.
        lengths = {u: (7681 if i == 0 else 100) for i, u in enumerate(self.job.data.users)}
        runtime.save_preflight(self.job, self.run_dir, self.fake,
                               {u: 'SYNTHETIC CHAT\n' + self.job.prompts[u] for u in self.job.data.users}, lengths, {'status': 'TEST ONLY'})
        self.execute(FakeGenerator([failure]))
        record = cp.read_record(runtime.record_path(self.run_dir, 'responses', self.job.data.users[0]))
        self.assertTrue(record['fallback'])
        self.assertEqual(record['ranking'], ranker.control_a(self.job.data.inputs[self.job.data.users[0]]))

    def test_resume_only_unattempted_users(self):
        original_write = cp.write_record
        second = runtime.record_path(self.run_dir, 'attempts', self.job.data.users[1])

        def stop_before_attempt(path, value):
            if Path(path) == second:
                raise KeyboardInterrupt('SYNTHETIC before starting second request')
            original_write(path, value)

        first = FakeGenerator()
        with patch.object(cp, 'write_record', side_effect=stop_before_attempt), self.assertRaises(KeyboardInterrupt):
            self.execute(first)
        self.assertEqual(len(first.calls), 1)
        first_path = runtime.record_path(self.run_dir, 'responses', self.job.data.users[0])
        first_bytes = first_path.read_bytes()
        second_fake = FakeGenerator()
        self.execute(second_fake)
        self.assertEqual(len(second_fake.calls), 2)
        self.assertEqual(first_path.read_bytes(), first_bytes)

    def test_interrupted_inflight_request_stops_without_retry_or_completion(self):
        first = FakeGenerator([KeyboardInterrupt('SYNTHETIC infrastructure interruption')])
        with self.assertRaises(KeyboardInterrupt):
            self.execute(first)
        self.assertFalse((self.run_dir / 'predictions.csv').exists())
        self.assertEqual(len(list((self.run_dir / 'responses').iterdir())), 0)
        resumed = FakeGenerator()
        with self.assertRaisesRegex(runtime.UncertainAttempt, 'no retry'):
            self.execute(resumed)
        self.assertEqual(resumed.calls, [])
        with self.assertRaises(runtime.UncertainAttempt):
            runtime.inspect_run(self.job, self.run_dir)

    def test_interrupted_attempt_remains_uncertain_after_drive_restore(self):
        with self.assertRaises(KeyboardInterrupt):
            self.execute(FakeGenerator([KeyboardInterrupt()]))
        restored = self.root / 'TEST_ONLY_RESTORED'
        cp.restore(self.store, restored)
        with self.assertRaises(runtime.UncertainAttempt):
            runtime.inspect_run(self.job, restored)

    def test_corrupted_response_rejected_without_new_calls(self):
        self.execute()
        path = runtime.record_path(self.run_dir, 'responses', self.job.data.users[0])
        envelope = original.read_json(path)
        envelope['payload']['raw_response'] = 'SYNTHETIC TAMPER'
        cp.atomic_json(path, envelope)
        with self.assertRaises(ValueError):
            runtime.inspect_run(self.job, self.run_dir)

    def test_rehashed_wrong_fallback_rejected(self):
        self.execute(FakeGenerator(['invalid']))
        path = runtime.record_path(self.run_dir, 'responses', self.job.data.users[0])
        record = cp.read_record(path)
        record['ranking'].reverse()
        cp.atomic_json(path, {'payload': record, 'sha256': frozen.canonical_hash(record)})
        with self.assertRaisesRegex(ValueError, 'Served validation/fallback'):
            runtime.inspect_run(self.job, self.run_dir)

    def test_config_source_candidates_or_prompts_change_reject_resume(self):
        for key, value in (('source', {'implementation_commit': 'CHANGED'}),
                           ('settings', {'model_revision': 'CHANGED'}), ('candidate_identity', {'CHANGED': True})):
            changed = copy.deepcopy(self.job)
            changed.manifest['experiment'][key] = value
            changed.manifest['experiment_sha256'] = frozen.canonical_hash(changed.manifest['experiment'])
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'identity mismatch'):
                runtime.verify_local_identity(changed, self.run_dir)
        (self.run_dir / 'prompts.jsonl').write_bytes(b'SYNTHETIC TAMPER')
        with self.assertRaisesRegex(ValueError, 'prompts changed'):
            runtime.verify_local_identity(self.job, self.run_dir)

    def test_changed_preflight_rejected(self):
        report = original.read_json(self.run_dir / 'preflight.json')
        report['max_input_tokens'] = 1
        cp.atomic_json(self.run_dir / 'preflight.json', report)
        with self.assertRaisesRegex(ValueError, 'Preflight report checksum'):
            self.execute()

    def test_changed_backend_rejected_before_attempts(self):
        fake = FakeGenerator()
        fake.metadata = {'backend': 'fake_test_not_model', 'version': 2}
        with self.assertRaisesRegex(ValueError, 'backend changed'):
            self.execute(fake)
        self.assertFalse(any((self.run_dir / 'attempts').iterdir()))
        self.assertEqual(fake.calls, [])

    def test_local_and_persistent_concurrent_writers_rejected(self):
        with original.exclusive_run(self.run_dir), self.assertRaisesRegex(ValueError, 'Another process'):
            self.execute()
        with cp.persistent_writer(self.store), self.assertRaisesRegex(ValueError, 'Persistent writer lock'):
            self.execute()

    def test_startup_failure_has_no_attempts_or_mass_fallback(self):
        official_job = copy.deepcopy(self.job)
        official_job.data.kind = 'OFFICIAL'
        with patch.object(runtime, 'check_backend', return_value={}), \
                patch.object(runtime, 'verify_local_identity', return_value=cp.read_record(self.run_dir / 'run_state.json')) as identity, \
                patch.object(runtime, 'verify_preflight', return_value=(original.read_json(self.run_dir / 'preflight.json'), {})), \
                patch.object(runtime, 'completed_records', return_value={}), \
                patch.object(runtime, 'load_backend', side_effect=RuntimeError('SYNTHETIC model startup failure')), \
                self.assertRaisesRegex(RuntimeError, 'startup failure'):
            runtime.execute(official_job, self.run_dir, self.store, confirmation=runtime.CONFIRMATION)
        self.assertTrue(identity.called)
        self.assertFalse(any((self.run_dir / 'attempts').iterdir()))
        self.assertFalse((self.run_dir / 'predictions.csv').exists())

    def test_backend_runtime_failure_stops_after_one_frozen_error_fallback(self):
        fake = FakeGenerator([RuntimeError('SYNTHETIC GPU lost')])
        with self.assertRaisesRegex(RuntimeError, 'stop before further users'):
            self.execute(fake)
        self.assertEqual(len(fake.calls), 1)
        self.assertFalse((self.run_dir / 'predictions.csv').exists())
        record = cp.read_record(runtime.record_path(self.run_dir, 'responses', self.job.data.users[0]))
        self.assertTrue(record['fallback'])

    def test_disk_failure_is_not_served_as_fallback(self):
        with patch.object(cp, 'publish_locked', side_effect=OSError('SYNTHETIC Drive failure')), self.assertRaises(OSError):
            self.execute()
        self.assertEqual(self.fake.calls, [])
        self.assertFalse(any((self.run_dir / 'responses').iterdir()))
        with self.assertRaises(runtime.UncertainAttempt):
            runtime.inspect_run(self.job, self.run_dir)

    def test_extra_response_and_missing_attempt_rejected(self):
        self.execute()
        path = runtime.record_path(self.run_dir, 'attempts', self.job.data.users[0])
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'no durable attempt'):
            runtime.inspect_run(self.job, self.run_dir)

    def test_state_checksum_corruption_rejected(self):
        envelope = original.read_json(self.run_dir / 'run_state.json')
        envelope['payload']['completed_users'] = 433
        cp.atomic_json(self.run_dir / 'run_state.json', envelope)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            self.execute()

    def test_final_csv_tamper_and_results_archive(self):
        self.execute()
        result = bundle.results_archive(self.job, self.run_dir, self.root / 'TEST_ONLY_RESULTS.zip')
        self.assertEqual(result['sha256'], frozen.sha256_file(self.root / 'TEST_ONLY_RESULTS.zip'))
        with zipfile.ZipFile(self.root / 'TEST_ONLY_RESULTS.zip') as archive:
            self.assertIsNone(archive.testzip())
        path = self.run_dir / 'predictions.csv'
        path.write_text(path.read_text().replace('TEST ONLY::', '', 1))
        with self.assertRaises(ValueError):
            runtime.validate_predictions(self.job, path)
        with self.assertRaisesRegex(ValueError, 'inventory mismatch'):
            runtime.verify_final(self.job, self.run_dir)

    def test_future_access_and_ml_libraries_are_not_needed(self):
        with ExitStack() as stack:
            for obj, name in ((adapter, 'load_official'), (adapter, 'load_past'), (frozen, 'load_experiment'),
                              (frozen.starter, 'load_data'), (frozen.starter, 'ndcg10'), (frozen.starter, 'aggregate'),
                              (ranker, 'evaluate')):
                stack.enter_context(patch.object(obj, name, side_effect=AssertionError('Forbidden data/scoring call')))
            stack.enter_context(patch.dict(sys.modules, {'torch': None, 'transformers': None}))
            self.execute()

    def test_real_and_synthetic_confirmation_cannot_be_mixed(self):
        with self.assertRaisesRegex(ValueError, 'separate'):
            runtime.execute(self.job, self.run_dir, self.store, backend=self.fake, confirmation=runtime.CONFIRMATION)

    def test_new_run_cannot_overwrite_accepted_or_development_directories(self):
        with self.assertRaisesRegex(ValueError, 'external'):
            runtime.initialize(self.job, adapter.ROOT / 'starter/outputs/forbidden')
        with self.assertRaisesRegex(ValueError, 'fresh'):
            runtime.initialize(self.job, self.run_dir)


class SnapshotContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='TEST_ONLY_snapshots_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run_dir = self.root / 'TEST_ONLY_RUN'
        self.store = self.root / 'TEST_ONLY_STORE'
        runtime.initialize(synthetic_job(), self.run_dir)
        with original.exclusive_run(self.run_dir), cp.persistent_writer(self.store):
            self.snapshot = cp.publish_locked(self.run_dir, self.store)

    def test_snapshot_restore_bytes_and_no_merge(self):
        target = self.root / 'TEST_ONLY_RESTORED'
        cp.restore(self.store, target)
        self.assertEqual({n: p.read_bytes() for n, p in cp.local_files(self.run_dir).items()},
                         {n: p.read_bytes() for n, p in cp.local_files(target).items()})
        with self.assertRaisesRegex(ValueError, 'fresh'):
            cp.restore(self.store, target)

    def test_corrupted_object_rejected(self):
        path = next((self.store / 'objects').iterdir())
        path.write_bytes(b'SYNTHETIC CORRUPTION')
        with self.assertRaisesRegex(ValueError, 'object checksum'):
            cp.restore(self.store, self.root / 'TEST_ONLY_RESTORED')

    def test_corrupted_inventory_rejected(self):
        path = self.store / 'snapshots' / self.snapshot / 'inventory.json'
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'inventory checksum'):
            cp.restore(self.store, self.root / 'TEST_ONLY_RESTORED')

    def test_incomplete_latest_snapshot_never_rolls_back(self):
        (self.store / 'snapshots/00000002').mkdir()
        with self.assertRaisesRegex(ValueError, 'Incomplete persistent snapshot'):
            cp.restore(self.store, self.root / 'TEST_ONLY_RESTORED')

    def test_stale_writer_lock_is_not_automatically_removed(self):
        (self.store / 'WRITER_LOCK').mkdir()
        with self.assertRaisesRegex(ValueError, 'Persistent writer lock'):
            cp.restore(self.store, self.root / 'TEST_ONLY_RESTORED')
        self.assertTrue((self.store / 'WRITER_LOCK').exists())

    def test_unsafe_snapshot_paths_rejected(self):
        for name in ('../escape', '/absolute', 'folder/../escape', 'a\\b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                cp.safe_name(name)

    def test_persistent_ledger_rollback_is_rejected(self):
        ledger = self.run_dir / 'attempts/SYNTHETIC_ATTEMPT.json'
        cp.write_record(ledger, {'status': 'SYNTHETIC STARTED'})
        with original.exclusive_run(self.run_dir), cp.persistent_writer(self.store):
            cp.publish_locked(self.run_dir, self.store)
        ledger.unlink()
        with self.assertRaisesRegex(ValueError, 'behind/differs'):
            cp.inspect_store(self.store, synthetic_job().digest, self.run_dir)
        with original.exclusive_run(self.run_dir), cp.persistent_writer(self.store), \
                self.assertRaisesRegex(ValueError, 'rollback/change'):
            cp.publish_locked(self.run_dir, self.store)


class OfficialSizedSyntheticIntegration(unittest.TestCase):
    def test_433_synthetic_users_and_4330_predictions(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_433_INTEGRATION_') as directory:
            root = Path(directory)
            job = synthetic_job(433)
            fake = FakeGenerator(['invalid', TimeoutError('SYNTHETIC timeout')])
            runtime.initialize(job, root / 'TEST_ONLY_RUN')
            runtime.save_preflight(job, root / 'TEST_ONLY_RUN', fake,
                                   {u: 'SYNTHETIC CHAT\n' + job.prompts[u] for u in job.data.users},
                                   {u: 100 for u in job.data.users}, {'status': 'TEST ONLY; no GPU'})
            result = runtime.execute(job, root / 'TEST_ONLY_RUN', root / 'TEST_ONLY_STORE',
                                     backend=fake, confirmation='TEST ONLY')
            self.assertEqual((result['users'], result['prediction_rows']), (433, 4330))
            self.assertEqual(len(fake.calls), 433)
            self.assertEqual(result['execution_kind'], 'TEST ONLY')
            self.assertTrue(result['method'].startswith('TEST ONLY::'))
            restored = root / 'TEST_ONLY_RESTORED'
            cp.restore(root / 'TEST_ONLY_STORE', restored)
            self.assertEqual(runtime.verify_final(job, restored), result)
            summary = original.read_json(restored / 'fallback_error_summary.json')
            self.assertEqual((summary['fallback_count'], summary['actual_model_calls']), (2, 0))


class PreparationContracts(unittest.TestCase):
    def test_prepare_without_ml_imports(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_prepare_') as directory, \
                patch.dict(sys.modules, {'torch': None, 'transformers': None}), \
                patch.object(original, 'LocalGenerator', side_effect=AssertionError('must not load')):
            job = synthetic_job()
            result = runtime.prepare(Path(directory) / 'TEST_ONLY_PREPARED', job.data, job.reference,
                                     job.manifest['experiment']['source'], {'status': 'TEST ONLY'}, 'SYNTHETIC test invocation')
            self.assertEqual(len(result.prompts), 3)
            self.assertFalse((Path(directory) / 'TEST_ONLY_PREPARED/predictions.csv').exists())
            self.assertEqual(result.manifest['model_calls'], 0)

    def test_help_without_ml(self):
        for name in ('runtime', 'bundle'):
            script = ("import sys; sys.modules.update({'torch':None,'transformers':None}); "
                      f"from final_ranker_artem import {name}; {name}.main(['--help'])")
            result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True,
                                    cwd=adapter.ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_notebook_syntax_numbering_and_inference_gate(self):
        notebook = original.read_json(adapter.ROOT / 'final_ranker_artem/Colab_T4.ipynb')
        code = {cell['id']: ''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code'}
        self.assertEqual(set(code), {f'c{i}' for i in range(1, 12)})
        for name, source in code.items():
            compile(source, name, 'exec')
        self.assertIn("RUN_CONFIRMATION = ''", code['c8'])
        self.assertIn('assert RUN_CONFIRMATION == runtime.CONFIRMATION', code['c8'])
        self.assertNotIn('runtime.execute(', ''.join(code[f'c{i}'] for i in range(1, 8)))
        calls = [node for i in range(1, 8) for node in ast.walk(ast.parse(code[f'c{i}'])) if isinstance(node, ast.Call)]
        self.assertFalse(any(isinstance(node.func, ast.Attribute) and node.func.attr == 'generate' for node in calls))

    def test_full_reference_hash_rejects_configuration_change(self):
        with self.assertRaisesRegex(ValueError, 'full configuration mismatch'):
            runtime.verify_reference({'generation': {**original.GENERATION, 'max_new_tokens': 511}})

    def test_bundle_rejects_unexpected_or_unsafe_files(self):
        with self.assertRaisesRegex(ValueError, 'members'):
            bundle.verify_bundle_bytes({'../transactions.csv': b'SYNTHETIC'})


@unittest.skipUnless(os.environ.get('FINAL_GSB_INTEGRATION') == '1', 'Set FINAL_GSB_INTEGRATION=1 for accepted artifacts')
class AcceptedArtifactContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidates = Path.home() / 'Project/final_gsb_artem/sergey_candidates'
        cls.archive = Path.home() / 'Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip'
        cls.reference, cls.golden = bundle.archived_reference(cls.archive)

    def test_accepted_candidate_identity_and_all_433_prompt_reconstructions(self):
        with patch.object(adapter, 'load_official', side_effect=AssertionError('no dataset')), \
                patch.object(frozen.starter, 'load_data', side_effect=AssertionError('no truth')):
            data = runtime.load_candidates(self.candidates)
            job = runtime.make_job(data, self.reference, {'source_sha256': {}}, self.golden)
        self.assertEqual(len(job.prompts), 433)
        self.assertEqual(job.manifest['experiment']['ordered_candidate_sha256'], adapter.CANDIDATES_SHA256)
        self.assertEqual(job.manifest['experiment']['historical_input_sha256'], runtime.HISTORICAL_INPUT_SHA256)
        self.assertEqual(self.golden['matched_prompts'], 100)
        for uid in data.users:
            payload = json.loads(job.prompts[uid].split('\n', 1)[1])
            self.assertNotIn('profile', payload)
            self.assertNotIn('truth', payload)
            self.assertEqual([r['as_of_name'] for r in payload['candidate_assets']], [c.name for c in data.inputs[uid].candidates])

    def test_full_saved_generation_configuration_and_environment(self):
        runtime.verify_reference(self.reference)
        config = self.reference['backend_metadata']['effective_generation_config']
        self.assertEqual(frozen.canonical_hash(config), '8d67eeb719c2e52fbc8d41d3f56e8825db47bd0d895dd7e2da3391f05112b4f5')
        self.assertEqual(config['eos_token_id'], [151645, 151643])
        self.assertEqual(config['pad_token_id'], 151643)
        self.assertFalse(config['do_sample'])
        self.assertEqual(self.reference['backend_metadata']['precision'], 'float16')

    def test_candidate_bundle_identity_cannot_be_substituted(self):
        with patch.object(runtime.validate, 'validate_artifacts', return_value={
                'manifest_sha256': '0' * 64, 'historical_input_sha256': runtime.HISTORICAL_INPUT_SHA256,
                'implementation_commit': runtime.STAGE2_COMMIT}), self.assertRaisesRegex(ValueError, 'Stage 2 candidate identity'):
            runtime.load_candidates(self.candidates)

    def test_backend_changes_reported_and_configuration_changes_blocked(self):
        data = runtime.load_candidates(self.candidates)
        job = runtime.make_job(data, self.reference, {}, self.golden)
        metadata = copy.deepcopy(self.reference['backend_metadata'])
        supplied = metadata['effective_generation_config']
        actual = sampling.expected_resolved(supplied)
        metadata.update(historical_supplied_generation_config=supplied,
                        effective_generation_config=copy.deepcopy(actual),
                        historical_call_resolved_preview=copy.deepcopy(actual),
                        generation_policy=sampling.POLICY, generation_call_kwargs=copy.deepcopy(sampling.CALL_OVERRIDES),
                        historical_sampling_audit=copy.deepcopy(sampling.AUDIT),
                        native_generation_config=copy.deepcopy(sampling.NATIVE_EXPECTED))
        metadata['hardware']['platform'] = 'SYNTHETIC different kernel'
        diff = runtime.check_backend(job, metadata)
        self.assertIn('hardware.platform', diff)
        metadata['effective_generation_config']['max_new_tokens'] = 511
        with self.assertRaisesRegex(ValueError, 'effective_generation_config'):
            runtime.check_backend(job, metadata)


if __name__ == '__main__':
    unittest.main()

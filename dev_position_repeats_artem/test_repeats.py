"""No-weight unit/synthetic tests and opt-in immutable June archive integration."""
from __future__ import annotations

import ast
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from ranker_artem import adapter as frozen, ranker
from final_ranker_artem import checkpoints as cp, runtime as shared
from dev_model_e_artem import data
from dev_position_f_artem import design as old_design, runtime as old_runtime
from dev_position_f_artem.test_f import synthetic as old_synthetic, Fake
from . import bundle, design, evaluate, notebook, reference, runtime


def synthetic(count=3):
    originals, raw = old_synthetic(count)
    control = originals['C_matched']
    jobs = {a: design.make_job(control.data, control.prompts, control.reference,
                             control.manifest['experiment']['source'], a) for a in design.ARMS}
    records, experiments = {}, {}
    for label, old_arm in (('C_matched', 'C_matched'), ('F1', 'F_shuffled')):
        experiments[label] = originals[old_arm].manifest['experiment']
        records[label] = {u: {'ranking': list(control.data.inputs[u].candidate_ids[:10]), 'fallback': False,
            'generation': {'seconds': 1., 'input_tokens': 100, 'output_tokens': 10}} for u in control.data.users}
    completed = {'records': records, 'summaries': {'C_matched': {}, 'F1': {}},
                 'experiments': experiments, 'backend_metadata': Fake.metadata}
    return jobs, json.loads(raw), completed


class Design(unittest.TestCase):
    def test_seed2026_exactly_reproduces_original_algorithm(self):
        jobs, _, _ = synthetic(100)
        for u, item in jobs['F2'].data.inputs.items():
            self.assertEqual(design.permutation(u, item, 2026), old_design.permutation(u, item))

    def test_only_order_changes_and_seeds_are_independent(self):
        jobs, _, _ = synthetic(100)
        state = random.getstate()
        for uid, item in jobs['F2'].data.inputs.items():
            canonical = ranker.build_prompt(item)
            original_prefix, raw = canonical.split('\n', 1)
            payload = json.loads(raw)
            permutations = [old_design.permutation(uid, item)]
            for arm in design.ARMS:
                prompt, indices = design.presentation(uid, item, canonical, arm)
                prefix, raw = prompt.split('\n', 1)
                presented = json.loads(raw)
                self.assertEqual(prefix.encode(), original_prefix.encode())
                self.assertEqual(sorted(indices), list(range(50)))
                self.assertEqual({k: v for k, v in presented.items() if k != 'candidate_assets'},
                                 {k: v for k, v in payload.items() if k != 'candidate_assets'})
                self.assertEqual(presented['candidate_assets'], [payload['candidate_assets'][i] for i in indices])
                permutations.append(indices)
            self.assertEqual(len({tuple(p) for p in permutations}), 3)
        self.assertEqual(state, random.getstate())
        self.assertEqual(design.SEEDS, {'F2': 2028, 'F3': 2029})
        self.assertEqual(len(design.permutation_records(jobs['F2'].data)), 200)

    def test_subprocess_reproducibility(self):
        code = "import json; from dev_position_repeats_artem.test_repeats import synthetic; j,_,_=synthetic(); print(json.dumps({a:x.manifest['experiment']['permutations'] for a,x in j.items()}))"
        actual = json.loads(subprocess.check_output([sys.executable, '-B', '-c', code]))
        jobs, _, _ = synthetic()
        self.assertEqual(actual, {a: j.manifest['experiment']['permutations'] for a, j in jobs.items()})

    def test_rejects_noncanonical_official_and_reference_execution(self):
        jobs, _, _ = synthetic()
        job = jobs['F2']
        u = job.data.users[0]
        with self.assertRaises(ValueError):
            design.presentation(u, job.data.inputs[u], ranker.build_prompt(job.data.inputs[u]) + ' ', 'F2')
        inputs = copy.copy(job.data)
        inputs.kind = 'OFFICIAL'
        with self.assertRaises(ValueError):
            design.make_job(inputs, job.prompts, job.reference, {}, 'F2')
        for label in ('C_matched', 'F1', 'F_shuffled'):
            rejected = copy.deepcopy(job)
            rejected.manifest['experiment']['arm'] = label
            with patch.object(old_runtime, 'execute') as execute, self.assertRaises(ValueError):
                runtime.execute(rejected, 'unused', 'unused2', Fake(), confirmation='TEST ONLY')
            execute.assert_not_called()


class DurableExecution(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='TEST_ONLY_REPEATS_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.jobs, self.evaluation, self.reference = synthetic()
        self.runs = {a: self.root / ('TEST_ONLY_REPEATS_' + a) for a in design.ARMS}
        self.stores = {a: self.root / ('STORE_' + a) for a in design.ARMS}
        for a, j in self.jobs.items():
            runtime.initialize(j, self.runs[a])
            runtime.save_preflight(j, self.runs[a], Fake(), {u: 'TEST F\n' + j.prompts[u] for u in j.data.users},
                                   dict.fromkeys(j.data.users, 100))

    def execute(self, arm='F2', backend=None):
        return runtime.execute(self.jobs[arm], self.runs[arm], self.stores[arm], backend or Fake(), confirmation='TEST ONLY')

    def test_canonical_fallback_and_no_real_dependencies_or_label_readers(self):
        with ExitStack() as stack:
            for obj, name in ((shared, 'load_backend'), (frozen, 'load_experiment'),
                              (frozen.starter, 'load_data'), (data, 'development_truth'), (frozen.starter, 'ndcg10')):
                stack.enter_context(patch.object(obj, name, side_effect=AssertionError('Forbidden inference read')))
            stack.enter_context(patch.dict(sys.modules, {'torch': None, 'transformers': None}))
            for a in design.ARMS:
                result = self.execute(a, Fake(['not JSON', TimeoutError('TEST timeout')]))
                self.assertEqual((result['valid_response_count'], result['fallback_count']), (1, 2))
                records = runtime.verify_complete(self.jobs[a], self.runs[a])[2]
                for uid in self.jobs[a].data.users[:2]:
                    self.assertEqual(records[uid]['ranking'], ranker.control_a(self.jobs[a].data.inputs[uid]))
                    self.assertEqual(records[uid]['request']['candidate_ids'], list(self.jobs[a].data.inputs[uid].candidate_ids))

    def test_checkpoints_are_independent_and_completed_replay_generates_nothing(self):
        self.execute()
        fake = Fake()
        self.execute(backend=fake)
        self.assertEqual(fake.calls, [])
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            runtime.execute(self.jobs['F3'], self.runs['F3'], self.stores['F2'], fake, confirmation='TEST ONLY')
        self.assertEqual(fake.calls, [])
        restored = self.root / 'TEST_ONLY_REPEATS_RESTORED'
        runtime.restore(self.stores['F2'], restored)
        runtime.verify_complete(self.jobs['F2'], restored)
        self.assertEqual(runtime.inspect(self.jobs['F3'], self.runs['F3'])[0]['status'], 'PREPARED')

    def test_uncertain_attempt_cannot_retry_after_restore(self):
        with self.assertRaises(KeyboardInterrupt):
            self.execute(backend=Fake([KeyboardInterrupt()]))
        fake = Fake()
        with self.assertRaises(shared.UncertainAttempt):
            self.execute(backend=fake)
        self.assertEqual(fake.calls, [])
        restored = self.root / 'TEST_ONLY_REPEATS_UNCERTAIN'
        runtime.restore(self.stores['F2'], restored)
        with self.assertRaises(shared.UncertainAttempt):
            runtime.inspect(self.jobs['F2'], restored)

    def test_persistence_failure_prevents_call_and_bad_confirmation_prevents_loading(self):
        fake = Fake()
        with patch.object(cp, 'publish_locked', side_effect=OSError('TEST disk full')), self.assertRaises(OSError):
            self.execute(backend=fake)
        self.assertEqual(fake.calls, [])
        with patch.object(old_runtime, 'load_backend') as load, self.assertRaises(ValueError):
            runtime.load_backend(self.jobs['F2'], 'unused', confirmation='')
        load.assert_not_called()
        with self.assertRaises(ValueError):
            runtime.execute(self.jobs['F3'], self.runs['F3'], self.stores['F3'], fake, confirmation=runtime.CONFIRMATION)

    def test_separate_combined_exports_and_checksum_bound_archives(self):
        refroot = self.root / 'BUNDLE'
        (refroot / 'evaluation').mkdir(parents=True)
        raw = json.dumps(self.evaluation).encode()
        (refroot / 'evaluation/development.json').write_bytes(raw)
        refpath = refroot / bundle.REFERENCE_PATH
        refpath.parent.mkdir()
        refpath.write_bytes(b'TEST ONLY REFERENCE; NOT REAL RESULTS')
        # Fixtures use the same evaluation serialization/hash as old_synthetic.
        self.assertEqual(data.sha(raw), self.jobs['F2'].manifest['experiment']['source']['evaluation_sha256'])
        self.execute('F2')
        with patch.object(bundle, 'load_reference', return_value=(self.reference, self.evaluation)), \
             patch.object(design, 'REFERENCE_SHA256', data.sha(refpath.read_bytes())):
            one = {'F2': self.jobs['F2']}
            onerun = {'F2': self.runs['F2']}
            separate = self.root / 'SEPARATE'
            result = evaluate.export(one, onerun, refroot, separate)
            self.assertNotIn('mean_shuffled_versus_C_matched', result)
            self.assertEqual(result['status'], 'TEST ONLY')
            evaluate.results_archive(one, onerun, separate, refroot, self.root / 'F2.zip')
            with self.assertRaises(ValueError):
                evaluate.export(self.jobs, self.runs, refroot, self.root / 'EARLY_COMBINED')
            self.execute('F3', Fake(['invalid']))
            combined = self.root / 'COMBINED'
            result = evaluate.export(self.jobs, self.runs, refroot, combined)
            self.assertEqual(result['mean_shuffled_versus_C_matched']['all_users']['users'], 3)
            self.assertEqual(result['arms']['F3']['runtime']['fallback_count'], 1)
            report = evaluate.results_archive(self.jobs, self.runs, combined, refroot, self.root / 'COMBINED.zip')
            self.assertEqual(report['sha256'], (self.root / 'COMBINED.zip.sha256').read_text().strip())
            with zipfile.ZipFile(self.root / 'COMBINED.zip') as archive:
                self.assertIn('F2/responses.jsonl', archive.namelist())
                self.assertIn('F3/responses.jsonl', archive.namelist())
                self.assertIn(bundle.REFERENCE_PATH, archive.namelist())
            (combined / 'comparison.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Comparison changed'):
                evaluate.results_archive(self.jobs, self.runs, combined, refroot, self.root / 'CORRUPT.zip')


class Evaluation(unittest.TestCase):
    def test_repeated_measures_bootstrap_keeps_user_vector_and_all_100(self):
        jobs, evaluation, reference_data = synthetic(100)
        records = copy.deepcopy(reference_data['records'])
        users = jobs['F2'].data.users
        for a in design.ARMS:
            records[a] = copy.deepcopy(records['C_matched'])
        for a in ('F1', 'F3'):
            for uid in users:
                records[a][uid]['ranking'] = list(jobs['F2'].data.inputs[uid].candidate_ids[20:30])
        result, rows = evaluate.compare(jobs, records, evaluation, dict.fromkeys(records, {}), reference_data['experiments'])
        comparison = result['mean_shuffled_versus_C_matched']
        expected = [2 / 3] * 11 + [0.] * 89
        self.assertEqual(comparison['all_users']['bootstrap_95_ci'], evaluate.bootstrap(expected))
        self.assertEqual(comparison['all_users']['improved_users'], 11)
        self.assertEqual(comparison['all_users']['tied_users'], 89)
        self.assertEqual(comparison['nonempty_users']['users'], 11)
        self.assertAlmostEqual(comparison['all_users']['mean_difference'], .11 * 2 / 3)
        self.assertAlmostEqual(result['shuffled_across_permutations']['ndcg_at_10']['mean'], .11 * 2 / 3)
        self.assertEqual(result['shuffled_across_permutations']['ndcg_at_10']['range'], .11)
        self.assertEqual([r['mean_shuffled_minus_C'] for r in rows], expected)
        for a in records:
            distribution = result['arms'][a]['selection_distributions']['served']['presented_position']
            self.assertEqual(sum(v['selected'] for v in distribution['exact_positions']), 1000)
            self.assertEqual(sum(v['candidate_exposures'] for v in distribution['bins']), 5000)
        self.assertEqual(result['comparisons']['F1_versus_C_matched']['agreement']['all_users']['AO_at_10'], 0.)
        evaluation['users'].reverse()
        with self.assertRaises(ValueError):
            evaluate.compare(jobs, records, evaluation, {}, reference_data['experiments'])

    def test_timing_missingness_does_not_substitute_zero(self):
        rows = {'u': {'fallback': True, 'generation': {'seconds': None, 'input_tokens': 10, 'output_tokens': None}},
                'v': {'fallback': False, 'generation': {'seconds': 2., 'input_tokens': 20, 'output_tokens': 4}}}
        result = evaluate.measured_runtime(rows, {})
        self.assertEqual(result['average_seconds'], 2.)
        self.assertEqual(result['seconds_missing_users'], 1)
        self.assertEqual(result['average_input_tokens'], 15)
        self.assertEqual(result['valid_response_rate'], .5)


class FullSynthetic(unittest.TestCase):
    def test_100_users_two_independent_arms_resume_and_analysis(self):
        jobs, evaluation, ref = synthetic(100)
        records, summaries = copy.deepcopy(ref['records']), dict(ref['summaries'])
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_REPEATS_100_') as directory:
            root = Path(directory)
            for a, job in jobs.items():
                run, store, backend = root / ('TEST_ONLY_REPEATS_' + a), root / ('STORE_' + a), Fake()
                runtime.initialize(job, run)
                runtime.save_preflight(job, run, backend, {u: 'TEST F\n' + job.prompts[u] for u in job.data.users},
                                       dict.fromkeys(job.data.users, 100))
                summaries[a] = runtime.execute(job, run, store, backend, confirmation='TEST ONLY')
                self.assertEqual((summaries[a]['users'], summaries[a]['actual_model_calls'], len(backend.calls)), (100, 0, 100))
                restored = root / ('TEST_ONLY_REPEATS_RESTORED_' + a)
                runtime.restore(store, restored)
                records[a] = runtime.verify_complete(job, restored)[2]
                no_calls = Fake()
                runtime.execute(job, restored, store, no_calls, confirmation='TEST ONLY')
                self.assertEqual(no_calls.calls, [])
            result, _ = evaluate.compare(jobs, records, evaluation, summaries, ref['experiments'])
            self.assertEqual(result['mean_shuffled_versus_C_matched']['all_users']['users'], 100)
            self.assertEqual(result['mean_shuffled_versus_C_matched']['nonempty_users']['users'], 11)


class NotebookAndBundle(unittest.TestCase):
    def test_unexecuted_notebook_syntax_approvals_cache_and_repeat_only(self):
        nb = json.loads(notebook.notebook_bytes())
        code = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
        self.assertEqual(set(code), {f'c{i}' for i in range(1, 12)})
        for c in nb['cells']:
            if c['cell_type'] == 'code':
                self.assertIsNone(c['execution_count'])
                self.assertEqual(c['outputs'], [])
        for name, value in code.items():
            compile(value, name, 'exec')
        for i in range(1, 7):
            calls = [n for n in ast.walk(ast.parse(code[f'c{i}'])) if isinstance(n, ast.Call)]
            self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr in ('generate', 'execute', 'load_backend') for n in calls))
        self.assertIn("ARMS = ('F2', 'F3')", code['c2'])
        self.assertIn("CONFIRM_REPEATS = ''", code['c7'])
        self.assertIn("CONFIRM_INFERENCE = ''", code['c8'])
        self.assertIn('local_files_only=True', code['c5'])
        self.assertIn('/content/drive/MyDrive/final_gsb_artem/hf_cache', code['c2'])
        self.assertIn("GROUPS['COMBINED']", code['c10'])

    def test_reference_hash_gate_and_zip_path_validation(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            reference.verify(b'wrong archive', None, None, None, None)
        import io
        for name in ('../escape', '/absolute', 'foo/../escape'):
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, 'w') as archive:
                archive.writestr(name, b'test')
            with self.assertRaises(ValueError):
                bundle.read_zip(stream.getvalue())

    def test_preparation_cli_imports_no_ml_packages(self):
        script = "import sys; sys.modules.update({'torch':None,'transformers':None}); from dev_position_repeats_artem import bundle; bundle.main(['--help'])"
        result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(os.environ.get('DEV_POSITION_REPEATS_INTEGRATION') == '1', 'Opt-in immutable local June archives')
class ArchivedJune(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path.home() / 'Project/final_gsb_artem/dev100_position_f_bundle'
        cls.inputs, cls.prompts, _, cls.historical = data.load_inputs(cls.root / 'inputs')
        cls.evaluation = json.loads((cls.root / 'evaluation/development.json').read_bytes())
        cls.raw = (Path.home() / 'Downloads/Artem_Dev100_Position_F_RESULTS.zip').read_bytes()

    def test_completed_reference_durable_sampling_scores_and_counts(self):
        result = reference.verify(self.raw, self.inputs, self.prompts, self.historical, self.evaluation)
        self.assertEqual(result['scores'], {'C_matched': data.C_SCORE, 'F1': .013303951780802572})
        self.assertEqual((result['summaries']['C_matched']['valid_response_count'], result['summaries']['F1']['valid_response_count']), (83, 74))
        for a in result['records']:
            self.assertEqual(len(result['records'][a]), 100)
            self.assertTrue(all(r['generation']['generation_resolution_verified'] for r in result['records'][a].values()))

    def test_real_100_permutations_exact_algorithm_and_feature_invariance(self):
        source = {'reference_results_sha256': design.REFERENCE_SHA256}
        jobs = {a: design.make_job(self.inputs, self.prompts, self.historical, source, a) for a in design.ARMS}
        self.assertEqual(sum(bool(v) for v in self.evaluation['truth'].values()), 11)
        for uid, item in self.inputs.inputs.items():
            self.assertEqual(design.permutation(uid, item, 2026), old_design.permutation(uid, item))
            original_payload = json.loads(self.prompts[uid].split('\n', 1)[1])
            for a in design.ARMS:
                payload = json.loads(jobs[a].prompts[uid].split('\n', 1)[1])
                self.assertEqual(sorted(payload['candidate_assets'], key=lambda v: v['ISIN']),
                                 sorted(original_payload['candidate_assets'], key=lambda v: v['ISIN']))
        self.assertNotEqual(jobs['F2'].digest, jobs['F3'].digest)

    def test_original_bundle_identity(self):
        self.assertEqual(frozen.sha256_file(self.root.parent / 'Artem_Dev100_Position_F_Colab_Bundle.zip'), bundle.ORIGINAL_BUNDLE_SHA256)

    def test_preparation_roundtrip_and_rehashed_prompt_permutation_tampering(self):
        # A local test fixture bypasses only the git-commit prerequisite. All
        # archive, source, prompt, permutation and durable-reference checks run.
        source = {'implementation_commit': 'TEST ONLY PREPARATION FIXTURE',
                  'audited_checkpoints': [reference.F_COMMIT, bundle.B_COMMIT],
                  'source_sha256': {n: frozen.sha256_file(runtime.ROOT / n) for n in bundle.SOURCES},
                  'evaluation_sha256': frozen.sha256_file(self.root / 'evaluation/development.json'),
                  'reference_results_sha256': design.REFERENCE_SHA256,
                  'original_f_bundle_sha256': bundle.ORIGINAL_BUNDLE_SHA256}
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_REPEATS_BUNDLE_') as directory:
            root = Path(directory)
            with patch.object(bundle, 'provenance', return_value=source), \
                 patch.dict(sys.modules, {'torch': None, 'transformers': None}):
                result = bundle.build(self.root.parent / 'Artem_Dev100_Position_F_Colab_Bundle.zip',
                    Path.home() / 'Downloads/Artem_Dev100_Position_F_RESULTS.zip', root / 'STAGING',
                    root / 'BUNDLE.zip', root / 'COLAB.ipynb', 'TEST ONLY PREPARATION FIXTURE')
            self.assertEqual((result['users'], result['nonempty_truth_users'], result['actual_model_calls']), (100, 11, 0))
            files = bundle.read_zip((root / 'BUNDLE.zip').read_bytes())
            self.assertEqual((root / 'COLAB.ipynb').read_bytes(), notebook.notebook_bytes())
            self.assertEqual(runtime.load_job(root / 'STAGING', 'F3').manifest['experiment']['presentation_policy']['permutation_seed'], 2029)
            for name in ('prepared/permutations.jsonl', 'prepared/F2/prompts.jsonl'):
                changed = dict(files)
                changed[name] += b'\n'
                manifest = json.loads(changed['bundle_manifest.json'])
                manifest['sha256'][name] = data.sha(changed[name])
                changed['bundle_manifest.json'] = json.dumps(manifest).encode()
                with self.assertRaisesRegex(ValueError, 'permutations mismatch|design/prompt mismatch'):
                    bundle.verify_files(changed)


if __name__ == '__main__':
    unittest.main()

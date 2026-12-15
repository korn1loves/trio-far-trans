"""No-weight F contracts, durable synthetic inference, and opt-in June integration."""
from __future__ import annotations

import ast
from contextlib import ExitStack, nullcontext
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

from ranker_artem import adapter as frozen, ranker, runtime as original
from final_ranker_artem import checkpoints as cp, runtime as shared, sampling
from final_ranker_artem.test_sampling import Config, ResolverModel, supplied
from dev_model_e_artem import data
from . import bundle, design, environment, evaluate, runtime


def synthetic(count=3):
    users = tuple(f'SYNTHETIC-F-USER-{i}' for i in range(count))
    ids = tuple(f'SYNTHETIC-F-ASSET-{i:04d}' for i in range(50))
    item = frozen.RankerInput(data.CUTOFF, tuple(frozen.Candidate(isin, 'Synthetic 名称', '2020-01-01',
                                 i % 4, '2021-05-01' if i % 4 else None, i + 1) for i, isin in enumerate(ids)))
    inputs = shared.Inputs(users, dict.fromkeys(users, item), ids, 'TEST ONLY', {'status': 'TEST ONLY'})
    truth = {u: [ids[20]] if i < min(count, 11) else [] for i, u in enumerate(users)}
    evaluation = {'scope': 'TEST ONLY', 'users': list(users), 'truth': truth}
    raw = json.dumps(evaluation).encode()
    source = {'implementation_commit': 'TEST ONLY', 'source_sha256': {}, 'evaluation_sha256': data.sha(raw)}
    reference = {'backend_metadata': {'backend': 'fake_test_not_model'}}
    jobs = {a: design.make_job(inputs, {u: ranker.build_prompt(item) for u in users}, reference, source, a) for a in design.ARMS}
    return jobs, raw


class Fake:
    metadata = {'backend': 'fake_test_not_model', 'version': 1}
    load_seconds = .01

    def __init__(self, actions=()):
        self.actions, self.calls = iter(actions), []

    def generate(self, prompt):
        self.calls.append(prompt)
        action = next(self.actions, None)
        if isinstance(action, BaseException):
            raise action
        ids = [r['ISIN'] for r in json.loads(prompt.split('\n', 1)[1])['candidate_assets']]
        return {'text': json.dumps(ids[20:30]) if action is None else action,
                'rendered_prompt': 'TEST F\n' + prompt, 'input_tokens': 100, 'output_tokens': 20,
                'seconds': .001, 'model_generate_called': False}


class DesignContracts(unittest.TestCase):
    def setUp(self):
        self.jobs, _ = synthetic()
        self.c, self.f = [self.jobs[a] for a in design.ARMS]

    def test_exact_control_bytes(self):
        for u in self.c.data.users:
            self.assertEqual(self.c.prompts[u].encode(), ranker.build_prompt(self.c.data.inputs[u]).encode())

    def test_permutation_is_reproducible_bijection_per_user(self):
        permutations = self.f.manifest['experiment']['permutations']
        self.assertNotEqual(permutations[self.f.data.users[0]], permutations[self.f.data.users[1]])
        for u in self.f.data.users:
            self.assertEqual(sorted(permutations[u]), list(range(50)))
            self.assertEqual(permutations[u], design.permutation(u, self.f.data.inputs[u]))
        result = subprocess.check_output([sys.executable, '-B', '-c',
            "import json; from dev_position_f_artem.test_f import synthetic; j,_=synthetic(); print(json.dumps(j['F_shuffled'].manifest['experiment']['permutations']))"], text=True)
        self.assertEqual(json.loads(result), permutations)

    def test_candidate_membership_features_and_only_order_change(self):
        for uid in self.c.data.users:
            ci, cpayload = self.c.prompts[uid].split('\n', 1)
            fi, fpayload = self.f.prompts[uid].split('\n', 1)
            self.assertEqual(ci.encode(), fi.encode())
            c, f = json.loads(cpayload), json.loads(fpayload)
            ca, fa = c.pop('candidate_assets'), f.pop('candidate_assets')
            self.assertEqual(c, f)
            self.assertEqual({a['ISIN']: a for a in ca}, {a['ISIN']: a for a in fa})
            self.assertEqual(self.c.data.inputs[uid], self.f.data.inputs[uid])
            self.assertNotEqual(ca, fa)

    def test_generation_and_permutation_seeds_are_independent(self):
        u = self.f.data.users[0]
        state = random.getstate()
        expected = design.permutation(u, self.f.data.inputs[u])
        self.assertEqual(random.getstate(), state)
        random.seed(42)
        self.assertEqual(design.permutation(u, self.f.data.inputs[u]), expected)
        random.seed(9876)
        self.assertEqual(design.permutation(u, self.f.data.inputs[u]), expected)
        random.setstate(state)
        self.assertEqual(design.PERMUTATION_SEED, 2026)
        self.assertEqual(original.SEED, 42)

    def test_noncanonical_prompt_and_official_kind_rejected(self):
        inputs = copy.copy(self.c.data)
        inputs.kind = 'OFFICIAL'
        with self.assertRaisesRegex(ValueError, 'official-data'):
            design.make_job(inputs, self.c.prompts, self.c.reference, {}, design.ARMS[0])
        u = self.c.data.users[0]
        with self.assertRaises(ValueError):
            design.presentation(u, self.c.data.inputs[u], self.c.prompts[u] + ' ', design.ARMS[0])

    def test_path_separation_rejects_shared_nested_or_symlinked_paths(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_F_PATH_') as d:
            root = Path(d)
            (root / 'real').mkdir()
            (root / 'link').symlink_to(root / 'real')
            for paths in ([root, root], [root, root / 'child'], [root / 'real', root / 'link']):
                with self.assertRaises(ValueError):
                    runtime.separate_paths(paths)


class DurableInference(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='TEST_ONLY_F_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.jobs, self.evaluation = synthetic()
        self.runs = {a: self.root / ('TEST_ONLY_F_' + a) for a in design.ARMS}
        self.stores = {a: self.root / ('STORE_' + a) for a in design.ARMS}
        for a in design.ARMS:
            job = self.jobs[a]
            runtime.initialize(job, self.runs[a])
            runtime.save_preflight(job, self.runs[a], Fake(),
                                   {u: 'TEST F\n' + job.prompts[u] for u in job.data.users},
                                   dict.fromkeys(job.data.users, 100))

    def execute(self, arm='F_shuffled', backend=None):
        return runtime.execute(self.jobs[arm], self.runs[arm], self.stores[arm], backend or Fake(), confirmation='TEST ONLY')

    def test_original_fallback_invariance_both_arms_invalid_and_errors(self):
        for arm in design.ARMS:
            summary = self.execute(arm, Fake(['not JSON', TimeoutError('TEST timeout')]))
            self.assertEqual((summary['valid_response_count'], summary['fallback_count'], summary['inference_error_count']), (1, 2, 1))
            records = runtime.verify_complete(self.jobs[arm], self.runs[arm])[2]
            for uid in self.jobs[arm].data.users[:2]:
                self.assertEqual(records[uid]['ranking'], ranker.control_a(self.jobs[arm].data.inputs[uid]))
                self.assertEqual(records[uid]['request']['candidate_ids'], list(self.jobs[arm].data.inputs[uid].candidate_ids))
            self.assertEqual(summary['actual_model_calls'], 0)
        first = self.jobs['F_shuffled'].data.users[0]
        presented_first = json.loads(self.jobs['F_shuffled'].prompts[first].split('\n', 1)[1])['candidate_assets'][:10]
        self.assertNotEqual([r['ISIN'] for r in presented_first], records[first]['ranking'])

    def test_strict_validation_rejects_duplicates_fences_aliases_and_wrong_count(self):
        item = self.jobs['F_shuffled'].data.inputs[self.jobs['F_shuffled'].data.users[0]]
        for raw in (json.dumps(list(item.candidate_ids[:9])), json.dumps([item.candidate_ids[0]] * 10),
                    '```json\n' + json.dumps(list(item.candidate_ids[:10])) + '\n```',
                    json.dumps(['UNKNOWN'] + list(item.candidate_ids[:9]))):
            self.assertTrue(ranker.response_or_fallback(item, raw)['fallback'])

    def test_completed_replay_and_restoration_make_no_new_calls(self):
        self.execute()
        fake = Fake()
        self.execute(backend=fake)
        self.assertEqual(fake.calls, [])
        restored = self.root / 'TEST_ONLY_F_RESTORED'
        runtime.restore(self.stores['F_shuffled'], restored)
        runtime.verify_complete(self.jobs['F_shuffled'], restored)
        runtime.execute(self.jobs['F_shuffled'], restored, self.stores['F_shuffled'], fake, confirmation='TEST ONLY')
        self.assertEqual(fake.calls, [])

    def test_unresolved_attempt_persists_and_never_retries(self):
        with self.assertRaises(KeyboardInterrupt):
            self.execute(backend=Fake([KeyboardInterrupt()]))
        fake = Fake()
        with self.assertRaises(shared.UncertainAttempt):
            self.execute(backend=fake)
        self.assertEqual(fake.calls, [])
        restored = self.root / 'TEST_ONLY_F_UNCERTAIN'
        runtime.restore(self.stores['F_shuffled'], restored)
        with self.assertRaises(shared.UncertainAttempt):
            runtime.inspect(self.jobs['F_shuffled'], restored)

    def test_resume_only_unattempted_users(self):
        arm = 'F_shuffled'
        second = shared.record_path(self.runs[arm], 'attempts', self.jobs[arm].data.users[1])
        write = cp.write_record
        def stop(path, value):
            if Path(path) == second:
                raise KeyboardInterrupt()
            return write(path, value)
        with patch.object(cp, 'write_record', side_effect=stop), self.assertRaises(KeyboardInterrupt):
            self.execute()
        fake = Fake()
        self.execute(backend=fake)
        self.assertEqual(len(fake.calls), 2)

    def test_corrupt_response_is_rejected(self):
        self.execute()
        p = shared.record_path(self.runs['F_shuffled'], 'responses', self.jobs['F_shuffled'].data.users[0])
        record = original.read_json(p)
        record['payload']['ranking'].reverse()
        cp.atomic_json(p, record)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            runtime.inspect(self.jobs['F_shuffled'], self.runs['F_shuffled'])

    def test_persistence_failure_prevents_generation(self):
        fake = Fake()
        with patch.object(cp, 'publish_locked', side_effect=OSError('TEST disk full')), self.assertRaises(OSError):
            self.execute(backend=fake)
        self.assertEqual(fake.calls, [])

    def test_arm_checkpoint_store_cannot_be_reused(self):
        self.execute('C_matched')
        fake = Fake()
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            runtime.execute(self.jobs['F_shuffled'], self.runs['F_shuffled'], self.stores['C_matched'], fake, confirmation='TEST ONLY')
        self.assertEqual(fake.calls, [])

    def test_runtime_failure_stops_after_one_fallback(self):
        fake = Fake([RuntimeError('TEST GPU lost')])
        with self.assertRaisesRegex(RuntimeError, 'stop before further users'):
            self.execute(backend=fake)
        self.assertEqual(len(fake.calls), 1)
        self.assertFalse((self.runs['F_shuffled'] / 'predictions.csv').exists())

    def test_confirmation_and_concurrent_writer_gates(self):
        a = 'F_shuffled'
        with self.assertRaises(ValueError):
            runtime.execute(self.jobs[a], self.runs[a], self.stores[a], Fake(), confirmation=runtime.CONFIRMATION)
        with original.exclusive_run(self.runs[a]), self.assertRaises(ValueError):
            self.execute()

    def test_no_official_or_truth_access_and_no_ml_imports(self):
        with ExitStack() as stack:
            for obj, name in ((shared, 'load_candidates'), (shared, 'execute'), (shared, 'preflight'),
                              (shared, 'load_backend'), (frozen, 'load_experiment'),
                              (frozen.starter, 'load_data'), (frozen.starter, 'ndcg10'), (data, 'development_truth')):
                stack.enter_context(patch.object(obj, name, side_effect=AssertionError('Forbidden inference data access')))
            stack.enter_context(patch.dict(sys.modules, {'torch': None, 'transformers': None}))
            self.execute()

    def test_evaluation_export_requires_both_complete_and_frozen_truth(self):
        path = self.root / 'TEST_ONLY_TRUTH.json'
        path.write_bytes(self.evaluation)
        self.execute('C_matched')
        with self.assertRaises(ValueError):
            evaluate.export(self.jobs, self.runs, path, self.root / 'COMPARE')
        self.execute('F_shuffled', Fake(['invalid']))
        result = evaluate.export(self.jobs, self.runs, path, self.root / 'COMPARE')
        self.assertEqual(result['status'], 'TEST ONLY')
        self.assertEqual(result['primary_paired_served_all_users']['users'], 3)
        self.assertEqual(result['valid_llm_in_both_arms_descriptive']['users'], 2)
        self.assertTrue(result['case_studies'])
        self.assertTrue((self.root / 'COMPARE/REPORT.md').is_file())
        report = evaluate.results_archive(self.jobs, self.runs, self.root / 'COMPARE', self.root / 'TEST_ONLY_RESULTS.zip')
        self.assertEqual(len(report['sha256']), 64)
        path.write_bytes(self.evaluation + b' ')
        with self.assertRaisesRegex(ValueError, 'evaluation artifact changed'):
            evaluate.export(self.jobs, self.runs, path, self.root / 'COMPARE_2')


class PairedEvaluation(unittest.TestCase):
    def test_agreement_has_rank_sensitivity_and_set_metrics(self):
        c = list(range(10))
        identical = evaluate.agreement(c, c)
        self.assertEqual(identical, {'top10_intersection': 10, 'jaccard': 1, 'rank_sensitive_prefix_overlap': 1})
        reversed_order = evaluate.agreement(c, c[::-1])
        self.assertEqual(reversed_order['jaccard'], 1)
        self.assertLess(reversed_order['rank_sensitive_prefix_overlap'], 1)
        self.assertEqual(evaluate.agreement(c, list(range(10, 20)))['jaccard'], 0)

    def test_paired_bootstrap_reproducible_and_constant_case(self):
        self.assertEqual(evaluate.bootstrap([.5] * 11)['lower'], .5)
        self.assertEqual(evaluate.bootstrap([-.25] * 100)['upper'], -.25)
        a = evaluate.bootstrap([-.2, .5, 0], replicates=1000)
        self.assertEqual(a, evaluate.bootstrap([-.2, .5, 0], replicates=1000))
        self.assertLessEqual(a['lower'], a['mean'])
        self.assertGreaterEqual(a['upper'], a['mean'])
        self.assertIsNone(evaluate.bootstrap([])['mean'])

    def test_paired_user_level_scores_and_retained_empty_users(self):
        jobs, raw = synthetic(100)
        evaluation = json.loads(raw)
        users = jobs['C_matched'].data.users
        records = {a: {} for a in design.ARMS}
        for uid in users:
            item = jobs['C_matched'].data.inputs[uid]
            for a, ranking in zip(design.ARMS, (list(item.candidate_ids[:10]), list(item.candidate_ids[20:30]))):
                records[a][uid] = {'ranking': ranking, 'fallback': False, 'raw_response': json.dumps(ranking),
                                   'failure_reason': None, 'inference_error': None}
        result, rows = evaluate.compare(jobs, records, evaluation, dict.fromkeys(design.ARMS, {}))
        self.assertEqual((result['primary_paired_served_all_users']['improved_users'],
                          result['primary_paired_served_all_users']['tied_users']), (11, 89))
        self.assertEqual(result['arms']['C_matched']['served_including_canonical_fallback']['users'], 100)
        self.assertEqual(result['arms']['F_shuffled']['served_including_canonical_fallback']['ndcg_at_10'], .11)
        self.assertEqual(result['arms']['F_shuffled']['served_including_canonical_fallback']['ndcg_at_10_nonempty'], 1)
        for row in rows:
            for p in row['f_positions']:
                self.assertEqual(jobs['F_shuffled'].data.inputs[row['user_id']].candidate_ids[p['original_position'] - 1], p['ISIN'])
        bins = result['arms']['F_shuffled']['presented_position_bins_genuine_valid_llm']
        self.assertEqual(sum(b['selected'] for b in bins), 1000)
        self.assertEqual(sum(b['candidate_exposures'] for b in bins), 5000)
        evaluation['users'].reverse()
        with self.assertRaisesRegex(ValueError, 'Matched user-level'):
            evaluate.compare(jobs, records, evaluation, {})


class SamplingAndNotebook(unittest.TestCase):
    def test_historical_generator_checks_inside_each_call_and_resets_seed42(self):
        config, model = supplied(), ResolverModel()
        class Output:
            def __getitem__(self, key):
                return [1, 2]
        seen = []
        def generate(**kwargs):
            conf = kwargs.pop('generation_config')
            kwargs.pop('input_ids')
            resolved, rest = model._prepare_generation_config(conf, **kwargs)
            seen.append(resolved.to_dict())
            return Output()
        model.generate = generate
        backend = sampling.HistoricalSamplingGenerator.__new__(sampling.HistoricalSamplingGenerator)
        backend.model, backend.generation_config = model, config
        backend.expected_sampling = sampling.expected_resolved(config.to_dict())
        backend.device = 'cpu'
        backend.torch = SimpleNamespace(manual_seed=Mock(), inference_mode=lambda: nullcontext())
        class Batch(dict):
            def to(self, device):
                return self
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = 'TEST RENDERED'
        tokenizer.return_value = Batch(input_ids=SimpleNamespace(shape=(1, 4)))
        tokenizer.decode.return_value = '[]'
        backend.tokenizer = tokenizer
        for _ in range(2):
            response = backend.generate('TEST PROMPT')
            sampling.verify_evidence(response, backend.expected_sampling)
            self.assertEqual(response['generation_resolution_stage'], 'inside model.generate before decoding dispatch')
        self.assertEqual(backend.torch.manual_seed.call_args_list, [unittest.mock.call(42)] * 2)
        self.assertEqual(len(seen), 2)
        for value in seen:
            self.assertEqual((value['do_sample'], value['temperature'], value['top_p'], value['top_k']), (True, .6, .95, 0))
            self.assertEqual((value['num_beams'], value['num_return_sequences'], value['max_new_tokens']), (1, 1, 512))
        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs['enable_thinking'])
        self.assertFalse(tokenizer.call_args.kwargs['truncation'])

    def test_real_model_loading_requires_confirmation(self):
        jobs, _ = synthetic()
        with patch.object(shared, 'load_backend') as load, self.assertRaises(ValueError):
            runtime.load_backend(jobs['C_matched'], 'unused', confirmation='')
        load.assert_not_called()

    def test_notebook_numbering_syntax_and_manual_gates(self):
        nb = original.read_json(Path(__file__).with_name('Colab_F.ipynb'))
        code = {c['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}
        self.assertEqual(set(code), {f'c{i}' for i in range(1, 12)})
        for key, value in code.items():
            compile(value, key, 'exec')
        for i in range(1, 7):
            calls = [n for n in ast.walk(ast.parse(code[f'c{i}'])) if isinstance(n, ast.Call)]
            self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr in ('generate', 'execute', 'load_backend') for n in calls))
        self.assertIn("CONFIRM_F = ''", code['c7'])
        self.assertIn("CONFIRM_INFERENCE = ''", code['c8'])
        self.assertIn('local_files_only=True', code['c5'])
        self.assertIn("/content/drive/MyDrive/final_gsb_artem/hf_cache", code['c2'])

    def test_environment_pins_equal_official_c(self):
        own = Path(__file__).with_name('requirements-colab.txt').read_text().splitlines()
        old = (runtime.ROOT / 'final_ranker_artem/requirements-colab.txt').read_text().splitlines()
        self.assertEqual([x for x in own if x and not x.startswith('#')], [x for x in old if x and not x.startswith('#')])

    def test_bundle_cli_has_no_ml_dependency(self):
        script = "import sys; sys.modules.update({'torch':None,'transformers':None}); from dev_position_f_artem import bundle; bundle.main(['--help'])"
        result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pinned_environment_blocker_prevents_install(self):
        jobs, _ = synthetic()
        job = jobs['C_matched']
        job.reference['backend_metadata']['torch_version'] = 'EXPECTED'
        with patch.object(shared, 'environment_report', return_value={'versions': {'torch': 'OTHER'}}), \
                patch.object(environment.subprocess, 'run') as pip, self.assertRaises(ValueError):
            environment.setup(job, 'unused', 'unused', install=True)
        pip.assert_not_called()


class FullSyntheticPair(unittest.TestCase):
    def test_100_users_two_arm_checkpoint_export_and_resume(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_F_100_PAIR_') as directory:
            root = Path(directory)
            jobs, evaluation = synthetic(100)
            records = {}
            for arm, job in jobs.items():
                run, store, fake = root / ('TEST_ONLY_F_' + arm), root / ('STORE_' + arm), Fake()
                runtime.initialize(job, run)
                runtime.save_preflight(job, run, fake, {u: 'TEST F\n' + job.prompts[u] for u in job.data.users},
                                       dict.fromkeys(job.data.users, 100))
                summary = runtime.execute(job, run, store, fake, confirmation='TEST ONLY')
                self.assertEqual((summary['users'], summary['actual_model_calls'], len(fake.calls)), (100, 0, 100))
                self.assertEqual(len((run / 'predictions.csv').read_bytes().splitlines()), 1001)
                restored = root / ('TEST_ONLY_F_RESTORED_' + arm)
                runtime.restore(store, restored)
                records[arm] = runtime.verify_complete(job, restored)[2]
            result, _ = evaluate.compare(jobs, records, json.loads(evaluation), dict.fromkeys(design.ARMS, {}))
            self.assertEqual(result['primary_paired_served_all_users']['users'], 100)
            self.assertEqual(result['status'], 'TEST ONLY')


@unittest.skipUnless(os.environ.get('DEV_F_INTEGRATION') == '1', 'Set DEV_F_INTEGRATION=1 for archived June-only checks')
class ArchivedJune(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = Path.home() / 'Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip'
        cls.files, cls.rankings, cls.saved, cls.reference = data.archived_inputs(cls.archive)
        cls.inputs, cls.prompts, cls.protocol, _ = data.from_files(cls.files)
        cls.jobs = {a: design.make_job(cls.inputs, cls.prompts, cls.reference, {}, a) for a in design.ARMS}

    def test_exact_archived_prompts_all_100_bytes_including_rendered_chat_reference(self):
        with zipfile.ZipFile(self.archive) as z:
            records = [json.loads(line) for line in z.read('qwen_run/responses.jsonl').splitlines()]
        for uid, record in zip(self.inputs.users, records):
            self.assertEqual(self.jobs['C_matched'].prompts[uid].encode('utf-8'), record['request']['prompt'].encode('utf-8'))
            self.assertIn(self.prompts[uid], record['generation']['rendered_prompt'])
        self.assertEqual(len(records), 100)

    def test_all_archived_candidate_features_invariant_and_prompt_only_order(self):
        for uid in self.inputs.users:
            c = self.jobs['C_matched'].prompts[uid]
            f = self.jobs['F_shuffled'].prompts[uid]
            self.assertEqual(c.split('\n', 1)[0], f.split('\n', 1)[0])
            cpayload, fpayload = [json.loads(v.split('\n', 1)[1]) for v in (c, f)]
            ca, fa = cpayload.pop('candidate_assets'), fpayload.pop('candidate_assets')
            self.assertEqual(cpayload, fpayload)
            self.assertEqual({r['ISIN']: r for r in ca}, {r['ISIN']: r for r in fa})
            self.assertNotEqual(ca, fa)
        self.assertEqual(frozen.candidate_list_hash(self.inputs.users, self.inputs.inputs), data.CANDIDATE_HASH)

    def test_frozen_june_truth_and_historical_context_only(self):
        truth = data.development_truth(Path.home() / 'Project/data/FAR-Trans', self.inputs.users, self.protocol)
        result = data.reference_evaluation(self.inputs, self.protocol, truth, self.rankings, self.saved, self.reference)
        self.assertEqual((len(truth), sum(bool(v) for v in truth.values())), (100, 11))
        self.assertEqual(result['c_metrics']['ndcg_at_10'], data.C_SCORE)

    def test_real_development_failure_case_has_raw_response_and_positions(self):
        case = bundle.historical_case(self.archive, self.inputs)
        self.assertIsInstance(case['raw_response'], str)
        self.assertTrue(case['failure_reason'])
        self.assertEqual(case['canonical_fallback'], list(self.inputs.inputs[case['user_id']].candidate_ids[:10]))
        self.assertEqual(case['fallback_original_and_presented_positions'], list(range(1, 11)))
        self.assertTrue(case['recognized_raw_candidate_positions'])


if __name__ == '__main__':
    unittest.main()

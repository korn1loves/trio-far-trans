"""CPU-only fixed-component contracts and opt-in real June Dev100 integration."""
from __future__ import annotations

from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

from ranker_artem import adapter as frozen, ranker
from dev_model_e_artem import data
from final_ranker_artem import runtime as shared
from . import audit, evaluate, experiment


def synthetic(count=3, *, zero_history=False):
    users = tuple(f'SYNTHETIC-B-USER-{i}' for i in range(count))
    ids = tuple(f'SYNTHETIC-ASSET-{i:03d}' for i in reversed(range(50)))
    candidates = []
    for i, isin in enumerate(ids):
        buy_count, last = ((1, '2021-05-31') if i == 0 else (8, '2020-12-03') if i == 1
                           else (4, '2020-06-01') if i == 2 else (0, None))
        if zero_history:
            buy_count, last = 0, None
        candidates.append(frozen.Candidate(isin, 'Synthetic B', '2020-01-01', buy_count, last, i + 1))
    item = frozen.RankerInput(data.CUTOFF, tuple(candidates))
    inputs = shared.Inputs(users, dict.fromkeys(users, item), ids + ('SYNTHETIC-OUTSIDE-CANDIDATES',), 'TEST ONLY', {})
    truth = {u: {ids[0], 'SYNTHETIC-OUTSIDE-CANDIDATES'} if i < min(11, count) else set() for i, u in enumerate(users)}
    return inputs, truth


class ComponentContracts(unittest.TestCase):
    def setUp(self):
        self.inputs, self.truth = synthetic()
        self.item = self.inputs.inputs[self.inputs.users[0]]
        self.features = ranker.frequency_recency_scores(self.item)

    def test_exact_fixed_methods_and_frozen_half_life(self):
        value = experiment.settings()
        self.assertEqual(value['methods'], {'B': {'F': .45, 'R': .45, 'P': .1},
                         'B1': {'F': 1., 'R': 0., 'P': 0.}, 'B2': {'F': 0., 'R': 1., 'P': 0.},
                         'B3': {'F': .5, 'R': .5, 'P': 0.}})
        self.assertEqual(value['half_life_days'], 180)
        self.assertFalse(value['parameters_tuned'])
        self.assertFalse(value['replacement_selection'])
        with self.assertRaises(TypeError):
            experiment.WEIGHTS['B1'] = (0., 0., 1.)
        with self.assertRaises(ValueError):
            experiment.component_scores(self.features, 'TUNED')
        with patch.object(ranker, 'HALF_LIFE_DAYS', 90), self.assertRaisesRegex(ValueError, 'settings changed'):
            experiment.settings()

    def test_original_normalization_and_180_day_half_life(self):
        a, b = [self.features[i] for i in self.item.candidate_ids[:2]]
        self.assertEqual(a['F'], math.log1p(1) / math.log1p(8))
        self.assertEqual(a['R'], 2 ** (-1 / 180))
        self.assertEqual(b['R'], .5)
        self.assertEqual(a['P'], math.log1p(1) / math.log1p(50))

    def test_original_b_arithmetic_and_ranking_delegate_parity(self):
        scores = experiment.component_scores(self.features, 'B')
        self.assertEqual(scores, {isin: f['score'] for isin, f in self.features.items()})
        self.assertEqual(experiment.ranking(self.item, self.features, 'B'), ranker.control_b(self.item))

    def test_frequency_only_ignores_recency_and_popularity(self):
        baseline = experiment.ranking(self.item, self.features, 'B1')
        self.assertEqual(baseline[:3], list(self.item.candidate_ids[1:3]) + [self.item.candidate_ids[0]])
        changed = copy.deepcopy(self.features)
        for i, f in enumerate(changed.values()):
            f['P'], f['R'] = i * 100, i * 1000
        self.assertEqual(experiment.ranking(self.item, changed, 'B1'), baseline)

    def test_recency_only_ignores_frequency_and_popularity(self):
        baseline = experiment.ranking(self.item, self.features, 'B2')
        self.assertEqual(baseline[:3], list(self.item.candidate_ids[:3]))
        changed = copy.deepcopy(self.features)
        for i, f in enumerate(changed.values()):
            f['F'], f['P'] = i * 100, i * 1000
        self.assertEqual(experiment.ranking(self.item, changed, 'B2'), baseline)

    def test_equal_frequency_recency_without_popularity(self):
        scores = experiment.component_scores(self.features, 'B3')
        for isin, f in self.features.items():
            self.assertEqual(scores[isin], .5 * f['F'] + .5 * f['R'])
        changed = copy.deepcopy(self.features)
        for f in changed.values():
            f['P'] = 9999
        self.assertEqual(experiment.component_scores(changed, 'B3'), scores)

    def test_all_component_ties_preserve_nonlexical_canonical_order(self):
        inputs, _ = synthetic(zero_history=True)
        item = inputs.inputs[inputs.users[0]]
        features = ranker.frequency_recency_scores(item)
        for m in ('B1', 'B2', 'B3'):
            self.assertEqual(experiment.ranking(item, features, m), list(item.candidate_ids[:10]))
        self.assertNotEqual(list(item.candidate_ids[:10]), sorted(item.candidate_ids)[:10])

    def test_zero_denominators_and_unseen_recency_stay_zero(self):
        item = frozen.RankerInput(data.CUTOFF, tuple(frozen.Candidate(c.isin, c.name, c.metadata_timestamp, 0, None, 0)
                                                   for c in self.item.candidates))
        features = ranker.frequency_recency_scores(item)
        self.assertTrue(all(f['F'] == f['R'] == f['P'] == 0 for f in features.values()))
        for m in experiment.METHODS:
            self.assertEqual(experiment.ranking(item, features, m), list(item.candidate_ids[:10]))

    def test_noncanonical_features_and_official_kind_rejected(self):
        with self.assertRaises(ValueError):
            experiment.ranking(self.item, dict(reversed(list(self.features.items()))), 'B1')
        inputs = copy.copy(self.inputs)
        inputs.kind = 'OFFICIAL'
        with self.assertRaisesRegex(ValueError, 'official-data'):
            experiment.evaluate(inputs, self.truth)


class EvaluationContracts(unittest.TestCase):
    def test_matched_user_metrics_truth_denominator_and_feature_invariance(self):
        inputs, truth = synthetic(100)
        original = copy.deepcopy(inputs.inputs)
        result, rows, predictions, features = experiment.evaluate(inputs, truth)
        self.assertEqual(inputs.inputs, original)
        self.assertEqual(len(rows), 400)
        self.assertEqual(tuple(predictions), inputs.users)
        expected_ndcg = 1 / (1 + 1 / math.log2(3))
        for m in experiment.METHODS:
            metrics = result['methods'][m]['metrics']
            self.assertEqual((metrics['users'], metrics['nonempty_truth_users'], metrics['empty_truth_users']), (100, 11, 89))
            comparison = result['methods'][m]['paired_vs_b']['all_users']
            self.assertEqual(comparison['improved_users'] + comparison['worsened_users'] + comparison['tied_users'], 100)
        self.assertEqual(next(r['ndcg_at_10'] for r in rows if r['method'] == 'B2'), expected_ndcg)
        self.assertEqual(result['methods']['B']['paired_vs_b']['all_users']['tied_users'], 100)
        self.assertEqual(result['methods']['B']['paired_vs_b']['all_users']['paired_bootstrap_95_ci']['lower'], 0)
        self.assertEqual(sum(r['relevant_count'] == 0 for r in rows), 89 * 4)
        for uid in inputs.users:
            for m in experiment.METHODS:
                frozen.starter.validate_ranking(predictions[uid][m], inputs.inputs[uid].candidate_ids)

    def test_paired_bootstrap_exact_seed_replicates_and_global_rng_independence(self):
        before = random.getstate()
        ci = experiment.paired.bootstrap([.5] * 11)
        self.assertEqual((ci['replicates'], ci['seed'], ci['lower'], ci['upper']), (20000, 2027, .5, .5))
        self.assertEqual(random.getstate(), before)
        mixed = [.25, -.75, 0, 0]
        self.assertEqual(experiment.paired.bootstrap(mixed), experiment.paired.bootstrap(mixed))

    def test_missing_reordered_or_ineligible_truth_fails(self):
        inputs, truth = synthetic()
        for changed in ({u: truth[u] for u in reversed(inputs.users)}, {u: truth[u] for u in inputs.users[1:]},
                        {u: {'NOT-ELIGIBLE'} for u in inputs.users}):
            with self.assertRaises(ValueError):
                experiment.evaluate(inputs, changed)

    def test_no_gpu_llm_or_official_pipeline_access(self):
        inputs, truth = synthetic()
        with ExitStack() as stack:
            for obj, name in ((shared, 'load_candidates'), (shared, 'execute'), (shared, 'load_backend'),
                              (frozen, 'load_experiment'), (frozen.starter, 'load_data')):
                stack.enter_context(patch.object(obj, name, side_effect=AssertionError('Forbidden official/model access')))
            stack.enter_context(patch.dict(sys.modules, {'torch': None, 'transformers': None, 'huggingface_hub': None}))
            experiment.evaluate(inputs, truth)

    def test_cli_help_needs_no_ml_packages(self):
        script = "import sys; sys.modules.update({'torch':None,'transformers':None}); from dev_b_ablation_artem import evaluate; evaluate.main(['--help'])"
        completed = subprocess.run([sys.executable, '-B', '-c', script], text=True, capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_existing_or_repository_output_fails_before_loading_data(self):
        with patch.object(experiment, 'load_development') as load, self.assertRaises(ValueError):
            evaluate.run('unused', 'unused', evaluate.ROOT / 'dev_b_ablation_artem', '/tmp/unused_B_RESULT.zip', 'TEST ONLY')
        load.assert_not_called()

    def test_incomplete_or_duplicate_archive_rejected(self):
        with self.assertRaises(ValueError):
            evaluate.verify_files({})
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_B_ZIP_') as directory:
            path = Path(directory) / 'duplicate.zip'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                with zipfile.ZipFile(path, 'x') as archive:
                    archive.writestr('manifest.json', '{}')
                    archive.writestr('manifest.json', '{}')
            with self.assertRaisesRegex(ValueError, 'duplicates'):
                evaluate.verify(path)

    def test_preservation_inventory_includes_previous_f_source_and_excludes_new_package(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_B_AUDIT_') as directory:
            root = Path(directory)
            for package in ('dev_position_f_artem', 'dev_b_ablation_artem'):
                (root / package).mkdir()
                (root / package / 'source.py').write_text('# TEST ONLY\n')
            files = audit.inventory([root])
            self.assertEqual(list(files), [str((root / 'dev_position_f_artem/source.py').resolve())])


@unittest.skipUnless(os.environ.get('DEV_B_ABLATION_INTEGRATION') == '1', 'Set DEV_B_ABLATION_INTEGRATION=1 for real June Dev100 checks')
class ArchivedJune(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = Path.home() / 'Project/session3_inputs/Trio_Artem_Qwen3_results_COMPLETE.zip'
        cls.dataset = Path.home() / 'Project/data/FAR-Trans'
        cls.inputs, cls.files, cls.protocol, cls.truth, cls.reference = experiment.load_development(cls.archive, cls.dataset)
        cls.result, cls.rows, cls.predictions, cls.features = experiment.evaluate(cls.inputs, cls.truth)

    def test_original_b_exact_all_and_nonempty_archive_parity(self):
        verification = experiment.verify_original_b(self.result, self.rows, self.predictions, self.reference, self.inputs.users)
        self.assertEqual(verification['exact_top10_prediction_users'], 100)
        self.assertEqual(verification['exact_per_user_metrics'], 100)
        self.assertEqual(self.result['methods']['B']['metrics']['ndcg_at_10'], 0.03317786607918255)
        self.assertEqual(self.result['methods']['B']['metrics']['ndcg_at_10_nonempty'], 0.301616964356205)

    def test_original_protocol_candidate_features_and_retention(self):
        self.assertEqual(self.protocol['protocol_hash'], data.PROTOCOL_HASH)
        self.assertEqual((self.protocol['cutoff'], self.protocol['end_exclusive']), ('2021-06-01', '2021-07-01'))
        self.assertEqual(frozen.candidate_list_hash(self.inputs.users, self.inputs.inputs), data.CANDIDATE_HASH)
        self.assertEqual((len(self.truth), sum(bool(v) for v in self.truth.values())), (100, 11))
        for value in self.result['methods'].values():
            self.assertEqual(value['metrics']['users'], 100)
            self.assertEqual(value['paired_vs_b']['all_users']['paired_bootstrap_95_ci']['replicates'], 20000)

    def test_reference_tampering_is_rejected(self):
        changed = copy.deepcopy(self.reference)
        changed['metrics']['ndcg_at_10'] += 1e-10
        with self.assertRaisesRegex(ValueError, 'aggregate'):
            experiment.verify_original_b(self.result, self.rows, self.predictions, changed, self.inputs.users)
        changed = copy.deepcopy(self.reference)
        changed['rankings'][self.inputs.users[0]].reverse()
        with self.assertRaisesRegex(ValueError, 'per-user/prediction'):
            experiment.verify_original_b(self.result, self.rows, self.predictions, changed, self.inputs.users)

    def test_results_packaging_roundtrip_checksums_and_tampering(self):
        with tempfile.TemporaryDirectory(prefix='TEST_ONLY_B_FULL_EXPORT_') as directory:
            root = Path(directory)
            source = {'implementation_commit': 'TEST ONLY', 'source_sha256': {
                n: frozen.sha256_file(evaluate.ROOT / n) for n in evaluate.SOURCES}}
            with patch.object(evaluate, 'provenance', return_value=source), \
                    patch.object(experiment, 'load_development', return_value=(self.inputs, self.files, self.protocol, self.truth, self.reference)), \
                    patch.dict(sys.modules, {'torch': None, 'transformers': None, 'huggingface_hub': None}):
                result = evaluate.run(self.archive, self.dataset, root / 'TEST_ONLY_RESULT', root / 'TEST_ONLY_RESULTS.zip', 'TEST ONLY')
            self.assertEqual((result['per_user_rows'], result['prediction_rows']), (400, 4000))
            self.assertEqual(len(result['archive_sha256']), 64)
            self.assertTrue(Path(result['machine_readable_receipt']).is_file())
            self.assertTrue(Path(result['checksum_file']).is_file())
            with zipfile.ZipFile(root / 'TEST_ONLY_RESULTS.zip') as archive:
                files = {n: archive.read(n) for n in archive.namelist()}
            files['results/predictions.csv'] += b'broken\n'
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                evaluate.verify_files(files)


if __name__ == '__main__':
    unittest.main()

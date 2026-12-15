from __future__ import annotations

import csv
import json
import math
import os
import shutil
import time
import unittest
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import dev_temporal_robustness as target


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("FAR_TRANS_DATA_DIR", ROOT.parent / "data" / "FAR-Trans"))
ARCHIVE_ENV = os.environ.get("FAR_TRANS_REFERENCE_ARCHIVE")
ARCHIVE = Path(ARCHIVE_ENV) if ARCHIVE_ENV else None
WINDOWS = Path(os.environ.get("FAR_TRANS_WINDOWS_FILE", target.DEFAULT_WINDOWS))


def write_csv(path, header, values):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(values)


def synthetic_data(root):
    root = Path(root)
    assets = [(f"A{i:02d}", "2020-01-01", f"Asset {i}") for i in range(1, 59)]
    write_csv(root / "asset_information.csv", ["ISIN", "timestamp", "name"], assets)
    prices = [(f"A{i:02d}", "2020-05-01", "10.0") for i in range(1, 56)]
    prices.append(("A57", "2020-05-01", "0.0"))
    write_csv(root / "close_prices.csv", ["ISIN", "timestamp", "closePrice"], prices)
    profiles = [
        ("u1", "2020-01-01"),
        ("u1", "2020-05-01"),
        ("u2", "2020-01-01"),
        ("u3", "2020-01-01"),
        ("u4", "2020-06-01"),
    ]
    write_csv(root / "customer_information.csv", ["customerID", "timestamp"], profiles)
    transactions = []
    for index in range(1, 51):
        transactions.append((str(index), "Buy", f"A{index:02d}", "u1", "2020-05-01"))
    transactions.extend(
        [
            ("51", "Buy", "A51", "u1", "2020-06-01"),
            ("52", "Buy", "A01", "u1", "2020-06-15"),
            ("53", "Buy", "A02", "u1", "2020-06-01"),
            ("54", "Buy", "A03", "u1", "2020-06-30"),
            ("55", "Buy", "A04", "u1", "2020-07-01"),
            ("56", "Buy", "A05", "u1", "2020-05-31"),
            ("57", "Buy", "A06", "u1", "2020-05-01"),
            ("57", "Buy", "A06", "u1", "2020-05-01"),
            ("-1", "Buy", "A07", "u1", "2020-05-01"),
            ("58", "Sell", "A08", "u1", "2020-05-01"),
            ("59", "Buy", "A56", "u1", "2020-05-01"),
            ("60", "Buy", "A57", "u1", "2020-05-01"),
            ("61", "Buy", "A58", "u1", "2020-05-01"),
            ("62", "Buy", "A01", "u2", "2020-05-01"),
            ("63", "Buy", "A09", "u5", "2020-05-01"),
            ("64", "Buy", "A10", "u3", "2020-05-01"),
        ]
    )
    write_csv(
        root / "transactions.csv",
        ["transactionID", "transactionType", "ISIN", "customerID", "timestamp"],
        transactions,
    )
    return root


def fake_scores():
    return {
        "A": {"u1": 0.0, "u2": 0.0},
        "B": {"u1": 1.0, "u2": 0.5},
        "B1": {"u1": 2.0, "u2": 0.0},
        "B2": {"u1": 0.0, "u2": 0.0},
        "B3": {"u1": 1.5, "u2": 0.0},
    }


def fake_result(window_id, users, scores, relevant_counts):
    return {
        "window": {"id": window_id},
        "users": list(users),
        "user_set": set(users),
        "scores": scores,
        "relevant_counts": relevant_counts,
    }


class TemporalRobustnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_root = Path(os.environ.get("TEMP", ".")) / f"far-trans-synthetic-{os.getpid()}-{time.time_ns()}"
        cls.temp_root.mkdir(parents=True, exist_ok=False)
        synthetic_data(cls.temp_root)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_root, ignore_errors=True)

    def test_dev100_parity(self):
        if not DATA_DIR.is_dir() or ARCHIVE is None or not ARCHIVE.is_file():
            self.skipTest("reference data or archive unavailable")
        result = target.parity_dev100(DATA_DIR, ARCHIVE)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["candidates_exact"], 100)
        self.assertEqual(result["candidate_feature_records_exact"], 100)
        self.assertEqual(result["truth_exact"], 100)
        self.assertLessEqual(result["max_feature_abs_diff"], 1e-12)
        self.assertLessEqual(result["max_score_abs_diff"], 1e-12)
        self.assertLessEqual(result["max_interval_abs_diff"], 1e-12)
        self.assertTrue(result["intervals_exact"])
        self.assertTrue(result["b2_equals_a"])

    def test_loader_cutoffs_truth_universe_and_exclusions(self):
        window = target.load_window(self.temp_root, "2020-06-01")
        self.assertEqual(window.end_exclusive, "2020-07-01")
        self.assertEqual(len(window.assets), 55)
        self.assertNotIn("A56", window.assets)
        self.assertNotIn("A57", window.assets)
        self.assertNotIn("A58", window.assets)
        self.assertEqual(window.truth["u1"], {"A51", "A01", "A02", "A03"})
        self.assertEqual(window.truth.get("u2", set()), set())
        self.assertEqual(window.truth.get("u3", set()), set())
        self.assertEqual(window.history["u1"]["A05"], 2)
        self.assertEqual(window.history["u1"]["A06"], 2)
        self.assertEqual(window.history["u1"]["A01"], 1)
        self.assertEqual(window.last_buy["u1"]["A05"], "2020-05-31")
        self.assertEqual(window.last_buy["u1"]["A01"], "2020-05-01")
        self.assertEqual(
            window.excluded_rows,
            {"exact_duplicate_rows": 1, "reconstructed_initial_position_rows": 1},
        )
        self.assertIn("u3", window.profiles)
        self.assertNotIn("u4", window.profiles)
        self.assertNotIn("u5", window.profiles)
        for values in window.last_buy.values():
            for last_buy in values.values():
                self.assertLess(last_buy, "2020-06-01")

    def test_window_evaluation_candidate_truth_and_no_leakage(self):
        result = target.evaluate_window(
            self.temp_root,
            {"id": "T1", "cutoff": "2020-06-01", "end_exclusive": "2020-07-01"},
        )
        self.assertEqual(result["metrics"]["A"]["users"], 3)
        self.assertEqual(result["metrics"]["A"]["nonempty_truth_users"], 1)
        self.assertEqual(result["metrics"]["A"]["empty_truth_users"], 2)
        self.assertEqual(result["out_of_pool_truth"], 1)
        self.assertTrue(result["b2_equals_a"])
        self.assertEqual(set(result["candidates"]["u1"]), {f"A{i:02d}" for i in range(1, 51)})
        self.assertNotIn("A51", result["candidates"]["u1"])
        for uid in result["users"]:
            self.assertEqual(len(result["candidates"][uid]), 50)
            self.assertEqual(len(set(result["candidates"][uid])), 50)
            self.assertLessEqual(set(result["candidates"][uid]), set(result["assets"]))
            self.assertEqual(len(result["rankings"]["A"][uid]), 10)
            self.assertEqual(len(set(result["rankings"]["A"][uid])), 10)
            self.assertLessEqual(set(result["rankings"]["A"][uid]), set(result["candidates"][uid]))
            self.assertGreaterEqual(result["scores"]["A"][uid], 0.0)
            self.assertLessEqual(result["scores"]["A"][uid], 1.0)
            for isin in result["candidates"][uid]:
                self.assertLess(result["assets"][isin]["timestamp"][:10], "2020-06-01")
            for isin, last_buy in result["last_buy"].get(uid, {}).items():
                self.assertLess(last_buy, "2020-06-01")
        self.assertGreater(result["scores"]["A"]["u1"], 0.0)
        self.assertEqual(result["scores"]["A"]["u2"], 0.0)
        self.assertEqual(result["scores"]["A"]["u3"], 0.0)
        self.assertEqual(result["truth"]["u1"], {"A51", "A01", "A02", "A03"})

    def test_feature_normalization(self):
        features = target.features_for_user(
            ("X", "Y", "Z"),
            Counter({"X": 2, "Y": 1}),
            {"X": "2020-06-01", "Y": (date(2020, 6, 1) - timedelta(days=180)).isoformat()},
            {"X": 2, "Y": 1, "Z": 0},
            date(2020, 6, 1),
        )
        self.assertEqual(features["X"]["canonical_position"], 0)
        self.assertAlmostEqual(features["X"]["F"], 1.0)
        self.assertAlmostEqual(features["Y"]["F"], math.log1p(1) / math.log1p(2))
        self.assertEqual(features["Z"]["F"], 0.0)
        self.assertAlmostEqual(features["X"]["R"], 1.0)
        self.assertAlmostEqual(features["Y"]["R"], 0.5)
        self.assertEqual(features["Z"]["R"], 0.0)
        self.assertAlmostEqual(features["X"]["P"], 1.0)
        self.assertAlmostEqual(features["Y"]["P"], math.log1p(1) / math.log1p(2))
        self.assertEqual(features["Z"]["P"], 0.0)
        zeros = target.features_for_user(("Z",), Counter(), {}, {"Z": 0}, date(2020, 6, 1))
        self.assertEqual((zeros["Z"]["F"], zeros["Z"]["R"], zeros["Z"]["P"]), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            target.features_for_user(("X",), Counter({"X": 1}), {}, {"X": 1}, date(2020, 6, 1))

    def test_ranking_ties_and_b2_identity(self):
        candidate_ids = tuple(f"A{i:02d}" for i in range(10, 20))
        features = {
            isin: {"canonical_position": position, "F": 0.0, "R": 0.0, "P": 0.0}
            for position, isin in enumerate(candidate_ids)
        }
        features["A10"]["F"] = 1.0
        features["A11"]["F"] = 1.0
        features["A10"]["canonical_position"] = 5
        features["A11"]["canonical_position"] = 5
        ranking = target.rank_for_method(candidate_ids, features, "B1")
        self.assertEqual(ranking[:2], ["A10", "A11"])
        features["A10"]["F"] = 0.0
        features["A12"]["F"] = 1.0
        features["A12"]["canonical_position"] = 2
        features["A11"]["canonical_position"] = 3
        ranking = target.rank_for_method(candidate_ids, features, "B1")
        self.assertEqual(ranking[:2], ["A12", "A11"])
        self.assertEqual(target.rank_for_method(candidate_ids, features, "A"), list(candidate_ids[:10]))
        recency = {
            isin: {"canonical_position": position, "F": 0.0, "R": 1.0 - position * 0.01, "P": 0.0}
            for position, isin in enumerate(candidate_ids)
        }
        self.assertEqual(
            target.rank_for_method(candidate_ids, recency, "B2"),
            target.rank_for_method(candidate_ids, recency, "A"),
        )

    def test_ranking_validation(self):
        candidate_ids = tuple(f"A{i:02d}" for i in range(1, 11))
        self.assertEqual(target.validate_ranking(list(candidate_ids), candidate_ids), list(candidate_ids))
        with self.assertRaises(ValueError):
            target.validate_ranking(list(candidate_ids[:9]), candidate_ids)
        with self.assertRaises(ValueError):
            target.validate_ranking([candidate_ids[0]] * 10, candidate_ids)
        with self.assertRaises(ValueError):
            target.validate_ranking(["ZZZ"] + list(candidate_ids[1:]), candidate_ids)

    def test_ndcg(self):
        ranking = [f"A{i:02d}" for i in range(1, 11)]
        self.assertEqual(target.ndcg10(ranking, set()), 0.0)
        self.assertAlmostEqual(target.ndcg10(ranking, set(ranking)), 1.0)
        truth = {"A01", "A03"}
        expected = (1 / math.log2(2) + 1 / math.log2(4)) / (1 / math.log2(2) + 1 / math.log2(3))
        self.assertAlmostEqual(target.ndcg10(ranking, truth), expected)
        self.assertAlmostEqual(target.ndcg10(ranking, set(ranking) | {"ZZZ"}), 1.0)

    def test_bootstrap_quantiles_reproducibility_and_shared_indices(self):
        self.assertEqual(target.linear_quantile([0.0, 10.0], 0.5), 5.0)
        self.assertEqual(target.linear_quantile([0.0, 10.0], 0.025), 0.25)
        self.assertEqual(target.linear_quantile([0.0, 10.0], 0.975), 9.75)
        first = target.bootstrap_stdlib([1.0, 2.0, 3.0], replicates=500, seed=2027)
        second = target.bootstrap_stdlib([1.0, 2.0, 3.0], replicates=500, seed=2027)
        self.assertEqual(first, second)
        self.assertEqual(first["users"], 3)
        self.assertAlmostEqual(first["mean"], 2.0)
        self.assertLessEqual(first["lower"], first["mean"])
        self.assertGreaterEqual(first["upper"], first["mean"])
        self.assertEqual(target.bootstrap_stdlib([])["mean"], None)
        if target.np is None:
            self.skipTest("NumPy unavailable")
        multi = target.bootstrap_numpy_multi({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]}, replicates=500, seed=2027)
        self.assertEqual(multi, target.bootstrap_numpy_multi({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]}, replicates=500, seed=2027))
        self.assertEqual(multi["a"]["lower"], multi["b"]["lower"])
        self.assertEqual(multi["a"]["upper"], multi["b"]["upper"])
        self.assertAlmostEqual(multi["a"]["mean"], 2.0)
        self.assertTrue(multi["a"]["shared_user_indices"])
        empty = target.bootstrap_numpy_multi({"a": []})
        self.assertEqual(empty["a"], {"mean": None, "lower": None, "upper": None, "users": 0})

    def test_window_comparisons(self):
        result = fake_result("T1", ["u1", "u2"], fake_scores(), {"u1": 1, "u2": 0})
        comparisons = target.window_comparisons(result)
        all_users = comparisons["all_users"]["B_minus_A"]
        nonempty = comparisons["nonempty_users"]["B_minus_A"]
        self.assertEqual((all_users["users"], all_users["improved_users"], all_users["tied_users"], all_users["worsened_users"]), (2, 2, 0, 0))
        self.assertAlmostEqual(all_users["mean_paired_difference"], 0.75)
        self.assertEqual(nonempty["users"], 1)
        self.assertAlmostEqual(nonempty["mean_paired_difference"], 1.0)
        self.assertEqual(comparisons["all_users"]["B2_minus_A"]["improved_users"], 0)
        self.assertEqual(comparisons["all_users"]["B2_minus_A"]["tied_users"], 2)
        self.assertEqual(comparisons["all_users"]["B2_minus_A"]["paired_bootstrap_95_ci"]["lower"], 0.0)
        self.assertEqual(comparisons["all_users"]["B2_minus_A"]["paired_bootstrap_95_ci"]["upper"], 0.0)

    def test_panel_average_within_user_then_bootstrap(self):
        scores = fake_scores()
        results = [
            fake_result("W1", ["u1", "u2"], scores, {"u1": 1, "u2": 0}),
            fake_result("W2", ["u1", "u2"], scores, {"u1": 1, "u2": 0}),
            fake_result("W3", ["u1", "u2"], scores, {"u1": 1, "u2": 0}),
            fake_result("W4", ["u1"], scores, {"u1": 1}),
        ]
        panel = target.panel_results(results)
        self.assertEqual(panel["panel_windows"], ["W1", "W2", "W3", "W4"])
        self.assertEqual(panel["panel_users"], 1)
        self.assertAlmostEqual(panel["comparisons"]["B_minus_A"]["mean_paired_difference"], 1.0)
        self.assertEqual(panel["comparisons"]["B_minus_A"]["improved_users"], 1)
        self.assertEqual(panel["comparisons"]["B_minus_A"]["paired_bootstrap_95_ci"]["lower"], 1.0)
        self.assertEqual(panel["comparisons"]["B_minus_A"]["paired_bootstrap_95_ci"]["upper"], 1.0)

    def test_windows_config_frozen(self):
        config = target.read_json(WINDOWS)
        target.validate_windows(config)
        for mutate in (
            lambda value: value["windows"][0].__setitem__("cutoff", "2020-06-02"),
            lambda value: value["methods"]["B"].__setitem__("F", 0.5),
            lambda value: value["bootstrap"].__setitem__("seed", 1),
            lambda value: value["bootstrap"].__setitem__("quantiles", "midpoint"),
        ):
            altered = json.loads(json.dumps(config))
            mutate(altered)
            with self.assertRaises(ValueError):
                target.validate_windows(altered)

    def test_prepare_output_requires_fresh_ignored_directory(self):
        name = f"temporal-robustness-selftest-{os.getpid()}-{time.time_ns()}"
        path = target.prepare_output(target.OUTPUT_ROOT / name)
        try:
            self.assertTrue(path.is_dir())
            with self.assertRaises(ValueError):
                target.prepare_output(path)
            with self.assertRaises(ValueError):
                target.prepare_output(target.OUTPUT_ROOT / f"not-temporal-{os.getpid()}")
        finally:
            shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

from __future__ import annotations

import math
import unittest

import matched_quota as target


CUTOFF = "2021-09-01"


def candidate(isin, rank, count=0, buyers=1, last=None, metadata="2020-01-01"):
    return target.Candidate(
        isin=isin,
        candidate_rank=rank,
        as_of_name=isin,
        metadata_timestamp=metadata,
        personal_buy_count=count,
        last_buy_date=last,
        global_distinct_buyers=buyers,
    )


class MatchedQuotaTests(unittest.TestCase):
    def test_b_reconstruction_zero_denominators_and_ties(self):
        pool = [
            candidate("B", 1, buyers=0),
            candidate("A", 2, buyers=0),
        ]
        scored, order = target.reconstruct_b(pool, CUTOFF)
        self.assertEqual(order, ["B", "A"])
        self.assertTrue(all(value.score == 0.0 for value in scored))
        self.assertTrue(all(value.f == 0.0 and value.r == 0.0 and value.p == 0.0 for value in scored))

        tied = [candidate("Z", 1), candidate("A", 1)]
        _, tied_order = target.reconstruct_b(tied, CUTOFF)
        self.assertEqual(tied_order, ["A", "Z"])

    def test_b_reconstruction_formula(self):
        pool = [
            candidate("FULL", 1, count=3, buyers=4, last="2021-03-05"),
            candidate("EMPTY", 2, count=0, buyers=0, last=None),
            candidate("PART", 3, count=0, buyers=2, last="2021-08-31"),
        ]
        scored, order = target.reconstruct_b(pool, CUTOFF)
        by_isin = {value.candidate.isin: value for value in scored}
        self.assertAlmostEqual(by_isin["FULL"].f, 1.0)
        self.assertAlmostEqual(by_isin["FULL"].p, 1.0)
        self.assertAlmostEqual(by_isin["FULL"].r, 0.5)
        self.assertAlmostEqual(by_isin["FULL"].score, 0.45 + 0.225 + 0.10)
        self.assertAlmostEqual(by_isin["EMPTY"].score, 0.0)
        self.assertAlmostEqual(
            by_isin["PART"].p,
            math.log1p(2) / math.log1p(4),
        )
        self.assertAlmostEqual(by_isin["PART"].r, 2 ** (-1 / 180))
        self.assertEqual(order[0], "FULL")

    def test_matched_control_mixed_classes_and_uniqueness(self):
        class_by_isin = {}
        b_order = []
        for index in range(1, 6):
            class_by_isin[f"r{index}"] = "repeat"
            class_by_isin[f"n{index}"] = "new"
            b_order.extend([f"n{index}", f"r{index}"])
        c_order = ["r5", "n5", "r4", "n4", "r3", "n3", "r2", "n2", "r1", "n1"]
        matched = target.build_matched_control(c_order, b_order, class_by_isin)
        expected = ["r1", "n1", "r2", "n2", "r3", "n3", "r4", "n4", "r5", "n5"]
        self.assertEqual(matched, expected)
        self.assertEqual(len(set(matched)), 10)
        self.assertTrue(
            all(
                class_by_isin[left] == class_by_isin[right]
                for left, right in zip(c_order, matched)
            )
        )

    def test_matched_control_all_repeat_and_all_new(self):
        repeats = {f"r{index}": "repeat" for index in range(1, 11)}
        matched = target.build_matched_control(
            [f"r{index}" for index in range(10, 0, -1)],
            [f"r{index}" for index in range(1, 11)],
            repeats,
        )
        self.assertEqual(matched, [f"r{index}" for index in range(1, 11)])

        news = {f"n{index}": "new" for index in range(1, 11)}
        matched = target.build_matched_control(
            [f"n{index}" for index in range(10, 0, -1)],
            [f"n{index}" for index in range(1, 11)],
            news,
        )
        self.assertEqual(matched, [f"n{index}" for index in range(1, 11)])

    def test_matched_control_stops_when_class_is_exhausted(self):
        class_by_isin = {f"r{index}": "repeat" for index in range(1, 10)}
        class_by_isin.update({f"n{index}": "new" for index in range(1, 10)})
        class_by_isin["n10"] = "new"
        c_order = [f"n{index}" for index in range(1, 11)]
        b_order = [f"n{index}" for index in range(1, 10)] + ["r1"]
        with self.assertRaises(ValueError):
            target.build_matched_control(c_order, b_order, class_by_isin)

    def test_full_idcg_and_dcg_components(self):
        truth = {f"T{index}" for index in range(1, 13)}
        class_by_isin = {f"T{index}": "repeat" for index in range(1, 13)}
        class_by_isin["T2"] = "new"
        class_by_isin.update({f"X{index}": "new" for index in range(1, 6)})
        ranking = ["T1", "X1", "T2", "X2", "T3", "X3", "T4", "X4", "T5", "X5"]
        value = target.user_metrics(ranking, truth, class_by_isin)
        denominator = sum(1 / math.log2(index + 2) for index in range(10))
        repeat_gain = sum(1 / math.log2(position + 1) for position in (1, 5, 7, 9))
        new_gain = 1 / math.log2(4)
        self.assertAlmostEqual(value["repeat_dcg"], repeat_gain / denominator)
        self.assertAlmostEqual(value["new_dcg"], new_gain / denominator)
        self.assertAlmostEqual(value["ndcg"], (repeat_gain + new_gain) / denominator)
        self.assertEqual(value["repeat_hits"], 4)
        self.assertEqual(value["new_hits"], 1)
        self.assertEqual(value["repeat_slots"], 4)
        self.assertEqual(value["new_slots"], 6)
        self.assertAlmostEqual(value["new_hit_rate"], 1 / 6)

    def test_zero_new_slots_and_empty_truth(self):
        classes = {f"R{index}": "repeat" for index in range(1, 11)}
        ranking = [f"R{index}" for index in range(1, 11)]
        value = target.user_metrics(ranking, {"R1", "R2"}, classes)
        self.assertEqual(value["new_slots"], 0)
        self.assertEqual(value["new_hits"], 0)
        self.assertIsNone(value["new_hit_rate"])
        self.assertAlmostEqual(value["ndcg"], target.idcg_denominator(2) / target.idcg_denominator(2))
        empty = target.user_metrics(ranking, set(), classes)
        self.assertEqual(empty["ndcg"], 0.0)
        self.assertEqual(empty["repeat_dcg"], 0.0)
        self.assertEqual(empty["new_dcg"], 0.0)

    def test_bootstrap_is_shared_and_reproducible(self):
        differences = {"a": [0.0, 1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0, 0.0]}
        first = target.bootstrap_shared(differences, replicates=500, seed=2027, chunk_size=7)
        second = target.bootstrap_shared(differences, replicates=500, seed=2027, chunk_size=7)
        self.assertEqual(first, second)
        self.assertEqual(first["a"]["mean"], 1.5)
        self.assertLessEqual(first["a"]["lower"], first["a"]["upper"])
        self.assertEqual(first["a"]["replicates"], 500)
        self.assertTrue(first["a"]["shared_user_indices"])


if __name__ == "__main__":
    unittest.main()

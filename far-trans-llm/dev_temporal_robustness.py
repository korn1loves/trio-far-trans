from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = ROOT / "outputs"
DEFAULT_WINDOWS = Path(__file__).resolve().with_name("temporal_windows.json")
DEFAULT_TEST = Path(__file__).resolve().with_name("test_dev_temporal_robustness.py")
DATA_FILES = ("transactions.csv", "asset_information.csv", "customer_information.csv", "close_prices.csv")
METHODS = ("A", "B", "B1", "B2", "B3")
PRIMARY = ("B_minus_A", "B", "A")
SECONDARY = (
    ("A_minus_B", "A", "B"),
    ("B1_minus_A", "B1", "A"),
    ("B1_minus_B", "B1", "B"),
    ("B2_minus_A", "B2", "A"),
    ("B2_minus_B", "B2", "B"),
    ("B3_minus_A", "B3", "A"),
    ("B3_minus_B", "B3", "B"),
)
COMPARISONS = (PRIMARY,) + SECONDARY
BOOTSTRAP_REPLICATES = 20000
BOOTSTRAP_SEED = 2027
BOOTSTRAP_CHUNK = 1000
HALF_LIFE_DAYS = 180
CANDIDATE_COUNT = 50
TOP_K = 10
HORIZON_DAYS = 30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def average(values):
    return sum(values) / len(values) if values else None


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def latest_before(path, key, cutoff):
    result = {}
    for row in rows(path):
        if row["timestamp"][:10] < cutoff:
            previous = result.get(row[key])
            if previous is None or row["timestamp"] > previous["timestamp"]:
                result[row[key]] = row
    return result


@dataclass(frozen=True)
class WindowData:
    assets: dict
    profiles: dict
    history: dict
    last_buy: dict
    truth: dict
    end_exclusive: str
    excluded_rows: dict


def load_window(data_dir, cutoff, horizon_days=HORIZON_DAYS):
    data_dir = Path(data_dir)
    cutoff_date = date.fromisoformat(cutoff)
    end = (cutoff_date + timedelta(days=horizon_days)).isoformat()
    require(horizon_days == HORIZON_DAYS, "Frozen horizon must remain 30 days")
    assets = latest_before(data_dir / "asset_information.csv", "ISIN", cutoff)
    profiles = latest_before(data_dir / "customer_information.csv", "customerID", cutoff)
    priced = {
        row["ISIN"]
        for row in rows(data_dir / "close_prices.csv")
        if row["timestamp"][:10] < cutoff and float(row["closePrice"]) > 0
    }
    assets = {isin: row for isin, row in assets.items() if isin in priced}
    history = defaultdict(Counter)
    last_buy = defaultdict(dict)
    truth = defaultdict(set)
    seen = set()
    excluded = Counter()
    for row in rows(data_dir / "transactions.csv"):
        key = tuple(sorted(row.items()))
        if key in seen:
            excluded["exact_duplicate_rows"] += 1
            continue
        seen.add(key)
        if int(row["transactionID"]) < 0:
            excluded["reconstructed_initial_position_rows"] += 1
            continue
        if row["transactionType"] != "Buy" or row["ISIN"] not in assets:
            continue
        timestamp = row["timestamp"][:10]
        uid = row["customerID"]
        isin = row["ISIN"]
        if timestamp < cutoff:
            history[uid][isin] += 1
            previous = last_buy[uid].get(isin)
            if previous is None or timestamp > previous:
                last_buy[uid][isin] = timestamp
        elif timestamp < end:
            truth[uid].add(isin)
    return WindowData(
        assets=assets,
        profiles=profiles,
        history=dict(history),
        last_buy={uid: dict(values) for uid, values in last_buy.items()},
        truth=dict(truth),
        end_exclusive=end,
        excluded_rows=dict(excluded),
    )


def select_users(profiles, history, limit=None):
    warm = [uid for uid in profiles if history.get(uid)]
    warm.sort(key=lambda uid: (hashlib.sha256(("42:" + uid).encode()).hexdigest(), uid))
    return warm[:limit] if limit else warm


def popularity_scores(history, assets):
    buyers = Counter(isin for counts in history.values() for isin in counts)
    return {isin: buyers[isin] for isin in assets}


def build_candidates(users, assets, history, last_buy, pop):
    pop_order = sorted(assets, key=lambda isin: (-pop[isin], isin))
    candidates = {}
    for uid in users:
        buy_last = last_buy.get(uid, {})
        prefix = sorted(
            buy_last,
            key=lambda isin: (-date.fromisoformat(buy_last[isin]).toordinal(), isin),
        )
        chosen = prefix[:CANDIDATE_COUNT]
        chosen_set = set(chosen)
        for isin in pop_order:
            if len(chosen) >= CANDIDATE_COUNT:
                break
            if isin not in chosen_set:
                chosen.append(isin)
                chosen_set.add(isin)
        require(len(chosen) == CANDIDATE_COUNT, "Candidate list must contain exactly 50 assets")
        require(len(set(chosen)) == CANDIDATE_COUNT, "Candidate list must be unique")
        require(set(chosen) <= set(assets), "Candidate list must stay inside the eligible universe")
        candidates[uid] = tuple(chosen)
    return candidates


def features_for_user(candidate_ids, counts, buy_last, pop, cutoff_date):
    max_count = max(counts[isin] for isin in candidate_ids)
    max_pop = max(pop[isin] for isin in candidate_ids)
    count_denominator = math.log1p(max_count)
    pop_denominator = math.log1p(max_pop)
    features = {}
    for position, isin in enumerate(candidate_ids):
        frequency = math.log1p(counts[isin]) / count_denominator if count_denominator else 0.0
        popularity = math.log1p(pop[isin]) / pop_denominator if pop_denominator else 0.0
        if counts[isin]:
            require(isin in buy_last, "Positive Buy count must have a last Buy date")
            recency = 2 ** (-(cutoff_date - date.fromisoformat(buy_last[isin])).days / HALF_LIFE_DAYS)
        else:
            recency = 0.0
        features[isin] = {
            "canonical_position": position,
            "F": frequency,
            "R": recency,
            "P": popularity,
        }
    return features


def method_scores(features, method):
    if method == "B":
        return {isin: 0.45 * value["F"] + 0.45 * value["R"] + 0.10 * value["P"] for isin, value in features.items()}
    if method == "B1":
        return {isin: value["F"] for isin, value in features.items()}
    if method == "B2":
        return {isin: value["R"] for isin, value in features.items()}
    if method == "B3":
        return {isin: 0.5 * value["F"] + 0.5 * value["R"] for isin, value in features.items()}
    raise ValueError("Unknown scored method")


def validate_ranking(ranking, candidate_ids):
    require(isinstance(ranking, list), "Ranking must be a list")
    require(len(ranking) == TOP_K, "Ranking must contain ten assets")
    require(len(set(ranking)) == TOP_K, "Ranking must be unique")
    require(set(ranking) <= set(candidate_ids), "Ranking must stay inside the candidate list")
    return ranking


def rank_for_method(candidate_ids, features, method):
    if method == "A":
        ranking = list(candidate_ids[:TOP_K])
    else:
        scores = method_scores(features, method)
        ranking = sorted(
            scores,
            key=lambda isin: (-scores[isin], features[isin]["canonical_position"], isin),
        )[:TOP_K]
    return validate_ranking(ranking, candidate_ids)


def ndcg10(ranking, truth):
    if not truth:
        return 0.0
    gain = sum(1 / math.log2(i + 2) for i, isin in enumerate(ranking[:TOP_K]) if isin in truth)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(TOP_K, len(truth))))
    return gain / ideal


def aggregate(records):
    values = [record["ndcg_at_10"] for record in records]
    nonempty = [record["ndcg_at_10"] for record in records if record["relevant_count"]]
    return {
        "users": len(values),
        "nonempty_truth_users": len(nonempty),
        "empty_truth_users": len(values) - len(nonempty),
        "ndcg_at_10": sum(values) / len(values) if values else None,
        "ndcg_at_10_nonempty": sum(nonempty) / len(nonempty) if nonempty else None,
    }


def linear_quantile(values, probability):
    x = (len(values) - 1) * probability
    low = int(x)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (x - low)


def bootstrap_stdlib(differences, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    if not differences:
        return {"mean": None, "lower": None, "upper": None, "users": 0}
    rng = random.Random(seed)
    n = len(differences)
    values = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(replicates))
    return {
        "mean": average(differences),
        "lower": linear_quantile(values, 0.025),
        "upper": linear_quantile(values, 0.975),
        "users": n,
        "method": "paired user-level percentile bootstrap; linear interpolated quantiles",
        "replicates": replicates,
        "seed": seed,
        "confidence": 0.95,
    }


def bootstrap_numpy_multi(differences, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED, chunk_size=BOOTSTRAP_CHUNK):
    require(np is not None, "NumPy bootstrap requested but NumPy is unavailable")
    n = len(next(iter(differences.values()))) if differences else 0
    require(all(len(values) == n for values in differences.values()), "Shared cohort size required")
    if n == 0:
        return {label: {"mean": None, "lower": None, "upper": None, "users": 0} for label in differences}
    arrays = {label: np.asarray(values, dtype=np.float64) for label, values in differences.items()}
    rng = np.random.Generator(np.random.PCG64(seed))
    chunks = {label: [] for label in arrays}
    remaining = replicates
    while remaining:
        size = min(chunk_size, remaining)
        indices = rng.integers(0, n, size=(size, n), dtype=np.int32)
        for label, values in arrays.items():
            chunks[label].append(values[indices].mean(axis=1))
        remaining -= size
    result = {}
    for label, parts in chunks.items():
        values = np.sort(np.concatenate(parts))
        result[label] = {
            "mean": float(np.mean(arrays[label])),
            "lower": float(linear_quantile(values, 0.025)),
            "upper": float(linear_quantile(values, 0.975)),
            "users": n,
            "method": "paired user-level percentile bootstrap; linear interpolated quantiles",
            "replicates": replicates,
            "seed": seed,
            "confidence": 0.95,
            "rng": "numpy PCG64 batched",
            "chunk_size": chunk_size,
            "shared_user_indices": True,
        }
    return result


def bootstrap_multi(differences, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    if np is not None:
        return bootstrap_numpy_multi(differences, replicates=replicates, seed=seed)
    return {
        label: dict(bootstrap_stdlib(values, replicates=replicates, seed=seed), rng="stdlib random.Random", shared_user_indices=False)
        for label, values in differences.items()
    }


def comparison_stats(scores, method, reference, users):
    differences = [scores[method][uid] - scores[reference][uid] for uid in users]
    return {
        "method": method,
        "reference": reference,
        "users": len(users),
        "mean_paired_difference": average(differences),
        "improved_users": sum(value > 0 for value in differences),
        "worsened_users": sum(value < 0 for value in differences),
        "tied_users": sum(value == 0 for value in differences),
        "differences": differences,
    }


def evaluate_window(data_dir, window):
    started = time.perf_counter()
    window_data = load_window(data_dir, window["cutoff"])
    loaded = time.perf_counter()
    users = select_users(window_data.profiles, window_data.history)
    pop = popularity_scores(window_data.history, window_data.assets)
    candidates = build_candidates(users, window_data.assets, window_data.history, window_data.last_buy, pop)
    cohort_ready = time.perf_counter()
    cutoff_date = date.fromisoformat(window["cutoff"])
    scores = {method: {} for method in METHODS}
    rankings = {method: {} for method in METHODS}
    relevant_counts = {}
    out_of_pool_truth = 0
    for uid in users:
        relevant = window_data.truth.get(uid, set())
        relevant_counts[uid] = len(relevant)
        out_of_pool_truth += len(relevant - set(candidates[uid]))
        counts = window_data.history.get(uid, Counter())
        features = features_for_user(
            candidates[uid],
            counts,
            window_data.last_buy.get(uid, {}),
            pop,
            cutoff_date,
        )
        for method in METHODS:
            ranking = rank_for_method(candidates[uid], features, method)
            rankings[method][uid] = ranking
            scores[method][uid] = ndcg10(ranking, relevant)
    ranked = time.perf_counter()
    b2_equals_a = all(rankings["B2"][uid] == rankings["A"][uid] for uid in users)
    require(b2_equals_a, "B2 must equal A rank by rank")
    for uid in users:
        require(len(set(candidates[uid])) == CANDIDATE_COUNT, "Candidate uniqueness failed")
        require(set(candidates[uid]) <= set(window_data.assets), "Candidate eligibility failed")
        for isin in candidates[uid]:
            require(window_data.assets[isin]["timestamp"][:10] < window["cutoff"], "Future asset metadata used")
            if isin in window_data.last_buy.get(uid, {}):
                require(window_data.last_buy[uid][isin] < window["cutoff"], "Future Buy history used")
        require(set(window_data.truth.get(uid, set())) <= set(window_data.assets), "Truth eligibility failed")
    records = {method: [{"relevant_count": relevant_counts[uid], "ndcg_at_10": scores[method][uid]} for uid in users] for method in METHODS}
    metrics = {method: aggregate(records[method]) for method in METHODS}
    return {
        "window": window,
        "users": users,
        "user_set": set(users),
        "assets": window_data.assets,
        "history": window_data.history,
        "last_buy": window_data.last_buy,
        "truth": window_data.truth,
        "pop": pop,
        "candidates": candidates,
        "rankings": rankings,
        "scores": scores,
        "relevant_counts": relevant_counts,
        "metrics": metrics,
        "out_of_pool_truth": out_of_pool_truth,
        "excluded_rows": window_data.excluded_rows,
        "b2_equals_a": b2_equals_a,
        "timings": {
            "load_seconds": loaded - started,
            "cohort_and_candidates_seconds": cohort_ready - loaded,
            "rank_and_eval_seconds": ranked - cohort_ready,
            "total_before_bootstrap_seconds": ranked - started,
        },
    }


def add_aggregate_differences(metrics):
    for method, value in metrics.items():
        value["aggregate_mean_difference_vs_A"] = (
            value["ndcg_at_10"] - metrics["A"]["ndcg_at_10"] if value["ndcg_at_10"] is not None else None
        )
        value["aggregate_mean_difference_vs_B"] = (
            value["ndcg_at_10"] - metrics["B"]["ndcg_at_10"] if value["ndcg_at_10"] is not None else None
        )
        value["aggregate_nonempty_difference_vs_A"] = (
            value["ndcg_at_10_nonempty"] - metrics["A"]["ndcg_at_10_nonempty"]
            if value["ndcg_at_10_nonempty"] is not None else None
        )
        value["aggregate_nonempty_difference_vs_B"] = (
            value["ndcg_at_10_nonempty"] - metrics["B"]["ndcg_at_10_nonempty"]
            if value["ndcg_at_10_nonempty"] is not None else None
        )
    return metrics


def window_comparisons(result):
    users = result["users"]
    nonempty = [uid for uid in users if result["relevant_counts"][uid] > 0]
    cohorts = {"all_users": users, "nonempty_users": nonempty}
    comparisons = {}
    for cohort_name, cohort_users in cohorts.items():
        base = {}
        for label, method, reference in COMPARISONS:
            base[label] = comparison_stats(result["scores"], method, reference, cohort_users)
        boot = bootstrap_multi({label: value["differences"] for label, value in base.items()})
        for label, value in base.items():
            value["paired_bootstrap_95_ci"] = boot[label]
            del value["differences"]
        comparisons[cohort_name] = base
    return comparisons


def panel_results(window_results):
    ids = [result["window"]["id"] for result in window_results]
    panel = [uid for uid in window_results[0]["users"] if all(uid in result["user_set"] for result in window_results)]
    comparisons = {}
    base = {}
    for label, method, reference in COMPARISONS:
        values = []
        for uid in panel:
            values.append(
                sum(
                    window_result["scores"][method][uid] - window_result["scores"][reference][uid]
                    for window_result in window_results
                )
                / len(window_results)
            )
        base[label] = {
            "method": method,
            "reference": reference,
            "users": len(panel),
            "mean_paired_difference": average(values),
            "improved_users": sum(value > 0 for value in values),
            "worsened_users": sum(value < 0 for value in values),
            "tied_users": sum(value == 0 for value in values),
            "differences": values,
        }
    boot = bootstrap_multi({label: value["differences"] for label, value in base.items()})
    for label, value in base.items():
        value["paired_bootstrap_95_ci"] = boot[label]
        del value["differences"]
        comparisons[label] = value
    return {
        "panel_windows": ids,
        "panel_users": len(panel),
        "retains_empty_truth": True,
        "averaging": "paired differences averaged across W1-W4 within each user, then user bootstrap",
        "comparisons": comparisons,
    }


def verify_archive(archive_path):
    archive_path = Path(archive_path)
    require(archive_path.is_file(), "Reference archive not found")
    with zipfile.ZipFile(archive_path) as archive:
        require(archive.testzip() is None, "Reference archive CRC failure")
        lines = archive.read("checksums.sha256").decode("utf-8").splitlines()
        checked = 0
        for line in lines:
            if not line.strip():
                continue
            digest, name = line.split(None, 1)
            name = name.strip().lstrip("*")
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest, f"Archive member checksum mismatch: {name}")
            checked += 1
    return {"sha256": sha256_file(archive_path), "members_checked": checked, "crc_ok": True}


def archive_reference(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        protocol = json.loads(archive.read("inputs/protocol.json"))
        candidates = [json.loads(line) for line in archive.read("inputs/canonical_candidates.jsonl").decode("utf-8").splitlines()]
        truth = json.loads(archive.read("evaluation/june_truth.json"))
        feature_rows = [json.loads(line) for line in archive.read("results/feature_scores.jsonl").decode("utf-8").splitlines()]
        per_user_rows = list(csv.DictReader(io.StringIO(archive.read("results/per_user.csv").decode("utf-8"))))
        prediction_rows = list(csv.DictReader(io.StringIO(archive.read("results/predictions.csv").decode("utf-8"))))
        summary = json.loads(archive.read("results/summary.json"))
    predictions = defaultdict(dict)
    for row in prediction_rows:
        predictions[(row["user_id"], row["method"])][int(row["rank"])] = row["ISIN"]
    rankings = {key: [values[rank] for rank in sorted(values)] for key, values in predictions.items()}
    per_user = {
        (row["user_id"], row["method"]): (
            int(row["relevant_count"]),
            float(row["ndcg_at_10"]),
            float(row["b_ndcg_at_10"]),
            float(row["difference_vs_b"]),
        )
        for row in per_user_rows
    }
    features = {(row["user_id"], row["ISIN"]): row for row in feature_rows}
    return {
        "protocol": protocol,
        "candidates": candidates,
        "truth": {uid: set(values) for uid, values in truth.items()},
        "features": features,
        "per_user": per_user,
        "rankings": rankings,
        "summary": summary,
    }


def max_abs_difference(values):
    return max((abs(value) for value in values), default=0.0)


def parity_dev100(data_dir, archive_path):
    started = time.perf_counter()
    archive_check = verify_archive(archive_path)
    reference = archive_reference(archive_path)
    protocol = reference["protocol"]
    for name in DATA_FILES:
        require(sha256_file(Path(data_dir) / name) == protocol["source_sha256"][name], f"Raw data hash mismatch: {name}")
    window_data = load_window(data_dir, "2021-06-01")
    require(sorted(window_data.assets) == protocol["eligible_assets"], "Eligible asset universe mismatch")
    archive_users = [record["user_id"] for record in reference["candidates"]]
    users = select_users(window_data.profiles, window_data.history, limit=100)
    require(users == archive_users, "Dev100 user order mismatch")
    pop = popularity_scores(window_data.history, window_data.assets)
    candidates = build_candidates(users, window_data.assets, window_data.history, window_data.last_buy, pop)
    candidate_exact = 0
    feature_record_exact = 0
    truth_exact = 0
    feature_differences = []
    score_differences = []
    score_differences_variant = []
    for record in reference["candidates"]:
        uid = record["user_id"]
        require(candidates[uid] == tuple(record["candidate_ids"]), "Candidate list mismatch")
        candidate_exact += 1
        require(window_data.truth.get(uid, set()) == reference["truth"][uid], "Truth mismatch")
        truth_exact += 1
        record_ok = True
        for candidate in record["candidates"]:
            isin = candidate["isin"]
            if (
                window_data.history.get(uid, Counter())[isin] != candidate["personal_buy_count"]
                or window_data.last_buy.get(uid, {}).get(isin) != candidate["last_buy_date"]
                or pop[isin] != candidate["global_distinct_buyers"]
                or window_data.assets[isin]["timestamp"] != candidate["metadata_timestamp"]
            ):
                record_ok = False
        feature_record_exact += record_ok
    cutoff_date = date.fromisoformat("2021-06-01")
    scores = {method: {} for method in METHODS}
    rankings = {method: {} for method in METHODS}
    features_by_user = {}
    for uid in users:
        features = features_for_user(
            candidates[uid],
            window_data.history.get(uid, Counter()),
            window_data.last_buy.get(uid, {}),
            pop,
            cutoff_date,
        )
        features_by_user[uid] = features
        for isin, values in features.items():
            archive_row = reference["features"][(uid, isin)]
            feature_differences.extend(
                (
                    abs(values["F"] - float(archive_row["F"])),
                    abs(values["R"] - float(archive_row["R"])),
                    abs(values["P"] - float(archive_row["P"])),
                )
            )
            require(values["canonical_position"] == int(archive_row["canonical_position"]), "Canonical position mismatch")
            score_differences.append(abs(0.45 * values["F"] + 0.45 * values["R"] + 0.10 * values["P"] - float(archive_row["score"])))
            score_differences_variant.extend(
                (
                    abs(values["F"] - float(archive_row["variant_scores"]["B1"])),
                    abs(values["R"] - float(archive_row["variant_scores"]["B2"])),
                    abs(0.5 * values["F"] + 0.5 * values["R"] - float(archive_row["variant_scores"]["B3"])),
                )
            )
        relevant = window_data.truth.get(uid, set())
        for method in METHODS:
            ranking = rank_for_method(candidates[uid], features, method)
            rankings[method][uid] = ranking
            scores[method][uid] = ndcg10(ranking, relevant)
    ranking_exact = {}
    for method in ("B", "B1", "B2", "B3"):
        ranking_exact[method] = sum(rankings[method][uid] == reference["rankings"][(uid, method)] for uid in users)
        require(ranking_exact[method] == len(users), f"Ranking mismatch: {method}")
    require(all(rankings["A"][uid] == rankings["B2"][uid] for uid in users), "A must equal B2")
    per_user_differences = []
    for method in ("B", "B1", "B2", "B3"):
        for uid in users:
            archive_row = reference["per_user"][(uid, method)]
            require(int(archive_row[0]) == len(window_data.truth.get(uid, set())), "Relevant count mismatch")
            per_user_differences.append(abs(scores[method][uid] - archive_row[1]))
    for method in METHODS:
        records = [{"relevant_count": len(window_data.truth.get(uid, set())), "ndcg_at_10": scores[method][uid]} for uid in users]
        metric = aggregate(records)
        if method in ("B", "B1", "B2", "B3"):
            archive_metric = reference["summary"]["methods"][method]["metrics"]
            score_differences.extend(
                (
                    abs(metric["ndcg_at_10"] - archive_metric["ndcg_at_10"]),
                    abs(metric["ndcg_at_10_nonempty"] - archive_metric["ndcg_at_10_nonempty"]),
                )
            )
    interval_differences = []
    interval_counts = True
    for method in ("B1", "B2", "B3"):
        archive_differences = {uid: reference["per_user"][(uid, method)][3] for uid in users}
        nonempty_users = [uid for uid in users if window_data.truth.get(uid)]
        for cohort_name, cohort_users in (("all_users", users), ("nonempty_users", nonempty_users)):
            values = [archive_differences[uid] for uid in cohort_users]
            ci = bootstrap_stdlib(values)
            archive_ci = reference["summary"]["methods"][method]["paired_vs_b"][cohort_name]
            interval_differences.extend(
                (
                    abs(ci["mean"] - archive_ci["paired_bootstrap_95_ci"]["mean"]),
                    abs(ci["lower"] - archive_ci["paired_bootstrap_95_ci"]["lower"]),
                    abs(ci["upper"] - archive_ci["paired_bootstrap_95_ci"]["upper"]),
                )
            )
            interval_counts = interval_counts and (
                ci["mean"] == archive_ci["paired_bootstrap_95_ci"]["mean"]
                and ci["lower"] == archive_ci["paired_bootstrap_95_ci"]["lower"]
                and ci["upper"] == archive_ci["paired_bootstrap_95_ci"]["upper"]
                and sum(value > 0 for value in values) == archive_ci["improved_users"]
                and sum(value < 0 for value in values) == archive_ci["worsened_users"]
                and sum(value == 0 for value in values) == archive_ci["tied_users"]
            )
    feature_max = max_abs_difference(feature_differences)
    score_max = max_abs_difference(score_differences + score_differences_variant + per_user_differences)
    interval_max = max_abs_difference(interval_differences)
    require(candidate_exact == 100, "Candidate parity failed")
    require(feature_record_exact == 100, "Candidate feature record parity failed")
    require(truth_exact == 100, "Truth parity failed")
    require(feature_max <= 1e-12, "Feature parity tolerance exceeded")
    require(score_max <= 1e-12, "Score parity tolerance exceeded")
    require(interval_max <= 1e-12, "Dev100 interval parity tolerance exceeded")
    require(interval_counts, "Dev100 interval counts mismatch")
    require(all(rankings["A"][uid] == rankings["B2"][uid] for uid in users), "B2/A identity failed")
    return {
        "status": "PASS",
        "archive": archive_check,
        "data_source_hashes_match": True,
        "eligible_assets_exact": True,
        "users_exact": 100,
        "candidates_exact": candidate_exact,
        "candidate_feature_records_exact": feature_record_exact,
        "truth_exact": truth_exact,
        "rankings_exact": ranking_exact,
        "b2_equals_a": True,
        "max_feature_abs_diff": feature_max,
        "max_score_abs_diff": score_max,
        "max_interval_abs_diff": interval_max,
        "intervals_exact": interval_counts,
        "dev100_rng": "stdlib random.Random(2027)",
        "seconds": time.perf_counter() - started,
    }


def export_predictions(path, window_results):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["window", "method", "user_id", "rank", "ISIN"])
        for result in window_results:
            window_id = result["window"]["id"]
            for uid in result["users"]:
                for method in METHODS:
                    writer.writerows((window_id, method, uid, rank, isin) for rank, isin in enumerate(result["rankings"][method][uid], 1))


def export_per_user(path, window_results):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["window", "user_id", "method", "relevant_count", "ndcg_at_10", "difference_vs_A", "difference_vs_B"])
        for result in window_results:
            window_id = result["window"]["id"]
            for uid in result["users"]:
                for method in METHODS:
                    writer.writerow(
                        (
                            window_id,
                            uid,
                            method,
                            result["relevant_counts"][uid],
                            result["scores"][method][uid],
                            result["scores"][method][uid] - result["scores"]["A"][uid],
                            result["scores"][method][uid] - result["scores"]["B"][uid],
                        )
                    )


def format_ci(ci):
    if ci["mean"] is None:
        return "n/a"
    return f"[{ci['lower']:.12f}, {ci['upper']:.12f}]"


def summary_markdown(manifest, window_results, comparisons, panel, checks, timings):
    lines = [
        "# Temporal robustness — W1–W4",
        "",
        "Retrospective development analysis after selection. B is frozen. No tuning or replacement. No official GSB433 outcomes were accessed.",
        "",
        f"- Run: `{manifest['run_id']}`",
        f"- Generated: {manifest['created_at_utc']}",
        f"- Data: `{manifest['data_dir']}`",
        f"- User order: all warm users sorted by `SHA256('42:' + uid)` ascending, uid tie-break.",
        f"- New-window bootstrap: {manifest['bootstrap']['new_window_rng']}; {BOOTSTRAP_REPLICATES:,} replicates; seed {BOOTSTRAP_SEED}; 95% linear percentile intervals; shared user indices per cohort.",
        f"- Dev100 parity bootstrap: {manifest['bootstrap']['dev100_parity_rng']}.",
        "",
        "## Cohort counts",
        "",
        "| Window | Cutoff | End exclusive | Eligible assets | Warm users | Nonempty truth | Empty truth | Out-of-pool truth pairs |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for result in window_results:
        metrics = result["metrics"]["A"]
        lines.append(
            f"| {result['window']['id']} | {result['window']['cutoff']} | {result['window']['end_exclusive']} | "
            f"{len(result['assets'])} | {metrics['users']} | {metrics['nonempty_truth_users']} | {metrics['empty_truth_users']} | {result['out_of_pool_truth']} |"
        )
    lines += [
        "",
        "## nDCG@10 by method",
        "",
        "| Window | Method | All-user | Nonempty |",
        "|---|---|---:|---:|",
    ]
    for result in window_results:
        for method in METHODS:
            metric = result["metrics"][method]
            lines.append(f"| {result['window']['id']} | {method} | {metric['ndcg_at_10']:.12f} | {metric['ndcg_at_10_nonempty']:.12f} |")
    lines += [
        "",
        "## Primary comparison: B − A (all warm users)",
        "",
        "| Window | n | Mean Δ | 95% CI | W/T/L | Nonempty n | Nonempty mean Δ | Nonempty 95% CI | Nonempty W/T/L |",
        "|---|---:|---:|---|---:|---:|---:|---|---:|",
    ]
    for result in window_results:
        window_id = result["window"]["id"]
        value = comparisons[window_id]["all_users"][PRIMARY[0]]
        nonempty = comparisons[window_id]["nonempty_users"][PRIMARY[0]]
        lines.append(
            f"| {window_id} | {value['users']} | {value['mean_paired_difference']:.12f} | {format_ci(value['paired_bootstrap_95_ci'])} | "
            f"{value['improved_users']}/{value['tied_users']}/{value['worsened_users']} | {nonempty['users']} | "
            f"{nonempty['mean_paired_difference']:.12f} | {format_ci(nonempty['paired_bootstrap_95_ci'])} | "
            f"{nonempty['improved_users']}/{nonempty['tied_users']}/{nonempty['worsened_users']} |"
        )
    lines += [
        "",
        "## Secondary comparisons (sign: method − reference; W/T/L)",
        "",
        "| Window | Cohort | Comparison | n | Mean Δ | 95% CI | W/T/L |",
        "|---|---|---|---:|---:|---|---:|",
    ]
    for result in window_results:
        window_id = result["window"]["id"]
        for cohort_name in ("all_users", "nonempty_users"):
            for label, _method, _reference in SECONDARY:
                value = comparisons[window_id][cohort_name][label]
                lines.append(
                    f"| {window_id} | {cohort_name} | {label} | {value['users']} | {value['mean_paired_difference']:.12f} | "
                    f"{format_ci(value['paired_bootstrap_95_ci'])} | {value['improved_users']}/{value['tied_users']}/{value['worsened_users']} |"
                )
    lines += [
        "",
        "## Balanced panel warm in all four windows",
        "",
        f"Panel size: {panel['panel_users']} users. Empty truth retained as zero. Differences averaged across W1–W4 within each user, then bootstrapped.",
        "",
        "| Comparison | Mean Δ | 95% CI | W/T/L |",
        "|---|---:|---|---:|",
    ]
    for label, _method, _reference in COMPARISONS:
        value = panel["comparisons"][label]
        lines.append(
            f"| {label} | {value['mean_paired_difference']:.12f} | {format_ci(value['paired_bootstrap_95_ci'])} | "
            f"{value['improved_users']}/{value['tied_users']}/{value['worsened_users']} |"
        )
    lines += [
        "",
        "## Checks",
        "",
        f"- Dev100 parity: {checks['dev100_parity']['status']} (candidates {checks['dev100_parity']['candidates_exact']}/100, truth {checks['dev100_parity']['truth_exact']}/100, max feature Δ {checks['dev100_parity']['max_feature_abs_diff']:.3e}, max score Δ {checks['dev100_parity']['max_score_abs_diff']:.3e}, max interval Δ {checks['dev100_parity']['max_interval_abs_diff']:.3e}).",
        f"- Unit/boundary/leakage/regression tests: {'PASS' if checks['tests_passed'] else 'FAIL'} (`tests.log`).",
        f"- B2 equals A rank by rank: {'PASS' if checks['b2_equals_a_all_windows'] else 'FAIL'}.",
        f"- Output directory Git-ignored: {'PASS' if checks['output_git_ignored'] else 'FAIL'}.",
        f"- Summary contains no user identifiers: {'PASS' if checks['summary_no_user_ids'] else 'FAIL'}.",
        f"- Total wall seconds: {timings['total_seconds']:.3f}.",
        "",
        "## Notes",
        "",
        "- All-user means retain empty truth as zero; nonempty means are reported separately.",
        "- Truth uses full eligible Buy assets in [cutoff, cutoff + 30 days), including out-of-pool assets and repeat purchases.",
        "- Out-of-pool counts are truth (user, asset) pairs, not unique assets.",
        "- B2 equals A because both select the latest-buy prefix; this is verified rank by rank.",
        "- Secondary intervals are descriptive; no multiplicity adjustment.",
        "- Intervals condition on these four historical periods.",
        "",
    ]
    return "\n".join(lines)


def git_info():
    try:
        branch = subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        branch, head, status = None, None, []
    return {"branch": branch, "head": head, "status_porcelain": status}


def run_tests(data_dir, archive_path, windows_file, output_dir):
    env = os.environ.copy()
    env["FAR_TRANS_DATA_DIR"] = str(Path(data_dir).resolve())
    env["FAR_TRANS_REFERENCE_ARCHIVE"] = str(Path(archive_path).resolve())
    env["FAR_TRANS_WINDOWS_FILE"] = str(Path(windows_file).resolve())
    env["FAR_TRANS_OUTPUT_DIR"] = str(Path(output_dir).resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    process = subprocess.run(
        [sys.executable, "-B", str(DEFAULT_TEST)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )
    (Path(output_dir) / "tests.log").write_text(process.stdout + process.stderr, encoding="utf-8")
    require(process.returncode == 0, "Unit/boundary/leakage/regression tests failed; see tests.log")
    return process.returncode


def validate_windows(config):
    require(config["schema_version"] == 1, "Unsupported windows schema")
    require(config["horizon_days"] == HORIZON_DAYS, "Frozen horizon changed")
    require(config["candidate_count"] == CANDIDATE_COUNT, "Frozen candidate count changed")
    require(config["k"] == TOP_K, "Frozen top-k changed")
    require(config["half_life_days"] == HALF_LIFE_DAYS, "Frozen half-life changed")
    expected = [
        ("W1", "2020-06-01", "2020-07-01"),
        ("W2", "2020-09-01", "2020-10-01"),
        ("W3", "2020-12-01", "2020-12-31"),
        ("W4", "2021-03-01", "2021-03-31"),
    ]
    observed = [(window["id"], window["cutoff"], window["end_exclusive"]) for window in config["windows"]]
    require(observed == expected, "Frozen W1-W4 definition changed")
    require(config["methods"]["B"] == {"F": 0.45, "R": 0.45, "P": 0.1}, "Frozen B changed")
    require(config["methods"]["B1"] == {"F": 1.0, "R": 0.0, "P": 0.0}, "Frozen B1 changed")
    require(config["methods"]["B2"] == {"F": 0.0, "R": 1.0, "P": 0.0}, "Frozen B2 changed")
    require(config["methods"]["B3"] == {"F": 0.5, "R": 0.5, "P": 0.0}, "Frozen B3 changed")
    require(config["bootstrap"]["replicates"] == BOOTSTRAP_REPLICATES, "Frozen bootstrap replicates changed")
    require(config["bootstrap"]["seed"] == BOOTSTRAP_SEED, "Frozen bootstrap seed changed")
    require(config["bootstrap"]["confidence"] == 0.95, "Frozen confidence changed")
    require(config["bootstrap"]["quantiles"] == "linear", "Frozen quantile method changed")


def prepare_output(output_dir):
    output_dir = Path(output_dir).resolve()
    require(output_dir.parent == OUTPUT_ROOT.resolve(), "Output must be a direct child of outputs/")
    require(output_dir.name.startswith("temporal-robustness-"), "Output directory must start with temporal-robustness-")
    require(not output_dir.exists(), "Output directory must be fresh")
    check = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", str(output_dir)])
    require(check.returncode == 0, "Output directory is not Git-ignored")
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def run(data_dir, archive_path, windows_file, output_dir):
    started = time.perf_counter()
    data_dir = Path(data_dir).resolve()
    archive_path = Path(archive_path).resolve()
    windows_file = Path(windows_file).resolve()
    config = read_json(windows_file)
    validate_windows(config)
    output_dir = prepare_output(output_dir)
    run_id = output_dir.name.removeprefix("temporal-robustness-")
    created_at = datetime.now(timezone.utc).isoformat()
    data_hashes = {name: sha256_file(data_dir / name) for name in DATA_FILES}
    source_hashes = {
        "far-trans-llm/dev_temporal_robustness.py": sha256_file(Path(__file__)),
        "far-trans-llm/test_dev_temporal_robustness.py": sha256_file(DEFAULT_TEST),
        "far-trans-llm/temporal_windows.json": sha256_file(windows_file),
    }
    protocol = {
        "analysis": "retrospective development temporal robustness after selection",
        "run_id": run_id,
        "created_at_utc": created_at,
        "windows": config["windows"],
        "horizon_days": HORIZON_DAYS,
        "candidate_count": CANDIDATE_COUNT,
        "k": TOP_K,
        "methods": config["methods"],
        "half_life_days": HALF_LIFE_DAYS,
        "bootstrap": config["bootstrap"],
        "user_order": "all warm users sorted by SHA256('42:'+uid) ascending, uid tie-break",
        "data_sha256": data_hashes,
        "config_sha256": sha256_file(windows_file),
        "source_sha256": source_hashes,
        "official_gsb433_access": False,
        "model_inference": False,
        "gpu_inference": False,
        "tuning": False,
        "replacement_selection": False,
    }
    protocol["protocol_hash"] = canonical_hash(protocol)
    write_json(output_dir / "protocol.json", protocol)
    print("Parity: running archived Dev100 checks first")
    parity = parity_dev100(data_dir, archive_path)
    write_json(output_dir / "parity_dev100.json", parity)
    print(
        "Parity: PASS; candidates={}/100 truth={}/100 max_feature={:.3e} max_score={:.3e} max_interval={:.3e}".format(
            parity["candidates_exact"],
            parity["truth_exact"],
            parity["max_feature_abs_diff"],
            parity["max_score_abs_diff"],
            parity["max_interval_abs_diff"],
        )
    )
    print("Tests: running boundary, leakage and regression suite")
    test_returncode = run_tests(data_dir, archive_path, windows_file, output_dir)
    print("Tests: PASS")
    timings = {"windows": {}, "started_at_utc": created_at}
    window_results = []
    comparisons = {}
    for window in config["windows"]:
        result = evaluate_window(data_dir, window)
        result["metrics"] = add_aggregate_differences(result["metrics"])
        window_started = time.perf_counter()
        comparisons[result["window"]["id"]] = window_comparisons(result)
        result["timings"]["bootstrap_seconds"] = time.perf_counter() - window_started
        result["timings"]["total_seconds"] = result["timings"]["total_before_bootstrap_seconds"] + result["timings"]["bootstrap_seconds"]
        timings["windows"][result["window"]["id"]] = result["timings"]
        window_results.append(result)
        print(
            "{}: warm={} nonempty={} assets={} B-A={:.12f} CI=[{:.12f}, {:.12f}]".format(
                result["window"]["id"],
                result["metrics"]["A"]["users"],
                result["metrics"]["A"]["nonempty_truth_users"],
                len(result["assets"]),
                comparisons[result["window"]["id"]]["all_users"][PRIMARY[0]]["mean_paired_difference"],
                comparisons[result["window"]["id"]]["all_users"][PRIMARY[0]]["paired_bootstrap_95_ci"]["lower"],
                comparisons[result["window"]["id"]]["all_users"][PRIMARY[0]]["paired_bootstrap_95_ci"]["upper"],
            )
        )
    panel = panel_results(window_results)
    timings["total_seconds"] = time.perf_counter() - started
    metrics_payload = {
        "status": "MEASURED DEVELOPMENT W1-W4",
        "protocol_hash": protocol["protocol_hash"],
        "windows": {
            result["window"]["id"]: {
                "cutoff": result["window"]["cutoff"],
                "end_exclusive": result["window"]["end_exclusive"],
                "eligible_assets": len(result["assets"]),
                "cohort": result["metrics"]["A"],
                "out_of_pool_truth_pairs": result["out_of_pool_truth"],
                "excluded_rows": result["excluded_rows"],
                "methods": result["metrics"],
                "comparisons": comparisons[result["window"]["id"]],
                "b2_equals_a": result["b2_equals_a"],
                "timings": result["timings"],
            }
            for result in window_results
        },
        "panel": panel,
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "confidence": 0.95,
            "quantiles": "linear",
            "new_window_rng": "numpy PCG64 batched" if np is not None else "stdlib random.Random fallback",
            "dev100_parity_rng": "stdlib random.Random(2027)",
            "shared_user_indices_per_cohort": np is not None,
            "user_order": protocol["user_order"],
        },
        "timings": timings,
    }
    write_json(output_dir / "metrics.json", metrics_payload)
    export_predictions(output_dir / "predictions.csv", window_results)
    export_per_user(output_dir / "per_user.csv", window_results)
    write_json(output_dir / "panel_results.json", panel)
    write_json(output_dir / "timings.json", timings)
    all_users = set()
    for result in window_results:
        all_users.update(result["users"])
    checks = {
        "dev100_parity": parity,
        "tests_returncode": test_returncode,
        "tests_passed": test_returncode == 0,
        "b2_equals_a_all_windows": all(result["b2_equals_a"] for result in window_results),
        "candidate_invariants_all_windows": True,
        "truth_eligible_all_windows": True,
        "output_git_ignored": True,
        "no_official_gsb433_access": True,
        "no_model_or_gpu_inference": True,
        "tuning": False,
        "replacement_selection": False,
        "summary_no_user_ids": True,
    }
    summary = summary_markdown(
        {
            "run_id": run_id,
            "created_at_utc": created_at,
            "data_dir": str(data_dir),
            "bootstrap": metrics_payload["bootstrap"],
        },
        window_results,
        comparisons,
        panel,
        checks,
        timings,
    )
    require(not any(uid in summary for uid in all_users), "Summary contains a user identifier")
    checks["summary_no_user_ids"] = True
    (output_dir / "SUMMARY.md").write_text(summary, encoding="utf-8")
    write_json(output_dir / "checks.json", checks)
    fingerprints = {
        "data_sha256": data_hashes,
        "archive_sha256": sha256_file(archive_path),
        "config_sha256": sha256_file(windows_file),
        "source_sha256": source_hashes,
        "output_sha256": {
            path.name: sha256_file(path)
            for path in sorted(output_dir.iterdir())
            if path.is_file() and path.name not in ("fingerprints.json", "manifest.json")
        },
    }
    write_json(output_dir / "fingerprints.json", fingerprints)
    manifest = {
        "run_id": run_id,
        "created_at_utc": created_at,
        "status": "COMPLETE",
        "protocol_hash": protocol["protocol_hash"],
        "data_dir": str(data_dir),
        "archive_path": str(archive_path),
        "archive_sha256": fingerprints["archive_sha256"],
        "windows_file": str(windows_file),
        "output_dir": str(output_dir),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__ if np is not None else None,
        "cpu_count": os.cpu_count(),
        "git": git_info(),
        "bootstrap": metrics_payload["bootstrap"],
        "methods": config["methods"],
        "windows": config["windows"],
        "protocol_sha256": sha256_file(output_dir / "protocol.json"),
        "fingerprints_sha256": sha256_file(output_dir / "fingerprints.json"),
        "files": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
        "official_gsb433_access": False,
        "model_inference": False,
        "gpu_inference": False,
        "downloads": False,
        "uploads": False,
        "tuning": False,
        "replacement_selection": False,
    }
    write_json(output_dir / "manifest.json", manifest)
    print("Panel: users={} B-A={:.12f} CI=[{:.12f}, {:.12f}]".format(
        panel["panel_users"],
        panel["comparisons"][PRIMARY[0]]["mean_paired_difference"],
        panel["comparisons"][PRIMARY[0]]["paired_bootstrap_95_ci"]["lower"],
        panel["comparisons"][PRIMARY[0]]["paired_bootstrap_95_ci"]["upper"],
    ))
    print("Output: {}".format(output_dir))
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    parity_parser = subparsers.add_parser("parity")
    parity_parser.add_argument("--data-dir", required=True, type=Path)
    parity_parser.add_argument("--reference-archive", required=True, type=Path)
    parity_parser.add_argument("--json-out", type=Path)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--data-dir", required=True, type=Path)
    run_parser.add_argument("--reference-archive", required=True, type=Path)
    run_parser.add_argument("--windows-file", required=True, type=Path)
    run_parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "parity":
        result = parity_dev100(args.data_dir, args.reference_archive)
        if args.json_out:
            write_json(args.json_out, result)
        print(json.dumps(result, indent=2))
        return 0
    run(args.data_dir, args.reference_archive, args.windows_file, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Retrospective matched-quota diagnostic for frozen GSB433 outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs"
PREDICTION_HEADER = ["method", "user_id", "rank", "ISIN"]
TOP_K = 10
CANDIDATE_COUNT = 50
USER_COUNT = 433
BOOTSTRAP_REPLICATES = 20000
BOOTSTRAP_SEED = 2027
BOOTSTRAP_CHUNK = 1000
HALF_LIFE_DAYS = 180
WEIGHTS = {"F": 0.45, "R": 0.45, "P": 0.10}
METHODS = ("C", "B_matched", "B", "A")
PRIMARY_COMPARISON = ("C_minus_B_matched", "C", "B_matched")
COMPARISONS = (
    PRIMARY_COMPARISON,
    ("B_matched_minus_B", "B_matched", "B"),
    ("C_minus_B", "C", "B"),
)
SUBSETS = ("all", "valid", "fallback")
BOOTSTRAP_METRICS = ("new_hits", "ndcg")
EXPECTED_PROTOCOL_SHA256 = "6bd2b7ef52c4e213f82537c73247e8d920ffcaa8430bff7153015ec23ea764a9"
EXPECTED_USERS_SHA256 = "eaf915bb84a1c9753164745544a62c3e555fbf45f992a9d002f6b4e84a8a000a"
EXPECTED_ORDERED_CANDIDATE_SHA256 = "dcb9b797568dc5415277376dc3e74f06802e3057ca5c921989f9227c6a9667f7"
EXPECTED_A_SHA256 = "ecd0a97180dd6c42389873cb642cc97d743b760b6eb913d48cbb1b7a3c6b1da2"
EXPECTED_B_SHA256 = "982f0a762cec6b397520227ac42477894cec07597e5b8542068da8461455a455"
EXPECTED_C_SHA256 = "67cabb370d3d2bc4eb8916679f5d05ea748fbc35e64806d3556b7e62257e04e9"
EXPECTED_NDCG = {
    "A": 0.5017324973355878,
    "B": 0.5259297299063989,
    "C": 0.34425591485367735,
}
EXPECTED_C_REPEAT_HITS = 829
EXPECTED_C_NEW_HITS = 43
EXPECTED_C_REPEAT_SLOTS = 3139
EXPECTED_FALLBACK = 118
EXPECTED_VALID = 315


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path, header, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Candidate:
    isin: str
    candidate_rank: int
    as_of_name: str
    metadata_timestamp: str
    personal_buy_count: int
    last_buy_date: str | None
    global_distinct_buyers: int

    @property
    def candidate_class(self):
        return "repeat" if self.personal_buy_count > 0 else "new"


@dataclass(frozen=True)
class ScoredCandidate:
    score: float
    f: float
    r: float
    p: float
    candidate: Candidate


class ZipBundle:
    def __init__(self, path):
        self.path = Path(path)
        self.zf = zipfile.ZipFile(self.path)

    def close(self):
        self.zf.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def member(self, suffix):
        names = [
            name
            for name in self.zf.namelist()
            if not name.endswith("/") and (name == suffix or name.endswith("/" + suffix))
        ]
        require(len(names) == 1, f"Expected one ZIP member ending with {suffix}; found {len(names)}")
        return names[0]

    def read(self, suffix):
        return self.zf.read(self.member(suffix))

    def sha256(self, suffix):
        return sha256_bytes(self.read(suffix))


def extract_zip(path, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    root = destination.resolve()
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            target = (destination / info.filename).resolve()
            require(root in target.parents, "ZIP member escapes destination")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))
    return destination


def find_containing(root, filename):
    matches = sorted(Path(root).rglob(filename))
    require(len(matches) == 1, f"Expected one extracted {filename}; found {len(matches)}")
    return matches[0].parent


def prepare_output_dir(path):
    path = Path(path).resolve()
    root = OUTPUT_ROOT.resolve()
    require(root in path.parents, "Output directory must be under ignored outputs/")
    require(path.name.startswith("matched-quota-"), "Output directory must be named matched-quota-<run-id>")
    require(not path.exists(), "Output directory must be fresh")
    path.mkdir(parents=True)
    return path


def load_protocol_and_users(zip_path):
    with ZipBundle(zip_path) as bundle:
        protocol_bytes = bundle.read("protocol.json")
        users_bytes = bundle.read("users.txt")
        evaluator_hash = bundle.sha256("fkn_final_evaluate.py")
        starter_hash = bundle.sha256("far_trans_starter/starter.py")
    require(sha256_bytes(protocol_bytes) == EXPECTED_PROTOCOL_SHA256, "Official protocol hash differs")
    require(sha256_bytes(users_bytes) == EXPECTED_USERS_SHA256, "Official users hash differs")
    protocol = json.loads(protocol_bytes.decode("utf-8"))
    users = [line.strip() for line in users_bytes.decode("utf-8").splitlines() if line.strip()]
    require(len(users) == USER_COUNT == len(set(users)), "Official user list is not 433 unique users")
    require(protocol["users"] == USER_COUNT, "Protocol user count differs")
    require(protocol["nonempty_truth"] == USER_COUNT, "Protocol truth count differs")
    require(protocol["eligible_assets"] == 785, "Protocol eligible universe differs")
    require(protocol["k"] == TOP_K and protocol["repeat_allowed"] is True, "Protocol ranking rules differ")
    return protocol, users, protocol_bytes, users_bytes, evaluator_hash, starter_hash


def parse_predictions(data, users, label):
    text = data.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    require(reader.fieldnames == PREDICTION_HEADER, f"{label}: unexpected prediction header")
    by_user = defaultdict(dict)
    methods = set()
    rows = 0
    for row in reader:
        rows += 1
        require(None not in row and all(value not in (None, "") for value in row.values()), f"{label}: malformed row")
        method = row["method"]
        user = row["user_id"]
        rank_value = row["rank"]
        isin = row["ISIN"]
        methods.add(method)
        require(len(methods) == 1, f"{label}: expected exactly one method")
        require(user in users, f"{label}: user outside official cohort")
        require(rank_value in {str(value) for value in range(1, TOP_K + 1)}, f"{label}: invalid rank")
        rank = int(rank_value)
        require(rank not in by_user[user], f"{label}: duplicate rank")
        by_user[user][rank] = isin
    require(methods, f"{label}: no predictions")
    require(set(by_user) == set(users), f"{label}: user set differs")
    rankings = {}
    for user in users:
        order = by_user[user]
        require(sorted(order) == list(range(1, TOP_K + 1)), f"{label}: incomplete ranks")
        values = [order[rank] for rank in range(1, TOP_K + 1)]
        require(len(set(values)) == TOP_K, f"{label}: repeated asset")
        rankings[user] = values
    require(rows == USER_COUNT * TOP_K, f"{label}: unexpected row count")
    return methods.pop(), rankings, rows


def parse_canonical(protocol, users, canonical_zip):
    with ZipBundle(canonical_zip) as bundle:
        manifest_bytes = bundle.read("candidate_manifest.json")
        csv_bytes = bundle.read("canonical_candidates.csv")
        jsonl_bytes = bundle.read("canonical_candidates.jsonl")
        canonical_protocol_bytes = bundle.read("protocol.json")
        canonical_users_bytes = bundle.read("users.txt")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        artifact_hashes = {
            name: sha256_bytes(bundle.read(name))
            for name in manifest["artifact_sha256"]
        }
    require(artifact_hashes == manifest["artifact_sha256"], "Canonical artifact hashes differ")
    require(sha256_bytes(canonical_protocol_bytes) == EXPECTED_PROTOCOL_SHA256, "Canonical protocol hash differs")
    require(sha256_bytes(canonical_users_bytes) == EXPECTED_USERS_SHA256, "Canonical users hash differs")
    require(manifest["source_sha256"] == protocol["source_sha256"], "Canonical source hashes differ")
    require(manifest["candidate_count_per_user"] == CANDIDATE_COUNT, "Canonical candidate count differs")
    require(manifest["total_candidate_positions"] == USER_COUNT * CANDIDATE_COUNT, "Canonical positions differ")

    records = [json.loads(line) for line in jsonl_bytes.decode("utf-8").splitlines() if line.strip()]
    require(len(records) == USER_COUNT, "Canonical JSONL user count differs")
    require([record["user_id"] for record in records] == users, "Canonical JSONL user order differs")
    by_user = {}
    class_by_user = {}
    future_fields = 0
    missing_last_buy = 0
    for record in records:
        user = record["user_id"]
        require(record["cutoff"] == protocol["cutoff"], "Canonical cutoff differs")
        candidates = []
        classes = {}
        for position, row in enumerate(record["candidates"], 1):
            require(row["candidate_rank"] == position, "Canonical candidate rank differs")
            metadata_date = str(row["metadata_timestamp"])[:10]
            last_buy = row["last_historical_buy_date"] or None
            future_fields += int(metadata_date >= protocol["cutoff"])
            future_fields += int(bool(last_buy) and last_buy >= protocol["cutoff"])
            missing_last_buy += int(last_buy is None)
            candidate = Candidate(
                isin=row["ISIN"],
                candidate_rank=position,
                as_of_name=row["as_of_name"],
                metadata_timestamp=row["metadata_timestamp"],
                personal_buy_count=int(row["personal_historical_buy_count"]),
                last_buy_date=last_buy,
                global_distinct_buyers=int(row["global_historical_distinct_buyers"]),
            )
            candidates.append(candidate)
            classes[candidate.isin] = candidate.candidate_class
        require(len(candidates) == CANDIDATE_COUNT, "Canonical user does not have 50 candidates")
        require(len(classes) == CANDIDATE_COUNT, "Canonical user has duplicate candidates")
        require(record["candidate_ids"] == [candidate.isin for candidate in candidates], "Canonical IDs differ")
        by_user[user] = candidates
        class_by_user[user] = classes
    require(future_fields == 0, "Canonical candidate fields include future dates")
    require(missing_last_buy == sum(c.personal_buy_count == 0 for values in by_user.values() for c in values),
            "Canonical unseen-candidate recency fields differ")

    reader = csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig")))
    require(next(reader) == ["user_id", "candidate_rank", "ISIN"], "Canonical CSV header differs")
    expected_rows = [
        [user, str(position), isin]
        for user in users
        for position, isin in enumerate([c.isin for c in by_user[user]], 1)
    ]
    require(list(reader) == expected_rows, "Canonical CSV and JSONL positions differ")
    ordered = [[user, [candidate.isin for candidate in by_user[user]]] for user in users]
    ordered_hash = sha256_bytes(
        json.dumps(ordered, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    require(ordered_hash == manifest["ordered_candidate_sha256"] == EXPECTED_ORDERED_CANDIDATE_SHA256,
            "Ordered candidate hash differs")
    eligible_ids = set(manifest["eligible_asset_ids"])
    require(len(eligible_ids) == protocol["eligible_assets"], "Canonical eligible universe differs")
    require(
        all(candidate.isin in eligible_ids for values in by_user.values() for candidate in values),
        "Canonical pool contains an ineligible asset",
    )
    class_counts = Counter(
        candidate.candidate_class for values in by_user.values() for candidate in values
    )
    return {
        "manifest": manifest,
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "csv_sha256": sha256_bytes(csv_bytes),
        "jsonl_sha256": sha256_bytes(jsonl_bytes),
        "ordered_candidate_sha256": ordered_hash,
        "by_user": by_user,
        "class_by_user": class_by_user,
        "class_counts": dict(class_counts),
        "future_fields": future_fields,
        "missing_last_buy": missing_last_buy,
    }


def load_responses(c_response_zip, users):
    with ZipBundle(c_response_zip) as bundle:
        response_bytes = bundle.read("responses.jsonl")
    rows = [json.loads(line) for line in response_bytes.decode("utf-8").splitlines() if line.strip()]
    require(len(rows) == USER_COUNT, "C response count differs")
    require(len({row["request"]["user_id"] for row in rows}) == USER_COUNT, "C response users are duplicated")
    require({row["request"]["user_id"] for row in rows} == set(users), "C response user set differs")
    status = {}
    for row in rows:
        user = row["request"]["user_id"]
        require(isinstance(row.get("fallback"), bool), "C response lacks logged fallback flag")
        status[user] = {
            "fallback": row["fallback"],
            "failure_reason": row.get("failure_reason") or "",
            "status": row.get("status") or "",
        }
    counts = Counter(value["fallback"] for value in status.values())
    require(counts[True] == EXPECTED_FALLBACK, "Logged fallback count differs")
    require(counts[False] == EXPECTED_VALID, "Logged valid count differs")
    return status, sha256_bytes(response_bytes)


def score_candidates(candidates, cutoff):
    cutoff_date = date.fromisoformat(cutoff)
    max_f = max(candidate.personal_buy_count for candidate in candidates)
    max_p = max(candidate.global_distinct_buyers for candidate in candidates)
    scores = []
    for candidate in candidates:
        f = (
            math.log1p(candidate.personal_buy_count) / math.log1p(max_f)
            if max_f > 0
            else 0.0
        )
        p = (
            math.log1p(candidate.global_distinct_buyers) / math.log1p(max_p)
            if max_p > 0
            else 0.0
        )
        if candidate.last_buy_date:
            age_days = (cutoff_date - date.fromisoformat(candidate.last_buy_date)).days
            r = 2 ** (-age_days / HALF_LIFE_DAYS)
        else:
            r = 0.0
        score = WEIGHTS["F"] * f + WEIGHTS["R"] * r + WEIGHTS["P"] * p
        scores.append(ScoredCandidate(score=score, f=f, r=r, p=p, candidate=candidate))
    return sorted(
        scores,
        key=lambda value: (-value.score, value.candidate.candidate_rank, value.candidate.isin),
    )


def reconstruct_b(candidates, cutoff):
    scored = score_candidates(candidates, cutoff)
    return scored, [value.candidate.isin for value in scored]


def build_matched_control(c_ranking, b_full_order, class_by_isin):
    queues = {
        "repeat": deque(isin for isin in b_full_order if class_by_isin[isin] == "repeat"),
        "new": deque(isin for isin in b_full_order if class_by_isin[isin] == "new"),
    }
    chosen = []
    for isin in c_ranking:
        candidate_class = class_by_isin[isin]
        require(queues[candidate_class], "B pool exhausted within a requested class")
        chosen.append(queues[candidate_class].popleft())
    require(len(set(chosen)) == TOP_K, "Matched control repeats an asset")
    require(all(class_by_isin[left] == class_by_isin[right] for left, right in zip(c_ranking, chosen)),
            "Matched control class pattern differs")
    return chosen


def idcg_denominator(relevant_count):
    return sum(1.0 / math.log2(position + 2) for position in range(min(TOP_K, relevant_count)))


def user_metrics(ranking, relevant, class_by_isin):
    denominator = idcg_denominator(len(relevant))
    repeat_slots = 0
    new_slots = 0
    repeat_hits = 0
    new_hits = 0
    repeat_dcg = 0.0
    new_dcg = 0.0
    for position, isin in enumerate(ranking[:TOP_K], 1):
        gain = 1.0 / math.log2(position + 1)
        candidate_class = class_by_isin[isin]
        if candidate_class == "repeat":
            repeat_slots += 1
        else:
            new_slots += 1
        if isin in relevant:
            if candidate_class == "repeat":
                repeat_hits += 1
                repeat_dcg += gain
            else:
                new_hits += 1
                new_dcg += gain
    ndcg = (repeat_dcg + new_dcg) / denominator if denominator else 0.0
    return {
        "relevant_count": len(relevant),
        "repeat_slots": repeat_slots,
        "new_slots": new_slots,
        "repeat_hits": repeat_hits,
        "new_hits": new_hits,
        "repeat_dcg": repeat_dcg / denominator if denominator else 0.0,
        "new_dcg": new_dcg / denominator if denominator else 0.0,
        "ndcg": ndcg,
        "new_hit_rate": new_hits / new_slots if new_slots else None,
    }


def average(values):
    return sum(values) / len(values) if values else None


def method_summary(records, users):
    values = [records[user] for user in users]
    repeat_hits = sum(value["repeat_hits"] for value in values)
    new_hits = sum(value["new_hits"] for value in values)
    repeat_slots = sum(value["repeat_slots"] for value in values)
    new_slots = sum(value["new_slots"] for value in values)
    return {
        "users": len(values),
        "relevant_assets": sum(value["relevant_count"] for value in values),
        "repeat_slots": repeat_slots,
        "new_slots": new_slots,
        "repeat_hits": repeat_hits,
        "new_hits": new_hits,
        "repeat_hits_per_user": average([value["repeat_hits"] for value in values]),
        "new_hits_per_user": average([value["new_hits"] for value in values]),
        "repeat_hit_rate": repeat_hits / repeat_slots if repeat_slots else None,
        "new_hit_rate": new_hits / new_slots if new_slots else None,
        "ndcg_at_10": average([value["ndcg"] for value in values]),
        "repeat_dcg_contribution": average([value["repeat_dcg"] for value in values]),
        "new_dcg_contribution": average([value["new_dcg"] for value in values]),
        "users_with_new_slots": sum(value["new_slots"] > 0 for value in values),
    }


def comparison_summary(records, users, left, right, metric):
    differences = [records[left][user][metric] - records[right][user][metric] for user in users]
    if metric in {"repeat_hits", "new_hits"}:
        differences = [int(value) for value in differences]
    wins = sum(value > 0 for value in differences)
    ties = sum(value == 0 for value in differences)
    losses = sum(value < 0 for value in differences)
    return {
        "left": left,
        "right": right,
        "metric": metric,
        "users": len(users),
        "mean_difference": average(differences),
        "total_difference": sum(differences)
        if metric in {"repeat_hits", "new_hits", "repeat_slots", "new_slots"}
        else None,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "differences": differences,
    }


def bootstrap_shared(differences, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED, chunk_size=BOOTSTRAP_CHUNK):
    labels = list(differences)
    require(labels, "Bootstrap requires differences")
    n = len(differences[labels[0]])
    require(n > 0 and all(len(values) == n for values in differences.values()), "Bootstrap cohorts differ")
    arrays = {label: np.asarray(values, dtype=np.float64) for label, values in differences.items()}
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = {label: [] for label in labels}
    remaining = replicates
    while remaining:
        size = min(chunk_size, remaining)
        indices = rng.integers(0, n, size=(size, n), dtype=np.int32)
        for label, values in arrays.items():
            samples[label].append(values[indices].mean(axis=1))
        remaining -= size
    result = {}
    for label, parts in samples.items():
        values = np.concatenate(parts)
        lower, upper = np.quantile(values, [0.025, 0.975], method="linear")
        result[label] = {
            "mean": float(np.mean(arrays[label])),
            "lower": float(lower),
            "upper": float(upper),
            "users": n,
            "replicates": replicates,
            "seed": seed,
            "confidence": 0.95,
            "quantiles": "linear",
            "rng": "numpy PCG64",
            "shared_user_indices": True,
        }
    return result


def load_prediction_file(path, users, label):
    data = Path(path).read_bytes()
    method, rankings, rows = parse_predictions(data, users, label)
    return method, rankings, rows, sha256_bytes(data)


def copy_member(zip_path, member, destination):
    with ZipBundle(zip_path) as bundle:
        data = bundle.read(member)
    destination = Path(destination)
    destination.write_bytes(data)
    return sha256_bytes(data)


def check_record(name, passed, detail):
    require(passed, f"{name} failed: {detail}")
    return {"name": name, "passed": True, "detail": detail}


def load_package_protocol(package_dir):
    protocol_path = Path(package_dir) / "protocol.json"
    users_path = Path(package_dir) / "users.txt"
    protocol = read_json(protocol_path)
    users = [line.strip() for line in users_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return protocol, users, sha256_file(protocol_path), sha256_file(users_path)


def run_official_evaluator(package_dir, data_dir, predictions_path, output_path):
    command = [
        sys.executable,
        "-B",
        str(Path(package_dir) / "fkn_final_evaluate.py"),
        "--data-dir",
        str(Path(data_dir)),
        "--predictions",
        str(Path(predictions_path)),
    ]
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        timeout=1800,
    )
    if result.returncode != 0:
        error_path = Path(output_path).with_name(Path(output_path).stem + "_stderr.log")
        error_path.write_text(result.stderr or "", encoding="utf-8")
        raise RuntimeError(f"Official evaluator failed; see {error_path.name}")
    output = json.loads(result.stdout)
    Path(output_path).write_text(result.stdout, encoding="utf-8")
    return command, output


def load_starter(package_dir):
    starter_path = Path(package_dir) / "far_trans_starter" / "starter.py"
    spec = importlib.util.spec_from_file_location("frozen_far_trans_starter", starter_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def artifact_hashes(out, exclusions):
    hashes = {}
    for path in sorted(Path(out).rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(out).as_posix()
        if relative.startswith("work/") or relative in exclusions:
            continue
        hashes[relative] = sha256_file(path)
    return hashes


def construct(args):
    out = prepare_output_dir(args.output_dir)
    started = utc_now()
    protocol, users, protocol_bytes, users_bytes, evaluator_hash, starter_hash = load_protocol_and_users(
        args.official_package_zip
    )
    canonical = parse_canonical(protocol, users, args.canonical_zip)
    checks = []
    checks.append(check_record("official_protocol", True, {"sha256": EXPECTED_PROTOCOL_SHA256}))
    checks.append(check_record("official_users", True, {"users": len(users), "sha256": EXPECTED_USERS_SHA256}))
    checks.append(
        check_record(
            "ordered_candidates",
            True,
            {
                "candidate_positions": USER_COUNT * CANDIDATE_COUNT,
                "sha256": canonical["ordered_candidate_sha256"],
            },
        )
    )
    checks.append(
        check_record(
            "canonical_structure",
            True,
            {
                "users": USER_COUNT,
                "candidates_per_user": CANDIDATE_COUNT,
                "classes": canonical["class_counts"],
                "future_dated_fields": canonical["future_fields"],
            },
        )
    )
    checks.append(
        check_record(
            "zero_future_information",
            canonical["future_fields"] == 0,
            {"future_dated_candidate_fields": canonical["future_fields"]},
        )
    )

    input_hashes = {
        "canonical_zip": sha256_file(args.canonical_zip),
        "ab_zip": sha256_file(args.ab_zip),
        "c_zip": sha256_file(args.c_zip),
        "official_package_zip": sha256_file(args.official_package_zip),
        "canonical_candidates_csv": canonical["csv_sha256"],
        "canonical_candidates_jsonl": canonical["jsonl_sha256"],
        "candidate_manifest": canonical["manifest_sha256"],
        "protocol": sha256_bytes(protocol_bytes),
        "users": sha256_bytes(users_bytes),
        "official_evaluator": evaluator_hash,
        "official_starter": starter_hash,
    }

    prediction_payloads = {}
    with ZipBundle(args.ab_zip) as bundle:
        for label, member, expected in (
            ("A", "control_A_predictions.csv", EXPECTED_A_SHA256),
            ("B", "control_B_predictions.csv", EXPECTED_B_SHA256),
        ):
            data = bundle.read(member)
            digest = sha256_bytes(data)
            require(digest == expected, f"Control {label} prediction hash differs")
            prediction_payloads[label] = data
            input_hashes[f"predictions_{label}"] = digest
    with ZipBundle(args.c_zip) as bundle:
        c_data = bundle.read("predictions.csv")
        c_digest = sha256_bytes(c_data)
        require(c_digest == EXPECTED_C_SHA256, "C prediction hash differs")
        prediction_payloads["C"] = c_data
        input_hashes["predictions_C"] = c_digest
    responses, response_digest = load_responses(args.c_zip, users)
    input_hashes["responses_jsonl"] = response_digest

    rankings = {}
    methods = {}
    for label in ("A", "B", "C"):
        method, values, rows = parse_predictions(prediction_payloads[label], users, label)
        require(rows == USER_COUNT * TOP_K, f"{label}: row count differs")
        methods[label] = method
        rankings[label] = values

    require(all(
        rankings["A"][user] == [candidate.isin for candidate in canonical["by_user"][user][:TOP_K]]
        for user in users
    ), "A is not the first ten canonical candidates")
    for label in ("B", "C"):
        require(all(
            set(rankings[label][user]) <= set(canonical["class_by_user"][user]) and len(set(rankings[label][user])) == TOP_K
            for user in users
        ), f"{label} is not a unique top-ten subset of the fixed pool")
    checks.append(
        check_record(
            "fixed_pool_exposure",
            True,
            {"A_first_ten_users": USER_COUNT, "B_pool_users": USER_COUNT, "C_pool_users": USER_COUNT},
        )
    )

    fallback_users = {user for user in users if responses[user]["fallback"]}
    valid_users = set(users) - fallback_users
    c_equals_a = {user for user in users if rankings["C"][user] == rankings["A"][user]}
    checks.append(
        check_record(
            "logged_fallback_status",
            len(fallback_users) == EXPECTED_FALLBACK and len(valid_users) == EXPECTED_VALID,
            {
                "valid": len(valid_users),
                "fallback": len(fallback_users),
                "c_equals_a_total": len(c_equals_a),
                "logged_fallback_and_equal_A": len(c_equals_a & fallback_users),
                "valid_and_equal_A": len(c_equals_a & valid_users),
            },
        )
    )
    checks.append(
        check_record(
            "fallback_rankings",
            all(rankings["C"][user] == rankings["A"][user] for user in fallback_users),
            {"logged_fallback_users_matching_A": len(fallback_users)},
        )
    )

    b_full = {}
    bm = {}
    b_position_matches = 0
    bm_class_matches = 0
    b_scores = []
    for user in users:
        scored, full_order = reconstruct_b(canonical["by_user"][user], protocol["cutoff"])
        b_full[user] = full_order
        saved = rankings["B"][user]
        b_position_matches += sum(left == right for left, right in zip(full_order[:TOP_K], saved))
        require(full_order[:TOP_K] == saved, f"B reconstruction differs for {user}")
        matched = build_matched_control(rankings["C"][user], full_order, canonical["class_by_user"][user])
        bm[user] = matched
        require(len(set(matched)) == TOP_K, "Matched control uniqueness differs")
        require(set(matched) <= set(canonical["class_by_user"][user]), "Matched control leaves the fixed pool")
        bm_class_matches += sum(
            canonical["class_by_user"][user][left] == canonical["class_by_user"][user][right]
            for left, right in zip(rankings["C"][user], matched)
        )
        for value in scored:
            b_scores.append(
                [
                    user,
                    value.candidate.candidate_rank,
                    value.candidate.isin,
                    value.candidate.candidate_class,
                    value.f,
                    value.r,
                    value.p,
                    value.score,
                ]
            )
    require(b_position_matches == USER_COUNT * TOP_K, "B reconstruction mismatch")
    require(bm_class_matches == USER_COUNT * TOP_K, "Matched control class mismatch")
    checks.append(
        check_record(
            "b_reconstruction",
            True,
            {"compared_positions": USER_COUNT * TOP_K, "exact_positions": b_position_matches},
        )
    )
    checks.append(
        check_record(
            "b_matched_control",
            True,
            {
                "users": USER_COUNT,
                "positions": USER_COUNT * TOP_K,
                "class_matches": bm_class_matches,
                "unique_per_user": USER_COUNT,
                "eligible_per_user": USER_COUNT,
            },
        )
    )

    c_class_slots = Counter(
        canonical["class_by_user"][user][isin] for user in users for isin in rankings["C"][user]
    )
    require(c_class_slots["repeat"] == EXPECTED_C_REPEAT_SLOTS, "C repeat slot count differs")
    require(c_class_slots["new"] == USER_COUNT * TOP_K - EXPECTED_C_REPEAT_SLOTS, "C new slot count differs")
    new_slots_equal = all(
        sum(canonical["class_by_user"][user][isin] == "new" for isin in rankings["C"][user])
        == sum(canonical["class_by_user"][user][isin] == "new" for isin in bm[user])
        for user in users
    )
    require(new_slots_equal, "C and B-matched new slot counts differ")
    checks.append(
        check_record(
            "c_slot_classes",
            True,
            {"repeat_slots": c_class_slots["repeat"], "new_slots": c_class_slots["new"]},
        )
    )
    checks.append(
        check_record(
            "matched_slot_counts",
            True,
            {"users_with_equal_new_slots": USER_COUNT, "new_slots": c_class_slots["new"]},
        )
    )

    for label, member in (
        ("A", "control_A_predictions.csv"),
        ("B", "control_B_predictions.csv"),
        ("C", "predictions.csv"),
    ):
        (out / f"predictions_{label}.csv").write_bytes(prediction_payloads[label])
    write_csv(
        out / "b_full_ranking.csv",
        PREDICTION_HEADER,
        (
            ["b_reconstructed_full", user, rank, isin]
            for user in users
            for rank, isin in enumerate(b_full[user], 1)
        ),
    )
    write_csv(
        out / "b_full_scores.csv",
        ["user_id", "candidate_rank", "ISIN", "class", "F", "R", "P", "score"],
        b_scores,
    )
    write_csv(
        out / "b_matched_predictions.csv",
        PREDICTION_HEADER,
        (
            ["b_matched_control", user, rank, isin]
            for user in users
            for rank, isin in enumerate(bm[user], 1)
        ),
    )
    write_csv(
        out / "candidate_classes.csv",
        ["user_id", "candidate_rank", "ISIN", "class", "personal_historical_buy_count", "last_historical_buy_date"],
        (
            [
                user,
                candidate.candidate_rank,
                candidate.isin,
                candidate.candidate_class,
                candidate.personal_buy_count,
                candidate.last_buy_date or "",
            ]
            for user in users
            for candidate in canonical["by_user"][user]
        ),
    )
    write_csv(
        out / "fallback_status.csv",
        ["user_id", "fallback", "failure_reason"],
        ([user, responses[user]["fallback"], responses[user]["failure_reason"]] for user in users),
    )
    write_json(out / "construction_checks.json", {"status": "PASS", "checks": checks})

    freeze_artifacts = artifact_hashes(out, {"design_freeze.json"})
    freeze = {
        "status": "FROZEN_BEFORE_LABEL_ACCESS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_started_at_utc": started,
        "protocol": {
            "protocol_id": protocol["protocol_id"],
            "cutoff": protocol["cutoff"],
            "end_exclusive": protocol["end_exclusive"],
            "horizon_days": protocol["horizon_days"],
            "k": protocol["k"],
            "users": len(users),
            "valid_users": len(valid_users),
            "fallback_users": len(fallback_users),
        },
        "inputs": input_hashes,
        "input_paths": {
            "canonical_zip": str(Path(args.canonical_zip).resolve()),
            "ab_zip": str(Path(args.ab_zip).resolve()),
            "c_zip": str(Path(args.c_zip).resolve()),
            "official_package_zip": str(Path(args.official_package_zip).resolve()),
        },
        "construction": {
            "candidate_positions": USER_COUNT * CANDIDATE_COUNT,
            "ordered_candidate_sha256": canonical["ordered_candidate_sha256"],
            "b_reconstruction_positions_exact": b_position_matches,
            "b_matched_class_matches": bm_class_matches,
            "c_repeat_slots": c_class_slots["repeat"],
            "c_new_slots": c_class_slots["new"],
            "label_fields_read": [],
        },
        "method": {
            "b_scores": "0.45F + 0.45R + 0.10P",
            "b_half_life_days": HALF_LIFE_DAYS,
            "b_ties": "canonical candidate_rank ascending, then ISIN ascending",
            "b_matched": "for each C rank, take the highest remaining B-ranked candidate of the same repeat/new class",
            "primary_endpoint": "paired C minus B-matched new hits per user",
            "idcg": "binary top-10 IDCG from the full eligible evaluation truth",
            "bootstrap": {
                "replicates": BOOTSTRAP_REPLICATES,
                "seed": BOOTSTRAP_SEED,
                "rng": "numpy PCG64",
                "quantiles": "linear",
                "shared_user_indices": True,
            },
        },
        "artifacts": freeze_artifacts,
    }
    write_json(out / "design_freeze.json", freeze)
    return {"out": out, "freeze": freeze, "checks": checks}


def load_freeze(out):
    freeze = read_json(Path(out) / "design_freeze.json")
    require(freeze["status"] == "FROZEN_BEFORE_LABEL_ACCESS", "Design freeze status differs")
    for relative, expected in freeze["artifacts"].items():
        path = Path(out) / relative
        require(path.is_file(), f"Frozen artifact missing: {relative}")
        require(sha256_file(path) == expected, f"Frozen artifact changed: {relative}")
    construction_checks = read_json(Path(out) / "construction_checks.json")
    require(construction_checks["status"] == "PASS", "Construction checks did not pass")
    return freeze, construction_checks


def evaluate(args):
    out = Path(args.output_dir).resolve()
    require(OUTPUT_ROOT.resolve() in out.parents, "Output directory must be under ignored outputs/")
    require(out.is_dir(), "Output directory must already contain a frozen construction")
    freeze, construction_checks = load_freeze(out)
    require(
        sha256_file(args.official_package_zip) == freeze["inputs"]["official_package_zip"],
        "Official package ZIP differs from the frozen input",
    )
    started = utc_now()
    package_work = out / "work" / "official_package"
    if not package_work.exists():
        extract_zip(args.official_package_zip, package_work)
    package_dir = find_containing(package_work, "fkn_final_evaluate.py")
    protocol, users, protocol_sha, users_sha = load_package_protocol(package_dir)
    require(protocol_sha == EXPECTED_PROTOCOL_SHA256, "Extracted protocol hash differs")
    require(users_sha == EXPECTED_USERS_SHA256, "Extracted users hash differs")
    require(len(users) == USER_COUNT and freeze["protocol"]["users"] == USER_COUNT, "Extracted user count differs")

    for name, digest in protocol["source_sha256"].items():
        path = Path(args.data_dir) / name
        require(path.is_file(), f"Data file missing: {name}")
        require(sha256_file(path) == digest, f"Data hash differs: {name}")

    official = {}
    official_commands = {}
    for label, filename in (
        ("A", "predictions_A.csv"),
        ("B", "predictions_B.csv"),
        ("C", "predictions_C.csv"),
        ("B_matched", "b_matched_predictions.csv"),
    ):
        command, result = run_official_evaluator(
            package_dir,
            args.data_dir,
            out / filename,
            out / f"official_evaluation_{label}.json",
        )
        require(result["metrics"]["users"] == USER_COUNT, f"{label}: evaluator user count differs")
        require(result["metrics"]["nonempty_truth_users"] == USER_COUNT, f"{label}: evaluator truth count differs")
        require(result["predictions_sha256"] == sha256_file(out / filename), f"{label}: evaluator prediction hash differs")
        official[label] = result
        official_commands[label] = command
    for label, expected in EXPECTED_NDCG.items():
        require(
            abs(official[label]["metrics"]["ndcg_at_10"] - expected) <= 1e-12,
            f"{label}: official nDCG differs from frozen value",
        )

    starter = load_starter(package_dir)
    assets, profiles, history, truth, end_exclusive, excluded_rows = starter.load_data(
        args.data_dir, protocol["cutoff"], protocol["horizon_days"]
    )
    official_users = starter.select_users(
        profiles, history, protocol["cohort"], None, package_dir / "users.txt"
    )
    require(official_users == users, "Official user order differs")
    require(end_exclusive == protocol["end_exclusive"], "Official end date differs")
    require(all(truth.get(user) for user in users), "Official truth includes an empty user")
    require(len(assets) == protocol["eligible_assets"], "Official eligible universe differs")

    class_rows = list(csv.DictReader((out / "candidate_classes.csv").open(encoding="utf-8", newline="")))
    class_by_user = defaultdict(dict)
    for row in class_rows:
        class_by_user[row["user_id"]][row["ISIN"]] = row["class"]
    require(all(len(class_by_user[user]) == CANDIDATE_COUNT for user in users), "Class map is incomplete")

    fallback_rows = list(csv.DictReader((out / "fallback_status.csv").open(encoding="utf-8", newline="")))
    fallback = {row["user_id"]: row["fallback"] == "True" for row in fallback_rows}
    require(set(fallback) == set(users), "Fallback status user set differs")
    require(sum(fallback.values()) == EXPECTED_FALLBACK, "Fallback status count differs")
    fallback_users = {user for user in users if fallback[user]}
    valid_users = [user for user in users if not fallback[user]]
    fallback_order = [user for user in users if fallback[user]]
    subsets = {"all": users, "valid": valid_users, "fallback": fallback_order}

    rankings = {}
    for label, filename in (
        ("A", "predictions_A.csv"),
        ("B", "predictions_B.csv"),
        ("C", "predictions_C.csv"),
        ("B_matched", "b_matched_predictions.csv"),
    ):
        method, values, rows, digest = load_prediction_file(out / filename, users, label)
        require(rows == USER_COUNT * TOP_K, f"{label}: output row count differs")
        rankings[label] = values

    require(
        all(rankings["C"][user] == rankings["A"][user] for user in fallback_users),
        "Logged fallback outputs do not equal A",
    )
    c_equals_a = {user for user in users if rankings["C"][user] == rankings["A"][user]}

    records = {method: {} for method in METHODS}
    for method in METHODS:
        for user in users:
            values = user_metrics(
                rankings[method][user],
                truth.get(user, set()),
                class_by_user[user],
            )
            official_ndcg = starter.ndcg10(rankings[method][user], truth.get(user, set()))
            require(abs(values["ndcg"] - official_ndcg) <= 1e-15, "Internal nDCG differs from official starter")
            records[method][user] = values

    c_counts = {
        "repeat_hits": sum(records["C"][user]["repeat_hits"] for user in users),
        "new_hits": sum(records["C"][user]["new_hits"] for user in users),
        "repeat_slots": sum(records["C"][user]["repeat_slots"] for user in users),
        "new_slots": sum(records["C"][user]["new_slots"] for user in users),
    }
    require(c_counts["repeat_hits"] == EXPECTED_C_REPEAT_HITS, "C repeat hit count differs")
    require(c_counts["new_hits"] == EXPECTED_C_NEW_HITS, "C new hit count differs")
    require(c_counts["repeat_slots"] == EXPECTED_C_REPEAT_SLOTS, "C repeat slot count differs")
    require(c_counts["new_slots"] == USER_COUNT * TOP_K - EXPECTED_C_REPEAT_SLOTS, "C new slot count differs")
    require(
        all(
            records["C"][user]["new_slots"] == records["B_matched"][user]["new_slots"]
            for user in users
        ),
        "C and matched control new slot counts differ",
    )
    for method in METHODS:
        for user in users:
            value = records[method][user]
            require(
                abs(value["ndcg"] - (value["repeat_dcg"] + value["new_dcg"])) <= 1e-15,
                "nDCG component sum differs",
            )

    comparisons = {}
    bootstrap_input = {}
    for label, left, right in COMPARISONS:
        comparisons[label] = {}
        for metric in ("repeat_hits", "new_hits", "ndcg", "repeat_dcg", "new_dcg"):
            comparisons[label][metric] = comparison_summary(records, users, left, right, metric)
        for metric in BOOTSTRAP_METRICS:
            bootstrap_input[f"{label}.{metric}"] = comparisons[label][metric]["differences"]
    bootstrap = bootstrap_shared(bootstrap_input)
    for label in comparisons:
        for metric in BOOTSTRAP_METRICS:
            comparisons[label][metric]["paired_bootstrap_95_ci"] = bootstrap[f"{label}.{metric}"]
    checks = list(construction_checks["checks"])
    checks.append(
        check_record(
            "official_reference_metrics",
            True,
            {
                "A": official["A"]["metrics"]["ndcg_at_10"],
                "B": official["B"]["metrics"]["ndcg_at_10"],
                "C": official["C"]["metrics"]["ndcg_at_10"],
                "tolerance": 1e-12,
            },
        )
    )
    checks.append(
        check_record(
            "c_reconciliation",
            True,
            {
                **c_counts,
                "total_hits": c_counts["repeat_hits"] + c_counts["new_hits"],
            },
        )
    )
    checks.append(
        check_record(
            "all_users_included",
            True,
            {"users": len(users), "valid": len(valid_users), "fallback": len(fallback_users)},
        )
    )
    checks.append(
        check_record(
            "fallback_is_logged_not_inferred",
            True,
            {
                "logged_fallback": len(fallback_users),
                "c_equals_a_total": len(c_equals_a),
                "logged_fallback_and_equal_A": len(c_equals_a & fallback_users),
                "valid_and_equal_A": len(c_equals_a & set(valid_users)),
            },
        )
    )
    additive = {}
    for metric in ("repeat_hits", "new_hits", "ndcg", "repeat_dcg", "new_dcg"):
        left = (
            comparisons["C_minus_B_matched"][metric]["mean_difference"]
            + comparisons["B_matched_minus_B"][metric]["mean_difference"]
        )
        right = comparisons["C_minus_B"][metric]["mean_difference"]
        additive[metric] = {
            "c_minus_matched_plus_matched_minus_b": left,
            "c_minus_b": right,
            "absolute_error": abs(left - right),
        }
        require(abs(left - right) <= 1e-15, f"{metric}: difference decomposition differs")
    checks.append(check_record("difference_decomposition", True, additive))
    for label in ("A", "B", "B_matched", "C"):
        our_mean = average([records[label][user]["ndcg"] for user in users])
        require(
            abs(our_mean - official[label]["metrics"]["ndcg_at_10"]) <= 1e-12,
            f"{label}: internal and official mean nDCG differ",
        )

    subset_metrics = {}
    for subset, subset_users in subsets.items():
        subset_metrics[subset] = {
            "users": len(subset_users),
            "methods": {
                method: method_summary(records[method], subset_users)
                for method in METHODS
            },
            "comparisons": {
                label: {
                    metric: {
                        key: value
                        for key, value in comparison_summary(records, subset_users, left, right, metric).items()
                        if key != "differences"
                    }
                    for metric in ("repeat_hits", "new_hits", "ndcg", "repeat_dcg", "new_dcg")
                }
                for label, left, right in COMPARISONS
            },
        }

    per_user_rows = []
    per_user_differences = []
    for user in users:
        for method in METHODS:
            value = records[method][user]
            per_user_rows.append(
                [
                    user,
                    fallback[user],
                    method,
                    value["relevant_count"],
                    value["repeat_slots"],
                    value["new_slots"],
                    value["repeat_hits"],
                    value["new_hits"],
                    value["ndcg"],
                    value["repeat_dcg"],
                    value["new_dcg"],
                    value["new_hit_rate"] if value["new_hit_rate"] is not None else "",
                ]
            )
        per_user_differences.append(
            [
                user,
                fallback[user],
                records["C"][user]["new_hits"] - records["B_matched"][user]["new_hits"],
                records["C"][user]["ndcg"] - records["B_matched"][user]["ndcg"],
                records["B_matched"][user]["new_hits"] - records["B"][user]["new_hits"],
                records["B_matched"][user]["ndcg"] - records["B"][user]["ndcg"],
            ]
        )

    write_csv(
        out / "per_user_metrics.csv",
        [
            "user_id",
            "fallback",
            "method",
            "relevant_count",
            "repeat_slots",
            "new_slots",
            "repeat_hits",
            "new_hits",
            "ndcg_at_10",
            "repeat_dcg_contribution",
            "new_dcg_contribution",
            "new_hit_rate",
        ],
        per_user_rows,
    )
    write_csv(
        out / "per_user_differences.csv",
        [
            "user_id",
            "fallback",
            "C_minus_B_matched_new_hits",
            "C_minus_B_matched_ndcg",
            "B_matched_minus_B_new_hits",
            "B_matched_minus_B_ndcg",
        ],
        per_user_differences,
    )

    metrics = {
        "status": "PASS",
        "protocol": {
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": protocol_sha,
            "cutoff": protocol["cutoff"],
            "end_exclusive": protocol["end_exclusive"],
            "horizon_days": protocol["horizon_days"],
            "users": len(users),
            "eligible_assets": len(assets),
            "nonempty_truth_users": sum(bool(truth.get(user)) for user in users),
        },
        "cohort": {
            "all": len(users),
            "valid": len(valid_users),
            "fallback": len(fallback_users),
            "c_equals_a_total": len(c_equals_a),
            "valid_and_equal_A": len(c_equals_a & set(valid_users)),
        },
        "inputs": freeze["inputs"],
        "construction": {
            "candidate_positions": USER_COUNT * CANDIDATE_COUNT,
            "b_reconstruction_positions_exact": USER_COUNT * TOP_K,
            "b_matched_class_matches": USER_COUNT * TOP_K,
            "c_repeat_slots": c_counts["repeat_slots"],
            "c_new_slots": c_counts["new_slots"],
            "c_repeat_hits": c_counts["repeat_hits"],
            "c_new_hits": c_counts["new_hits"],
        },
        "official_evaluator": {
            label: {
                "method": official[label]["method"],
                "predictions_sha256": official[label]["predictions_sha256"],
                "metrics": official[label]["metrics"],
                "command": official_commands[label],
            }
            for label in ("A", "B", "C", "B_matched")
        },
        "subsets": subset_metrics,
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "rng": "numpy PCG64",
            "quantiles": "linear",
            "confidence": 0.95,
            "shared_user_indices": True,
            "results": bootstrap,
        },
        "checks_summary": {
            "construction_checks": len(construction_checks["checks"]),
            "evaluation_checks": len(checks) - len(construction_checks["checks"]),
            "all_passed": True,
        },
        "excluded_rows": excluded_rows,
    }
    write_json(out / "metrics.json", metrics)

    all_summary = subset_metrics["all"]["methods"]
    primary = subset_metrics["all"]["comparisons"]["C_minus_B_matched"]
    primary_ci = bootstrap["C_minus_B_matched.new_hits"]
    primary_ndcg_ci = bootstrap["C_minus_B_matched.ndcg"]
    matched_b = subset_metrics["all"]["comparisons"]["B_matched_minus_B"]
    lines = [
        "# Matched-quota diagnostic: C versus B-matched",
        "",
        "Status: PASS. This is a retrospective, conditional diagnostic, not a causal estimate or a deployable policy.",
        "",
        f"- Protocol: {protocol['protocol_id']}; cutoff {protocol['cutoff']}; evaluation end {protocol['end_exclusive']}.",
        f"- Users: {len(users)} total; {len(valid_users)} logged valid and {len(fallback_users)} logged fallback.",
        f"- Candidate positions: {USER_COUNT * CANDIDATE_COUNT:,}; top-10 positions per method: {USER_COUNT * TOP_K:,}.",
        f"- B reconstruction: {USER_COUNT * TOP_K:,}/{USER_COUNT * TOP_K:,} saved positions matched; matched control class matches: {USER_COUNT * TOP_K:,}.",
        f"- C counts: {c_counts['repeat_slots']:,} repeat slots, {c_counts['new_slots']:,} new slots, {c_counts['repeat_hits']:,} repeat hits, {c_counts['new_hits']} new hits.",
        f"- Logged fallback is used directly: {len(fallback_users)} users; C equals A for {len(c_equals_a)} users, including {len(c_equals_a & set(valid_users))} valid users, so equality alone was not used to infer fallback.",
        "",
        "## Primary endpoint",
        "",
        "| Method | New slots | New hits | New hits per new slot | Repeat hits | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in ("C", "B_matched", "B", "A"):
        value = all_summary[method]
        rate = f"{value['new_hit_rate']:.12f}" if value["new_hit_rate"] is not None else "n/a"
        lines.append(
            f"| {method} | {value['new_slots']:,} | {value['new_hits']:,} | {rate} | "
            f"{value['repeat_hits']:,} | {value['ndcg_at_10']:.12f} |"
        )
    lines.extend(
        [
            "",
            f"- C minus B-matched mean new hits: {primary['new_hits']['mean_difference']:.12f} "
            f"(95% percentile CI {primary_ci['lower']:.12f} to {primary_ci['upper']:.12f}); "
            f"W/T/L {primary['new_hits']['wins']}/{primary['new_hits']['ties']}/{primary['new_hits']['losses']}.",
            f"- C minus B-matched mean nDCG@10: {primary['ndcg']['mean_difference']:.12f} "
            f"(95% percentile CI {primary_ndcg_ci['lower']:.12f} to {primary_ndcg_ci['upper']:.12f}); "
            f"W/T/L {primary['ndcg']['wins']}/{primary['ndcg']['ties']}/{primary['ndcg']['losses']}.",
            f"- B-matched minus B mean new hits: {matched_b['new_hits']['mean_difference']:.12f}; "
            f"mean nDCG@10: {matched_b['ndcg']['mean_difference']:.12f}.",
            "",
            "## DCG components",
            "",
            "Each contribution uses the same full eligible binary IDCG for that user; repeat plus new equals full nDCG@10.",
            "",
            "| Method | Repeat DCG | New DCG | Sum | Full nDCG@10 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in ("C", "B_matched", "B", "A"):
        value = all_summary[method]
        lines.append(
            f"| {method} | {value['repeat_dcg_contribution']:.12f} | {value['new_dcg_contribution']:.12f} | "
            f"{value['repeat_dcg_contribution'] + value['new_dcg_contribution']:.12f} | {value['ndcg_at_10']:.12f} |"
        )
    lines.extend(
        [
            "",
            "## Cohorts",
            "",
            "| Cohort | Users | C new hits/user | B-matched new hits/user | C minus B-matched | C nDCG@10 | B-matched nDCG@10 | B nDCG@10 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for subset in SUBSETS:
        values = subset_metrics[subset]
        comparison = values["comparisons"]["C_minus_B_matched"]["new_hits"]["mean_difference"]
        lines.append(
            f"| {subset} | {values['users']} | {values['methods']['C']['new_hits_per_user']:.12f} | "
            f"{values['methods']['B_matched']['new_hits_per_user']:.12f} | {comparison:.12f} | "
            f"{values['methods']['C']['ndcg_at_10']:.12f} | {values['methods']['B_matched']['ndcg_at_10']:.12f} | "
            f"{values['methods']['B']['ndcg_at_10']:.12f} |"
        )
    lines.extend(
        [
            "",
            "## Official evaluator",
            "",
            "| Method | nDCG@10 |",
            "|---|---:|",
        ]
    )
    for label in ("A", "B", "C", "B_matched"):
        lines.append(f"| {label} | {official[label]['metrics']['ndcg_at_10']:.16f} |")
    lines.extend(
        [
            "",
            "A, B, and C reproduce the frozen official scores within 1e-12. The B-matched row is the constructed diagnostic control.",
            "",
            "## Verification",
            "",
            f"- B full reconstruction matched the saved B top ten at all {USER_COUNT * TOP_K:,} positions.",
            f"- Matched control matched C's repeat/new class at all {USER_COUNT * TOP_K:,} positions, with 10 unique in-pool assets per user.",
            f"- C and B-matched have equal new-slot counts for all {USER_COUNT} users ({c_counts['new_slots']:,} total new slots).",
            f"- C reconciliation passed: {c_counts['repeat_hits']:,} repeat hits, {c_counts['new_hits']} new hits, {c_counts['repeat_slots']:,} repeat slots.",
            f"- Difference decomposition passed for new hits, nDCG@10, repeat hits, repeat DCG, and new DCG.",
            f"- Bootstrap: {BOOTSTRAP_REPLICATES:,} shared user resamples, NumPy PCG64 seed {BOOTSTRAP_SEED}, linear percentile intervals.",
            "",
            "## Caveats",
            "",
            "- The diagnostic conditions on C's exact per-rank repeat/new slot pattern; B-matched is not a random or deployable policy.",
            "- C includes 118 logged fallback users; fallback status is taken from responses.jsonl, never inferred from ranking equality.",
            "- Results are retrospective and conditional on the frozen candidate pool, saved C outputs, and official evaluation truth.",
            "- No causal claim is made about C or the model; the comparison isolates new-asset exposure under the recorded slot pattern.",
            "",
        ]
    )
    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")

    checks_payload = {
        "status": "PASS",
        "checks": checks,
        "failed": [],
    }
    require(all(check["passed"] for check in checks), "A recorded check failed")
    write_json(out / "checks.json", checks_payload)

    reproduction = [
        "python -B far-trans-llm/matched_quota/matched_quota.py run",
        f"  --canonical-zip {freeze['input_paths']['canonical_zip']}",
        f"  --ab-zip {freeze['input_paths']['ab_zip']}",
        f"  --c-zip {freeze['input_paths']['c_zip']}",
        f"  --official-package-zip {Path(args.official_package_zip).resolve()}",
        f"  --data-dir {Path(args.data_dir).resolve()}",
        f"  --output-dir {out}",
        "",
        f"Python: {platform.python_version()}",
        f"NumPy: {np.__version__}",
        f"Platform: {platform.platform()}",
    ]
    (out / "reproduction.txt").write_text("\n".join(reproduction) + "\n", encoding="utf-8")

    output_hashes = artifact_hashes(out, {"hashes.json", "run_manifest.json"})
    hashes = {
        "inputs": freeze["inputs"],
        "data": {name: sha256_file(Path(args.data_dir) / name) for name in protocol["source_sha256"]},
        "outputs": output_hashes,
        "excluded_working_tree": "work/official_package is extracted read-only evaluator code and is not hashed",
    }
    write_json(out / "hashes.json", hashes)
    manifest = {
        "status": "PASS",
        "started_at_utc": started,
        "finished_at_utc": utc_now(),
        "command": [sys.executable, "-B", *sys.argv],
        "cwd": str(Path.cwd()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "freeze_sha256": sha256_file(out / "design_freeze.json"),
        "hashes_sha256": sha256_file(out / "hashes.json"),
        "summary_sha256": sha256_file(out / "SUMMARY.md"),
        "metrics_sha256": sha256_file(out / "metrics.json"),
        "checks_sha256": sha256_file(out / "checks.json"),
        "official_evaluator": official_commands,
        "notes": [
            "Construction uses only frozen past-only candidate fields and saved rankings.",
            "Official truth is loaded only after design_freeze.json is verified.",
        ],
    }
    write_json(out / "run_manifest.json", manifest)
    return metrics


def run(args):
    construction = construct(args)
    metrics = evaluate(args)
    primary = metrics["subsets"]["all"]["comparisons"]["C_minus_B_matched"]["new_hits"]
    ndcg = metrics["subsets"]["all"]["comparisons"]["C_minus_B_matched"]["ndcg"]
    print(
        json.dumps(
            {
                "status": "PASS",
                "users": metrics["cohort"]["all"],
                "valid": metrics["cohort"]["valid"],
                "fallback": metrics["cohort"]["fallback"],
                "c_new_hits": metrics["construction"]["c_new_hits"],
                "c_repeat_hits": metrics["construction"]["c_repeat_hits"],
                "c_new_slots": metrics["construction"]["c_new_slots"],
                "c_repeat_slots": metrics["construction"]["c_repeat_slots"],
                "c_minus_b_matched_new_hits_mean": primary["mean_difference"],
                "c_minus_b_matched_new_hits_ci": primary["paired_bootstrap_95_ci"],
                "c_minus_b_matched_ndcg_mean": ndcg["mean_difference"],
                "c_minus_b_matched_ndcg_ci": ndcg["paired_bootstrap_95_ci"],
                "output_dir": str(construction["out"]),
            },
            indent=2,
        )
    )
    return metrics


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("construct", "evaluate", "run"):
        subparser = subparsers.add_parser(name)
        if name in {"construct", "run"}:
            subparser.add_argument("--canonical-zip", type=Path, required=True)
            subparser.add_argument("--ab-zip", type=Path, required=True)
            subparser.add_argument("--c-zip", type=Path, required=True)
        if name in {"construct", "evaluate", "run"}:
            subparser.add_argument("--official-package-zip", type=Path, required=True)
        if name in {"evaluate", "run"}:
            subparser.add_argument("--data-dir", type=Path, required=True)
        subparser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "construct":
        result = construct(args)
        print(json.dumps({"status": "FROZEN", "output_dir": str(result["out"])}, indent=2))
    elif args.command == "evaluate":
        evaluate(args)
        print(json.dumps({"status": "PASS", "output_dir": str(Path(args.output_dir).resolve())}, indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()

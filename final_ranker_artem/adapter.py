"""Export the frozen latest-buy candidates without constructing evaluation labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile

from ranker_artem import adapter as frozen, ranker


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ID = 'far-trans-gsb-fkn-final-433-v1'
PROTOCOL_SHA256 = '6bd2b7ef52c4e213f82537c73247e8d920ffcaa8430bff7153015ec23ea764a9'
USERS_SHA256 = 'eaf915bb84a1c9753164745544a62c3e555fbf45f992a9d002f6b4e84a8a000a'
CANDIDATES_SHA256 = 'dcb9b797568dc5415277376dc3e74f06802e3057ca5c921989f9227c6a9667f7'
SOURCE_SHA256 = {
    'transactions.csv': '358871fa1311a802799df86e56c3d633513566965b01412d058e0f8fbe6cd54b',
    'asset_information.csv': '33f9897b14087068fba53a0bc9e24a0031b096bd3ad3e977e534153f29b7a590',
    'customer_information.csv': 'c4ad52ebca90e32bf3df5eb64f362b7a3437b77d978b22627cc46927fe7064af',
    'close_prices.csv': '6ba1fe8390b31dfb3ab4e3e824910f9e8da4684cb6074cdb82eb6422a323656d',
}
FROZEN_SOURCE_SHA256 = {
    'ranker_artem/adapter.py': '322aa7853d23022edc534f170b082c26d95f8076230122682d3ba873b38377dd',
    'ranker_artem/ranker.py': 'e922a3e81d923c7a316fd34b57b8849173250e0c4ae8a18745488140d6d0d936',
    'starter/starter.py': 'c19b21adeb824737d09835fb5b8818e2d310fee83e5af909eaf8897ea1705b24',
}
BASE_C_COMMIT = 'd8f25b5df1680de53f61dc0e06e7b9cf2b00e990'
STARTING_CHECKPOINT = '3398cd182e5b78a8272fc614ae76a1a3179f5b1c'
CUTOFF = '2021-09-01'
USER_COUNT, ASSET_COUNT, CANDIDATE_COUNT = 433, 785, 50
CANDIDATE_POLICY = frozen.CANDIDATE_POLICY
TIE_BREAKING = {
    'recency': 'latest historical Buy calendar date descending, original ISIN ascending',
    'fill': 'global distinct historical buyers descending, original ISIN ascending; skip selected IDs',
}
HANDOFF_FILES = ('canonical_candidates.csv', 'canonical_candidates.jsonl',
                 'candidate_manifest.json', 'protocol.json', 'users.txt', 'README.md')
IMPLEMENTATION_FILES = ('final_ranker_artem/__init__.py', 'final_ranker_artem/adapter.py',
                        'final_ranker_artem/validate.py', 'final_ranker_artem/test_final.py',
                        'final_ranker_artem/README.md', *FROZEN_SOURCE_SHA256)
require = frozen.require
canonical_hash = frozen.canonical_hash


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def parse_users(value, expected_count=None):
    """Remove line delimiters only; reject rather than normalize identifiers."""
    users = value.decode('utf-8').splitlines()
    require(bool(users) and all(uid and uid == uid.strip() for uid in users),
            'User IDs must be nonempty original strings without surrounding whitespace')
    require(len(users) == len(set(users)), 'Duplicate user IDs')
    require(expected_count is None or len(users) == expected_count, 'Official user count mismatch')
    return tuple(users)


def verify_protocol(protocol_bytes, users_bytes):
    require(sha256_bytes(protocol_bytes) == PROTOCOL_SHA256, 'Official protocol SHA-256 mismatch')
    require(sha256_bytes(users_bytes) == USERS_SHA256, 'Official users SHA-256 mismatch')
    protocol = json.loads(protocol_bytes)
    expected = {'protocol_id': PROTOCOL_ID, 'cutoff': CUTOFF,
                'end_exclusive': '2021-10-31', 'horizon_days': 60,
                'users_file': 'users.txt', 'users_sha256': USERS_SHA256,
                'users': USER_COUNT, 'eligible_assets': ASSET_COUNT,
                'cohort': 'warm', 'repeat_allowed': True, 'k': 10}
    for key, value in expected.items():
        require(type(protocol.get(key)) is type(value) and protocol[key] == value,
                f'Official protocol setting mismatch: {key}')
    require(protocol['source_sha256'] == SOURCE_SHA256, 'Official source-hash declarations mismatch')
    return protocol, parse_users(users_bytes, USER_COUNT)


def verify_sources(data_dir):
    actual = {name: frozen.sha256_file(Path(data_dir) / name) for name in SOURCE_SHA256}
    for name, digest in actual.items():
        require(digest == SOURCE_SHA256[name], f'Source SHA-256 mismatch: {name}')
    return actual


@dataclass
class PastData:
    """Historical data only: there is deliberately no truth/evaluation field."""
    users: tuple[str, ...]
    cutoff: str
    assets: dict
    history: dict
    events: dict
    popularity: dict
    inputs: dict[str, frozen.RankerInput]
    historical_exclusions: dict


def load_past(data_dir, users, cutoff=CUTOFF):
    """Pure data policy shared by production and isolated synthetic fixture tests.

    The public official entry point below first pins every source hash. Future
    transaction rows are discarded using their date before IDs or Buy facts are
    interpreted. Deduplication is exact full-row, never transaction-ID based.
    """
    data_dir, users = Path(data_dir), tuple(users)
    require(bool(users) and len(users) == len(set(users)), 'Require unique ordered users')
    assets = frozen.starter.latest_before(data_dir / 'asset_information.csv', 'ISIN', cutoff)
    profiles = frozen.starter.latest_before(data_dir / 'customer_information.csv', 'customerID', cutoff)
    require(all(uid in profiles for uid in users), 'User missing from as-of customer metadata')
    priced = {row['ISIN'] for row in frozen.starter.rows(data_dir / 'close_prices.csv')
              if row['timestamp'][:10] < cutoff and float(row['closePrice']) > 0}
    assets = {isin: row for isin, row in assets.items() if isin in priced}
    history, events, seen, excluded = defaultdict(Counter), defaultdict(list), set(), Counter()
    for row in frozen.starter.rows(data_dir / 'transactions.csv'):
        timestamp = row['timestamp'][:10]
        if timestamp >= cutoff:
            continue
        key = tuple(sorted(row.items()))
        if key in seen:
            excluded['exact_duplicate_rows'] += 1
            continue
        seen.add(key)
        if int(row['transactionID']) < 0:
            excluded['negative_transaction_id_rows'] += 1
            continue
        if row['transactionType'] == 'Buy' and row['ISIN'] in assets:
            uid, isin = row['customerID'], row['ISIN']
            history[uid][isin] += 1
            events[uid].append((timestamp, isin, 'Buy'))
    popularity = frozen.starter.popularity_scores(history, assets)
    contexts = {uid: {'cutoff': cutoff, 'eligible_asset_ids': sorted(assets)} for uid in users}
    inputs = frozen.build_inputs(contexts, assets, history, popularity, events, cutoff=cutoff)
    return PastData(users, cutoff, assets, history, events, popularity, inputs, dict(excluded))


def load_official(data_dir, official_package):
    """Fail-closed official preparation; never call a truth loader or scorer."""
    from .validate import validate_inputs

    package = Path(official_package)
    protocol_bytes, users_bytes = (package / 'protocol.json').read_bytes(), (package / 'users.txt').read_bytes()
    protocol, users = verify_protocol(protocol_bytes, users_bytes)
    verify_sources(data_dir)
    for name, expected in FROZEN_SOURCE_SHA256.items():
        require(frozen.sha256_file(ROOT / name) == expected, f'Frozen C source changed: {name}')
    past = load_past(data_dir, users)
    require(len(past.assets) == ASSET_COUNT, 'Official eligible asset count mismatch')
    require(all(past.history.get(uid) for uid in users), 'Official user has no eligible past Buy')
    spec = importlib.util.spec_from_file_location('gsb_official_parity_starter', package / 'far_trans_starter/starter.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    # Independently scan with the supplied starter, but never invoke load_data.
    reference_events = official.scan_recent_events(Path(data_dir), CUTOFF, past.assets)
    reference_history = defaultdict(Counter)
    for uid, values in reference_events.items():
        for _timestamp, isin, kind in values:
            if kind == 'Buy':
                reference_history[uid][isin] += 1
    require(reference_history == past.history, 'Official starter historical Buy policy mismatch')
    reference_pop = official.popularity_scores(reference_history, past.assets)
    contexts = {uid: {'eligible_asset_ids': sorted(past.assets)} for uid in users}
    reference50 = official.recency_rankings(contexts, reference_pop, reference_events, k=50)
    reference10 = official.recency_rankings(contexts, reference_pop, reference_events, k=10)
    checks = validate_inputs(past, reference50=reference50, reference10=reference10, official=True)
    verify_sources(data_dir)
    return past, protocol, protocol_bytes, users_bytes, checks


def feature_hash(users, inputs):
    return canonical_hash([[uid, inputs[uid].cutoff,
                            [candidate_dict(rank, candidate) for rank, candidate in enumerate(inputs[uid].candidates, 1)]]
                           for uid in users])


def candidate_dict(rank, candidate):
    return {'candidate_rank': rank, 'ISIN': candidate.isin, 'as_of_name': candidate.name,
            'metadata_timestamp': candidate.metadata_timestamp,
            'personal_historical_buy_count': candidate.personal_buy_count,
            'last_historical_buy_date': candidate.last_buy_date,
            'global_historical_distinct_buyers': candidate.global_distinct_buyers}


def candidate_records(past):
    return [{'user_id': uid, 'cutoff': past.cutoff,
             'candidate_ids': list(past.inputs[uid].candidate_ids),
             'candidates': [candidate_dict(rank, candidate)
                            for rank, candidate in enumerate(past.inputs[uid].candidates, 1)]}
            for uid in past.users]


def write_candidate_files(output_dir, past):
    """Serialization only; synthetic tests use their own temporary directories."""
    import csv

    output_dir = Path(output_dir)
    with (output_dir / 'canonical_candidates.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['user_id', 'candidate_rank', 'ISIN'])
        writer.writerows((uid, rank, isin) for uid in past.users
                         for rank, isin in enumerate(past.inputs[uid].candidate_ids, 1))
    with (output_dir / 'canonical_candidates.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for record in candidate_records(past):
            stream.write(json.dumps(record, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')


def implementation_provenance():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args])

    commit = git('rev-parse', 'HEAD').decode().strip()
    git('merge-base', '--is-ancestor', STARTING_CHECKPOINT, commit)
    hashes = {}
    for name in IMPLEMENTATION_FILES:
        path = ROOT / name
        digest = frozen.sha256_file(path)
        require(sha256_bytes(git('show', f'{commit}:{name}')) == digest,
                f'Export requires committed, unchanged implementation: {name}')
        hashes[name] = digest
    return {'implementation_commit': commit, 'starting_checkpoint': STARTING_CHECKPOINT,
            'frozen_c_commit': BASE_C_COMMIT, 'source_sha256': hashes,
            'git_status_porcelain': git('status', '--porcelain').decode().splitlines()}


def export_official(data_dir, official_package, output_dir, invocation, zip_path=None):
    from .validate import validate_artifacts, verify_zip

    output_dir = Path(output_dir).resolve()
    require(not output_dir.is_relative_to(ROOT), 'Official handoff must be outside the repository')
    require(output_dir.parent.is_dir() and not output_dir.exists(), 'Choose a fresh handoff under an existing parent')
    if zip_path is not None:
        zip_path = Path(zip_path).resolve()
        require(not zip_path.is_relative_to(ROOT) and not zip_path.is_relative_to(output_dir),
                'ZIP must be outside repository and handoff directory')
        require(zip_path.parent.is_dir() and not zip_path.exists(), 'Choose a fresh ZIP under an existing parent')
    provenance = implementation_provenance()
    past, protocol, protocol_bytes, users_bytes, checks = load_official(data_dir, official_package)
    # A concurrent source edit must not acquire the committed provenance above.
    require(implementation_provenance() == provenance, 'Implementation changed during preparation')
    output_dir.mkdir()
    write_candidate_files(output_dir, past)
    (output_dir / 'protocol.json').write_bytes(protocol_bytes)
    (output_dir / 'users.txt').write_bytes(users_bytes)
    (output_dir / 'README.md').write_bytes((ROOT / 'final_ranker_artem/README.md').read_bytes())
    manifest = {
        'schema_version': 1, 'artifact_kind': 'OFFICIAL PAST-ONLY CANDIDATES',
        'author': 'Artem Bondarenko', 'protocol_id': PROTOCOL_ID,
        'protocol_sha256': PROTOCOL_SHA256, 'users_sha256': USERS_SHA256,
        'source_sha256': dict(SOURCE_SHA256), 'cutoff': CUTOFF,
        'horizon_days': protocol['horizon_days'], 'end_exclusive': protocol['end_exclusive'],
        'repeat_allowed': True, 'candidate_policy': CANDIDATE_POLICY, 'tie_breaking': TIE_BREAKING,
        'history_policy': 'all retained eligible Buy events strictly before cutoff; no selection-window restriction',
        'duplicate_policy': 'exact full transaction rows only', 'negative_transaction_ids': 'excluded',
        'user_count': len(past.users), 'eligible_asset_count': len(past.assets),
        'eligible_asset_ids': sorted(past.assets),
        'eligible_asset_ids_sha256': canonical_hash(sorted(past.assets)),
        'candidate_count_per_user': CANDIDATE_COUNT, 'total_candidate_positions': len(past.users) * CANDIDATE_COUNT,
        'ordered_candidate_sha256': frozen.candidate_list_hash(past.users, past.inputs),
        'candidate_hash_serialization': 'UTF-8 compact JSON [[user_id,[ordered ISINs]],...] in users.txt order; ensure_ascii=False; sorted keys',
        'historical_input_sha256': feature_hash(past.users, past.inputs),
        'historical_exclusions': past.historical_exclusions,
        'historical_exclusions_scope': 'strictly pre-cutoff rows only; not evaluator-wide exclusion counts',
        'provenance': provenance,
        'official_starter_sha256': frozen.sha256_file(Path(official_package) / 'far_trans_starter/starter.py'),
        'invocation_command': invocation,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'validation': dict(checks, csv_jsonl_round_trip=True),
        'artifact_sha256': {name: frozen.sha256_file(output_dir / name)
                            for name in HANDOFF_FILES if name != 'candidate_manifest.json'},
    }
    (output_dir / 'candidate_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    result = validate_artifacts(output_dir, expected=past)
    if zip_path is not None:
        with zipfile.ZipFile(zip_path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for name in HANDOFF_FILES:
                archive.write(output_dir / name, arcname=name)
        result['zip'] = verify_zip(zip_path, expected=past)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'export'))
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--official-package', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--zip-path', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'check':
        if args.output_dir is not None or args.zip_path is not None:
            parser.error('check writes no files; do not provide output paths')
        result = load_official(args.data_dir, args.official_package)[-1]
    else:
        if args.output_dir is None:
            parser.error('export requires --output-dir')
        invocation = shlex.join([sys.executable, '-B', '-m', 'final_ranker_artem.adapter',
                                 *(sys.argv[1:] if argv is None else argv)])
        result = export_official(args.data_dir, args.official_package, args.output_dir, invocation, args.zip_path)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()

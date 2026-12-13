"""Label-free structural, ordered-content and handoff integrity validation."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import zipfile

from ranker_artem import adapter as frozen, ranker
from . import adapter


def validate_inputs(past, *, reference50=None, reference10=None, official=False):
    require = adapter.require
    users, inputs = past.users, past.inputs
    require(len(users) == len(set(users)) and tuple(inputs) == users, 'Input user order/uniqueness mismatch')
    require(all(row['timestamp'][:10] < past.cutoff for row in past.assets.values()), 'Future asset metadata')
    require(all(timestamp < past.cutoff and isin in past.assets and kind == 'Buy'
                for values in past.events.values() for timestamp, isin, kind in values), 'Nonhistorical Buy event')
    for uid in users:
        item = inputs[uid]
        require(item.cutoff == past.cutoff, 'Input cutoff mismatch')
        require(len(item.candidate_ids) == len(set(item.candidate_ids)) == 50, 'Require 50 distinct candidates')
        require(set(item.candidate_ids) <= set(past.assets), 'Ineligible candidate')
        latest = {}
        for timestamp, isin, _kind in past.events.get(uid, ()):
            latest[isin] = max(timestamp, latest.get(isin, timestamp))
        for candidate in item.candidates:
            require(candidate.metadata_timestamp[:10] < past.cutoff, 'Future candidate metadata')
            require(candidate.last_buy_date is None or candidate.last_buy_date < past.cutoff, 'Future candidate Buy')
            require(candidate.personal_buy_count == past.history.get(uid, {}).get(candidate.isin, 0), 'Buy count mismatch')
            require(candidate.last_buy_date == latest.get(candidate.isin), 'Latest Buy date mismatch')
            require(candidate.global_distinct_buyers == past.popularity[candidate.isin], 'Popularity mismatch')
        require(list(item.candidate_ids) == list(ranker.frequency_recency_scores(item))
                == [row['ISIN'] for row in ranker.prompt_payload(item)['candidate_assets']], 'A/B/C candidate order mismatch')
        require(ranker.control_a(item) == list(item.candidate_ids[:10]), 'Fallback ordering mismatch')
        if reference50 is not None:
            require(list(item.candidate_ids) == reference50[uid]['latest_buy'], 'Official starter candidate order mismatch')
        if reference10 is not None:
            require(ranker.control_a(item) == reference10[uid]['latest_buy'], 'Official starter fallback mismatch')
    digest = frozen.candidate_list_hash(users, inputs)
    if official:
        require(len(users) == adapter.USER_COUNT and len(past.assets) == adapter.ASSET_COUNT,
                'Official user/eligible asset count mismatch')
        require(reference50 is not None and reference10 is not None, 'Official starter parity is required')
        require(digest == adapter.CANDIDATES_SHA256, 'Stage 1 candidate hash mismatch; stop and investigate')
    return {'users': len(users), 'unique_users': len(set(users)), 'eligible_assets': len(past.assets),
            'candidate_count_per_user': 50, 'total_candidate_positions': len(users) * 50,
            'ordered_candidate_sha256': digest, 'all_candidates_distinct_and_eligible': True,
            'all_metadata_and_personal_history_pre_cutoff': True, 'all_retained_events_pre_cutoff': True,
            'official_starter_order_parity_users': len(users) if reference50 is not None else None,
            'official_latest_buy_top10_parity_users': len(users) if reference10 is not None else None,
            'identical_abc_candidate_order_users': len(users),
            'evaluation_truth_loaded': False, 'official_scoring_performed': False,
            'model_imports_downloads_or_inference': False}


def decode_candidate_files(csv_bytes, jsonl_bytes, users, eligible, cutoff):
    """Validate both formats and recover frozen inputs, preserving every string."""
    require = adapter.require
    records = [json.loads(line) for line in jsonl_bytes.decode('utf-8').splitlines()]
    require([row['user_id'] for row in records] == list(users), 'JSONL user order/coverage mismatch')
    require(len(users) == len(set(users)), 'Duplicate user IDs')
    inputs, expected_csv = {}, []
    fields = {'candidate_rank', 'ISIN', 'as_of_name', 'metadata_timestamp',
              'personal_historical_buy_count', 'last_historical_buy_date', 'global_historical_distinct_buyers'}
    for record in records:
        require(set(record) == {'user_id', 'cutoff', 'candidate_ids', 'candidates'}, 'Unexpected candidate record fields')
        uid = record['user_id']
        require(record['cutoff'] == cutoff, 'Serialized cutoff mismatch')
        require(type(record['candidates']) is list and len(record['candidates']) == 50, 'Require 50 candidate records')
        candidates = []
        for rank, row in enumerate(record['candidates'], 1):
            require(set(row) == fields, 'Unexpected candidate feature fields')
            require(type(row['candidate_rank']) is int and row['candidate_rank'] == rank, 'Candidate rank/order mismatch')
            require(type(row['ISIN']) is str and row['ISIN'] in eligible, 'Ineligible serialized candidate')
            candidates.append(frozen.Candidate(
                row['ISIN'], row['as_of_name'], row['metadata_timestamp'], row['personal_historical_buy_count'],
                row['last_historical_buy_date'], row['global_historical_distinct_buyers']))
            expected_csv.append({'user_id': uid, 'candidate_rank': str(rank), 'ISIN': row['ISIN']})
        item = frozen.RankerInput(cutoff, tuple(candidates))
        require(record['candidate_ids'] == list(item.candidate_ids), 'Ordered IDs/feature order mismatch')
        inputs[uid] = item
    reader = csv.DictReader(io.StringIO(csv_bytes.decode('utf-8'), newline=''))
    require(reader.fieldnames == ['user_id', 'candidate_rank', 'ISIN'], 'Candidate CSV header mismatch')
    require(list(reader) == expected_csv, 'CSV/JSONL round-trip/order mismatch')
    return inputs


def validate_artifact_bytes(files, expected=None):
    require = adapter.require
    require(set(files) == set(adapter.HANDOFF_FILES), 'Unexpected/missing handoff files')
    protocol, users = adapter.verify_protocol(files['protocol.json'], files['users.txt'])
    manifest = json.loads(files['candidate_manifest.json'])
    require(type(manifest['schema_version']) is int and manifest['schema_version'] == 1, 'Manifest schema mismatch')
    identity = {'artifact_kind': 'OFFICIAL PAST-ONLY CANDIDATES', 'protocol_id': adapter.PROTOCOL_ID,
                'protocol_sha256': adapter.PROTOCOL_SHA256, 'users_sha256': adapter.USERS_SHA256,
                'source_sha256': adapter.SOURCE_SHA256, 'cutoff': adapter.CUTOFF,
                'horizon_days': protocol['horizon_days'], 'end_exclusive': protocol['end_exclusive'],
                'repeat_allowed': True, 'candidate_policy': adapter.CANDIDATE_POLICY,
                'tie_breaking': adapter.TIE_BREAKING, 'user_count': 433, 'eligible_asset_count': 785,
                'candidate_count_per_user': 50, 'total_candidate_positions': 21650,
                'ordered_candidate_sha256': adapter.CANDIDATES_SHA256}
    for key, value in identity.items():
        require(type(manifest.get(key)) is type(value) and manifest[key] == value, f'Manifest identity mismatch: {key}')
    eligible = manifest['eligible_asset_ids']
    require(type(eligible) is list and all(type(i) is str and i for i in eligible)
            and eligible == sorted(set(eligible)) and len(eligible) == 785, 'Eligible universe mismatch')
    require(adapter.canonical_hash(eligible) == manifest['eligible_asset_ids_sha256'], 'Eligible universe hash mismatch')
    required_hashes = set(adapter.HANDOFF_FILES) - {'candidate_manifest.json'}
    require(set(manifest['artifact_sha256']) == required_hashes, 'Manifest file-hash coverage mismatch')
    for name in required_hashes:
        require(adapter.sha256_bytes(files[name]) == manifest['artifact_sha256'][name], f'Artifact SHA-256 mismatch: {name}')
    inputs = decode_candidate_files(files['canonical_candidates.csv'], files['canonical_candidates.jsonl'],
                                    users, set(eligible), adapter.CUTOFF)
    require(frozen.candidate_list_hash(users, inputs) == adapter.CANDIDATES_SHA256,
            'Stage 1 candidate hash mismatch; stop and investigate')
    require(adapter.feature_hash(users, inputs) == manifest['historical_input_sha256'], 'Historical input hash mismatch')
    require(manifest['provenance']['starting_checkpoint'] == adapter.STARTING_CHECKPOINT
            and manifest['provenance']['frozen_c_commit'] == adapter.BASE_C_COMMIT, 'Source checkpoint mismatch')
    source_hashes = manifest['provenance']['source_sha256']
    require(set(source_hashes) == set(adapter.IMPLEMENTATION_FILES), 'Implementation source-hash coverage mismatch')
    for name, digest in source_hashes.items():
        require(type(digest) is str and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
                f'Invalid source SHA-256: {name}')
    for name, digest in adapter.FROZEN_SOURCE_SHA256.items():
        require(source_hashes[name] == digest, f'Frozen C source hash mismatch: {name}')
    commit = manifest['provenance']['implementation_commit']
    require(type(commit) is str and len(commit) == 40 and all(c in '0123456789abcdef' for c in commit), 'Invalid implementation commit')
    require(bool(manifest['invocation_command']), 'Missing invocation command')
    created = datetime.fromisoformat(manifest['created_at_utc'])
    require(created.utcoffset() is not None and created.utcoffset().total_seconds() == 0, 'Creation time must be UTC')
    checks = manifest['validation']
    for key, value in (('users', 433), ('unique_users', 433), ('eligible_assets', 785),
                       ('candidate_count_per_user', 50), ('total_candidate_positions', 21650),
                       ('ordered_candidate_sha256', adapter.CANDIDATES_SHA256)):
        require(type(checks[key]) is type(value) and checks[key] == value, f'Acceptance count/hash mismatch: {key}')
    for key in ('official_starter_order_parity_users', 'official_latest_buy_top10_parity_users',
                'identical_abc_candidate_order_users'):
        require(checks[key] == 433, f'Missing acceptance check: {key}')
    for key in ('all_candidates_distinct_and_eligible', 'all_metadata_and_personal_history_pre_cutoff',
                'all_retained_events_pre_cutoff', 'csv_jsonl_round_trip'):
        require(checks[key] is True, f'Failed acceptance check: {key}')
    for key in ('evaluation_truth_loaded', 'official_scoring_performed', 'model_imports_downloads_or_inference'):
        require(checks[key] is False, f'Forbidden operation declared: {key}')
    if expected is not None:
        require(tuple(users) == expected.users and sorted(expected.assets) == eligible, 'Rebuilt cohort/universe mismatch')
        require(inputs == expected.inputs, 'Rebuilt historical candidate inputs mismatch')
        require(manifest['historical_exclusions'] == expected.historical_exclusions, 'Historical exclusion counts mismatch')
    return {'verified': True, 'users': len(users), 'eligible_assets': len(eligible),
            'candidate_positions': len(users) * 50, 'csv_jsonl_round_trip': True,
            'protocol_sha256': adapter.PROTOCOL_SHA256, 'users_sha256': adapter.USERS_SHA256,
            'ordered_candidate_sha256': adapter.CANDIDATES_SHA256,
            'historical_input_sha256': manifest['historical_input_sha256'],
            'implementation_commit': commit, 'source_data_rebuilt_and_matched': expected is not None,
            'manifest_sha256': adapter.sha256_bytes(files['candidate_manifest.json']),
            'artifact_sha256': manifest['artifact_sha256']}


def validate_artifacts(directory, expected=None):
    directory = Path(directory)
    adapter.require({path.name for path in directory.iterdir()} == set(adapter.HANDOFF_FILES),
                    'Unexpected/missing handoff directory entries')
    return validate_artifact_bytes({name: (directory / name).read_bytes() for name in adapter.HANDOFF_FILES}, expected)


def verify_zip(path, expected=None):
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        adapter.require(len(names) == len(set(names)) and set(names) == set(adapter.HANDOFF_FILES), 'ZIP member mismatch')
        adapter.require(archive.testzip() is None, 'ZIP CRC failure')
        result = validate_artifact_bytes({name: archive.read(name) for name in names}, expected)
    return dict(result, zip_path=str(path.resolve()), zip_bytes=path.stat().st_size,
                zip_sha256=frozen.sha256_file(path), zip_crc_valid=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--artifact-dir', type=Path)
    group.add_argument('--zip-path', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--official-package', type=Path)
    args = parser.parse_args(argv)
    if (args.data_dir is None) != (args.official_package is None):
        parser.error('Supply both --data-dir and --official-package for source-data reconstruction')
    expected = None
    if args.data_dir is not None:
        expected = adapter.load_official(args.data_dir, args.official_package)[0]
    result = (verify_zip(args.zip_path, expected) if args.zip_path else validate_artifacts(args.artifact_dir, expected))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()

"""Archived C inputs are authoritative; June development truth is evaluation-only."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import zipfile

from ranker_artem import adapter as frozen, ranker
from final_ranker_artem import runtime as shared


ARCHIVE_SHA256 = '24a41835a3c6060a4f3426cd7fe8938a51573ce894da1bc183cb098cb931e2a7'
PROTOCOL_HASH = '50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417'
CANDIDATE_HASH = 'c22fca226152cc70db201d95b7c9d34c510f15de6b7d635cb6e6b7c003bc19d7'
TRUTH_HASH = '1a02633a5fc3c238c44291cb3dd17d206fe5b291600807a78837ac5f8e2986de'
C_SCORE = 0.0316762866212134
CUTOFF, END = '2021-06-01', '2021-07-01'
INPUT_FILES = ('canonical_candidates.jsonl', 'prompts.jsonl', 'protocol.json', 'reference_manifest.json')
require = frozen.require


def sha(value):
    import hashlib
    return hashlib.sha256(value).hexdigest()


def from_files(files):
    require(set(files) == set(INPUT_FILES), 'Unexpected/missing Dev100 inputs')
    reference = json.loads(files['reference_manifest.json'])
    require(reference['archive_sha256'] == ARCHIVE_SHA256, 'Wrong archived C identity')
    for name in INPUT_FILES[:-1]:
        require(sha(files[name]) == reference['input_sha256'][name], f'Archived input hash mismatch: {name}')
    protocol = json.loads(files['protocol.json'])
    unhashed = dict(protocol)
    digest = unhashed.pop('protocol_hash')
    require(digest == PROTOCOL_HASH and sha(json.dumps(unhashed, sort_keys=True).encode()) == digest,
            'Wrong development protocol')
    require(protocol['cutoff'] == CUTOFF and protocol['end_exclusive'] == END
            and len(protocol['users']) == 100 and len(protocol['eligible_assets']) == 767
            and protocol['exclude_seen'] is False, 'Require the frozen June Dev100 protocol')
    users = tuple(protocol['users'])
    require(len(set(users)) == 100, 'Duplicate development user')
    candidates = [json.loads(line) for line in files['canonical_candidates.jsonl'].splitlines()]
    requests = [json.loads(line) for line in files['prompts.jsonl'].splitlines()]
    require([r['user_id'] for r in candidates] == [r['user_id'] for r in requests] == list(users), 'Archived user order mismatch')
    inputs, prompts = {}, {}
    for uid, record, request in zip(users, candidates, requests):
        item = frozen.RankerInput(CUTOFF, tuple(frozen.Candidate(**c) for c in record['candidates']))
        require(record['candidate_ids'] == list(item.candidate_ids)
                and set(item.candidate_ids) <= set(protocol['eligible_assets']), 'Archived candidate mismatch')
        require(ranker.build_prompt(item) == request['prompt']
                and frozen.canonical_hash(request['prompt']) == request['prompt_sha256'], 'Golden unrendered prompt mismatch')
        inputs[uid], prompts[uid] = item, request['prompt']
    require(frozen.candidate_list_hash(users, inputs) == CANDIDATE_HASH, 'Frozen development candidate hash mismatch')
    data = shared.Inputs(users, inputs, tuple(protocol['eligible_assets']), 'DEV E',
                         {'protocol_hash': PROTOCOL_HASH, 'ordered_candidate_sha256': CANDIDATE_HASH,
                          'archive_sha256': ARCHIVE_SHA256, 'input_sha256': reference['input_sha256']})
    return data, prompts, protocol, reference


def load_inputs(directory):
    directory = Path(directory)
    return from_files({name: (directory / name).read_bytes() for name in INPUT_FILES})


def archived_inputs(path):
    require(frozen.sha256_file(path) == ARCHIVE_SHA256, 'Completed C archive SHA-256 mismatch')
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, 'C archive CRC failure')
        state = json.loads(archive.read('qwen_run/experiment_manifest.json'))
        require(state['status'] == 'COMPLETE'
                and state['experiment_sha256'] == frozen.canonical_hash(state['experiment']), 'Invalid completed C state')
        files = {name: archive.read('qwen_run/' + name) for name in INPUT_FILES[:-1]}
        for name, value in files.items():
            require(sha(value) == state['prepared_artifact_sha256'][name], f'C prepared artifact mismatch: {name}')
        raw_records = archive.read('qwen_run/responses.jsonl')
        require(sha(raw_records) == state['output_sha256']['responses.jsonl'], 'C response artifact mismatch')
        records = [json.loads(line) for line in raw_records.splitlines()]
        reference = {'archive_sha256': ARCHIVE_SHA256, 'experiment_sha256': state['experiment_sha256'],
                     'input_sha256': {name: sha(value) for name, value in files.items()},
                     'backend_metadata': state['backend_metadata'], 'metrics': state['metrics'][ranker.METHOD_C],
                     'valid_outputs': 83, 'fallbacks': 17, 'inference_errors': 0,
                     'actual_model_calls': state['actual_model_calls']}
        require(reference['metrics']['ndcg_at_10'] == C_SCORE and state['fallback_count'] == 17
                and state['inference_error_count'] == 0 and state['actual_model_calls'] == 100, 'C reference counts/score mismatch')
        files['reference_manifest.json'] = (json.dumps(reference, ensure_ascii=False, indent=2) + '\n').encode()
        data, prompts, protocol, _ = from_files(files)
        require([r['request']['user_id'] for r in records] == list(data.users), 'C response order mismatch')
        rankings = {}
        for uid, record in zip(data.users, records):
            cached = json.loads(archive.read('qwen_run/responses/' + frozen.canonical_hash(uid) + '.json'))
            require(cached['record'] == record and cached['record_sha256'] == frozen.canonical_hash(record), 'C response cache checksum mismatch')
            expected = ranker.response_or_fallback(data.inputs[uid], record['raw_response'], inference_error=record['inference_error'])
            require(all(record[k] == v for k, v in expected.items()), 'C served ranking/fallback mismatch')
            require(record['request']['prompt'] == prompts[uid], 'C response prompt mismatch')
            rankings[uid] = record['ranking']
        saved = list(csv.DictReader(io.StringIO(archive.read('qwen_run/per_user.csv').decode())))
    return files, rankings, saved, reference


def development_truth(data_dir, users, protocol):
    """Interpret labels only in [June 1, July 1); never official September labels."""
    require(protocol['cutoff'] == CUTOFF and protocol['end_exclusive'] == END, 'Development window must remain June only')
    data_dir = Path(data_dir)
    for name, expected in protocol['source_sha256'].items():
        require(frozen.sha256_file(data_dir / name) == expected, f'Development source hash mismatch: {name}')
    truth, seen = {u: set() for u in users}, set()
    eligible = set(protocol['eligible_assets'])
    for row in frozen.starter.rows(data_dir / 'transactions.csv'):
        timestamp = row['timestamp'][:10]
        if not CUTOFF <= timestamp < END:
            continue
        key = tuple(sorted(row.items()))
        if key in seen:
            continue
        seen.add(key)
        if (int(row['transactionID']) >= 0 and row['transactionType'] == 'Buy'
                and row['customerID'] in truth and row['ISIN'] in eligible):
            truth[row['customerID']].add(row['ISIN'])
    require(frozen.canonical_hash([[u, sorted(truth[u])] for u in users]) == TRUTH_HASH, 'Frozen development truth hash mismatch')
    return truth


def reference_evaluation(data, protocol, truth, rankings, saved_rows, reference):
    rows = [{'user_id': u, 'method': ranker.METHOD_C, 'relevant_count': len(truth[u]),
             'ndcg_at_10': frozen.starter.ndcg10(rankings[u], truth[u])} for u in data.users]
    metrics = frozen.starter.aggregate(rows)
    require(metrics == reference['metrics'], 'Exact C aggregate score mismatch')
    saved = {r['user_id']: r for r in saved_rows if r['method'] == ranker.METHOD_C}
    require(set(saved) == set(data.users), 'C saved score coverage mismatch')
    for row in rows:
        require(float(saved[row['user_id']]['ndcg_at_10']) == row['ndcg_at_10']
                and int(saved[row['user_id']]['relevant_count']) == row['relevant_count'], 'Exact C per-user score mismatch')
    return {'scope': 'JUNE DEV100 EVALUATION ONLY; NEVER MODEL INPUT', 'protocol_hash': PROTOCOL_HASH,
            'truth_sha256': TRUTH_HASH, 'users': list(data.users), 'eligible_assets': protocol['eligible_assets'],
            'truth': {u: sorted(truth[u]) for u in data.users}, 'c_rankings': rankings,
            'c_per_user': rows, 'c_metrics': metrics}

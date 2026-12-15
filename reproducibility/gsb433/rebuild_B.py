"""Rebuild GSB433 method B from the public repository, course kit and authorized data."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SOURCE_COMMIT = '3398cd182e5b78a8272fc614ae76a1a3179f5b1c'
METHOD = 'control_b_frequency_recency'
CSV_SHA256 = '982f0a762cec6b397520227ac42477894cec07597e5b8542068da8461455a455'
PROTOCOL_SHA256 = '6bd2b7ef52c4e213f82537c73247e8d920ffcaa8430bff7153015ec23ea764a9'
NDCG_AT_10 = 0.5259297299063989
USERS = 433
SOURCE_SHA256 = {
    'ranker_artem/adapter.py': '322aa7853d23022edc534f170b082c26d95f8076230122682d3ba873b38377dd',
    'ranker_artem/ranker.py': 'e922a3e81d923c7a316fd34b57b8849173250e0c4ae8a18745488140d6d0d936',
    'starter/starter.py': 'c19b21adeb824737d09835fb5b8818e2d310fee83e5af909eaf8897ea1705b24'
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


parser = argparse.ArgumentParser(description=__doc__)
for arg in ('repo', 'kit', 'data', 'out'):
    parser.add_argument('--' + arg, required=True, type=Path)
args = parser.parse_args()
repo, kit, data, out = [x.resolve() for x in (args.repo, args.kit, args.data, args.out)]

commit = subprocess.check_output(
    ['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True, encoding='utf-8').strip()
check(commit == SOURCE_COMMIT, 'source commit mismatch')
for name, digest in SOURCE_SHA256.items():
    check(hashlib.sha256((repo / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == digest, name)

sys.path.insert(0, str(repo))
from ranker_artem import adapter, ranker

protocol = json.loads((kit / 'protocol.json').read_text(encoding='utf-8'))
cutoff = protocol['cutoff']
users = (kit / 'users.txt').read_text(encoding='utf-8').splitlines()
check(len(set(users)) == len(users) == USERS and cutoff == '2021-09-01', 'protocol')
check(protocol['users'] == USERS and protocol['k'] == 10 and protocol['repeat_allowed'] is True,
      'protocol')
check(hashlib.sha256((kit / 'users.txt').read_bytes()).hexdigest() == protocol['users_sha256'],
      'users hash')

assets, _profiles, history, truth, _, _ = adapter.starter.load_data(data, cutoff, 0)
check(not truth and len(assets) == protocol['eligible_assets'], 'history-only load')
pop = adapter.starter.popularity_scores(history, assets)
contexts = {u: dict(cutoff=cutoff, eligible_asset_ids=tuple(assets)) for u in users}
events = adapter.starter.scan_recent_events(data, cutoff, assets)
inputs = adapter.build_inputs(contexts, assets, history, pop, events, cutoff)
check(len(inputs) == USERS, 'input count')

out.mkdir(parents=True, exist_ok=False)
predictions = out / 'predictions.csv'
ranker.write_csv(predictions, ['method', 'user_id', 'rank', 'ISIN'], (
    dict(method=ranker.CONTROL_B, user_id=u, rank=i, ISIN=isin)
    for u in users for i, isin in enumerate(ranker.control_b(inputs[u]), 1)))
check(sha(predictions) == CSV_SHA256, 'CSV hash mismatch')
check(sum(1 for _ in predictions.open(encoding='utf-8')) == USERS * 10 + 1,
      'prediction row count')

raw = subprocess.check_output(
    [sys.executable, '-B', 'fkn_final_evaluate.py', '--data-dir', str(data),
     '--predictions', str(predictions)], cwd=kit)
r = json.loads(raw)
check(r['method'] == METHOD and r['protocol_sha256'] == PROTOCOL_SHA256,
      'evaluator metadata mismatch')
check(r['predictions_sha256'] == CSV_SHA256 and r['metrics']['users'] == USERS
      and r['metrics']['nonempty_truth_users'] == USERS
      and r['metrics']['empty_truth_users'] == 0
      and abs(r['metrics']['ndcg_at_10'] - NDCG_AT_10) < 1e-12
      and abs(r['metrics']['ndcg_at_10_nonempty'] - NDCG_AT_10) < 1e-12,
      'score mismatch')
(out / 'evaluation_B.json').write_bytes(raw)
print('Verified B', r['metrics']['ndcg_at_10'], sha(predictions))

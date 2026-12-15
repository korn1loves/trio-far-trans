"""Four prespecified CPU rankings on immutable archived June Dev100 inputs."""
from __future__ import annotations

import csv
import io
import json
import time
from types import MappingProxyType
import zipfile

from ranker_artem import adapter as frozen, ranker
from dev_model_e_artem import data
from dev_position_f_artem import evaluate as paired

METHODS = ('B', 'B1', 'B2', 'B3')
WEIGHTS = MappingProxyType({'B': (.45, .45, .10), 'B1': (1., 0., 0.),
                            'B2': (0., 1., 0.), 'B3': (.5, .5, 0.)})
EXPECTED_B_ALL = 0.03317786607918255
EXPECTED_B_NONEMPTY = 0.301616964356205
TIE_POLICY = 'score descending, canonical candidate position ascending, ISIN ascending'


def settings():
    frozen.require(ranker.WEIGHTS == {'F': .45, 'R': .45, 'P': .10}
                   and ranker.HALF_LIFE_DAYS == 180 and ranker.TIE_POLICY == TIE_POLICY,
                   'Original B feature/half-life/tie settings changed')
    frozen.require(paired.BOOTSTRAP_SEED == 2027 and paired.BOOTSTRAP_REPLICATES == 20000,
                   'Frozen paired bootstrap settings changed')
    return {'methods': {m: dict(zip(('F', 'R', 'P'), WEIGHTS[m])) for m in METHODS},
            'half_life_days': 180, 'tie_breaking': TIE_POLICY,
            'normalization': 'original ranker.frequency_recency_scores; log1p(count)/log1p(max over same user candidates); zero denominator gives zero',
            'recency': '2**(-calendar_day_age/180) for personal Buy history; otherwise zero',
            'bootstrap': {'replicates': 20000, 'seed': 2027, 'confidence': .95,
                          'method': 'paired user-level percentile; linear interpolated quantiles'},
            'benchmark_method': 'original Frequency-Recency B; frozen', 'replacement_selection': False,
            'parameters_tuned': False, 'execution_backend': 'CPU / Python standard library only'}


def archived_b(archive_path, users):
    frozen.require(frozen.sha256_file(archive_path) == data.ARCHIVE_SHA256, 'Wrong completed development archive')
    with zipfile.ZipFile(archive_path) as archive:
        state = json.loads(archive.read('qwen_run/experiment_manifest.json'))
        frozen.require(state['status'] == 'COMPLETE'
                       and state['experiment_sha256'] == frozen.canonical_hash(state['experiment']), 'Invalid development manifest')
        raw = {name: archive.read('qwen_run/' + name) for name in ('predictions.csv', 'per_user.csv')}
        for name, value in raw.items():
            frozen.require(data.sha(value) == state['output_sha256'][name], f'Archived B artifact changed: {name}')
        metrics = state['metrics'][ranker.CONTROL_B]
    frozen.require(metrics['ndcg_at_10'] == EXPECTED_B_ALL and metrics['ndcg_at_10_nonempty'] == EXPECTED_B_NONEMPTY
                   and (metrics['users'], metrics['nonempty_truth_users'], metrics['empty_truth_users']) == (100, 11, 89),
                   'Archived B expected exact metrics mismatch')
    rows = [r for r in csv.DictReader(io.StringIO(raw['per_user.csv'].decode())) if r['method'] == ranker.CONTROL_B]
    predictions = [r for r in csv.DictReader(io.StringIO(raw['predictions.csv'].decode())) if r['method'] == ranker.CONTROL_B]
    frozen.require([r['user_id'] for r in rows] == list(users) and len(predictions) == 10 * len(users), 'Archived B coverage mismatch')
    rankings = {}
    for index, uid in enumerate(users):
        block = predictions[10 * index:10 * (index + 1)]
        frozen.require(all(r['user_id'] == uid and int(r['rank']) == i for i, r in enumerate(block, 1)), 'Archived B prediction order mismatch')
        rankings[uid] = [r['ISIN'] for r in block]
    return {'archive_sha256': data.ARCHIVE_SHA256, 'artifact_sha256': {n: data.sha(v) for n, v in raw.items()},
            'metrics': metrics, 'rankings': rankings,
            'per_user': {r['user_id']: {'relevant_count': int(r['relevant_count']), 'ndcg_at_10': float(r['ndcg_at_10'])} for r in rows}}


def load_development(archive_path, data_dir):
    files, _, _, _ = data.archived_inputs(archive_path)
    inputs, _, protocol, _ = data.from_files(files)
    truth = data.development_truth(data_dir, inputs.users, protocol)
    frozen.require(len(inputs.users) == 100 and sum(bool(truth[u]) for u in inputs.users) == 11,
                   'Require frozen 100 users / 11 nonempty / 89 empty')
    return inputs, files, protocol, truth, archived_b(archive_path, inputs.users)


def component_scores(features, method):
    frozen.require(method in METHODS, 'Only the four prespecified methods are accepted')
    if method == 'B':
        return {isin: f['score'] for isin, f in features.items()}  # preserve original arithmetic exactly
    if method == 'B1':
        return {isin: f['F'] for isin, f in features.items()}
    if method == 'B2':
        return {isin: f['R'] for isin, f in features.items()}
    return {isin: .5 * f['F'] + .5 * f['R'] for isin, f in features.items()}


def ranking(item, features, method):
    frozen.require(tuple(features) == item.candidate_ids, 'Features must remain in canonical candidate order')
    scores = component_scores(features, method)
    result = sorted(scores, key=lambda isin: (-scores[isin], features[isin]['canonical_position'], isin))[:10]
    return frozen.starter.validate_ranking(result, item.candidate_ids)


def evaluate(inputs, truth):
    settings()
    frozen.require(inputs.kind in ('DEV E', 'TEST ONLY'), 'No official-data execution accepted')
    frozen.require(tuple(inputs.inputs) == tuple(truth) == inputs.users
                   and len(set(inputs.users)) == len(inputs.users), 'Matched user order/coverage required')
    if inputs.kind == 'TEST ONLY':
        frozen.require(all(u.startswith('SYNTHETIC-') for u in inputs.users), 'Label synthetic users explicitly')
    else:
        frozen.require(len(inputs.users) == 100
                       and frozen.candidate_list_hash(inputs.users, inputs.inputs) == data.CANDIDATE_HASH,
                       'Only original archived Dev100 inputs accepted')
    frozen.require(all(set(truth[u]) <= set(inputs.eligible)
                       and set(inputs.inputs[u].candidate_ids) <= set(inputs.eligible) for u in inputs.users),
                   'Candidate/truth eligibility mismatch')
    before = frozen.canonical_hash({u: frozen.candidate_record(u, inputs.inputs[u]) for u in inputs.users})
    rows, predictions, features_by_user = [], {}, {}
    feature_seconds, method_seconds = 0., dict.fromkeys(METHODS, 0.)
    for uid in inputs.users:
        started = time.perf_counter()
        item = inputs.inputs[uid]
        features = ranker.frequency_recency_scores(item)
        features_by_user[uid] = features
        feature_seconds += time.perf_counter() - started
        predictions[uid] = {}
        for method in METHODS:
            started = time.perf_counter()
            selected = ranking(item, features, method)
            predictions[uid][method] = selected
            score = frozen.starter.ndcg10(selected, truth[uid])  # full eligible truth, never candidate-restricted
            method_seconds[method] += time.perf_counter() - started
            rows.append({'user_id': uid, 'method': method, 'relevant_count': len(truth[uid]), 'ndcg_at_10': score})
        frozen.require(predictions[uid]['B'] == ranker.control_b(item), 'B ranking differs from original implementation')
    frozen.require(before == frozen.canonical_hash({u: frozen.candidate_record(u, inputs.inputs[u]) for u in inputs.users}),
                   'Canonical candidate features mutated')
    b_scores = {r['user_id']: r['ndcg_at_10'] for r in rows if r['method'] == 'B'}
    for row in rows:
        row['b_ndcg_at_10'] = b_scores[row['user_id']]
        row['difference_vs_b'] = row['ndcg_at_10'] - row['b_ndcg_at_10']
    methods = {}
    for method in METHODS:
        subset = [r for r in rows if r['method'] == method]
        nonempty = [r for r in subset if r['relevant_count']]
        started = time.perf_counter()
        comparisons = {}
        for label, selection in (('all_users', subset), ('nonempty_users', nonempty)):
            delta = [r['difference_vs_b'] for r in selection]
            ci = paired.bootstrap(delta)
            comparisons[label] = {'users': len(selection), 'mean_paired_difference_vs_b': ci['mean'],
                                  'improved_users': sum(v > 0 for v in delta),
                                  'worsened_users': sum(v < 0 for v in delta), 'tied_users': sum(v == 0 for v in delta),
                                  'paired_bootstrap_95_ci': ci}
        methods[method] = {'weights': dict(zip(('F', 'R', 'P'), WEIGHTS[method])),
                           'metrics': frozen.starter.aggregate(subset), 'paired_vs_b': comparisons,
                           'ranking_and_evaluation_wall_seconds': method_seconds[method],
                           'bootstrap_wall_seconds': time.perf_counter() - started}
    b_metrics = methods['B']['metrics']
    for value in methods.values():
        value['aggregate_mean_difference_vs_b'] = {
            key: value['metrics'][key] - b_metrics[key] if b_metrics[key] is not None else None
            for key in ('ndcg_at_10', 'ndcg_at_10_nonempty')}
    return {'methods': methods, 'shared_feature_extraction_wall_seconds': feature_seconds}, rows, predictions, features_by_user


def verify_original_b(result, rows, predictions, reference, users):
    metrics = result['methods']['B']['metrics']
    frozen.require(metrics == reference['metrics'] and metrics['ndcg_at_10'] == EXPECTED_B_ALL
                   and metrics['ndcg_at_10_nonempty'] == EXPECTED_B_NONEMPTY, 'Original B exact aggregate reproduction failed')
    b_rows = [r for r in rows if r['method'] == 'B']
    frozen.require([r['user_id'] for r in b_rows] == list(users), 'B user coverage mismatch')
    for row in b_rows:
        uid = row['user_id']
        frozen.require(row['ndcg_at_10'] == reference['per_user'][uid]['ndcg_at_10']
                       and row['relevant_count'] == reference['per_user'][uid]['relevant_count']
                       and predictions[uid]['B'] == reference['rankings'][uid], 'Original B per-user/prediction reproduction failed')
    return {'exact_aggregate_metrics': True, 'exact_per_user_metrics': len(users),
            'exact_top10_prediction_users': len(users), 'canonical_features_unchanged': True}

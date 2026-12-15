"""Paired June-only evaluation. No benchmark selection or official-data path."""
from __future__ import annotations

import json
from pathlib import Path
import random
import zipfile

from ranker_artem import adapter as frozen, ranker
from final_ranker_artem import checkpoints as cp, runtime as shared
from dev_model_e_artem import data
from . import design, runtime

BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES = 2027, 20000
LIMITATIONS = ['One pre-frozen permutation per user; variation across permutations is unmeasured.',
               'Only 11 nonempty ground-truth users; limited statistical power and many zero-score ties.',
               'Valid-in-both analysis conditions on observed validity and is descriptive, not the primary estimate.',
               'No causal explanation of Official433 degradation follows from this development ablation.',
               'Seed reset controls sampling randomness; different prompts may still yield different token paths.',
               'Historical C is contextual evidence, not the matched primary control. Benchmark B remains frozen.']


def mean(values):
    return sum(values) / len(values) if values else None


def bootstrap(differences, *, replicates=BOOTSTRAP_REPLICATES):
    if not differences:
        return {'mean': None, 'lower': None, 'upper': None, 'users': 0}
    rng = random.Random(BOOTSTRAP_SEED)  # independent; never changes generation/permutations
    n = len(differences)
    values = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(replicates))
    def quantile(p):
        x = (len(values) - 1) * p
        low = int(x)
        return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (x - low)
    return {'mean': mean(differences), 'lower': quantile(.025), 'upper': quantile(.975), 'users': n,
            'method': 'paired user-level percentile bootstrap; linear interpolated quantiles',
            'replicates': replicates, 'seed': BOOTSTRAP_SEED, 'confidence': .95}


def agreement(c, f):
    intersection = len(set(c) & set(f))
    return {'top10_intersection': intersection, 'jaccard': intersection / len(set(c) | set(f)),
            'rank_sensitive_prefix_overlap': mean([len(set(c[:d]) & set(f[:d])) / d for d in range(1, 11)])}


def positions(job, uid, ranking):
    canonical = job.data.inputs[uid].candidate_ids
    presented = job.manifest['experiment']['permutations'][uid]
    return [{'ISIN': isin, 'output_rank': r, 'original_position': canonical.index(isin) + 1,
             'presented_position': presented.index(canonical.index(isin)) + 1}
            for r, isin in enumerate(ranking, 1)]


def paired_summary(rows):
    return {'users': len(rows), 'f_minus_c_ndcg_at_10': mean([r['f_minus_c'] for r in rows]),
            'improved_users': sum(r['f_minus_c'] > 0 for r in rows),
            'worsened_users': sum(r['f_minus_c'] < 0 for r in rows),
            'tied_users': sum(r['f_minus_c'] == 0 for r in rows),
            'mean_top10_intersection': mean([r['top10_intersection'] for r in rows]),
            'mean_jaccard': mean([r['jaccard'] for r in rows]),
            'mean_rank_sensitive_prefix_overlap': mean([r['rank_sensitive_prefix_overlap'] for r in rows]),
            'bootstrap_95_ci': bootstrap([r['f_minus_c'] for r in rows]),
            'nonempty_bootstrap_95_ci': bootstrap([r['f_minus_c'] for r in rows if r['relevant_count']])}


def selection_bins(rows, arm, *, genuine_only):
    subset = [r for r in rows if not genuine_only or not r[arm + '_fallback']]
    result = []
    for low in (1, 11, 21, 31, 41):
        count = sum(low <= p['presented_position'] < low + 10 for r in subset for p in r[arm + '_positions'])
        exposures = len(subset) * 10
        result.append({'presented_positions': f'{low}-{low + 9}', 'users': len(subset),
                       'candidate_exposures': exposures, 'selected': count,
                       'selection_rate_per_exposed_candidate': count / exposures if exposures else None,
                       'share_of_selected_assets': count / (len(subset) * 10) if subset else None})
    return result


def compare(jobs, records, evaluation, summaries):
    cjob, fjob = [jobs[a] for a in design.ARMS]
    users = cjob.data.users
    frozen.require(fjob.data.users == users and evaluation['users'] == list(users), 'Matched user-level evaluation coverage/order required')
    frozen.require([jobs[a].manifest['experiment']['arm'] for a in design.ARMS] == list(design.ARMS), 'Wrong matched arm')
    frozen.require(cjob.manifest['experiment']['source'] == fjob.manifest['experiment']['source']
                   and cjob.reference == fjob.reference and cjob.data.inputs == fjob.data.inputs, 'Unmatched source/reference/canonical features')
    truth = {u: set(evaluation['truth'][u]) for u in users}
    if cjob.data.kind == 'DEV F':
        frozen.require(fjob.data.kind == 'DEV F' and evaluation['protocol_hash'] == data.PROTOCOL_HASH
                       and frozen.canonical_hash([[u, sorted(truth[u])] for u in users]) == data.TRUTH_HASH,
                       'Frozen June truth identity required')
        frozen.require(sum(bool(truth[u]) for u in users) == 11 and len(users) == 100, 'Require 100/11/89 retention')
    else:
        frozen.require(cjob.data.kind == fjob.data.kind == 'TEST ONLY', 'Mixed synthetic/real evaluation forbidden')
    for arm in design.ARMS:
        frozen.require(tuple(records[arm]) == users, 'Missing/reordered matched terminal records')
    rows = []
    for uid in users:
        c, f = [records[a][uid] for a in design.ARMS]
        scores = [frozen.starter.ndcg10(r['ranking'], truth[uid]) for r in (c, f)]
        row = {'user_id': uid, 'relevant_count': len(truth[uid]), 'c_ndcg_at_10': scores[0],
               'f_ndcg_at_10': scores[1], 'f_minus_c': scores[1] - scores[0],
               'c_fallback': c['fallback'], 'f_fallback': f['fallback'],
               'both_valid_llm': not c['fallback'] and not f['fallback'], **agreement(c['ranking'], f['ranking']),
               'c_positions': positions(cjob, uid, c['ranking']), 'f_positions': positions(fjob, uid, f['ranking'])}
        rows.append(row)
    both = [r for r in rows if r['both_valid_llm']]
    arms = {}
    for arm, prefix in zip(design.ARMS, ('c', 'f')):
        def metrics(subset):
            return frozen.starter.aggregate([{'relevant_count': r['relevant_count'], 'ndcg_at_10': r[prefix + '_ndcg_at_10']} for r in subset])
        arms[arm] = {'served_including_canonical_fallback': metrics(rows),
                     'genuine_valid_llm_only_descriptive': metrics([r for r in rows if not r[prefix + '_fallback']]),
                     'both_valid_llm_descriptive': metrics(both), 'runtime': summaries[arm],
                     'presented_position_bins_served': selection_bins(rows, prefix, genuine_only=False),
                     'presented_position_bins_genuine_valid_llm': selection_bins(rows, prefix, genuine_only=True),
                     'presented_position_bins_both_valid_llm': selection_bins(both, prefix, genuine_only=True)}
    # Deterministic first case in original protocol order; no favourable case selection.
    examples = []
    for row in rows:
        if row['c_fallback'] or row['f_fallback'] or row['rank_sensitive_prefix_overlap'] < 1:
            uid = row['user_id']
            examples.append({'selection_rule': 'first protocol-order failure or served ranking change', **row,
                             'responses': {a: {'raw_response': records[a][uid]['raw_response'],
                                               'inference_error': records[a][uid]['inference_error'],
                                               'failure_reason': records[a][uid]['failure_reason'],
                                               'ranking': records[a][uid]['ranking']} for a in design.ARMS}})
            break
    result = {'status': 'MEASURED DEV F' if cjob.data.kind == 'DEV F' else 'TEST ONLY',
              'primary_estimand': 'F_shuffled minus C_matched; served rankings; all 100 users retained',
              'arms': arms, 'primary_paired_served_all_users': paired_summary(rows),
              'valid_llm_in_both_arms_descriptive': paired_summary(both),
              'rank_sensitive_definition': 'AO@10: mean over depths d=1..10 of intersection(C[:d],F[:d])/d; 1 means identical ranking',
              'positions': 'one-based original canonical and presented input positions; fallback selections are explicitly flagged',
              'case_studies': examples, 'historical_c_context_only': evaluation.get('c_metrics'),
              'limitations': LIMITATIONS, 'benchmark_method': 'Frequency-Recency B; frozen'}
    return result, rows


def export(jobs, runs, evaluation_path, output_dir):
    runtime.separate_paths([*runs.values(), output_dir])
    verified = {a: runtime.verify_complete(jobs[a], runs[a]) for a in design.ARMS}
    frozen.require(verified[design.ARMS[0]][1]['backend_metadata'] == verified[design.ARMS[1]][1]['backend_metadata'],
                   'Matched backend/tokenizer/template/environment must be identical')
    evaluation_path, output_dir = Path(evaluation_path), Path(output_dir)
    for job in jobs.values():
        frozen.require(frozen.sha256_file(evaluation_path) == job.manifest['experiment']['source']['evaluation_sha256'],
                       'Development evaluation artifact changed')
    result, rows = compare(jobs, {a: v[2] for a, v in verified.items()}, json.loads(evaluation_path.read_bytes()),
                           {a: v[0]['summary'] for a, v in verified.items()})
    frozen.require(output_dir.parent.is_dir() and not output_dir.exists(), 'Fresh comparison directory required')
    output_dir.mkdir()
    cp.atomic_json(output_dir / 'comparison.json', result)
    (output_dir / 'paired_per_user.jsonl').write_bytes(shared.jsonl_bytes(rows))
    scalar = [{k: v for k, v in row.items() if not isinstance(v, list)} for row in rows]
    ranker.write_csv(output_dir / 'paired_per_user.csv', list(scalar[0]), scalar)
    (output_dir / 'REPORT.md').write_text(report(result))
    cp.atomic_json(output_dir / 'inventory.json', {p.name: frozen.sha256_file(p) for p in sorted(output_dir.iterdir())})
    return result


def report(result):
    lines = ['# Experiment F — matched candidate order', '', result['status'], '',
             'Primary results include canonical fallback and retain every user.', '',
             '| Arm | All-user nDCG@10 | Nonempty nDCG@10 | Valid | Fallback | Error | Actual / verified calls |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for arm, value in result['arms'].items():
        m, s = value['served_including_canonical_fallback'], value['runtime']
        lines.append(f"| {arm} | {m['ndcg_at_10']} | {m['ndcg_at_10_nonempty']} | {s['valid_response_count']} | {s['fallback_count']} ({s['fallback_rate']:.1%}) | {s['inference_error_count']} | {s['actual_model_calls']} / {s['sampling_verified_model_calls']} |")
    lines += ['## Full paired analysis and runtime measurements', '', '```json', json.dumps(result, indent=2), '```', '',
              'Per-user scores and selected-asset original/presented positions: `paired_per_user.jsonl`.',
              'Full durable raw responses are retained separately in each arm results directory.']
    return '\n'.join(lines) + '\n'


def results_archive(jobs, runs, comparison_dir, destination):
    destination = Path(destination)
    frozen.require(destination.parent.is_dir() and not destination.exists(), 'Fresh results archive required')
    files = {}
    for arm in design.ARMS:
        runtime.verify_complete(jobs[arm], runs[arm])
        files.update({arm + '/' + n: p for n, p in cp.local_files(runs[arm]).items()})
    files.update({'comparison/' + p.name: p for p in Path(comparison_dir).iterdir() if p.is_file()})
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
    with zipfile.ZipFile(destination) as archive:
        frozen.require(archive.testzip() is None and all(data.sha(archive.read(n)) == frozen.sha256_file(p) for n, p in files.items()),
                       'F results archive verification failed')
    return {'path': str(destination), 'sha256': frozen.sha256_file(destination), 'bytes': destination.stat().st_size}

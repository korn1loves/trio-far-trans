"""All prespecified June comparisons, with users as the resampling unit."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import zipfile

from ranker_artem import adapter as frozen, ranker
from final_ranker_artem import checkpoints as cp, runtime as shared
from dev_model_e_artem import data
from dev_position_f_artem import evaluate as old
from . import bundle, design, runtime

mean, bootstrap = old.mean, old.bootstrap


def paired(rows, field):
    def summarize(subset):
        differences = [r[field] for r in subset]
        return {'users': len(subset), 'mean_difference': mean(differences),
                'improved_users': sum(v > 0 for v in differences), 'worsened_users': sum(v < 0 for v in differences),
                'tied_users': sum(v == 0 for v in differences), 'bootstrap_95_ci': bootstrap(differences)}
    return {'all_users': summarize(rows), 'nonempty_users': summarize([r for r in rows if r['relevant_count']])}


def position_distribution(rows, arm, scope, coordinate):
    subset = [r for r in rows if scope == 'served' or
              (scope == 'genuine_valid' and not r[arm + '_fallback']) or
              (scope == 'fallback_only' and r[arm + '_fallback'])]
    n = len(subset)
    counts = [sum(p[coordinate] == i for r in subset for p in r[arm + '_positions']) for i in range(1, 51)]
    def entry(label, selected, exposed):
        return {'positions': label, 'selected': selected, 'candidate_exposures': exposed,
                'selection_rate_per_exposed_candidate': selected / exposed if exposed else None,
                'share_of_selected_assets': selected / (n * 10) if n else None}
    return {'users': n, 'coordinate': coordinate,
            'exact_positions': [entry(str(i), counts[i - 1], n) for i in range(1, 51)],
            'bins': [entry(f'{i + 1}-{i + 10}', sum(counts[i:i + 10]), n * 10) for i in range(0, 50, 10)]}


def measured_runtime(records, saved):
    result = dict(saved)
    n = len(records)
    valid = sum(not r['fallback'] for r in records.values())
    result.update(users=n, valid_response_count=valid, fallback_count=n - valid,
                  valid_response_rate=valid / n, fallback_rate=(n - valid) / n)
    for key in ('seconds', 'input_tokens', 'output_tokens'):
        values = [r['generation'].get(key) for r in records.values()]
        present = [v for v in values if v is not None]
        result['average_' + key] = mean(present)
        result[key + '_measured_users'] = len(present)
        result[key + '_missing_users'] = n - len(present)
    return result


def compare(jobs, records, evaluation, summaries, reference_experiments):
    active = tuple(jobs)
    frozen.require(active in (('F2',), ('F3',), design.ARMS), 'Report F2, F3, or their fixed combined order')
    job = jobs[active[0]]
    users = job.data.users
    labels = ('C_matched', 'F1', *active)
    frozen.require(evaluation['users'] == list(users) and set(records) == set(labels), 'Matched reference/repeat coverage required')
    if job.data.kind != 'TEST ONLY':
        frozen.require(len(users) == 100 and sum(bool(evaluation['truth'][u]) for u in users) == 11
                       and frozen.canonical_hash([[u, sorted(evaluation['truth'][u])] for u in users]) == data.TRUTH_HASH,
                       'Frozen June truth required')
    for a in active:
        runtime.require_job(jobs[a])
        frozen.require(jobs[a].data.users == users and jobs[a].data.inputs == job.data.inputs
                       and jobs[a].manifest['experiment']['source'] == job.manifest['experiment']['source']
                       and jobs[a].reference == job.reference, 'Unmatched repeat inputs/source')
    for a in labels:
        frozen.require(tuple(records[a]) == users, 'Missing/reordered terminal user records')
    rows = []
    for uid in users:
        truth = set(evaluation['truth'][uid])
        row = {'user_id': uid, 'relevant_count': len(truth)}
        for a in labels:
            r = records[a][uid]
            row[a + '_ndcg_at_10'] = frozen.starter.ndcg10(r['ranking'], truth)
            row[a + '_fallback'] = r['fallback']
            permutation = (jobs[a].manifest['experiment'] if a in active else reference_experiments[a])['permutations'][uid]
            canonical = job.data.inputs[uid].candidate_ids
            row[a + '_positions'] = [{'ISIN': isin, 'output_rank': k,
                'original_position': canonical.index(isin) + 1,
                'presented_position': permutation.index(canonical.index(isin)) + 1} for k, isin in enumerate(r['ranking'], 1)]
            if a != 'C_matched':
                row[a + '_minus_C'] = row[a + '_ndcg_at_10'] - row['C_matched_ndcg_at_10']
                agreement = old.agreement(records['C_matched'][uid]['ranking'], r['ranking'])
                row.update({a + '_' + k: v for k, v in agreement.items()})
                row[a + '_AO_at_10'] = agreement['rank_sensitive_prefix_overlap']
        if active == design.ARMS:
            row['mean_shuffled_ndcg_at_10'] = mean([row[a + '_ndcg_at_10'] for a in ('F1', *design.ARMS)])
            row['mean_shuffled_minus_C'] = row['mean_shuffled_ndcg_at_10'] - row['C_matched_ndcg_at_10']
        rows.append(row)
    arms, comparisons = {}, {}
    for a in labels:
        def metrics(subset):
            return frozen.starter.aggregate([{'relevant_count': r['relevant_count'], 'ndcg_at_10': r[a + '_ndcg_at_10']} for r in subset])
        arms[a] = {'served_including_canonical_fallback': metrics(rows),
                   'genuine_valid_llm_only_descriptive': metrics([r for r in rows if not r[a + '_fallback']]),
                   'runtime': measured_runtime(records[a], summaries[a]),
                   'selection_distributions': {scope: {coord: position_distribution(rows, a, scope, coord)
                       for coord in ('original_position', 'presented_position')}
                       for scope in ('served', 'genuine_valid', 'fallback_only')}}
        if a != 'C_matched':
            both = [r for r in rows if not r[a + '_fallback'] and not r['C_matched_fallback']]
            agreement = {scope: {'users': len(subset), **{key: mean([r[a + '_' + key] for r in subset])
                          for key in ('top10_intersection', 'jaccard', 'AO_at_10')}}
                         for scope, subset in (('all_users', rows), ('nonempty_users', [r for r in rows if r['relevant_count']]), ('both_valid_descriptive', both))}
            comparisons[a + '_versus_C_matched'] = {'served': paired(rows, a + '_minus_C'),
                'both_valid_descriptive': paired(both, a + '_minus_C'), 'agreement': agreement}
    result = {'status': 'TEST ONLY' if job.data.kind == 'TEST ONLY' else 'MEASURED DEV F REPEATS',
              'reference_results_sha256': design.REFERENCE_SHA256,
              'experiment_sha256': {a: jobs[a].digest for a in active}, 'arms': arms, 'comparisons': comparisons,
              'AO_at_10_definition': 'mean over d=1..10 of |C[:d] intersection F[:d]|/d',
              'bootstrap': {'replicates': old.BOOTSTRAP_REPLICATES, 'seed': old.BOOTSTRAP_SEED,
                            'unit': 'paired user; all repeats of each sampled user stay together; never pool 300 observations'},
              'benchmark': 'Frequency-Recency B frozen',
              'limitations': ['11 nonempty users; limited power; 89 empty users retained in primary results.',
                             'Three prespecified permutations; seed-level variation is descriptive, not independent user replication.',
                             'Validity-conditioned comparisons are descriptive; primary served results retain fallbacks.',
                             'Run F2/F3 only after separate manual approval; G/H constrained decoding has priority.',
                             'All prespecified results are reported regardless of direction; no tuning or outcome selection.']}
    if active == design.ARMS:
        spread = {}
        for field in ('ndcg_at_10', 'ndcg_at_10_nonempty'):
            values = [arms[a]['served_including_canonical_fallback'][field] for a in ('F1', *design.ARMS)]
            spread[field] = {'permutation_values': dict(zip(('F1', *design.ARMS), values)),
                             'mean': mean(values), 'population_std_ddof_0': statistics.pstdev(values),
                             'sample_std_ddof_1': statistics.stdev(values), 'min': min(values), 'max': max(values),
                             'range': max(values) - min(values), 'permutations': 3}
        result['shuffled_across_permutations'] = spread
        result['mean_shuffled_versus_C_matched'] = paired(rows, 'mean_shuffled_minus_C')
        result['mean_shuffled_estimand'] = 'For each user average the three served nDCGs, then subtract that user C_matched nDCG. Bootstrap user rows with their entire repeat vector fixed. No synthetic mean ranking.'
    return result, rows


def export(jobs, runs, bundle_root, output_dir):
    runtime.separate_paths([*runs.values(), output_dir])
    completed, evaluation = bundle.load_reference(bundle_root)
    root = Path(bundle_root)
    verified = {a: runtime.verify_complete(j, runs[a]) for a, j in jobs.items()}
    metadata = [v[1]['backend_metadata'] for v in verified.values()]
    frozen.require(all(m == metadata[0] for m in metadata), 'Repeats must share identical backend metadata')
    # Shared contract compares model/tokenizer/template, FP16, packages, CUDA/T4,
    # historical supplied config and actual resolved sampling to the archived contract.
    for job in jobs.values():
        frozen.require(frozen.sha256_file(root / 'evaluation/development.json') == job.manifest['experiment']['source']['evaluation_sha256'],
                       'June evaluation changed')
        shared.check_backend(job, completed['backend_metadata'])
    records = dict(completed['records'], **{a: v[2] for a, v in verified.items()})
    summaries = dict(completed['summaries'], **{a: v[0]['summary'] for a, v in verified.items()})
    result, rows = compare(jobs, records, evaluation, summaries, completed['experiments'])
    result['run_inventory_sha256'] = {a: frozen.sha256_file(Path(runs[a]) / 'artifact_inventory.json') for a in jobs}
    result['backend_differences_from_reference'] = shared.differences(completed['backend_metadata'], metadata[0])
    output_dir = Path(output_dir)
    frozen.require(output_dir.parent.is_dir() and not output_dir.exists(), 'Fresh comparison directory required')
    output_dir.mkdir()
    cp.atomic_json(output_dir / 'comparison.json', result)
    (output_dir / 'paired_per_user.jsonl').write_bytes(shared.jsonl_bytes(rows))
    scalar = [{k: v for k, v in r.items() if not isinstance(v, list)} for r in rows]
    ranker.write_csv(output_dir / 'paired_per_user.csv', list(scalar[0]), scalar)
    (output_dir / 'REPORT.md').write_text(report(result))
    cp.atomic_json(output_dir / 'inventory.json', {p.name: frozen.sha256_file(p) for p in sorted(output_dir.iterdir())})
    return result


def report(result):
    lines = ['# Dev100 position repeats — all prespecified results', '', result['status'], '',
             '| Arm | All 100 nDCG@10 | Nonempty 11 nDCG@10 | Valid rate | Fallback rate |',
             '|---|---:|---:|---:|---:|']
    for a, v in result['arms'].items():
        m, s = v['served_including_canonical_fallback'], v['runtime']
        lines.append(f"| {a} | {m['ndcg_at_10']} | {m['ndcg_at_10_nonempty']} | {s['valid_response_rate']} | {s['fallback_rate']} |")
    lines += ['', 'Users are paired across all arms. F1/F2/F3 are not independent user samples.',
              'All served/fallback, validity-conditioned, overlap, position, timing, token, paired CI and repeat-spread results follow.',
              '', '```json', json.dumps(result, indent=2), '```', '', 'Per-user scores and positions: `paired_per_user.jsonl` and scalar `paired_per_user.csv`.']
    return '\n'.join(lines) + '\n'


def results_archive(jobs, runs, comparison_dir, bundle_root, destination):
    destination, comparison_dir = Path(destination), Path(comparison_dir)
    frozen.require(destination.parent.is_dir() and not destination.exists(), 'Fresh result ZIP required')
    inventory = json.loads((comparison_dir / 'inventory.json').read_bytes())
    frozen.require(set(p.name for p in comparison_dir.iterdir()) == set(inventory) | {'inventory.json'}, 'Comparison inventory coverage changed')
    for name, digest in inventory.items():
        frozen.require(frozen.sha256_file(comparison_dir / cp.safe_name(name)) == digest, 'Comparison changed')
    result = json.loads((comparison_dir / 'comparison.json').read_bytes())
    frozen.require(result['experiment_sha256'] == {a: j.digest for a, j in jobs.items()}, 'Comparison belongs to different jobs')
    evaluation_path = Path(bundle_root) / 'evaluation/development.json'
    for job in jobs.values():
        frozen.require(frozen.sha256_file(evaluation_path) == job.manifest['experiment']['source']['evaluation_sha256'],
                       'June evaluation changed before export')
    files = {}
    for arm, job in jobs.items():
        runtime.verify_complete(job, runs[arm])
        frozen.require(frozen.sha256_file(Path(runs[arm]) / 'artifact_inventory.json') == result['run_inventory_sha256'][arm],
                       'Comparison belongs to different run artifacts')
        files.update({arm + '/' + n: p for n, p in cp.local_files(runs[arm]).items()})
    files.update({'comparison/' + p.name: p for p in comparison_dir.iterdir()})
    reference_path = Path(bundle_root) / bundle.REFERENCE_PATH
    frozen.require(frozen.sha256_file(reference_path) == design.REFERENCE_SHA256, 'Reference changed before export')
    files[bundle.REFERENCE_PATH] = reference_path
    files['evaluation/development.json'] = evaluation_path
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr('results_manifest.json', json.dumps({'experiment_sha256': result['experiment_sha256'],
                         'sha256': {n: frozen.sha256_file(p) for n, p in files.items()}}, indent=2) + '\n')
    with zipfile.ZipFile(destination) as archive:
        frozen.require(archive.testzip() is None and all(data.sha(archive.read(n)) == frozen.sha256_file(p) for n, p in files.items()),
                       'Result ZIP verification failed')
    digest = frozen.sha256_file(destination)
    destination.with_suffix(destination.suffix + '.sha256').write_text(digest + '\n')
    return {'path': str(destination), 'sha256': digest, 'bytes': destination.stat().st_size}

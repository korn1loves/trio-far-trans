"""June Dev100 evaluation/comparison, separate from inference and official data."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import zipfile

from ranker_artem import adapter as frozen
from final_ranker_artem import checkpoints as cp, runtime as shared
from . import data, runtime


def selection(score, *, valid, feasible=None):
    if not valid or score is None or score <= data.C_SCORE:
        decision = 'RETAIN_C'
    elif feasible is False:
        decision = 'RETAIN_C'
    else:
        decision = 'TEAM_REVIEW_REQUIRED'
    return {'unrounded_e_higher_than_c': score is not None and score > data.C_SCORE,
            'experiment_valid': valid, 'full_official_execution_feasible': feasible,
            'decision': decision, 'team_confirmation_required_before_official_inference': True,
            'automatic_official_model_replacement': False}


def compare(job, records, evaluation, summary, *, feasible=None):
    users = job.data.users
    frozen.require(evaluation['users'] == list(users), 'Evaluation user order mismatch')
    truth = {u: set(evaluation['truth'][u]) for u in users}
    if job.data.kind == 'DEV E':
        frozen.require(evaluation['protocol_hash'] == data.PROTOCOL_HASH
                       and frozen.canonical_hash([[u, sorted(truth[u])] for u in users]) == data.TRUTH_HASH,
                       'Development evaluation identity mismatch')
    rows = []
    for uid in users:
        c = frozen.starter.ndcg10(evaluation['c_rankings'][uid], truth[uid])
        e = frozen.starter.ndcg10(records[uid]['ranking'], truth[uid])
        rows.append({'user_id': uid, 'relevant_count': len(truth[uid]), 'c_ndcg_at_10': c,
                     'e_ndcg_at_10': e, 'e_minus_c': e - c, 'e_fallback': records[uid]['fallback']})
    metrics = frozen.starter.aggregate([{'relevant_count': r['relevant_count'], 'ndcg_at_10': r['e_ndcg_at_10']} for r in rows])
    c_metrics = frozen.starter.aggregate([{'relevant_count': r['relevant_count'], 'ndcg_at_10': r['c_ndcg_at_10']} for r in rows])
    frozen.require(c_metrics == evaluation['c_metrics'], 'C evaluation is not the same original full-precision benchmark')
    return {'status': 'MEASURED DEVELOPMENT E' if job.data.kind == 'DEV E' else 'TEST ONLY',
            'method': runtime.METHOD, 'experiment_sha256': job.digest, 'metrics': metrics, 'c_metrics': c_metrics,
            'improved_users': sum(r['e_minus_c'] > 0 for r in rows),
            'worsened_users': sum(r['e_minus_c'] < 0 for r in rows),
            'tied_users': sum(r['e_minus_c'] == 0 for r in rows), 'runtime': summary,
            'selection': selection(metrics['ndcg_at_10'], valid=job.data.kind == 'DEV E', feasible=feasible)}, rows


def export(job, run_dir, evaluation_path, output_dir, *, feasible=None):
    state, preflight, records = runtime.verify_complete(job, run_dir)
    evaluation_path, output_dir = Path(evaluation_path), Path(output_dir)
    expected_hash = job.manifest['experiment']['source'].get('evaluation_sha256')
    frozen.require(expected_hash == frozen.sha256_file(evaluation_path), 'Development truth artifact changed')
    frozen.require(output_dir.parent.is_dir() and not output_dir.exists(), 'Choose a fresh E comparison directory')
    evaluation = json.loads(evaluation_path.read_bytes())
    summary = shared.original.read_json(Path(run_dir) / 'runtime_summary.json')
    result, rows = compare(job, records, evaluation, summary, feasible=feasible)
    result['differences_from_c'] = preflight['differences_from_c']
    result['evaluation_sha256'] = expected_hash
    output_dir.mkdir()
    cp.atomic_json(output_dir / 'comparison.json', result)
    with (output_dir / 'paired_per_user.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / 'paired_per_user.jsonl').write_bytes(shared.jsonl_bytes(rows))
    cp.atomic_json(output_dir / 'evaluation_inventory.json', {'sha256': {p.name: frozen.sha256_file(p) for p in sorted(output_dir.iterdir())}})
    return result


def results_archive(job, run_dir, evaluation_dir, destination):
    runtime.verify_complete(job, run_dir)
    destination = Path(destination)
    frozen.require(destination.parent.is_dir() and not destination.exists(), 'Use a fresh results ZIP')
    files = {f'run/{name}': p for name, p in cp.local_files(run_dir).items()}
    files.update({f'comparison/{p.name}': p for p in Path(evaluation_dir).iterdir() if p.is_file()})
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, arcname=name)
    with zipfile.ZipFile(destination) as archive:
        frozen.require(archive.testzip() is None and all(data.sha(archive.read(name)) == frozen.sha256_file(path)
                                                       for name, path in files.items()), 'E results ZIP verification failed')
    return {'path': str(destination), 'sha256': frozen.sha256_file(destination), 'bytes': destination.stat().st_size}

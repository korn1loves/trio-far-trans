"""Run and package the actual fixed CPU ablation; inputs are June Dev100 only."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import zipfile

from ranker_artem import adapter as frozen, ranker
from dev_model_e_artem import data
from final_ranker_artem import checkpoints as cp, runtime as shared
from . import experiment

ROOT = Path(__file__).resolve().parents[1]
OWN = ('__init__.py', 'audit.py', 'experiment.py', 'evaluate.py', 'test_ablation.py', 'README.md')
REUSED = ('ranker_artem/adapter.py', 'ranker_artem/ranker.py', 'ranker_artem/runtime.py', 'starter/starter.py',
          'dev_model_e_artem/__init__.py', 'dev_model_e_artem/data.py',
          'dev_position_f_artem/__init__.py', 'dev_position_f_artem/evaluate.py',
          'dev_position_f_artem/design.py', 'dev_position_f_artem/runtime.py',
          'final_ranker_artem/__init__.py', 'final_ranker_artem/adapter.py', 'final_ranker_artem/validate.py',
          'final_ranker_artem/runtime.py', 'final_ranker_artem/checkpoints.py', 'final_ranker_artem/sampling.py')
SOURCES = tuple('dev_b_ablation_artem/' + n for n in OWN) + REUSED
ARTIFACTS = {'results/summary.json', 'results/per_user.csv', 'results/per_user.jsonl', 'results/predictions.csv',
             'results/feature_scores.jsonl', 'evaluation/june_truth.json', 'evaluation/archived_b_reference.json',
             'REPORT.md', *(f'inputs/{n}' for n in data.INPUT_FILES), *(f'source/{n}' for n in SOURCES)}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def csv_bytes(fields, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def provenance():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args])
    commit = git('rev-parse', 'HEAD').decode().strip()
    hashes = {}
    for name in SOURCES:
        value = (ROOT / name).read_bytes()
        frozen.require(value == git('show', f'{commit}:{name}'), f'Commit intended source before real evaluation: {name}')
        hashes[name] = data.sha(value)
    return {'implementation_commit': commit, 'source_sha256': hashes}


def report(summary):
    lines = ['# Dev100 — fixed B component ablations', '',
             'Measured locally on CPU. Submitted Frequency-Recency B remains frozen; no replacement is selected.', '',
             f"Protocol: `{summary['protocol_hash']}`. June 1 cutoff exclusive; June 1–July 1 evaluation window.", '',
             '| Method | nDCG@10 all 100 | nDCG@10 nonempty 11 | Paired Δ vs B (all) | Improved / worsened / tied |',
             '|---|---:|---:|---:|---:|']
    for method in experiment.METHODS:
        value = summary['methods'][method]
        m, p = value['metrics'], value['paired_vs_b']['all_users']
        lines.append(f"| {method} | {m['ndcg_at_10']!r} | {m['ndcg_at_10_nonempty']!r} | {p['mean_paired_difference_vs_b']!r} | {p['improved_users']} / {p['worsened_users']} / {p['tied_users']} |")
    lines += ['', '## Paired user bootstrap 95% confidence intervals', '',
              '| Method | All-user mean Δ [lower, upper] | Nonempty mean Δ [lower, upper] |',
              '|---|---|---|']
    for method in experiment.METHODS:
        p = summary['methods'][method]['paired_vs_b']
        intervals = [p[key]['paired_bootstrap_95_ci'] for key in ('all_users', 'nonempty_users')]
        lines.append('| ' + method + ' | ' + ' | '.join(f"{ci['mean']!r} [{ci['lower']!r}, {ci['upper']!r}]" for ci in intervals) + ' |')
    lines += ['', 'Each interval uses 20,000 paired user-level percentile resamples, seed 2027, with linear-interpolated quantiles.',
              'The primary analysis retains all 100 users, including 89 with empty truth (zero scores).',
              'Nonempty-user results use the same fixed 11 users; limited statistical power. No parameters were tuned.',
              'Mean per-user differences and differences of aggregate means are both retained; floating-point arithmetic may differ in the last bit.',
              '', '## Per-method execution time', '',
              '| Method | Ranking + evaluation (s) | Bootstrap (s) |', '|---|---:|---:|']
    for method in experiment.METHODS:
        value = summary['methods'][method]
        lines.append(f"| {method} | {value['ranking_and_evaluation_wall_seconds']!r} | {value['bootstrap_wall_seconds']!r} |")
    lines += ['', 'The common protocol hash above applies to every method. Shared feature extraction is timed separately.',
              '', '## Verification and timing', '', '```json',
              json.dumps({'verification': summary['verification'], 'execution': summary['execution']}, indent=2), '```', '',
              'Per-method ranking/evaluation and bootstrap times are in `results/summary.json`.',
              'Per-user scores/differences: `results/per_user.csv` and `.jsonl`; predictions: `results/predictions.csv`.',
              'All original normalizations, candidate features, canonical tie-breaking and the 180-day half-life are preserved.',
              'No official outcomes, GPU, LLM or model weights were used.']
    return '\n'.join(lines) + '\n'


def verify_files(files):
    frozen.require(set(files) == ARTIFACTS | {'manifest.json', 'checksums.sha256'}, 'Unexpected/missing results archive members')
    manifest = json.loads(files['manifest.json'])
    frozen.require(manifest['status'] == 'MEASURED JUNE DEV100 B ABLATIONS'
                   and set(manifest['artifact_sha256']) == ARTIFACTS, 'Results manifest coverage mismatch')
    for name in files:
        cp.safe_name(name)
    for name, digest in manifest['artifact_sha256'].items():
        frozen.require(data.sha(files[name]) == digest, f'Results checksum mismatch: {name}')
    expected_checksums = ''.join(f'{data.sha(files[n])}  {n}\n' for n in sorted(files) if n != 'checksums.sha256').encode()
    frozen.require(files['checksums.sha256'] == expected_checksums, 'Results checksum list mismatch')
    frozen.require(set(manifest['source']['source_sha256']) == set(SOURCES), 'Source provenance coverage mismatch')
    for name, digest in manifest['source']['source_sha256'].items():
        frozen.require(data.sha(files['source/' + name]) == digest, f'Source snapshot mismatch: {name}')
    inputs, _, protocol, _ = data.from_files({n: files['inputs/' + n] for n in data.INPUT_FILES})
    truth = json.loads(files['evaluation/june_truth.json'])
    frozen.require(tuple(truth) == inputs.users and frozen.canonical_hash([[u, sorted(truth[u])] for u in inputs.users]) == data.TRUTH_HASH,
                   'Frozen June truth mismatch')
    rows = [json.loads(line) for line in files['results/per_user.jsonl'].splitlines()]
    frozen.require(files['results/per_user.csv'] == csv_bytes(list(rows[0]), rows), 'Per-user CSV/JSONL mismatch')
    frozen.require([(r['user_id'], r['method']) for r in rows] == [(u, m) for u in inputs.users for m in experiment.METHODS],
                   'Per-user matched coverage/order mismatch')
    prediction_rows = list(csv.DictReader(io.StringIO(files['results/predictions.csv'].decode())))
    predictions, expected_predictions = {}, []
    for uid in inputs.users:
        features = ranker.frequency_recency_scores(inputs.inputs[uid])
        predictions[uid] = {}
        for method in experiment.METHODS:
            selected = experiment.ranking(inputs.inputs[uid], features, method)
            predictions[uid][method] = selected
            expected_predictions.extend({'method': method, 'user_id': uid, 'rank': str(i), 'ISIN': isin} for i, isin in enumerate(selected, 1))
    frozen.require(prediction_rows == expected_predictions, 'Predictions differ from fixed component rankings')
    summary = json.loads(files['results/summary.json'])
    frozen.require(summary['protocol_hash'] == manifest['protocol_hash'] == protocol['protocol_hash'] == data.PROTOCOL_HASH
                   and summary['settings'] == manifest['settings'] == experiment.settings(), 'Protocol/settings mismatch')
    b_scores = {u: frozen.starter.ndcg10(predictions[u]['B'], set(truth[u])) for u in inputs.users}
    for row in rows:
        uid, method = row['user_id'], row['method']
        score = frozen.starter.ndcg10(predictions[uid][method], set(truth[uid]))
        frozen.require(row['relevant_count'] == len(truth[uid]) and row['ndcg_at_10'] == score
                       and row['b_ndcg_at_10'] == b_scores[uid] and row['difference_vs_b'] == score - b_scores[uid],
                       'Per-user original evaluator/difference mismatch')
    for method in experiment.METHODS:
        subset = [r for r in rows if r['method'] == method]
        frozen.require(summary['methods'][method]['metrics'] == frozen.starter.aggregate(subset), 'Aggregate metric mismatch')
        for key, selection in (('all_users', subset), ('nonempty_users', [r for r in subset if r['relevant_count']])):
            p = summary['methods'][method]['paired_vs_b'][key]
            delta = [r['difference_vs_b'] for r in selection]
            frozen.require((p['users'], p['improved_users'], p['worsened_users'], p['tied_users'])
                           == (len(selection), sum(v > 0 for v in delta), sum(v < 0 for v in delta), sum(v == 0 for v in delta)),
                           'Paired user comparison mismatch')
            ci = p['paired_bootstrap_95_ci']
            frozen.require(ci['replicates'] == 20000 and ci['seed'] == 2027 and ci['users'] == len(selection)
                           and ci['mean'] == p['mean_paired_difference_vs_b'] == sum(delta) / len(delta), 'Paired bootstrap contract mismatch')
    reference = json.loads(files['evaluation/archived_b_reference.json'])
    check = experiment.verify_original_b(summary, rows, predictions, reference, inputs.users)
    frozen.require(summary['verification'] == manifest['verification'] == check, 'B verification record mismatch')
    return {'verified': True, 'protocol_hash': data.PROTOCOL_HASH, 'source_commit': manifest['source']['implementation_commit'],
            'prediction_rows': len(prediction_rows), 'per_user_rows': len(rows), 'methods': summary['methods'],
            'execution': summary['execution'], 'verification': check}


def verify(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        frozen.require(len(names) == len(set(names)) and archive.testzip() is None, 'Results ZIP duplicates/CRC failure')
        result = verify_files({n: archive.read(n) for n in names})
    return dict(result, archive_path=str(path), archive_sha256=frozen.sha256_file(path), archive_bytes=Path(path).stat().st_size)


def run(c_archive, data_dir, output_dir, zip_path, invocation):
    output_dir, zip_path = Path(output_dir), Path(zip_path)
    receipt = zip_path.with_suffix('.manifest.json')
    checksum = Path(str(zip_path) + '.sha256')
    for path in (output_dir, zip_path, receipt, checksum):
        frozen.require(path.parent.is_dir() and not path.exists() and not path.resolve().is_relative_to(ROOT), 'Fresh external result destinations required')
    frozen.require(not zip_path.resolve().is_relative_to(output_dir.resolve()), 'Keep results archive outside its staging directory')
    wall, cpu = time.perf_counter(), time.process_time()
    source = provenance()
    started = time.perf_counter()
    inputs, input_files, protocol, truth, reference = experiment.load_development(c_archive, data_dir)
    load_seconds = time.perf_counter() - started
    result, rows, predictions, features = experiment.evaluate(inputs, truth)
    verification = experiment.verify_original_b(result, rows, predictions, reference, inputs.users)
    summary = {'status': 'MEASURED JUNE DEV100 B ABLATIONS', 'protocol_hash': data.PROTOCOL_HASH,
               'candidate_sha256': data.CANDIDATE_HASH, 'truth_sha256': data.TRUTH_HASH,
               'cutoff_exclusive': data.CUTOFF, 'evaluation_end_exclusive': data.END,
               'settings': experiment.settings(), **result, 'verification': verification,
               'execution': {'wall_seconds': time.perf_counter() - wall, 'process_cpu_seconds': time.process_time() - cpu,
                             'archived_input_and_june_truth_loading_wall_seconds': load_seconds,
                             'timing_scope': 'source verification, archive/data validation, feature extraction, rankings, evaluator, paired bootstraps and B parity; excludes serialization, ZIP creation and post-export validation',
                             'backend': 'CPU / Python standard library', 'python': platform.python_version(),
                             'platform': platform.platform(), 'gpu_calls': 0, 'llm_calls': 0, 'model_weight_downloads': 0}}
    files = {f'source/{name}': (ROOT / name).read_bytes() for name in SOURCES}
    files.update({f'inputs/{name}': value for name, value in input_files.items()})
    files['results/summary.json'] = json_bytes(summary)
    files['results/per_user.jsonl'] = shared.jsonl_bytes(rows)
    files['results/per_user.csv'] = csv_bytes(list(rows[0]), rows)
    files['results/predictions.csv'] = csv_bytes(['method', 'user_id', 'rank', 'ISIN'],
        ({'method': m, 'user_id': u, 'rank': i, 'ISIN': isin} for u in inputs.users for m in experiment.METHODS
         for i, isin in enumerate(predictions[u][m], 1)))
    files['results/feature_scores.jsonl'] = shared.jsonl_bytes([
        {'user_id': u, 'ISIN': isin, **values,
         'variant_scores': {m: experiment.component_scores(features[u], m)[isin] for m in experiment.METHODS}}
        for u in inputs.users for isin, values in features[u].items()])
    files['evaluation/june_truth.json'] = json_bytes({u: sorted(truth[u]) for u in inputs.users})
    files['evaluation/archived_b_reference.json'] = json_bytes(reference)
    files['REPORT.md'] = report(summary).encode('utf-8')
    manifest = {'status': summary['status'], 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'protocol_hash': data.PROTOCOL_HASH, 'candidate_sha256': data.CANDIDATE_HASH,
                'truth_sha256': data.TRUTH_HASH, 'original_archive_sha256': data.ARCHIVE_SHA256,
                'settings': summary['settings'], 'source': source, 'verification': verification,
                'invocation_command': invocation, 'artifact_sha256': {n: data.sha(v) for n, v in files.items()}}
    files['manifest.json'] = json_bytes(manifest)
    files['checksums.sha256'] = ''.join(f'{data.sha(files[n])}  {n}\n' for n in sorted(files)).encode()
    verify_files(files)
    output_dir.mkdir()
    for name, value in files.items():
        path = output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    with zipfile.ZipFile(zip_path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(output_dir / name, name)
    verified = verify(zip_path)
    checksum.write_text(verified['archive_sha256'] + '  ' + zip_path.name + '\n')
    receipt.write_bytes(json_bytes(dict(verified, staging_directory=str(output_dir),
                                      internal_manifest_sha256=data.sha(files['manifest.json']))))
    return dict(verified, machine_readable_receipt=str(receipt), checksum_file=str(checksum), staging_directory=str(output_dir))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'verify'))
    parser.add_argument('--zip-path', type=Path, required=True)
    for name in ('c-archive', 'data-dir', 'output-dir'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'verify':
        result = verify(args.zip_path)
    else:
        frozen.require(all(v is not None for v in (args.c_archive, args.data_dir, args.output_dir)), 'Provide development archive, dataset and fresh output directory')
        invocation = shlex.join([sys.executable, '-B', '-m', 'dev_b_ablation_artem.evaluate', *(sys.argv[1:] if argv is None else argv)])
        result = run(args.c_archive, args.data_dir, args.output_dir, args.zip_path, invocation)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()

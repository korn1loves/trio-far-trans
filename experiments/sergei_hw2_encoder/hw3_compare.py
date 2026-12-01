"""Evaluate the fixed-alpha control and compare the matched HW2/HW3 runs."""
import argparse
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

from . import encoder, run, runtime


def read_checkpoint(directory, manifest, prompts):
    with closing(sqlite3.connect((directory / 'responses.sqlite3').as_uri() + '?mode=ro',
                                 uri=True)) as db:
        config = json.loads(db.execute('SELECT value FROM configuration WHERE id=1').fetchone()[0])
        run.require(config['source'] == 'qwen'
                    and config['preparation'] == runtime.preparation_fingerprint(manifest),
                    'Checkpoint and manifest differ')
        return config, runtime.records(db, prompts)


def rankings(directory):
    result = {}
    for row in run.read_csv(directory / 'predictions.csv'):
        if row['method'] == 'custom':
            result.setdefault(row['user_id'], []).append(row['ISIN'])
    return result


def compare(directory, data, reference, phase2, phase3):
    started = perf_counter()
    manifest, prompts, mapping, histories = runtime.load_preparation(directory)
    old_manifest, old_prompts, old_mapping, old_histories = runtime.load_preparation(phase3)
    run.require((prompts, mapping, histories) == (old_prompts, old_mapping, old_histories)
                and all(manifest[key] == old_manifest[key] for key in old_manifest
                        if key != 'prepare_seconds'), 'HW2 preparation differs')
    current_config, current = read_checkpoint(directory, manifest, prompts)
    historical_config, historical = read_checkpoint(phase3, old_manifest, old_prompts)
    run.require(current_config.get('decoding') == manifest['decoding']
                and historical_config.get('decoding') is None
                and all(current_config[key] == historical_config[key]
                        for key in ('device', 'dtype', 'platform', 'python', 'versions')),
                'Historical free decoding environment differs')
    for folder, records in ((directory, current), (phase3, historical)):
        weights = runtime.starter_responses(manifest['protocol_hash'], mapping, histories, records)
        run.require((folder / 'llm_responses.jsonl').read_text(encoding='utf-8')
                    == ''.join(runtime.serialize(row) + '\n' for row in weights),
                    'Checkpoint and exported weights differ')

    fixed = directory / 'fixed-alpha'
    fixed.mkdir(exist_ok=False)
    weights = fixed / 'responses.jsonl'
    runtime.atomic_write(weights, ''.join(runtime.serialize({
        'user_id': uid, 'stage': 'encoder', 'protocol_hash': manifest['protocol_hash'],
        'history_weights': encoder.history_weights(recent, older, 0.50),
    }) + '\n' for uid, (recent, older) in histories.items()))
    subprocess.run([sys.executable, str(runtime.ROOT.parents[1] / 'starter' / 'starter.py'), 'run',
                    '--data-dir', str(data), '--output-dir', str(fixed),
                    '--cutoff', encoder.CUTOFF, '--horizon-days', str(encoder.HORIZON),
                    '--cohort', 'warm', '--max-users', str(encoder.COHORT_SIZE),
                    '--candidate-count', '50', '--stage', 'encoder',
                    '--responses', str(weights), '--on-invalid', 'error'], check=True)

    evaluation = directory / 'evaluation'
    metrics = run.verify_outputs(evaluation, reference)
    protocol = run.read_json(evaluation / 'protocol.json')
    run.require(protocol['protocol_hash'] == manifest['protocol_hash'], 'Evaluation protocol differs')
    users = protocol['users']
    nonempty = {row['user_id'] for row in run.read_csv(evaluation / 'per_user.csv')
                if row['method'] == 'custom' and int(row['relevant_count'])}
    active = set(mapping.values())
    groups = {'all': users, 'nonempty_truth': [uid for uid in users if uid in nonempty],
              'two_window': [uid for uid in users if uid in active],
              'two_window_nonempty': [uid for uid in users if uid in active & nonempty]}
    scores = runtime.per_user(evaluation, 'custom')
    top = rankings(evaluation)
    comparisons = {}
    for label, other in (('purchase_share', phase2), ('hw2_free', phase3 / 'evaluation'),
                         ('fixed_alpha', fixed)):
        other_metrics = run.verify_outputs(other, reference)
        other_scores = runtime.per_user(other, 'custom')
        other_top = rankings(other)
        comparisons[label] = {
            'metrics': other_metrics['methods']['custom'],
            'paired': {group: runtime.paired(scores, other_scores, cohort)
                       for group, cohort in groups.items()},
            'changed_top10': sum(top[uid] != other_top[uid] for uid in users),
            'changed_top10_same_ndcg': sum(top[uid] != other_top[uid]
                                          and scores[uid] == other_scores[uid] for uid in users),
        }
    transitions = {}
    for case, before in historical.items():
        key = f"{before['validation_status']}:{before['applied_alpha']} -> {current[case]['applied_alpha']}"
        transitions[key] = transitions.get(key, 0) + 1
    summary = {'protocol_hash': protocol['protocol_hash'], 'qwen_trie': metrics['methods']['custom'],
               'comparisons': comparisons, 'hw2_alpha_transitions': transitions,
               'fixed_control_and_comparison_seconds': perf_counter() - started}
    runtime.atomic_write(directory / 'comparison.json', json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('directory', 'data', 'reference', 'phase2', 'phase3'):
        parser.add_argument(arg, type=lambda value: Path(value).resolve())
    compare(**vars(parser.parse_args()))

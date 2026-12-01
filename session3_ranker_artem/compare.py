"""Paired failure analysis; diagnostics never repair or replace evaluated rankings."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from ranker_artem import adapter, ranker, runtime as original
from . import ablation, evidence, runtime


def diagnose(raw_response, candidate_ids):
    result = {'json_parse_error': False, 'not_array': False, 'wrong_length': False,
              'non_string_entries': 0, 'duplicate_extra_entries': 0, 'duplicate_ids': [],
              'out_of_candidate_entries': 0, 'out_of_candidate_ids': []}
    try:
        value = json.loads(raw_response)
    except (ValueError, TypeError):
        result['json_parse_error'] = True
        return result
    if not isinstance(value, list):
        result['not_array'] = True
        return result
    result['wrong_length'] = len(value) != 10
    strings = [item for item in value if isinstance(item, str)]
    counts = Counter(strings)
    result['non_string_entries'] = len(value) - len(strings)
    result['duplicate_ids'] = sorted(item for item, count in counts.items() if count > 1)
    result['duplicate_extra_entries'] = sum(count - 1 for count in counts.values())
    outside = [item for item in strings if item not in set(candidate_ids)]
    result['out_of_candidate_entries'] = len(outside)
    result['out_of_candidate_ids'] = sorted(set(outside))
    return result


def failure_summary(run, inputs):
    records = list(run.records.values())
    diagnostics = [diagnose(row['raw_response'], inputs[row['request']['user_id']].candidate_ids)
                   for row in records]
    return {'users': len(records), 'valid_outputs': sum(not row['fallback'] for row in records),
            'invalid_outputs': sum(row['fallback'] and row['inference_error'] is None for row in records),
            'inference_errors': sum(row['inference_error'] is not None for row in records),
            'fallback_count': sum(row['fallback'] for row in records),
            'fallback_rate': sum(row['fallback'] for row in records) / len(records),
            'responses_with_duplicate_isins': sum(bool(row['duplicate_ids']) for row in diagnostics),
            'duplicate_extra_entries': sum(row['duplicate_extra_entries'] for row in diagnostics),
            'responses_with_out_of_candidate_isins': sum(bool(row['out_of_candidate_ids']) for row in diagnostics),
            'out_of_candidate_entries': sum(row['out_of_candidate_entries'] for row in diagnostics),
            'unparseable_raw_outputs': sum(row['json_parse_error'] for row in diagnostics),
            'repairs': 0}


def score_change(delta):
    return 'better' if delta > 0 else 'worse' if delta < 0 else 'unchanged'


def build_comparison(bundle, c, d, *, test_only=False):
    expected_status = 'TEST ONLY' if test_only else 'COMPLETE'
    adapter.require(c.state['status'] == d.state['status'] == expected_status,
                    'Comparison requires completed measured C/D or explicitly TEST ONLY fixtures')
    adapter.require(d.state['experiment']['method'] == ablation.METHOD_D
                    and d.state['experiment']['reference_c_experiment_sha256'] == c.state['experiment_sha256']
                    and d.state['experiment']['reference_c_archive_sha256'] == c.report['archive_sha256'],
                    'D references a different C experiment/archive')
    adapter.require(d.state['experiment']['reference_c_backend_metadata'] == c.state['backend_metadata'],
                    'D reference backend mismatch')
    adapter.require(c.users == d.users == bundle.users, 'Paired user order mismatch')
    host_differences = {} if test_only else evidence.verify_backend(d.state['backend_metadata'], c.state['backend_metadata'])
    ablation.assert_cohort(bundle, c)
    common = set(adapter.BASELINE_METHODS) | {ranker.CONTROL_A, ranker.CONTROL_B}
    adapter.require(all(c.metrics[name] == d.metrics[name] for name in common), 'Classical controls changed')
    rows = []
    for uid in bundle.users:
        item = bundle.inputs[uid]
        adapter.require(c.candidates[uid] == d.candidates[uid], 'Paired candidates/features changed')
        ablation.assert_prompt_pair(item, c.prompts[uid], d.prompts[uid])
        left, right = c.records[uid], d.records[uid]
        truth = bundle.truth.get(uid, set()) & set(bundle.protocol['eligible_assets'])
        c_score = adapter.starter.ndcg10(left['ranking'], truth)
        d_score = adapter.starter.ndcg10(right['ranking'], truth)
        intersection = len(set(left['ranking']) & set(right['ranking']))
        both_valid = not left['fallback'] and not right['fallback']
        baseline = ranker.control_a(item)
        rows.append({'user_id': uid, 'relevant_count': len(truth),
                     'truth_in_top50': len(truth & set(item.candidate_ids)),
                     'a_ndcg_at_10': adapter.starter.ndcg10(baseline, truth),
                     'b_ndcg_at_10': adapter.starter.ndcg10(ranker.control_b(item), truth),
                     'c_ndcg_at_10': c_score, 'd_ndcg_at_10': d_score,
                     'd_minus_c': d_score - c_score, 'score_change': score_change(d_score - c_score),
                     'both_valid': both_valid,
                     'validity_transition': f"C_{'invalid' if left['fallback'] else 'valid'}_D_{'invalid' if right['fallback'] else 'valid'}",
                     'c_fallback': left['fallback'], 'd_fallback': right['fallback'],
                     'c_inference_error': left['inference_error'], 'd_inference_error': right['inference_error'],
                     'c_d_ranking_equal': left['ranking'] == right['ranking'],
                     'top10_overlap_count': intersection, 'top10_overlap_fraction': intersection / 10,
                     'top10_jaccard': intersection / (20 - intersection),
                     'c_equals_a': left['ranking'] == baseline, 'd_equals_a': right['ranking'] == baseline,
                     'c_valid_equals_a': not left['fallback'] and left['ranking'] == baseline,
                     'd_valid_equals_a': not right['fallback'] and right['ranking'] == baseline,
                     'c_ranking': left['ranking'], 'd_ranking': right['ranking'],
                     'c_diagnostics': diagnose(left['raw_response'], item.candidate_ids),
                     'd_diagnostics': diagnose(right['raw_response'], item.candidate_ids),
                     'c_input_tokens': left['generation'].get('input_tokens'),
                     'd_input_tokens': right['generation'].get('input_tokens'),
                     'c_output_tokens': left['generation'].get('output_tokens'),
                     'd_output_tokens': right['generation'].get('output_tokens'),
                     'c_generation_seconds': left['generation'].get('seconds'),
                     'd_generation_seconds': right['generation'].get('seconds')})
    nonempty = [row for row in rows if row['relevant_count']]
    both_valid = [row for row in rows if row['both_valid']]
    metrics = {name: c.metrics[name] for name in sorted(common)}
    metrics[ranker.METHOD_C] = c.metrics[ranker.METHOD_C]
    metrics[ablation.METHOD_D] = d.metrics[ablation.METHOD_D]

    def changes(subset):
        return {name: sum(row['score_change'] == name for row in subset)
                for name in ('better', 'worse', 'unchanged')}

    def example(predicate):
        return next((row['user_id'] for row in rows if predicate(row)), None)

    total_truth = sum(row['relevant_count'] for row in rows)
    report = {'status': 'TEST ONLY' if test_only else 'MEASURED',
              'note': 'Development results; fallback-inclusive. Diagnostics never change evaluated rankings.',
              'protocol_hash': bundle.protocol['protocol_hash'],
              'canonical_ordered_candidate_sha256': adapter.candidate_list_hash(bundle.users, bundle.inputs),
              'non_name_features_sha256': ablation.non_name_features_hash(bundle.users, bundle.inputs),
              'truth_sha256': ablation.truth_hash(bundle), 'users': len(rows),
              'nonempty_truth_users': len(nonempty), 'empty_truth_users': len(rows) - len(nonempty),
              'c_experiment_sha256': c.state['experiment_sha256'],
              'd_experiment_sha256': d.state['experiment_sha256'],
              'methods': metrics,
              'paired_d_minus_c_all': sum(row['d_minus_c'] for row in rows) / len(rows),
              'paired_d_minus_c_nonempty': sum(row['d_minus_c'] for row in nonempty) / len(nonempty),
              'changes_all': changes(rows), 'changes_nonempty': changes(nonempty),
              'both_valid_users': len(both_valid), 'both_valid_changes': changes(both_valid),
              'validity_transitions': {key: sum(row['validity_transition'] == key for row in rows)
                                       for key in ('C_valid_D_valid', 'C_valid_D_invalid',
                                                   'C_invalid_D_valid', 'C_invalid_D_invalid')},
              'equal_top10_users': sum(row['c_d_ranking_equal'] for row in rows),
              'both_valid_equal_top10_users': sum(row['c_d_ranking_equal'] for row in both_valid),
              'mean_top10_overlap_fraction': sum(row['top10_overlap_fraction'] for row in rows) / len(rows),
              'valid_unchanged_vs_a': {letter: sum(row[f'{letter}_valid_equals_a'] for row in rows) for letter in ('c', 'd')},
              'failures': {'C': failure_summary(c, bundle.inputs), 'D': failure_summary(d, bundle.inputs)},
              'coverage': {'relevant_user_asset_pairs': total_truth,
                           'covered_pairs': sum(row['truth_in_top50'] for row in rows),
                           'micro': sum(row['truth_in_top50'] for row in rows) / total_truth,
                           'macro_nonempty': sum(row['truth_in_top50'] / row['relevant_count'] for row in nonempty) / len(nonempty),
                           'nonempty_users_with_relevant_candidates': sum(row['truth_in_top50'] > 0 for row in nonempty)},
              'nonempty_user_ids_in_protocol_order': [row['user_id'] for row in nonempty],
              'examples_first_in_protocol_order': {
                  'both_valid_better': example(lambda row: row['both_valid'] and row['d_minus_c'] > 0),
                  'both_valid_worse': example(lambda row: row['both_valid'] and row['d_minus_c'] < 0),
                  'both_valid_nonempty_unchanged': example(lambda row: row['both_valid'] and row['relevant_count'] and row['d_minus_c'] == 0),
                  'invalid_either': example(lambda row: row['c_fallback'] or row['d_fallback']),
                  'manual_nonempty_changed_both_valid': example(lambda row: row['both_valid'] and row['relevant_count'] and not row['c_d_ranking_equal'])},
              'host_differences_from_c': host_differences,
              'runtime': {letter: {key: run.state.get(key) for key in
                                   ('input_tokens', 'output_tokens', 'summed_generation_seconds', 'actual_model_calls', 'timing_scope')}
                          for letter, run in (('C', c), ('D', d))},
              'evidence': {'C': c.report, 'D': d.report}}
    return report, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--baseline-dir', type=Path, default=adapter.DEFAULT_BASELINE)
    parser.add_argument('--c-archive', type=Path, required=True)
    parser.add_argument('--d-output', type=Path, required=True, help='Completed genuinely measured D directory')
    parser.add_argument('--output-dir', type=Path, required=True, help='Fresh ignored comparison directory')
    args = parser.parse_args(argv)
    output_dir = runtime.fresh_output(args.output_dir)
    bundle = adapter.load_experiment(args.data_dir, args.baseline_dir)
    c = evidence.load_c(bundle, args.c_archive)
    d = evidence.verify_run(bundle, args.d_output, method=ablation.METHOD_D)
    runtime.verify_inventory(args.d_output)
    report, rows = build_comparison(bundle, c, d)
    output_dir.mkdir(parents=True, exist_ok=False)
    original.atomic_json(output_dir / 'comparison.json', report)
    with (output_dir / 'paired_per_user.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    scalar_keys = [key for key, value in rows[0].items() if not isinstance(value, (list, dict))]
    ranker.write_csv(output_dir / 'paired_per_user.csv', scalar_keys,
                     ({key: row[key] for key in scalar_keys} for row in rows))
    runtime.write_inventory(output_dir)
    adapter.starter.print_summary({'methods': report['methods'], 'protocol_hash': report['protocol_hash'],
                                  'excluded_rows': bundle.excluded_rows, 'custom_failures': [], 'note': report['note']})
    print('Paired D-C:', f"{report['paired_d_minus_c_all']:.4f}", '(all users);',
          f"{report['paired_d_minus_c_nonempty']:.4f}", '(nonempty)')
    return report


if __name__ == '__main__':
    main()

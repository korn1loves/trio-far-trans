"""Only candidate name values change; the original HW2 builder stays untouched."""
from __future__ import annotations

from dataclasses import asdict, replace
import json

from ranker_artem import adapter, ranker


METHOD_D = 'qwen3_1_7b_latest_buy_name_masked'
VARIANT = {'component': 'candidate_as_of_name', 'replacement': 'unknown'}


def masked_input(item):
    return replace(item, candidates=tuple(replace(candidate, name='unknown')
                                          for candidate in item.candidates))


def build_prompt(item):
    """Delegate all instructions and serialization to the frozen C implementation."""
    return ranker.build_prompt(masked_input(item))


def assert_prompt_pair(item, c_prompt, d_prompt):
    adapter.require(c_prompt == ranker.build_prompt(item), 'Original C prompt mismatch')
    adapter.require(d_prompt == build_prompt(item), 'Name-masked D prompt mismatch')
    c_instructions, c_json = c_prompt.split('\n', 1)
    d_instructions, d_json = d_prompt.split('\n', 1)
    adapter.require(c_instructions == d_instructions, 'Original instructions changed')
    c, d = json.loads(c_json), json.loads(d_json)
    adapter.require(len(c['candidate_assets']) == len(d['candidate_assets']) == 50,
                    'Require all 50 candidates')
    for left, right in zip(c['candidate_assets'], d['candidate_assets']):
        adapter.require(right['as_of_name'] == 'unknown', 'Unmasked name')
        right['as_of_name'] = left['as_of_name']
    adapter.require(c == d, 'Non-name prompt features changed')
    informative = any(candidate.name != 'unknown' for candidate in item.candidates)
    adapter.require((c_prompt != d_prompt) == informative, 'Prompt hash treatment mismatch')


def non_name_features_hash(users, inputs):
    records = []
    for uid in users:
        candidates = [{key: value for key, value in asdict(candidate).items() if key != 'name'}
                      for candidate in inputs[uid].candidates]
        records.append([uid, inputs[uid].cutoff, candidates])
    return adapter.canonical_hash(records)


def truth_hash(bundle):
    """Evaluation-only provenance; never included in the model prompt."""
    return adapter.canonical_hash([[uid, sorted(bundle.truth.get(uid, set()))]
                                   for uid in bundle.users])


def assert_cohort(bundle, reference):
    adapter.require(reference.users == bundle.users, 'Reference user IDs/order mismatch')
    adapter.require(reference.state['baseline_protocol'] == bundle.protocol,
                    'Reference protocol/universe mismatch')
    adapter.require(reference.report['truth_sha256'] == truth_hash(bundle), 'Reference truth labels mismatch')
    changed = 0
    for uid in bundle.users:
        item = bundle.inputs[uid]
        d = build_prompt(item)
        assert_prompt_pair(item, reference.prompts[uid], d)
        adapter.require(reference.candidates[uid] == adapter.candidate_record(uid, item),
                        'Reference historical candidate fields/order mismatch')
        changed += reference.prompts[uid] != d
    return {'users': len(bundle.users), 'candidate_count_each': 50,
            'same_user_and_candidate_order': True, 'same_non_name_features': True,
            'same_instructions': True, 'changed_prompt_users': changed,
            'non_name_features_sha256': non_name_features_hash(bundle.users, bundle.inputs),
            'truth_sha256': truth_hash(bundle),
            'canonical_ordered_candidate_sha256': adapter.candidate_list_hash(bundle.users, bundle.inputs),
            'protocol_hash': bundle.protocol['protocol_hash']}

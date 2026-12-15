"""Original F SHA-256 algorithm with only permutation seed changed."""
from __future__ import annotations

import copy
import hashlib
import json

from ranker_artem import adapter as frozen, ranker
from final_ranker_artem import runtime as shared
from dev_model_e_artem import data
from dev_position_f_artem import design as original

ARMS = ('F2', 'F3')
SEEDS = {'F2': 2028, 'F3': 2029}
DOMAIN = original.DOMAIN
REFERENCE_SHA256 = 'ebdc273fccb9c8cc7502e3b0276ecc1328e511bc6f9cfa889b807b75d141bae8'
STATUS = 'PREPARED / F2 AND F3 NOT RUN'


def permutation(uid, item, seed):
    # Byte-for-byte original serialization/key/tie-break; no PRNG or global mutation.
    def key(index):
        value = json.dumps([DOMAIN, seed, uid, index, item.candidate_ids[index]],
                           ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        return hashlib.sha256(value).digest(), index
    return sorted(range(len(item.candidates)), key=key)


def presentation(uid, item, canonical_prompt, arm):
    frozen.require(arm in ARMS and canonical_prompt.encode('utf-8') == ranker.build_prompt(item).encode('utf-8'),
                   'Require exact archived canonical prompt and F2/F3 arm')
    indices = permutation(uid, item, SEEDS[arm])
    frozen.require(len(item.candidates) == 50 and sorted(indices) == list(range(50)), 'Exactly 50 candidates required')
    instructions, raw = canonical_prompt.split('\n', 1)
    canonical = json.loads(raw)
    payload = copy.deepcopy(canonical)
    payload['candidate_assets'] = [canonical['candidate_assets'][i] for i in indices]
    prompt = instructions + '\n' + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    frozen.require({k: v for k, v in payload.items() if k != 'candidate_assets'}
                   == {k: v for k, v in canonical.items() if k != 'candidate_assets'}, 'Non-order payload difference')
    frozen.require(sorted(payload['candidate_assets'], key=lambda c: c['ISIN'])
                   == sorted(canonical['candidate_assets'], key=lambda c: c['ISIN']), 'Candidate attributes changed')
    return prompt, indices


def make_job(inputs, prompts, reference, source, arm):
    frozen.require(arm in ARMS and inputs.kind in ('DEV E', 'DEV F', 'TEST ONLY'), 'Only F2/F3 development jobs accepted')
    frozen.require(tuple(inputs.inputs) == tuple(prompts) == inputs.users, 'Matched user order required')
    frozen.require(all(len(set(inputs.inputs[u].candidate_ids)) == 50
                       and set(inputs.inputs[u].candidate_ids) <= set(inputs.eligible) for u in inputs.users),
                   'Require 50 unique eligible candidates per user')
    if inputs.kind == 'TEST ONLY':
        frozen.require(all(u.startswith('SYNTHETIC-') for u in inputs.users), 'Synthetic users required')
    else:
        frozen.require(len(inputs.users) == len(set(inputs.users)) == 100
                       and frozen.candidate_list_hash(inputs.users, inputs.inputs) == data.CANDIDATE_HASH,
                       'Only original June Dev100 accepted')
        frozen.require(source['reference_results_sha256'] == REFERENCE_SHA256, 'Completed F reference required')
    values = {u: presentation(u, inputs.inputs[u], prompts[u], arm) for u in inputs.users}
    canonical = shared.Inputs(inputs.users, inputs.inputs, inputs.eligible,
                              'TEST ONLY' if inputs.kind == 'TEST ONLY' else 'DEV F', inputs.candidate_identity)
    policy = dict(original.POLICY, permutation_seed=SEEDS[arm],
                  algorithm=original.POLICY['algorithm'].replace('2026', str(SEEDS[arm])))
    details = {'schema_version': 1, 'arm': arm, 'execution_kind': canonical.kind, 'source': source,
               'users': list(inputs.users), 'canonical_candidate_sha256': frozen.candidate_list_hash(inputs.users, inputs.inputs),
               'presentation_policy': policy, 'permutations': {u: v[1] for u, v in values.items()},
               'prompt_sha256_in_user_order': [data.sha(v[0].encode('utf-8')) for v in values.values()],
               'settings': shared.MODEL_SETTINGS, 'reference_sha256': frozen.canonical_hash(reference),
               'fallback': 'ORIGINAL canonical Latest Buy Top-10; never presented first ten',
               'benchmark': 'Frequency-Recency B frozen; June development only'}
    manifest = {'status': 'TEST ONLY' if canonical.kind == 'TEST ONLY' else STATUS,
                'created_at_utc': shared.utc(), 'experiment': details,
                'experiment_sha256': frozen.canonical_hash(details), 'model_calls': 0, 'tokenization_performed': False}
    return shared.Job(canonical, {u: v[0] for u, v in values.items()}, manifest, reference)


def permutation_records(inputs):
    return [{'arm': a, 'seed': SEEDS[a], 'user_id': u,
             'presented_to_canonical_zero_based': permutation(u, inputs.inputs[u], SEEDS[a]),
             'canonical_ids': list(inputs.inputs[u].candidate_ids),
             'presented_ids': [inputs.inputs[u].candidate_ids[i] for i in permutation(u, inputs.inputs[u], SEEDS[a])]}
            for a in ARMS for u in inputs.users]

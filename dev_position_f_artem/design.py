"""Frozen SHA-256 permutations; canonical RankerInput is never reordered."""
from __future__ import annotations

import copy
import hashlib
import json

from ranker_artem import adapter as frozen, ranker
from final_ranker_artem import runtime as shared, sampling
from dev_model_e_artem import data

ARMS = ('C_matched', 'F_shuffled')
PERMUTATION_SEED = 2026
DOMAIN = 'trio-artem-experiment-f-position-v1'
POLICY = {'domain': DOMAIN, 'permutation_seed': PERMUTATION_SEED,
          'algorithm': 'sort canonical indices by SHA256(UTF8 compact JSON [domain,2026,user_id,index,ISIN]); index breaks hash ties',
          'index_base': 0, 'generation_seed': 42, 'permutations_per_user': 1,
          'selection': 'frozen before inference; no alternative permutations'}


def permutation(uid, item):
    def key(index):
        value = json.dumps([DOMAIN, PERMUTATION_SEED, uid, index, item.candidate_ids[index]],
                           ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        return hashlib.sha256(value).digest(), index
    return sorted(range(len(item.candidates)), key=key)


def presentation(uid, item, canonical_prompt, arm):
    frozen.require(arm in ARMS and canonical_prompt.encode('utf-8') == ranker.build_prompt(item).encode('utf-8'),
                   'Require exact archived canonical prompt')
    indices = list(range(50)) if arm == ARMS[0] else permutation(uid, item)
    frozen.require(len(item.candidates) == 50 and sorted(indices) == list(range(50)), 'Exactly 50 candidates required')
    instructions, raw = canonical_prompt.split('\n', 1)
    original = json.loads(raw)
    payload = copy.deepcopy(original)
    payload['candidate_assets'] = [original['candidate_assets'][i] for i in indices]
    prompt = instructions + '\n' + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    frozen.require({k: v for k, v in payload.items() if k != 'candidate_assets'}
                   == {k: v for k, v in original.items() if k != 'candidate_assets'}, 'Non-order payload difference')
    frozen.require(sorted(payload['candidate_assets'], key=lambda c: c['ISIN'])
                   == sorted(original['candidate_assets'], key=lambda c: c['ISIN']), 'Candidate attributes changed')
    if arm == ARMS[0]:
        frozen.require(prompt.encode('utf-8') == canonical_prompt.encode('utf-8'), 'Control prompt byte parity failed')
    return prompt, indices


def make_job(inputs, canonical_prompts, reference, source, arm):
    frozen.require(arm in ARMS, 'Unknown arm')
    frozen.require(inputs.kind in ('DEV E', 'DEV F', 'TEST ONLY'), 'No official-data inputs accepted')
    frozen.require(tuple(inputs.inputs) == tuple(canonical_prompts) == inputs.users, 'Matched user order required')
    frozen.require(all(len(set(inputs.inputs[u].candidate_ids)) == 50
                       and set(inputs.inputs[u].candidate_ids) <= set(inputs.eligible) for u in inputs.users),
                   'Ten unique eligible candidates must be validatable from 50 unique inputs')
    if inputs.kind == 'TEST ONLY':
        frozen.require(all(u.startswith('SYNTHETIC-') for u in inputs.users), 'Synthetic users required')
    else:
        frozen.require(len(inputs.users) == 100 and len(set(inputs.users)) == 100
                       and frozen.candidate_list_hash(inputs.users, inputs.inputs) == data.CANDIDATE_HASH,
                       'Only original Dev100 cohort accepted')
    values = {u: presentation(u, inputs.inputs[u], canonical_prompts[u], arm) for u in inputs.users}
    # Canonical data is deliberately distinct from the prompt's presented order.
    canonical = shared.Inputs(inputs.users, inputs.inputs, inputs.eligible,
                              'TEST ONLY' if inputs.kind == 'TEST ONLY' else 'DEV F', inputs.candidate_identity)
    details = {'schema_version': 1, 'arm': arm, 'execution_kind': canonical.kind, 'source': source,
               'users': list(inputs.users), 'canonical_candidate_sha256': frozen.candidate_list_hash(inputs.users, inputs.inputs),
               'presentation_policy': POLICY, 'permutations': {u: v[1] for u, v in values.items()},
               'prompt_sha256_in_user_order': [data.sha(v[0].encode('utf-8')) for v in values.values()],
               'settings': shared.MODEL_SETTINGS, 'reference_sha256': frozen.canonical_hash(reference),
               'fallback': 'ORIGINAL canonical Latest Buy Top-10 in BOTH arms',
               'benchmark': 'Frequency-Recency B frozen; F is development-only'}
    manifest = {'status': 'TEST ONLY' if canonical.kind == 'TEST ONLY' else 'PREPARED / F NOT RUN',
                'created_at_utc': shared.utc(), 'experiment': details,
                'experiment_sha256': frozen.canonical_hash(details), 'model_calls': 0, 'tokenization_performed': False}
    return shared.Job(canonical, {u: v[0] for u, v in values.items()}, manifest, reference)


def permutation_records(inputs):
    return [{'user_id': u, 'presented_to_canonical_zero_based': permutation(u, inputs.inputs[u]),
             'canonical_ids': list(inputs.inputs[u].candidate_ids),
             'presented_ids': [inputs.inputs[u].candidate_ids[i] for i in permutation(u, inputs.inputs[u])]}
            for u in inputs.users]

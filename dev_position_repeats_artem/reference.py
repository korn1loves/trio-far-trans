"""Validate the immutable completed matched-F archive without model inference."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import zipfile

from ranker_artem import adapter as frozen
from final_ranker_artem import checkpoints as cp
from dev_model_e_artem import data
from dev_position_f_artem import design as old_design, runtime as old_runtime
from . import design

F_COMMIT = 'be2f35f13b1e7b768317b2b150c6deb22cc3ee5f'


def verify(raw, inputs, prompts, historical_reference, evaluation):
    frozen.require(data.sha(raw) == design.REFERENCE_SHA256, 'Completed F reference SHA-256 mismatch')
    truth = evaluation['truth']
    frozen.require(evaluation['users'] == list(inputs.users) and evaluation['protocol_hash'] == data.PROTOCOL_HASH
                   and evaluation['truth_sha256'] == data.TRUTH_HASH
                   and frozen.canonical_hash([[u, sorted(truth[u])] for u in inputs.users]) == data.TRUTH_HASH
                   and len(inputs.users) == 100 and sum(bool(truth[u]) for u in inputs.users) == 11,
                   'Exact June Dev100 truth required')
    records, summaries, metadata, experiments = {}, {}, {}, {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive, tempfile.TemporaryDirectory(prefix='VERIFY_DEV_F_REFERENCE_') as tmp:
        names = archive.namelist()
        frozen.require(len(names) == len(set(names)) and archive.testzip() is None, 'Reference CRC/duplicate failure')
        for name in names:
            cp.safe_name(name)
            frozen.require(name.split('/')[0] in (*old_design.ARMS, 'comparison'), 'Unexpected reference scope')
        for old_arm, label, valid in (('C_matched', 'C_matched', 83), ('F_shuffled', 'F1', 74)):
            saved = json.loads(archive.read(f'{old_arm}/preparation_manifest.json'))
            source = saved['experiment']['source']
            frozen.require(source['implementation_commit'] == F_COMMIT, 'Wrong completed F implementation')
            job = old_design.make_job(inputs, prompts, historical_reference, source, old_arm)
            frozen.require(job.manifest['experiment'] == saved['experiment'] and job.digest == saved['experiment_sha256'],
                           'Reference original F design mismatch')
            job.manifest = saved
            directory = Path(tmp) / old_arm
            for name in names:
                if name.startswith(old_arm + '/'):
                    path = Path(tmp) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.read(name))
            state, report, rows = old_runtime.verify_complete(job, directory)
            frozen.require(state['summary']['valid_response_count'] == valid
                           and sum(not r['fallback'] for r in rows.values()) == valid
                           and state['summary']['fallback_count'] == 100 - valid, 'Reference validity counts mismatch')
            records[label], summaries[label], metadata[label], experiments[label] = rows, state['summary'], report['backend_metadata'], saved['experiment']
        frozen.require(metadata['C_matched'] == metadata['F1'], 'Reference arms used different backends')
        scores = {a: sum(frozen.starter.ndcg10(r['ranking'], set(truth[u])) for u, r in rows.items()) / 100
                  for a, rows in records.items()}
        comparison = json.loads(archive.read('comparison/comparison.json'))
        for label, old_arm in (('C_matched', 'C_matched'), ('F1', 'F_shuffled')):
            frozen.require(scores[label] == comparison['arms'][old_arm]['served_including_canonical_fallback']['ndcg_at_10'],
                           'Reference score recomputation mismatch')
        frozen.require(scores['C_matched'] == data.C_SCORE and abs(scores['F1'] - .013304) < 1e-6,
                       'Unexpected completed reference scores')
    return {'records': records, 'summaries': summaries, 'backend_metadata': metadata['C_matched'],
            'experiments': experiments, 'scores': scores, 'sha256': design.REFERENCE_SHA256}

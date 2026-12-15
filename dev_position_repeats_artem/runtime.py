"""F2/F3-only gates around the unchanged audited F durable execution engine."""
from __future__ import annotations

import json
from pathlib import Path

from ranker_artem import adapter as frozen
from final_ranker_artem import checkpoints as cp, runtime as shared
from dev_model_e_artem import data
from dev_position_f_artem import runtime as original
from . import design

ROOT = Path(__file__).resolve().parents[1]
CONFIRMATION = 'RUN DEV100 POSITION REPEATS F2 F3'
separate_paths = original.separate_paths
restore = original.restore


def require_job(job):
    frozen.require(job.manifest['experiment']['arm'] in design.ARMS
                   and job.data.kind in ('DEV F', 'TEST ONLY'), 'Only F2/F3 execution permitted; C and F1 are archive-only')


def load_job(root, arm):
    root = Path(root)
    inputs, prompts, _, reference = data.load_inputs(root / 'inputs')
    saved = json.loads((root / f'prepared/{arm}/preparation_manifest.json').read_bytes())
    source = saved['experiment']['source']
    for name, digest in source['source_sha256'].items():
        frozen.require(frozen.sha256_file(root / cp.safe_name(name)) == digest, f'Repeats source changed: {name}')
    frozen.require(frozen.sha256_file(root / 'reference/Artem_Dev100_Position_F_RESULTS.zip') == design.REFERENCE_SHA256,
                   'Reference results changed')
    job = design.make_job(inputs, prompts, reference, source, arm)
    frozen.require(saved['experiment'] == job.manifest['experiment'] and saved['experiment_sha256'] == job.digest,
                   'Repeats preparation identity mismatch')
    frozen.require((root / f'prepared/{arm}/prompts.jsonl').read_bytes() == shared.jsonl_bytes(shared.prompt_records(job))
                   and (root / 'prepared/permutations.jsonl').read_bytes() == shared.jsonl_bytes(design.permutation_records(inputs)),
                   'Frozen repeat prompts/permutations changed')
    job.manifest = saved
    return job


def initialize(job, directory):
    require_job(job)
    expected = f"dev100_position_repeats_{job.manifest['experiment']['arm']}"
    frozen.require(Path(directory).name == expected if job.data.kind == 'DEV F'
                   else Path(directory).name.startswith('TEST_ONLY_REPEATS'), 'Independent named repeat directory required')
    return shared.initialize(job, directory)


def load_backend(job, report_path, *, confirmation):
    require_job(job)
    frozen.require(confirmation == CONFIRMATION, 'Explicit repeats model-loading approval required; G/H have priority')
    return original.load_backend(job, report_path, confirmation=original.CONFIRMATION)


def save_preflight(job, *args):
    require_job(job)
    return original.save_preflight(job, *args)


def preflight(job, *args):
    require_job(job)
    return original.preflight(job, *args)


def inspect(job, directory):
    require_job(job)
    return original.inspect(job, directory)


def verify_complete(job, directory):
    require_job(job)
    return original.verify_complete(job, directory)


def execute(job, directory, store, backend, *, confirmation):
    require_job(job)
    frozen.require(confirmation == ('TEST ONLY' if job.data.kind == 'TEST ONLY' else CONFIRMATION),
                   'Explicit repeats inference confirmation required; G/H have priority')
    # No engine fork: canonical validation/fallback, per-call resolution verification,
    # durable attempt-before-call publication, uncertain-attempt rejection, no retries.
    return original.execute(job, directory, store, backend,
                            confirmation='TEST ONLY' if job.data.kind == 'TEST ONLY' else original.CONFIRMATION)

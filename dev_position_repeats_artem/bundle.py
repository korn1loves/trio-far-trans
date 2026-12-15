"""CPU-only preparation and strict verification of the F2/F3 Colab transfer."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile

from ranker_artem import adapter as frozen
from final_ranker_artem import checkpoints as cp, runtime as shared
from dev_model_e_artem import data
from dev_position_f_artem import bundle as old_bundle
from . import design, reference, runtime

ORIGINAL_BUNDLE_SHA256 = '1bb29dfbb3e189af52479f42b987ae69dea6162a654e6f0f3fa8bb18cbd251cf'
B_COMMIT = '43466d79cee2ea88383e80f1bb21fce1ccc121c8'
OWN = ('__init__.py', 'audit.py', 'design.py', 'reference.py', 'runtime.py', 'evaluate.py', 'bundle.py',
       'notebook.py', 'test_repeats.py', 'README.md', 'VALIDATION.md')
SOURCES = tuple('dev_position_repeats_artem/' + n for n in OWN) + old_bundle.SOURCES
REFERENCE_PATH = 'reference/Artem_Dev100_Position_F_RESULTS.zip'
MEMBERS = {*SOURCES, *(f'inputs/{n}' for n in data.INPUT_FILES), 'evaluation/development.json',
           'prepared/permutations.jsonl', REFERENCE_PATH, 'bundle_manifest.json',
           'dev_position_repeats_artem/Colab_Repeats.ipynb',
           *(f'prepared/{a}/{n}' for a in design.ARMS for n in ('preparation_manifest.json', 'prompts.jsonl'))}


def read_zip(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        frozen.require(len(names) == len(set(names)) and archive.testzip() is None, 'ZIP duplicate/CRC failure')
        for name in names:
            cp.safe_name(name)
        return {n: archive.read(n) for n in names}


def provenance(evaluation):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(runtime.ROOT), *args])
    commit = git('rev-parse', 'HEAD').decode().strip()
    for ancestor in (reference.F_COMMIT, B_COMMIT):
        git('merge-base', '--is-ancestor', ancestor, commit)
    hashes = {}
    for name in SOURCES:
        digest = frozen.sha256_file(runtime.ROOT / name)
        frozen.require(data.sha(git('show', f'{commit}:{name}')) == digest, f'Commit intended repeats source before packaging: {name}')
        hashes[name] = digest
    return {'implementation_commit': commit, 'audited_checkpoints': [reference.F_COMMIT, B_COMMIT],
            'source_sha256': hashes, 'evaluation_sha256': data.sha(evaluation),
            'reference_results_sha256': design.REFERENCE_SHA256, 'original_f_bundle_sha256': ORIGINAL_BUNDLE_SHA256}


def verify_files(files):
    frozen.require(set(files) == MEMBERS, 'Unexpected/missing repeats bundle members')
    manifest = json.loads(files['bundle_manifest.json'])
    frozen.require(manifest['status'] == design.STATUS and set(manifest['sha256']) == MEMBERS - {'bundle_manifest.json'},
                   'Repeats manifest coverage/status mismatch')
    for name, value in files.items():
        cp.safe_name(name)
        if name != 'bundle_manifest.json':
            frozen.require(data.sha(value) == manifest['sha256'][name], f'Repeats bundle checksum mismatch: {name}')
    inputs, prompts, _, historical = data.from_files({n: files[f'inputs/{n}'] for n in data.INPUT_FILES})
    evaluation = json.loads(files['evaluation/development.json'])
    completed = reference.verify(files[REFERENCE_PATH], inputs, prompts, historical, evaluation)
    frozen.require(files['prepared/permutations.jsonl'] == shared.jsonl_bytes(design.permutation_records(inputs)),
                   'Repeat permutations mismatch')
    jobs = {}
    for arm in design.ARMS:
        saved = json.loads(files[f'prepared/{arm}/preparation_manifest.json'])
        source = saved['experiment']['source']
        frozen.require(set(source['source_sha256']) == set(SOURCES)
                       and source['reference_results_sha256'] == design.REFERENCE_SHA256
                       and source['original_f_bundle_sha256'] == ORIGINAL_BUNDLE_SHA256
                       and source['evaluation_sha256'] == data.sha(files['evaluation/development.json']), 'Repeats source inventory mismatch')
        for name, digest in source['source_sha256'].items():
            frozen.require(data.sha(files[name]) == digest, f'Bundled source changed: {name}')
        # All original dependencies must be the exact bytes used in completed F.
        for name, digest in completed['experiments']['C_matched']['source']['source_sha256'].items():
            frozen.require(data.sha(files[name]) == digest, f'Original F dependency changed: {name}')
        job = design.make_job(inputs, prompts, historical, source, arm)
        frozen.require(saved['experiment'] == job.manifest['experiment'] and saved['experiment_sha256'] == job.digest
                       and files[f'prepared/{arm}/prompts.jsonl'] == shared.jsonl_bytes(shared.prompt_records(job)),
                       'Repeat prepared design/prompt mismatch')
        jobs[arm] = job
    frozen.require(jobs['F2'].manifest['experiment']['source'] == jobs['F3'].manifest['experiment']['source'], 'Repeat source mismatch')
    frozen.require(manifest['source_commit'] == source['implementation_commit'], 'Manifest/source commit mismatch')
    from .notebook import notebook_bytes
    frozen.require(files['dev_position_repeats_artem/Colab_Repeats.ipynb'] == notebook_bytes(), 'Notebook differs from source generator')
    return {'verified': True, 'status': design.STATUS, 'users': 100, 'nonempty_truth_users': 11,
            'candidate_count': 50, 'seeds': design.SEEDS, 'actual_model_calls': 0,
            'reference_results_sha256': completed['sha256'], 'reference_ndcg_at_10': completed['scores'],
            'permutations_sha256': data.sha(files['prepared/permutations.jsonl']),
            'arm_experiment_sha256': {a: j.digest for a, j in jobs.items()}, 'source_commit': source['implementation_commit'],
            'members': len(files), 'canonical_candidate_sha256': data.CANDIDATE_HASH}


def verify(path):
    path = Path(path)
    return dict(verify_files(read_zip(path.read_bytes())), zip_sha256=frozen.sha256_file(path), zip_bytes=path.stat().st_size)


def load_reference(root):
    root = Path(root)
    inputs, prompts, _, historical = data.load_inputs(root / 'inputs')
    evaluation = json.loads((root / 'evaluation/development.json').read_bytes())
    return reference.verify((root / REFERENCE_PATH).read_bytes(), inputs, prompts, historical, evaluation), evaluation


def build(original_bundle, reference_archive, output_dir, zip_path, notebook_path, invocation):
    output_dir, zip_path, notebook_path = map(Path, (output_dir, zip_path, notebook_path))
    runtime.separate_paths([output_dir, zip_path, notebook_path])
    for path in (output_dir, zip_path, notebook_path):
        frozen.require(path.parent.is_dir() and not path.exists() and not path.resolve().is_relative_to(runtime.ROOT),
                       'Fresh external repeat outputs required')
    frozen.require(frozen.sha256_file(original_bundle) == ORIGINAL_BUNDLE_SHA256, 'Wrong original F preparation bundle')
    original = read_zip(Path(original_bundle).read_bytes())
    old_bundle.verify_files(original)
    raw_reference = Path(reference_archive).read_bytes()
    inputs, prompts, _, historical = data.from_files({n: original[f'inputs/{n}'] for n in data.INPUT_FILES})
    reference.verify(raw_reference, inputs, prompts, historical, json.loads(original['evaluation/development.json']))
    source = provenance(original['evaluation/development.json'])
    files = {n: (runtime.ROOT / n).read_bytes() for n in SOURCES}
    files.update({f'inputs/{n}': original[f'inputs/{n}'] for n in data.INPUT_FILES})
    files['evaluation/development.json'] = original['evaluation/development.json']
    files[REFERENCE_PATH] = raw_reference
    files['prepared/permutations.jsonl'] = shared.jsonl_bytes(design.permutation_records(inputs))
    from .notebook import notebook_bytes
    files['dev_position_repeats_artem/Colab_Repeats.ipynb'] = notebook_bytes()
    for arm in design.ARMS:
        job = design.make_job(inputs, prompts, historical, source, arm)
        job.manifest['invocation_command'] = invocation
        files[f'prepared/{arm}/preparation_manifest.json'] = (json.dumps(job.manifest, ensure_ascii=False, indent=2) + '\n').encode()
        files[f'prepared/{arm}/prompts.jsonl'] = shared.jsonl_bytes(shared.prompt_records(job))
    files['bundle_manifest.json'] = (json.dumps({'status': design.STATUS, 'source_commit': source['implementation_commit'],
        'created_at_utc': shared.utc(), 'invocation_command': invocation, 'sha256': {n: data.sha(v) for n, v in files.items()}}, indent=2) + '\n').encode()
    verify_files(files)
    output_dir.mkdir()
    for name, value in files.items():
        target = output_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(value)
    for arm in design.ARMS:
        runtime.load_job(output_dir, arm)
    with zipfile.ZipFile(zip_path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.writestr(name, files[name])
    notebook_path.write_bytes(files['dev_position_repeats_artem/Colab_Repeats.ipynb'])
    return dict(verify(zip_path), staging_directory=str(output_dir), notebook_path=str(notebook_path),
                notebook_sha256=frozen.sha256_file(notebook_path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build', 'verify'))
    parser.add_argument('--zip-path', required=True, type=Path)
    for name in ('original-bundle', 'reference-archive', 'output-dir', 'notebook-path'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'verify':
        result = verify(args.zip_path)
    else:
        frozen.require(all(x is not None for x in (args.original_bundle, args.reference_archive, args.output_dir, args.notebook_path)),
                       'Provide all repeats build paths')
        invocation = shlex.join([sys.executable, '-B', '-m', 'dev_position_repeats_artem.bundle', *(sys.argv[1:] if argv is None else argv)])
        result = build(args.original_bundle, args.reference_archive, args.output_dir, args.zip_path, args.notebook_path, invocation)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()

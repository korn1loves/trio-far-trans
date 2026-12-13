"""Build/verify the Dev100-only E transfer. Never include official inputs/weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile

from ranker_artem import adapter as frozen
from final_ranker_artem import checkpoints as cp, runtime as shared
from . import data, runtime


CHECKPOINT = '9e9e48f518eb4a9e7bb4eca05d705813dddd3835'
OWN = ('__init__.py', 'data.py', 'runtime.py', 'environment.py', 'evaluate.py', 'bundle.py',
       'generation.py', 'history.py', 'test_e.py', 'test_generation.py', 'model_spec.json',
       'transformers_4576_resolver.txt', 'GENERATION_AUDIT.md', 'v1_smoke_user_report.json',
       'requirements-colab.txt', 'Colab_E_v2.ipynb', 'README.md')
DEPENDENCIES = ('ranker_artem/adapter.py', 'ranker_artem/ranker.py', 'ranker_artem/runtime.py', 'starter/starter.py',
                'final_ranker_artem/__init__.py', 'final_ranker_artem/adapter.py', 'final_ranker_artem/validate.py',
                'final_ranker_artem/runtime.py', 'final_ranker_artem/checkpoints.py')
SOURCES = tuple('dev_model_e_artem/' + n for n in OWN) + DEPENDENCIES
MEMBERS = {*SOURCES, *(f'inputs/{n}' for n in data.INPUT_FILES), 'evaluation/development.json',
           'prepared/prompts.jsonl', 'prepared/preparation_manifest.json', 'bundle_manifest.json'}


def provenance(evaluation_sha256):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(runtime.ROOT), *args])
    commit = git('rev-parse', 'HEAD').decode().strip()
    git('merge-base', '--is-ancestor', CHECKPOINT, commit)
    hashes = {}
    for name in SOURCES:
        digest = frozen.sha256_file(runtime.ROOT / name)
        frozen.require(data.sha(git('show', f'{commit}:{name}')) == digest, f'Commit unchanged E source before packaging: {name}')
        hashes[name] = digest
    return {'implementation_commit': commit, 'starting_checkpoint': CHECKPOINT, 'source_sha256': hashes,
            'evaluation_sha256': evaluation_sha256}


def verify_files(files):
    frozen.require(set(files) == MEMBERS, 'Unexpected/missing E bundle members')
    manifest = json.loads(files['bundle_manifest.json'])
    frozen.require(manifest['status'] == 'PREPARED / E NOT RUN'
                   and set(manifest['sha256']) == MEMBERS - {'bundle_manifest.json'}, 'E bundle manifest mismatch')
    for name, value in files.items():
        cp.safe_name(name)
        if name != 'bundle_manifest.json':
            frozen.require(data.sha(value) == manifest['sha256'][name], f'E bundle checksum mismatch: {name}')
    inputs, prompts, protocol, reference = data.from_files({n: files[f'inputs/{n}'] for n in data.INPUT_FILES})
    prepared = json.loads(files['prepared/preparation_manifest.json'])
    source = prepared['experiment']['source']
    frozen.require(set(source['source_sha256']) == set(SOURCES), 'E source inventory coverage mismatch')
    for name, digest in source['source_sha256'].items():
        frozen.require(data.sha(files[name]) == digest, f'Bundled E source mismatch: {name}')
    frozen.require(data.sha(files['evaluation/development.json']) == source['evaluation_sha256'], 'E development truth checksum mismatch')
    evaluation = json.loads(files['evaluation/development.json'])
    frozen.require(evaluation['users'] == list(inputs.users) and evaluation['truth_sha256'] == data.TRUTH_HASH,
                   'Require frozen June evaluation truth')
    frozen.require(frozen.canonical_hash([[u, sorted(evaluation['truth'][u])] for u in inputs.users]) == data.TRUTH_HASH,
                   'Development truth content mismatch')
    job = runtime.make_job(inputs, prompts, reference, source)
    frozen.require(job.manifest['experiment'] == prepared['experiment'] and job.digest == prepared['experiment_sha256']
                   and shared.jsonl_bytes(shared.prompt_records(job)) == files['prepared/prompts.jsonl'], 'E golden prompt/preparation mismatch')
    return {'verified': True, 'members': len(files), 'source_commit': source['implementation_commit'],
            'generation_policy': runtime.generation.POLICY,
            'model': runtime.MODEL, 'revision': runtime.REVISION, 'users': len(inputs.users), 'prompts': len(prompts),
            'matched_unrendered_prompts': 100, 'candidate_sha256': data.CANDIDATE_HASH,
            'experiment_sha256': job.digest, 'prompts_sha256': data.sha(files['prepared/prompts.jsonl']),
            'c_all_user_ndcg': evaluation['c_metrics']['ndcg_at_10'],
            'c_nonempty_ndcg': evaluation['c_metrics']['ndcg_at_10_nonempty'], 'e_status': 'NOT RUN'}


def verify(path, extract_to=None):
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        frozen.require(len(names) == len(set(names)) and archive.testzip() is None, 'E ZIP duplicate member/CRC failure')
        files = {n: archive.read(n) for n in names}
    result = verify_files(files)
    if extract_to is not None:
        target = Path(extract_to)
        frozen.require(target.parent.is_dir() and not target.exists(), 'Fresh E extraction destination required')
        target.mkdir()
        for name, value in files.items():
            p = target / cp.safe_name(name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(value)
        # Inference input reconstruction does not read the evaluation directory.
        runtime.load_job(target)
    return dict(result, zip_bytes=path.stat().st_size, zip_sha256=frozen.sha256_file(path), zip_crc_valid=True)


def build(c_archive, data_dir, output_dir, zip_path, notebook_path, invocation):
    output_dir, zip_path, notebook_path = Path(output_dir), Path(zip_path), Path(notebook_path)
    for path in (output_dir, zip_path, notebook_path):
        frozen.require(path.parent.is_dir() and not path.exists() and not path.resolve().is_relative_to(runtime.ROOT),
                       'E bundle outputs must be fresh and outside the repository')
    inputs_files, rankings, saved, reference = data.archived_inputs(c_archive)
    inputs, prompts, protocol, _ = data.from_files(inputs_files)
    truth = data.development_truth(data_dir, inputs.users, protocol)
    evaluation = data.reference_evaluation(inputs, protocol, truth, rankings, saved, reference)
    evaluation_bytes = (json.dumps(evaluation, ensure_ascii=False, indent=2) + '\n').encode()
    source = provenance(data.sha(evaluation_bytes))
    job = runtime.make_job(inputs, prompts, reference, source)
    job.manifest['invocation_command'] = invocation
    files = {name: (runtime.ROOT / name).read_bytes() for name in SOURCES}
    files.update({f'inputs/{name}': value for name, value in inputs_files.items()})
    files['evaluation/development.json'] = evaluation_bytes
    files['prepared/prompts.jsonl'] = shared.jsonl_bytes(shared.prompt_records(job))
    files['prepared/preparation_manifest.json'] = (json.dumps(job.manifest, ensure_ascii=False, indent=2) + '\n').encode()
    manifest = {'status': 'PREPARED / E NOT RUN', 'schema_version': 1, 'created_at_utc': shared.utc(),
                'source_commit': source['implementation_commit'], 'invocation_command': invocation,
                'sha256': {name: data.sha(value) for name, value in files.items()}}
    files['bundle_manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    verify_files(files)
    output_dir.mkdir()
    for name, value in files.items():
        p = output_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(value)
    runtime.load_job(output_dir)
    with zipfile.ZipFile(zip_path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(output_dir / name, arcname=name)
    notebook_path.write_bytes(files['dev_model_e_artem/Colab_E_v2.ipynb'])
    return dict(verify(zip_path), staging_directory=str(output_dir), notebook_path=str(notebook_path),
                notebook_sha256=frozen.sha256_file(notebook_path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build', 'verify'))
    parser.add_argument('--zip-path', type=Path, required=True)
    parser.add_argument('--c-archive', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--notebook-path', type=Path)
    parser.add_argument('--extract-to', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'verify':
        result = verify(args.zip_path, args.extract_to)
    else:
        frozen.require(all(x is not None for x in (args.c_archive, args.data_dir, args.output_dir, args.notebook_path)), 'Provide all E build paths')
        command = shlex.join([sys.executable, '-B', '-m', 'dev_model_e_artem.bundle', *(sys.argv[1:] if argv is None else argv)])
        result = build(args.c_archive, args.data_dir, args.output_dir, args.zip_path, args.notebook_path, command)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()

"""Prepare/verify a committed, label-free Colab transfer bundle. Standard library."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import zipfile

from ranker_artem import adapter as frozen, ranker
from . import adapter, runtime, checkpoints as cp


C_ARCHIVE_SHA256 = '24a41835a3c6060a4f3426cd7fe8938a51573ce894da1bc183cb098cb931e2a7'
SOURCE_FILES = (*adapter.IMPLEMENTATION_FILES, 'ranker_artem/runtime.py',
                'final_ranker_artem/runtime.py', 'final_ranker_artem/checkpoints.py',
                'final_ranker_artem/sampling.py', 'final_ranker_artem/test_sampling.py',
                'final_ranker_artem/transformers_4576_resolver.txt',
                'final_ranker_artem/bundle.py', 'final_ranker_artem/test_runtime.py',
                'final_ranker_artem/requirements-colab.txt', 'final_ranker_artem/Colab_T4.ipynb')
EXPECTED_MEMBERS = {*SOURCE_FILES, *(f'candidates/{n}' for n in adapter.HANDOFF_FILES),
                    *(f'prepared/{n}' for n in runtime.PREPARED_FILES), 'bundle_manifest.json'}


def archived_reference(path):
    """Read settings and golden prompts, never invoke development evaluation."""
    path = Path(path)
    adapter.require(frozen.sha256_file(path) == C_ARCHIVE_SHA256, 'Completed C archive hash mismatch')
    with zipfile.ZipFile(path) as archive:
        adapter.require(archive.testzip() is None, 'Completed C archive CRC failure')
        adapter.require(archive.read('COMMIT.txt').decode().strip() == adapter.BASE_C_COMMIT, 'C source commit mismatch')
        state = json.loads(archive.read('qwen_run/experiment_manifest.json'))
        adapter.require(state['status'] == 'COMPLETE' and state['experiment_sha256'] == frozen.canonical_hash(state['experiment']),
                        'C experiment identity mismatch')
        reference = {'archive_sha256': C_ARCHIVE_SHA256, 'experiment_sha256': state['experiment_sha256'],
                     'backend_metadata': state['backend_metadata'], 'generation': state['experiment']['generation']}
        runtime.verify_reference(reference)
        candidate_raw = archive.read('qwen_run/canonical_candidates.jsonl')
        prompt_raw = archive.read('qwen_run/prompts.jsonl')
        candidates = [json.loads(line) for line in candidate_raw.splitlines()]
        requests = [json.loads(line) for line in prompt_raw.splitlines()]
        adapter.require(len(candidates) == len(requests) == 100, 'Require all 100 archived development prompts')
        adapter.require(len({r['user_id'] for r in requests}) == 100, 'Duplicate development prompt user')
        reconstructed = []
        for record, request in zip(candidates, requests):
            item = frozen.RankerInput('2021-06-01', tuple(frozen.Candidate(**c) for c in record['candidates']))
            prompt = ranker.build_prompt(item)
            adapter.require(record['user_id'] == request['user_id'] and prompt == request['prompt']
                            and frozen.canonical_hash(prompt) == request['prompt_sha256'], 'Frozen golden prompt regression failed')
            reconstructed.append(frozen.canonical_hash(prompt))
    return reference, {'matched_prompts': 100, 'archive_sha256': C_ARCHIVE_SHA256,
                       'archived_prompt_file_sha256': adapter.sha256_bytes(prompt_raw),
                       'ordered_development_prompt_hashes_sha256': frozen.canonical_hash(reconstructed)}


def committed_source():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(adapter.ROOT), *args])

    commit = git('rev-parse', 'HEAD').decode().strip()
    git('merge-base', '--is-ancestor', runtime.STAGE2_COMMIT, commit)
    hashes = {}
    for name in SOURCE_FILES:
        actual = frozen.sha256_file(adapter.ROOT / name)
        adapter.require(adapter.sha256_bytes(git('show', f'{commit}:{name}')) == actual,
                        f'Colab bundle requires committed unchanged source: {name}')
        hashes[name] = actual
    return {'implementation_commit': commit, 'stage2_commit': runtime.STAGE2_COMMIT,
            'frozen_c_commit': adapter.BASE_C_COMMIT, 'source_sha256': hashes}


def verify_bundle_bytes(files):
    adapter.require(set(files) == EXPECTED_MEMBERS, 'Unexpected/missing transfer bundle members')
    manifest = json.loads(files['bundle_manifest.json'])
    adapter.require(manifest['schema_version'] == 1 and manifest['status'] == 'PREPARED / QWEN NOT RUN', 'Bundle status/schema mismatch')
    adapter.require(set(manifest['sha256']) == EXPECTED_MEMBERS - {'bundle_manifest.json'}, 'Bundle inventory coverage mismatch')
    for name, value in files.items():
        cp.safe_name(name)
        if name != 'bundle_manifest.json':
            adapter.require(adapter.sha256_bytes(value) == manifest['sha256'][name], f'Bundle SHA-256 mismatch: {name}')
    from . import validate
    report = validate.validate_artifact_bytes({name: files[f'candidates/{name}'] for name in adapter.HANDOFF_FILES})
    adapter.require(report['manifest_sha256'] == runtime.CANDIDATE_MANIFEST_SHA256
                    and report['historical_input_sha256'] == runtime.HISTORICAL_INPUT_SHA256, 'Accepted candidates changed')
    reference = json.loads(files['prepared/frozen_config.json'])
    runtime.verify_reference(reference)
    prep = json.loads(files['prepared/preparation_manifest.json'])
    adapter.require(prep['experiment_sha256'] == frozen.canonical_hash(prep['experiment']), 'Preparation specification hash mismatch')
    adapter.require(manifest['source'] == prep['experiment']['source'], 'Bundle/preparation source mismatch')
    adapter.require(set(manifest['source']['source_sha256']) == set(SOURCE_FILES), 'Source inventory mismatch')
    for name, digest in manifest['source']['source_sha256'].items():
        adapter.require(adapter.sha256_bytes(files[name]) == digest, f'Bundled source mismatch: {name}')
    for name, digest in prep['prepared_artifact_sha256'].items():
        adapter.require(adapter.sha256_bytes(files[f'prepared/{name}']) == digest, f'Bundled preparation mismatch: {name}')
    candidate_manifest = json.loads(files['candidates/candidate_manifest.json'])
    users = adapter.parse_users(files['candidates/users.txt'], 433)
    eligible = tuple(candidate_manifest['eligible_asset_ids'])
    inputs = validate.decode_candidate_files(files['candidates/canonical_candidates.csv'],
                                             files['candidates/canonical_candidates.jsonl'], users, set(eligible), adapter.CUTOFF)
    data = runtime.Inputs(users, inputs, eligible, 'OFFICIAL',
                          {'manifest_sha256': report['manifest_sha256'],
                           'historical_input_sha256': runtime.HISTORICAL_INPUT_SHA256,
                           'ordered_candidate_sha256': adapter.CANDIDATES_SHA256,
                           'protocol_sha256': adapter.PROTOCOL_SHA256, 'users_sha256': adapter.USERS_SHA256})
    reconstructed = runtime.make_job(data, reference, prep['experiment']['source'], prep['experiment']['golden_development_prompts'])
    adapter.require(reconstructed.manifest['experiment'] == prep['experiment']
                    and files['prepared/prompts.jsonl'] == runtime.jsonl_bytes(runtime.prompt_records(reconstructed)),
                    'Bundled prompt reconstruction mismatch')
    adapter.require(manifest['accepted_candidate_archive_sha256'] == runtime.CANDIDATE_ARCHIVE_SHA256, 'Accepted candidate ZIP identity mismatch')
    return {'verified': True, 'members': len(files), 'source_commit': manifest['source']['implementation_commit'],
            'prepared_prompts': len(files['prepared/prompts.jsonl'].splitlines()),
            'experiment_sha256': prep['experiment_sha256'],
            'prompts_sha256': adapter.sha256_bytes(files['prepared/prompts.jsonl']),
            'ordered_candidate_sha256': adapter.CANDIDATES_SHA256,
            'historical_input_sha256': runtime.HISTORICAL_INPUT_SHA256}


def verify_bundle(path, extract_to=None):
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        adapter.require(len(names) == len(set(names)) and archive.testzip() is None, 'ZIP duplicate member/CRC failure')
        files = {name: archive.read(name) for name in names}
    result = verify_bundle_bytes(files)
    if extract_to is not None:
        target = Path(extract_to)
        adapter.require(target.parent.is_dir() and not target.exists(), 'Bundle extraction requires fresh destination')
        target.mkdir()
        for name, value in files.items():
            destination = target / cp.safe_name(name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(value)
        job = runtime.load_job(target / 'candidates', target / 'prepared', source_root=target)
        adapter.require(job.digest == result['experiment_sha256'], 'Extracted job reconstruction mismatch')
    return dict(result, zip_path=str(path.resolve()), zip_bytes=path.stat().st_size,
                zip_sha256=frozen.sha256_file(path), zip_crc_valid=True)


def build(candidate_dir, candidate_archive, c_archive, directory, zip_path, notebook_path, invocation):
    directory, zip_path, notebook_path = Path(directory), Path(zip_path), Path(notebook_path)
    for path in (directory, zip_path, notebook_path):
        adapter.require(path.parent.is_dir() and not path.exists()
                        and not path.resolve().is_relative_to(adapter.ROOT), 'Use fresh external bundle destinations')
    adapter.require(frozen.sha256_file(candidate_archive) == runtime.CANDIDATE_ARCHIVE_SHA256, 'Accepted candidate archive changed')
    from . import validate
    validate.verify_zip(candidate_archive)
    source = committed_source()
    data = runtime.load_candidates(candidate_dir)
    reference, golden = archived_reference(c_archive)
    directory.mkdir()
    for name in SOURCE_FILES:
        destination = directory / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((adapter.ROOT / name).read_bytes())
    (directory / 'candidates').mkdir()
    for name in adapter.HANDOFF_FILES:
        (directory / 'candidates' / name).write_bytes((Path(candidate_dir) / name).read_bytes())
    job = runtime.prepare(directory / 'prepared', data, reference, source, golden, invocation)
    runtime.load_job(directory / 'candidates', directory / 'prepared', source_root=directory)
    adapter.require(committed_source() == source, 'Source changed during packaging')
    manifest = {'schema_version': 1, 'status': 'PREPARED / QWEN NOT RUN', 'created_at_utc': runtime.utc(),
                'source': source, 'accepted_candidate_archive_sha256': runtime.CANDIDATE_ARCHIVE_SHA256,
                'invocation_command': invocation, 'experiment_sha256': job.digest,
                'sha256': {name: frozen.sha256_file(directory / name) for name in sorted(EXPECTED_MEMBERS - {'bundle_manifest.json'})}}
    cp.atomic_json(directory / 'bundle_manifest.json', manifest)
    files = {name: (directory / name).read_bytes() for name in EXPECTED_MEMBERS}
    verify_bundle_bytes(files)
    with zipfile.ZipFile(zip_path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(directory / name, arcname=name)
    notebook_path.write_bytes(files['final_ranker_artem/Colab_T4.ipynb'])
    return dict(verify_bundle(zip_path), notebook_path=str(notebook_path.resolve()),
                notebook_sha256=frozen.sha256_file(notebook_path), staging_directory=str(directory.resolve()))


def results_archive(job, run_dir, path):
    runtime.verify_final(job, run_dir)
    path = Path(path)
    adapter.require(path.parent.is_dir() and not path.exists()
                    and not path.resolve().is_relative_to(Path(run_dir).resolve()), 'Use a fresh external results ZIP')
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, source in cp.local_files(run_dir).items():
            archive.write(source, arcname=name)
    with zipfile.ZipFile(path) as archive:
        adapter.require(archive.testzip() is None, 'Results archive CRC failure')
        adapter.require({name: adapter.sha256_bytes(archive.read(name)) for name in archive.namelist()}
                        == {name: frozen.sha256_file(source) for name, source in cp.local_files(run_dir).items()}, 'Results ZIP byte mismatch')
    return {'results_zip': str(path), 'bytes': path.stat().st_size, 'sha256': frozen.sha256_file(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build', 'verify'))
    parser.add_argument('--zip-path', type=Path, required=True)
    parser.add_argument('--candidate-dir', type=Path)
    parser.add_argument('--candidate-archive', type=Path)
    parser.add_argument('--c-archive', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--notebook-path', type=Path)
    parser.add_argument('--extract-to', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'verify':
        result = verify_bundle(args.zip_path, args.extract_to)
    else:
        adapter.require(all(x is not None for x in (args.candidate_dir, args.candidate_archive, args.c_archive,
                                                    args.output_dir, args.notebook_path)), 'build requires all input/output paths')
        invocation = shlex.join([sys.executable, '-B', '-m', 'final_ranker_artem.bundle', *(sys.argv[1:] if argv is None else argv)])
        result = build(args.candidate_dir, args.candidate_archive, args.c_archive, args.output_dir,
                       args.zip_path, args.notebook_path, invocation)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()

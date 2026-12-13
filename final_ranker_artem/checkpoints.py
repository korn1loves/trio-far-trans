"""Atomic local records and content-addressed, read-back-verified Drive snapshots.

A snapshot is usable only with its last-written COMPLETE.json marker. An
incomplete snapshot or stale persistent writer lock is a blocking condition,
never an excuse to roll back to an older checkpoint and repeat generation.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import uuid

from ranker_artem import adapter as frozen, runtime as original


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    original.atomic_json(Path(path), value)
    fsync_directory(Path(path).parent)


def write_record(path, value):
    path = Path(path)
    frozen.require(not path.exists(), f'Immutable record already exists: {path.name}')
    atomic_json(path, {'payload': value, 'sha256': frozen.canonical_hash(value)})


def read_record(path):
    envelope = original.read_json(Path(path))
    frozen.require(set(envelope) == {'payload', 'sha256'}
                   and frozen.canonical_hash(envelope['payload']) == envelope['sha256'],
                   f'Checkpoint checksum mismatch: {Path(path).name}')
    return envelope['payload']


def local_files(directory):
    directory = Path(directory)
    return {p.relative_to(directory).as_posix(): p for p in sorted(directory.rglob('*'))
            if p.is_file() and p.name != 'run.lock' and not p.name.endswith('.tmp')}


def safe_name(name):
    path = PurePosixPath(name)
    frozen.require(name and not path.is_absolute() and '..' not in path.parts
                   and str(path) == name and '\\' not in name, 'Unsafe snapshot member')
    return name


@contextmanager
def persistent_writer(root):
    """Never automatically break a stale lock, including after a killed VM.

    Exclusive mkdir/FUSE semantics must be checked on the actual Drive mount.
    The notebook documents manual stale-lock recovery after stopping the old VM.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'WRITER_LOCK'
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f'Persistent writer lock exists: {lock}; inspect owner and stop old VM before manual recovery') from error
    owner = {'token': uuid.uuid4().hex, 'pid': os.getpid()}
    try:
        atomic_json(lock / 'owner.json', owner)
        yield owner
    finally:
        # A normal exception releases the lock. Process/VM death leaves evidence.
        if (lock / 'owner.json').exists():
            frozen.require(original.read_json(lock / 'owner.json') == owner, 'Persistent lock owner changed')
            (lock / 'owner.json').unlink()
        lock.rmdir()


def _snapshots(root):
    folder = Path(root) / 'snapshots'
    if not folder.exists():
        return []
    entries = sorted(folder.iterdir())
    frozen.require(all(p.is_dir() and len(p.name) == 8 and p.name.isdigit() for p in entries),
                   'Unexpected snapshot entry')
    for path in entries:
        frozen.require((path / 'COMPLETE.json').is_file(),
                       f'Incomplete persistent snapshot: {path}; stop and inspect, do not roll back')
    return entries


def _inventory(snapshot):
    snapshot = Path(snapshot)
    marker = original.read_json(snapshot / 'COMPLETE.json')
    raw = (snapshot / 'inventory.json').read_bytes()
    from .adapter import sha256_bytes
    frozen.require(sha256_bytes(raw) == marker['inventory_sha256'], 'Snapshot inventory checksum mismatch')
    inventory = json.loads(raw)
    frozen.require(inventory['experiment_sha256'] == marker['experiment_sha256'], 'Snapshot experiment mismatch')
    return inventory


def snapshot_payload(root, snapshot):
    from .adapter import sha256_bytes
    root = Path(root)
    inventory = _inventory(snapshot)
    files = {}
    for name, digest in inventory['sha256'].items():
        safe_name(name)
        frozen.require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'Invalid object hash')
        value = (root / 'objects' / digest).read_bytes()
        frozen.require(sha256_bytes(value) == digest, f'Persistent object checksum mismatch: {name}')
        files[name] = value
    frozen.require('run_state.json' in files, 'Snapshot has no run state')
    state = json.loads(files['run_state.json'])
    frozen.require(state['sha256'] == frozen.canonical_hash(state['payload'])
                   and state['payload']['experiment_sha256'] == inventory['experiment_sha256'],
                   'Snapshot run-state identity mismatch')
    return inventory, files


def inspect_store(root, experiment, local_directory=None):
    entries = _snapshots(root)
    if not entries:
        return None
    inventory, files = snapshot_payload(root, entries[-1])
    frozen.require(inventory['experiment_sha256'] == experiment, 'Persistent experiment identity mismatch')
    if local_directory is not None:
        for name, value in files.items():
            if name.startswith(('attempts/', 'responses/')):
                path = Path(local_directory) / safe_name(name)
                frozen.require(path.is_file() and path.read_bytes() == value,
                               'Local ledger is behind/differs from persistent evidence; restore latest to a fresh directory')
            if name == 'invocations.jsonl':
                path = Path(local_directory) / name
                frozen.require(path.is_file() and path.read_bytes().startswith(value), 'Invocation log rollback/change rejected')
    return inventory


def publish_locked(run_dir, root, cache=None):
    """Caller holds both the local run lock and persistent_writer(root)."""
    from .adapter import sha256_bytes

    run_dir, root = Path(run_dir), Path(root)
    frozen.require((root / 'WRITER_LOCK/owner.json').is_file(), 'Persistent writer lock required')
    cache = {} if cache is None else cache
    cache_key = ('snapshot_sequence', str(root.absolute()))
    previous_sequence = cache.get(cache_key)
    existing = _snapshots(root) if previous_sequence is None else [root / 'snapshots' / previous_sequence]
    state = read_record(run_dir / 'run_state.json')
    experiment = state['experiment_sha256']
    previous_inventory = _inventory(existing[-1]) if existing else None
    if previous_inventory is not None:
        frozen.require(previous_inventory['experiment_sha256'] == experiment, 'Persistent store belongs to another experiment')
    objects, snapshots = root / 'objects', root / 'snapshots'
    objects.mkdir(exist_ok=True)
    snapshots.mkdir(exist_ok=True)
    target = snapshots / f'{(int(existing[-1].name) if existing else 0) + 1:08d}'
    hashes = {}
    for name, path in local_files(run_dir).items():
        info = path.stat()
        signature = (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        key = str(path.absolute())
        previous = cache.get(key)
        if previous is not None and previous[0] == signature:
            digest = previous[1]
        else:
            digest = frozen.sha256_file(path)
            cache[key] = (signature, digest)
        blob = objects / digest
        if not blob.exists():
            with blob.open('xb') as stream:
                stream.write(path.read_bytes())
                stream.flush()
                os.fsync(stream.fileno())
        info = blob.stat()
        signature = (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        key = str(blob.absolute())
        if cache.get(key) != (signature, digest):
            frozen.require(sha256_bytes(blob.read_bytes()) == digest, f'Persistent write read-back mismatch: {name}')
            cache[key] = (signature, digest)
        hashes[name] = digest
    if previous_inventory is not None:
        for name, digest in previous_inventory['sha256'].items():
            if name.startswith(('attempts/', 'responses/')) or name in (
                    'prompts.jsonl', 'preparation_manifest.json', 'frozen_config.json', 'preflight.json', 'rendered_prompts.jsonl'):
                frozen.require(hashes.get(name) == digest, 'Persistent immutable ledger rollback/change rejected')
            if name == 'invocations.jsonl':
                frozen.require((run_dir / name).read_bytes().startswith((objects / digest).read_bytes()),
                               'Persistent invocation log is append-only')
    target.mkdir()
    inventory = {'schema_version': 1, 'experiment_sha256': experiment, 'sha256': hashes}
    atomic_json(target / 'inventory.json', inventory)
    raw = (target / 'inventory.json').read_bytes()
    frozen.require(json.loads(raw) == inventory, 'Persistent inventory read-back mismatch')
    atomic_json(target / 'COMPLETE.json', {'inventory_sha256': sha256_bytes(raw), 'experiment_sha256': experiment})
    frozen.require(_inventory(target) == inventory, 'Completed snapshot read-back mismatch')
    cache[cache_key] = target.name
    return target.name


def restore(root, destination):
    """Restore only a fresh local directory; never merge or select older evidence."""
    root, destination = Path(root), Path(destination)
    frozen.require(destination.parent.is_dir() and not destination.exists(), 'Restore needs a fresh local destination')
    with persistent_writer(root):
        snapshots = _snapshots(root)
        frozen.require(bool(snapshots), 'No persistent snapshot to restore')
        inventory, files = snapshot_payload(root, snapshots[-1])
        destination.mkdir()
        for name, value in files.items():
            path = destination / safe_name(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(value)
                stream.flush()
                os.fsync(stream.fileno())
        fsync_directory(destination)
    return {'snapshot': snapshots[-1].name, 'experiment_sha256': inventory['experiment_sha256'],
            'files_restored': len(files), 'destination': str(destination)}

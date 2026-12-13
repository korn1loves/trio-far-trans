"""Read-only capture of v1 Colab diagnostics; never reuse them as v2 checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

from ranker_artem import adapter as frozen
from final_ranker_artem import checkpoints as cp
from . import data


def capture_v1(local_run, persistent_store, destination):
    destination = Path(destination)
    frozen.require(destination.parent.is_dir(), 'Create the historical diagnostics parent first')
    if destination.exists():
        return verify(destination)
    files = {}
    for label, root in (('v1_local_run', Path(local_run)), ('v1_persistent_store', Path(persistent_store))):
        if root.exists():
            frozen.require(not destination.resolve().is_relative_to(root.resolve()), 'Keep diagnostic ZIP outside evidence roots')
            files.update({f'{label}/{p.relative_to(root).as_posix()}': p.read_bytes()
                          for p in sorted(root.rglob('*')) if p.is_file()})
    if not files:
        return {'status': 'No v1 raw evidence visible here; preserve the existing Drive store and user report', 'created': False}
    manifest = {'status': 'HISTORICAL V1 DIAGNOSTIC ONLY / NOT A V2 CHECKPOINT',
                'sha256': {name: data.sha(value) for name, value in files.items()}}
    files['diagnostic_inventory.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in files.items():
            cp.safe_name(name)
            archive.writestr(name, value)
    return verify(destination)


def verify(path):
    with zipfile.ZipFile(path) as archive:
        frozen.require(archive.testzip() is None and len(archive.namelist()) == len(set(archive.namelist())), 'Diagnostic ZIP CRC/member failure')
        manifest = json.loads(archive.read('diagnostic_inventory.json'))
        frozen.require(set(archive.namelist()) == set(manifest['sha256']) | {'diagnostic_inventory.json'}, 'Diagnostic inventory mismatch')
        for name, digest in manifest['sha256'].items():
            cp.safe_name(name)
            frozen.require(data.sha(archive.read(name)) == digest, f'Historical diagnostic changed: {name}')
    return {'path': str(path), 'bytes': Path(path).stat().st_size, 'sha256': frozen.sha256_file(path), 'crc_valid': True}

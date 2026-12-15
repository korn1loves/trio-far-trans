"""Byte-only preservation audit, including prior F files; never interpret outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ranker_artem.adapter import require, sha256_file


def snapshot(roots):
    result = {}
    for root in map(lambda p: Path(p).resolve(), roots):
        require(root.exists(), f'Missing preservation root: {root}')
        for path in ([root] if root.is_file() else sorted(root.rglob('*'))):
            if not path.is_file() or any(p in ('.git', '__pycache__', 'dev_position_repeats_artem')
                                         for p in path.relative_to(root.parent).parts) or path.suffix == '.pyc':
                continue
            result[str(path)] = sha256_file(path)
    return result


def verify(manifest):
    for name, digest in manifest.items():
        require(Path(name).is_file() and sha256_file(name) == digest, f'Protected file changed: {name}')
    return {'verified_files': len(manifest), 'all_original_sha256_unchanged': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('snapshot', 'verify'))
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--roots', nargs='+', type=Path)
    args = parser.parse_args()
    if args.command == 'snapshot':
        require(args.roots and not args.manifest.exists(), 'Fresh manifest and existing roots required')
        values = snapshot(args.roots)
        args.manifest.write_text(json.dumps(values, indent=2) + '\n')
    else:
        values = json.loads(args.manifest.read_bytes())
    print(json.dumps(dict(verify(values), manifest_sha256=sha256_file(args.manifest)), indent=2))


if __name__ == '__main__':
    main()

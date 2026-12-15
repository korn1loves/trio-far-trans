"""Hash-only preservation of previous sources/artifacts; no outcome parsing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ranker_artem.adapter import require, sha256_file


def inventory(roots):
    result = {}
    for root in map(lambda p: Path(p).resolve(), roots):
        for path in ([root] if root.is_file() else sorted(root.rglob('*'))):
            parts = (root.name,) if path == root else path.relative_to(root).parts
            if (not path.is_file() or any(p in ('.git', '__pycache__', 'dev_b_ablation_artem') for p in parts)
                    or path.name == '.DS_Store' or path.suffix == '.pyc'):
                continue
            result[str(path)] = sha256_file(path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('snapshot', 'verify'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--roots', type=Path, nargs='+')
    args = parser.parse_args(argv)
    if args.command == 'snapshot':
        require(args.roots and args.manifest.parent.is_dir() and not args.manifest.exists(), 'Fresh external audit manifest required')
        records = inventory(args.roots)
        args.manifest.write_text(json.dumps(records, indent=2) + '\n')
    else:
        records = json.loads(args.manifest.read_bytes())
        for name, digest in records.items():
            require(Path(name).is_file() and sha256_file(name) == digest, f'Protected file changed: {name}')
    print(json.dumps({'operation': args.command, 'verified_files': len(records),
                      'manifest_sha256': sha256_file(args.manifest)}, indent=2))


if __name__ == '__main__':
    main()

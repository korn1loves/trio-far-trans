"""Hash-only preservation audit; never parse official labels or outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ranker_artem.adapter import require, sha256_file


def inventory(roots):
    result = {}
    for root in roots:
        root = Path(root).resolve()
        for path in ([root] if root.is_file() else sorted(root.rglob('*'))):
            parts = (root.name,) if path == root else path.relative_to(root).parts
            if (not path.is_file() or any(p in ('.git', '__pycache__', 'dev_position_f_artem') for p in parts)
                    or path.name == '.DS_Store' or path.suffix == '.pyc'):
                continue
            result[str(path)] = sha256_file(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('snapshot', 'verify'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--roots', type=Path, nargs='+')
    args = parser.parse_args()
    if args.command == 'snapshot':
        require(args.roots and not args.manifest.exists(), 'Fresh audit manifest and roots required')
        result = inventory(args.roots)
        args.manifest.write_text(json.dumps(result, indent=2) + '\n')
    else:
        result = json.loads(args.manifest.read_text())
        for name, digest in result.items():
            require(Path(name).is_file() and sha256_file(name) == digest, f'Protected file changed: {name}')
    print(json.dumps({'operation': args.command, 'verified_files': len(result),
                      'manifest_sha256': sha256_file(args.manifest)}, indent=2))


if __name__ == '__main__':
    main()

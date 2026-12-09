#!/usr/bin/env python3
"""Create local state for a fresh checkout without downloading models or data."""
import argparse
import os
from pathlib import Path
import secrets
import shutil

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_DIRS = [
    'data/database', 'data/attachments', 'data/user_models', 'data/user_qsar',
    'runtime', 'runtime/jobs', 'runtime/results', 'runtime/logs',
    'runtime/backups', 'runtime/xdock_jobs',
]
PUBLIC_DIRS = [
    'data/datasets/compound_library', 'data/evaluation', 'weights/ouroboros',
    'weights/boltz', 'external', 'cache/boltz', 'cache/molecular_features',
    'cache/vite', 'cache/python',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example-library', action='store_true', help='install the five-molecule demonstration CSV')
    args = parser.parse_args()
    for name in PRIVATE_DIRS + PUBLIC_DIRS:
        path = ROOT / name
        if path.is_symlink():
            raise SystemExit('Refusing a symlink for a local state directory: ' + name)
        path.mkdir(parents=True, exist_ok=True)
        if name in PRIVATE_DIRS:
            path.chmod(0o700)
    env = ROOT / 'config/.env'
    if env.is_symlink():
        raise SystemExit('Refusing a symlink for config/.env')
    if env.exists():
        print('Kept existing config/.env unchanged.')
    else:
        content = (ROOT / 'config/.env.example').read_text()
        content = content.replace('change-this-before-use-at-least-32-chars', secrets.token_urlsafe(48))
        fd = os.open(env, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as stream:
            stream.write(content)
        print('Created config/.env with a unique signing secret (value hidden).')
    if args.example_library:
        destination = ROOT / 'data/datasets/compound_library/example.csv'
        if not destination.exists():
            shutil.copyfile(ROOT / 'examples/compounds.csv', destination)
    print('Local directories ready. The API creates a new database on first use.')
    print('Install dependencies, then see docs/RESOURCES.md for optional models and tools.')


if __name__ == '__main__':
    main()

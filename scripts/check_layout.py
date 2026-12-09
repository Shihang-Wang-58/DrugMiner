#!/usr/bin/env python3
"""Check source integrity; optionally check an initialized runtime and base model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--hash', action='store_true', help='verify packaged source files, not downloaded resources')
    parser.add_argument('--runtime', action='store_true', help='require local configuration, a database, and the Ouroboros M1c base files')
    parser.add_argument('--require-build', action='store_true')
    args = parser.parse_args()
    errors = []
    required = ['LICENSE', 'config/.env.example', 'config/layout.json', 'backend/run_api.py',
                'backend/ouroboros_agent/api/main.py', 'backend/ouroboros/model/Ouroboros.py',
                'frontend/package.json', 'frontend/package-lock.json', 'frontend/src/App.jsx']
    if args.require_build:
        required.append('frontend/dist/index.html')
    if args.runtime:
        required += ['config/.env', 'data/database/drugminer.sqlite3']
        required += ['weights/ouroboros/Ouroboros_M1c/' + name for name in
                     ['MolEncoder.pt', 'Pooling.pt', 'Generator.pt', 'encoder_config.json',
                      'pooling_config.json', 'generator_config.json', 'vocabularies.json']]
    for name in required:
        if not (ROOT / name).is_file():
            errors.append('missing: ' + name)
    links = 0
    for folder, dirs, names in os.walk(ROOT, followlinks=False):
        dirs[:] = [name for name in dirs if name not in {'.git', 'node_modules', '__pycache__', 'cache', 'dist', 'external', 'weights', 'runtime', 'data'}]
        for name in dirs + names:
            path = Path(folder) / name
            if path.is_symlink():
                links += 1
                if not path.exists() or Path(os.readlink(path)).is_absolute() or ROOT not in path.resolve().parents:
                    errors.append('invalid source link: ' + str(path.relative_to(ROOT)))
    checked = 0
    if args.hash:
        manifest = ROOT / 'resources/source-manifest.json'
        if not manifest.exists():
            errors.append('source manifest missing')
        else:
            for record in json.loads(manifest.read_text())['files']:
                path = ROOT / record['path']
                if ROOT not in path.resolve().parents or not path.is_file():
                    errors.append('missing or unsafe manifest path: ' + record['path'])
                    continue
                if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                    errors.append('source hash mismatch: ' + record['path'])
                checked += 1
    if args.runtime and (ROOT / 'data/database/drugminer.sqlite3').is_file():
        db = ROOT / 'data/database/drugminer.sqlite3'
        with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as conn:
            if conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                errors.append('database integrity check failed')
    optional = {
        'ouroboros': (ROOT / 'weights/ouroboros/Ouroboros_M1c/MolEncoder.pt').is_file(),
        'boltz2_weights': all((ROOT / 'weights/boltz' / n).is_file() for n in ['boltz2_conf.ckpt', 'boltz2_aff.ckpt']),
        'xdock': (ROOT / 'external/xdock/run_pipeline.py').is_file(),
        'frontend_dependencies': (ROOT / 'frontend/node_modules/vite/bin/vite.js').is_file(),
    }
    payload = {'status': 'error' if errors else 'ok', 'profile': 'runtime' if args.runtime else 'source',
               'source_files_hashed': checked, 'internal_links_checked': links, 'optional_resources': optional, 'errors': errors}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())

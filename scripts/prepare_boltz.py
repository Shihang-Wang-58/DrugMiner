#!/usr/bin/env python3
"""Explicitly download Boltz2 weights and CCD assets using the Boltz2 environment."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    cache = ROOT / 'cache/boltz'
    weights = ROOT / 'weights/boltz'
    cache.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    names = ['boltz2_conf.ckpt', 'boltz2_aff.ckpt']
    for name in names:
        stored, link = weights / name, cache / name
        if stored.is_file() and not link.exists():
            if link.is_symlink():
                link.unlink()
            link.symlink_to(os.path.relpath(stored, cache))
    source = ROOT / 'external/boltz/src'
    if source.is_dir():
        sys.path.insert(0, str(source))
    from boltz.main import download_boltz2
    print('Preparing Boltz2 resources; missing checkpoints and ligand dictionary are multi-GB downloads.')
    download_boltz2(cache)
    for name in names:
        stored, downloaded = weights / name, cache / name
        if downloaded.is_file() and not downloaded.is_symlink() and not stored.exists():
            downloaded.replace(stored)
            downloaded.symlink_to(os.path.relpath(stored, cache))
    if not (cache / 'mols').is_dir():
        raise RuntimeError('Boltz ligand dictionary was not extracted.')
    print('Boltz2 resources ready.')


if __name__ == '__main__':
    main()

"""Reproducibility manifests for DrugMiner research artifacts."""

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def software_versions(packages: Iterable[str] = ()) -> Dict[str, str]:
    values = {"python": platform.python_version()}
    for package in packages:
        try:
            values[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            values[package] = "not-installed"
    return values


def build_manifest(
    *,
    artifact_type: str,
    job_id: Optional[str] = None,
    source_version: str = "unknown",
    random_seed: Optional[int] = None,
    inputs: Optional[list] = None,
    models: Optional[Dict[str, Any]] = None,
    providers: Optional[Dict[str, Any]] = None,
    warnings: Optional[list] = None,
    failures: Optional[list] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": "1.0",
        "artifact_type": artifact_type,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "job_id": job_id,
        "source_version": source_version,
        "random_seed": random_seed,
        "inputs": list(inputs or []),
        "software": software_versions(("numpy", "pandas", "rdkit", "torch", "dgl")),
        "models": dict(models or {}),
        "providers": dict(providers or {}),
        "warnings": list(warnings or []),
        "failures": list(failures or []),
        "outputs": [],
    }


def write_manifest(path: Path, manifest: Dict[str, Any], output_path: Optional[Path] = None) -> Path:
    payload = dict(manifest)
    if output_path and output_path.exists():
        payload["outputs"] = [{
            "path": output_path.name,
            "size": output_path.stat().st_size,
            "sha256": file_sha256(output_path),
        }]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return path

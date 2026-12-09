"""Prepare pinned external suites without modifying the application environment."""

import hashlib
import json
import random
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from evaluation.contracts import ROOT, sha256_file, utc_now


CONFIG_PATH = ROOT / "evaluation" / "external_suites.json"
DATA_ROOT = ROOT / "evaluation" / "external_data"


def suite_config(name: str) -> Dict[str, Any]:
    payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "3.0":
        raise ValueError("external_suites.json must use schema_version 3.0")
    suites = payload["suites"]
    if name not in suites:
        raise ValueError("Unknown external suite: %s" % name)
    return dict(suites[name])


def _download(url: str, target: Path, expected_sha256: str = "") -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        digest = sha256_file(target)
    else:
        with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        digest = sha256_file(target)
    if expected_sha256 and digest != expected_sha256:
        target.unlink(missing_ok=True)
        raise ValueError("Checksum mismatch for %s" % url)
    return digest


def _archive_root_name(config: Dict[str, Any]) -> str:
    repository_name = str(config["repository"]).rstrip("/").rsplit("/", 1)[-1]
    return "%s-%s" % (repository_name, config["commit"])


def _extract_archive(archive: Path, source_dir: Path, expected_root: str) -> Path:
    root_path = source_dir / expected_root
    if root_path.is_dir():
        return root_path
    if source_dir.exists() and any(source_dir.iterdir()):
        raise FileExistsError(
            "Source directory is not empty and lacks pinned root %s: %s"
            % (expected_root, source_dir)
        )
    source_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = source_dir.resolve()
    with tarfile.open(str(archive), "r:gz") as handle:
        for member in handle.getmembers():
            destination = (source_dir / member.name).resolve()
            if resolved_root not in destination.parents and destination != resolved_root:
                raise ValueError("Unsafe path in external archive: %s" % member.name)
            if member.issym() or member.islnk():
                raise ValueError("Links are not accepted in external archives")
            if not (member.isfile() or member.isdir()):
                raise ValueError("Unsupported archive member: %s" % member.name)
        handle.extractall(str(source_dir))
    if not root_path.is_dir():
        raise ValueError("Archive did not contain expected root directory %s" % expected_root)
    return root_path


def prepare_pinned_source(
    name: str,
    config: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    archive = output_dir / ("%s.tar.gz" % name)
    digest = _download(config["archive_url"], archive, config.get("sha256") or "")
    source_root = _extract_archive(
        archive,
        output_dir / "source",
        _archive_root_name(config),
    )
    return {
        "archive": str(archive),
        "archive_sha256": digest,
        "source_root": str(source_root),
        "repository": config["repository"],
        "commit": config["commit"],
    }


def prepared_source_root(name: str, prepared_root: Path) -> Path:
    config = suite_config(name)
    root = (
        prepared_root / "source" / _archive_root_name(config)
    ).resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            "Pinned %s source is not prepared; run python -m evaluation prepare %s"
            % (name, name)
        )
    return root


def prepare_labbench2(config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    source = prepare_pinned_source("labbench2", config, output_dir)
    return {
        **source,
        "dataset": config["dataset"],
        "dataset_revision": config["dataset_revision"],
        "dataset_access": config["dataset_access"],
        "tags": list(config["tags"]),
        "mode": config["mode"],
        "instruction": (
            "Accept the gated dataset terms and export HF_TOKEN before running "
            "python -m evaluation run-labbench2."
        ),
    }


def _task_ids(path: Path) -> List[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(values) != len(set(values)):
        raise ValueError("SMDD-Lite task file contains duplicate IDs")
    return values


def prepare_smdd_lite(config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    source = prepare_pinned_source("smdd_lite", config, output_dir)
    source_root = Path(source["source_root"])
    task_file = source_root / config["task_file"]
    observed_digest = sha256_file(task_file)
    if observed_digest != config["task_file_sha256"]:
        raise ValueError("SMDD-Lite task selection checksum does not match the pinned manifest")
    task_ids = _task_ids(task_file)
    if len(task_ids) != int(config["required_tasks"]):
        raise ValueError(
            "SMDD-Lite contains %d tasks; expected %d"
            % (len(task_ids), int(config["required_tasks"]))
        )
    notice = {
        "dataset": config["dataset"],
        "dataset_revision": config["dataset_revision"],
        "dataset_file": config["dataset_file"],
        "dataset_file_sha256": config["dataset_file_sha256"],
        "dataset_file_size": config["dataset_file_size"],
        "dataset_license": config["dataset_license"],
        "task_count": len(task_ids),
        "task_file_sha256": observed_digest,
        "source_license": config["source_license"],
        "redistribute_source": bool(config["redistribute_source"]),
        "instruction": (
            "Download the pinned Hugging Face archive separately, extract it as "
            "<source_root>/tasks, then build the two official Docker images."
        ),
    }
    notice_path = output_dir / "DATASET.json"
    notice_path.write_text(json.dumps(notice, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**source, **notice, "notice": str(notice_path)}


def prepare_tdc(config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    try:
        from tdc.benchmark_group import admet_group
    except ImportError as exc:
        raise RuntimeError(
            "PyTDC is required only for data preparation; install "
            "requirements/evaluation-data.txt in a separate evaluation environment"
        ) from exc
    group = admet_group(path=str(output_dir / "tdc_cache"))
    prepared = {}
    for dataset in config["datasets"]:
        benchmark = group.get(dataset)
        dataset_dir = output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        train_val = _normalize_tdc_frame(benchmark["train_val"])
        test = _normalize_tdc_frame(benchmark["test"])
        train, valid = _scaffold_train_valid(train_val, seed=1207, valid_fraction=0.1)
        train_val.to_csv(dataset_dir / "train_val.csv", index=False)
        train.to_csv(dataset_dir / "train.csv", index=False)
        valid.to_csv(dataset_dir / "valid.csv", index=False)
        test.to_csv(dataset_dir / "test.csv", index=False)
        prepared[dataset] = {
            "train": str(dataset_dir / "train.csv"),
            "valid": str(dataset_dir / "valid.csv"),
            "train_val": str(dataset_dir / "train_val.csv"),
            "test": str(dataset_dir / "test.csv"),
            "split_seed": 1207,
            "split_method": "murcko_scaffold",
        }
    return {"datasets": prepared}


def _normalize_tdc_frame(frame):
    lowered = {str(column).lower(): column for column in frame.columns}
    smiles = lowered.get("drug") or lowered.get("smiles")
    label = lowered.get("y") or lowered.get("label")
    if not smiles or not label:
        raise ValueError("TDC benchmark data lacks Drug/Y columns")
    return (
        frame[[smiles, label]]
        .rename(columns={smiles: "SMILES", label: "Label"})
        .reset_index(drop=True)
    )


def _scaffold_train_valid(frame, seed: int, valid_fraction: float):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    groups = {}
    for index, smiles in enumerate(frame["SMILES"].astype(str)):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            scaffold = "INVALID:" + smiles
        else:
            core = MurckoScaffold.GetScaffoldForMol(molecule)
            scaffold = Chem.MolToSmiles(core) if core is not None else ""
            scaffold = scaffold or Chem.MolToSmiles(molecule)
        groups.setdefault(scaffold, []).append(index)
    rng = random.Random(seed)
    buckets = list(groups.values())
    rng.shuffle(buckets)
    buckets.sort(key=len, reverse=True)
    valid_target = max(1, int(round(len(frame) * valid_fraction)))
    valid_indices = []
    train_indices = []
    for bucket in buckets:
        if len(valid_indices) < valid_target and (
            len(valid_indices) + len(bucket) <= valid_target or not valid_indices
        ):
            valid_indices.extend(bucket)
        else:
            train_indices.extend(bucket)
    if not train_indices or not valid_indices:
        raise ValueError("Could not create non-empty scaffold train/validation splits")
    return (
        frame.iloc[train_indices].reset_index(drop=True),
        frame.iloc[valid_indices].reset_index(drop=True),
    )


def prepare_posebusters(config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    notice = output_dir / "DOWNLOAD.json"
    payload = {
        "source_url": config["source_url"],
        "doi": config.get("doi"),
        "license": config["license"],
        "instruction": (
            "Download the PoseBusters Benchmark Set from the pinned record, then run "
            "python -m evaluation select-docking --source <metadata.csv>."
        ),
    }
    notice.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"notice": str(notice), **payload}


def prepare_suite(
    name: str,
    output_dir: Path = DATA_ROOT,
    dry_run: bool = False,
) -> Dict[str, Any]:
    config = suite_config(name)
    destination = output_dir / name
    plan = {
        "schema_version": "3.0",
        "suite": name,
        "destination": str(destination),
        "source": config,
        "prepared_at": utc_now(),
    }
    if dry_run:
        return {**plan, "dry_run": True}
    destination.mkdir(parents=True, exist_ok=True)
    if name == "labbench2":
        result = prepare_labbench2(config, destination)
    elif name == "smdd_lite":
        result = prepare_smdd_lite(config, destination)
    elif name == "tdc_admet":
        result = prepare_tdc(config, destination)
    elif name == "posebusters":
        result = prepare_posebusters(config, destination)
    else:
        raise ValueError("No preparer for %s" % name)
    manifest = {**plan, "dry_run": False, "result": result}
    manifest_path = destination / "prepare-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest

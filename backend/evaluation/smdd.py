"""Prepare, probe, and run the official SMDD-Bench Lite workflow."""

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evaluation.contracts import (
    MODEL_PROFILES_PATH,
    ROOT,
    ModelProfile,
    get_model_profile,
    make_manifest,
    sha256_file,
)
from evaluation.external import CONFIG_PATH, prepared_source_root, suite_config


DEFAULT_PREPARED_ROOT = ROOT / "evaluation" / "external_data" / "smdd_lite"
PINNED_LAUNCHER_PATH = ROOT / "evaluation" / "adapters" / "run_smdd_pinned.py"
_RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _task_ids(path: Path) -> List[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(values) != len(set(values)):
        raise ValueError("SMDD-Lite task file contains duplicate IDs")
    return values


def _validate_task_inventory(
    source_root: Path,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    task_file = source_root / config["task_file"]
    task_ids = _task_ids(task_file) if task_file.is_file() else []
    selected_present = [
        task_id
        for task_id in task_ids
        if (source_root / "tasks" / task_id / "task.yaml").is_file()
    ]
    all_tasks = (
        [
            path
            for path in (source_root / "tasks").iterdir()
            if path.is_dir() and (path / "task.yaml").is_file()
        ]
        if (source_root / "tasks").is_dir()
        else []
    )
    return {
        "task_file_present": task_file.is_file(),
        "task_file_sha256": sha256_file(task_file) if task_file.is_file() else None,
        "selected_count": len(task_ids),
        "selected_present": len(selected_present),
        "total_tasks_present": len(all_tasks),
        "all_selected_present": len(selected_present) == len(task_ids) and bool(task_ids),
    }


def install_smdd_dataset(
    prepared_root: Path,
    archive_path: Path,
) -> Dict[str, Any]:
    config = suite_config("smdd_lite")
    source_root = prepared_source_root("smdd_lite", prepared_root)
    archive = archive_path.resolve()
    if not archive.is_file():
        raise FileNotFoundError("SMDD task archive not found: %s" % archive)
    if archive.stat().st_size != int(config["dataset_file_size"]):
        raise ValueError("SMDD task archive size does not match the pinned dataset")
    digest = sha256_file(archive)
    if digest != config["dataset_file_sha256"]:
        raise ValueError("SMDD task archive checksum does not match the pinned dataset")

    tasks_destination = source_root / "tasks"
    if tasks_destination.exists():
        raise FileExistsError(
            "SMDD tasks already exist; refusing to replace them: %s"
            % tasks_destination
        )

    prepared_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="smdd-dataset-",
        dir=str(prepared_root),
    ) as temporary:
        staging = Path(temporary)
        resolved_staging = staging.resolve()
        with tarfile.open(str(archive), "r:*") as handle:
            members = handle.getmembers()
            for member in members:
                destination = (staging / member.name).resolve()
                if (
                    resolved_staging not in destination.parents
                    and destination != resolved_staging
                ):
                    raise ValueError("Unsafe path in SMDD task archive")
                parts = Path(member.name).parts
                if not parts or parts[0] != "tasks":
                    raise ValueError(
                        "SMDD dataset archive must contain only a tasks/ root"
                    )
                if member.issym() or member.islnk():
                    raise ValueError("Links are not accepted in the SMDD archive")
                if not (member.isfile() or member.isdir()):
                    raise ValueError("Unsupported SMDD archive member")
            handle.extractall(str(staging))
        staged_tasks = staging / "tasks"
        if not staged_tasks.is_dir():
            raise ValueError("SMDD archive did not produce a tasks directory")
        shutil.move(str(staged_tasks), str(tasks_destination))

    inventory = _validate_task_inventory(source_root, config)
    if inventory["selected_count"] != int(config["required_tasks"]):
        raise ValueError("Pinned SMDD-Lite task count is invalid")
    if not inventory["all_selected_present"]:
        raise ValueError("SMDD archive is missing selected Lite tasks")
    if inventory["total_tasks_present"] != int(config["required_total_tasks"]):
        raise ValueError(
            "SMDD archive has %d tasks; expected %d"
            % (
                inventory["total_tasks_present"],
                int(config["required_total_tasks"]),
            )
        )

    provenance = {
        "schema_version": "3.0",
        "dataset": config["dataset"],
        "dataset_revision": config["dataset_revision"],
        "dataset_file": config["dataset_file"],
        "dataset_file_sha256": digest,
        "dataset_file_size": archive.stat().st_size,
        "dataset_license": config["dataset_license"],
        "inventory": inventory,
    }
    provenance_path = prepared_root / "dataset-provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {**provenance, "provenance": str(provenance_path)}


def _probe(command: List[str], timeout: int = 10) -> Tuple[bool, str]:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, "%s: %s" % (type(exc).__name__, exc)
    output = (completed.stdout or completed.stderr or "").strip()
    return completed.returncode == 0, output


def _smdd_python(source_root: Optional[Path]) -> str:
    override = os.getenv("DRUGMINER_SMDD_PYTHON")
    if override:
        return str(Path(override).expanduser().resolve())
    if source_root:
        venv_python = source_root / ".venv" / "bin" / "python"
        if venv_python.is_file():
            return str(venv_python)
    return sys.executable


def _litellm_model(profile: ModelProfile) -> Optional[str]:
    override = os.getenv("DRUGMINER_SMDD_MODEL")
    if override:
        return override
    if profile.provider == "deepseek":
        return (
            profile.model
            if profile.model.startswith("deepseek/")
            else "deepseek/%s" % profile.model
        )
    return None


def smdd_readiness(
    prepared_root: Path = DEFAULT_PREPARED_ROOT,
    model_profile_id: Optional[str] = None,
) -> Dict[str, Any]:
    config = suite_config("smdd_lite")
    expected_root = (
        prepared_root
        / "source"
        / ("SMDD-Bench-%s" % config["commit"])
    ).resolve()
    source_ready = expected_root.is_dir()
    inventory = (
        _validate_task_inventory(expected_root, config)
        if source_ready
        else {
            "task_file_present": False,
            "task_file_sha256": None,
            "selected_count": 0,
            "selected_present": 0,
            "total_tasks_present": 0,
            "all_selected_present": False,
        }
    )
    provenance_path = prepared_root / "dataset-provenance.json"
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        provenance = {}
    provenance_valid = bool(
        provenance.get("dataset_revision") == config["dataset_revision"]
        and provenance.get("dataset_file_sha256") == config["dataset_file_sha256"]
    )

    docker_path = shutil.which("docker")
    docker_ok, docker_security = (
        _probe([docker_path, "info", "--format", "{{json .SecurityOptions}}"])
        if docker_path
        else (False, "docker CLI not found")
    )
    docker_rootless = docker_ok and "rootless" in docker_security.lower()
    agent_image = (
        _probe([docker_path, "image", "inspect", "smdd-agent"])[0]
        if docker_path and docker_ok
        else False
    )
    evaluator_image = (
        _probe([docker_path, "image", "inspect", "smdd-evals"])[0]
        if docker_path and docker_ok
        else False
    )
    gpu_ok, gpu_output = _probe(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"]
    )
    gpu_count = (
        len([line for line in gpu_output.splitlines() if line.strip()])
        if gpu_ok
        else 0
    )

    profile = get_model_profile(model_profile_id)
    model = _litellm_model(profile)
    key_ready = bool(
        not profile.requires_api_key
        or (profile.api_key_env and os.getenv(profile.api_key_env))
    )
    python_executable = _smdd_python(expected_root if source_ready else None)
    python_ok, python_output = _probe(
        [python_executable, "-c", "import dotenv, yaml"],
    )
    task_file_digest_ok = bool(
        inventory["task_file_sha256"] == config["task_file_sha256"]
    )
    checks = {
        "source_prepared": source_ready,
        "source_commit_pinned": len(str(config.get("commit") or "")) == 40,
        "source_license_restriction_recorded": (
            config.get("source_license") == "not-declared"
            and config.get("redistribute_source") is False
        ),
        "dataset_provenance_valid": provenance_valid,
        "lite_task_file_valid": (
            task_file_digest_ok
            and inventory["selected_count"] == int(config["required_tasks"])
        ),
        "all_lite_tasks_present": bool(inventory["all_selected_present"]),
        "full_task_inventory_present": (
            inventory["total_tasks_present"]
            == int(config["required_total_tasks"])
        ),
        "docker_daemon_available": docker_ok,
        "docker_rootless": docker_rootless,
        "smdd_agent_image_present": agent_image,
        "smdd_evaluator_image_present": evaluator_image,
        "gpu_available": gpu_count > 0,
        "python_dependencies_available": python_ok,
        "model_mapping_supported": model is not None,
        "model_key_configured": key_ready,
        "pinned_launcher_present": PINNED_LAUNCHER_PATH.is_file(),
    }
    return {
        "ready": all(checks.values()),
        "checks": checks,
        "source_root": str(expected_root),
        "inventory": inventory,
        "dataset_revision": config["dataset_revision"],
        "source_license": config["source_license"],
        "dataset_license": config["dataset_license"],
        "redistribute_source": config["redistribute_source"],
        "docker_security": docker_security if docker_ok else None,
        "gpu_count": gpu_count,
        "python": python_executable,
        "python_probe": python_output if not python_ok else "ok",
        "litellm_model": model,
        "profile": profile.run_descriptor(),
    }


def _validate_gpu_list(gpus: str) -> str:
    values = [item.strip() for item in gpus.split(",") if item.strip()]
    if not values or any(not item.isdigit() for item in values):
        raise ValueError("gpus must be a comma-separated list of numeric indices")
    if len(values) != len(set(values)):
        raise ValueError("gpus contains duplicate indices")
    return ",".join(values)


def run_smdd_lite(
    prepared_root: Path,
    output_path: Path,
    run_name: str,
    *,
    model_profile_id: Optional[str] = None,
    seed: int = 2026,
    gpus: str = "0,1,2,3",
    workers: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    if not _RUN_NAME_PATTERN.fullmatch(run_name):
        raise ValueError(
            "run_name must contain only letters, digits, dot, underscore, and dash"
        )
    if workers is not None and workers < 1:
        raise ValueError("workers must be positive")
    gpu_list = _validate_gpu_list(gpus)
    readiness = smdd_readiness(prepared_root, model_profile_id)
    source_root = Path(readiness["source_root"])
    profile = get_model_profile(model_profile_id)
    config = suite_config("smdd_lite")
    task_file = source_root / config["task_file"]
    tasks_dir = source_root / "tasks"
    results_root = source_root / "results"
    agent_results = results_root / run_name
    evaluation_name = run_name + "-evaluation"
    evaluation_results = results_root / evaluation_name
    python_executable = readiness["python"]
    litellm_model = readiness["litellm_model"]

    agent_command = [
        python_executable,
        str(PINNED_LAUNCHER_PATH),
        "--run-name",
        run_name,
        "--tasks-dir",
        str(tasks_dir),
        "--results-dir",
        str(results_root),
        "--task-file",
        str(task_file),
        "--model",
        str(litellm_model),
        "--gpus",
        gpu_list,
    ]
    evaluator_command = [
        python_executable,
        "-m",
        "evaluator.evaluate",
        "--run-name",
        evaluation_name,
        "--agent-outputs",
        str(agent_results),
        "--tasks-dir",
        str(tasks_dir),
        "--task-file",
        str(task_file),
        "--gpus",
        gpu_list,
    ]
    if workers is not None:
        agent_command.extend(["--workers", str(workers)])
        evaluator_command.extend(["--workers", str(workers)])

    plan = {
        "schema_version": "3.0",
        "suite": "smdd_lite",
        "agent_mode": "official_standardized_harness",
        "run_name": run_name,
        "seed": seed,
        "gpus": gpu_list,
        "workers": workers,
        "model_profile": profile.run_descriptor(seed=seed),
        "litellm_model": litellm_model,
        "source_commit": config["commit"],
        "dataset_revision": config["dataset_revision"],
        "agent_command": agent_command,
        "evaluator_command": evaluator_command,
        "output": str(output_path),
        "readiness": readiness,
    }
    if dry_run:
        return {**plan, "dry_run": True}
    if not readiness["ready"]:
        failures = [
            key for key, passed in readiness["checks"].items() if not passed
        ]
        raise RuntimeError("SMDD-Lite is not ready: %s" % ", ".join(failures))
    if output_path.exists():
        raise FileExistsError("SMDD-Lite output already exists: %s" % output_path)
    if agent_results.exists() or evaluation_results.exists():
        raise FileExistsError(
            "SMDD run name already exists; choose a new --run-name"
        )

    source_root = prepared_source_root("smdd_lite", prepared_root)
    env = dict(os.environ)
    env["DRUGMINER_SMDD_SOURCE_ROOT"] = str(source_root)
    env["DRUGMINER_SMDD_SEED"] = str(seed)
    env["DRUGMINER_SMDD_TEMPERATURE"] = str(
        profile.parameters.get("temperature", 0)
    )

    agent_process = subprocess.run(
        agent_command,
        cwd=str(source_root),
        env=env,
        check=False,
    )
    if agent_process.returncode != 0:
        raise RuntimeError(
            "Official SMDD agent harness exited with code %d"
            % agent_process.returncode
        )
    evaluator_process = subprocess.run(
        evaluator_command,
        cwd=str(source_root),
        env=env,
        check=False,
    )
    if evaluator_process.returncode != 0:
        raise RuntimeError(
            "Official SMDD evaluator exited with code %d"
            % evaluator_process.returncode
        )

    agent_summary_path = agent_results / "agent_summary.json"
    evaluator_summary_path = evaluation_results / "summary.json"
    if not agent_summary_path.is_file() or not evaluator_summary_path.is_file():
        raise RuntimeError("Official SMDD harness did not produce both summaries")
    agent_summary = json.loads(agent_summary_path.read_text(encoding="utf-8"))
    evaluator_summary = json.loads(
        evaluator_summary_path.read_text(encoding="utf-8")
    )
    normalized = {
        "schema_version": "3.0",
        "suite": "smdd_lite",
        "agent_mode": "official_standardized_harness",
        "source_commit": config["commit"],
        "dataset_revision": config["dataset_revision"],
        "task_file_sha256": config["task_file_sha256"],
        "model_profile": profile.run_descriptor(seed=seed),
        "seed": seed,
        "run_name": run_name,
        "agent_summary": agent_summary,
        "evaluator_summary": evaluator_summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(normalized, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    provenance_path = prepared_root / "dataset-provenance.json"
    manifest = make_manifest(
        "smdd-lite",
        "external-standardized-agent",
        [
            CONFIG_PATH,
            MODEL_PROFILES_PATH,
            task_file,
            provenance_path,
            source_root / "requirements.txt",
            source_root / "agent_env" / "Dockerfile",
            source_root / "evaluator" / "Dockerfile",
        ],
        seed=seed,
        models={"profile": profile.run_descriptor(seed=seed)},
        warnings=[
            "SMDD-Bench source code has no declared repository license; do not "
            "redistribute it without permission.",
            "This public suite uses the official standardized SMDD agent harness. "
            "DrugMiner workflow orchestration is evaluated by the custom Agent and "
            "Campaign suites.",
        ],
    )
    manifest["external_suite"] = {
        "repository": config["repository"],
        "commit": config["commit"],
        "dataset": config["dataset"],
        "dataset_revision": config["dataset_revision"],
        "task_file_sha256": config["task_file_sha256"],
    }
    manifest["commands"] = {
        "agent": agent_command,
        "evaluator": evaluator_command,
    }
    manifest["outputs"] = [
        {
            "path": str(output_path),
            "sha256": sha256_file(output_path),
            "tasks": evaluator_summary.get("tasks_evaluated"),
            "passed": evaluator_summary.get("tasks_passed"),
        },
        {
            "path": str(agent_summary_path),
            "sha256": sha256_file(agent_summary_path),
        },
        {
            "path": str(evaluator_summary_path),
            "sha256": sha256_file(evaluator_summary_path),
        },
    ]
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        **plan,
        "dry_run": False,
        "summary": {
            "tasks_evaluated": evaluator_summary.get("tasks_evaluated"),
            "tasks_passed": evaluator_summary.get("tasks_passed"),
            "tasks_failed": evaluator_summary.get("tasks_failed"),
            "tasks_errored": evaluator_summary.get("tasks_errored"),
        },
        "manifest": str(manifest_path),
    }

"""Run LABBench2 through its official harness and DrugMiner AgentRunner."""

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.agent_runner import VARIANTS
from evaluation.contracts import (
    MODEL_PROFILES_PATH,
    ROOT,
    get_model_profile,
    make_manifest,
    sha256_file,
)
from evaluation.external import CONFIG_PATH, prepared_source_root, suite_config


LABBENCH2_TAGS = ("litqa3", "dbqa2")
DEFAULT_PREPARED_ROOT = ROOT / "evaluation" / "external_data" / "labbench2"
RUNNER_PATH = ROOT / "evaluation" / "adapters" / "labbench2_drugminer.py"
PINNED_LAUNCHER_PATH = ROOT / "evaluation" / "adapters" / "run_labbench2_pinned.py"


def _python_command(source_root: Optional[Path]) -> List[str]:
    override = os.getenv("DRUGMINER_LABBENCH_PYTHON")
    if override:
        return [str(Path(override).expanduser().resolve())]
    if source_root:
        venv_python = source_root / ".venv" / "bin" / "python"
        if venv_python.is_file():
            return [str(venv_python)]
    uv = shutil.which("uv")
    if uv:
        return [uv, "run", "python"]
    return [sys.executable]


def _dependency_probe(command: List[str], source_root: Path):
    try:
        completed = subprocess.run(
            command
            + [
                "-c",
                "import datasets, pydantic_ai, pydantic_evals",
            ],
            cwd=str(source_root),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, "%s: %s" % (type(exc).__name__, exc)
    detail = (completed.stderr or completed.stdout or "").strip()
    return completed.returncode == 0, detail[-1000:]


def _api_probe(base_url: str):
    try:
        with urllib.request.urlopen(
            base_url.rstrip("/") + "/health/live",
            timeout=5,
        ) as response:
            return response.status == 200, None
    except (urllib.error.URLError, OSError) as exc:
        return False, "%s: %s" % (type(exc).__name__, exc)


def labbench2_readiness(
    prepared_root: Path = DEFAULT_PREPARED_ROOT,
    model_profile_id: Optional[str] = None,
) -> Dict[str, Any]:
    config = suite_config("labbench2")
    expected_root = (
        prepared_root
        / "source"
        / ("labbench2-%s" % config["commit"])
    ).resolve()
    source_ready = expected_root.is_dir()
    backend = os.getenv("DRUGMINER_LABBENCH_BACKEND", "api").strip().lower()
    if backend not in {"api", "inprocess"}:
        raise ValueError("DRUGMINER_LABBENCH_BACKEND must be api or inprocess")
    api_url = os.getenv(
        "DRUGMINER_LABBENCH_API_URL",
        "http://127.0.0.1:8001",
    )
    api_token_ready = bool(os.getenv("DRUGMINER_LABBENCH_API_TOKEN"))
    api_live, api_detail = (
        _api_probe(api_url)
        if backend == "api"
        else (True, None)
    )
    api_declared = bool(
        backend != "api"
        or os.getenv(
            "DRUGMINER_ENABLE_EVALUATION_API",
            "false",
        ).lower()
        == "true"
        or os.getenv(
            "DRUGMINER_LABBENCH_ASSUME_API_READY",
            "false",
        ).lower()
        == "true"
    )
    profile = get_model_profile(model_profile_id)
    key_ready = bool(
        not profile.requires_api_key
        or (profile.api_key_env and os.getenv(profile.api_key_env))
    )
    python_command = _python_command(expected_root if source_ready else None)
    executor_ready = bool(
        (len(python_command) == 1 and Path(python_command[0]).is_file())
        or shutil.which(python_command[0])
    )
    dependencies_ready, dependency_detail = (
        _dependency_probe(python_command, expected_root)
        if source_ready and executor_ready
        else (False, "Python executor or source is unavailable")
    )
    checks = {
        "backend_supported": backend in {"api", "inprocess"},
        "evaluation_api_token_configured": (
            api_token_ready if backend == "api" else True
        ),
        "evaluation_api_live": api_live,
        "evaluation_api_declared_enabled": api_declared,
        "source_prepared": source_ready,
        "official_harness_present": bool(
            source_ready and (expected_root / "evals" / "run_evals.py").is_file()
        ),
        "dataset_revision_pinned": len(str(config.get("dataset_revision") or "")) == 40,
        "hf_token_configured": bool(
            os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        ),
        "model_key_configured": key_ready,
        "runner_present": RUNNER_PATH.is_file(),
        "python_executor_available": executor_ready,
        "harness_dependencies_available": dependencies_ready,
    }
    return {
        "ready": all(checks.values()),
        "checks": checks,
        "source_root": str(expected_root),
        "dataset": config["dataset"],
        "dataset_revision": config["dataset_revision"],
        "backend": backend,
        "api_url": api_url if backend == "api" else None,
        "api_probe": "ok" if api_live else api_detail,
        "profile": profile.run_descriptor(),
        "python_command": python_command,
        "dependency_probe": "ok" if dependencies_ready else dependency_detail,
    }


def _command(
    source_root: Path,
    tag: str,
    report_path: Path,
    mode: str,
    parallel: int,
    limit: int,
) -> List[str]:
    runner_spec = "external:%s:DrugMinerRunner" % RUNNER_PATH
    command = _python_command(source_root) + [
        str(PINNED_LAUNCHER_PATH),
        "--agent",
        runner_spec,
        "--tag",
        tag,
        "--mode",
        mode,
        "--parallel",
        str(parallel),
        "--report-path",
        str(report_path.resolve()),
    ]
    if limit:
        command.extend(["--limit", str(limit)])
    return command


def _report_metrics(report: Dict[str, Any]) -> Dict[str, Any]:
    summary = dict(report.get("summary") or {})
    scores = dict(summary.get("average_scores") or {})
    return {
        "tasks": int(summary.get("total_questions") or 0),
        "completed": int(summary.get("total_completed") or 0),
        "failures": int(summary.get("total_failures") or 0),
        "accuracy": scores.get("HybridEvaluator"),
        "average_duration": summary.get("average_duration"),
        "usage": dict(report.get("usage") or {}),
    }


def run_labbench2(
    prepared_root: Path,
    tag: str,
    variant: str,
    report_path: Path,
    *,
    model_profile_id: Optional[str] = None,
    seed: int = 2026,
    mode: str = "inject",
    parallel: int = 1,
    limit: int = 0,
    dry_run: bool = False,
    overwrite: bool = False,
) -> Dict[str, Any]:
    if tag not in LABBENCH2_TAGS:
        raise ValueError("LABBench2 tag must be one of: %s" % ", ".join(LABBENCH2_TAGS))
    if variant not in VARIANTS:
        raise ValueError("Unknown DrugMiner variant: %s" % variant)
    if mode != "inject":
        raise ValueError(
            "The validated DrugMiner LABBench2 path uses --mode inject; "
            "binary file mode requires a separate reviewed adapter"
        )
    if parallel < 1:
        raise ValueError("parallel must be positive")
    if limit < 0:
        raise ValueError("limit cannot be negative")

    config = suite_config("labbench2")
    readiness = labbench2_readiness(prepared_root, model_profile_id)
    source_root = Path(readiness["source_root"])
    profile = get_model_profile(model_profile_id)
    command = _command(source_root, tag, report_path, mode, parallel, limit)
    plan = {
        "schema_version": "3.0",
        "suite": "labbench2",
        "tag": tag,
        "variant": variant,
        "mode": mode,
        "seed": seed,
        "limit": limit or None,
        "parallel": parallel,
        "report": str(report_path),
        "source_commit": config["commit"],
        "dataset_revision": config["dataset_revision"],
        "model_profile": profile.run_descriptor(seed=seed),
        "command": command,
        "readiness": readiness,
    }
    if dry_run:
        return {**plan, "dry_run": True}
    if not readiness["ready"]:
        failed = [
            key
            for key, passed in readiness["checks"].items()
            if not passed
        ]
        raise RuntimeError(
            "LABBench2 is not ready: %s" % ", ".join(failed)
        )

    source_root = prepared_source_root("labbench2", prepared_root)
    if report_path.exists() and not overwrite:
        raise FileExistsError(
            "LABBench2 report exists; use --overwrite: %s" % report_path
        )
    if overwrite:
        report_path.unlink(missing_ok=True)
        report_path.with_suffix(".txt").unlink(missing_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    previous_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(ROOT)
        if not previous_pythonpath
        else str(ROOT) + os.pathsep + previous_pythonpath
    )
    env["DRUGMINER_MODEL_PROFILE"] = profile.profile_id
    env["DRUGMINER_LABBENCH_VARIANT"] = variant
    env["DRUGMINER_LABBENCH_SEED"] = str(seed)
    env["DRUGMINER_LABBENCH_SOURCE_ROOT"] = str(source_root)
    env["DRUGMINER_LABBENCH_DATASET_REVISION"] = config["dataset_revision"]

    completed = subprocess.run(
        command,
        cwd=str(source_root),
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Official LABBench2 harness exited with code %d" % completed.returncode
        )
    if not report_path.is_file():
        raise RuntimeError("Official LABBench2 harness produced no JSON report")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = _report_metrics(report)
    manifest = make_manifest(
        "labbench2-%s" % tag,
        "external-system",
        [CONFIG_PATH, MODEL_PROFILES_PATH, source_root / "uv.lock"],
        seed=seed,
        models={
            "profile": profile.run_descriptor(seed=seed),
            "variant": variant,
        },
        warnings=[
            "The official report contains benchmark prompts and expected outputs; "
            "keep raw reports in the ignored evaluation/results directory."
        ],
    )
    manifest["external_suite"] = {
        "repository": config["repository"],
        "commit": config["commit"],
        "dataset": config["dataset"],
        "dataset_revision": config["dataset_revision"],
        "tag": tag,
        "mode": mode,
    }
    manifest["command"] = command
    manifest["outputs"] = [{
        "path": str(report_path),
        "sha256": sha256_file(report_path),
        "metrics": metrics,
    }]
    manifest_path = report_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        **plan,
        "dry_run": False,
        "metrics": metrics,
        "manifest": str(manifest_path),
    }


def run_labbench(*args, **kwargs):
    """Compatibility error for callers of the removed LAB-Bench v1 adapter."""
    raise RuntimeError(
        "LAB-Bench v1 was replaced by LABBench2. "
        "Use run_labbench2 or python -m evaluation run-labbench2."
    )

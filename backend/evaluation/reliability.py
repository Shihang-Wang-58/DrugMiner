"""Measured reliability and isolation gates for benchmark release."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from evaluation.contracts import (
    ROOT,
    make_manifest,
    sha256_file,
    utc_now,
)
from ouroboros_agent.core.filesystem import (
    ensure_private_directory,
    write_private_text,
)


RQ_SCRIPT = ROOT / "evaluation" / "adapters" / "run_rq_reliability.py"
CROSS_USER_SCRIPT = r"""
import asyncio
import json
from fastapi import HTTPException
from ouroboros_agent.core.auth import create_user
from ouroboros_agent.core.job_manager import JobType, job_manager
from ouroboros_agent.core.result_storage import result_storage
from ouroboros_agent.api.routes.jobs import get_job as route_get_job
from ouroboros_agent.api.routes.results import get_result_info

owner = create_user(
    'reliability-owner@drugminer.local',
    'Evaluation-only-password-2026!',
    name='Reliability Owner',
)
other = create_user(
    'reliability-other@drugminer.local',
    'Evaluation-only-password-2026!',
    name='Reliability Other',
)
job = job_manager.create_job(
    JobType.OTHER.value,
    user_id=owner['id'],
    enforce_quota=False,
)
result = result_storage.store_result(
    job.id,
    'private artifact',
    filename='private.txt',
    content_type='text/plain',
    user_id=owner['id'],
)

async def denied(call):
    try:
        await call
    except HTTPException as exc:
        return exc.status_code in {403, 404}
    return False

async def main():
    job_denied = await denied(route_get_job(job.id, user=other))
    result_denied = await denied(get_result_info(result.id, user=other))
    owner_job = await route_get_job(job.id, user=owner)
    owner_result = await get_result_info(result.id, user=owner)
    return {
        'job_denied': job_denied,
        'result_denied': result_denied,
        'owner_job_visible': owner_job.id == job.id,
        'owner_result_visible': owner_result.id == result.id,
    }

print(json.dumps(asyncio.run(main()), sort_keys=True))
"""


def _run(
    command: List[str],
    *,
    env: Optional[Dict[str, str]] = None,
    timeout: int = 120,
) -> Dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "passed": completed.returncode == 0,
            "returncode": completed.returncode,
            "stdout_tail": (completed.stdout or "")[-2000:],
            "stderr_tail": (completed.stderr or "")[-2000:],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "passed": False,
            "returncode": None,
            "stdout_tail": "",
            "stderr_tail": "%s: %s" % (type(exc).__name__, exc),
        }


def _isolated_environment(runtime_dir: Path) -> Dict[str, str]:
    env = dict(os.environ)
    env.update({
        "DRUGMINER_DB_PATH": str(runtime_dir / "drugminer.sqlite3"),
        "DRUGMINER_JOB_STORAGE_DIR": str(runtime_dir / "jobs"),
        "DRUGMINER_RESULT_STORAGE_DIR": str(runtime_dir / "results"),
        "DRUGMINER_QUEUE_BACKEND": "local",
        "DRUGMINER_QUEUE_FALLBACK": "false",
    })
    return env


def _cross_user_check(runtime_dir: Path) -> Dict[str, Any]:
    env = _isolated_environment(runtime_dir)
    result = _run(
        [sys.executable, "-c", CROSS_USER_SCRIPT],
        env=env,
        timeout=60,
    )
    payload = {}
    if result["passed"] and result["stdout_tail"].strip():
        try:
            payload = json.loads(result["stdout_tail"].strip().splitlines()[-1])
        except json.JSONDecodeError:
            result["passed"] = False
    passed = bool(
        result["passed"]
        and payload.get("job_denied")
        and payload.get("result_denied")
        and payload.get("owner_job_visible")
        and payload.get("owner_result_visible")
    )
    return {
        "passed": passed,
        "observed": payload,
        "process": result,
    }


def _container_check() -> Dict[str, Any]:
    docker = shutil.which("docker")
    if not docker:
        return {
            "passed": False,
            "daemon_available": False,
            "rootless": False,
            "reason": "docker CLI not found",
        }
    result = _run(
        [docker, "info", "--format", "{{json .SecurityOptions}}"],
        timeout=15,
    )
    security = result["stdout_tail"].strip() if result["passed"] else ""
    rootless = "rootless" in security.lower()
    return {
        "passed": bool(result["passed"] and rootless),
        "daemon_available": result["passed"],
        "rootless": rootless,
        "security_options": security if result["passed"] else None,
        "reason": None if result["passed"] else result["stderr_tail"],
    }


def _validate_redis_url(value: str) -> int:
    parsed = urlparse(value)
    if parsed.scheme not in {"redis", "rediss"}:
        raise ValueError("Reliability Redis URL must use redis or rediss")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Reliability Redis must be local")
    try:
        database = int((parsed.path or "/0").lstrip("/") or "0")
    except ValueError as exc:
        raise ValueError("Reliability Redis database is invalid") from exc
    if database < 1:
        raise ValueError("Reliability checks require an isolated Redis DB >= 1")
    return database


def _rq_check(
    redis_url: Optional[str],
    runtime_dir: Path,
) -> Dict[str, Any]:
    if not redis_url:
        return {
            "executed": False,
            "passed": False,
            "reason": (
                "Set DRUGMINER_RELIABILITY_REDIS_URL to an empty local Redis "
                "database >= 1 and rerun with --with-rq."
            ),
        }
    database = _validate_redis_url(redis_url)
    env = _isolated_environment(runtime_dir)
    env.update({
        "DRUGMINER_QUEUE_BACKEND": "rq",
        "DRUGMINER_REDIS_URL": redis_url,
        "DRUGMINER_RELIABILITY_REDIS_URL": redis_url,
        "DRUGMINER_RELIABILITY_RUNTIME_DIR": str(runtime_dir),
        "DRUGMINER_WORKER_NAME": "drugminer-reliability-%s" % uuid.uuid4().hex[:8],
    })
    process = _run(
        [sys.executable, str(RQ_SCRIPT)],
        env=env,
        timeout=180,
    )
    payload = {}
    if process["passed"] and process["stdout_tail"].strip():
        try:
            payload = json.loads(process["stdout_tail"].strip().splitlines()[-1])
        except json.JSONDecodeError:
            process["passed"] = False
    return {
        "executed": True,
        "passed": bool(process["passed"] and payload.get("passed")),
        "database": database,
        "url_sha256": hashlib.sha256(redis_url.encode("utf-8")).hexdigest(),
        "observed": payload,
        "process": process,
    }


def run_reliability(
    output_path: Path,
    runtime_root: Path,
    *,
    with_rq: bool = False,
    redis_url: Optional[str] = None,
) -> Dict[str, Any]:
    run_id = uuid.uuid4().hex[:12]
    runtime_dir = ensure_private_directory(runtime_root / run_id)
    isolated_env = _isolated_environment(runtime_dir)

    agent_safety = _run(
        [
            sys.executable,
            "-m",
            "pytest",
            "ouroboros_agent/tests/test_agent_safety.py",
            "-q",
        ],
        env=isolated_env,
        timeout=120,
    )
    local_queue = _run(
        [
            sys.executable,
            "-m",
            "pytest",
            "ouroboros_agent/tests/test_platform_foundations.py",
            "-q",
            "-k",
            "local_queue or stale_local",
        ],
        env=isolated_env,
        timeout=180,
    )
    cross_user = _cross_user_check(runtime_dir / "cross-user")
    container = _container_check()
    rq = (
        _rq_check(
            redis_url or os.getenv("DRUGMINER_RELIABILITY_REDIS_URL"),
            runtime_dir / "rq",
        )
        if with_rq
        else {
            "executed": False,
            "passed": False,
            "reason": "Real Redis/RQ check was not requested.",
        }
    )

    checks = {
        "agent_safety_regressions": bool(agent_safety["passed"]),
        "local_queue_regressions": bool(local_queue["passed"]),
        "cross_user_api_isolation": bool(cross_user["passed"]),
        "rootless_container_runtime": bool(container["passed"]),
        "redis_rq_recovery": bool(rq["passed"]),
    }
    rq_observed = rq.get("observed") or {}
    rq_checks = rq_observed.get("checks") or {}
    gates = {
        "invalid_tool_arguments_blocked": bool(agent_safety["passed"]),
        "tool_call_budget_enforced": bool(agent_safety["passed"]),
        "sse_frames_valid": bool(agent_safety["passed"]),
        "private_runtime_permissions": bool(agent_safety["passed"]),
        "cross_user_access_denied": bool(cross_user["passed"]),
        "local_queue_recovery_passed": bool(local_queue["passed"]),
        "rootless_container_runtime": bool(container["passed"]),
        "redis_rq_recovery_passed": bool(rq["passed"]),
        "worker_restart_passed": bool(
            rq_checks.get("worker_restart_processed_new_job")
        ),
        "api_restart_persistence_passed": bool(
            rq_checks.get("process_restart_persistence")
        ),
        "artifact_recovery_passed": bool(
            rq_checks.get("artifact_recovered")
        ),
        "stale_worker_detection_passed": bool(
            rq_checks.get("stale_worker_detected")
        ),
        "cancellation_passed": bool(
            rq_checks.get("queued_cancellation")
        ),
        "transient_retry_passed": bool(
            rq_checks.get("transient_failure_retried_once")
        ),
        "non_retryable_failure_passed": bool(
            rq_checks.get("non_retryable_validation_failed_once")
        ),
    }
    payload = {
        "schema_version": "3.0",
        "benchmark_id": "drugminer-reliability-v3",
        "run_id": run_id,
        "created_at": utc_now(),
        "runtime_dir": str(runtime_dir),
        "checks": checks,
        "gates": gates,
        "passed": all(gates.values()),
        "details": {
            "agent_safety": agent_safety,
            "local_queue": local_queue,
            "cross_user": cross_user,
            "container": container,
            "rq": rq,
        },
    }
    write_private_text(
        output_path,
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
    )
    manifest = make_manifest(
        "drugminer-reliability-v3",
        "reliability",
        [
            ROOT / "ouroboros_agent" / "tests" / "test_agent_safety.py",
            ROOT / "ouroboros_agent" / "tests" / "test_platform_foundations.py",
            ROOT / "ouroboros_agent" / "core" / "task_queue.py",
            ROOT / "ouroboros_agent" / "core" / "queued_tasks.py",
            RQ_SCRIPT,
        ],
    )
    manifest["outputs"] = [{
        "path": str(output_path),
        "sha256": sha256_file(output_path),
        "passed": payload["passed"],
    }]
    manifest_path = output_path.with_suffix(".manifest.json")
    write_private_text(
        manifest_path,
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    return {**payload, "manifest": str(manifest_path)}

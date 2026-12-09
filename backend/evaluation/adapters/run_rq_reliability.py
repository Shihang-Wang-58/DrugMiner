"""Execute real Redis/RQ recovery checks in an isolated subprocess."""

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Dict, Iterable

from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _fresh_job(job_manager, job_id):
    job_manager._jobs.pop(job_id, None)
    return job_manager.get_job(job_id)


def _wait_for(job_manager, expectations: Dict[str, Iterable[str]], timeout: float):
    deadline = time.monotonic() + timeout
    observed = {}
    while time.monotonic() < deadline:
        complete = True
        for job_id, statuses in expectations.items():
            job = _fresh_job(job_manager, job_id)
            observed[job_id] = job
            if job is None or job.status not in set(statuses):
                complete = False
        if complete:
            return observed
        time.sleep(0.25)
    return observed


def _stop_worker(process, handle):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    if handle is not None:
        handle.close()


def _start_worker(queue_name: str, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("a", encoding="utf-8")
    os.chmod(str(log_path), 0o600)
    process = subprocess.Popen(
        [sys.executable, "-m", "ouroboros_agent.worker", queue_name],
        cwd=os.getcwd(),
        env=dict(os.environ),
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return process, handle


def _validate_redis_url(value: str):
    parsed = urlparse(value)
    if parsed.scheme not in {"redis", "rediss"}:
        raise ValueError("Reliability Redis URL must use redis or rediss")
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Reliability Redis must be bound to the local host")
    try:
        database = int((parsed.path or "/0").lstrip("/") or "0")
    except ValueError as exc:
        raise ValueError("Reliability Redis URL has an invalid database") from exc
    if database < 1:
        raise ValueError("Reliability checks require an isolated Redis DB >= 1")
    return parsed, database


def main() -> None:
    redis_url = os.environ["DRUGMINER_RELIABILITY_REDIS_URL"]
    runtime_dir = Path(os.environ["DRUGMINER_RELIABILITY_RUNTIME_DIR"]).resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(str(runtime_dir), 0o700)
    _, database = _validate_redis_url(redis_url)

    import redis

    connection = redis.Redis.from_url(redis_url)
    connection.ping()
    initial_keys = int(connection.dbsize())
    if initial_keys:
        raise RuntimeError(
            "Reliability Redis DB must be empty; observed %d keys" % initial_keys
        )

    from ouroboros_agent.core.job_manager import JobType, job_manager
    from ouroboros_agent.core.result_storage import result_storage
    from ouroboros_agent.core.task_queue import task_queue

    queue_name = "reliability_%s" % uuid.uuid4().hex[:10]
    jobs = {}
    for label, retries, payload in (
        ("success", 0, {"echo": "first-worker"}),
        ("retry_once", 1, {"fail_mode": "transient_once", "echo": "recovered"}),
        ("validation", 3, {"fail_mode": "validation"}),
        ("artifact", 0, {"artifact_text": "persisted reliability artifact"}),
        ("cancel", 0, {"duration": 5}),
    ):
        job = job_manager.create_job(
            JobType.OTHER.value,
            queue_name=queue_name,
            max_retries=retries,
            timeout_seconds=60,
            enforce_quota=False,
        )
        task_queue.enqueue(
            job.id,
            "system.noop",
            payload,
            queue_name=queue_name,
            timeout_seconds=60,
            max_retries=retries,
        )
        jobs[label] = job.id

    cancel_requested = task_queue.cancel(jobs["cancel"])
    cancelled = _fresh_job(job_manager, jobs["cancel"])

    worker_one = None
    worker_one_log = None
    worker_two = None
    worker_two_log = None
    try:
        worker_one, worker_one_log = _start_worker(
            queue_name,
            runtime_dir / "worker-one.log",
        )
        first = _wait_for(
            job_manager,
            {
                jobs["success"]: {"completed"},
                jobs["retry_once"]: {"completed"},
                jobs["validation"]: {"failed"},
                jobs["artifact"]: {"completed"},
            },
            timeout=90,
        )
        first_worker_complete = all(
            first.get(job_id) is not None
            and first[job_id].status == expected
            for job_id, expected in (
                (jobs["success"], "completed"),
                (jobs["retry_once"], "completed"),
                (jobs["validation"], "failed"),
                (jobs["artifact"], "completed"),
            )
        )
        retry_job = first.get(jobs["retry_once"])
        validation_job = first.get(jobs["validation"])
        artifact_job = first.get(jobs["artifact"])

        _stop_worker(worker_one, worker_one_log)
        worker_one = None
        worker_one_log = None

        restart_job = job_manager.create_job(
            JobType.OTHER.value,
            queue_name=queue_name,
            max_retries=0,
            timeout_seconds=60,
            enforce_quota=False,
        )
        task_queue.enqueue(
            restart_job.id,
            "system.noop",
            {"echo": "second-worker"},
            queue_name=queue_name,
            timeout_seconds=60,
            max_retries=0,
        )
        jobs["restart"] = restart_job.id
        worker_two, worker_two_log = _start_worker(
            queue_name,
            runtime_dir / "worker-two.log",
        )
        second = _wait_for(
            job_manager,
            {restart_job.id: {"completed"}},
            timeout=45,
        )
        restart_complete = bool(
            second.get(restart_job.id)
            and second[restart_job.id].status == "completed"
        )

        stale_job = job_manager.create_job(
            JobType.OTHER.value,
            queue_name=queue_name,
            enforce_quota=False,
        )
        job_manager.start_job(stale_job.id, worker_id="expired-worker")
        stale = _fresh_job(job_manager, stale_job.id)
        stale.heartbeat_at = "2020-01-01T00:00:00+08:00"
        stale.updated_at = stale.heartbeat_at
        job_manager._save_job(stale)
        stale_count = job_manager.reconcile_stale_jobs(stale_seconds=30)
        stale_after = _fresh_job(job_manager, stale_job.id)

        artifact_id = (
            (artifact_job.result or {}).get("artifact_id")
            if artifact_job
            else None
        )
        artifact = (
            result_storage.get_result(artifact_id)
            if artifact_id
            else None
        )
        artifact_content = (
            result_storage.get_content(artifact_id)
            if artifact_id
            else None
        )

        persistence_code = """
import json, os
from ouroboros_agent.core.job_manager import job_manager
from ouroboros_agent.core.result_storage import result_storage
job_ids = json.loads(os.environ['DRUGMINER_RELIABILITY_JOB_IDS'])
artifact_id = os.environ['DRUGMINER_RELIABILITY_ARTIFACT_ID']
statuses = {key: job_manager.get_job(value).status for key, value in job_ids.items()}
content = result_storage.get_content(artifact_id)
print(json.dumps({'statuses': statuses, 'artifact': content}))
"""
        persistence_env = dict(os.environ)
        persistence_env["DRUGMINER_RELIABILITY_JOB_IDS"] = json.dumps(jobs)
        persistence_env["DRUGMINER_RELIABILITY_ARTIFACT_ID"] = str(
            artifact_id or ""
        )
        persistence = subprocess.run(
            [sys.executable, "-c", persistence_code],
            cwd=os.getcwd(),
            env=persistence_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        persistence_payload = {}
        if persistence.returncode == 0 and persistence.stdout.strip():
            persistence_payload = json.loads(
                persistence.stdout.strip().splitlines()[-1]
            )
        persisted_statuses = persistence_payload.get("statuses") or {}

        checks = {
            "redis_ping": True,
            "isolated_database_was_empty": initial_keys == 0,
            "success_job_completed": bool(
                first.get(jobs["success"])
                and first[jobs["success"]].status == "completed"
            ),
            "transient_failure_retried_once": bool(
                retry_job
                and retry_job.status == "completed"
                and int(retry_job.attempt or 0) == 2
                and int(retry_job.retry_count or 0) == 1
            ),
            "non_retryable_validation_failed_once": bool(
                validation_job
                and validation_job.status == "failed"
                and int(validation_job.attempt or 0) == 1
                and int(validation_job.retry_count or 0) == 0
            ),
            "queued_cancellation": bool(
                cancel_requested
                and cancelled
                and cancelled.status == "cancelled"
                and cancelled.cancel_requested
            ),
            "first_worker_completed_batch": first_worker_complete,
            "worker_restart_processed_new_job": restart_complete,
            "stale_worker_detected": bool(
                stale_count >= 1
                and stale_after
                and stale_after.status == "failed"
            ),
            "artifact_recovered": bool(
                artifact
                and artifact_content == "persisted reliability artifact"
            ),
            "process_restart_persistence": bool(
                persistence.returncode == 0
                and persisted_statuses.get("restart") == "completed"
                and persistence_payload.get("artifact")
                == "persisted reliability artifact"
            ),
        }
        payload = {
            "schema_version": "3.0",
            "redis": {
                "database": database,
                "url_sha256": hashlib.sha256(
                    redis_url.encode("utf-8")
                ).hexdigest(),
                "keys_after": int(connection.dbsize()),
            },
            "queue_name": queue_name,
            "jobs": jobs,
            "checks": checks,
            "passed": all(checks.values()),
            "logs": [
                str(runtime_dir / "worker-one.log"),
                str(runtime_dir / "worker-two.log"),
            ],
        }
        print(json.dumps(payload, sort_keys=True))
    finally:
        _stop_worker(worker_one, worker_one_log)
        _stop_worker(worker_two, worker_two_log)


if __name__ == "__main__":
    main()

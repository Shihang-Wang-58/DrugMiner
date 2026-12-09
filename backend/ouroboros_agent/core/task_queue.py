"""Configurable local or Redis/RQ execution for allowlisted DrugMiner tasks."""

import importlib
import logging
import os
import socket
import threading
import time
import uuid
from typing import Any, Callable, Dict, Optional

from ouroboros_agent.core.job_manager import JobStatus, job_manager
from ouroboros_agent.core.task_executor import task_executor

logger = logging.getLogger(__name__)

TASK_REGISTRY = {
    "system.noop": "ouroboros_agent.core.queued_tasks:noop_task",
    "qsar.train": "ouroboros_agent.core.qsar_tasks:train_qsar_task",
    "campaign.advance": "ouroboros_agent.core.campaign_engine:advance_campaign_task",
}


class QueueConfigurationError(RuntimeError):
    pass


class NonRetryableTaskError(RuntimeError):
    pass


def _resolve_task(task_name: str) -> Callable:
    path = TASK_REGISTRY.get(task_name)
    if not path:
        raise NonRetryableTaskError("Task is not allowlisted: %s" % task_name)
    module_name, function_name = path.split(":", 1)
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise NonRetryableTaskError("Registered task is not callable: %s" % task_name)
    return function


def _rq_context():
    try:
        from rq import get_current_job
        current = get_current_job()
        if current is None:
            return None, 0
        worker_name = getattr(current, "worker_name", None) or "rq-worker"
        retries_left = int(getattr(current, "retries_left", 0) or 0)
        return worker_name, retries_left
    except Exception:
        return None, 0


def execute_queued_job(
    job_id: str,
    task_name: str,
    payload: Dict[str, Any],
    retries_remaining: Optional[int] = None,
) -> Dict[str, Any]:
    """RQ/local worker entry point. Only TASK_REGISTRY targets can execute."""
    worker_name, rq_retries = _rq_context()
    if retries_remaining is None:
        retries_remaining = rq_retries
    worker_id = worker_name or "%s:%s" % (socket.gethostname(), os.getpid())
    job = job_manager.start_job(job_id, worker_id=worker_id)
    if job is None:
        raise NonRetryableTaskError("Job not found: %s" % job_id)
    if job.status == JobStatus.CANCELLED.value:
        return {"status": "cancelled", "job_id": job_id}

    stop = threading.Event()
    heartbeat_seconds = max(5, int(os.getenv("DRUGMINER_JOB_HEARTBEAT_SECONDS", "30")))

    def heartbeat():
        while not stop.wait(heartbeat_seconds):
            job_manager.touch_heartbeat(job_id, worker_id=worker_id)

    heartbeat_thread = threading.Thread(target=heartbeat, name="heartbeat-%s" % job_id, daemon=True)
    heartbeat_thread.start()
    try:
        function = _resolve_task(task_name)
        output = function(job_id=job_id, payload=dict(payload or {}))
        if job_manager.is_cancel_requested(job_id):
            job_manager.update_job(
                job_id,
                status=JobStatus.CANCELLED.value,
                progress=0.0,
                error="Job cancellation requested",
            )
            return {"status": "cancelled", "job_id": job_id}
        current = job_manager.get_job(job_id)
        if current and current.status not in {
            JobStatus.COMPLETED.value,
            JobStatus.FAILED.value,
            JobStatus.CANCELLED.value,
        }:
            job_manager.complete_job(job_id, result=output or {})
        return output or {}
    except NonRetryableTaskError as exc:
        job_manager.fail_job(job_id, str(exc))
        logger.warning("Non-retryable task %s failed: %s", job_id, exc)
        return {"status": "error", "job_id": job_id, "error": str(exc)}
    except Exception as exc:
        if int(retries_remaining or 0) > 0:
            job_manager.mark_retry_waiting(job_id, str(exc))
        else:
            job_manager.fail_job(job_id, str(exc))
        logger.exception("Queued task %s failed", job_id)
        raise
    finally:
        stop.set()
        heartbeat_thread.join(timeout=1)


class TaskQueue:
    def __init__(self, backend: Optional[str] = None):
        self.backend = (backend or os.getenv("DRUGMINER_QUEUE_BACKEND", "local")).strip().lower()
        if self.backend not in {"local", "rq"}:
            raise QueueConfigurationError("DRUGMINER_QUEUE_BACKEND must be local or rq")
        self.redis_url = os.getenv("DRUGMINER_REDIS_URL", "redis://127.0.0.1:6379/0")

    def _redis_connection(self):
        try:
            import redis
            return redis.Redis.from_url(self.redis_url)
        except ImportError as exc:
            raise QueueConfigurationError("Redis queue requires requirements/queue.txt") from exc

    def _rq_queue(self, name: str):
        try:
            from rq import Queue
        except ImportError as exc:
            raise QueueConfigurationError("RQ queue requires requirements/queue.txt") from exc
        return Queue(name=name, connection=self._redis_connection())

    def _local_submit(self, job_id: str, task_name: str, payload: Dict[str, Any], max_retries: int):
        def run():
            remaining = max(0, int(max_retries))
            while True:
                try:
                    return execute_queued_job(job_id, task_name, payload, retries_remaining=remaining)
                except Exception:
                    if remaining <= 0 or job_manager.is_cancel_requested(job_id):
                        raise
                    remaining -= 1
                    time.sleep(1)
        task_executor.submit(job_id, run)
        return "local:%s" % job_id

    def enqueue(
        self,
        job_id: str,
        task_name: str,
        payload: Dict[str, Any],
        *,
        queue_name: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
    ) -> str:
        if task_name not in TASK_REGISTRY:
            raise QueueConfigurationError("Task is not allowlisted: %s" % task_name)
        job = job_manager.get_job(job_id)
        if job is None:
            raise QueueConfigurationError("Job not found: %s" % job_id)
        queue_name = (queue_name or job.queue_name or "standard").strip().lower()
        timeout_seconds = int(timeout_seconds or job.timeout_seconds or 3600)
        max_retries = int(job.max_retries if max_retries is None else max_retries)
        job_manager.set_queue_metadata(
            job_id,
            task_name=task_name,
            task_payload=payload,
            queue_name=queue_name,
            timeout_seconds=timeout_seconds,
        )

        if self.backend == "local":
            backend_id = self._local_submit(job_id, task_name, payload, max_retries)
        else:
            try:
                from rq import Retry
                queue = self._rq_queue(queue_name)
                rq_id = "drugminer-%s-%s" % (job_id, uuid.uuid4().hex[:8])
                retry = Retry(max=max_retries, interval=[5, 30, 120][:max_retries]) if max_retries > 0 else None
                queued = queue.enqueue_call(
                    func=execute_queued_job,
                    args=(job_id, task_name, payload),
                    job_id=rq_id,
                    timeout=timeout_seconds,
                    retry=retry,
                    result_ttl=86400,
                    failure_ttl=604800,
                )
                backend_id = queued.id
            except Exception as exc:
                fallback = os.getenv("DRUGMINER_QUEUE_FALLBACK", "false").lower() == "true"
                if not fallback:
                    job_manager.fail_job(job_id, "Queue submission failed: %s" % exc)
                    raise QueueConfigurationError("Queue submission failed: %s" % exc) from exc
                logger.warning("RQ unavailable, using explicit local fallback: %s", exc)
                backend_id = self._local_submit(job_id, task_name, payload, max_retries)
        job_manager.set_backend_job_id(job_id, backend_id)
        return backend_id

    def cancel(self, job_id: str) -> bool:
        from ouroboros_agent.core.process_registry import cancel_process
        job = job_manager.get_job(job_id)
        if job is None:
            return False
        job_manager.request_cancel(job_id)
        process_cancelled = cancel_process(job_id)

        if self.backend == "local" or not job.backend_job_id or job.backend_job_id.startswith("local:"):
            return task_executor.cancel(job_id) or process_cancelled
        try:
            from rq.command import send_stop_job_command
            from rq.job import Job
            rq_job = Job.fetch(job.backend_job_id, connection=self._redis_connection())
            status = rq_job.get_status(refresh=True)
            if status in {"queued", "deferred", "scheduled"}:
                rq_job.cancel()
            elif status == "started":
                send_stop_job_command(self._redis_connection(), rq_job.id)
            return True
        except Exception as exc:
            logger.warning("Could not cancel backend job %s: %s", job.backend_job_id, exc)
            return False

    def retry(self, job_id: str) -> str:
        job = job_manager.get_job(job_id)
        if job is None or not job.task_name:
            raise QueueConfigurationError("Job has no reusable queued task payload")
        return self.enqueue(
            job_id,
            job.task_name,
            job.task_payload,
            queue_name=job.queue_name,
            timeout_seconds=job.timeout_seconds,
            max_retries=max(0, job.max_retries - job.retry_count),
        )

    def queue_position(self, job_id: str) -> Optional[int]:
        job = job_manager.get_job(job_id)
        if not job or not job.backend_job_id or self.backend != "rq":
            return None
        try:
            ids = self._rq_queue(job.queue_name).get_job_ids()
            return ids.index(job.backend_job_id) + 1 if job.backend_job_id in ids else None
        except Exception:
            return None

    def stats(self) -> Dict[str, Any]:
        if self.backend == "local":
            return {"backend": "local", **task_executor.get_stats()}
        queues = {}
        try:
            for name in ("cpu", "standard", "gpu", "heavy", "docking"):
                queue = self._rq_queue(name)
                queues[name] = {"queued": len(queue), "started": queue.started_job_registry.count}
            return {"backend": "rq", "redis": "ok", "queues": queues}
        except Exception as exc:
            return {"backend": "rq", "redis": "error", "error": str(exc), "queues": queues}


task_queue = TaskQueue()

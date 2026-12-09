"""
Job Manager for tracking and managing submitted tasks.

This module provides a centralized system for tracking job submissions,
statuses, and results across all API endpoints. New writes are persisted in
SQLite so jobs can be owned by authenticated users.
"""

import json
import os
import uuid
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field, asdict
from enum import Enum

from ouroboros_agent.core.auth_storage import get_connection, json_dumps, json_loads
from ouroboros_agent.core.filesystem import ensure_private_directory

# Beijing timezone (UTC+8)
BEIJING_TZ = timezone(timedelta(hours=8))


def get_beijing_time():
    """Get current time in Beijing timezone."""
    return datetime.now(BEIJING_TZ)


class JobStatus(str, Enum):
    """Job status enumeration."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobType(str, Enum):
    """Job type enumeration."""
    MOLECULE_VALIDATION = "molecule_validation"
    SIMILARITY_SEARCH = "similarity_search"
    PROPERTY_PREDICTION = "property_prediction"
    MOLECULE_GENERATION = "molecule_generation"
    CHEMICAL_EXPLORATION = "chemical_exploration"
    CHEMICAL_MIGRATION = "chemical_migration"
    CHEMICAL_FUSION = "chemical_fusion"
    VIRTUAL_SCREENING = "virtual_screening"
    AFFINITY_PREDICTION = "affinity_prediction"
    MODEL_TRAINING = "model_training"
    MOLECULAR_DOCKING = "molecular_docking"
    PHARM_PROFILER = "pharm_profiler"
    AGENT_CHAT = "agent_chat"
    RESEARCH_CAMPAIGN = "research_campaign"
    OTHER = "other"


@dataclass
class Job:
    """Represents a submitted job."""
    id: str
    type: str
    status: str
    created_at: str
    updated_at: str
    details: Dict[str, Any] = field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    progress: float = 0.0
    email: Optional[str] = None
    user_id: Optional[str] = None
    client_ip: Optional[str] = None
    queue_name: str = "default"
    priority: int = 0
    max_retries: int = 0
    retry_count: int = 0
    cancel_requested: bool = False
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    worker_id: Optional[str] = None
    queued_at: Optional[str] = None
    heartbeat_at: Optional[str] = None
    timeout_seconds: int = 3600
    attempt: int = 0
    backend_job_id: Optional[str] = None
    task_name: Optional[str] = None
    task_payload: Dict[str, Any] = field(default_factory=dict)


    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Job':
        data = dict(data)
        data.setdefault("details", {})
        data.setdefault("result", None)
        data.setdefault("error", None)
        data.setdefault("progress", 0.0)
        data.setdefault("email", None)
        data.setdefault("user_id", None)
        data.setdefault("client_ip", None)
        data.setdefault("queue_name", "default")
        data.setdefault("priority", 0)
        data.setdefault("max_retries", 0)
        data.setdefault("retry_count", 0)
        data.setdefault("cancel_requested", False)
        data.setdefault("started_at", None)
        data.setdefault("finished_at", None)
        data.setdefault("worker_id", None)
        data.setdefault("queued_at", None)
        data.setdefault("heartbeat_at", None)
        data.setdefault("timeout_seconds", 3600)
        data.setdefault("attempt", 0)
        data.setdefault("backend_job_id", None)
        data.setdefault("task_name", None)
        data.setdefault("task_payload", {})

        return cls(**data)


class JobManager:
    """Thread-safe job management with SQLite persistence."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, storage_path: Optional[Path] = None):
        if hasattr(self, '_initialized'):
            return
        self._initialized = True
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._storage_path = Path(
            storage_path
            or os.getenv("DRUGMINER_JOB_STORAGE_DIR", "./jobs")
        )
        ensure_private_directory(self._storage_path)
        self._jobs_file = self._storage_path / "jobs_history.json"
        self._load_jobs()

    def _row_to_job(self, row) -> Job:
        return Job(
            id=row["id"],
            type=row["type"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            details=json_loads(row["details_json"], {}) or {},
            result=json_loads(row["result_json"], None),
            error=row["error"],
            progress=float(row["progress"] or 0),
            email=row["email"],
            user_id=row["user_id"],
            client_ip=row["client_ip"],
            queue_name=row["queue_name"] if "queue_name" in row.keys() else "default",
            priority=int(row["priority"] or 0) if "priority" in row.keys() else 0,
            max_retries=int(row["max_retries"] or 0) if "max_retries" in row.keys() else 0,
            retry_count=int(row["retry_count"] or 0) if "retry_count" in row.keys() else 0,
            cancel_requested=bool(row["cancel_requested"]) if "cancel_requested" in row.keys() else False,
            started_at=row["started_at"] if "started_at" in row.keys() else None,
            finished_at=row["finished_at"] if "finished_at" in row.keys() else None,
            worker_id=row["worker_id"] if "worker_id" in row.keys() else None,
            queued_at=row["queued_at"] if "queued_at" in row.keys() else None,
            heartbeat_at=row["heartbeat_at"] if "heartbeat_at" in row.keys() else None,
            timeout_seconds=int(row["timeout_seconds"] or 3600) if "timeout_seconds" in row.keys() else 3600,
            attempt=int(row["attempt"] or 0) if "attempt" in row.keys() else 0,
            backend_job_id=row["backend_job_id"] if "backend_job_id" in row.keys() else None,
            task_name=row["task_name"] if "task_name" in row.keys() else None,
            task_payload=json_loads(row["task_payload_json"], {}) if "task_payload_json" in row.keys() else {},

        )

    def _load_jobs(self):
        """Load jobs from SQLite and migrate legacy JSON once if needed."""
        try:
            with get_connection() as conn:
                rows = conn.execute("SELECT * FROM jobs").fetchall()
                for row in rows:
                    job = self._row_to_job(row)
                    self._jobs[job.id] = job
        except Exception as e:
            print(f"Warning: Failed to load jobs from SQLite: {e}")

        if self._jobs or not self._jobs_file.exists():
            return

        try:
            with open(self._jobs_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for job_data in data:
                job = Job.from_dict(job_data)
                self._jobs[job.id] = job
                self._save_job(job)
        except Exception as e:
            print(f"Warning: Failed to migrate jobs history: {e}")

    def _save_job(self, job: Job):
        with get_connection() as conn:
            persisted_user_id = job.user_id
            if persisted_user_id:
                user_row = conn.execute("SELECT id FROM users WHERE id = ?", (persisted_user_id,)).fetchone()
                if not user_row:
                    persisted_user_id = None
            conn.execute(
                """
                INSERT INTO jobs (
                    id, type, status, created_at, updated_at, details_json,
                    result_json, error, progress, email, user_id, client_ip,
                    queue_name, priority, max_retries, retry_count, cancel_requested,
                    started_at, finished_at, worker_id, queued_at, heartbeat_at,
                    timeout_seconds, attempt, backend_job_id, task_name, task_payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    type=excluded.type,
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    details_json=excluded.details_json,
                    result_json=excluded.result_json,
                    error=excluded.error,
                    progress=excluded.progress,
                    email=excluded.email,
                    user_id=excluded.user_id,
                    client_ip=excluded.client_ip,
                    queue_name=excluded.queue_name,
                    priority=excluded.priority,
                    max_retries=excluded.max_retries,
                    retry_count=excluded.retry_count,
                    cancel_requested=excluded.cancel_requested,
                    started_at=excluded.started_at,
                    finished_at=excluded.finished_at,
                    worker_id=excluded.worker_id,
                    queued_at=excluded.queued_at,
                    heartbeat_at=excluded.heartbeat_at,
                    timeout_seconds=excluded.timeout_seconds,
                    attempt=excluded.attempt,
                    backend_job_id=excluded.backend_job_id,
                    task_name=excluded.task_name,
                    task_payload_json=excluded.task_payload_json
                """,
                (
                    job.id, job.type, job.status, job.created_at, job.updated_at,
                    json_dumps(job.details or {}),
                    json_dumps(job.result) if job.result is not None else None,
                    job.error, job.progress, job.email, persisted_user_id, job.client_ip,
                    job.queue_name, int(job.priority), int(job.max_retries), int(job.retry_count),
                    1 if job.cancel_requested else 0, job.started_at, job.finished_at, job.worker_id,
                    job.queued_at, job.heartbeat_at, int(job.timeout_seconds), int(job.attempt),
                    job.backend_job_id, job.task_name, json_dumps(job.task_payload or {}),
                ),
            )

    def _save_jobs(self):
        for job in self._jobs.values():
            self._save_job(job)


    def _enforce_quota(self, user_id: Optional[str], job_type: str) -> None:
        if not user_id:
            return
        try:
            from fastapi import HTTPException
            from ouroboros_agent.core.auth import get_user_by_id, has_exceeded_quota, increment_quota
        except Exception:
            return
        user = get_user_by_id(user_id)
        if user and user.get("role") == "admin":
            return
        heavy_types = {
            JobType.MOLECULE_GENERATION.value,
            JobType.AFFINITY_PREDICTION.value,
            JobType.MODEL_TRAINING.value,
            JobType.MOLECULAR_DOCKING.value,
            JobType.PHARM_PROFILER.value,
            JobType.VIRTUAL_SCREENING.value,
            JobType.RESEARCH_CAMPAIGN.value,
        }
        task_type = "heavy" if job_type in heavy_types else "standard"
        limit = int(__import__("os").getenv("DRUGMINER_DAILY_HEAVY_TASK_LIMIT", "5" if task_type == "heavy" else "20"))
        if task_type == "standard":
            limit = int(__import__("os").getenv("DRUGMINER_DAILY_STANDARD_TASK_LIMIT", "20"))
        if has_exceeded_quota(user_id, task_type, limit):
            raise HTTPException(status_code=429, detail=f"Daily {task_type} task quota exceeded")
        if task_type == "heavy":
            heavy_values = sorted(heavy_types)
            placeholders = ", ".join("?" for _ in heavy_values)
            with get_connection() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM jobs WHERE user_id = ? AND type IN (%s) AND status IN ('pending', 'running')" % placeholders,
                    (user_id, *heavy_values),
                ).fetchone()
            if row and int(row["c"]) >= int(__import__("os").getenv("DRUGMINER_CONCURRENT_HEAVY_TASK_LIMIT", "1")):
                raise HTTPException(status_code=429, detail="Concurrent heavy task quota exceeded")
        increment_quota(user_id, task_type)

    def create_job(
        self,
        job_type: str,
        details: Optional[Dict[str, Any]] = None,
        email: Optional[str] = None,
        user_id: Optional[str] = None,
        client_ip: Optional[str] = None,
        queue_name: str = "default",
        priority: int = 0,
        max_retries: int = 0,
        timeout_seconds: Optional[int] = None,
        enforce_quota: bool = True,
    ) -> Job:
        job_id = str(uuid.uuid4())[:8]
        now = get_beijing_time().isoformat()
        if user_id is None:
            try:
                from ouroboros_agent.core.auth import get_current_user_id
                user_id = get_current_user_id()
            except Exception:
                user_id = None
        if user_id is None and email:
            user_id = email
        if enforce_quota:
            self._enforce_quota(user_id, job_type)
        job = Job(
            id=job_id,
            type=job_type,
            status=JobStatus.PENDING.value,
            created_at=now,
            updated_at=now,
            details=details or {},
            email=email,
            user_id=user_id,
            client_ip=client_ip,
            queue_name=queue_name,
            priority=priority,
            max_retries=max_retries,
            queued_at=now,
            timeout_seconds=int(timeout_seconds or __import__("os").getenv("DRUGMINER_JOB_DEFAULT_TIMEOUT", "3600")),
        )
        with self._lock:
            self._jobs[job_id] = job
            self._save_job(job)
        return job

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress: Optional[float] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None
    ) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                try:
                    with get_connection() as conn:
                        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                    if row:
                        job = self._row_to_job(row)
                        self._jobs[job_id] = job
                except Exception:
                    job = None
            if job is None:
                return None

            job.updated_at = get_beijing_time().isoformat()
            if status is not None:
                job.status = status
                if status == JobStatus.RUNNING.value and job.started_at is None:
                    job.started_at = job.updated_at
                if status in {JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value}:
                    job.finished_at = job.updated_at
            if progress is not None:
                job.progress = progress
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            self._save_job(job)
            return job

    def set_queue_metadata(
        self,
        job_id: str,
        *,
        task_name: str,
        task_payload: Dict[str, Any],
        backend_job_id: Optional[str] = None,
        queue_name: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> Optional[Job]:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                return None
            now = get_beijing_time().isoformat()
            job.task_name = task_name
            job.task_payload = dict(task_payload or {})
            job.backend_job_id = backend_job_id
            job.queue_name = queue_name or job.queue_name
            if timeout_seconds is not None:
                job.timeout_seconds = int(timeout_seconds)
            job.queued_at = now
            job.updated_at = now
            job.status = JobStatus.PENDING.value
            job.worker_id = None
            job.heartbeat_at = None
            self._save_job(job)
            return job

    def set_backend_job_id(self, job_id: str, backend_job_id: Optional[str]) -> Optional[Job]:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                return None
            job.backend_job_id = backend_job_id
            job.updated_at = get_beijing_time().isoformat()
            self._save_job(job)
            return job

    def touch_heartbeat(self, job_id: str, worker_id: Optional[str] = None) -> Optional[Job]:
        with self._lock:
            job = self.get_job(job_id)
            if job is None or job.status != JobStatus.RUNNING.value:
                return job
            now = get_beijing_time().isoformat()
            job.heartbeat_at = now
            job.updated_at = now
            if worker_id:
                job.worker_id = worker_id
            self._save_job(job)
            return job

    def mark_retry_waiting(self, job_id: str, error: str) -> Optional[Job]:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                return None
            now = get_beijing_time().isoformat()
            job.status = JobStatus.PENDING.value
            job.retry_count = int(job.retry_count or 0) + 1
            job.error = error
            job.progress = 0.0
            job.worker_id = None
            job.heartbeat_at = None
            job.updated_at = now
            job.queued_at = now
            self._save_job(job)
            return job

    def reconcile_stale_jobs(self, stale_seconds: int = 300) -> int:
        cutoff = datetime.now(BEIJING_TZ) - timedelta(seconds=max(30, int(stale_seconds)))
        reconciled = 0
        for job in self.list_jobs(status=JobStatus.RUNNING.value, limit=100000, offset=0):
            timestamp = job.heartbeat_at or job.updated_at
            try:
                heartbeat = datetime.fromisoformat(timestamp)
            except (TypeError, ValueError):
                heartbeat = cutoff - timedelta(seconds=1)
            if heartbeat >= cutoff:
                continue
            self.fail_job(job.id, "Worker heartbeat expired; task requires retry")
            reconciled += 1

        queue_backend = __import__("os").getenv("DRUGMINER_QUEUE_BACKEND", "local").lower()
        for job in self.list_jobs(status=JobStatus.PENDING.value, limit=100000, offset=0):
            timestamp = job.queued_at or job.updated_at
            try:
                queued_at = datetime.fromisoformat(timestamp)
            except (TypeError, ValueError):
                queued_at = cutoff - timedelta(seconds=1)
            if queued_at >= cutoff:
                continue
            recoverable_rq_job = queue_backend == "rq" and job.task_name and job.backend_job_id
            if recoverable_rq_job:
                continue
            self.fail_job(job.id, "Queued task was not attached to a durable worker; submit or retry the task")
            reconciled += 1
        return reconciled

    def fail_job(self, job_id: str, error: str) -> Optional[Job]:

        return self.update_job(job_id, status=JobStatus.FAILED.value, error=error)

    def start_job(self, job_id: str, worker_id: Optional[str] = None) -> Optional[Job]:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                return None
            if job.cancel_requested or job.status == JobStatus.CANCELLED.value:
                job.status = JobStatus.CANCELLED.value
                job.progress = 0.0
                job.finished_at = get_beijing_time().isoformat()
                self._save_job(job)
                return job
            now = get_beijing_time().isoformat()
            job.status = JobStatus.RUNNING.value
            job.progress = max(float(job.progress or 0), 5.0)
            job.started_at = job.started_at or now
            job.updated_at = now
            job.worker_id = worker_id
            job.heartbeat_at = now
            job.attempt = int(job.attempt or 0) + 1
            self._save_job(job)
            return job

    def request_cancel(self, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                return None
            job.cancel_requested = True
            job.updated_at = get_beijing_time().isoformat()
            if job.status == JobStatus.PENDING.value:
                job.status = JobStatus.CANCELLED.value
                job.progress = 0.0
                job.finished_at = job.updated_at
            self._save_job(job)
            return job

    def is_cancel_requested(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        return bool(job and job.cancel_requested)

    def retry_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self.get_job(job_id)
            if job is None:
                return None
            if job.status not in {JobStatus.FAILED.value, JobStatus.CANCELLED.value}:
                return job
            if job.retry_count >= job.max_retries:
                job.max_retries = job.retry_count + 1
            now = get_beijing_time().isoformat()
            job.retry_count += 1
            job.status = JobStatus.PENDING.value
            job.progress = 0.0
            job.error = None
            job.result = None
            job.cancel_requested = False
            job.started_at = None
            job.finished_at = None
            job.worker_id = None
            job.backend_job_id = None
            job.queued_at = now
            job.heartbeat_at = None
            job.updated_at = now
            self._save_job(job)
            return job

    def complete_job(self, job_id: str, result: Optional[Dict[str, Any]] = None, summary: str = None, **extra) -> Optional[Job]:
        if extra:
            result = {**(result or {}), **extra}
        if summary:
            if result is None:
                result = {"summary": summary}
            elif isinstance(result, dict):
                result["summary"] = summary
        return self.update_job(job_id, status=JobStatus.COMPLETED.value, progress=100.0, result=result)

    def get_job(self, job_id: str) -> Optional[Job]:
        job = self._jobs.get(job_id)
        if job:
            return job
        with get_connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        job = self._row_to_job(row)
        self._jobs[job.id] = job
        return job

    def list_jobs(
        self,
        job_type: Optional[str] = None,
        status: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Job]:
        clauses = []
        params: List[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if job_type:
            clauses.append("type = ?")
            params.append(job_type)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        with get_connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM jobs {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                params,
            ).fetchall()
        jobs = [self._row_to_job(row) for row in rows]
        for job in jobs:
            self._jobs[job.id] = job
        return jobs

    def get_stats(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        jobs = self.list_jobs(user_id=user_id, limit=100000, offset=0)
        status_counts = {}
        type_counts = {}
        for job in jobs:
            status_counts[job.status] = status_counts.get(job.status, 0) + 1
            type_counts[job.type] = type_counts.get(job.type, 0) + 1
        return {"total": len(jobs), "by_status": status_counts, "by_type": type_counts}

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            existed = self.get_job(job_id) is not None
            if not existed:
                return False
            self._jobs.pop(job_id, None)
            with get_connection() as conn:
                conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return True

    def clear_completed(self, user_id: Optional[str] = None) -> int:
        with self._lock:
            if user_id is None:
                to_delete = [jid for jid, job in self._jobs.items() if job.status == JobStatus.COMPLETED.value]
                sql = "DELETE FROM jobs WHERE status = ?"
                params = (JobStatus.COMPLETED.value,)
            else:
                to_delete = [jid for jid, job in self._jobs.items() if job.status == JobStatus.COMPLETED.value and job.user_id == user_id]
                sql = "DELETE FROM jobs WHERE status = ? AND user_id = ?"
                params = (JobStatus.COMPLETED.value, user_id)
            for jid in to_delete:
                self._jobs.pop(jid, None)
            with get_connection() as conn:
                cur = conn.execute(sql, params)
                return cur.rowcount or 0


job_manager = JobManager()

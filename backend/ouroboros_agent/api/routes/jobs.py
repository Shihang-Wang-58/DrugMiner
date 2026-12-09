"""Authenticated job lifecycle, queue, cancellation, and retry APIs."""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ouroboros_agent.core.audit import record_audit_event
from ouroboros_agent.core.auth import ensure_owner_or_admin, get_current_user, require_admin
from ouroboros_agent.core.job_manager import JobStatus, JobType, job_manager

router = APIRouter(prefix="/jobs", tags=["Jobs"])


class JobResponse(BaseModel):
    id: str
    type: str
    status: str
    created_at: str
    updated_at: str
    details: dict = Field(default_factory=dict)
    result: Optional[dict] = None
    error: Optional[str] = None
    progress: float = 0.0
    email: Optional[str] = None
    user_id: Optional[str] = None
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
    queue_position: Optional[int] = None


class JobListResponse(BaseModel):
    jobs: List[JobResponse]
    total: int
    limit: int
    offset: int
    is_admin: bool = False


class JobStatsResponse(BaseModel):
    total: int
    by_status: dict
    by_type: dict


class CreateJobRequest(BaseModel):
    type: str = Field(..., description="Job type")
    details: dict = Field(default_factory=dict, description="Job details")
    email: Optional[str] = Field(None, description="Email for notification")
    queue_name: str = Field("default", description="Queue name")
    priority: int = Field(0, description="Higher priority jobs run first")
    max_retries: int = Field(0, ge=0, le=5)
    timeout_seconds: int = Field(3600, ge=30, le=604800)


class UpdateJobRequest(BaseModel):
    status: Optional[str] = None
    progress: Optional[float] = Field(None, ge=0, le=100)
    result: Optional[dict] = None
    error: Optional[str] = None


def _job_response(job) -> JobResponse:
    data = job.to_dict()
    data.pop("task_payload", None)
    try:
        from ouroboros_agent.core.task_queue import task_queue
        data["queue_position"] = task_queue.queue_position(job.id)
    except Exception:
        data["queue_position"] = None
    return JobResponse(**data)


@router.get("", response_model=JobListResponse, summary="List Jobs")
async def list_jobs(
    type: Optional[str] = Query(None, description="Filter by job type"),
    status: Optional[str] = Query(None, description="Filter by status"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    user: dict = Depends(get_current_user),
):
    is_admin_request = user.get("role") == "admin"
    owner = None if is_admin_request else user["id"]
    jobs = job_manager.list_jobs(job_type=type, status=status, user_id=owner, limit=limit, offset=offset)
    all_jobs = job_manager.list_jobs(job_type=type, status=status, user_id=owner, limit=100000, offset=0)
    return JobListResponse(
        jobs=[_job_response(job) for job in jobs],
        total=len(all_jobs),
        limit=limit,
        offset=offset,
        is_admin=is_admin_request,
    )


@router.get("/stats", response_model=JobStatsResponse, summary="Get Job Statistics")
async def get_job_stats(user: dict = Depends(get_current_user)):
    stats = job_manager.get_stats(user_id=None if user.get("role") == "admin" else user["id"])
    return JobStatsResponse(**stats)


@router.get("/types", summary="Get Job Types")
async def get_job_types():
    return {"types": [item.value for item in JobType], "statuses": [item.value for item in JobStatus]}


@router.delete("/clear/completed", summary="Clear Completed Jobs (Admin Only)")
async def clear_completed_jobs(user: dict = Depends(get_current_user)):
    require_admin(user)
    count = job_manager.clear_completed()
    record_audit_event(
        actor_user_id=user.get("id"), action="job.clear_completed",
        resource_type="job", metadata={"count": count},
    )
    return {"message": "Deleted %d completed jobs" % count}


@router.get("/executor/stats", summary="Get Queue Statistics (Admin Only)")
async def get_executor_stats(user: dict = Depends(get_current_user)):
    require_admin(user)
    from ouroboros_agent.core.task_queue import task_queue
    return task_queue.stats()


@router.get("/{job_id}", response_model=JobResponse, summary="Get Job")
async def get_job(job_id: str, user: dict = Depends(get_current_user)):
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job %s not found" % job_id)
    ensure_owner_or_admin(job.user_id, user)
    return _job_response(job)


@router.post("", response_model=JobResponse, summary="Create Job Metadata")
async def create_job(request: CreateJobRequest, user: dict = Depends(get_current_user)):
    job = job_manager.create_job(
        job_type=request.type,
        details=request.details,
        email=request.email or user.get("email"),
        user_id=user["id"],
        queue_name=request.queue_name,
        priority=request.priority,
        max_retries=request.max_retries,
        timeout_seconds=request.timeout_seconds,
    )
    return _job_response(job)


@router.post("/{job_id}/cancel", response_model=JobResponse, summary="Request Job Cancellation")
async def cancel_job(job_id: str, user: dict = Depends(get_current_user)):
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job %s not found" % job_id)
    ensure_owner_or_admin(job.user_id, user)
    from ouroboros_agent.core.task_queue import task_queue
    task_queue.cancel(job_id)
    updated = job_manager.get_job(job_id) or job
    record_audit_event(
        actor_user_id=user.get("id"), action="job.cancel", resource_type="job",
        resource_id=job_id, target_user_id=job.user_id,
    )
    return _job_response(updated)


@router.post("/{job_id}/retry", response_model=JobResponse, summary="Retry Failed or Cancelled Job")
async def retry_job(job_id: str, user: dict = Depends(get_current_user)):
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job %s not found" % job_id)
    ensure_owner_or_admin(job.user_id, user)
    if job.status not in {JobStatus.FAILED.value, JobStatus.CANCELLED.value}:
        raise HTTPException(status_code=400, detail="Only failed or cancelled jobs can be retried")
    job = job_manager.retry_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job %s not found" % job_id)
    if job.task_name:
        try:
            from ouroboros_agent.core.task_queue import task_queue
            task_queue.retry(job.id)
            job.details["retry_note"] = "Task re-enqueued from its persisted allowlisted payload."
        except Exception as exc:
            job_manager.fail_job(job.id, "Retry queue submission failed: %s" % exc)
            raise HTTPException(status_code=503, detail=str(exc))
    else:
        job.details["retry_note"] = "Legacy job has no reusable queue payload; only metadata was reset."
    job = job_manager.update_job(job.id) or job
    record_audit_event(
        actor_user_id=user.get("id"), action="job.retry", resource_type="job",
        resource_id=job_id, target_user_id=job.user_id,
    )
    return _job_response(job)


@router.patch("/{job_id}", response_model=JobResponse, summary="Update Job (Admin Only)")
async def update_job(job_id: str, request: UpdateJobRequest, user: dict = Depends(get_current_user)):
    require_admin(user)
    job = job_manager.update_job(
        job_id=job_id, status=request.status, progress=request.progress,
        result=request.result, error=request.error,
    )
    if job is None:
        raise HTTPException(status_code=404, detail="Job %s not found" % job_id)
    record_audit_event(
        actor_user_id=user.get("id"), action="job.admin_update", resource_type="job",
        resource_id=job_id, target_user_id=job.user_id,
        metadata={"status": request.status, "progress": request.progress},
    )
    return _job_response(job)


@router.delete("/{job_id}", summary="Delete Job (Admin Only)")
async def delete_job(job_id: str, user: dict = Depends(get_current_user)):
    require_admin(user)
    job = job_manager.get_job(job_id)
    if job is None or not job_manager.delete_job(job_id):
        raise HTTPException(status_code=404, detail="Job %s not found" % job_id)
    record_audit_event(
        actor_user_id=user.get("id"), action="job.delete", resource_type="job",
        resource_id=job_id, target_user_id=job.user_id,
    )
    return {"message": "Job %s deleted" % job_id}

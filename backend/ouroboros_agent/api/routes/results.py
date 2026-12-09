"""Authenticated result download API routes."""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from ouroboros_agent.core.auth import ensure_owner_or_admin, get_current_user
from ouroboros_agent.core.job_manager import job_manager
from ouroboros_agent.core.result_storage import result_storage

router = APIRouter(prefix="/results", tags=["Results"])


class ResultInfo(BaseModel):
    id: str
    job_id: str
    filename: str
    size: int
    created_at: str
    expires_at: str
    hours_remaining: float
    download_url: str
    download_count: int


def _authorize_result(result, user: dict):
    owner_id = result.user_id
    if owner_id is None:
        job = job_manager.get_job(result.job_id)
        owner_id = job.user_id if job else None
    ensure_owner_or_admin(owner_id, user)


@router.get("/job/{job_id}", summary="Get Results for Job")
async def get_job_results(job_id: str, user: dict = Depends(get_current_user)):
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    ensure_owner_or_admin(job.user_id, user)
    results = result_storage.get_results_for_job(job_id, None if user.get("role") == "admin" else user["id"])
    return {
        "job_id": job_id,
        "results": [
            {
                "id": r.id,
                "filename": r.filename,
                "size": r.size,
                "download_url": result_storage.get_download_url(r.id),
                "expires_at": r.expires_at,
                "hours_remaining": result_storage.get_expiry_info(r.id)["hours_remaining"],
            }
            for r in results
        ],
    }


@router.get("/{result_id}", summary="Get Result Info")
async def get_result_info(result_id: str, user: dict = Depends(get_current_user)):
    result = result_storage.get_result(result_id)
    if not result:
        raise HTTPException(status_code=404, detail="Result not found or expired")
    _authorize_result(result, user)
    expiry_info = result_storage.get_expiry_info(result_id)
    return ResultInfo(
        id=result.id,
        job_id=result.job_id,
        filename=result.filename,
        size=result.size,
        created_at=result.created_at,
        expires_at=result.expires_at,
        hours_remaining=expiry_info["hours_remaining"] if expiry_info else 0,
        download_url=result_storage.get_download_url(result_id),
        download_count=result.download_count,
    )


@router.get("/{result_id}/download", summary="Download Result")
async def download_result(result_id: str, user: dict = Depends(get_current_user)):
    result = result_storage.get_result(result_id)
    if not result:
        raise HTTPException(status_code=404, detail="Result not found or expired")
    _authorize_result(result, user)
    content = result_storage.get_content_bytes(result_id)
    if not content:
        raise HTTPException(status_code=404, detail="Result content not found")
    if result.content_type:
        media_type = result.content_type
    elif result.filename.endswith('.csv'):
        media_type = 'text/csv'
    elif result.filename.endswith('.json'):
        media_type = 'application/json'
    elif result.filename.endswith('.html'):
        media_type = 'text/html'
    elif result.filename.endswith('.zip'):
        media_type = 'application/zip'
    else:
        media_type = 'text/plain'
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{result.filename}"',
            "X-Expires-At": result.expires_at,
        },
    )

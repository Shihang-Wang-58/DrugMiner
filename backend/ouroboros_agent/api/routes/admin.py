"""Administrator APIs for users, usage, private support, and audit review."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from ouroboros_agent.core.audit import list_audit_events, record_audit_event
from ouroboros_agent.core.auth import get_current_user, require_admin
from ouroboros_agent.core.auth_storage import get_connection, json_loads
from ouroboros_agent.core.conversation_store import (
    get_conversation as load_conversation,
    list_conversations as list_conversation_records,
)
from ouroboros_agent.core.campaign_store import campaign_detail, get_campaign

router = APIRouter(prefix="/admin", tags=["Admin"])


def _require_admin(user: dict):
    require_admin(user)


@router.get("/users")
async def list_users(user: dict = Depends(get_current_user)):
    _require_admin(user)
    with get_connection() as conn:
        users = conn.execute(
            """
            SELECT
                u.id, u.email, u.name, u.role, u.is_verified, u.created_at, u.last_login_at,
                COUNT(j.id) AS job_count,
                SUM(CASE WHEN j.status = 'running' THEN 1 ELSE 0 END) AS running_jobs,
                SUM(CASE WHEN j.status = 'completed' THEN 1 ELSE 0 END) AS completed_jobs,
                SUM(CASE WHEN j.status = 'failed' THEN 1 ELSE 0 END) AS failed_jobs,
                COALESCE((SELECT SUM(size_bytes) FROM user_models m WHERE m.user_id = u.id AND m.is_deleted = 0), 0) AS model_bytes
            FROM users u
            LEFT JOIN jobs j ON j.user_id = u.id
            GROUP BY u.id
            ORDER BY u.created_at DESC
            """
        ).fetchall()
    return {
        "users": [
            {
                "id": row["id"], "email": row["email"], "name": row["name"],
                "role": row["role"], "is_verified": bool(row["is_verified"]),
                "created_at": row["created_at"], "last_login_at": row["last_login_at"],
                "job_count": row["job_count"] or 0,
                "running_jobs": row["running_jobs"] or 0,
                "completed_jobs": row["completed_jobs"] or 0,
                "failed_jobs": row["failed_jobs"] or 0,
                "model_bytes": row["model_bytes"] or 0,
            }
            for row in users
        ]
    }


@router.get("/jobs")
async def list_all_jobs(
    user_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    user: dict = Depends(get_current_user),
):
    _require_admin(user)
    params = []
    where = ""
    if user_id:
        where = "WHERE j.user_id = ?"
        params.append(user_id)
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT j.*, u.email AS user_email
            FROM jobs j
            LEFT JOIN users u ON u.id = j.user_id
            %s
            ORDER BY j.created_at DESC
            LIMIT ?
            """ % where,
            params,
        ).fetchall()
    return {
        "jobs": [
            {
                "id": row["id"], "type": row["type"], "status": row["status"],
                "progress": row["progress"], "created_at": row["created_at"],
                "updated_at": row["updated_at"], "user_id": row["user_id"],
                "user_email": row["user_email"],
                "details": json_loads(row["details_json"], {}) or {},
                "result": json_loads(row["result_json"], None), "error": row["error"],
                "queue_name": row["queue_name"], "retry_count": row["retry_count"],
                "max_retries": row["max_retries"], "attempt": row["attempt"],
                "worker_id": row["worker_id"], "heartbeat_at": row["heartbeat_at"],
                "timeout_seconds": row["timeout_seconds"], "task_name": row["task_name"],
            }
            for row in rows
        ]
    }


@router.get("/conversations")
async def list_conversations(user_id: Optional[str] = Query(None), user: dict = Depends(get_current_user)):
    _require_admin(user)
    return {"conversations": list_conversation_records(user_id=user_id, limit=500)}


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, user: dict = Depends(get_current_user)):
    _require_admin(user)
    conversation = load_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    record_audit_event(
        actor_user_id=user.get("id"),
        action="conversation.admin_view",
        resource_type="conversation",
        resource_id=conversation_id,
        target_user_id=conversation.get("user_id"),
        metadata={"message_count": len(conversation.get("messages") or [])},
    )
    return conversation


@router.get("/audit-events")
async def get_audit_events(
    actor_user_id: Optional[str] = Query(None),
    action: Optional[str] = Query(None),
    resource_type: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    user: dict = Depends(get_current_user),
):
    _require_admin(user)
    return {
        "events": list_audit_events(
            actor_user_id=actor_user_id,
            action=action,
            resource_type=resource_type,
            limit=limit,
            offset=offset,
        )
    }


@router.get("/campaigns")
async def list_all_campaigns(
    user_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    user: dict = Depends(get_current_user),
):
    _require_admin(user)
    where = "WHERE c.user_id = ?" if user_id else ""
    params = [user_id, limit] if user_id else [limit]
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT c.*, u.email AS user_email,
                   (SELECT COUNT(*) FROM campaign_runs r WHERE r.campaign_id = c.id) AS run_count
            FROM research_campaigns c
            LEFT JOIN users u ON u.id = c.user_id
            %s
            ORDER BY c.updated_at DESC
            LIMIT ?
            """ % where,
            params,
        ).fetchall()
    return {
        "campaigns": [
            {
                "id": row["id"],
                "user_id": row["user_id"],
                "user_email": row["user_email"],
                "title": row["title"],
                "objective": row["objective"],
                "status": row["status"],
                "current_stage": row["current_stage"],
                "run_count": row["run_count"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]
    }


@router.get("/campaigns/{campaign_id}")
async def get_admin_campaign(campaign_id: str, user: dict = Depends(get_current_user)):
    _require_admin(user)
    campaign = get_campaign(campaign_id)
    if not campaign:
        raise HTTPException(status_code=404, detail="Campaign not found")
    detail = campaign_detail(campaign_id, campaign["user_id"])
    record_audit_event(
        actor_user_id=user.get("id"),
        action="campaign.admin_view",
        resource_type="research_campaign",
        resource_id=campaign_id,
        target_user_id=campaign["user_id"],
    )
    return detail

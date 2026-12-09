"""Authenticated Research Campaign API."""

import os
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ouroboros_agent.core.audit import record_audit_event
from ouroboros_agent.core.auth import get_current_user
from ouroboros_agent.core.auth_storage import get_connection
from ouroboros_agent.core.campaign_store import (
    archive_campaign,
    campaign_detail,
    create_campaign,
    create_run,
    get_campaign,
    get_run,
    get_stage_output,
    list_campaigns,
    normalize_campaign_config,
    record_decision,
    set_campaign_state,
    update_campaign_draft,
    update_run,
    update_run_config,
)
from ouroboros_agent.core.job_manager import JobType, job_manager
from ouroboros_agent.core.result_storage import result_storage
from ouroboros_agent.core.task_queue import QueueConfigurationError, task_queue
from ouroboros_agent.core.tooling import get_tool_spec
from ouroboros_agent.tools.registry import register_all_tools


router = APIRouter(prefix="/research/campaigns", tags=["Research Campaigns"])


class CampaignCreateRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=120)
    objective: str = Field(..., min_length=10, max_length=4000)
    disease: Optional[str] = Field(None, max_length=200)
    targets: List[str] = Field(default_factory=list, max_items=10)
    constraints: Dict[str, Any] = Field(default_factory=dict)
    attachment_ids: List[str] = Field(default_factory=list, max_items=20)
    conversation_id: Optional[str] = None
    campaign_type: Literal["evidence_review", "hypothesis_discovery", "candidate_triage"] = "hypothesis_discovery"
    hypothesis_limit: int = Field(3, ge=1, le=5)
    review_policy: Literal["standard", "strict", "automatic"] = "standard"


class CampaignUpdateRequest(BaseModel):
    title: Optional[str] = Field(None, min_length=3, max_length=120)
    objective: Optional[str] = Field(None, min_length=10, max_length=4000)
    disease: Optional[str] = Field(None, max_length=200)
    targets: Optional[List[str]] = Field(None, max_items=10)
    constraints: Optional[Dict[str, Any]] = None
    attachment_ids: Optional[List[str]] = Field(None, max_items=20)
    campaign_type: Optional[Literal["evidence_review", "hypothesis_discovery", "candidate_triage"]] = None
    hypothesis_limit: Optional[int] = Field(None, ge=1, le=5)
    review_policy: Optional[Literal["standard", "strict", "automatic"]] = None


class CampaignRunRequest(BaseModel):
    model_name: Optional[str] = Field(None, max_length=120)


class CampaignDecisionRequest(BaseModel):
    action: str = Field(..., description="approve, revise, or stop")
    comment: str = Field("", max_length=2000)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",", 1)[0].strip()
    return request.headers.get("X-Real-IP") or (request.client.host if request.client else "unknown")


def _model_name(requested: Optional[str]) -> str:
    configured = os.getenv("DEEPSEEK_MODEL") if os.getenv("DEEPSEEK_API_KEY") else os.getenv("OPENAI_MODEL")
    return requested or configured or ("deepseek-v4-flash" if os.getenv("DEEPSEEK_API_KEY") else "gpt-4o")


def _validate_attachments(user_id: str, attachment_ids: List[str]) -> None:
    if not attachment_ids:
        return
    with get_connection() as conn:
        placeholders = ", ".join("?" for _ in attachment_ids)
        rows = conn.execute(
            "SELECT id FROM attachments WHERE user_id = ? AND status = 'ready' AND id IN (%s)" % placeholders,
            (user_id, *attachment_ids),
        ).fetchall()
    if {row["id"] for row in rows} != set(attachment_ids):
        raise HTTPException(status_code=400, detail="One or more attachments are unavailable or not owned by the user")


def _owned(campaign_id: str, user: dict) -> Dict[str, Any]:
    campaign = get_campaign(campaign_id, user_id=user["id"])
    if not campaign:
        raise HTTPException(status_code=404, detail="Campaign not found")
    return campaign


def _queue_for_run(run_id: str) -> str:
    run = get_run(run_id)
    if not run or run["current_stage"] != "executing":
        return "cpu"
    register_all_tools()
    plan = (get_stage_output(run_id, "plan_review") or {}).get("output", {})
    classes = {
        get_tool_spec(action.get("tool")).execution_class
        for action in plan.get("actions") or []
        if get_tool_spec(action.get("tool"))
    }
    if "gpu" in classes:
        return "gpu"
    if "docking" in classes:
        return "docking"
    return "cpu"


def _enqueue_run(campaign: Dict[str, Any], run_id: str, user: dict, request: Request, *, enforce_quota: bool) -> Dict[str, Any]:
    run = get_run(run_id)
    queue_name = _queue_for_run(run_id)
    try:
        job = job_manager.create_job(
            JobType.RESEARCH_CAMPAIGN.value,
            details={"campaign_id": campaign["id"], "run_id": run_id, "stage": run["current_stage"]},
            email=user.get("email"),
            user_id=user["id"],
            client_ip=_client_ip(request),
            queue_name=queue_name,
            max_retries=1,
            timeout_seconds=3600,
            enforce_quota=enforce_quota,
        )
    except Exception as exc:
        update_run(run_id, status="failed", error=str(getattr(exc, "detail", exc)))
        raise
    update_run(run_id, status="pending", job_id=job.id)
    try:
        backend_id = task_queue.enqueue(
            job.id,
            "campaign.advance",
            {"run_id": run_id},
            queue_name=queue_name,
            timeout_seconds=3600,
            max_retries=1,
        )
    except QueueConfigurationError as exc:
        update_run(run_id, status="failed", error=str(exc))
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"run": get_run(run_id), "job_id": job.id, "backend_job_id": backend_id}


@router.post("", summary="Create a research campaign")
async def create_campaign_api(request_data: CampaignCreateRequest, request: Request, user: dict = Depends(get_current_user)):
    _validate_attachments(user["id"], request_data.attachment_ids)
    campaign = create_campaign(
        user["id"],
        request_data.title.strip(),
        request_data.objective.strip(),
        disease=request_data.disease.strip() if request_data.disease else None,
        targets=[target.strip() for target in request_data.targets if target.strip()],
        constraints=request_data.constraints,
        attachment_ids=request_data.attachment_ids,
        conversation_id=request_data.conversation_id,
        config={
            "campaign_type": request_data.campaign_type,
            "hypothesis_limit": request_data.hypothesis_limit,
            "review_policy": request_data.review_policy,
            "max_tool_calls": 20,
            "max_revision_rounds": 1,
        },
    )
    record_audit_event(action="campaign.created", resource_type="research_campaign", actor_user_id=user["id"], resource_id=campaign["id"], client_ip=_client_ip(request))
    return campaign


@router.get("", summary="List research campaigns")
async def list_campaigns_api(include_archived: bool = False, user: dict = Depends(get_current_user)):
    return {"campaigns": list_campaigns(user["id"], include_archived=include_archived)}


@router.get("/{campaign_id}", summary="Get a complete campaign dossier")
async def get_campaign_api(campaign_id: str, user: dict = Depends(get_current_user)):
    detail = campaign_detail(campaign_id, user["id"])
    if not detail:
        raise HTTPException(status_code=404, detail="Campaign not found")
    return detail


@router.patch("/{campaign_id}", summary="Update a draft campaign")
async def update_campaign_api(campaign_id: str, request_data: CampaignUpdateRequest, user: dict = Depends(get_current_user)):
    _owned(campaign_id, user)
    values = request_data.model_dump(exclude_unset=True) if hasattr(request_data, "model_dump") else request_data.dict(exclude_unset=True)
    if values.get("attachment_ids") is not None:
        _validate_attachments(user["id"], values["attachment_ids"])
    config_fields = {key: values.pop(key) for key in ("campaign_type", "hypothesis_limit", "review_policy") if key in values}
    if config_fields:
        campaign = _owned(campaign_id, user)
        values["config"] = normalize_campaign_config({**campaign.get("config", {}), **config_fields})
    try:
        return update_campaign_draft(campaign_id, user["id"], values)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{campaign_id}/archive", summary="Archive a completed or draft campaign")
async def archive_campaign_api(campaign_id: str, request: Request, user: dict = Depends(get_current_user)):
    _owned(campaign_id, user)
    if not archive_campaign(campaign_id, user["id"]):
        raise HTTPException(status_code=409, detail="Running campaigns cannot be archived")
    record_audit_event(action="campaign.archived", resource_type="research_campaign", actor_user_id=user["id"], resource_id=campaign_id, client_ip=_client_ip(request))
    return {"status": "archived", "campaign_id": campaign_id}


@router.post("/{campaign_id}/runs", summary="Start a new campaign run")
async def start_campaign_run_api(campaign_id: str, request_data: CampaignRunRequest, request: Request, user: dict = Depends(get_current_user)):
    campaign = _owned(campaign_id, user)
    try:
        run = create_run(
            campaign_id,
            user["id"],
            _model_name(request_data.model_name),
            {
                **campaign.get("config", {}),
                "revision_count": 0,
                "max_revision_rounds": campaign.get("config", {}).get("max_revision_rounds", 1),
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _enqueue_run(get_campaign(campaign_id), run["id"], user, request, enforce_quota=True)


@router.post("/{campaign_id}/decisions", summary="Approve, revise, or stop a campaign review gate")
async def decide_campaign_api(campaign_id: str, request_data: CampaignDecisionRequest, request: Request, user: dict = Depends(get_current_user)):
    campaign = _owned(campaign_id, user)
    run = get_run(campaign.get("active_run_id")) if campaign.get("active_run_id") else None
    if not run or run["status"] != "waiting_for_review" or run["current_stage"] not in {"scope_review", "plan_review"}:
        raise HTTPException(status_code=409, detail="Campaign is not waiting at a review gate")
    action = request_data.action.strip().lower()
    if action not in {"approve", "revise", "stop"}:
        raise HTTPException(status_code=400, detail="action must be approve, revise, or stop")
    record_decision(campaign_id, run["id"], user["id"], run["current_stage"], action, request_data.comment.strip())
    record_audit_event(action="campaign.decision.%s" % action, resource_type="research_campaign", actor_user_id=user["id"], resource_id=campaign_id, metadata={"run_id": run["id"], "stage": run["current_stage"]}, client_ip=_client_ip(request))

    if action == "stop":
        if run.get("job_id"):
            task_queue.cancel(run["job_id"])
        update_run(run["id"], status="cancelled", stage="cancelled", error="Stopped by user")
        return {"status": "cancelled", "campaign_id": campaign_id, "run_id": run["id"]}

    if action == "revise" and run["current_stage"] == "scope_review":
        update_run(run["id"], status="cancelled", stage="cancelled", error="Scope returned for revision")
        set_campaign_state(campaign_id, status="draft", stage="draft", active_run_id=None)
        return {"status": "draft", "campaign_id": campaign_id, "message": "Update the scope and start a new version."}

    if action == "revise":
        revision_count = int((run.get("config") or {}).get("revision_count", 0))
        max_revisions = int((run.get("config") or {}).get("max_revision_rounds", 1))
        if revision_count >= max_revisions:
            raise HTTPException(status_code=409, detail="The configured revision limit has already been used")
        if campaign.get("campaign_type") == "candidate_triage":
            update_run(run["id"], status="cancelled", stage="cancelled", error="Compute plan returned for revision")
            set_campaign_state(campaign_id, status="draft", stage="draft", active_run_id=None)
            return {
                "status": "draft",
                "campaign_id": campaign_id,
                "message": "Update the candidate set or scope and start a new version.",
            }
        update_run_config(run["id"], {"revision_count": revision_count + 1, "revision_feedback": request_data.comment.strip()})
        update_run(run["id"], status="pending", stage="hypotheses")
    else:
        next_stage = "evidence" if run["current_stage"] == "scope_review" else "executing"
        update_run(run["id"], status="pending", stage=next_stage)
    return _enqueue_run(get_campaign(campaign_id), run["id"], user, request, enforce_quota=False)


@router.get("/{campaign_id}/export", summary="Export a campaign dossier")
async def export_campaign_api(campaign_id: str, user: dict = Depends(get_current_user)):
    detail = campaign_detail(campaign_id, user["id"])
    if not detail:
        raise HTTPException(status_code=404, detail="Campaign not found")
    active_run = detail.get("active_run")
    if not active_run or not active_run.get("job_id"):
        raise HTTPException(status_code=409, detail="Campaign has no run to export")
    stored = result_storage.store_result(
        job_id=active_run["job_id"],
        content=detail,
        filename="campaign-%s-export.json" % campaign_id[:8],
        content_type="application/json",
        expiry_hours=168,
        user_id=user["id"],
    )
    return {"artifact": {**stored.to_dict(), "download_url": result_storage.get_download_url(stored.id)}}

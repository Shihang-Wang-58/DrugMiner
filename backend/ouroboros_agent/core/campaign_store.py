"""SQLite persistence for user-owned, auditable research campaigns."""

from typing import Any, Dict, List, Optional

from ouroboros_agent.core.auth_storage import (
    create_uuid,
    get_connection,
    json_dumps,
    json_loads,
    now_iso,
    row_to_dict,
)


CAMPAIGN_STAGES = (
    "draft",
    "scoping",
    "scope_review",
    "evidence",
    "synthesis",
    "hypotheses",
    "ranking",
    "planning",
    "plan_review",
    "executing",
    "candidate_triage",
    "verifying",
    "complete",
)
TERMINAL_CAMPAIGN_STATES = {"complete", "failed", "cancelled", "archived"}
CAMPAIGN_TYPES = {"evidence_review", "hypothesis_discovery", "candidate_triage"}
REVIEW_POLICIES = {"standard", "strict", "automatic"}


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(parsed, maximum))


def normalize_campaign_config(config: Optional[Dict[str, Any]], *, legacy: bool = False) -> Dict[str, Any]:
    values = dict(config or {})
    campaign_type = str(values.get("campaign_type") or "hypothesis_discovery")
    review_policy = str(values.get("review_policy") or ("strict" if legacy else "standard"))
    if campaign_type not in CAMPAIGN_TYPES:
        campaign_type = "hypothesis_discovery"
    if review_policy not in REVIEW_POLICIES:
        review_policy = "strict" if legacy else "standard"
    values.update(
        {
            "campaign_type": campaign_type,
            "review_policy": review_policy,
            "hypothesis_limit": _bounded_int(values.get("hypothesis_limit", values.get("max_hypotheses", 3)), 3, 1, 5),
            "max_tool_calls": _bounded_int(values.get("max_tool_calls", 20), 20, 1, 40),
            "max_revision_rounds": _bounded_int(values.get("max_revision_rounds", 1), 1, 0, 2),
        }
    )
    values.pop("max_hypotheses", None)
    return values


def _campaign_dict(row) -> Dict[str, Any]:
    data = row_to_dict(row)
    data["targets"] = json_loads(data.pop("targets_json"), []) or []
    data["constraints"] = json_loads(data.pop("constraints_json"), {}) or {}
    data["attachment_ids"] = json_loads(data.pop("attachment_ids_json"), []) or []
    raw_config = json_loads(data.pop("config_json"), {}) or {}
    config = normalize_campaign_config(raw_config, legacy="campaign_type" not in raw_config)
    data["config"] = config
    data["campaign_type"] = config["campaign_type"]
    data["review_policy"] = config["review_policy"]
    data["hypothesis_limit"] = config["hypothesis_limit"]
    return data


def _run_dict(row) -> Dict[str, Any]:
    data = row_to_dict(row)
    data["config"] = json_loads(data.pop("config_json"), {}) or {}
    data["manifest"] = json_loads(data.pop("manifest_json"), {}) or {}
    return data


def _stage_dict(row) -> Dict[str, Any]:
    data = row_to_dict(row)
    data["output"] = json_loads(data.pop("output_json"), {}) or {}
    return data


def _hypothesis_dict(row) -> Dict[str, Any]:
    data = row_to_dict(row)
    data["predictions"] = json_loads(data.pop("predictions_json"), []) or []
    data["test_plan"] = json_loads(data.pop("test_plan_json"), []) or []
    data["scores"] = json_loads(data.pop("score_json"), {}) or {}
    return data


def create_campaign(
    user_id: str,
    title: str,
    objective: str,
    *,
    disease: Optional[str] = None,
    targets: Optional[List[str]] = None,
    constraints: Optional[Dict[str, Any]] = None,
    attachment_ids: Optional[List[str]] = None,
    conversation_id: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    campaign_id = create_uuid()
    now = now_iso()
    with get_connection() as conn:
        if conversation_id:
            row = conn.execute(
                "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if not row:
                raise ValueError("Conversation was not found or is not owned by the user")
        conn.execute(
            """
            INSERT INTO research_campaigns (
                id, user_id, conversation_id, title, objective, disease,
                targets_json, constraints_json, attachment_ids_json,
                status, current_stage, config_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', 'draft', ?, ?, ?)
            """,
            (
                campaign_id,
                user_id,
                conversation_id,
                title,
                objective,
                disease,
                json_dumps(targets or []),
                json_dumps(constraints or {}),
                json_dumps(attachment_ids or []),
                json_dumps(normalize_campaign_config(config)),
                now,
                now,
            ),
        )
    return get_campaign(campaign_id, user_id=user_id)


def get_campaign(campaign_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    sql = "SELECT * FROM research_campaigns WHERE id = ?"
    params: List[Any] = [campaign_id]
    if user_id is not None:
        sql += " AND user_id = ?"
        params.append(user_id)
    with get_connection() as conn:
        row = conn.execute(sql, params).fetchone()
    return _campaign_dict(row) if row else None


def list_campaigns(user_id: str, include_archived: bool = False, limit: int = 100) -> List[Dict[str, Any]]:
    clauses = ["user_id = ?"]
    params: List[Any] = [user_id]
    if not include_archived:
        clauses.append("archived_at IS NULL")
    params.append(max(1, min(int(limit), 500)))
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM research_campaigns WHERE %s ORDER BY updated_at DESC LIMIT ?" % " AND ".join(clauses),
            params,
        ).fetchall()
    return [_campaign_dict(row) for row in rows]


def update_campaign_draft(campaign_id: str, user_id: str, values: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    campaign = get_campaign(campaign_id, user_id=user_id)
    if not campaign:
        return None
    if campaign["status"] != "draft":
        raise ValueError("Only draft campaigns can be edited")
    allowed = {"title", "objective", "disease", "targets", "constraints", "attachment_ids", "config"}
    updates = []
    params: List[Any] = []
    json_columns = {
        "targets": "targets_json",
        "constraints": "constraints_json",
        "attachment_ids": "attachment_ids_json",
        "config": "config_json",
    }
    for key, value in values.items():
        if key not in allowed or value is None:
            continue
        column = json_columns.get(key, key)
        updates.append("%s = ?" % column)
        params.append(json_dumps(value) if key in json_columns else value)
    if not updates:
        return campaign
    updates.append("updated_at = ?")
    params.extend([now_iso(), campaign_id, user_id])
    with get_connection() as conn:
        conn.execute(
            "UPDATE research_campaigns SET %s WHERE id = ? AND user_id = ?" % ", ".join(updates),
            params,
        )
    return get_campaign(campaign_id, user_id=user_id)


def archive_campaign(campaign_id: str, user_id: str) -> bool:
    now = now_iso()
    with get_connection() as conn:
        cur = conn.execute(
            """
            UPDATE research_campaigns
            SET archived_at = ?, status = 'archived', updated_at = ?
            WHERE id = ? AND user_id = ? AND status NOT IN ('running', 'waiting_for_review')
            """,
            (now, now, campaign_id, user_id),
        )
    return bool(cur.rowcount)


def set_campaign_state(
    campaign_id: str,
    *,
    status: str,
    stage: str,
    active_run_id: Optional[str] = None,
) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE research_campaigns
            SET status = ?, current_stage = ?, active_run_id = ?, updated_at = ?
            WHERE id = ?
            """,
            (status, stage, active_run_id, now_iso(), campaign_id),
        )


def create_run(campaign_id: str, user_id: str, model_name: str, config: Dict[str, Any]) -> Dict[str, Any]:
    campaign = get_campaign(campaign_id, user_id=user_id)
    if not campaign:
        raise ValueError("Campaign not found")
    if campaign.get("archived_at") or campaign["status"] == "archived":
        raise ValueError("Archived campaigns cannot be restarted")
    if campaign["status"] in {"running", "waiting_for_review"}:
        raise ValueError("Campaign already has an active run")
    now = now_iso()
    run_id = create_uuid()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 AS version FROM campaign_runs WHERE campaign_id = ?",
            (campaign_id,),
        ).fetchone()
        version = int(row["version"])
        conn.execute(
            """
            INSERT INTO campaign_runs (
                id, campaign_id, version, status, current_stage, model_name,
                prompt_version, config_json, manifest_json, created_at, updated_at
            ) VALUES (?, ?, ?, 'pending', 'scoping', ?, 'campaign-v2', ?, '{}', ?, ?)
            """,
            (run_id, campaign_id, version, model_name, json_dumps(config), now, now),
        )
        conn.execute(
            """
            UPDATE research_campaigns
            SET active_run_id = ?, status = 'running', current_stage = 'scoping', updated_at = ?
            WHERE id = ?
            """,
            (run_id, now, campaign_id),
        )
    return get_run(run_id)


def get_run(run_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM campaign_runs WHERE id = ?", (run_id,)).fetchone()
    return _run_dict(row) if row else None


def get_active_run(campaign_id: str) -> Optional[Dict[str, Any]]:
    campaign = get_campaign(campaign_id)
    return get_run(campaign["active_run_id"]) if campaign and campaign.get("active_run_id") else None


def update_run(
    run_id: str,
    *,
    status: Optional[str] = None,
    stage: Optional[str] = None,
    job_id: Optional[str] = None,
    manifest: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    run = get_run(run_id)
    if not run:
        return None
    now = now_iso()
    updates = ["updated_at = ?"]
    params: List[Any] = [now]
    for column, value in (("status", status), ("current_stage", stage), ("job_id", job_id), ("error", error)):
        if value is not None:
            updates.append("%s = ?" % column)
            params.append(value)
    if manifest is not None:
        updates.append("manifest_json = ?")
        params.append(json_dumps(manifest))
    effective_status = status or run["status"]
    if effective_status == "running" and not run.get("started_at"):
        updates.append("started_at = ?")
        params.append(now)
    if effective_status in {"complete", "failed", "cancelled"}:
        updates.append("finished_at = ?")
        params.append(now)
    params.append(run_id)
    with get_connection() as conn:
        conn.execute("UPDATE campaign_runs SET %s WHERE id = ?" % ", ".join(updates), params)
        campaign_status = effective_status
        campaign_stage = stage or run["current_stage"]
        if effective_status == "waiting_for_review":
            campaign_status = "waiting_for_review"
        elif effective_status in {"pending", "running"}:
            campaign_status = "running"
        conn.execute(
            "UPDATE research_campaigns SET status = ?, current_stage = ?, updated_at = ? WHERE id = ?",
            (campaign_status, campaign_stage, now, run["campaign_id"]),
        )
    return get_run(run_id)


def update_run_config(run_id: str, values: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    run = get_run(run_id)
    if not run:
        return None
    config = dict(run.get("config") or {})
    config.update(values)
    with get_connection() as conn:
        conn.execute(
            "UPDATE campaign_runs SET config_json = ?, updated_at = ? WHERE id = ?",
            (json_dumps(config), now_iso(), run_id),
        )
    return get_run(run_id)


def save_stage_output(
    run_id: str,
    stage: str,
    output: Dict[str, Any],
    *,
    status: str = "complete",
    job_id: Optional[str] = None,
) -> Dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise ValueError("Campaign run not found")
    now = now_iso()
    with get_connection() as conn:
        existing = conn.execute(
            "SELECT id, attempt FROM campaign_stage_outputs WHERE run_id = ? AND stage = ?",
            (run_id, stage),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE campaign_stage_outputs
                SET status = ?, output_json = ?, attempt = ?, job_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, json_dumps(output), int(existing["attempt"]) + 1, job_id, now, existing["id"]),
            )
            output_id = existing["id"]
        else:
            output_id = create_uuid()
            conn.execute(
                """
                INSERT INTO campaign_stage_outputs (
                    id, campaign_id, run_id, stage, status, output_json,
                    attempt, job_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (output_id, run["campaign_id"], run_id, stage, status, json_dumps(output), job_id, now, now),
            )
        row = conn.execute("SELECT * FROM campaign_stage_outputs WHERE id = ?", (output_id,)).fetchone()
    return _stage_dict(row)


def get_stage_output(run_id: str, stage: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM campaign_stage_outputs WHERE run_id = ? AND stage = ?",
            (run_id, stage),
        ).fetchone()
    return _stage_dict(row) if row else None


def replace_hypotheses(run_id: str, items: List[Dict[str, Any]], revision: int = 1) -> List[Dict[str, Any]]:
    run = get_run(run_id)
    if not run:
        raise ValueError("Campaign run not found")
    now = now_iso()
    with get_connection() as conn:
        conn.execute("DELETE FROM hypotheses WHERE run_id = ?", (run_id,))
        for index, item in enumerate(items[:5], start=1):
            conn.execute(
                """
                INSERT INTO hypotheses (
                    id, campaign_id, run_id, version, rank, status, statement,
                    rationale, predictions_json, test_plan_json, uncertainty,
                    score_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'candidate', ?, ?, ?, ?, ?, '{}', ?, ?)
                """,
                (
                    create_uuid(), run["campaign_id"], run_id, revision, index,
                    item["statement"], item.get("rationale", ""),
                    json_dumps(item.get("predictions", [])),
                    json_dumps(item.get("test_plan", [])),
                    item.get("uncertainty", ""), now, now,
                ),
            )
    return list_hypotheses(run_id)


def list_hypotheses(run_id: str) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM hypotheses WHERE run_id = ? ORDER BY rank ASC, created_at ASC",
            (run_id,),
        ).fetchall()
    return [_hypothesis_dict(row) for row in rows]


def save_review(hypothesis_id: str, run_id: str, review: Dict[str, Any]) -> Dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise ValueError("Campaign run not found")
    now = now_iso()
    review_id = create_uuid()
    scores = review.get("scores", {})
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO campaign_reviews (
                id, hypothesis_id, campaign_id, run_id, reviewer_role,
                criteria_json, verdict, summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                review_id, hypothesis_id, run["campaign_id"], run_id,
                review.get("reviewer_role", "scientific_critic"), json_dumps(scores),
                review.get("verdict", "revise"), review.get("summary", ""), now,
            ),
        )
        conn.execute(
            "UPDATE hypotheses SET score_json = ?, updated_at = ? WHERE id = ? AND run_id = ?",
            (json_dumps(scores), now, hypothesis_id, run_id),
        )
        row = conn.execute("SELECT * FROM campaign_reviews WHERE id = ?", (review_id,)).fetchone()
    data = row_to_dict(row)
    data["criteria"] = json_loads(data.pop("criteria_json"), {}) or {}
    return data


def rank_hypotheses(run_id: str) -> List[Dict[str, Any]]:
    hypotheses = list_hypotheses(run_id)
    hypotheses.sort(key=lambda item: (-sum(float(value or 0) for value in item["scores"].values()), item["created_at"]))
    with get_connection() as conn:
        for rank, item in enumerate(hypotheses, start=1):
            conn.execute(
                "UPDATE hypotheses SET rank = ?, status = ?, updated_at = ? WHERE id = ?",
                (rank, "selected" if rank == 1 else "ranked", now_iso(), item["id"]),
            )
    return list_hypotheses(run_id)


def link_hypothesis_evidence(
    hypothesis_id: str,
    run_id: str,
    citation_id: str,
    stance: str,
    claim: str,
    snapshot: Dict[str, Any],
) -> None:
    run = get_run(run_id)
    if not run:
        raise ValueError("Campaign run not found")
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO hypothesis_evidence (
                id, hypothesis_id, campaign_id, run_id, citation_id,
                stance, claim, snapshot_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                create_uuid(), hypothesis_id, run["campaign_id"], run_id,
                citation_id, stance, claim, json_dumps(snapshot), now_iso(),
            ),
        )


def record_decision(
    campaign_id: str,
    run_id: Optional[str],
    user_id: str,
    stage: str,
    action: str,
    comment: str,
) -> Dict[str, Any]:
    decision_id = create_uuid()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO campaign_decisions (
                id, campaign_id, run_id, user_id, stage, action, comment, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (decision_id, campaign_id, run_id, user_id, stage, action, comment, now_iso()),
        )
        row = conn.execute("SELECT * FROM campaign_decisions WHERE id = ?", (decision_id,)).fetchone()
    return row_to_dict(row)


def campaign_detail(campaign_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    campaign = get_campaign(campaign_id, user_id=user_id)
    if not campaign:
        return None
    with get_connection() as conn:
        run_rows = conn.execute(
            "SELECT * FROM campaign_runs WHERE campaign_id = ? ORDER BY version DESC",
            (campaign_id,),
        ).fetchall()
        stage_rows = conn.execute(
            "SELECT * FROM campaign_stage_outputs WHERE campaign_id = ? ORDER BY created_at ASC",
            (campaign_id,),
        ).fetchall()
        review_rows = conn.execute(
            "SELECT * FROM campaign_reviews WHERE campaign_id = ? ORDER BY created_at ASC",
            (campaign_id,),
        ).fetchall()
        evidence_rows = conn.execute(
            "SELECT * FROM hypothesis_evidence WHERE campaign_id = ? ORDER BY created_at ASC",
            (campaign_id,),
        ).fetchall()
        decision_rows = conn.execute(
            "SELECT * FROM campaign_decisions WHERE campaign_id = ? ORDER BY created_at ASC",
            (campaign_id,),
        ).fetchall()
    runs = [_run_dict(row) for row in run_rows]
    active_run = next((run for run in runs if run["id"] == campaign.get("active_run_id")), None)
    hypotheses = list_hypotheses(active_run["id"]) if active_run else []
    reviews = []
    for row in review_rows:
        item = row_to_dict(row)
        item["criteria"] = json_loads(item.pop("criteria_json"), {}) or {}
        reviews.append(item)
    evidence = []
    for row in evidence_rows:
        item = row_to_dict(row)
        item["snapshot"] = json_loads(item.pop("snapshot_json"), {}) or {}
        evidence.append(item)
    campaign.update(
        {
            "runs": runs,
            "active_run": active_run,
            "stages": [_stage_dict(row) for row in stage_rows],
            "hypotheses": hypotheses,
            "reviews": reviews,
            "evidence_links": evidence,
            "decisions": [row_to_dict(row) for row in decision_rows],
        }
    )
    return campaign

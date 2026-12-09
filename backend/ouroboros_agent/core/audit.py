"""Append-only audit events for privileged and destructive operations."""

from typing import Any, Dict, List, Optional

from ouroboros_agent.core.auth_storage import create_uuid, get_connection, json_dumps, json_loads, now_iso

SENSITIVE_KEYS = {"password", "token", "secret", "authorization", "content", "pdb_content", "sequence"}


def _safe_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    safe = {}
    for key, value in (metadata or {}).items():
        if any(part in str(key).lower() for part in SENSITIVE_KEYS):
            safe[str(key)] = "[redacted]"
        elif isinstance(value, str) and len(value) > 500:
            safe[str(key)] = value[:500] + "...(truncated)"
        else:
            safe[str(key)] = value
    return safe


def record_audit_event(
    *,
    action: str,
    resource_type: str,
    actor_user_id: Optional[str] = None,
    resource_id: Optional[str] = None,
    target_user_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    client_ip: Optional[str] = None,
) -> str:
    event_id = create_uuid()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO audit_events (
                id, actor_user_id, action, resource_type, resource_id,
                target_user_id, metadata_json, client_ip, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id, actor_user_id, action, resource_type, resource_id,
                target_user_id, json_dumps(_safe_metadata(metadata)), client_ip, now_iso(),
            ),
        )
    return event_id


def list_audit_events(
    *,
    actor_user_id: Optional[str] = None,
    action: Optional[str] = None,
    resource_type: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    clauses = []
    params = []
    if actor_user_id:
        clauses.append("actor_user_id = ?")
        params.append(actor_user_id)
    if action:
        clauses.append("action = ?")
        params.append(action)
    if resource_type:
        clauses.append("resource_type = ?")
        params.append(resource_type)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    params.extend([max(1, min(int(limit), 500)), max(0, int(offset))])
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_events%s ORDER BY created_at DESC LIMIT ? OFFSET ?" % where,
            params,
        ).fetchall()
    events = []
    for row in rows:
        event = dict(row)
        event["metadata"] = json_loads(event.pop("metadata_json", None), {}) or {}
        events.append(event)
    return events

"""SQLite-backed conversation storage for Agent chats."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from ouroboros_agent.core.auth_storage import get_connection, json_dumps, json_loads, now_iso


def _message_row_to_dict(row) -> Dict[str, Any]:
    metadata = json_loads(row["metadata_json"], {}) or {}
    message = {
        "id": row["id"],
        "role": row["role"],
        "content": row["content"],
        "timestamp": row["created_at"],
        "client_message_id": row["client_message_id"],
        "metadata": metadata,
    }
    for key in ("citations", "artifacts", "attachments", "tool_trace"):
        message[key] = metadata.get(key, [])
    return message


def ensure_conversation(conversation_id: str, user_id: str, job_id: Optional[str] = None) -> Dict[str, Any]:
    now = now_iso()
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if row:
            updates = ["updated_at = ?"]
            params = [now]
            if job_id:
                updates.append("job_id = ?")
                params.append(job_id)
            params.append(conversation_id)
            conn.execute(f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?", params)
        else:
            conn.execute(
                """
                INSERT INTO conversations (id, user_id, created_at, updated_at, title, job_id)
                VALUES (?, ?, ?, ?, NULL, ?)
                """,
                (conversation_id, user_id, now, now, job_id),
            )
    conv = get_conversation(conversation_id)
    assert conv is not None
    return conv


def touch_conversation(conversation_id: str, job_id: Optional[str] = None) -> None:
    now = now_iso()
    with get_connection() as conn:
        if job_id:
            conn.execute("UPDATE conversations SET updated_at = ?, job_id = ? WHERE id = ?", (now, job_id, conversation_id))
        else:
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))


def append_message(
    conversation_id: str,
    role: str,
    content: str,
    timestamp: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    client_message_id: Optional[str] = None,
) -> Dict[str, Any]:
    created_at = timestamp or now_iso()
    metadata = metadata or {}
    with get_connection() as conn:
        if client_message_id:
            existing = conn.execute(
                """
                SELECT id, role, content, created_at, client_message_id, metadata_json
                FROM messages
                WHERE conversation_id = ? AND role = ? AND client_message_id = ?
                """,
                (conversation_id, role, client_message_id),
            ).fetchone()
            if existing:
                return _message_row_to_dict(existing)
        cursor = conn.execute(
            """
            INSERT INTO messages (
                conversation_id, role, content, created_at, client_message_id, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, role, content, created_at, client_message_id, json_dumps(metadata)),
        )
        if role == "user":
            title = " ".join(content.strip().split())[:80] or "New conversation"
            conn.execute(
                """
                UPDATE conversations
                SET updated_at = ?, title = COALESCE(NULLIF(title, ''), ?)
                WHERE id = ?
                """,
                (created_at, title, conversation_id),
            )
        else:
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (created_at, conversation_id))
        row = conn.execute(
            """
            SELECT id, role, content, created_at, client_message_id, metadata_json
            FROM messages WHERE id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()
    return _message_row_to_dict(row)


def get_message_by_client_id(
    conversation_id: str,
    role: str,
    client_message_id: str,
) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, role, content, created_at, client_message_id, metadata_json
            FROM messages
            WHERE conversation_id = ? AND role = ? AND client_message_id = ?
            """,
            (conversation_id, role, client_message_id),
        ).fetchone()
    return _message_row_to_dict(row) if row else None


def get_conversation(conversation_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        conv = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if not conv:
            return None
        messages = conn.execute(
            """
            SELECT id, role, content, created_at, client_message_id, metadata_json
            FROM messages WHERE conversation_id = ? ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()
    return {
        "id": conv["id"],
        "user_id": conv["user_id"],
        "created_at": conv["created_at"],
        "updated_at": conv["updated_at"],
        "title": conv["title"],
        "job_id": conv["job_id"],
        "messages": [_message_row_to_dict(row) for row in messages],
    }


def list_conversations(user_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    params: List[Any] = []
    where = ""
    if user_id:
        where = "WHERE c.user_id = ?"
        params.append(user_id)
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(
            f"""
            SELECT
                c.id, c.user_id, c.created_at, c.updated_at, c.title, c.job_id,
                u.email AS user_email,
                COUNT(m.id) AS message_count,
                (
                    SELECT content FROM messages lm
                    WHERE lm.conversation_id = c.id
                    ORDER BY lm.id DESC
                    LIMIT 1
                ) AS last_message
            FROM conversations c
            LEFT JOIN users u ON u.id = c.user_id
            LEFT JOIN messages m ON m.conversation_id = c.id
            {where}
            GROUP BY c.id
            ORDER BY c.updated_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return [
        {
            "conversation_id": row["id"],
            "user_id": row["user_id"],
            "user_email": row["user_email"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "title": row["title"],
            "job_id": row["job_id"],
            "message_count": row["message_count"] or 0,
            "last_message": row["last_message"] or "",
        }
        for row in rows
    ]


def delete_conversation(conversation_id: str) -> bool:
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return bool(cur.rowcount)

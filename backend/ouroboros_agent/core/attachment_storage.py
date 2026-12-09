"""User-scoped attachment storage for Agent conversations."""

import hashlib
import mimetypes
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from ouroboros_agent.core.auth_storage import BEIJING_TZ, get_connection, now_iso
from ouroboros_agent.core.filesystem import ensure_private_directory, write_private_bytes


ALLOWED_ATTACHMENT_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".txt",
    ".smi",
    ".json",
    ".jsonl",
    ".sdf",
}
DEFAULT_CONTENT_TYPES = {
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".txt": "text/plain",
    ".smi": "text/plain",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".sdf": "chemical/x-mdl-sdfile",
}


@dataclass(frozen=True)
class AttachmentRecord:
    id: str
    user_id: str
    conversation_id: Optional[str]
    filename: str
    storage_name: str
    content_type: str
    size: int
    sha256: str
    created_at: str
    expires_at: str
    status: str = "ready"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("storage_name", None)
        return data

    def is_expired(self) -> bool:
        return datetime.now(BEIJING_TZ) >= datetime.fromisoformat(self.expires_at)


class AttachmentStorage:
    DEFAULT_EXPIRY_HOURS = 48

    def __init__(self, root: Optional[Path] = None):
        data_root = Path(os.getenv("DRUGMINER_DATA_DIR", "data"))
        self.root = Path(root or data_root / "attachments")
        ensure_private_directory(self.root)
        self.max_bytes = int(float(os.getenv("DRUGMINER_ATTACHMENT_MAX_MB", "20")) * 1024 * 1024)
        self._lock = threading.RLock()
        self.cleanup_expired()

    @staticmethod
    def _safe_filename(filename: str) -> str:
        basename = Path(filename or "attachment").name
        basename = re.sub(r"[^A-Za-z0-9._ -]+", "_", basename).strip(" .")
        return basename[:180] or "attachment"

    @staticmethod
    def _row_to_record(row) -> AttachmentRecord:
        return AttachmentRecord(
            id=row["id"],
            user_id=row["user_id"],
            conversation_id=row["conversation_id"],
            filename=row["filename"],
            storage_name=row["storage_name"],
            content_type=row["content_type"],
            size=int(row["size"]),
            sha256=row["sha256"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            status=row["status"],
        )

    def store_bytes(
        self,
        user_id: str,
        filename: str,
        content: bytes,
        content_type: Optional[str] = None,
        conversation_id: Optional[str] = None,
        expiry_hours: int = DEFAULT_EXPIRY_HOURS,
    ) -> AttachmentRecord:
        safe_name = self._safe_filename(filename)
        extension = Path(safe_name).suffix.lower()
        if extension not in ALLOWED_ATTACHMENT_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_ATTACHMENT_EXTENSIONS))
            raise ValueError(f"Unsupported attachment type. Allowed: {allowed}")
        if not content:
            raise ValueError("Attachment is empty")
        if len(content) > self.max_bytes:
            raise ValueError(f"Attachment exceeds the {self.max_bytes // (1024 * 1024)} MiB limit")

        attachment_id = str(uuid.uuid4())
        storage_name = f"{attachment_id}{extension}"
        detected_type = content_type or DEFAULT_CONTENT_TYPES.get(extension)
        if not detected_type or detected_type == "application/octet-stream":
            detected_type = DEFAULT_CONTENT_TYPES.get(extension) or mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
        created_at = datetime.now(BEIJING_TZ)
        record = AttachmentRecord(
            id=attachment_id,
            user_id=user_id,
            conversation_id=conversation_id,
            filename=safe_name,
            storage_name=storage_name,
            content_type=detected_type,
            size=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
            created_at=created_at.isoformat(),
            expires_at=(created_at + timedelta(hours=expiry_hours)).isoformat(),
        )
        path = self.root / storage_name
        with self._lock:
            write_private_bytes(path, content)
            try:
                with get_connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO attachments (
                            id, user_id, conversation_id, filename, storage_name,
                            content_type, size, sha256, created_at, expires_at, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.id,
                            record.user_id,
                            record.conversation_id,
                            record.filename,
                            record.storage_name,
                            record.content_type,
                            record.size,
                            record.sha256,
                            record.created_at,
                            record.expires_at,
                            record.status,
                        ),
                    )
            except Exception:
                path.unlink(missing_ok=True)
                raise
        return record

    def get(self, attachment_id: str) -> Optional[AttachmentRecord]:
        with get_connection() as conn:
            row = conn.execute("SELECT * FROM attachments WHERE id = ?", (attachment_id,)).fetchone()
        if not row:
            return None
        record = self._row_to_record(row)
        if record.is_expired() or not (self.root / record.storage_name).exists():
            self.delete(record.id)
            return None
        return record

    def get_owned(self, attachment_id: str, user_id: str, is_admin: bool = False) -> AttachmentRecord:
        record = self.get(attachment_id)
        if not record:
            raise FileNotFoundError("Attachment not found or expired")
        if not is_admin and record.user_id != user_id:
            raise PermissionError("Attachment belongs to another user")
        return record

    def get_path(self, attachment_id: str, user_id: str, is_admin: bool = False) -> Path:
        record = self.get_owned(attachment_id, user_id, is_admin)
        path = (self.root / record.storage_name).resolve()
        if self.root.resolve() not in path.parents:
            raise PermissionError("Invalid attachment path")
        return path

    def bind_to_conversation(self, attachment_ids: List[str], conversation_id: str, user_id: str) -> List[AttachmentRecord]:
        records = [self.get_owned(item, user_id) for item in attachment_ids]
        with get_connection() as conn:
            conversation = conn.execute(
                "SELECT user_id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if not conversation or conversation["user_id"] != user_id:
                raise PermissionError("Conversation belongs to another user")
            conn.executemany(
                "UPDATE attachments SET conversation_id = ? WHERE id = ? AND user_id = ?",
                [(conversation_id, record.id, user_id) for record in records],
            )
        return [
            AttachmentRecord(**{**asdict(record), "conversation_id": conversation_id})
            for record in records
        ]

    def list_for_conversation(self, conversation_id: str, user_id: str) -> List[AttachmentRecord]:
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM attachments
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY created_at ASC
                """,
                (conversation_id, user_id),
            ).fetchall()
        records = [self._row_to_record(row) for row in rows]
        return [record for record in records if not record.is_expired()]

    def delete(self, attachment_id: str, user_id: Optional[str] = None) -> bool:
        with self._lock:
            with get_connection() as conn:
                if user_id:
                    row = conn.execute(
                        "SELECT * FROM attachments WHERE id = ? AND user_id = ?",
                        (attachment_id, user_id),
                    ).fetchone()
                else:
                    row = conn.execute("SELECT * FROM attachments WHERE id = ?", (attachment_id,)).fetchone()
                if not row:
                    return False
                record = self._row_to_record(row)
                conn.execute("DELETE FROM attachments WHERE id = ?", (attachment_id,))
            (self.root / record.storage_name).unlink(missing_ok=True)
        return True

    def cleanup_expired(self) -> int:
        now = now_iso()
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM attachments WHERE expires_at <= ?",
                (now,),
            ).fetchall()
        for row in rows:
            self.delete(row["id"])
        return len(rows)


attachment_storage = AttachmentStorage()


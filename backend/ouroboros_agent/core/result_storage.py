"""
Result Storage System for persisting task results with expiring download links.

Metadata is stored in SQLite; result payloads remain file-backed for efficient
large downloads.
"""

import json
import os
import uuid
import threading
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict

from ouroboros_agent.core.auth_storage import get_connection
from ouroboros_agent.core.filesystem import (
    ensure_private_directory,
    write_private_bytes,
    write_private_text,
)

BEIJING_TZ = timezone(timedelta(hours=8))


def get_beijing_time():
    return datetime.now(BEIJING_TZ)


@dataclass
class StoredResult:
    id: str
    job_id: str
    filename: str
    content_type: str
    size: int
    created_at: str
    expires_at: str
    download_count: int = 0
    user_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'StoredResult':
        data = dict(data)
        data.setdefault("user_id", None)
        data.setdefault("download_count", 0)
        return cls(**data)

    def is_expired(self) -> bool:
        expires = datetime.fromisoformat(self.expires_at)
        return get_beijing_time() > expires


class ResultStorage:
    _instance = None
    _lock = threading.Lock()
    DEFAULT_EXPIRY_HOURS = 48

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
        self._results: Dict[str, StoredResult] = {}
        self._lock = threading.Lock()
        self._storage_path = Path(
            storage_path
            or os.getenv("DRUGMINER_RESULT_STORAGE_DIR", "./results")
        )
        ensure_private_directory(self._storage_path)
        self._index_file = self._storage_path / "index.json"
        self._load_index()
        self._cleanup_expired()

    def _row_to_result(self, row) -> StoredResult:
        return StoredResult(
            id=row["id"],
            job_id=row["job_id"],
            user_id=row["user_id"],
            filename=row["filename"],
            content_type=row["content_type"],
            size=int(row["size"]),
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            download_count=int(row["download_count"] or 0),
        )

    def _load_index(self):
        try:
            with get_connection() as conn:
                rows = conn.execute("SELECT * FROM stored_results").fetchall()
                for row in rows:
                    result = self._row_to_result(row)
                    self._results[result.id] = result
        except Exception as e:
            print(f"Warning: Failed to load results from SQLite: {e}")

        if self._results or not self._index_file.exists():
            return
        try:
            with open(self._index_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for item in data:
                result = StoredResult.from_dict(item)
                self._results[result.id] = result
                self._save_result(result)
            # SQLite is authoritative after a successful one-time legacy migration.
            self._index_file.unlink()
        except Exception as e:
            print(f"Warning: Failed to migrate results index: {e}")

    def _save_result(self, result: StoredResult):
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO stored_results (
                    id, job_id, user_id, filename, content_type, size,
                    created_at, expires_at, download_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    job_id=excluded.job_id,
                    user_id=excluded.user_id,
                    filename=excluded.filename,
                    content_type=excluded.content_type,
                    size=excluded.size,
                    expires_at=excluded.expires_at,
                    download_count=excluded.download_count
                """,
                (
                    result.id, result.job_id, result.user_id, result.filename,
                    result.content_type, result.size, result.created_at,
                    result.expires_at, result.download_count,
                ),
            )

    def _cleanup_expired(self):
        expired_ids = []
        for result_id, result in list(self._results.items()):
            if result.is_expired():
                expired_ids.append(result_id)
                file_path = self._storage_path / f"{result_id}.json"
                if file_path.exists():
                    try:
                        file_path.unlink()
                    except Exception:
                        pass
        if expired_ids:
            with self._lock:
                for result_id in expired_ids:
                    bin_path = self._storage_path / f"{result_id}.bin"
                    if bin_path.exists():
                        try:
                            bin_path.unlink()
                        except Exception:
                            pass
                    self._results.pop(result_id, None)
                with get_connection() as conn:
                    conn.executemany("DELETE FROM stored_results WHERE id = ?", [(rid,) for rid in expired_ids])
            print(f"Cleaned up {len(expired_ids)} expired results")

    def store_result(
        self,
        job_id: str,
        content: Any,
        filename: str = "result.json",
        content_type: str = "application/json",
        expiry_hours: int = None,
        user_id: Optional[str] = None,
    ) -> StoredResult:
        if expiry_hours is None:
            expiry_hours = self.DEFAULT_EXPIRY_HOURS
        if user_id is None:
            try:
                from ouroboros_agent.core.job_manager import job_manager
                job = job_manager.get_job(job_id)
                user_id = job.user_id if job else None
            except Exception:
                user_id = None
        if isinstance(content, (dict, list)):
            content_str = json.dumps(content, indent=2, ensure_ascii=False, default=str)
        elif isinstance(content, str):
            content_str = content
        else:
            content_str = str(content)

        result_id = str(uuid.uuid4())[:12]
        size = len(content_str.encode('utf-8'))
        now = get_beijing_time()
        result = StoredResult(
            id=result_id,
            job_id=job_id,
            user_id=user_id,
            filename=filename,
            content_type=content_type,
            size=size,
            created_at=now.isoformat(),
            expires_at=(now + timedelta(hours=expiry_hours)).isoformat(),
            download_count=0,
        )
        file_path = self._storage_path / f"{result_id}.json"
        write_private_text(file_path, content_str)
        with self._lock:
            self._results[result_id] = result
            self._save_result(result)
        return result

    def store_bytes(
        self,
        job_id: str,
        content: bytes,
        filename: str,
        content_type: str = "application/octet-stream",
        expiry_hours: int = None,
        user_id: Optional[str] = None,
    ) -> StoredResult:
        if expiry_hours is None:
            expiry_hours = self.DEFAULT_EXPIRY_HOURS
        if user_id is None:
            try:
                from ouroboros_agent.core.job_manager import job_manager
                job = job_manager.get_job(job_id)
                user_id = job.user_id if job else None
            except Exception:
                user_id = None

        result_id = str(uuid.uuid4())[:12]
        now = get_beijing_time()
        result = StoredResult(
            id=result_id,
            job_id=job_id,
            user_id=user_id,
            filename=filename,
            content_type=content_type,
            size=len(content),
            created_at=now.isoformat(),
            expires_at=(now + timedelta(hours=expiry_hours)).isoformat(),
            download_count=0,
        )
        file_path = self._storage_path / f"{result_id}.bin"
        write_private_bytes(file_path, content)
        with self._lock:
            self._results[result_id] = result
            self._save_result(result)
        return result

    def get_result(self, result_id: str) -> Optional[StoredResult]:
        result = self._results.get(result_id)
        if result is None:
            with get_connection() as conn:
                row = conn.execute("SELECT * FROM stored_results WHERE id = ?", (result_id,)).fetchone()
            if row:
                result = self._row_to_result(row)
                self._results[result.id] = result
        if result and result.is_expired():
            return None
        return result

    def get_content_bytes(self, result_id: str) -> Optional[bytes]:
        result = self.get_result(result_id)
        if not result:
            return None
        bin_path = self._storage_path / f"{result_id}.bin"
        json_path = self._storage_path / f"{result_id}.json"
        if bin_path.exists():
            file_path = bin_path
        elif json_path.exists():
            file_path = json_path
        else:
            return None
        with self._lock:
            result.download_count += 1
            self._save_result(result)
        with open(file_path, 'rb') as f:
            return f.read()

    def get_content(self, result_id: str) -> Optional[str]:
        content = self.get_content_bytes(result_id)
        if content is None:
            return None
        return content.decode('utf-8')

    def get_results_for_job(self, job_id: str, user_id: Optional[str] = None) -> list:
        with get_connection() as conn:
            if user_id is None:
                rows = conn.execute("SELECT * FROM stored_results WHERE job_id = ?", (job_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM stored_results WHERE job_id = ? AND user_id = ?", (job_id, user_id)).fetchall()
        results = [self._row_to_result(row) for row in rows]
        return [r for r in results if not r.is_expired()]

    def delete_result(self, result_id: str) -> bool:
        with self._lock:
            if self.get_result(result_id) is None:
                return False
            for suffix in (".json", ".bin"):
                file_path = self._storage_path / f"{result_id}{suffix}"
                if file_path.exists():
                    file_path.unlink()
            self._results.pop(result_id, None)
            with get_connection() as conn:
                conn.execute("DELETE FROM stored_results WHERE id = ?", (result_id,))
            return True

    def get_download_url(self, result_id: str) -> str:
        return f"/api/results/{result_id}/download"

    def get_expiry_info(self, result_id: str) -> Optional[Dict]:
        result = self.get_result(result_id)
        if not result:
            return None
        expires = datetime.fromisoformat(result.expires_at)
        remaining = expires - get_beijing_time()
        return {
            "expires_at": result.expires_at,
            "hours_remaining": max(0, remaining.total_seconds() / 3600),
            "is_expired": remaining.total_seconds() <= 0,
        }


result_storage = ResultStorage()

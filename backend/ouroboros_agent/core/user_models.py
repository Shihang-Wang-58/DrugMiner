"""User-owned reusable model registry and storage governance."""

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ouroboros_agent.core.auth_storage import create_uuid, get_connection, json_dumps, json_loads, now_iso


def directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return total
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def user_model_usage(user_id: str) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(size_bytes), 0) AS total FROM user_models WHERE user_id = ? AND is_deleted = 0",
            (user_id,),
        ).fetchone()
    return int(row["total"] or 0)


def ensure_model_quota(user_id: str, additional_bytes: int) -> None:
    quota = int(float(os.getenv("DRUGMINER_USER_MODEL_QUOTA_GB", "10")) * 1024 ** 3)
    if user_model_usage(user_id) + max(0, int(additional_bytes)) > quota:
        raise ValueError("User model storage quota exceeded")


def create_user_model(
    *,
    user_id: str,
    name: str,
    job_id: Optional[str],
    model_type: str,
    task_type: str,
    ouroboros_model: str,
    predictor_name: str,
    model_dir: str,
    model_id: Optional[str] = None,
    description: str = "",
    metric: Optional[str] = None,
    metrics: Optional[Dict[str, Any]] = None,
    manifest: Optional[Dict[str, Any]] = None,
    size_bytes: int = 0,
    version: int = 1,
    train_size: int = 0,
    valid_size: int = 0,
    test_size: int = 0,
    n_valid: int = 0,
    n_invalid: int = 0,
) -> Dict[str, Any]:
    model_id = model_id or create_uuid()
    now = now_iso()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO user_models (
                id, user_id, job_id, name, description, model_type, task_type,
                ouroboros_model, predictor_name, model_dir, metric, metrics_json,
                manifest_json, size_bytes, version, train_size, valid_size,
                test_size, n_valid, n_invalid, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_id, user_id, job_id, name, description, model_type, task_type,
                ouroboros_model, predictor_name, model_dir, metric, json_dumps(metrics or {}),
                json_dumps(manifest or {}), int(size_bytes), int(version), int(train_size),
                int(valid_size), int(test_size), int(n_valid), int(n_invalid), now, now,
            ),
        )
    model = get_user_model(model_id, include_deleted=True)
    if model is None or model.get("user_id") != user_id:
        raise RuntimeError("Failed to create user model registry entry")
    return model


def _row_to_model(row) -> Dict[str, Any]:
    model = dict(row)
    model["metrics"] = json_loads(model.pop("metrics_json", None), {}) or {}
    model["manifest"] = json_loads(model.pop("manifest_json", None), {}) or {}
    model["is_deleted"] = bool(model.get("is_deleted"))
    return model


def get_user_model(model_id: str, include_deleted: bool = False) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        if include_deleted:
            row = conn.execute("SELECT * FROM user_models WHERE id = ?", (model_id,)).fetchone()
        else:
            row = conn.execute("SELECT * FROM user_models WHERE id = ? AND is_deleted = 0", (model_id,)).fetchone()
    return _row_to_model(row) if row else None


def list_user_models(user_id: str, include_deleted: bool = False) -> List[Dict[str, Any]]:
    sql = "SELECT * FROM user_models WHERE user_id = ?"
    params = [user_id]
    if not include_deleted:
        sql += " AND is_deleted = 0"
    sql += " ORDER BY created_at DESC"
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_model(row) for row in rows]


def delete_user_model(model_id: str, remove_files: bool = True) -> bool:
    model = get_user_model(model_id)
    if model is None:
        return False
    now = now_iso()
    with get_connection() as conn:
        cursor = conn.execute(
            "UPDATE user_models SET is_deleted = 1, deleted_at = ?, updated_at = ? WHERE id = ? AND is_deleted = 0",
            (now, now, model_id),
        )
    if not cursor.rowcount:
        return False
    if remove_files:
        model_path = Path(model["model_dir"]).resolve()
        configured_root = Path(os.getenv("DRUGMINER_USER_MODEL_DIR", "datasets/user_models")).resolve()
        if configured_root in model_path.parents:
            owned_root = model_path.parent
            if owned_root.name == model_id and owned_root != configured_root:
                shutil.rmtree(owned_root, ignore_errors=True)
    return True


def soft_delete_user_model(model_id: str) -> bool:
    return delete_user_model(model_id, remove_files=True)

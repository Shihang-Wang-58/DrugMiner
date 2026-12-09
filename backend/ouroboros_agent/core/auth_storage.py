"""
SQLite-backed authentication and ownership storage for DrugMiner.

This module intentionally uses only the Python standard library so the first
multi-user deployment does not depend on installing extra database packages.
"""

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from ouroboros_agent.core.filesystem import (
    ensure_private_file,
    prepare_private_file,
)


BEIJING_TZ = timezone(timedelta(hours=8))
_DB_LOCK = threading.RLock()
_INITIALIZED = False


_MIGRATIONS = [
    (
        1,
        "research_campaigns",
        """
        CREATE TABLE IF NOT EXISTS research_campaigns (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            conversation_id TEXT,
            title TEXT NOT NULL,
            objective TEXT NOT NULL,
            disease TEXT,
            targets_json TEXT NOT NULL DEFAULT '[]',
            constraints_json TEXT NOT NULL DEFAULT '{}',
            attachment_ids_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'draft',
            current_stage TEXT NOT NULL DEFAULT 'draft',
            config_json TEXT NOT NULL DEFAULT '{}',
            active_run_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            archived_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS campaign_runs (
            id TEXT PRIMARY KEY,
            campaign_id TEXT NOT NULL,
            job_id TEXT,
            version INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            current_stage TEXT NOT NULL DEFAULT 'scoping',
            model_name TEXT NOT NULL,
            prompt_version TEXT NOT NULL DEFAULT 'campaign-v1',
            config_json TEXT NOT NULL DEFAULT '{}',
            manifest_json TEXT NOT NULL DEFAULT '{}',
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            UNIQUE(campaign_id, version),
            FOREIGN KEY(campaign_id) REFERENCES research_campaigns(id) ON DELETE CASCADE,
            FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS campaign_stage_outputs (
            id TEXT PRIMARY KEY,
            campaign_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            stage TEXT NOT NULL,
            status TEXT NOT NULL,
            output_json TEXT NOT NULL DEFAULT '{}',
            attempt INTEGER NOT NULL DEFAULT 1,
            job_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(run_id, stage),
            FOREIGN KEY(campaign_id) REFERENCES research_campaigns(id) ON DELETE CASCADE,
            FOREIGN KEY(run_id) REFERENCES campaign_runs(id) ON DELETE CASCADE,
            FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS hypotheses (
            id TEXT PRIMARY KEY,
            campaign_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            parent_id TEXT,
            version INTEGER NOT NULL DEFAULT 1,
            rank INTEGER,
            status TEXT NOT NULL DEFAULT 'candidate',
            statement TEXT NOT NULL,
            rationale TEXT NOT NULL DEFAULT '',
            predictions_json TEXT NOT NULL DEFAULT '[]',
            test_plan_json TEXT NOT NULL DEFAULT '[]',
            uncertainty TEXT NOT NULL DEFAULT '',
            score_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(campaign_id) REFERENCES research_campaigns(id) ON DELETE CASCADE,
            FOREIGN KEY(run_id) REFERENCES campaign_runs(id) ON DELETE CASCADE,
            FOREIGN KEY(parent_id) REFERENCES hypotheses(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS hypothesis_evidence (
            id TEXT PRIMARY KEY,
            hypothesis_id TEXT NOT NULL,
            campaign_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            citation_id TEXT NOT NULL,
            stance TEXT NOT NULL,
            claim TEXT NOT NULL DEFAULT '',
            snapshot_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY(hypothesis_id) REFERENCES hypotheses(id) ON DELETE CASCADE,
            FOREIGN KEY(campaign_id) REFERENCES research_campaigns(id) ON DELETE CASCADE,
            FOREIGN KEY(run_id) REFERENCES campaign_runs(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS campaign_reviews (
            id TEXT PRIMARY KEY,
            hypothesis_id TEXT NOT NULL,
            campaign_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            reviewer_role TEXT NOT NULL,
            criteria_json TEXT NOT NULL DEFAULT '{}',
            verdict TEXT NOT NULL,
            summary TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY(hypothesis_id) REFERENCES hypotheses(id) ON DELETE CASCADE,
            FOREIGN KEY(campaign_id) REFERENCES research_campaigns(id) ON DELETE CASCADE,
            FOREIGN KEY(run_id) REFERENCES campaign_runs(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS campaign_decisions (
            id TEXT PRIMARY KEY,
            campaign_id TEXT NOT NULL,
            run_id TEXT,
            user_id TEXT NOT NULL,
            stage TEXT NOT NULL,
            action TEXT NOT NULL,
            comment TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY(campaign_id) REFERENCES research_campaigns(id) ON DELETE CASCADE,
            FOREIGN KEY(run_id) REFERENCES campaign_runs(id) ON DELETE SET NULL,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_campaigns_user_updated ON research_campaigns(user_id, updated_at);
        CREATE INDEX IF NOT EXISTS idx_campaign_runs_campaign ON campaign_runs(campaign_id, version);
        CREATE INDEX IF NOT EXISTS idx_campaign_stage_run ON campaign_stage_outputs(run_id, stage);
        CREATE INDEX IF NOT EXISTS idx_hypotheses_run_rank ON hypotheses(run_id, rank);
        CREATE INDEX IF NOT EXISTS idx_hypothesis_evidence_hypothesis ON hypothesis_evidence(hypothesis_id, stance);
        CREATE INDEX IF NOT EXISTS idx_campaign_decisions_campaign ON campaign_decisions(campaign_id, created_at);
        """,
    ),
]


def now_iso() -> str:
    return datetime.now(BEIJING_TZ).isoformat()


def get_db_path() -> Path:
    configured = os.getenv("DRUGMINER_DB_PATH")
    if configured:
        return Path(configured)
    return Path(os.getenv("DRUGMINER_DATA_DIR", "data")) / "drugminer.sqlite3"


def _secure_database_files(db_path: Path) -> None:
    for candidate in (
        db_path,
        Path(str(db_path) + "-wal"),
        Path(str(db_path) + "-shm"),
    ):
        ensure_private_file(candidate)


@contextmanager
def get_connection():
    init_db()
    db_path = get_db_path()
    with _DB_LOCK:
        timeout = float(os.getenv("DRUGMINER_SQLITE_TIMEOUT_SECONDS", "15"))
        conn = sqlite3.connect(db_path, timeout=timeout)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = %d" % int(timeout * 1000))
            conn.execute("PRAGMA synchronous = NORMAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
            _secure_database_files(db_path)


def init_db() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    with _DB_LOCK:
        if _INITIALIZED:
            return
        db_path = get_db_path()
        prepare_private_file(db_path)
        timeout = float(os.getenv("DRUGMINER_SQLITE_TIMEOUT_SECONDS", "15"))
        conn = sqlite3.connect(db_path, timeout=timeout)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = %d" % int(timeout * 1000))
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    name TEXT,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    is_verified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_login_at TEXT
                );

                CREATE TABLE IF NOT EXISTS email_verification_tokens (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used_at TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS password_reset_tokens (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used_at TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT,
                    error TEXT,
                    progress REAL NOT NULL DEFAULT 0,
                    email TEXT,
                    user_id TEXT,
                    client_ip TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    title TEXT,
                    job_id TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    client_message_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS attachments (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT,
                    filename TEXT NOT NULL,
                    storage_name TEXT NOT NULL UNIQUE,
                    content_type TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ready',
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS external_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS stored_results (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    user_id TEXT,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    download_count INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS quota_usage (
                    user_id TEXT NOT NULL,
                    quota_date TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(user_id, quota_date, task_type),
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS user_models (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    job_id TEXT,
                    name TEXT NOT NULL,
                    model_type TEXT NOT NULL DEFAULT 'qsar',
                    task_type TEXT NOT NULL,
                    ouroboros_model TEXT NOT NULL DEFAULT 'Ouroboros_M1c',
                    predictor_name TEXT NOT NULL,
                    model_dir TEXT NOT NULL,
                    smiles_column TEXT NOT NULL DEFAULT 'SMILES',
                    label_column TEXT NOT NULL DEFAULT 'Label',
                    metric TEXT,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    train_size INTEGER NOT NULL DEFAULT 0,
                    valid_size INTEGER NOT NULL DEFAULT 0,
                    test_size INTEGER NOT NULL DEFAULT 0,
                    n_valid INTEGER NOT NULL DEFAULT 0,
                    n_invalid INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    is_deleted INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    id TEXT PRIMARY KEY,
                    actor_user_id TEXT,
                    action TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT,
                    target_user_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    client_ip TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(actor_user_id) REFERENCES users(id) ON DELETE SET NULL,
                    FOREIGN KEY(target_user_id) REFERENCES users(id) ON DELETE SET NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_user_created ON jobs(user_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_conversations_user_updated ON conversations(user_id, updated_at);
                CREATE INDEX IF NOT EXISTS idx_attachments_user_created ON attachments(user_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_attachments_conversation ON attachments(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_results_user_job ON stored_results(user_id, job_id);
                CREATE INDEX IF NOT EXISTS idx_user_models_user_created ON user_models(user_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_events(created_at);
                CREATE INDEX IF NOT EXISTS idx_audit_actor ON audit_events(actor_user_id, created_at);

                """
            )
            _ensure_columns(
                conn,
                "messages",
                {
                    "client_message_id": "TEXT",
                    "metadata_json": "TEXT NOT NULL DEFAULT '{}'",
                },
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_client_id
                ON messages(conversation_id, role, client_message_id)
                WHERE client_message_id IS NOT NULL
                """
            )
            _ensure_columns(
                conn,
                "jobs",
                {
                    "queue_name": "TEXT NOT NULL DEFAULT 'default'",
                    "priority": "INTEGER NOT NULL DEFAULT 0",
                    "max_retries": "INTEGER NOT NULL DEFAULT 0",
                    "retry_count": "INTEGER NOT NULL DEFAULT 0",
                    "cancel_requested": "INTEGER NOT NULL DEFAULT 0",
                    "started_at": "TEXT",
                    "finished_at": "TEXT",
                    "worker_id": "TEXT",
                    "queued_at": "TEXT",
                    "heartbeat_at": "TEXT",
                    "timeout_seconds": "INTEGER NOT NULL DEFAULT 3600",
                    "attempt": "INTEGER NOT NULL DEFAULT 0",
                    "backend_job_id": "TEXT",
                    "task_name": "TEXT",
                    "task_payload_json": "TEXT NOT NULL DEFAULT '{}'",

                },
            )
            _ensure_columns(
                conn,
                "user_models",
                {
                    "description": "TEXT NOT NULL DEFAULT ''",
                    "manifest_json": "TEXT NOT NULL DEFAULT '{}'",
                    "size_bytes": "INTEGER NOT NULL DEFAULT 0",
                    "version": "INTEGER NOT NULL DEFAULT 1",
                    "deleted_at": "TEXT",
                },
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_queue_status ON jobs(queue_name, status, priority, created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_backend ON jobs(backend_job_id)")

            _apply_migrations(conn)

            conn.commit()
            _INITIALIZED = True
        finally:
            conn.close()
            _secure_database_files(db_path)


def _ensure_columns(conn: sqlite3.Connection, table_name: str, columns: Dict[str, str]) -> None:
    existing = {
        row[1]
        for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    for column_name, column_sql in columns.items():
        if column_name not in existing:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_sql}")


def _apply_migrations(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            checksum TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )
    for version, name, sql in _MIGRATIONS:
        checksum = hashlib.sha256(sql.encode("utf-8")).hexdigest()
        row = conn.execute(
            "SELECT checksum FROM schema_migrations WHERE version = ?",
            (version,),
        ).fetchone()
        if row:
            if row[0] != checksum:
                raise RuntimeError("Database migration checksum mismatch for version %s" % version)
            continue
        conn.executescript(sql)
        conn.execute(
            "INSERT INTO schema_migrations (version, name, checksum, applied_at) VALUES (?, ?, ?, ?)",
            (version, name, checksum, now_iso()),
        )


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def json_loads(value: Optional[str], default: Any = None) -> Any:
    if value is None:
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def create_uuid() -> str:
    return str(uuid.uuid4())


def row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return dict(row)

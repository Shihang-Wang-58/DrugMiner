"""Authentication helpers and FastAPI dependencies."""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from contextvars import ContextVar

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ouroboros_agent.core.auth_storage import (
    create_uuid,
    get_connection,
    json_loads,
    now_iso,
    row_to_dict,
)


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
TOKEN_SCHEME = HTTPBearer(auto_error=False)
CURRENT_USER_ID: ContextVar[Optional[str]] = ContextVar("drugminer_current_user_id", default=None)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_email(email: str) -> str:
    return email.strip().lower()


def validate_email(email: str) -> bool:
    return bool(EMAIL_RE.match(normalize_email(email)))


def hash_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    iterations = int(os.getenv("DRUGMINER_PBKDF2_ITERATIONS", "260000"))
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations)
    return f"pbkdf2_sha256${iterations}${salt}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, iterations_s, salt, digest = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iterations_s)
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations)
        return hmac.compare_digest(candidate.hex(), digest)
    except Exception:
        return False


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def _jwt_secret() -> bytes:
    return os.getenv("DRUGMINER_JWT_SECRET", "dev-change-me-drugminer").encode("utf-8")


def assert_secure_auth_config() -> None:
    """Fail fast when public deployments still use development auth settings."""
    secret = os.getenv("DRUGMINER_JWT_SECRET", "")
    public_mode = os.getenv("DRUGMINER_PUBLIC_DEPLOYMENT", "false").lower() == "true"
    if public_mode and (not secret or secret == "dev-change-me-drugminer" or len(secret) < 32):
        raise RuntimeError(
            "DRUGMINER_PUBLIC_DEPLOYMENT=true requires DRUGMINER_JWT_SECRET "
            "to be set to a non-default secret with at least 32 characters."
        )


def create_access_token(user: Dict[str, Any], expires_hours: Optional[int] = None) -> str:
    expires_hours = expires_hours or int(os.getenv("DRUGMINER_JWT_EXPIRE_HOURS", "24"))
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user["id"],
        "email": user["email"],
        "role": user.get("role", "user"),
        "exp": int((_utc_now() + timedelta(hours=expires_hours)).timestamp()),
        "iat": int(_utc_now().timestamp()),
    }
    signing_input = ".".join([
        _b64encode(json.dumps(header, separators=(",", ":")).encode("utf-8")),
        _b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")),
    ])
    signature = hmac.new(_jwt_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64encode(signature)}"


def decode_access_token(token: str) -> Dict[str, Any]:
    try:
        header_b64, payload_b64, signature_b64 = token.split(".", 2)
        signing_input = f"{header_b64}.{payload_b64}"
        expected = hmac.new(_jwt_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
        if not hmac.compare_digest(_b64encode(expected), signature_b64):
            raise ValueError("Invalid token signature")
        payload = json.loads(_b64decode(payload_b64))
        if int(payload.get("exp", 0)) < int(_utc_now().timestamp()):
            raise ValueError("Token expired")
        return payload
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        ) from exc


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (normalize_email(email),)).fetchone()
        return row_to_dict(row) if row else None


def get_user_by_id(user_id: str) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return row_to_dict(row) if row else None


def create_user(email: str, password: str, name: Optional[str] = None) -> Dict[str, Any]:
    email = normalize_email(email)
    if not validate_email(email):
        raise ValueError("Invalid email address")
    user_id = create_uuid()
    now = now_iso()
    role = "admin" if email in _configured_admin_emails() else "user"
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO users (id, email, name, password_hash, role, is_verified, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (user_id, email, name, hash_password(password), role, now, now),
        )
    user = get_user_by_id(user_id)
    assert user is not None
    return user


def _configured_admin_emails() -> set:
    raw = os.getenv("DRUGMINER_ADMIN_EMAILS", "")
    return {normalize_email(item) for item in raw.split(",") if item.strip()}


def create_verification_token(user_id: str, expires_hours: int = 24) -> str:
    token = secrets.token_urlsafe(32)
    expires_at = (_utc_now() + timedelta(hours=expires_hours)).isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO email_verification_tokens (token, user_id, expires_at, used_at, created_at)
            VALUES (?, ?, ?, NULL, ?)
            """,
            (token, user_id, expires_at, now_iso()),
        )
    return token


def verify_email_token(token: str) -> Dict[str, Any]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM email_verification_tokens WHERE token = ?",
            (token,),
        ).fetchone()
        if not row:
            raise ValueError("Verification token not found")
        data = row_to_dict(row)
        if data.get("used_at"):
            raise ValueError("Verification token has already been used")
        expires_at = datetime.fromisoformat(data["expires_at"])
        if expires_at < _utc_now():
            raise ValueError("Verification token has expired")
        now = now_iso()
        conn.execute("UPDATE users SET is_verified = 1, updated_at = ? WHERE id = ?", (now, data["user_id"]))
        conn.execute("UPDATE email_verification_tokens SET used_at = ? WHERE token = ?", (now, token))
    user = get_user_by_id(data["user_id"])
    assert user is not None
    return user


def create_password_reset_token(email: str, expires_hours: int = 2) -> Optional[str]:
    user = get_user_by_email(email)
    if not user:
        return None
    token = secrets.token_urlsafe(32)
    expires_at = (_utc_now() + timedelta(hours=expires_hours)).isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO password_reset_tokens (token, user_id, expires_at, used_at, created_at)
            VALUES (?, ?, ?, NULL, ?)
            """,
            (token, user["id"], expires_at, now_iso()),
        )
    return token


def reset_password_with_token(token: str, new_password: str) -> Dict[str, Any]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM password_reset_tokens WHERE token = ?",
            (token,),
        ).fetchone()
        if not row:
            raise ValueError("Password reset token not found")
        data = row_to_dict(row)
        if data.get("used_at"):
            raise ValueError("Password reset token has already been used")
        expires_at = datetime.fromisoformat(data["expires_at"])
        if expires_at < _utc_now():
            raise ValueError("Password reset token has expired")
        now = now_iso()
        conn.execute(
            "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
            (hash_password(new_password), now, data["user_id"]),
        )
        conn.execute("UPDATE password_reset_tokens SET used_at = ? WHERE token = ?", (now, token))
    user = get_user_by_id(data["user_id"])
    assert user is not None
    return user


def authenticate_user(email: str, password: str) -> Dict[str, Any]:
    user = get_user_by_email(email)
    if not user or not verify_password(password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if not user.get("is_verified") and os.getenv("DRUGMINER_ALLOW_UNVERIFIED_LOGIN", "false").lower() != "true":
        raise HTTPException(status_code=403, detail="Please verify your email before logging in")
    with get_connection() as conn:
        conn.execute("UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?", (now_iso(), now_iso(), user["id"]))
    refreshed = get_user_by_id(user["id"])
    assert refreshed is not None
    return refreshed


def public_user(user: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": user["id"],
        "email": user["email"],
        "name": user.get("name"),
        "role": user.get("role", "user"),
        "is_verified": bool(user.get("is_verified")),
        "created_at": user.get("created_at"),
        "last_login_at": user.get("last_login_at"),
    }


def get_current_user_id() -> Optional[str]:
    return CURRENT_USER_ID.get()


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(TOKEN_SCHEME),
) -> Dict[str, Any]:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    payload = decode_access_token(credentials.credentials)
    user = get_user_by_id(payload["sub"])
    if not user:
        raise HTTPException(status_code=401, detail="User no longer exists")
    CURRENT_USER_ID.set(user["id"])
    return user


async def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(TOKEN_SCHEME),
) -> Optional[Dict[str, Any]]:
    if credentials is None:
        return None
    return await get_current_user(credentials)


def require_admin(user: Dict[str, Any]) -> None:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")


def ensure_owner_or_admin(owner_user_id: Optional[str], user: Dict[str, Any]) -> None:
    if user.get("role") == "admin":
        return
    if owner_user_id and owner_user_id == user["id"]:
        return
    raise HTTPException(status_code=404, detail="Resource not found")


def has_exceeded_quota(user_id: str, task_type: str, limit: int) -> bool:
    today = _utc_now().date().isoformat()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT count FROM quota_usage WHERE user_id = ? AND quota_date = ? AND task_type = ?",
            (user_id, today, task_type),
        ).fetchone()
        return bool(row and row["count"] >= limit)


def increment_quota(user_id: str, task_type: str) -> None:
    today = _utc_now().date().isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO quota_usage (user_id, quota_date, task_type, count)
            VALUES (?, ?, ?, 1)
            ON CONFLICT(user_id, quota_date, task_type)
            DO UPDATE SET count = count + 1
            """,
            (user_id, today, task_type),
        )


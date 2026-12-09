"""Authentication API routes."""

import os
import sqlite3
import ipaddress
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ouroboros_agent.core.auth import (
    authenticate_user,
    create_access_token,
    create_user,
    create_verification_token,
    create_password_reset_token,
    get_current_user,
    get_user_by_email,
    public_user,
    validate_email,
    reset_password_with_token,
    verify_email_token,
)
from ouroboros_agent.core.rate_limit import RateLimitRule, rate_limiter
from ouroboros_agent.core.auth_storage import get_connection


router = APIRouter(prefix="/auth", tags=["Authentication"])


class RegisterRequest(BaseModel):
    email: str = Field(..., description="Email address")
    password: str = Field(..., min_length=8, description="Password")
    name: Optional[str] = Field(None, description="Display name")


class LoginRequest(BaseModel):
    email: str
    password: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    token: str
    new_password: str = Field(..., min_length=8)


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict


class RegisterResponse(BaseModel):
    message: str
    email_sent: bool




def _client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    real_ip = request.headers.get("X-Real-IP")
    if real_ip:
        return real_ip.strip()
    return request.client.host if request.client else "unknown"


def _apply_auth_rate_limits(action: str, email: str, request: Request) -> None:
    limits = {
        "login": (RateLimitRule(8, 15 * 60), RateLimitRule(20, 15 * 60)),
        "register": (RateLimitRule(4, 60 * 60), RateLimitRule(20, 60 * 60)),
        "forgot_password": (RateLimitRule(3, 60 * 60), RateLimitRule(12, 60 * 60)),
    }
    email_rule, ip_rule = limits[action]
    ip = _client_ip(request)
    rate_limiter.check(f"auth:{action}:email", email, email_rule)
    rate_limiter.check(f"auth:{action}:ip", ip, ip_rule)

def _frontend_base_url(request: Optional[Request] = None) -> str:
    configured = os.getenv("FRONTEND_BASE_URL")
    if configured:
        return configured.rstrip("/")
    if request is not None:
        origin = request.headers.get("origin")
        if origin:
            return origin.rstrip("/")
        referer = request.headers.get("referer")
        if referer:
            from urllib.parse import urlsplit
            parsed = urlsplit(referer)
            if parsed.scheme and parsed.netloc:
                return f"{parsed.scheme}://{parsed.netloc}"
        return str(request.base_url).rstrip("/").removesuffix("/api")
    return "http://localhost:5173"


def _send_verification_email(email: str, token: str, request: Optional[Request] = None) -> bool:
    from ouroboros_agent.core.email_service import email_service

    if not email_service.is_configured():
        return False

    verify_url = f"{_frontend_base_url(request)}/verify-email?token={token}"
    subject = "Verify your DrugMiner account"
    body_text = f"Please verify your DrugMiner account by opening this link: {verify_url}"
    body_html = f"""
    <div style="font-family: Arial, sans-serif; max-width: 640px; margin: 0 auto;">
      <h2>Verify your DrugMiner account</h2>
      <p>Click the button below to activate your account.</p>
      <p>
        <a href="{verify_url}" style="display:inline-block;padding:12px 18px;background:#2563eb;color:#fff;text-decoration:none;border-radius:6px;">
          Verify email
        </a>
      </p>
      <p style="color:#6b7280;font-size:13px;">This link expires in 24 hours.</p>
    </div>
    """
    return email_service.send_email(email, subject, body_html, body_text)


def _send_password_reset_email(email: str, token: str, request: Optional[Request] = None) -> bool:
    from ouroboros_agent.core.email_service import email_service

    if not email_service.is_configured():
        return False

    reset_url = f"{_frontend_base_url(request)}/reset-password?token={token}"
    subject = "Reset your DrugMiner password"
    body_text = f"Reset your DrugMiner password by opening this link: {reset_url}"
    body_html = f"""
    <div style="font-family: Arial, sans-serif; max-width: 640px; margin: 0 auto;">
      <h2>Reset your DrugMiner password</h2>
      <p>Click the button below to set a new password.</p>
      <p>
        <a href="{reset_url}" style="display:inline-block;padding:12px 18px;background:#2563eb;color:#fff;text-decoration:none;border-radius:6px;">
          Reset password
        </a>
      </p>
      <p style="color:#6b7280;font-size:13px;">This link expires in 2 hours. Ignore this email if you did not request it.</p>
    </div>
    """
    return email_service.send_email(email, subject, body_html, body_text)


def _email_is_configured() -> bool:
    from ouroboros_agent.core.email_service import email_service

    return email_service.is_configured()


def _local_registration_enabled(request: Request) -> bool:
    """Allow mail-free setup only for explicitly local loopback deployments."""
    if os.getenv("DRUGMINER_LOCAL_REGISTRATION", "false").lower() != "true":
        return False
    if os.getenv("DRUGMINER_PUBLIC_DEPLOYMENT", "false").lower() == "true":
        return False
    try:
        peer_is_local = bool(request.client and ipaddress.ip_address(request.client.host).is_loopback)
        host = request.url.hostname or ""
        host_is_local = host.lower() == "localhost" or ipaddress.ip_address(host).is_loopback
        return peer_is_local and host_is_local
    except ValueError:
        return False


@router.post("/register", response_model=RegisterResponse)
async def register(request: RegisterRequest, http_request: Request):
    email = request.email.strip().lower()
    _apply_auth_rate_limits("register", email, http_request)
    if not validate_email(email):
        raise HTTPException(status_code=400, detail="Invalid email address")

    if get_user_by_email(email):
        raise HTTPException(status_code=409, detail="Email is already registered")

    local_registration = _local_registration_enabled(http_request)
    require_email = not local_registration and os.getenv("DRUGMINER_REQUIRE_EMAIL_SMTP", "true").lower() == "true"
    if require_email and not _email_is_configured():
        raise HTTPException(
            status_code=503,
            detail="Email service is not configured; cannot send verification email.",
        )

    try:
        user = create_user(email=email, password=request.password, name=request.name)
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Email is already registered")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if local_registration:
        with get_connection() as conn:
            conn.execute("UPDATE users SET is_verified=1 WHERE id=?", (user["id"],))
        return RegisterResponse(message="Account created. You can now sign in.", email_sent=False)

    token = create_verification_token(user["id"])
    email_sent = _send_verification_email(email, token, http_request)
    if not email_sent and require_email:
        raise HTTPException(
            status_code=503,
            detail="Email service is not configured; cannot send verification email.",
        )

    return RegisterResponse(
        message="Registration successful. Please verify your email before logging in.",
        email_sent=email_sent,
    )


@router.post("/login", response_model=AuthResponse)
async def login(request: LoginRequest, http_request: Request):
    _apply_auth_rate_limits("login", request.email.strip().lower(), http_request)
    user = authenticate_user(request.email, request.password)
    return AuthResponse(access_token=create_access_token(user), user=public_user(user))


@router.post("/forgot-password")
async def forgot_password(request: ForgotPasswordRequest, http_request: Request):
    email = request.email.strip().lower()
    _apply_auth_rate_limits("forgot_password", email, http_request)
    if not validate_email(email):
        raise HTTPException(status_code=400, detail="Invalid email address")

    token = create_password_reset_token(email)
    if token:
        _send_password_reset_email(email, token, http_request)

    return {"message": "If this email is registered, a password reset link has been sent."}


@router.post("/reset-password")
async def reset_password(request: ResetPasswordRequest):
    try:
        user = reset_password_with_token(request.token, request.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"message": "Password reset successfully", "user": public_user(user)}


@router.get("/verify-email")
async def verify_email(token: str):
    try:
        user = verify_email_token(token)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"message": "Email verified successfully", "user": public_user(user)}


@router.get("/me")
async def me(user: dict = Depends(get_current_user)):
    return public_user(user)


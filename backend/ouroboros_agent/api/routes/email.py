"""
Email API routes for sending notifications.
"""

import os
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Optional
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr, Field
import logging

logger = logging.getLogger(__name__)

# Load .env file directly to ensure it's available
def _load_env_file():
    """Load .env file from various locations."""
    try:
        from dotenv import load_dotenv
        current_file = Path(__file__).resolve()
        env_paths = [
            Path(os.environ["DRUGMINER_ENV_FILE"]) if os.getenv("DRUGMINER_ENV_FILE") else current_file.parents[4] / "config" / ".env",
            current_file.parent.parent.parent.parent / ".env",  # OB_Agent/.env
            current_file.parent.parent.parent / ".env",  # Ouroboros/.env
            Path.cwd() / ".env",
        ]
        for env_path in env_paths:
            if env_path.exists():
                load_dotenv(env_path, override=False)
                if os.getenv("DRUGMINER_QUIET_ENV_LOG", "true").lower() != "true":
                    logger.info(f"📧 Loaded .env from: {env_path}")
                # Verify it was loaded
                mail_user = os.getenv("MAIL_USERNAME", "")
                if mail_user:
                    logger.info("📧 MAIL_USERNAME configured")
                    return
                else:
                    logger.warning(f"⚠️ .env loaded but MAIL_USERNAME not found in it")
    except ImportError:
        logger.warning("python-dotenv not installed")
    except Exception as e:
        logger.error(f"Error loading .env: {e}")

_load_env_file()

router = APIRouter(prefix="/email", tags=["Email"])


class EmailRequest(BaseModel):
    """Request model for sending email."""
    email: EmailStr = Field(..., description="Recipient email address")
    subject: str = Field(..., description="Email subject")
    content: str = Field(..., description="Email content (HTML supported)")


class EmailResponse(BaseModel):
    """Response model for email send operation."""
    success: bool
    message: str


# SMTP configurations for different providers
SMTP_PROVIDERS = {
    "126": {"server": "smtp.126.com", "port": 465, "use_ssl": True},
    "163": {"server": "smtp.163.com", "port": 465, "use_ssl": True},
    "qq": {"server": "smtp.qq.com", "port": 465, "use_ssl": True},
    "gmail": {"server": "smtp.gmail.com", "port": 587, "use_ssl": False},
    "outlook": {"server": "smtp.office365.com", "port": 587, "use_ssl": False},
    "hotmail": {"server": "smtp.office365.com", "port": 587, "use_ssl": False},
}


def get_smtp_config():
    """Get SMTP configuration from environment variables or use defaults."""
    # Check for explicit configuration
    server = os.getenv("MAIL_SERVER", os.getenv("SMTP_SERVER", ""))
    
    # If no server specified, try to detect from sender email
    sender = os.getenv("MAIL_FROM", os.getenv("SENDER_EMAIL", ""))
    username = os.getenv("MAIL_USERNAME", os.getenv("SMTP_USERNAME", ""))
    
    # Auto-detect provider from email address
    email_for_detection = sender or username
    provider_config = None
    
    if not server and email_for_detection:
        if "@126.com" in email_for_detection:
            provider_config = SMTP_PROVIDERS["126"]
        elif "@163.com" in email_for_detection:
            provider_config = SMTP_PROVIDERS["163"]
        elif "@qq.com" in email_for_detection:
            provider_config = SMTP_PROVIDERS["qq"]
        elif "@gmail.com" in email_for_detection:
            provider_config = SMTP_PROVIDERS["gmail"]
        elif "@outlook.com" in email_for_detection or "@hotmail.com" in email_for_detection:
            provider_config = SMTP_PROVIDERS["hotmail"]
    
    if provider_config:
        return {
            "server": provider_config["server"],
            "port": provider_config["port"],
            "username": username,
            "password": os.getenv("MAIL_PASSWORD", os.getenv("SMTP_PASSWORD", "")),
            "sender": sender or username,
            "use_ssl": provider_config["use_ssl"]
        }
    
    # Fall back to explicit configuration
    return {
        "server": server or "smtp.office365.com",
        "port": int(os.getenv("MAIL_PORT", os.getenv("SMTP_PORT", "587"))),
        "username": username,
        "password": os.getenv("MAIL_PASSWORD", os.getenv("SMTP_PASSWORD", "")),
        "sender": sender or username,
        "use_ssl": os.getenv("MAIL_USE_SSL", "false").lower() == "true"
    }


@router.post(
    "/send",
    response_model=EmailResponse,
    summary="Send Email",
    description="Send an email notification to the specified address."
)
async def send_email(request: EmailRequest):
    """
    Send an email notification.
    
    Requires SMTP configuration via environment variables:
    - MAIL_SERVER / SMTP_SERVER: SMTP server address
    - MAIL_PORT / SMTP_PORT: SMTP port (default 465 for SSL)
    - MAIL_USERNAME / SMTP_USERNAME: SMTP username
    - MAIL_PASSWORD / SMTP_PASSWORD: SMTP password (App Password for Hotmail/Outlook)
    - MAIL_FROM / SENDER_EMAIL: Sender email address
    - MAIL_USE_SSL: Use SSL (default true for port 465)
    
    **Important for Hotmail/Outlook:**
    You need to use an App Password, not your regular password.
    Go to: https://account.live.com/proofs/AppPassword
    """
    config = get_smtp_config()
    
    # Log configuration for debugging (without password)
    logger.info(f"Email config: server={config['server']}, port={config['port']}, "
                f"username_configured={bool(config['username'])}, sender_configured={bool(config['sender'])}, use_ssl={config['use_ssl']}")
    
    # Check if configured
    if not config["username"] or not config["password"]:
        logger.warning("Email not configured - SMTP credentials missing")
        raise HTTPException(
            status_code=503,
            detail="Email service not configured. Please set MAIL_USERNAME and MAIL_PASSWORD environment variables."
        )
    
    # Validate password format for Hotmail/Outlook
    if ("hotmail" in config["username"] or "outlook" in config["username"]):
        # App passwords are usually 16 characters without dashes
        password = config["password"].replace("-", "").replace(" ", "")
        if len(password) != 16:
            logger.warning(f"Hotmail/Outlook password length: {len(password)} (expected 16 for App Password)")
            logger.warning("For Hotmail/Outlook, you need an App Password. "
                          "Go to: https://account.live.com/proofs/AppPassword")
    
    try:
        # Create message
        message = MIMEMultipart("alternative")
        message["Subject"] = request.subject
        message["From"] = config["sender"] or config["username"]
        message["To"] = request.email
        
        # Add HTML content
        html_part = MIMEText(request.content, "html", "utf-8")
        message.attach(html_part)
        
        # Send email
        port = config["port"]
        
        if port == 465 or config["use_ssl"]:
            # Use SSL directly (port 465)
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(config["server"], port, context=context) as server:
                server.login(config["username"], config["password"])
                server.sendmail(
                    config["sender"] or config["username"],
                    request.email,
                    message.as_string()
                )
        else:
            # Use STARTTLS (port 587)
            context = ssl.create_default_context()
            with smtplib.SMTP(config["server"], port) as server:
                server.starttls(context=context)
                server.login(config["username"], config["password"])
                server.sendmail(
                    config["sender"] or config["username"],
                    request.email,
                    message.as_string()
                )
        
        logger.info(f"Email sent successfully to {request.email}")
        return EmailResponse(success=True, message="Email sent successfully")
        
    except smtplib.SMTPAuthenticationError as e:
        logger.error(f"SMTP authentication failed: {e}")
        error_msg = "SMTP authentication failed. "
        if "hotmail" in config["username"] or "outlook" in config["username"]:
            error_msg += ("For Hotmail/Outlook, you need an App Password (not your regular password). "
                         "Generate one at: https://account.live.com/proofs/AppPassword")
        else:
            error_msg += "Please check your email credentials."
        raise HTTPException(status_code=401, detail=error_msg)
    except smtplib.SMTPException as e:
        logger.error(f"SMTP error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to send email: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Email send error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to send email: {str(e)}"
        )


@router.get(
    "/status",
    summary="Email Service Status",
    description="Check if email service is configured."
)
async def email_status():
    """Check email service configuration status."""
    config = get_smtp_config()
    
    is_configured = bool(config["username"] and config["password"])
    
    return {
        "configured": is_configured,
        "server": config["server"] if is_configured else None,
        "port": config["port"] if is_configured else None,
        "sender": config["sender"] if is_configured else None
    }


def send_email_internal(recipient: str, subject: str, content: str) -> bool:
    """
    Internal function to send email (non-async).
    
    Args:
        recipient: Email address to send to
        subject: Email subject
        content: Email content (plain text or HTML)
    
    Returns:
        True if successful, False otherwise
    """
    config = get_smtp_config()
    
    if not config["username"] or not config["password"]:
        logger.warning("Email not configured - skipping notification")
        return False
    
    try:
        # Create message
        message = MIMEMultipart("alternative")
        message["Subject"] = subject
        message["From"] = config["sender"] or config["username"]
        message["To"] = recipient
        
        # Add content
        html_part = MIMEText(content, "html", "utf-8")
        message.attach(html_part)
        
        # Send email
        port = config["port"]
        
        if port == 465 or config["use_ssl"]:
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(config["server"], port, context=context) as server:
                server.login(config["username"], config["password"])
                server.sendmail(
                    config["sender"] or config["username"],
                    recipient,
                    message.as_string()
                )
        else:
            context = ssl.create_default_context()
            with smtplib.SMTP(config["server"], port) as server:
                server.starttls(context=context)
                server.login(config["username"], config["password"])
                server.sendmail(
                    config["sender"] or config["username"],
                    recipient,
                    message.as_string()
                )
        
        logger.info(f"Email sent successfully to {recipient}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to send email: {e}")
        return False


class JobNotificationRequest(BaseModel):
    """Request model for job notification email."""
    email: EmailStr = Field(..., description="Recipient email address")
    task_type: str = Field(..., description="Type of task (e.g., 'Similarity Search', 'Boltz2 Prediction')")
    task_status: str = Field(default="completed", description="Task status")
    task_details: dict = Field(default={}, description="Task details to include in email")
    results: list = Field(default=[], description="List of result dictionaries for CSV attachment")
    include_csv: bool = Field(default=True, description="Whether to include CSV attachment")


@router.post(
    "/job-notification",
    response_model=EmailResponse,
    summary="Send Job Notification Email",
    description="Send a formatted job notification email with optional CSV attachment."
)
async def send_job_notification_email(request: JobNotificationRequest):
    """
    Send a formatted job completion email with professional HTML template.
    Optionally includes results as CSV attachment.
    """
    try:
        from datetime import datetime
        from ouroboros_agent.core.email_service import email_service
        
        # Generate job ID and timestamps
        job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        current_time = datetime.now().isoformat()
        
        # Check for task_status in task_details (from frontend)
        task_status = request.task_details.get('task_status', request.task_status)
        
        # Map task_status to uppercase format
        status = "COMPLETED" if task_status.lower() == "completed" else "FAILED"
        
        # Check for error in task_details
        error_msg = request.task_details.get('error', None)
        
        # Build summary from task_details (exclude internal fields)
        exclude_keys = {'num_results', 'task_status', 'error'}
        summary_parts = []
        for key, value in request.task_details.items():
            if key not in exclude_keys:
                # Format key nicely
                formatted_key = key.replace('_', ' ').title()
                summary_parts.append(f"{formatted_key}: {value}")
        summary = "\n".join(summary_parts)
        if 'num_results' in request.task_details:
            summary += f"\n\nTotal Results: {request.task_details['num_results']}"
        
        # Prepare results filename
        results_filename = f"{request.task_type.replace(' ', '_').lower()}_results.csv" if request.include_csv and request.results else None
        
        success = email_service.send_job_notification(
            recipient=request.email,
            job_id=job_id,
            job_type=request.task_type,
            status=status,
            start_time=current_time,
            end_time=current_time,
            error=error_msg,
            results_data=request.results if request.include_csv and request.results else None,
            results_filename=results_filename,
            summary=summary
        )
        
        if success:
            return EmailResponse(success=True, message="Job notification email sent successfully")
        else:
            raise HTTPException(status_code=500, detail="Failed to send email")
    
    except Exception as e:
        logger.error(f"Failed to send job notification email: {e}")
        raise HTTPException(status_code=500, detail=str(e))

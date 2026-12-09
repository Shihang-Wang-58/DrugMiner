"""
Email notification service for long-running tasks.
"""
import smtplib
import ssl
import os
import csv
import io
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone, timedelta
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Beijing timezone (UTC+8)
BEIJING_TZ = timezone(timedelta(hours=8))

def get_beijing_time():
    """Get current time in Beijing timezone."""
    # Get UTC now, then convert to Beijing time
    utc_now = datetime.now(timezone.utc)
    beijing_now = utc_now.astimezone(BEIJING_TZ)
    return beijing_now

def format_time_beijing(dt_str: Optional[str] = None) -> str:
    """Format time in Beijing timezone."""
    if dt_str:
        try:
            dt = datetime.fromisoformat(dt_str)
            # If naive datetime, assume it's local and convert to Beijing
            if dt.tzinfo is None:
                # Assume it's UTC and convert to Beijing
                dt = dt.replace(tzinfo=timezone.utc)
            beijing_dt = dt.astimezone(BEIJING_TZ)
            return beijing_dt.strftime('%Y-%m-%d %H:%M:%S') + ' (UTC+0800)'
        except:
            pass
    return get_beijing_time().strftime('%Y-%m-%d %H:%M:%S') + ' (UTC+0800)'


class EmailService:
    """Service for sending email notifications."""
    
    # SMTP provider configurations
    SMTP_PROVIDERS = {
        "126": {"server": "smtp.126.com", "port": 465, "use_ssl": True},
        "163": {"server": "smtp.163.com", "port": 465, "use_ssl": True},
        "qq": {"server": "smtp.qq.com", "port": 465, "use_ssl": True},
        "gmail": {"server": "smtp.gmail.com", "port": 587, "use_ssl": False},
        "outlook": {"server": "smtp-mail.outlook.com", "port": 587, "use_ssl": False},
        "hotmail": {"server": "smtp-mail.outlook.com", "port": 587, "use_ssl": False},
    }
    
    def __init__(
        self,
        smtp_server: str = None,
        smtp_port: int = None,
        username: str = None,
        password: str = None,
        use_tls: bool = True,
        sender_email: str = None
    ):
        """
        Initialize email service.
        
        Args:
            smtp_server: SMTP server address (defaults to env var SMTP_SERVER)
            smtp_port: SMTP port (defaults to env var SMTP_PORT or 587)
            username: SMTP username (defaults to env var SMTP_USERNAME)
            password: SMTP password (defaults to env var SMTP_PASSWORD)
            use_tls: Whether to use TLS (default True)
            sender_email: Sender email address (defaults to env var SENDER_EMAIL)
        """
        self.username = username or os.getenv('SMTP_USERNAME') or os.getenv('MAIL_USERNAME', '')
        self.password = password or os.getenv('SMTP_PASSWORD') or os.getenv('MAIL_PASSWORD', '')
        self.sender_email = sender_email or os.getenv('SENDER_EMAIL') or os.getenv('MAIL_FROM', self.username)
        
        # Auto-detect SMTP settings from sender email
        detected_config = self._detect_smtp_config(self.sender_email)
        
        self.smtp_server = smtp_server or os.getenv('SMTP_SERVER') or os.getenv('MAIL_SERVER') or detected_config.get('server', 'smtp.126.com')
        self.smtp_port = smtp_port or int(os.getenv('SMTP_PORT') or os.getenv('MAIL_PORT') or detected_config.get('port', 465))
        self.use_ssl = detected_config.get('use_ssl', True)  # 126/163/QQ use SSL
        self.use_tls = not self.use_ssl  # TLS is for non-SSL connections
        
        logger.info(f"EmailService initialized: server={self.smtp_server}, port={self.smtp_port}, use_ssl={self.use_ssl}, sender_configured={bool(self.sender_email)}")
    
    def _detect_smtp_config(self, email: str) -> dict:
        """Detect SMTP configuration from email address."""
        if not email:
            return {"server": "smtp.126.com", "port": 465, "use_ssl": True}
        
        email_lower = email.lower()
        if "@126.com" in email_lower:
            return self.SMTP_PROVIDERS["126"]
        elif "@163.com" in email_lower:
            return self.SMTP_PROVIDERS["163"]
        elif "@qq.com" in email_lower:
            return self.SMTP_PROVIDERS["qq"]
        elif "@gmail.com" in email_lower:
            return self.SMTP_PROVIDERS["gmail"]
        elif "@outlook.com" in email_lower or "@hotmail.com" in email_lower:
            return self.SMTP_PROVIDERS["outlook"]
        else:
            # Default to 126 (our configured sender)
            return {"server": "smtp.126.com", "port": 465, "use_ssl": True}
        
    def is_configured(self) -> bool:
        """Check if email service is properly configured."""
        return bool(self.smtp_server and self.username and self.password)
    
    def send_email(
        self,
        recipient: str,
        subject: str,
        body_html: str,
        body_text: Optional[str] = None,
        attachments: Optional[List[Dict[str, Any]]] = None
    ) -> bool:
        """
        Send an email.
        
        Args:
            recipient: Recipient email address
            subject: Email subject
            body_html: HTML body content
            body_text: Plain text body (optional)
            attachments: List of attachment dicts with 'filename' and 'content' keys
            
        Returns:
            bool: True if email sent successfully
        """
        if not self.is_configured():
            logger.warning("Email service not configured. Skipping email send.")
            return False
            
        try:
            message = MIMEMultipart('alternative')
            message['Subject'] = subject
            message['From'] = self.sender_email
            message['To'] = recipient
            
            # Add text part
            if body_text:
                text_part = MIMEText(body_text, 'plain')
                message.attach(text_part)
            
            # Add HTML part
            html_part = MIMEText(body_html, 'html')
            message.attach(html_part)
            
            # Add attachments
            if attachments:
                for attachment in attachments:
                    part = MIMEBase('application', 'octet-stream')
                    part.set_payload(attachment['content'].encode('utf-8') if isinstance(attachment['content'], str) else attachment['content'])
                    encoders.encode_base64(part)
                    part.add_header(
                        'Content-Disposition',
                        f'attachment; filename= {attachment["filename"]}'
                    )
                    message.attach(part)
            
            # Send email - use SSL or TLS based on configuration
            context = ssl.create_default_context()
            
            if self.use_ssl:
                # Use SMTP_SSL for direct SSL connection (port 465)
                with smtplib.SMTP_SSL(self.smtp_server, self.smtp_port, context=context) as server:
                    server.login(self.username, self.password)
                    server.sendmail(self.sender_email, recipient, message.as_string())
            else:
                # Use STARTTLS for TLS upgrade (port 587)
                with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                    if self.use_tls:
                        server.starttls(context=context)
                    server.login(self.username, self.password)
                    server.sendmail(self.sender_email, recipient, message.as_string())
                
            logger.info(f"Email sent successfully to {recipient}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send email to {recipient}: {e}")
            return False
    
    def send_affinity_results(
        self,
        recipient: str,
        results: Dict[str, Any],
        protein_name: Optional[str] = None
    ) -> bool:
        """
        Send affinity prediction results via email.
        
        Args:
            recipient: Recipient email address
            results: Affinity prediction results
            protein_name: Optional protein name for context
            
        Returns:
            bool: True if email sent successfully
        """
        subject = "Ouroboros Agent - Affinity Prediction Results"
        
        # Build results table
        rows_html = ""
        rows_text = ""
        
        for item in results.get('results', [])[:50]:  # Limit to top 50
            strength = self._get_strength_label(item.get('affinity_pred_value'))
            affinity_val = item.get('affinity_pred_value')
            prob_val = item.get('affinity_probability_binary')
            affinity_str = f"{affinity_val:.2f}" if affinity_val is not None else 'N/A'
            prob_str = f"{prob_val:.3f}" if prob_val is not None else 'N/A'
            smiles_display = item.get('smiles', 'N/A')[:50] + ('...' if len(item.get('smiles', '')) > 50 else '')
            
            rows_html += f"""
            <tr>
                <td style="padding: 8px; border: 1px solid #ddd;">{item.get('rank', 'N/A')}</td>
                <td style="padding: 8px; border: 1px solid #ddd; font-family: monospace; font-size: 12px;">{smiles_display}</td>
                <td style="padding: 8px; border: 1px solid #ddd;">{affinity_str}</td>
                <td style="padding: 8px; border: 1px solid #ddd;">{prob_str}</td>
                <td style="padding: 8px; border: 1px solid #ddd;">{strength}</td>
            </tr>
            """
            rows_text += f"{item.get('rank', 'N/A')}\t{item.get('smiles', 'N/A')}\t{item.get('affinity_pred_value', 'N/A')}\t{item.get('affinity_probability_binary', 'N/A')}\t{strength}\n"
        
        body_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 800px; margin: 0 auto; padding: 20px; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 8px 8px 0 0; }}
                .content {{ background: #f9fafb; padding: 20px; border: 1px solid #e5e7eb; }}
                .summary {{ background: white; padding: 15px; border-radius: 8px; margin-bottom: 20px; }}
                table {{ width: 100%; border-collapse: collapse; background: white; }}
                th {{ background: #f3f4f6; padding: 12px 8px; text-align: left; border: 1px solid #ddd; }}
                .footer {{ text-align: center; padding: 20px; color: #6b7280; font-size: 12px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1 style="margin: 0;">🧬 Affinity Prediction Results</h1>
                    <p style="margin: 10px 0 0 0; opacity: 0.9;">Powered by Boltz2 Deep Learning Model</p>
                </div>
                <div class="content">
                    <div class="summary">
                        <h3 style="margin-top: 0;">Summary</h3>
                        <p><strong>Total Ligands:</strong> {results.get('total_ligands', 0)}</p>
                        <p><strong>Successfully Processed:</strong> {results.get('successful', 0)}</p>
                        {f'<p><strong>Target Protein:</strong> {protein_name}</p>' if protein_name else ''}
                    </div>
                    
                    <h3>Top Results (ranked by binding affinity)</h3>
                    <table>
                        <thead>
                            <tr>
                                <th>Rank</th>
                                <th>SMILES</th>
                                <th>log₁₀(IC50) μM</th>
                                <th>Binder Probability</th>
                                <th>Strength</th>
                            </tr>
                        </thead>
                        <tbody>
                            {rows_html}
                        </tbody>
                    </table>
                    
                    <p style="margin-top: 20px; font-size: 12px; color: #6b7280;">
                        Note: Lower log₁₀(IC50) values indicate stronger binding. 
                        Values &lt; -2 are considered very strong binders.
                    </p>
                </div>
                <div class="footer">
                    <p>This email was sent by Ouroboros Agent</p>
                    <p>DrugMiner</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        body_text = f"""
Affinity Prediction Results
===========================

Summary:
- Total Ligands: {results.get('total_ligands', 0)}
- Successfully Processed: {results.get('successful', 0)}
{f'- Target Protein: {protein_name}' if protein_name else ''}

Results (Rank\tSMILES\tlog10(IC50)\tBinder Prob\tStrength):
{rows_text}

Note: Lower log₁₀(IC50) values indicate stronger binding.

---
DrugMiner
        """
        
        # Create TSV attachment
        tsv_content = "Rank\tSMILES\tlog10(IC50)\tBinder_Probability\tStrength\n"
        for item in results.get('results', []):
            strength = self._get_strength_label(item.get('affinity_pred_value'))
            tsv_content += f"{item.get('rank', '')}\t{item.get('smiles', '')}\t{item.get('affinity_pred_value', '')}\t{item.get('affinity_probability_binary', '')}\t{strength}\n"
        
        attachments = [
            {'filename': 'affinity_results.tsv', 'content': tsv_content}
        ]
        
        return self.send_email(recipient, subject, body_html, body_text, attachments)
    
    def _get_strength_label(self, value) -> str:
        """Get strength label from affinity value."""
        if value is None:
            return 'N/A'
        if value < -2:
            return 'Very Strong'
        if value < 0:
            return 'Strong'
        if value < 2:
            return 'Moderate'
        return 'Weak'
    
    def send_job_notification(
        self,
        recipient: str,
        job_id: str,
        job_type: str,
        status: str,
        start_time: str,
        end_time: str,
        error: Optional[str] = None,
        results_data: Optional[List[Dict]] = None,
        results_filename: Optional[str] = None,
        summary: Optional[str] = None
    ) -> bool:
        """
        Send a standardized job notification email.
        
        Args:
            recipient: Email recipient
            job_id: Job ID
            job_type: Type of job (e.g., "Similarity Search", "Property Prediction")
            status: Job status (COMPLETED, FAILED)
            start_time: Job start time
            end_time: Job end time
            error: Error message if failed
            results_data: List of dicts for CSV attachment
            results_filename: Filename for CSV attachment
            summary: Optional summary text
        
        Returns:
            bool: True if sent successfully
        """
        # Calculate expiry time (2 days from now)
        expiry_time = get_beijing_time() + timedelta(days=2)
        expiry_str = expiry_time.strftime('%Y-%m-%d %H:%M:%S') + ' (UTC+0800)'
        
        status_emoji = "✅" if status == "COMPLETED" else "❌"
        status_color = "#10b981" if status == "COMPLETED" else "#ef4444"
        
        # Build HTML email
        body_html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; color: #333; background: #f5f5f5; margin: 0; padding: 20px; }}
        .container {{ max-width: 600px; margin: 0 auto; background: white; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; }}
        .header h1 {{ margin: 0; font-size: 24px; }}
        .content {{ padding: 30px; }}
        .status-badge {{ display: inline-block; padding: 8px 16px; border-radius: 20px; color: white; font-weight: bold; background: {status_color}; }}
        .details {{ background: #f8f9fa; border-radius: 8px; padding: 20px; margin: 20px 0; }}
        .details-row {{ display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #e9ecef; }}
        .details-row:last-child {{ border-bottom: none; }}
        .details-label {{ color: #6c757d; font-weight: 500; }}
        .details-value {{ color: #212529; font-weight: 600; }}
        .error-box {{ background: #fee2e2; border-left: 4px solid #ef4444; padding: 15px; margin: 20px 0; border-radius: 4px; }}
        .footer {{ background: #f8f9fa; padding: 20px; text-align: center; color: #6c757d; font-size: 12px; }}
        .footer a {{ color: #667eea; text-decoration: none; }}
        .summary {{ background: #ecfdf5; border-left: 4px solid #10b981; padding: 15px; margin: 20px 0; border-radius: 4px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧬 DrugMiner</h1>
            <p style="margin: 10px 0 0 0; opacity: 0.9;">Job Notification</p>
        </div>
        <div class="content">
            <p>Dear user,</p>
            <p>Your DrugMiner job is <span class="status-badge">{status}</span></p>
            
            <div class="details">
                <div class="details-row">
                    <span class="details-label">Job ID:</span>
                    <span class="details-value">{job_id}</span>
                </div>
                <div class="details-row">
                    <span class="details-label">Job Type:</span>
                    <span class="details-value">{job_type}</span>
                </div>
                <div class="details-row">
                    <span class="details-label">Start Time:</span>
                    <span class="details-value">{format_time_beijing(start_time)}</span>
                </div>
                <div class="details-row">
                    <span class="details-label">End Time:</span>
                    <span class="details-value">{format_time_beijing(end_time)}</span>
                </div>
                <div class="details-row">
                    <span class="details-label">Expiry Time:</span>
                    <span class="details-value">{expiry_str}</span>
                </div>
                <div class="details-row">
                    <span class="details-label">Error:</span>
                    <span class="details-value">{error if error else 'None'}</span>
                </div>
            </div>
            
            {'<div class="error-box"><strong>Error Details:</strong><br>' + error + '</div>' if error else ''}
            {'<div class="summary"><strong>Summary:</strong><br>' + summary + '</div>' if summary else ''}
            
            <p>Please visit the DrugMiner web server to check the job status and download results.</p>
            

        </div>
        <div class="footer">
            <p><strong>Best regards,</strong><br>DrugMiner Team</p>
            <p style="color: #adb5bd; font-size: 11px; margin-top: 10px;">
                This is an automated notification. Please do not reply to this email.
            </p>
        </div>
    </div>
</body>
</html>
        """
        
        # Plain text version
        body_text = f"""
Dear user,

Your DrugMiner job is {status}.

Job details:
- Job ID: {job_id}
- Job Type: {job_type}
- Start Time: {format_time_beijing(start_time)}
- End Time: {format_time_beijing(end_time)}
- Expiry Time: {expiry_str}
- Error: {error if error else 'None'}

{('Summary: ' + summary) if summary else ''}

Please visit the DrugMiner web server to check the job status.


Best,
DrugMiner Team
        """
        
        # Create CSV attachment if results data provided
        attachments = []
        if results_data and results_filename:
            try:
                output = io.StringIO()
                if results_data:
                    fieldnames = list(results_data[0].keys())
                    writer = csv.DictWriter(output, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(results_data)
                csv_content = output.getvalue()
                attachments.append({'filename': results_filename, 'content': csv_content})
            except Exception as e:
                logger.warning(f"Failed to create CSV attachment: {e}")
        
        subject = f"DrugMiner Job {status} - {job_type} ({job_id})"
        return self.send_email(recipient, subject, body_html, body_text, attachments)


# Global email service instance
email_service = EmailService()


def send_notification_email(
    recipient: str,
    subject: str,
    body_html: str,
    body_text: Optional[str] = None
) -> bool:
    """Send a notification email."""
    return email_service.send_email(recipient, subject, body_html, body_text)


def send_affinity_results_email(
    recipient: str,
    results: Dict[str, Any],
    protein_name: Optional[str] = None
) -> bool:
    """Send affinity prediction results via email."""
    return email_service.send_affinity_results(recipient, results, protein_name)


def send_job_completion_email(
    recipient: str,
    job_id: str,
    job_type: str,
    status: str,
    start_time: str,
    end_time: str,
    error: Optional[str] = None,
    results_data: Optional[List[Dict]] = None,
    results_filename: Optional[str] = None,
    summary: Optional[str] = None
) -> bool:
    """Send a standardized job completion email."""
    return email_service.send_job_notification(
        recipient=recipient,
        job_id=job_id,
        job_type=job_type,
        status=status,
        start_time=start_time,
        end_time=end_time,
        error=error,
        results_data=results_data,
        results_filename=results_filename,
        summary=summary
    )

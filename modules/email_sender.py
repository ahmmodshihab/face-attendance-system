"""
modules/email_sender.py - Send attendance reports and unknown-face alerts via SMTP.
Uses Gmail (or any SMTP server) with TLS encryption.
"""

import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from datetime import datetime
from pathlib import Path
from config import (
    EMAIL_SENDER, EMAIL_PASSWORD,
    EMAIL_RECEIVER, SMTP_HOST, SMTP_PORT
)
from utils.logger import logger


class EmailSender:
    """Handles all outgoing email notifications for the attendance system."""

    def __init__(self):
        # Validate that credentials are configured
        if not EMAIL_SENDER or not EMAIL_PASSWORD:
            logger.warning("Email credentials not configured. Emails will be disabled.")
        self.is_configured = bool(EMAIL_SENDER and EMAIL_PASSWORD)

    def _build_message(self, subject: str, body: str,
                       attachment_path: str = None) -> MIMEMultipart:
        """
        Construct a MIME email message with optional file attachment.

        Args:
            subject:          Email subject line
            body:             Plain-text email body
            attachment_path:  Path to file to attach (optional)

        Returns:
            Configured MIMEMultipart message object
        """
        msg = MIMEMultipart()
        msg["From"]    = EMAIL_SENDER
        msg["To"]      = EMAIL_RECEIVER
        msg["Subject"] = subject

        # Attach body text
        msg.attach(MIMEText(body, "plain"))

        # Attach file if provided
        if attachment_path:
            path = Path(attachment_path)
            if path.exists():
                with open(path, "rb") as f:
                    part = MIMEBase("application", "octet-stream")
                    part.set_payload(f.read())
                encoders.encode_base64(part)
                part.add_header(
                    "Content-Disposition",
                    f"attachment; filename={path.name}"
                )
                msg.attach(part)
                logger.debug("Attachment added: {}", path.name)
            else:
                logger.warning("Attachment file not found: {}", attachment_path)

        return msg

    def _send(self, msg: MIMEMultipart) -> bool:
        """
        Establish SMTP connection and send the message.

        Returns:
            True if sent successfully, False otherwise.
        """
        if not self.is_configured:
            logger.warning("Email not sent — credentials not configured.")
            return False

        context = ssl.create_default_context()
        try:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
                server.ehlo()
                server.starttls(context=context)   # Upgrade to TLS
                server.login(EMAIL_SENDER, EMAIL_PASSWORD)
                server.sendmail(EMAIL_SENDER, EMAIL_RECEIVER, msg.as_string())
                logger.info("Email sent to: {}", EMAIL_RECEIVER)
                return True
        except smtplib.SMTPAuthenticationError:
            logger.error("SMTP auth failed. Check EMAIL_SENDER and EMAIL_PASSWORD in .env")
            return False
        except Exception as e:
            logger.error("Email send failed: {}", e)
            return False

    def send_daily_report(self, report_path: str) -> bool:
        """
        Email the daily attendance report as an attachment.

        Args:
            report_path: Path to the generated report file (.xlsx or .csv)
        """
        today     = datetime.now().strftime("%Y-%m-%d")
        subject   = f"📊 Attendance Report — {today}"
        body      = (
            f"Hello,\n\n"
            f"Please find attached the attendance report for {today}.\n\n"
            f"This is an automated message from the Face Attendance System.\n"
        )
        msg = self._build_message(subject, body, report_path)
        return self._send(msg)

    def send_unknown_alert(self, snapshot_path: str = None) -> bool:
        """
        Send an alert email when an unrecognized face is detected.

        Args:
            snapshot_path: Path to the captured face image (optional attachment)
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        subject   = f"⚠️ Unknown Face Detected — {timestamp}"
        body      = (
            f"Alert: An unrecognized face was detected at {timestamp}.\n\n"
            f"Please review the attached snapshot and take appropriate action.\n\n"
            f"— Face Attendance System"
        )
        msg = self._build_message(subject, body, snapshot_path)
        return self._send(msg)

    def send_test_email(self) -> bool:
        """Send a test email to verify SMTP configuration."""
        subject = "Face Attendance System — Email Test"
        body    = "Email configuration is working correctly!"
        msg     = self._build_message(subject, body)
        return self._send(msg)

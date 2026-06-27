"""
AlertManager — lightweight structured alert dispatcher.

Supported channels
──────────────────
  Telegram  — via Bot API (httpx async-capable, used synchronously here
               to keep the alert call simple and inline with the sync
               event bus callback pattern).
  Email     — via stdlib ``smtplib`` + ``ssl``.
  Log-only  — structured log at WARNING/CRITICAL level.  Always active.
               Used as safe fallback when network channels are unavailable.

Design
──────
All channels fail silently with a structured log entry.  No channel
failure should interrupt the trading engine or backtest run.

AlertLevel controls routing:
  INFO      → log-only (no network)
  WARNING   → log + all configured channels
  CRITICAL  → log + all configured channels + forced flush

Usage
─────
  manager = AlertManager(
      telegram_token="<bot_token>",
      telegram_chat_id="<chat_id>",
      smtp_config=SmtpConfig(...),
      min_level=AlertLevel.WARNING,
  )
  manager.send(AlertLevel.WARNING, "Drawdown limit breached", {
      "realised_pnl": -1500.0,
      "threshold": -1000.0,
  })

Environment variables (alternative to constructor args)
────────────────────────────────────────────────────────
  ALERT_TELEGRAM_TOKEN
  ALERT_TELEGRAM_CHAT_ID
  ALERT_SMTP_HOST
  ALERT_SMTP_PORT
  ALERT_SMTP_USER
  ALERT_SMTP_PASSWORD
  ALERT_SMTP_FROM
  ALERT_SMTP_TO
"""

from __future__ import annotations

import os
import smtplib
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import structlog

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# AlertLevel
# ---------------------------------------------------------------------------


class AlertLevel(IntEnum):
    """Alert severity levels.  Higher = more severe."""
    INFO     = 10
    WARNING  = 20
    CRITICAL = 30


# ---------------------------------------------------------------------------
# SmtpConfig
# ---------------------------------------------------------------------------


@dataclass
class SmtpConfig:
    """
    SMTP server configuration for email alerts.

    All fields can be sourced from environment variables by
    ``SmtpConfig.from_env()``.
    """
    host: str
    port: int = 587
    username: str = ""
    password: str = ""
    from_address: str = ""
    to_addresses: list[str] = field(default_factory=list)
    use_tls: bool = True

    @classmethod
    def from_env(cls) -> Optional["SmtpConfig"]:
        """
        Build an ``SmtpConfig`` from environment variables.

        Returns ``None`` if ``ALERT_SMTP_HOST`` is not set.
        """
        host = os.environ.get("ALERT_SMTP_HOST", "")
        if not host:
            return None
        to_raw = os.environ.get("ALERT_SMTP_TO", "")
        return cls(
            host=host,
            port=int(os.environ.get("ALERT_SMTP_PORT", "587")),
            username=os.environ.get("ALERT_SMTP_USER", ""),
            password=os.environ.get("ALERT_SMTP_PASSWORD", ""),
            from_address=os.environ.get("ALERT_SMTP_FROM", ""),
            to_addresses=[a.strip() for a in to_raw.split(",") if a.strip()],
        )


# ---------------------------------------------------------------------------
# AlertManager
# ---------------------------------------------------------------------------


class AlertManager:
    """
    Multi-channel alert dispatcher for trading system events.

    Args:
        telegram_token:    Telegram Bot API token.
        telegram_chat_id:  Telegram chat or channel ID.
        smtp_config:       ``SmtpConfig`` for email alerts.
        min_level:         Minimum level to send to network channels.
                           ``INFO`` events are always log-only.
        timeout_seconds:   Network request timeout.  Default 5s.
    """

    _TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"

    def __init__(
        self,
        telegram_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        smtp_config: Optional[SmtpConfig] = None,
        min_level: AlertLevel = AlertLevel.WARNING,
        timeout_seconds: int = 5,
    ) -> None:
        self._tg_token = telegram_token or os.environ.get("ALERT_TELEGRAM_TOKEN")
        self._tg_chat = telegram_chat_id or os.environ.get("ALERT_TELEGRAM_CHAT_ID")
        self._smtp = smtp_config or SmtpConfig.from_env()
        self._min_level = min_level
        self._timeout = timeout_seconds

        channels: list[str] = ["log"]
        if self._tg_token and self._tg_chat:
            channels.append("telegram")
        if self._smtp and self._smtp.host and self._smtp.to_addresses:
            channels.append("email")

        logger.info(
            "alert_manager_created",
            channels=channels,
            min_level=min_level.name,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def send(
        self,
        level: AlertLevel,
        message: str,
        context: Optional[dict] = None,
    ) -> None:
        """
        Send an alert on all active channels at or above *min_level*.

        Args:
            level:   Alert severity.
            message: Human-readable alert message.
            context: Optional dict of key-value pairs appended to the alert.
        """
        context = context or {}
        self._log(level, message, context)

        if level < self._min_level:
            return

        if self._tg_token and self._tg_chat:
            self._send_telegram(level, message, context)

        if self._smtp and self._smtp.host and self._smtp.to_addresses:
            self._send_email(level, message, context)

    def send_drawdown_alert(
        self,
        realised_pnl: float,
        threshold: float,
        trigger: str = "DAILY_LOSS_LIMIT",
    ) -> None:
        """Convenience method for drawdown breaker alerts."""
        self.send(
            AlertLevel.CRITICAL,
            f"⚠️ Drawdown breaker tripped: {trigger}",
            {
                "realised_pnl": realised_pnl,
                "threshold": threshold,
                "trigger": trigger,
            },
        )

    def send_session_summary(
        self,
        session_date: str,
        net_pnl: float,
        total_fills: int,
        win_rate: Optional[float] = None,
    ) -> None:
        """Convenience method for end-of-session summary alerts."""
        context: dict = {
            "session_date": session_date,
            "net_pnl": round(net_pnl, 2),
            "total_fills": total_fills,
        }
        if win_rate is not None:
            context["win_rate_pct"] = round(win_rate * 100, 1)
        self.send(AlertLevel.INFO, f"Session complete: {session_date}", context)

    def send_system_alert(
        self,
        message: str,
        error: Optional[Exception] = None,
    ) -> None:
        """Convenience method for system errors and critical failures."""
        ctx: dict = {}
        if error is not None:
            ctx["error_type"] = type(error).__name__
            ctx["error_msg"] = str(error)
        self.send(AlertLevel.CRITICAL, message, ctx)

    # ------------------------------------------------------------------
    # Logging channel (always active)
    # ------------------------------------------------------------------

    @staticmethod
    def _log(
        level: AlertLevel,
        message: str,
        context: dict,
    ) -> None:
        log_fn = (
            logger.critical if level >= AlertLevel.CRITICAL
            else logger.warning if level >= AlertLevel.WARNING
            else logger.info
        )
        log_fn("alert_manager_dispatch", level=level.name, message=message, **context)

    # ------------------------------------------------------------------
    # Telegram channel
    # ------------------------------------------------------------------

    def _send_telegram(
        self,
        level: AlertLevel,
        message: str,
        context: dict,
    ) -> None:
        """Send a Telegram message via the Bot API (synchronous HTTP)."""
        try:
            text = self._format_telegram(level, message, context)
            url = self._TELEGRAM_API.format(token=self._tg_token)
            payload = json_encode({"chat_id": self._tg_chat, "text": text})
            req = urllib.request.Request(
                url,
                data=payload.encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                if resp.status != 200:
                    logger.warning(
                        "alert_manager_telegram_non_200",
                        status=resp.status,
                    )
        except Exception:
            logger.exception("alert_manager_telegram_failed")

    @staticmethod
    def _format_telegram(
        level: AlertLevel,
        message: str,
        context: dict,
    ) -> str:
        """Format a Telegram message with level prefix and context."""
        icon = "🔴" if level >= AlertLevel.CRITICAL else "🟡"
        lines = [f"{icon} [{level.name}] {message}"]
        for k, v in context.items():
            lines.append(f"  {k}: {v}")
        lines.append(f"  ts: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Email channel
    # ------------------------------------------------------------------

    def _send_email(
        self,
        level: AlertLevel,
        message: str,
        context: dict,
    ) -> None:
        """Send an email alert via SMTP."""
        if self._smtp is None:
            return
        try:
            subject = f"[{level.name}] Trading Bot Alert: {message[:60]}"
            body = self._format_email(level, message, context)
            self._smtp_send(subject, body)
        except Exception:
            logger.exception("alert_manager_email_failed")

    def _smtp_send(self, subject: str, body: str) -> None:
        """Low-level SMTP send."""
        assert self._smtp is not None
        from email.mime.text import MIMEText
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = subject
        msg["From"] = self._smtp.from_address
        msg["To"] = ", ".join(self._smtp.to_addresses)

        context = ssl.create_default_context() if self._smtp.use_tls else None
        with smtplib.SMTP(self._smtp.host, self._smtp.port,
                          timeout=self._timeout) as server:
            if self._smtp.use_tls and context:
                server.starttls(context=context)
            if self._smtp.username:
                server.login(self._smtp.username, self._smtp.password)
            server.sendmail(
                self._smtp.from_address,
                self._smtp.to_addresses,
                msg.as_string(),
            )

    @staticmethod
    def _format_email(
        level: AlertLevel,
        message: str,
        context: dict,
    ) -> str:
        """Format the email body."""
        lines = [
            f"Alert Level : {level.name}",
            f"Message     : {message}",
            f"Timestamp   : {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
            "",
            "Context:",
        ]
        for k, v in context.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Minimal JSON encoder (avoids external deps)
# ---------------------------------------------------------------------------


def json_encode(obj: object) -> str:
    """Encode a dict to JSON string using stdlib json."""
    import json as _json
    return _json.dumps(obj)
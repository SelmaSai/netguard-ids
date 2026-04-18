"""
NetGuard IDS — Alert Notifiers
Concrete notifier implementations registered with the AlertManager.

Available notifiers:
    LogNotifier        — Writes structured alert to loguru
    DatabaseNotifier   — Persists alert to PostgreSQL via SQLAlchemy
    WebhookNotifier    — HTTP POST to Slack/Teams/PagerDuty webhook
    EmailNotifier      — SMTP email alert
    WebSocketNotifier  — Broadcasts to connected dashboard clients
    CompositeNotifier  — Fan-out to multiple notifiers

Each notifier implements a single .notify(alert: Alert) method.
Register with: alert_manager.register_notifier("name", notifier)
"""

import json
import time
import smtplib
import threading
import asyncio
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Any, Dict, List, Optional, Set
from datetime import datetime, timezone

import requests

from src.utils.logger import get_logger
from src.alerts.alert_manager import Alert

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════
# Base Notifier
# ═══════════════════════════════════════════════════════════════

class BaseNotifier:
    """Abstract base — all notifiers inherit from this."""

    def notify(self, alert: Alert) -> None:
        raise NotImplementedError

    def _format_timestamp(self, ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )

    def _severity_emoji(self, severity: str) -> str:
        return {
            "critical": "🔴",
            "high":     "🟠",
            "medium":   "🟡",
            "low":      "🟢",
            "info":     "ℹ️",
        }.get(severity, "⚠️")


# ═══════════════════════════════════════════════════════════════
# Log Notifier
# ═══════════════════════════════════════════════════════════════

class LogNotifier(BaseNotifier):
    """
    Writes structured alert to the log system.
    Always registered — provides the audit trail even when other notifiers fail.
    """

    def __init__(self, include_scores: bool = False):
        self.include_scores = include_scores

    def notify(self, alert: Alert) -> None:
        emoji = self._severity_emoji(alert.severity)
        msg = (
            f"{emoji} ALERT [{alert.severity.upper()}] "
            f"| {alert.attack_type} "
            f"| conf={alert.confidence:.3f} "
            f"| {alert.src_ip}:{alert.src_port} → "
            f"{alert.dst_ip}:{alert.dst_port} "
            f"| proto={alert.protocol} "
            f"| id={alert.alert_id}"
        )

        if alert.severity in ("critical", "high"):
            logger.warning(msg)
        else:
            logger.info(msg)

        if self.include_scores and alert.scores:
            top_scores = sorted(
                alert.scores.items(), key=lambda x: x[1], reverse=True
            )[:3]
            logger.debug(f"  Top scores: {top_scores}")


# ═══════════════════════════════════════════════════════════════
# Database Notifier
# ═══════════════════════════════════════════════════════════════

class DatabaseNotifier(BaseNotifier):
    """
    Persists alerts to PostgreSQL using SQLAlchemy (sync).
    Uses a connection from the shared session factory.

    Compatible with both sync and async SQLAlchemy engines.
    In async FastAPI context, use the async version via AsyncDatabaseNotifier.
    """

    def __init__(self, session_factory):
        """
        Args:
            session_factory: SQLAlchemy sessionmaker or similar callable
                             that returns a Session context manager.
        """
        self._session_factory = session_factory
        self._lock = threading.Lock()
        self._error_count = 0

    def notify(self, alert: Alert) -> None:
        try:
            with self._lock:
                self._insert_alert(alert)
        except Exception as e:
            self._error_count += 1
            logger.warning(f"DB alert insert failed: {e}")

    def _insert_alert(self, alert: Alert) -> None:
        """Insert alert record into the alerts table."""
        sql = """
            INSERT INTO alerts (
                id, timestamp, attack_type, confidence, severity,
                src_ip, dst_ip, src_port, dst_port, protocol,
                duration, src_bytes, dst_bytes, model_used,
                raw_scores, acknowledged
            ) VALUES (
                :id, to_timestamp(:ts), :attack_type, :confidence, :severity,
                :src_ip::inet, :dst_ip::inet, :src_port, :dst_port, :protocol,
                :duration, :src_bytes, :dst_bytes, :model_used,
                :raw_scores::jsonb, false
            )
        """
        # Handle empty/invalid IPs
        src_ip = alert.src_ip if alert.src_ip else "0.0.0.0"
        dst_ip = alert.dst_ip if alert.dst_ip else "0.0.0.0"

        params = {
            "id":          alert.alert_id,
            "ts":          alert.timestamp,
            "attack_type": alert.attack_type,
            "confidence":  round(alert.confidence, 4),
            "severity":    alert.severity,
            "src_ip":      src_ip,
            "dst_ip":      dst_ip,
            "src_port":    alert.src_port,
            "dst_port":    alert.dst_port,
            "protocol":    alert.protocol or "unknown",
            "duration":    round(alert.duration, 4),
            "src_bytes":   alert.src_bytes,
            "dst_bytes":   alert.dst_bytes,
            "model_used":  alert.model_used,
            "raw_scores":  json.dumps(alert.scores),
        }

        with self._session_factory() as session:
            from sqlalchemy import text
            session.execute(text(sql), params)
            session.commit()


class AsyncDatabaseNotifier(BaseNotifier):
    """
    Async version for use within FastAPI's async endpoints.
    Queues inserts and processes them in a background task.
    """

    def __init__(self, async_session_factory):
        self._session_factory = async_session_factory
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._task: Optional[asyncio.Task] = None

    def notify(self, alert: Alert) -> None:
        """Non-blocking: puts alert into async queue."""
        try:
            self._queue.put_nowait(alert)
        except asyncio.QueueFull:
            logger.warning("DB alert queue full — dropping alert")

    async def start_consumer(self) -> None:
        """Start the async consumer. Call from FastAPI startup event."""
        self._task = asyncio.create_task(self._consume())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _consume(self) -> None:
        while True:
            alert = await self._queue.get()
            try:
                await self._insert_alert(alert)
            except Exception as e:
                logger.warning(f"Async DB insert failed: {e}")
            finally:
                self._queue.task_done()

    async def _insert_alert(self, alert: Alert) -> None:
        from sqlalchemy import text
        src_ip = alert.src_ip if alert.src_ip else "0.0.0.0"
        dst_ip = alert.dst_ip if alert.dst_ip else "0.0.0.0"

        sql = text("""
            INSERT INTO alerts (
                id, timestamp, attack_type, confidence, severity,
                src_ip, dst_ip, src_port, dst_port, protocol,
                duration, src_bytes, dst_bytes, model_used, raw_scores
            ) VALUES (
                :id, to_timestamp(:ts), :attack_type, :confidence, :severity,
                :src_ip::inet, :dst_ip::inet, :src_port, :dst_port, :protocol,
                :duration, :src_bytes, :dst_bytes, :model_used, :raw_scores::jsonb
            )
        """)

        async with self._session_factory() as session:
            await session.execute(sql, {
                "id": alert.alert_id, "ts": alert.timestamp,
                "attack_type": alert.attack_type,
                "confidence": round(alert.confidence, 4),
                "severity": alert.severity, "src_ip": src_ip,
                "dst_ip": dst_ip, "src_port": alert.src_port,
                "dst_port": alert.dst_port,
                "protocol": alert.protocol or "unknown",
                "duration": round(alert.duration, 4),
                "src_bytes": alert.src_bytes, "dst_bytes": alert.dst_bytes,
                "model_used": alert.model_used,
                "raw_scores": json.dumps(alert.scores),
            })
            await session.commit()


# ═══════════════════════════════════════════════════════════════
# Webhook Notifier
# ═══════════════════════════════════════════════════════════════

class WebhookNotifier(BaseNotifier):
    """
    Sends alert via HTTP POST to a webhook URL.
    Compatible with Slack Incoming Webhooks, Discord, Teams, PagerDuty, etc.

    Supports two payload formats:
        'slack'   — Slack Block Kit message
        'generic' — Plain JSON payload
    """

    TIMEOUT = 5.0
    MAX_RETRIES = 2

    def __init__(
        self,
        url: str,
        format: str = "slack",
        min_severity: str = "high",
        headers: Optional[Dict] = None,
    ):
        """
        Args:
            url:          Webhook endpoint URL
            format:       'slack' or 'generic'
            min_severity: Minimum severity to send ('critical', 'high', 'medium', 'low')
            headers:      Additional HTTP headers
        """
        self.url = url
        self.format = format
        self.min_severity = min_severity
        self.headers = {"Content-Type": "application/json"}
        if headers:
            self.headers.update(headers)

        self._severity_order = ["low", "medium", "high", "critical"]
        self._session = requests.Session()
        self._session.headers.update(self.headers)

    def notify(self, alert: Alert) -> None:
        # Filter by minimum severity
        if (self._severity_order.index(alert.severity) <
                self._severity_order.index(self.min_severity)):
            return

        payload = self._build_payload(alert)

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                resp = self._session.post(
                    self.url, json=payload, timeout=self.TIMEOUT
                )
                if resp.status_code == 200:
                    logger.debug(f"Webhook sent: {alert.alert_id}")
                    return
                logger.warning(
                    f"Webhook returned {resp.status_code} "
                    f"(attempt {attempt+1})"
                )
            except requests.exceptions.Timeout:
                logger.warning(f"Webhook timeout (attempt {attempt+1})")
            except Exception as e:
                logger.warning(f"Webhook error: {e}")

            if attempt < self.MAX_RETRIES:
                time.sleep(1.0 * (attempt + 1))  # Exponential back-off

    def _build_payload(self, alert: Alert) -> Dict:
        if self.format == "slack":
            return self._slack_payload(alert)
        return self._generic_payload(alert)

    def _slack_payload(self, alert: Alert) -> Dict:
        """Slack Block Kit formatted message."""
        emoji = self._severity_emoji(alert.severity)
        color_map = {
            "critical": "#ff0000",
            "high":     "#ff8c00",
            "medium":   "#ffd700",
            "low":      "#00cc44",
        }
        color = color_map.get(alert.severity, "#808080")

        return {
            "attachments": [{
                "color": color,
                "blocks": [
                    {
                        "type": "header",
                        "text": {
                            "type": "plain_text",
                            "text": f"{emoji} NetGuard IDS — {alert.severity.upper()} ALERT",
                        }
                    },
                    {
                        "type": "section",
                        "fields": [
                            {"type": "mrkdwn", "text": f"*Attack Type:*\n{alert.attack_type}"},
                            {"type": "mrkdwn", "text": f"*Confidence:*\n{alert.confidence:.1%}"},
                            {"type": "mrkdwn", "text": f"*Source:*\n{alert.src_ip}:{alert.src_port}"},
                            {"type": "mrkdwn", "text": f"*Destination:*\n{alert.dst_ip}:{alert.dst_port}"},
                            {"type": "mrkdwn", "text": f"*Protocol:*\n{alert.protocol.upper() or 'N/A'}"},
                            {"type": "mrkdwn", "text": f"*Model:*\n{alert.model_used}"},
                        ]
                    },
                    {
                        "type": "context",
                        "elements": [{
                            "type": "mrkdwn",
                            "text": (
                                f"🕐 {self._format_timestamp(alert.timestamp)} | "
                                f"ID: {alert.alert_id}"
                            ),
                        }]
                    }
                ]
            }]
        }

    def _generic_payload(self, alert: Alert) -> Dict:
        return {
            "service":     "NetGuard IDS",
            "event":       "intrusion_detected",
            "severity":    alert.severity,
            "attack_type": alert.attack_type,
            "confidence":  round(alert.confidence, 4),
            "src_ip":      alert.src_ip,
            "dst_ip":      alert.dst_ip,
            "protocol":    alert.protocol,
            "timestamp":   self._format_timestamp(alert.timestamp),
            "alert_id":    alert.alert_id,
        }


# ═══════════════════════════════════════════════════════════════
# Email Notifier
# ═══════════════════════════════════════════════════════════════

class EmailNotifier(BaseNotifier):
    """
    Sends HTML email alert via SMTP.
    Batches alerts within a time window to avoid sending one email per packet.
    """

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        from_address: str,
        to_addresses: List[str],
        username: str,
        password: str,
        use_tls: bool = True,
        min_severity: str = "critical",
        batch_window_sec: int = 60,
    ):
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.from_address = from_address
        self.to_addresses = to_addresses
        self.username = username
        self.password = password
        self.use_tls = use_tls
        self.min_severity = min_severity
        self.batch_window = batch_window_sec

        self._severity_order = ["low", "medium", "high", "critical"]
        self._pending: List[Alert] = []
        self._pending_lock = threading.Lock()
        self._last_sent: float = 0.0

    def notify(self, alert: Alert) -> None:
        # Filter severity
        if (self._severity_order.index(alert.severity) <
                self._severity_order.index(self.min_severity)):
            return

        with self._pending_lock:
            self._pending.append(alert)
            now = time.time()

            # Send batch if window elapsed
            if now - self._last_sent >= self.batch_window and self._pending:
                batch = list(self._pending)
                self._pending.clear()
                self._last_sent = now
            else:
                return

        # Send outside the lock
        try:
            self._send_batch(batch)
        except Exception as e:
            logger.error(f"Email send failed: {e}")

    def _send_batch(self, alerts: List[Alert]) -> None:
        """Send a batch of alerts as one email."""
        if not alerts:
            return

        subject = (
            f"[NetGuard IDS] {len(alerts)} Alert(s) — "
            f"Highest: {max(a.severity for a in alerts).upper()}"
        )
        html_body = self._build_html(alerts)

        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = self.from_address
        msg["To"] = ", ".join(self.to_addresses)
        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
            if self.use_tls:
                server.starttls()
            server.login(self.username, self.password)
            server.sendmail(
                self.from_address, self.to_addresses, msg.as_string()
            )

        logger.info(f"Email sent: {len(alerts)} alerts to {self.to_addresses}")

    def _build_html(self, alerts: List[Alert]) -> str:
        rows = ""
        for a in alerts:
            color = {"critical": "#ffcccc", "high": "#ffe0b2",
                     "medium": "#fff9c4", "low": "#e8f5e9"}.get(a.severity, "#fff")
            rows += (
                f"<tr style='background:{color}'>"
                f"<td>{a.attack_type}</td>"
                f"<td>{a.severity.upper()}</td>"
                f"<td>{a.confidence:.1%}</td>"
                f"<td>{a.src_ip}</td>"
                f"<td>{a.dst_ip}</td>"
                f"<td>{self._format_timestamp(a.timestamp)}</td>"
                f"</tr>"
            )
        return f"""
        <html><body>
        <h2>🛡️ NetGuard IDS — Alert Summary</h2>
        <p>{len(alerts)} alert(s) detected</p>
        <table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;font-family:monospace">
          <thead style="background:#333;color:#fff">
            <tr>
              <th>Attack Type</th><th>Severity</th><th>Confidence</th>
              <th>Source IP</th><th>Destination IP</th><th>Timestamp</th>
            </tr>
          </thead>
          <tbody>{rows}</tbody>
        </table>
        <p style="color:#888;font-size:12px">NetGuard IDS — Automated Alert</p>
        </body></html>
        """


# ═══════════════════════════════════════════════════════════════
# WebSocket Notifier
# ═══════════════════════════════════════════════════════════════

class WebSocketNotifier(BaseNotifier):
    """
    Broadcasts alert to all connected WebSocket clients (dashboard).
    Works with FastAPI's WebSocket manager.
    Thread-safe: queues message and broadcasts via the event loop.
    """

    def __init__(self, ws_manager=None):
        """
        Args:
            ws_manager: WebSocket connection manager with broadcast() method.
                        If None, messages are queued until a manager is set.
        """
        self._manager = ws_manager
        self._pending: List[Dict] = []
        self._lock = threading.Lock()

    def set_manager(self, ws_manager) -> None:
        """Set or replace the WebSocket manager."""
        with self._lock:
            self._manager = ws_manager
            # Flush pending messages
            if self._pending and self._manager:
                for msg in self._pending:
                    self._try_broadcast(msg)
                self._pending.clear()

    def notify(self, alert: Alert) -> None:
        payload = {
            "type":    "alert",
            "payload": alert.to_dict(),
        }
        with self._lock:
            if self._manager:
                self._try_broadcast(payload)
            else:
                # Queue until manager is set (startup race condition)
                if len(self._pending) < 100:
                    self._pending.append(payload)

    def _try_broadcast(self, payload: Dict) -> None:
        """Attempt to broadcast — handle sync and async managers."""
        try:
            broadcast = getattr(self._manager, "broadcast", None)
            if broadcast is None:
                return

            msg = json.dumps(payload, default=str)

            # If broadcast is a coroutine, schedule it
            if asyncio.iscoroutinefunction(broadcast):
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.run_coroutine_threadsafe(broadcast(msg), loop)
                else:
                    loop.run_until_complete(broadcast(msg))
            else:
                broadcast(msg)
        except RuntimeError:
            pass  # No event loop available
        except Exception as e:
            logger.debug(f"WebSocket broadcast failed: {e}")


# ═══════════════════════════════════════════════════════════════
# Composite Notifier
# ═══════════════════════════════════════════════════════════════

class CompositeNotifier(BaseNotifier):
    """
    Fan-out notifier that dispatches to multiple notifiers.
    Errors in one notifier don't block others.

    Usage:
        composite = CompositeNotifier([
            LogNotifier(),
            WebhookNotifier(url="..."),
            DatabaseNotifier(session_factory),
        ])
        alert_manager.register_notifier("all", composite)
    """

    def __init__(self, notifiers: Optional[List[BaseNotifier]] = None):
        self._notifiers: List[BaseNotifier] = notifiers or []

    def add(self, notifier: BaseNotifier) -> None:
        self._notifiers.append(notifier)

    def notify(self, alert: Alert) -> None:
        for notifier in self._notifiers:
            try:
                notifier.notify(alert)
            except Exception as e:
                logger.warning(
                    f"CompositeNotifier: "
                    f"{notifier.__class__.__name__} failed: {e}"
                )


# ═══════════════════════════════════════════════════════════════
# Notifier Factory
# ═══════════════════════════════════════════════════════════════

def build_notifiers_from_config(config=None) -> Dict[str, BaseNotifier]:
    """
    Build the complete set of notifiers from app configuration.
    Called at application startup.

    Returns:
        Dict[name, notifier] ready to register with AlertManager
    """
    from src.utils.config import load_config
    cfg = config or load_config()
    notifiers: Dict[str, BaseNotifier] = {}

    # Log notifier — always enabled
    notifiers["log"] = LogNotifier(include_scores=cfg.debug)

    # WebSocket notifier — always enabled (manager set later)
    notifiers["websocket"] = WebSocketNotifier()

    # Email notifier
    if cfg.alerts.email.enabled:
        try:
            notifiers["email"] = EmailNotifier(
                smtp_host=cfg.alerts.email.smtp_host,
                smtp_port=cfg.alerts.email.smtp_port,
                from_address=cfg.alerts.email.from_address,
                to_addresses=cfg.alerts.email.to,
                username=cfg.alerts.email.username,
                password=cfg.alerts.email.password,
                min_severity="high",
            )
            logger.info("Email notifier enabled")
        except Exception as e:
            logger.warning(f"Email notifier setup failed: {e}")

    # Webhook notifier
    if cfg.alerts.webhook.enabled and cfg.alerts.webhook.url:
        try:
            notifiers["webhook"] = WebhookNotifier(
                url=cfg.alerts.webhook.url,
                format="slack",
                min_severity="high",
            )
            logger.info(f"Webhook notifier enabled → {cfg.alerts.webhook.url[:40]}...")
        except Exception as e:
            logger.warning(f"Webhook notifier setup failed: {e}")

    return notifiers

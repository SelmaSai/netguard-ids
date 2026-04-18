"""
NetGuard IDS — Alert Manager
Evaluates DetectionResults against configurable thresholds and orchestrates
alert dispatch to multiple channels (DB, log, webhook, email, WebSocket).

Features:
  - Severity-based routing (critical / high / medium / low)
  - Per-source IP deduplication with configurable cooldown
  - Alert rate limiting to prevent notification storms
  - Async-friendly dispatch queue
  - Full audit trail in PostgreSQL
"""

import time
import asyncio
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Set

from src.utils.logger import get_logger, log_alert
from src.utils.config import load_config, ATTACK_SEVERITY
from src.detection.engine import DetectionResult

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# Alert record
# ─────────────────────────────────────────────

@dataclass
class Alert:
    """
    Fully resolved alert ready for persistence and dispatch.
    Created by AlertManager from a DetectionResult that passes thresholds.
    """
    # Identity
    alert_id: str = ""
    timestamp: float = field(default_factory=time.time)

    # Classification
    attack_type: str = ""
    predicted_class: int = 0
    confidence: float = 0.0
    severity: str = "medium"
    is_attack: bool = True

    # Scores
    scores: Dict[str, float] = field(default_factory=dict)

    # Network metadata
    src_ip: str = ""
    dst_ip: str = ""
    src_port: int = 0
    dst_port: int = 0
    protocol: str = ""
    src_bytes: int = 0
    dst_bytes: int = 0
    duration: float = 0.0

    # Model provenance
    model_used: str = ""
    model_votes: Dict = field(default_factory=dict)
    packet_id: int = 0

    # Alert state
    acknowledged: bool = False
    notes: str = ""

    @classmethod
    def from_detection(cls, result: DetectionResult, alert_id: str) -> "Alert":
        """Build an Alert from a DetectionResult."""
        return cls(
            alert_id=alert_id,
            timestamp=result.timestamp,
            attack_type=result.predicted_label,
            predicted_class=result.predicted_class,
            confidence=result.confidence,
            severity=result.severity,
            is_attack=result.is_attack,
            scores=result.scores,
            src_ip=result.src_ip,
            dst_ip=result.dst_ip,
            src_port=result.src_port,
            dst_port=result.dst_port,
            protocol=result.protocol,
            src_bytes=result.src_bytes,
            dst_bytes=result.dst_bytes,
            duration=result.duration,
            model_used=result.model_used,
            model_votes=result.model_votes,
            packet_id=result.packet_id,
        )

    def to_dict(self) -> Dict:
        return {
            "alert_id":       self.alert_id,
            "timestamp":      self.timestamp,
            "attack_type":    self.attack_type,
            "predicted_class": self.predicted_class,
            "confidence":     round(self.confidence, 4),
            "severity":       self.severity,
            "is_attack":      self.is_attack,
            "scores":         self.scores,
            "src_ip":         self.src_ip,
            "dst_ip":         self.dst_ip,
            "src_port":       self.src_port,
            "dst_port":       self.dst_port,
            "protocol":       self.protocol,
            "src_bytes":      self.src_bytes,
            "dst_bytes":      self.dst_bytes,
            "duration":       self.duration,
            "model_used":     self.model_used,
            "acknowledged":   self.acknowledged,
        }


# ─────────────────────────────────────────────
# Deduplication tracker
# ─────────────────────────────────────────────

class DeduplicationTracker:
    """
    Suppresses duplicate alerts from the same source IP within a cooldown window.
    Prevents alert storms when an attacker sends repeated identical traffic.
    """

    def __init__(self, cooldown_seconds: int = 60):
        self.cooldown = cooldown_seconds
        self._seen: Dict[str, float] = {}  # key → last_alert_time
        self._lock = threading.Lock()

    def should_alert(self, result: DetectionResult) -> bool:
        """
        Return True if this result should generate an alert.
        False if a similar alert was recently sent (within cooldown).
        """
        key = self._make_key(result)
        now = time.time()

        with self._lock:
            last_seen = self._seen.get(key, 0)
            if now - last_seen > self.cooldown:
                self._seen[key] = now
                return True
            return False

    def _make_key(self, result: DetectionResult) -> str:
        """Dedup key: attack_type + src_ip + dst_ip."""
        return f"{result.predicted_label}|{result.src_ip}|{result.dst_ip}"

    def evict_expired(self) -> int:
        """Remove expired entries (call periodically). Returns count removed."""
        now = time.time()
        with self._lock:
            expired = [k for k, t in self._seen.items()
                       if now - t > self.cooldown * 2]
            for k in expired:
                del self._seen[k]
        return len(expired)

    def reset(self) -> None:
        with self._lock:
            self._seen.clear()


# ─────────────────────────────────────────────
# Rate limiter
# ─────────────────────────────────────────────

class RateLimiter:
    """
    Sliding-window rate limiter to prevent notification floods.
    Allows at most max_per_minute alerts in any 60-second window.
    """

    def __init__(self, max_per_minute: int = 100):
        self.max_per_minute = max_per_minute
        self._timestamps: Deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        now = time.time()
        cutoff = now - 60.0

        with self._lock:
            # Purge old timestamps
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()

            if len(self._timestamps) < self.max_per_minute:
                self._timestamps.append(now)
                return True
            return False

    @property
    def current_rate(self) -> int:
        now = time.time()
        cutoff = now - 60.0
        with self._lock:
            return sum(1 for t in self._timestamps if t >= cutoff)


# ═══════════════════════════════════════════════════════════════
# Alert Manager
# ═══════════════════════════════════════════════════════════════

class AlertManager:
    """
    Central alert orchestration hub.

    Responsibilities:
        1. Evaluate DetectionResult against severity thresholds
        2. Deduplicate using cooldown window
        3. Rate-limit to prevent notification storms
        4. Dispatch to registered notifiers (log, DB, webhook, email, WebSocket)
        5. Maintain in-memory recent alert history

    Usage:
        manager = AlertManager()
        manager.register_notifier("log",     LogNotifier())
        manager.register_notifier("db",      DatabaseNotifier(db_session))
        manager.register_notifier("webhook", WebhookNotifier(url))
        manager.register_notifier("ws",      WebSocketNotifier(ws_manager))

        # Called for every DetectionResult from the engine
        alert = manager.evaluate(result)
        if alert:
            print(f"Alert: {alert.attack_type} from {alert.src_ip}")
    """

    def __init__(self, config=None):
        self.config = config or load_config()
        cfg = self.config.alerts

        self._thresholds = {
            "critical": cfg.thresholds.critical,
            "high":     cfg.thresholds.high,
            "medium":   cfg.thresholds.medium,
        }
        self._cooldown = cfg.cooldown_seconds
        self._max_per_min = cfg.max_alerts_per_minute

        self._dedup = DeduplicationTracker(cooldown_seconds=self._cooldown)
        self._rate_limiter = RateLimiter(max_per_minute=self._max_per_min)

        # Registered notifiers
        self._notifiers: Dict[str, Any] = {}
        self._notifier_lock = threading.Lock()

        # Recent alert history (in-memory)
        self._history: Deque[Alert] = deque(maxlen=500)
        self._history_lock = threading.Lock()

        # Statistics
        self._stats = {
            "evaluated":    0,
            "triggered":    0,
            "suppressed_dedup":   0,
            "suppressed_rate":    0,
            "suppressed_threshold": 0,
            "dispatched":   0,
            "dispatch_errors": 0,
        }
        self._stats_lock = threading.Lock()

        # Alert ID counter
        self._alert_counter: int = 0
        self._counter_lock = threading.Lock()

        logger.info(
            f"AlertManager initialized | "
            f"thresholds={self._thresholds} | "
            f"cooldown={self._cooldown}s | "
            f"rate_limit={self._max_per_min}/min"
        )

    # ─────────────────────────────────────────
    # Notifier management
    # ─────────────────────────────────────────

    def register_notifier(self, name: str, notifier: Any) -> None:
        """Register an alert notifier. Must have .notify(alert) method."""
        with self._notifier_lock:
            self._notifiers[name] = notifier
        logger.info(f"AlertManager: registered notifier '{name}'")

    def unregister_notifier(self, name: str) -> None:
        with self._notifier_lock:
            self._notifiers.pop(name, None)

    # ─────────────────────────────────────────
    # Core evaluation
    # ─────────────────────────────────────────

    def evaluate(self, result: DetectionResult) -> Optional[Alert]:
        """
        Evaluate a DetectionResult and produce an Alert if warranted.

        Pipeline:
            1. Skip normal traffic (class=0) unless configured otherwise
            2. Check confidence threshold
            3. Check deduplication cooldown
            4. Check rate limit
            5. Build Alert object
            6. Dispatch to all notifiers

        Args:
            result: DetectionResult from DetectionEngine

        Returns:
            Alert if triggered, None if suppressed
        """
        with self._stats_lock:
            self._stats["evaluated"] += 1

        # ── Step 1: Only alert on attacks ────
        if not result.is_attack:
            return None

        # ── Step 2: Confidence threshold ─────
        min_threshold = self._thresholds.get("medium", 0.70)
        if result.confidence < min_threshold:
            with self._stats_lock:
                self._stats["suppressed_threshold"] += 1
            return None

        # ── Step 3: Deduplication ─────────────
        if not self._dedup.should_alert(result):
            with self._stats_lock:
                self._stats["suppressed_dedup"] += 1
            logger.debug(
                f"Alert suppressed (dedup cooldown): "
                f"{result.predicted_label} from {result.src_ip}"
            )
            return None

        # ── Step 4: Rate limit ────────────────
        if not self._rate_limiter.allow():
            with self._stats_lock:
                self._stats["suppressed_rate"] += 1
            logger.warning(
                f"Alert rate limit reached ({self._max_per_min}/min). "
                f"Suppressing: {result.predicted_label}"
            )
            return None

        # ── Step 5: Build alert ───────────────
        alert_id = self._next_alert_id()
        alert = Alert.from_detection(result, alert_id=alert_id)

        with self._stats_lock:
            self._stats["triggered"] += 1

        with self._history_lock:
            self._history.append(alert)

        # Structured log
        log_alert(
            attack_type=alert.attack_type,
            confidence=alert.confidence,
            src_ip=alert.src_ip,
            dst_ip=alert.dst_ip,
            protocol=alert.protocol,
            severity=alert.severity,
        )

        # ── Step 6: Dispatch ──────────────────
        self._dispatch(alert)

        return alert

    def evaluate_batch(self, results: List[DetectionResult]) -> List[Alert]:
        """Evaluate a list of results. Returns only triggered alerts."""
        alerts = []
        for result in results:
            alert = self.evaluate(result)
            if alert:
                alerts.append(alert)
        return alerts

    # ─────────────────────────────────────────
    # Dispatch
    # ─────────────────────────────────────────

    def _dispatch(self, alert: Alert) -> None:
        """Send alert to all registered notifiers."""
        with self._notifier_lock:
            notifiers = dict(self._notifiers)

        errors = 0
        for name, notifier in notifiers.items():
            try:
                notifier.notify(alert)
                with self._stats_lock:
                    self._stats["dispatched"] += 1
            except Exception as e:
                errors += 1
                logger.warning(f"Notifier '{name}' failed: {e}")
                with self._stats_lock:
                    self._stats["dispatch_errors"] += 1

    async def dispatch_async(self, alert: Alert) -> None:
        """Async dispatch for use in FastAPI context."""
        with self._notifier_lock:
            notifiers = dict(self._notifiers)

        for name, notifier in notifiers.items():
            try:
                if asyncio.iscoroutinefunction(getattr(notifier, "notify", None)):
                    await notifier.notify(alert)
                else:
                    notifier.notify(alert)
            except Exception as e:
                logger.warning(f"Async notifier '{name}' failed: {e}")

    # ─────────────────────────────────────────
    # History & stats
    # ─────────────────────────────────────────

    def get_recent_alerts(
        self,
        limit: int = 50,
        attack_type: Optional[str] = None,
        severity: Optional[str] = None,
        since_timestamp: Optional[float] = None,
    ) -> List[Alert]:
        """Return recent alerts with optional filters."""
        with self._history_lock:
            alerts = list(self._history)

        # Apply filters
        if attack_type:
            alerts = [a for a in alerts if a.attack_type == attack_type]
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        if since_timestamp:
            alerts = [a for a in alerts if a.timestamp >= since_timestamp]

        # Most recent first
        alerts.sort(key=lambda a: a.timestamp, reverse=True)
        return alerts[:limit]

    def get_alert_by_id(self, alert_id: str) -> Optional[Alert]:
        """Look up an alert by ID in the in-memory history."""
        with self._history_lock:
            for alert in self._history:
                if alert.alert_id == alert_id:
                    return alert
        return None

    def stats(self) -> Dict:
        with self._stats_lock:
            s = dict(self._stats)
        s["current_rate_per_min"] = self._rate_limiter.current_rate
        s["dedup_entries"] = len(self._dedup._seen)
        s["history_size"] = len(self._history)
        s["registered_notifiers"] = list(self._notifiers.keys())
        return s

    def reset_stats(self) -> None:
        with self._stats_lock:
            for k in self._stats:
                self._stats[k] = 0
        self._dedup.reset()

    def _next_alert_id(self) -> str:
        with self._counter_lock:
            self._alert_counter += 1
            ts = int(time.time())
            return f"ALERT-{ts}-{self._alert_counter:06d}"


# ─────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────
_alert_manager: Optional[AlertManager] = None
_manager_lock = threading.Lock()


def get_alert_manager() -> AlertManager:
    """Get the global AlertManager singleton."""
    global _alert_manager
    if _alert_manager is None:
        with _manager_lock:
            if _alert_manager is None:
                _alert_manager = AlertManager()
    return _alert_manager

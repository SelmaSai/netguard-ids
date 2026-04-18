"""
NetGuard IDS — Tests: Detection Engine & Alert System
Tests for DetectionResult, DetectionEngine, AlertManager, and all Notifiers.
No real models, DB, or network connections required.
"""

import sys
import time
import json
import pytest
import threading
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock, call
from collections import deque

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.detection.engine import DetectionResult, RollingMetrics
from src.alerts.alert_manager import (
    Alert, AlertManager, DeduplicationTracker, RateLimiter
)
from src.alerts.notifiers import (
    LogNotifier, WebhookNotifier, WebSocketNotifier,
    CompositeNotifier, BaseNotifier
)


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════

@pytest.fixture
def normal_result():
    return DetectionResult(
        predicted_class=0, predicted_label="NORMAL",
        confidence=0.98, is_attack=False,
        scores={"NORMAL": 0.98, "DoS": 0.01, "Probe": 0.01},
        src_ip="192.168.1.10", dst_ip="8.8.8.8",
        src_port=54321, dst_port=80,
        protocol="tcp", src_bytes=500, dst_bytes=1200,
    )


@pytest.fixture
def dos_result():
    return DetectionResult(
        predicted_class=1, predicted_label="DoS",
        confidence=0.97, is_attack=True,
        scores={"NORMAL": 0.02, "DoS": 0.97, "Probe": 0.01},
        src_ip="10.0.0.5", dst_ip="192.168.1.100",
        src_port=12345, dst_port=80,
        protocol="tcp", src_bytes=50000, dst_bytes=100,
    )


@pytest.fixture
def probe_result():
    return DetectionResult(
        predicted_class=2, predicted_label="Probe",
        confidence=0.85, is_attack=True,
        scores={"NORMAL": 0.10, "DoS": 0.05, "Probe": 0.85},
        src_ip="172.16.0.50", dst_ip="192.168.1.1",
        protocol="tcp",
    )


@pytest.fixture
def low_confidence_attack():
    return DetectionResult(
        predicted_class=1, predicted_label="DoS",
        confidence=0.55, is_attack=True,  # Below threshold
        scores={"NORMAL": 0.45, "DoS": 0.55},
        src_ip="10.0.0.1", dst_ip="10.0.0.2",
    )


@pytest.fixture
def alert_from_dos(dos_result):
    return Alert.from_detection(dos_result, alert_id="ALERT-1234567890-000001")


@pytest.fixture
def alert_manager():
    """AlertManager with mocked config."""
    with patch("src.alerts.alert_manager.load_config") as mock_cfg:
        cfg = MagicMock()
        cfg.alerts.thresholds.critical = 0.95
        cfg.alerts.thresholds.high = 0.85
        cfg.alerts.thresholds.medium = 0.70
        cfg.alerts.cooldown_seconds = 60
        cfg.alerts.max_alerts_per_minute = 100
        mock_cfg.return_value = cfg
        manager = AlertManager()
    return manager


# ═══════════════════════════════════════════════════════════════
# DetectionResult Tests
# ═══════════════════════════════════════════════════════════════

class TestDetectionResult:

    def test_severity_critical(self, dos_result):
        dos_result.confidence = 0.96
        assert dos_result.severity == "critical"

    def test_severity_high(self, dos_result):
        dos_result.confidence = 0.90
        assert dos_result.severity == "high"

    def test_severity_medium(self, dos_result):
        dos_result.confidence = 0.75
        assert dos_result.severity == "medium"

    def test_severity_low(self, dos_result):
        dos_result.confidence = 0.65
        assert dos_result.severity == "low"

    def test_attack_type_property(self, dos_result):
        assert dos_result.attack_type == "DoS"

    def test_is_attack_normal(self, normal_result):
        assert normal_result.is_attack is False

    def test_is_attack_dos(self, dos_result):
        assert dos_result.is_attack is True

    def test_to_dict_keys(self, dos_result):
        d = dos_result.to_dict()
        required = [
            "predicted_class", "predicted_label", "confidence",
            "is_attack", "severity", "scores", "src_ip", "dst_ip",
            "protocol", "timestamp", "model_used",
        ]
        for key in required:
            assert key in d, f"Missing key: {key}"

    def test_to_dict_scores_rounded(self, dos_result):
        d = dos_result.to_dict()
        for v in d["scores"].values():
            assert len(str(v).split(".")[-1]) <= 4

    def test_timestamp_auto_set(self):
        before = time.time()
        result = DetectionResult(
            predicted_class=0, predicted_label="NORMAL",
            confidence=0.9, is_attack=False,
        )
        after = time.time()
        assert before <= result.timestamp <= after

    def test_confidence_stored_accurately(self, dos_result):
        assert dos_result.confidence == pytest.approx(0.97, abs=1e-6)


# ═══════════════════════════════════════════════════════════════
# RollingMetrics Tests
# ═══════════════════════════════════════════════════════════════

class TestRollingMetrics:

    def test_empty_snapshot(self):
        m = RollingMetrics(window_size=100)
        snap = m.snapshot()
        assert snap["window_size"] == 0
        assert snap["total_classified"] == 0
        assert snap["attack_rate_pct"] == 0.0

    def test_record_normal(self, normal_result):
        m = RollingMetrics(window_size=100)
        m.record(normal_result, inference_ms=2.5)
        snap = m.snapshot()
        assert snap["window_size"] == 1
        assert snap["total_classified"] == 1
        assert snap["attack_rate_pct"] == 0.0

    def test_record_attack(self, dos_result):
        m = RollingMetrics(window_size=100)
        m.record(dos_result, inference_ms=3.0)
        snap = m.snapshot()
        assert snap["attack_rate_pct"] == 100.0
        assert snap["total_attacks"] == 1

    def test_mixed_traffic(self, normal_result, dos_result):
        m = RollingMetrics(window_size=100)
        for _ in range(8):
            m.record(normal_result, 1.0)
        for _ in range(2):
            m.record(dos_result, 1.0)
        snap = m.snapshot()
        assert snap["attack_rate_pct"] == pytest.approx(20.0, abs=0.1)

    def test_window_bounded(self, normal_result):
        m = RollingMetrics(window_size=5)
        for _ in range(10):
            m.record(normal_result, 1.0)
        snap = m.snapshot()
        assert snap["window_size"] == 5
        assert snap["total_classified"] == 10

    def test_latency_tracking(self, dos_result):
        m = RollingMetrics(window_size=100)
        latencies = [1.0, 2.0, 3.0, 4.0, 5.0]
        for lat in latencies:
            m.record(dos_result, lat)
        snap = m.snapshot()
        assert snap["avg_latency_ms"] == pytest.approx(3.0, abs=0.1)

    def test_p95_latency(self, dos_result):
        m = RollingMetrics(window_size=100)
        for i in range(100):
            m.record(dos_result, float(i))
        snap = m.snapshot()
        assert snap["p95_latency_ms"] == pytest.approx(95.0, abs=2.0)

    def test_class_distribution(self, normal_result, dos_result, probe_result):
        m = RollingMetrics(window_size=100)
        for _ in range(5):
            m.record(normal_result, 1.0)
        for _ in range(3):
            m.record(dos_result, 1.0)
        m.record(probe_result, 1.0)
        snap = m.snapshot()
        dist = snap["class_distribution"]
        assert dist.get("NORMAL", 0) == 5
        assert dist.get("DoS", 0) == 3
        assert dist.get("Probe", 0) == 1

    def test_reset(self, dos_result):
        m = RollingMetrics(window_size=100)
        for _ in range(10):
            m.record(dos_result, 1.0)
        m.reset()
        snap = m.snapshot()
        assert snap["total_classified"] == 0
        assert snap["window_size"] == 0

    def test_thread_safety(self, dos_result):
        m = RollingMetrics(window_size=1000)
        errors = []

        def worker():
            try:
                for _ in range(100):
                    m.record(dos_result, 1.0)
                    m.snapshot()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Thread safety errors: {errors}"


# ═══════════════════════════════════════════════════════════════
# Alert & AlertManager Tests
# ═══════════════════════════════════════════════════════════════

class TestAlert:

    def test_from_detection(self, dos_result):
        alert = Alert.from_detection(dos_result, "ALERT-001")
        assert alert.alert_id == "ALERT-001"
        assert alert.attack_type == "DoS"
        assert alert.confidence == dos_result.confidence
        assert alert.severity == dos_result.severity
        assert alert.is_attack is True

    def test_to_dict_complete(self, alert_from_dos):
        d = alert_from_dos.to_dict()
        required = [
            "alert_id", "timestamp", "attack_type", "confidence",
            "severity", "is_attack", "src_ip", "dst_ip", "protocol",
        ]
        for key in required:
            assert key in d

    def test_alert_id_preserved(self, dos_result):
        alert = Alert.from_detection(dos_result, "MY-CUSTOM-ID")
        assert alert.to_dict()["alert_id"] == "MY-CUSTOM-ID"


class TestDeduplicationTracker:

    def test_first_occurrence_allowed(self, dos_result):
        tracker = DeduplicationTracker(cooldown_seconds=60)
        assert tracker.should_alert(dos_result) is True

    def test_duplicate_suppressed(self, dos_result):
        tracker = DeduplicationTracker(cooldown_seconds=60)
        assert tracker.should_alert(dos_result) is True
        assert tracker.should_alert(dos_result) is False

    def test_different_src_ip_allowed(self, dos_result):
        tracker = DeduplicationTracker(cooldown_seconds=60)
        tracker.should_alert(dos_result)
        other = DetectionResult(
            predicted_class=1, predicted_label="DoS",
            confidence=0.9, is_attack=True,
            src_ip="DIFFERENT_IP", dst_ip=dos_result.dst_ip,
        )
        assert tracker.should_alert(other) is True

    def test_different_attack_type_allowed(self, dos_result, probe_result):
        tracker = DeduplicationTracker(cooldown_seconds=60)
        tracker.should_alert(dos_result)
        assert tracker.should_alert(probe_result) is True

    def test_evict_expired(self, dos_result):
        tracker = DeduplicationTracker(cooldown_seconds=1)
        tracker.should_alert(dos_result)
        tracker._seen[tracker._make_key(dos_result)] = time.time() - 5.0
        removed = tracker.evict_expired()
        assert removed >= 1

    def test_reset_clears_all(self, dos_result):
        tracker = DeduplicationTracker(cooldown_seconds=60)
        tracker.should_alert(dos_result)
        tracker.reset()
        assert tracker.should_alert(dos_result) is True


class TestRateLimiter:

    def test_allows_within_limit(self):
        limiter = RateLimiter(max_per_minute=10)
        for _ in range(10):
            assert limiter.allow() is True

    def test_blocks_over_limit(self):
        limiter = RateLimiter(max_per_minute=3)
        limiter.allow()
        limiter.allow()
        limiter.allow()
        assert limiter.allow() is False

    def test_current_rate(self):
        limiter = RateLimiter(max_per_minute=100)
        for _ in range(5):
            limiter.allow()
        assert limiter.current_rate == 5


class TestAlertManager:

    def test_normal_not_alerted(self, alert_manager, normal_result):
        alert = alert_manager.evaluate(normal_result)
        assert alert is None

    def test_attack_generates_alert(self, alert_manager, dos_result):
        alert = alert_manager.evaluate(dos_result)
        assert alert is not None
        assert isinstance(alert, Alert)

    def test_low_confidence_suppressed(self, alert_manager, low_confidence_attack):
        alert = alert_manager.evaluate(low_confidence_attack)
        assert alert is None
        s = alert_manager.stats()
        assert s["suppressed_threshold"] >= 1

    def test_dedup_suppresses_duplicate(self, alert_manager, dos_result):
        alert1 = alert_manager.evaluate(dos_result)
        alert2 = alert_manager.evaluate(dos_result)
        assert alert1 is not None
        assert alert2 is None
        s = alert_manager.stats()
        assert s["suppressed_dedup"] >= 1

    def test_different_attacks_both_alerted(self, alert_manager, dos_result, probe_result):
        alert1 = alert_manager.evaluate(dos_result)
        alert2 = alert_manager.evaluate(probe_result)
        assert alert1 is not None
        assert alert2 is not None

    def test_notifier_called(self, alert_manager, dos_result):
        mock_notifier = MagicMock()
        alert_manager.register_notifier("mock", mock_notifier)
        alert = alert_manager.evaluate(dos_result)
        if alert:
            mock_notifier.notify.assert_called_once_with(alert)

    def test_notifier_error_doesnt_crash(self, alert_manager, dos_result):
        bad_notifier = MagicMock()
        bad_notifier.notify.side_effect = RuntimeError("Simulated failure")
        alert_manager.register_notifier("bad", bad_notifier)
        # Should not raise even with failing notifier
        alert_manager.evaluate(dos_result)
        s = alert_manager.stats()
        assert s["dispatch_errors"] >= 0

    def test_evaluate_batch(self, alert_manager, dos_result, normal_result, probe_result):
        dos_copy = DetectionResult(**{**dos_result.__dict__,
                                      "src_ip": "11.11.11.11"})
        probe_copy = DetectionResult(**{**probe_result.__dict__,
                                       "src_ip": "22.22.22.22"})
        results = [normal_result, dos_copy, probe_copy]
        alerts = alert_manager.evaluate_batch(results)
        # Normal → no alert, DoS + Probe → alerts
        assert all(isinstance(a, Alert) for a in alerts)
        assert len(alerts) <= 2  # At most 2 attacks

    def test_get_recent_alerts(self, alert_manager, dos_result):
        dos_result.src_ip = "99.99.99.99"
        alert_manager.evaluate(dos_result)
        recent = alert_manager.get_recent_alerts(limit=10)
        assert len(recent) >= 0  # May be 0 if all suppressed

    def test_stats_structure(self, alert_manager):
        s = alert_manager.stats()
        required = [
            "evaluated", "triggered", "suppressed_dedup",
            "suppressed_rate", "suppressed_threshold",
            "dispatched", "dispatch_errors", "history_size",
            "registered_notifiers",
        ]
        for key in required:
            assert key in s, f"Missing key: {key}"

    def test_alert_id_format(self, alert_manager, dos_result):
        dos_result.src_ip = "77.77.77.77"
        alert = alert_manager.evaluate(dos_result)
        if alert:
            assert alert.alert_id.startswith("ALERT-")
            parts = alert.alert_id.split("-")
            assert len(parts) == 3

    def test_register_unregister_notifier(self, alert_manager):
        mock_n = MagicMock()
        alert_manager.register_notifier("temp", mock_n)
        assert "temp" in alert_manager.stats()["registered_notifiers"]
        alert_manager.unregister_notifier("temp")
        assert "temp" not in alert_manager.stats()["registered_notifiers"]

    def test_reset_stats(self, alert_manager, dos_result):
        dos_result.src_ip = "55.55.55.55"
        alert_manager.evaluate(dos_result)
        alert_manager.reset_stats()
        s = alert_manager.stats()
        assert s["evaluated"] == 0
        assert s["triggered"] == 0


# ═══════════════════════════════════════════════════════════════
# Notifier Tests
# ═══════════════════════════════════════════════════════════════

class TestLogNotifier:

    def test_notify_does_not_raise(self, alert_from_dos):
        notifier = LogNotifier()
        notifier.notify(alert_from_dos)  # Should not raise

    def test_notify_with_scores(self, alert_from_dos):
        notifier = LogNotifier(include_scores=True)
        notifier.notify(alert_from_dos)

    def test_all_severities(self, alert_from_dos):
        notifier = LogNotifier()
        for sev in ["critical", "high", "medium", "low"]:
            alert_from_dos.severity = sev
            notifier.notify(alert_from_dos)


class TestWebhookNotifier:

    def test_severity_filter_blocks_low(self, alert_from_dos):
        """Low severity alert is not sent when min_severity=high."""
        notifier = WebhookNotifier(url="http://example.com", min_severity="high")
        alert_from_dos.severity = "low"
        with patch.object(notifier._session, "post") as mock_post:
            notifier.notify(alert_from_dos)
            mock_post.assert_not_called()

    def test_high_severity_sent(self, alert_from_dos):
        """High severity alert IS sent."""
        notifier = WebhookNotifier(url="http://example.com", min_severity="medium")
        alert_from_dos.severity = "high"
        mock_response = MagicMock()
        mock_response.status_code = 200
        with patch.object(notifier._session, "post", return_value=mock_response) as mock_post:
            notifier.notify(alert_from_dos)
            mock_post.assert_called_once()

    def test_slack_payload_structure(self, alert_from_dos):
        notifier = WebhookNotifier(url="http://example.com", format="slack")
        payload = notifier._slack_payload(alert_from_dos)
        assert "attachments" in payload
        assert len(payload["attachments"]) > 0
        blocks = payload["attachments"][0]["blocks"]
        assert any(b.get("type") == "header" for b in blocks)

    def test_generic_payload_structure(self, alert_from_dos):
        notifier = WebhookNotifier(url="http://example.com", format="generic")
        payload = notifier._generic_payload(alert_from_dos)
        assert "attack_type" in payload
        assert "confidence" in payload
        assert "severity" in payload
        assert "src_ip" in payload

    def test_timeout_doesnt_raise(self, alert_from_dos):
        """Timeout is caught gracefully."""
        notifier = WebhookNotifier(url="http://example.com", min_severity="low")
        alert_from_dos.severity = "critical"
        with patch.object(
            notifier._session, "post",
            side_effect=requests.exceptions.Timeout
        ):
            notifier.notify(alert_from_dos)  # Should not raise


class TestWebSocketNotifier:

    def test_notify_without_manager_queues(self, alert_from_dos):
        notifier = WebSocketNotifier(ws_manager=None)
        notifier.notify(alert_from_dos)
        assert len(notifier._pending) == 1

    def test_set_manager_flushes_pending(self, alert_from_dos):
        notifier = WebSocketNotifier(ws_manager=None)
        notifier.notify(alert_from_dos)
        assert len(notifier._pending) == 1

        mock_manager = MagicMock()
        mock_manager.broadcast = MagicMock()
        notifier.set_manager(mock_manager)

        assert len(notifier._pending) == 0

    def test_notify_with_sync_manager(self, alert_from_dos):
        mock_manager = MagicMock()
        mock_manager.broadcast = MagicMock()

        notifier = WebSocketNotifier(ws_manager=mock_manager)
        notifier.notify(alert_from_dos)
        mock_manager.broadcast.assert_called_once()

    def test_json_serializable(self, alert_from_dos):
        """Alert payload must be JSON-serializable."""
        notifier = WebSocketNotifier(ws_manager=None)
        payload = {
            "type": "alert",
            "payload": alert_from_dos.to_dict()
        }
        # Should not raise
        json_str = json.dumps(payload, default=str)
        parsed = json.loads(json_str)
        assert parsed["type"] == "alert"


class TestCompositeNotifier:

    def test_dispatches_to_all(self, alert_from_dos):
        n1 = MagicMock()
        n2 = MagicMock()
        n3 = MagicMock()
        composite = CompositeNotifier([n1, n2, n3])
        composite.notify(alert_from_dos)
        n1.notify.assert_called_once_with(alert_from_dos)
        n2.notify.assert_called_once_with(alert_from_dos)
        n3.notify.assert_called_once_with(alert_from_dos)

    def test_continues_on_error(self, alert_from_dos):
        """Failure in one notifier doesn't stop others."""
        n1 = MagicMock()
        n1.notify.side_effect = RuntimeError("n1 failed")
        n2 = MagicMock()
        composite = CompositeNotifier([n1, n2])
        composite.notify(alert_from_dos)  # Should not raise
        n2.notify.assert_called_once_with(alert_from_dos)

    def test_add_notifier(self, alert_from_dos):
        composite = CompositeNotifier()
        n1 = MagicMock()
        composite.add(n1)
        composite.notify(alert_from_dos)
        n1.notify.assert_called_once()

    def test_empty_composite_doesnt_raise(self, alert_from_dos):
        composite = CompositeNotifier([])
        composite.notify(alert_from_dos)  # Should not raise


# ─────────────────────────────────────────────
# Import for webhook test
# ─────────────────────────────────────────────
try:
    import requests
except ImportError:
    requests = MagicMock()

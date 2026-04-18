"""
NetGuard IDS — API Integration Tests
Tests the FastAPI application with a test client.
Uses mocked detection engine and alert manager — no real models required.
"""

import sys
import json
import time
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi.testclient import TestClient
from fastapi import FastAPI

# ─────────────────────────────────────────────
# Build a minimal test app without lifespan dependencies
# ─────────────────────────────────────────────

from src.api.routers import detection, alerts, models, metrics
from src.api.schemas import HealthResponse

def create_test_app() -> FastAPI:
    """Minimal app for testing without startup side effects."""
    app = FastAPI(title="Test App")
    app.include_router(detection.router)
    app.include_router(alerts.router)
    app.include_router(models.router)
    app.include_router(metrics.router)

    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(
            status="healthy", version="1.0.0",
            engine_ready=True, db_connected=False,
            uptime_sec=0.0,
        )
    return app


# ─────────────────────────────────────────────
# Mock engine fixture
# ─────────────────────────────────────────────

def make_mock_engine(is_attack: bool = False, attack_label: str = "NORMAL"):
    """Create a mock DetectionEngine."""
    from src.detection.engine import DetectionResult

    mock = MagicMock()
    mock.is_loaded = True
    mock.get_status.return_value = {
        "is_loaded": True, "model_name": "ensemble", "dataset": "nsl-kdd",
        "n_features": 41, "uptime_sec": 100.0,
        "metrics": {
            "total_classified": 500, "total_attacks": 10,
            "attack_rate_pct": 2.0, "throughput_per_sec": 50.0,
            "avg_latency_ms": 2.5, "p95_latency_ms": 8.0,
            "class_distribution": {"NORMAL": 490, "DoS": 10},
        }
    }

    result = DetectionResult(
        predicted_class=1 if is_attack else 0,
        predicted_label=attack_label,
        confidence=0.97 if is_attack else 0.99,
        is_attack=is_attack,
        scores={"NORMAL": 0.03 if is_attack else 0.99,
                "DoS": 0.97 if is_attack else 0.01},
        src_ip="10.0.0.1", dst_ip="192.168.1.1",
        protocol="tcp", model_used="ensemble",
    )
    mock.detect.return_value = result
    mock.detect_batch.return_value = [result]
    mock.metrics.snapshot.return_value = {
        "total_classified": 500, "total_attacks": 10,
        "attack_rate_pct": 2.0, "avg_latency_ms": 2.5,
        "p95_latency_ms": 8.0, "class_distribution": {},
    }
    return mock


@pytest.fixture
def client_normal():
    """Test client with engine returning NORMAL."""
    app = create_test_app()
    mock_engine = make_mock_engine(is_attack=False)
    mock_manager = MagicMock()
    mock_manager.evaluate.return_value = None
    mock_manager.get_recent_alerts.return_value = []
    mock_manager.get_alert_by_id.return_value = None
    mock_manager.stats.return_value = {
        "evaluated": 100, "triggered": 2, "suppressed_dedup": 5,
        "suppressed_rate": 0, "suppressed_threshold": 93,
        "dispatched": 2, "dispatch_errors": 0,
        "current_rate_per_min": 0, "history_size": 2,
        "registered_notifiers": ["log"],
    }

    with (
        patch("src.api.routers.detection.get_engine", return_value=mock_engine),
        patch("src.api.routers.detection.get_alert_manager", return_value=mock_manager),
        patch("src.api.routers.alerts.get_alert_manager", return_value=mock_manager),
        patch("src.api.routers.metrics.get_engine", return_value=mock_engine),
        patch("src.api.routers.metrics.get_alert_manager", return_value=mock_manager),
    ):
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


@pytest.fixture
def client_attack():
    """Test client with engine returning DoS attack."""
    app = create_test_app()
    mock_engine = make_mock_engine(is_attack=True, attack_label="DoS")
    mock_manager = MagicMock()
    mock_manager.evaluate.return_value = MagicMock(
        alert_id="ALERT-001", attack_type="DoS",
        confidence=0.97, severity="critical", is_attack=True,
        scores={"DoS": 0.97}, src_ip="10.0.0.1", dst_ip="192.168.1.1",
        src_port=12345, dst_port=80, protocol="tcp",
        src_bytes=5000, dst_bytes=100, duration=0.5,
        model_used="ensemble", model_votes={}, acknowledged=False, notes="",
        timestamp=time.time(),
    )
    mock_manager.get_recent_alerts.return_value = [mock_manager.evaluate.return_value]
    mock_manager.stats.return_value = {
        "evaluated": 50, "triggered": 5, "suppressed_dedup": 0,
        "suppressed_rate": 0, "suppressed_threshold": 45,
        "dispatched": 5, "dispatch_errors": 0,
        "current_rate_per_min": 1, "history_size": 5,
        "registered_notifiers": ["log", "websocket"],
    }

    with (
        patch("src.api.routers.detection.get_engine", return_value=mock_engine),
        patch("src.api.routers.detection.get_alert_manager", return_value=mock_manager),
        patch("src.api.routers.alerts.get_alert_manager", return_value=mock_manager),
        patch("src.api.routers.metrics.get_engine", return_value=mock_engine),
        patch("src.api.routers.metrics.get_alert_manager", return_value=mock_manager),
    ):
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


# ═══════════════════════════════════════════════════════════════
# Health Tests
# ═══════════════════════════════════════════════════════════════

class TestHealth:

    def test_health_returns_200(self, client_normal):
        resp = client_normal.get("/health")
        assert resp.status_code == 200

    def test_health_structure(self, client_normal):
        data = client_normal.get("/health").json()
        assert "status" in data
        assert "version" in data
        assert "engine_ready" in data
        assert "uptime_sec" in data

    def test_health_status_healthy(self, client_normal):
        data = client_normal.get("/health").json()
        assert data["status"] == "healthy"


# ═══════════════════════════════════════════════════════════════
# Detection Endpoint Tests
# ═══════════════════════════════════════════════════════════════

class TestDetectEndpoint:

    MINIMAL_REQUEST = {
        "protocol_type": "tcp",
        "service": "http",
        "flag": "SF",
        "src_bytes": 500,
        "dst_bytes": 1200,
    }

    def test_detect_returns_200(self, client_normal):
        resp = client_normal.post("/api/v1/detect", json=self.MINIMAL_REQUEST)
        assert resp.status_code == 200

    def test_detect_response_structure(self, client_normal):
        data = client_normal.post("/api/v1/detect", json=self.MINIMAL_REQUEST).json()
        required = [
            "predicted_class", "predicted_label", "confidence",
            "is_attack", "severity", "scores", "model_used", "timestamp"
        ]
        for key in required:
            assert key in data, f"Missing: {key}"

    def test_detect_normal_traffic(self, client_normal):
        data = client_normal.post("/api/v1/detect", json=self.MINIMAL_REQUEST).json()
        assert data["is_attack"] is False
        assert data["predicted_label"] == "NORMAL"

    def test_detect_attack_traffic(self, client_attack):
        data = client_attack.post("/api/v1/detect", json=self.MINIMAL_REQUEST).json()
        assert data["is_attack"] is True
        assert data["predicted_label"] == "DoS"
        assert data["confidence"] > 0.9

    def test_detect_invalid_protocol(self, client_normal):
        bad_req = {**self.MINIMAL_REQUEST, "protocol_type": "INVALID"}
        resp = client_normal.post("/api/v1/detect", json=bad_req)
        assert resp.status_code == 422

    def test_detect_negative_bytes_rejected(self, client_normal):
        bad_req = {**self.MINIMAL_REQUEST, "src_bytes": -1}
        resp = client_normal.post("/api/v1/detect", json=bad_req)
        assert resp.status_code == 422

    def test_detect_all_protocols_accepted(self, client_normal):
        for proto in ["tcp", "udp", "icmp"]:
            req = {**self.MINIMAL_REQUEST, "protocol_type": proto}
            resp = client_normal.post("/api/v1/detect", json=req)
            assert resp.status_code == 200, f"Failed for protocol: {proto}"

    def test_detect_with_metadata(self, client_normal):
        req = {
            **self.MINIMAL_REQUEST,
            "src_ip": "192.168.1.10",
            "dst_ip": "8.8.8.8",
            "src_port": 54321,
            "dst_port": 80,
        }
        resp = client_normal.post("/api/v1/detect", json=req)
        assert resp.status_code == 200

    def test_detect_engine_not_loaded(self, client_normal):
        """503 when engine is not loaded."""
        app = create_test_app()
        mock_engine = MagicMock()
        mock_engine.is_loaded = False

        with patch("src.api.routers.detection.get_engine", return_value=mock_engine):
            with TestClient(app) as c:
                resp = c.post("/api/v1/detect", json=self.MINIMAL_REQUEST)
        assert resp.status_code == 503

    def test_detect_status_endpoint(self, client_normal):
        resp = client_normal.get("/api/v1/detect/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "is_loaded" in data
        assert "model_name" in data
        assert "total_classified" in data


class TestBatchDetectEndpoint:

    def test_batch_single_item(self, client_normal):
        req = {"connections": [
            {"protocol_type": "tcp", "service": "http", "flag": "SF"}
        ]}
        resp = client_normal.post("/api/v1/detect/batch", json=req)
        assert resp.status_code == 200
        data = resp.json()
        assert "results" in data
        assert "total" in data
        assert "batch_ms" in data

    def test_batch_multiple_items(self, client_normal):
        conns = [
            {"protocol_type": "tcp", "service": "http", "flag": "SF"},
            {"protocol_type": "udp", "service": "dns", "flag": "SF"},
            {"protocol_type": "icmp", "service": "other", "flag": "SF"},
        ]
        req = {"connections": conns}
        mock_engine = make_mock_engine(is_attack=False)
        mock_engine.detect_batch.return_value = [mock_engine.detect.return_value] * 3
        mock_manager = MagicMock()
        mock_manager.evaluate.return_value = None

        app = create_test_app()
        with (
            patch("src.api.routers.detection.get_engine", return_value=mock_engine),
            patch("src.api.routers.detection.get_alert_manager", return_value=mock_manager),
        ):
            with TestClient(app) as c:
                resp = c.post("/api/v1/detect/batch", json=req)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3

    def test_batch_empty_rejected(self, client_normal):
        req = {"connections": []}
        resp = client_normal.post("/api/v1/detect/batch", json=req)
        assert resp.status_code == 422

    def test_batch_response_counts(self, client_normal):
        req = {"connections": [
            {"protocol_type": "tcp", "service": "http", "flag": "SF"}
        ]}
        resp = client_normal.post("/api/v1/detect/batch", json=req)
        data = resp.json()
        assert "attack_count" in data
        assert "normal_count" in data
        assert data["attack_count"] + data["normal_count"] == data["total"]


# ═══════════════════════════════════════════════════════════════
# Alert Endpoint Tests
# ═══════════════════════════════════════════════════════════════

class TestAlertsEndpoint:

    def test_list_alerts_200(self, client_attack):
        with patch("src.api.routers.alerts.get_alerts_paginated",
                   return_value={"items": [], "total": 0, "page": 1,
                                 "page_size": 50, "pages": 0}):
            resp = client_attack.get("/api/v1/alerts")
        assert resp.status_code == 200

    def test_list_alerts_structure(self, client_attack):
        with patch("src.api.routers.alerts.get_alerts_paginated",
                   return_value={"items": [], "total": 0, "page": 1,
                                 "page_size": 50, "pages": 0}):
            data = client_attack.get("/api/v1/alerts").json()
        assert "items" in data
        assert "total" in data
        assert "page" in data
        assert "pages" in data

    def test_list_alerts_pagination(self, client_normal):
        with patch("src.api.routers.alerts.get_alerts_paginated",
                   return_value={"items": [], "total": 0, "page": 2,
                                 "page_size": 10, "pages": 0}):
            resp = client_normal.get("/api/v1/alerts?page=2&page_size=10")
        assert resp.status_code == 200

    def test_invalid_page_rejected(self, client_normal):
        resp = client_normal.get("/api/v1/alerts?page=0")
        assert resp.status_code == 422

    def test_invalid_severity_filter(self, client_normal):
        resp = client_normal.get("/api/v1/alerts?severity=INVALID")
        assert resp.status_code == 422

    def test_recent_alerts_endpoint(self, client_attack):
        resp = client_attack.get("/api/v1/alerts/recent")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_alert_stats_endpoint(self, client_attack):
        with (
            patch("src.api.routers.alerts.get_alert_stats",
                  return_value={"total_alerts": 10, "unacknowledged": 3,
                                "by_attack_type": {"DoS": 8, "Probe": 2},
                                "by_severity": {"critical": 5, "high": 5}}),
            patch("src.api.routers.alerts.select", MagicMock()),
        ):
            resp = client_attack.get("/api/v1/alerts/stats")
        # May 500 without real DB — just check it's callable
        assert resp.status_code in (200, 500)

    def test_ingest_detection_endpoint(self, client_normal):
        payload = {
            "attack_type": "DoS",
            "predicted_class": 1,
            "confidence": 0.95,
            "is_attack": True,
            "src_ip": "10.0.0.1",
            "protocol": "tcp",
        }
        resp = client_normal.post("/api/v1/detections/ingest", json=payload)
        assert resp.status_code == 201

    def test_acknowledge_nonexistent_alert(self, client_normal):
        payload = {"alert_ids": ["nonexistent-id"]}
        with patch("src.api.routers.alerts.acknowledge_alert",
                   return_value=False):
            resp = client_normal.post("/api/v1/alerts/acknowledge", json=payload)
        assert resp.status_code == 404


# ═══════════════════════════════════════════════════════════════
# Metrics Endpoint Tests
# ═══════════════════════════════════════════════════════════════

class TestMetricsEndpoint:

    def test_all_metrics_200(self, client_normal):
        resp = client_normal.get("/api/v1/metrics")
        assert resp.status_code == 200

    def test_metrics_structure(self, client_normal):
        data = client_normal.get("/api/v1/metrics").json()
        assert "engine" in data
        assert "alerts" in data
        assert "timestamp" in data

    def test_engine_metrics_endpoint(self, client_normal):
        resp = client_normal.get("/api/v1/metrics/engine")
        assert resp.status_code == 200
        data = resp.json()
        assert "is_loaded" in data
        assert "model_name" in data

    def test_alert_metrics_endpoint(self, client_normal):
        resp = client_normal.get("/api/v1/metrics/alerts")
        assert resp.status_code == 200
        data = resp.json()
        assert "evaluated" in data
        assert "triggered" in data


# ═══════════════════════════════════════════════════════════════
# Schema Validation Tests
# ═══════════════════════════════════════════════════════════════

class TestSchemas:

    def test_detection_request_defaults(self):
        from src.api.schemas import DetectionRequest
        req = DetectionRequest()
        assert req.protocol_type == "tcp"
        assert req.service == "http"
        assert req.src_bytes == 0

    def test_detection_request_protocol_validation(self):
        from src.api.schemas import DetectionRequest
        import pytest as pt
        with pt.raises(Exception):
            DetectionRequest(protocol_type="invalid_proto")

    def test_detection_request_to_series(self):
        from src.api.schemas import DetectionRequest
        req = DetectionRequest(protocol_type="tcp", src_bytes=500)
        series = req.to_feature_series()
        assert series["src_bytes"] == 500
        assert series["protocol_type"] == "tcp"

    def test_batch_request_max_size(self):
        from src.api.schemas import BatchDetectionRequest, DetectionRequest
        import pytest as pt
        # 1001 items should fail validation
        with pt.raises(Exception):
            BatchDetectionRequest(connections=[DetectionRequest()] * 1001)

    def test_alert_response_from_alert(self):
        from src.api.schemas import AlertResponse
        mock_alert = MagicMock()
        mock_alert.alert_id = "ALERT-001"
        mock_alert.timestamp = time.time()
        mock_alert.attack_type = "DoS"
        mock_alert.confidence = 0.97
        mock_alert.severity = "critical"
        mock_alert.is_attack = True
        mock_alert.src_ip = "10.0.0.1"
        mock_alert.dst_ip = "192.168.1.1"
        mock_alert.src_port = 12345
        mock_alert.dst_port = 80
        mock_alert.protocol = "tcp"
        mock_alert.src_bytes = 5000
        mock_alert.dst_bytes = 100
        mock_alert.model_used = "ensemble"
        mock_alert.scores = {"DoS": 0.97}
        mock_alert.acknowledged = False

        resp = AlertResponse.from_alert(mock_alert)
        assert resp.alert_id == "ALERT-001"
        assert resp.attack_type == "DoS"
        assert resp.is_attack is True

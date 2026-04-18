"""
NetGuard IDS — Integration Smoke Tests
End-to-end pipeline verification:
  preprocessing → detection → alerts → API schemas

Runs entirely without real datasets, DB, or network access.
Designed to catch import errors and wiring issues quickly.

Usage:
    pytest tests/integration/test_smoke.py -v
    python tests/integration/test_smoke.py  # direct
"""

import sys
import time
import json
import threading
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# ═══════════════════════════════════════════════════════════════
# 1. Preprocessing smoke tests
# ═══════════════════════════════════════════════════════════════

class TestPreprocessingSmoke:

    def test_feature_names_41(self):
        from src.preprocessing.feature_extractor import FEATURE_NAMES
        assert len(FEATURE_NAMES) == 41

    def test_normalizer_fit_transform(self):
        from src.preprocessing.feature_extractor import FEATURE_NAMES
        from src.preprocessing.normalizer import FeatureNormalizer

        np.random.seed(0)
        n = 100
        df = pd.DataFrame(np.random.randn(n, 41), columns=FEATURE_NAMES)
        df["protocol_type"] = np.random.choice(["tcp", "udp"], n)
        df["service"]       = np.random.choice(["http", "ftp"], n)
        df["flag"]          = np.random.choice(["SF", "S0"], n)

        norm = FeatureNormalizer(scaler_type="standard")
        X = norm.fit_transform(df)
        assert X.shape[0] == n
        assert np.all(np.isfinite(X))
        assert norm.n_features > 0

    def test_build_feature_vector(self):
        from src.preprocessing.feature_extractor import build_feature_vector
        vec = build_feature_vector(protocol_type="tcp", src_bytes=500)
        assert vec["protocol_type"] == "tcp"
        assert vec["src_bytes"] == 500
        assert len(vec) == 41

    def test_label_map_consistent(self):
        from src.preprocessing.dataset_loader import UNIFIED_LABEL_MAP, LABEL_NAMES
        for name, idx in UNIFIED_LABEL_MAP.items():
            assert LABEL_NAMES[idx] == name, f"Round-trip failed: {name}"

    def test_normalizer_save_load(self, tmp_path):
        from src.preprocessing.feature_extractor import FEATURE_NAMES
        from src.preprocessing.normalizer import FeatureNormalizer

        df = pd.DataFrame(np.random.randn(50, 41), columns=FEATURE_NAMES)
        df["protocol_type"] = "tcp"
        df["service"] = "http"
        df["flag"] = "SF"

        norm = FeatureNormalizer()
        X1 = norm.fit_transform(df)

        path = str(tmp_path / "norm.pkl")
        norm.save(path)
        loaded = FeatureNormalizer.load(path)
        X2 = loaded.transform(df)
        np.testing.assert_array_almost_equal(X1, X2, decimal=5)


# ═══════════════════════════════════════════════════════════════
# 2. Detection engine smoke tests
# ═══════════════════════════════════════════════════════════════

class TestDetectionEngineSmoke:

    def test_detection_result_creation(self):
        from src.detection.engine import DetectionResult
        result = DetectionResult(
            predicted_class=1, predicted_label="DoS",
            confidence=0.97, is_attack=True,
            scores={"NORMAL": 0.03, "DoS": 0.97},
        )
        assert result.severity == "critical"
        assert result.is_attack is True
        assert result.attack_type == "DoS"

    def test_detection_result_to_dict(self):
        from src.detection.engine import DetectionResult
        r = DetectionResult(
            predicted_class=0, predicted_label="NORMAL",
            confidence=0.99, is_attack=False,
        )
        d = r.to_dict()
        assert d["predicted_label"] == "NORMAL"
        assert d["is_attack"] is False
        assert "scores" in d
        assert "timestamp" in d

    def test_rolling_metrics_thread_safe(self):
        from src.detection.engine import RollingMetrics, DetectionResult

        m = RollingMetrics(window_size=500)
        result = DetectionResult(
            predicted_class=1, predicted_label="DoS",
            confidence=0.9, is_attack=True,
        )
        errors = []

        def worker():
            try:
                for _ in range(50):
                    m.record(result, 2.0)
                    m.snapshot()
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Thread safety errors: {errors}"
        snap = m.snapshot()
        assert snap["total_classified"] == 200

    def test_engine_not_loaded_raises(self):
        from src.detection.engine import DetectionEngine
        engine = DetectionEngine()
        import pandas as pd
        from src.preprocessing.feature_extractor import FEATURE_NAMES, build_feature_vector
        with pytest.raises(RuntimeError, match="not loaded"):
            engine.detect(build_feature_vector())

    def test_engine_get_status_unloaded(self):
        from src.detection.engine import DetectionEngine
        engine = DetectionEngine()
        s = engine.get_status()
        assert s["is_loaded"] is False
        assert s["model_name"] == "none"

    def test_ensemble_predict_proba(self):
        from src.detection.ensemble import EnsembleModel

        n_classes = 5
        n_samples = 20

        mock_model = MagicMock()
        mock_model.is_trained = True

        def mock_proba(X):
            proba = np.random.dirichlet(np.ones(n_classes), size=len(X))
            return proba

        mock_model.predict_proba = mock_proba
        mock_model.predict = lambda X: np.argmax(mock_proba(X), axis=1)
        mock_model.get_feature_importance_dict = lambda: {}

        ensemble = EnsembleModel(n_classes=n_classes)
        ensemble.add_model("mock1", mock_model, weight=0.6)
        ensemble.add_model("mock2", mock_model, weight=0.4)

        X = np.random.randn(n_samples, 41)
        proba = ensemble.predict_proba(X)
        assert proba.shape == (n_samples, n_classes)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


# ═══════════════════════════════════════════════════════════════
# 3. Alert system smoke tests
# ═══════════════════════════════════════════════════════════════

class TestAlertSystemSmoke:

    def _make_manager(self):
        from src.alerts.alert_manager import AlertManager
        with patch("src.alerts.alert_manager.load_config") as mock_cfg:
            cfg = MagicMock()
            cfg.alerts.thresholds.critical = 0.95
            cfg.alerts.thresholds.high = 0.85
            cfg.alerts.thresholds.medium = 0.70
            cfg.alerts.cooldown_seconds = 60
            cfg.alerts.max_alerts_per_minute = 100
            mock_cfg.return_value = cfg
            return AlertManager()

    def test_normal_traffic_no_alert(self):
        from src.detection.engine import DetectionResult
        manager = self._make_manager()
        result = DetectionResult(
            predicted_class=0, predicted_label="NORMAL",
            confidence=0.99, is_attack=False,
        )
        alert = manager.evaluate(result)
        assert alert is None

    def test_attack_generates_alert(self):
        from src.detection.engine import DetectionResult
        manager = self._make_manager()
        result = DetectionResult(
            predicted_class=1, predicted_label="DoS",
            confidence=0.97, is_attack=True,
            src_ip="10.0.0.1", dst_ip="192.168.1.1",
        )
        alert = manager.evaluate(result)
        assert alert is not None
        assert alert.attack_type == "DoS"
        assert alert.severity == "critical"

    def test_dedup_suppresses_storm(self):
        from src.detection.engine import DetectionResult
        manager = self._make_manager()
        result = DetectionResult(
            predicted_class=1, predicted_label="DoS",
            confidence=0.97, is_attack=True,
            src_ip="10.0.0.1",
        )
        alerts = [manager.evaluate(result) for _ in range(5)]
        triggered = [a for a in alerts if a is not None]
        assert len(triggered) == 1  # Only first alert passes dedup

    def test_log_notifier_no_crash(self):
        from src.alerts.alert_manager import Alert
        from src.alerts.notifiers import LogNotifier
        alert = Alert(
            alert_id="TEST-001",
            attack_type="DoS",
            confidence=0.97,
            severity="critical",
            is_attack=True,
            src_ip="10.0.0.1",
        )
        notifier = LogNotifier()
        notifier.notify(alert)  # Must not raise

    def test_composite_notifier(self):
        from src.alerts.alert_manager import Alert
        from src.alerts.notifiers import CompositeNotifier
        n1, n2 = MagicMock(), MagicMock()
        composite = CompositeNotifier([n1, n2])
        alert = Alert(alert_id="A-001", attack_type="Probe",
                      confidence=0.88, severity="high", is_attack=True)
        composite.notify(alert)
        n1.notify.assert_called_once_with(alert)
        n2.notify.assert_called_once_with(alert)

    def test_alert_to_dict_json_serializable(self):
        from src.alerts.alert_manager import Alert
        alert = Alert(
            alert_id="JSON-001",
            attack_type="Malware",
            confidence=0.95,
            severity="critical",
            is_attack=True,
            scores={"NORMAL": 0.05, "Malware": 0.95},
            src_ip="192.168.1.50",
            timestamp=time.time(),
        )
        d = alert.to_dict()
        # Must be JSON serializable
        json_str = json.dumps(d, default=str)
        parsed = json.loads(json_str)
        assert parsed["attack_type"] == "Malware"


# ═══════════════════════════════════════════════════════════════
# 4. Capture system smoke tests
# ═══════════════════════════════════════════════════════════════

class TestCaptureSmoke:

    def test_packet_buffer_basic(self):
        from src.capture.packet_buffer import PacketBuffer, PacketEnvelope
        buf = PacketBuffer(maxlen=100, name="smoke")
        env = PacketEnvelope(packet=MagicMock(), packet_id=1, src_ip="1.1.1.1")
        assert buf.put(env) is True
        assert buf.qsize == 1
        got = buf.get(timeout=0.1)
        assert got is not None
        assert got.packet_id == 1

    def test_packet_buffer_overflow_drop_oldest(self):
        from src.capture.packet_buffer import PacketBuffer, PacketEnvelope
        buf = PacketBuffer(maxlen=3, overflow_policy="drop_oldest", name="overflow")
        for i in range(5):
            buf.put(PacketEnvelope(packet=MagicMock(), packet_id=i))
        assert buf.qsize == 3
        assert buf._stats["dropped_total"] == 2

    def test_packet_buffer_thread_safety(self):
        from src.capture.packet_buffer import PacketBuffer, PacketEnvelope
        buf = PacketBuffer(maxlen=1000, name="threads")
        put_count = [0]
        errors = []

        def producer():
            for i in range(100):
                buf.put(PacketEnvelope(packet=MagicMock(), packet_id=i))
                put_count[0] += 1

        def consumer():
            for _ in range(20):
                buf.get_batch(max_size=10, timeout=0.05)

        threads = [threading.Thread(target=producer) for _ in range(3)]
        threads += [threading.Thread(target=consumer) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert put_count[0] == 300


# ═══════════════════════════════════════════════════════════════
# 5. API schema smoke tests
# ═══════════════════════════════════════════════════════════════

class TestAPISchemaSmoke:

    def test_detection_request_defaults(self):
        from src.api.schemas import DetectionRequest
        req = DetectionRequest()
        assert req.protocol_type == "tcp"
        assert req.src_bytes == 0
        assert req.flag == "SF"

    def test_detection_request_protocol_validation(self):
        from src.api.schemas import DetectionRequest
        with pytest.raises(Exception):
            DetectionRequest(protocol_type="INVALID")

    def test_detection_request_to_series(self):
        from src.api.schemas import DetectionRequest
        req = DetectionRequest(
            protocol_type="udp", service="dns",
            src_bytes=100, dst_bytes=200,
        )
        series = req.to_feature_series()
        assert series["protocol_type"] == "udp"
        assert series["src_bytes"] == 100

    def test_batch_request_size_validation(self):
        from src.api.schemas import BatchDetectionRequest, DetectionRequest
        with pytest.raises(Exception):
            BatchDetectionRequest(connections=[])  # empty not allowed

    def test_alert_response_from_mock(self):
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
        assert resp.attack_type == "DoS"
        d = resp.model_dump()
        # JSON serializable
        json.dumps(d, default=str)

    def test_ws_manager_status(self):
        from src.api.websocket import WebSocketManager
        manager = WebSocketManager()
        s = manager.status()
        assert "active_connections" in s
        assert s["active_connections"] == 0

    def test_detection_response_schema(self):
        from src.api.schemas import DetectionResponse
        resp = DetectionResponse(
            predicted_class=1,
            predicted_label="DoS",
            confidence=0.97,
            is_attack=True,
            severity="critical",
            scores={"NORMAL": 0.03, "DoS": 0.97},
            model_used="ensemble",
            timestamp=time.time(),
        )
        d = resp.model_dump()
        assert d["is_attack"] is True
        assert d["severity"] == "critical"


# ═══════════════════════════════════════════════════════════════
# 6. Full pipeline smoke (no real model)
# ═══════════════════════════════════════════════════════════════

class TestFullPipelineSmoke:
    """
    Simulates the complete data flow:
    Feature Vector → Normalize → (Mock) Classify → Alert Evaluate → Alert Dict
    """

    def test_pipeline_normal_traffic(self):
        from src.preprocessing.feature_extractor import FEATURE_NAMES, build_feature_vector
        from src.preprocessing.normalizer import FeatureNormalizer
        from src.detection.engine import DetectionResult
        from src.alerts.alert_manager import AlertManager
        from unittest.mock import patch

        # 1. Build feature vector
        features = build_feature_vector(
            protocol_type="tcp", service="http",
            src_bytes=500, dst_bytes=1200, flag="SF",
        )
        assert len(features) == 41

        # 2. Normalize
        train_df = pd.DataFrame(
            np.random.randn(50, 41), columns=FEATURE_NAMES
        )
        train_df["protocol_type"] = "tcp"
        train_df["service"] = "http"
        train_df["flag"] = "SF"

        normalizer = FeatureNormalizer()
        normalizer.fit(train_df)
        X = normalizer.transform(features.to_frame().T)
        assert X.shape == (1, normalizer.n_features)

        # 3. Mock classification → NORMAL
        result = DetectionResult(
            predicted_class=0, predicted_label="NORMAL",
            confidence=0.99, is_attack=False,
            scores={"NORMAL": 0.99, "DoS": 0.01},
        )
        assert result.is_attack is False

        # 4. Alert evaluation — should produce no alert
        with patch("src.alerts.alert_manager.load_config") as mock_cfg:
            cfg = MagicMock()
            cfg.alerts.thresholds.critical = 0.95
            cfg.alerts.thresholds.high = 0.85
            cfg.alerts.thresholds.medium = 0.70
            cfg.alerts.cooldown_seconds = 60
            cfg.alerts.max_alerts_per_minute = 100
            mock_cfg.return_value = cfg
            manager = AlertManager()

        alert = manager.evaluate(result)
        assert alert is None

    def test_pipeline_dos_attack(self):
        from src.preprocessing.feature_extractor import FEATURE_NAMES, build_feature_vector
        from src.detection.engine import DetectionResult
        from src.alerts.alert_manager import AlertManager
        from src.alerts.notifiers import LogNotifier
        from unittest.mock import patch

        # DoS signature: high src_bytes, SYN flag, many connections
        features = build_feature_vector(
            protocol_type="tcp", service="http",
            src_bytes=50000, dst_bytes=100,
            flag="S0", count=500, serror_rate=0.99,
        )

        # Mock result
        result = DetectionResult(
            predicted_class=1, predicted_label="DoS",
            confidence=0.97, is_attack=True,
            scores={"NORMAL": 0.02, "DoS": 0.97, "Probe": 0.01},
            src_ip="10.0.0.5", dst_ip="192.168.1.100",
            protocol="tcp", src_bytes=50000,
        )
        assert result.is_attack is True
        assert result.severity == "critical"

        # Alert evaluation
        notifier_calls = []
        log_notifier = LogNotifier()

        with patch("src.alerts.alert_manager.load_config") as mock_cfg:
            cfg = MagicMock()
            cfg.alerts.thresholds.critical = 0.95
            cfg.alerts.thresholds.high = 0.85
            cfg.alerts.thresholds.medium = 0.70
            cfg.alerts.cooldown_seconds = 60
            cfg.alerts.max_alerts_per_minute = 100
            mock_cfg.return_value = cfg
            manager = AlertManager()

        manager.register_notifier("log", log_notifier)
        alert = manager.evaluate(result)

        assert alert is not None
        assert alert.attack_type == "DoS"
        assert alert.severity == "critical"

        # Serialize
        d = alert.to_dict()
        json_str = json.dumps(d, default=str)
        parsed = json.loads(json_str)
        assert parsed["attack_type"] == "DoS"


# ─────────────────────────────────────────────
# Direct runner (no pytest needed)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import traceback

    test_classes = [
        TestPreprocessingSmoke,
        TestDetectionEngineSmoke,
        TestAlertSystemSmoke,
        TestCaptureSmoke,
        TestAPISchemaSmoke,
        TestFullPipelineSmoke,
    ]

    passed = 0
    failed = 0
    errors_list = []

    print("\n" + "=" * 60)
    print("NetGuard IDS — Integration Smoke Tests")
    print("=" * 60)

    for cls in test_classes:
        print(f"\n  {cls.__name__}")
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith("test_")]

        for method_name in methods:
            try:
                method = getattr(instance, method_name)

                # Handle methods needing tmp_path
                import inspect
                sig = inspect.signature(method)
                if "tmp_path" in sig.parameters:
                    import tempfile
                    with tempfile.TemporaryDirectory() as d:
                        method(Path(d))
                else:
                    method()

                print(f"    ✅ {method_name}")
                passed += 1
            except Exception as e:
                print(f"    ❌ {method_name}: {e}")
                errors_list.append((f"{cls.__name__}.{method_name}", str(e)))
                failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    if errors_list:
        print("\nFailures:")
        for name, err in errors_list:
            print(f"  {name}: {err}")
    else:
        print("✅ All smoke tests passed!")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)

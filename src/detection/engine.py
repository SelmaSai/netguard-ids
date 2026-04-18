"""
NetGuard IDS — Real-Time Detection Engine
Stateful inference engine that:
  1. Receives feature vectors (from live capture or API requests)
  2. Normalizes features using the fitted FeatureNormalizer
  3. Classifies via the active model (ensemble or single model)
  4. Emits DetectionResult objects consumed by the Alert Manager
  5. Maintains rolling metrics (throughput, attack rate, class distribution)

This module is the central hub — it is called by both the live capture
pipeline (src/capture/live_capture.py) and the REST API (src/api/routers/).

Thread safety:
    - DetectionEngine is designed to be a singleton shared across threads
    - Internal model inference is stateless (thread-safe after load)
    - Metrics are updated atomically with threading.Lock
"""

import time
import threading
import numpy as np
import pandas as pd
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from src.utils.logger import get_logger
from src.utils.config import load_config, ATTACK_CLASSES, LABEL_NAMES

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# Detection Result
# ─────────────────────────────────────────────

@dataclass
class DetectionResult:
    """
    Immutable output from the detection engine for a single connection.
    Passed to AlertManager for threshold evaluation and persistence.
    """
    # Core classification
    predicted_class:  int
    predicted_label:  str
    confidence:       float
    is_attack:        bool

    # Per-class probability scores
    scores: Dict[str, float] = field(default_factory=dict)

    # Traffic metadata
    src_ip:    str   = ""
    dst_ip:    str   = ""
    src_port:  int   = 0
    dst_port:  int   = 0
    protocol:  str   = ""
    duration:  float = 0.0
    src_bytes: int   = 0
    dst_bytes: int   = 0

    # Provenance
    timestamp:  float = field(default_factory=time.time)
    model_used: str   = "ensemble"
    packet_id:  int   = 0

    # Per-model votes (populated by ensemble)
    model_votes: Dict[str, Dict] = field(default_factory=dict)

    @property
    def severity(self) -> str:
        """Map confidence to alert severity."""
        if self.confidence >= 0.95:
            return "critical"
        if self.confidence >= 0.85:
            return "high"
        if self.confidence >= 0.70:
            return "medium"
        return "low"

    @property
    def attack_type(self) -> str:
        return self.predicted_label

    def to_dict(self) -> Dict:
        return {
            "predicted_class":  self.predicted_class,
            "predicted_label":  self.predicted_label,
            "confidence":       round(self.confidence, 4),
            "is_attack":        self.is_attack,
            "severity":         self.severity,
            "attack_type":      self.attack_type,
            "scores":           {k: round(v, 4) for k, v in self.scores.items()},
            "src_ip":           self.src_ip,
            "dst_ip":           self.dst_ip,
            "src_port":         self.src_port,
            "dst_port":         self.dst_port,
            "protocol":         self.protocol,
            "duration":         self.duration,
            "src_bytes":        self.src_bytes,
            "dst_bytes":        self.dst_bytes,
            "timestamp":        self.timestamp,
            "model_used":       self.model_used,
            "packet_id":        self.packet_id,
            "model_votes":      self.model_votes,
        }


# ─────────────────────────────────────────────
# Rolling metrics
# ─────────────────────────────────────────────

class RollingMetrics:
    """
    Thread-safe rolling window metrics for real-time monitoring.
    Tracks: throughput, attack rate, class distribution, latency.
    """

    def __init__(self, window_size: int = 1000):
        self._window = window_size
        self._lock = threading.Lock()
        self._results: Deque[DetectionResult] = deque(maxlen=window_size)
        self._latencies_ms: Deque[float] = deque(maxlen=window_size)
        self._total_classified: int = 0
        self._total_attacks: int = 0
        self._start_time: float = time.time()

    def record(self, result: DetectionResult, inference_ms: float) -> None:
        with self._lock:
            self._results.append(result)
            self._latencies_ms.append(inference_ms)
            self._total_classified += 1
            if result.is_attack:
                self._total_attacks += 1

    def snapshot(self) -> Dict:
        with self._lock:
            n = len(self._results)
            elapsed = time.time() - self._start_time

            if n == 0:
                return {
                    "window_size": 0,
                    "total_classified": self._total_classified,
                    "total_attacks": self._total_attacks,
                    "attack_rate_pct": 0.0,
                    "throughput_per_sec": 0.0,
                    "avg_latency_ms": 0.0,
                    "p95_latency_ms": 0.0,
                    "class_distribution": {},
                }

            attacks_in_window = sum(1 for r in self._results if r.is_attack)
            lat = list(self._latencies_ms)

            # Class distribution in window
            class_dist: Dict[str, int] = {}
            for r in self._results:
                class_dist[r.predicted_label] = class_dist.get(r.predicted_label, 0) + 1

            return {
                "window_size":       n,
                "total_classified":  self._total_classified,
                "total_attacks":     self._total_attacks,
                "attack_rate_pct":   round(attacks_in_window / n * 100, 2),
                "throughput_per_sec": round(self._total_classified / max(elapsed, 1), 1),
                "avg_latency_ms":    round(float(np.mean(lat)), 3),
                "p95_latency_ms":    round(float(np.percentile(lat, 95)), 3),
                "class_distribution": class_dist,
                "recent_attacks": [
                    r.to_dict() for r in self._results
                    if r.is_attack
                ][-10:],  # Last 10 attacks
            }

    def reset(self) -> None:
        with self._lock:
            self._results.clear()
            self._latencies_ms.clear()
            self._total_classified = 0
            self._total_attacks = 0
            self._start_time = time.time()


# ═══════════════════════════════════════════════════════════════
# Detection Engine
# ═══════════════════════════════════════════════════════════════

class DetectionEngine:
    """
    Central real-time detection engine.

    Lifecycle:
        engine = DetectionEngine()
        engine.load(model_dir="models/nsl-kdd", dataset="nsl-kdd")
        result = engine.detect(feature_vector)
        results = engine.detect_batch(feature_matrix, metadata_list)

    The engine is designed to be long-lived (singleton) and shared between
    the REST API handlers and the live capture inference worker.
    """

    def __init__(self, config=None):
        self.config = config or load_config()
        self._model: Optional[Any] = None
        self._normalizer = None
        self._is_loaded: bool = False
        self._model_name: str = "none"
        self._dataset: str = "none"
        self._lock = threading.RLock()  # Reentrant for nested calls
        self.metrics = RollingMetrics(window_size=1000)
        self._load_time: Optional[float] = None

    # ─────────────────────────────────────────
    # Loading
    # ─────────────────────────────────────────

    def load(
        self,
        model_dir: str = "models",
        dataset: str = "nsl-kdd",
        model_name: Optional[str] = None,
    ) -> None:
        """
        Load the trained model and normalizer from disk.

        Args:
            model_dir:   Root directory containing trained models
            dataset:     Dataset the model was trained on
            model_name:  Specific model ('random_forest', 'xgboost', 'ensemble')
                         Defaults to config.models.active
        """
        from src.preprocessing.normalizer import FeatureNormalizer
        from src.detection.ensemble import EnsembleModel
        from src.detection.models.random_forest import RandomForestModel
        from src.detection.models.xgboost_model import XGBoostModel
        from src.detection.models.mlp_torch import MLPModel

        target_model = model_name or self.config.models.active
        self._dataset = dataset

        # Load normalizer
        norm_path = Path("data/processed") / dataset / "normalizer.pkl"
        if not norm_path.exists():
            raise FileNotFoundError(
                f"Normalizer not found: {norm_path}\n"
                f"Run: python -m src.preprocessing.pipeline --dataset {dataset}"
            )
        self._normalizer = FeatureNormalizer.load(str(norm_path))
        logger.info(f"Normalizer loaded | features={self._normalizer.n_features}")

        model_path = Path(model_dir) / dataset

        # Try to load requested model
        loaders = {
            "ensemble":      (EnsembleModel.load_from_dir,  str(model_path)),
            "random_forest": (RandomForestModel.load,        str(model_path / "random_forest.pkl")),
            "xgboost":       (XGBoostModel.load,             str(model_path / "xgboost.pkl")),
            "mlp":           (MLPModel.load,                 str(model_path / "mlp.pt")),
        }

        loaded = False
        # Try requested model first, then fall back in order
        attempt_order = [target_model, "ensemble", "random_forest", "xgboost"]
        for attempt in attempt_order:
            loader_fn, loader_path = loaders.get(attempt, (None, None))
            if loader_fn is None:
                continue
            try:
                self._model = loader_fn(loader_path)
                self._model_name = attempt
                loaded = True
                logger.info(f"Model loaded: {attempt} ← {loader_path}")
                break
            except Exception as e:
                logger.debug(f"Could not load '{attempt}': {e}")

        if not loaded:
            raise RuntimeError(
                f"No models found in {model_path}\n"
                f"Run: python scripts/train_models.py --dataset {dataset}"
            )

        self._is_loaded = True
        self._load_time = time.time()
        logger.info(
            f"DetectionEngine ready | "
            f"model={self._model_name} | "
            f"dataset={dataset} | "
            f"features={self._normalizer.n_features}"
        )

    def reload(self, model_dir: str = "models", dataset: Optional[str] = None) -> None:
        """Hot-reload model without downtime."""
        with self._lock:
            logger.info("Hot-reloading model...")
            self.load(model_dir=model_dir, dataset=dataset or self._dataset)

    # ─────────────────────────────────────────
    # Single detection
    # ─────────────────────────────────────────

    def detect(
        self,
        features: pd.Series,
        metadata: Optional[Dict] = None,
    ) -> DetectionResult:
        """
        Classify a single feature vector.

        Args:
            features:  pd.Series with named features (41 NSL-KDD features)
            metadata:  Optional dict with src_ip, dst_ip, protocol, etc.

        Returns:
            DetectionResult
        """
        self._check_loaded()
        metadata = metadata or {}
        t0 = time.time()

        with self._lock:
            # Normalize
            X = self._normalizer.transform(features.to_frame().T)

            # Classify — handle both dict and tuple from predict_single
            try:
                result_raw = self._model.predict_single(X[0])
                if isinstance(result_raw, dict):
                    pred_class = result_raw["class"]
                    confidence = result_raw["confidence"]
                    scores     = result_raw.get("scores", {})
                else:
                    pred_class, confidence, scores = result_raw
            except (AttributeError, TypeError, ValueError):
                proba      = self._model.predict_proba(X)[0]
                pred_class = int(np.argmax(proba))
                confidence = float(proba[pred_class])
                scores     = {i: float(p) for i, p in enumerate(proba)}

        inference_ms = (time.time() - t0) * 1000
        label = ATTACK_CLASSES.get(pred_class, "unknown")
        named_scores = {
            ATTACK_CLASSES.get(k, str(k)): v
            for k, v in scores.items()
        }

        result = DetectionResult(
            predicted_class=pred_class,
            predicted_label=label,
            confidence=confidence,
            is_attack=(pred_class != 0),
            scores=named_scores,
            src_ip=metadata.get("src_ip", ""),
            dst_ip=metadata.get("dst_ip", ""),
            src_port=metadata.get("src_port", 0),
            dst_port=metadata.get("dst_port", 0),
            protocol=metadata.get("protocol", ""),
            duration=float(features.get("duration", 0)),
            src_bytes=int(features.get("src_bytes", 0)),
            dst_bytes=int(features.get("dst_bytes", 0)),
            timestamp=time.time(),
            model_used=self._model_name,
            packet_id=metadata.get("packet_id", 0),
        )

        # Add model votes if ensemble
        if hasattr(self._model, "predict_with_details"):
            try:
                details = self._model.predict_with_details(X[0])
                result.model_votes = details.get("model_votes", {})
            except Exception:
                pass

        self.metrics.record(result, inference_ms)
        return result

    # ─────────────────────────────────────────
    # Batch detection
    # ─────────────────────────────────────────

    def detect_batch(
        self,
        features: pd.DataFrame,
        metadata_list: Optional[List[Dict]] = None,
    ) -> List[DetectionResult]:
        """
        Classify a batch of feature vectors.

        Args:
            features:      DataFrame with n rows, each a feature vector
            metadata_list: Optional list of metadata dicts (same length as features)

        Returns:
            List of DetectionResult, one per row
        """
        self._check_loaded()
        if features.empty:
            return []

        metadata_list = metadata_list or [{} for _ in range(len(features))]
        t0 = time.time()

        with self._lock:
            X = self._normalizer.transform(features)
            proba_matrix = self._model.predict_proba(X)

        batch_ms = (time.time() - t0) * 1000
        per_sample_ms = batch_ms / max(len(features), 1)

        results = []
        for i, (_, row) in enumerate(features.iterrows()):
            proba = proba_matrix[i]
            pred_class = int(np.argmax(proba))
            confidence = float(proba[pred_class])
            label = ATTACK_CLASSES.get(pred_class, "unknown")
            named_scores = {
                ATTACK_CLASSES.get(j, str(j)): float(p)
                for j, p in enumerate(proba)
            }
            meta = metadata_list[i] if i < len(metadata_list) else {}

            result = DetectionResult(
                predicted_class=pred_class,
                predicted_label=label,
                confidence=confidence,
                is_attack=(pred_class != 0),
                scores=named_scores,
                src_ip=meta.get("src_ip", ""),
                dst_ip=meta.get("dst_ip", ""),
                src_port=meta.get("src_port", 0),
                dst_port=meta.get("dst_port", 0),
                protocol=meta.get("protocol", ""),
                duration=float(row.get("duration", 0)),
                src_bytes=int(row.get("src_bytes", 0)),
                dst_bytes=int(row.get("dst_bytes", 0)),
                timestamp=time.time(),
                model_used=self._model_name,
                packet_id=meta.get("packet_id", i),
            )
            results.append(result)
            self.metrics.record(result, per_sample_ms)

        logger.debug(
            f"Batch classified: n={len(results)} | "
            f"total={batch_ms:.1f}ms | "
            f"per_sample={per_sample_ms:.2f}ms"
        )
        return results

    def detect_raw(
        self,
        X_scaled: np.ndarray,
        metadata_list: Optional[List[Dict]] = None,
    ) -> List[DetectionResult]:
        """
        Classify pre-scaled numpy array (skip normalization step).
        Used by the live capture pipeline which normalizes in bulk.
        """
        self._check_loaded()
        if len(X_scaled) == 0:
            return []

        metadata_list = metadata_list or [{} for _ in range(len(X_scaled))]
        t0 = time.time()

        proba_matrix = self._model.predict_proba(X_scaled)
        per_ms = (time.time() - t0) * 1000 / max(len(X_scaled), 1)

        results = []
        for i, proba in enumerate(proba_matrix):
            pred_class = int(np.argmax(proba))
            confidence = float(proba[pred_class])
            label = ATTACK_CLASSES.get(pred_class, "unknown")
            named_scores = {
                ATTACK_CLASSES.get(j, str(j)): float(p)
                for j, p in enumerate(proba)
            }
            meta = metadata_list[i] if i < len(metadata_list) else {}
            result = DetectionResult(
                predicted_class=pred_class,
                predicted_label=label,
                confidence=confidence,
                is_attack=(pred_class != 0),
                scores=named_scores,
                model_used=self._model_name,
                timestamp=time.time(),
                **{k: meta.get(k, v) for k, v in {
                    "src_ip": "", "dst_ip": "", "src_port": 0,
                    "dst_port": 0, "protocol": "", "packet_id": i,
                }.items()},
            )
            results.append(result)
            self.metrics.record(result, per_ms)

        return results

    # ─────────────────────────────────────────
    # Status
    # ─────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def get_status(self) -> Dict:
        """Return engine health and performance status."""
        uptime = (time.time() - self._load_time) if self._load_time else 0
        return {
            "is_loaded":   self._is_loaded,
            "model_name":  self._model_name,
            "dataset":     self._dataset,
            "n_features":  self._normalizer.n_features if self._normalizer else 0,
            "uptime_sec":  round(uptime, 1),
            "metrics":     self.metrics.snapshot(),
        }

    def _check_loaded(self) -> None:
        if not self._is_loaded:
            raise RuntimeError(
                "DetectionEngine not loaded. Call load() first.\n"
                "Example: engine.load(model_dir='models', dataset='nsl-kdd')"
            )

    def __repr__(self) -> str:
        return (
            f"DetectionEngine("
            f"model={self._model_name}, "
            f"dataset={self._dataset}, "
            f"loaded={self._is_loaded})"
        )


# ─────────────────────────────────────────────
# Singleton instance (shared across modules)
# ─────────────────────────────────────────────
_engine: Optional[DetectionEngine] = None
_engine_lock = threading.Lock()


def get_engine() -> DetectionEngine:
    """Get the global DetectionEngine singleton."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = DetectionEngine()
    return _engine


def init_engine(
    model_dir: str = "models",
    dataset: str = "nsl-kdd",
    model_name: Optional[str] = None,
) -> DetectionEngine:
    """Initialize the global engine. Call once at application startup."""
    engine = get_engine()
    engine.load(model_dir=model_dir, dataset=dataset, model_name=model_name)
    return engine

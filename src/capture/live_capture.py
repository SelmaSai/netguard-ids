"""
NetGuard IDS — Live Capture Agent
Top-level process that ties together:
    PacketSniffer → PacketBuffer → FeatureExtractor → ML Ensemble → Alerts

This is the main entry point for real-time intrusion detection.
Designed to run as a long-lived daemon process (or Docker container).

Architecture:
    Thread 1 (capture):   Scapy sniff() → PacketBuffer
    Thread 2 (inference): Buffer → Features → ML → Alerts → API POST
    Thread 3 (stats):     Periodic stats logging + health reporting

Usage:
    # Requires root for raw socket access
    sudo python src/capture/live_capture.py --interface eth0

    # Or via Docker (network_mode: host + cap_add: NET_RAW)
    docker compose --profile capture up capture
"""

import os
import sys
import time
import signal
import threading
import argparse
import requests
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.logger import get_logger, setup_logger, log_alert
from src.utils.config import load_config, ATTACK_CLASSES, LABEL_NAMES
from src.capture.packet_buffer import PacketBuffer, PacketEnvelope, get_default_buffer
from src.capture.sniffer import PacketSniffer, create_sniffer
from src.preprocessing.feature_extractor import FeatureExtractor
from src.preprocessing.normalizer import FeatureNormalizer

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════
# Inference Worker
# ═══════════════════════════════════════════════════════════════

class InferenceWorker:
    """
    Consumes PacketEnvelopes from the buffer, extracts features,
    runs ML inference, and dispatches alerts.

    Runs in a dedicated thread to decouple capture from inference latency.
    """

    def __init__(
        self,
        buffer: PacketBuffer,
        normalizer: FeatureNormalizer,
        model,
        api_url: str = "http://localhost:8000",
        batch_size: int = 32,
        confidence_threshold: float = 0.7,
        alert_on_normal: bool = False,
    ):
        self.buffer = buffer
        self.normalizer = normalizer
        self.model = model
        self.api_url = api_url.rstrip("/")
        self.batch_size = batch_size
        self.confidence_threshold = confidence_threshold
        self.alert_on_normal = alert_on_normal

        self._extractor = FeatureExtractor()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._stats = {
            "batches_processed": 0,
            "packets_classified": 0,
            "attacks_detected": 0,
            "alerts_sent": 0,
            "api_errors": 0,
            "inference_errors": 0,
            "total_inference_ms": 0.0,
        }
        self._lock = threading.Lock()

    # ─────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────

    def start(self) -> None:
        """Start the inference worker thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._inference_loop,
            name="inference-worker",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            f"InferenceWorker started | "
            f"batch_size={self.batch_size} | "
            f"threshold={self.confidence_threshold}"
        )

    def stop(self, timeout: float = 10.0) -> None:
        """Gracefully stop the inference worker."""
        self._stop_event.set()
        self.buffer.stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        logger.info(f"InferenceWorker stopped | stats: {self.stats()}")

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ─────────────────────────────────────────
    # Main inference loop
    # ─────────────────────────────────────────

    def _inference_loop(self) -> None:
        """Runs in the inference thread — batch classify from buffer."""
        logger.info("[inference] Loop started")
        session = requests.Session()  # Persistent HTTP connection to API

        while not self._stop_event.is_set():
            # Get a batch of packets (blocks up to 1s if buffer empty)
            batch: List[PacketEnvelope] = self.buffer.get_batch(
                max_size=self.batch_size,
                timeout=1.0,
                min_size=1,
            )

            if not batch:
                continue

            try:
                self._process_batch(batch, session)
            except Exception as e:
                logger.error(f"[inference] Batch processing error: {e}")
                with self._lock:
                    self._stats["inference_errors"] += 1

        logger.info("[inference] Loop ended")

    def _process_batch(
        self,
        batch: List[PacketEnvelope],
        session: requests.Session,
    ) -> None:
        """Extract features, classify, and dispatch alerts for a batch."""
        import numpy as np
        import pandas as pd

        t0 = time.time()

        # ── Feature extraction ────────────────
        feature_rows = []
        valid_envelopes = []

        for envelope in batch:
            try:
                features = self._extractor.packet_to_features(envelope.packet)
                if features is not None:
                    feature_rows.append(features)
                    valid_envelopes.append(envelope)
            except Exception as e:
                logger.debug(f"Feature extraction failed: {e}")

        if not feature_rows:
            return

        # ── Normalize ────────────────────────
        X_df = pd.DataFrame(feature_rows)
        try:
            X_scaled = self.normalizer.transform(X_df)
        except Exception as e:
            logger.warning(f"Normalization failed: {e}")
            return

        # ── Inference ────────────────────────
        try:
            proba_matrix = self.model.predict_proba(X_scaled)
        except Exception as e:
            logger.warning(f"Model inference failed: {e}")
            return

        inference_ms = (time.time() - t0) * 1000

        with self._lock:
            self._stats["batches_processed"] += 1
            self._stats["packets_classified"] += len(valid_envelopes)
            self._stats["total_inference_ms"] += inference_ms

        # ── Dispatch results ──────────────────
        for i, (envelope, proba) in enumerate(zip(valid_envelopes, proba_matrix)):
            pred_class = int(proba.argmax())
            confidence = float(proba.max())
            attack_label = ATTACK_CLASSES.get(pred_class, "unknown")
            is_attack = pred_class != 0

            if not is_attack and not self.alert_on_normal:
                continue

            if confidence < self.confidence_threshold:
                continue

            # Log attack
            if is_attack:
                with self._lock:
                    self._stats["attacks_detected"] += 1
                log_alert(
                    attack_type=attack_label,
                    confidence=confidence,
                    src_ip=envelope.src_ip,
                    dst_ip=envelope.dst_ip,
                    protocol=envelope.protocol,
                    severity=self._get_severity(confidence),
                )

            # POST to FastAPI
            try:
                self._post_detection(session, {
                    "attack_type":  attack_label,
                    "predicted_class": pred_class,
                    "confidence":   confidence,
                    "is_attack":    is_attack,
                    "src_ip":       envelope.src_ip,
                    "dst_ip":       envelope.dst_ip,
                    "protocol":     envelope.protocol,
                    "packet_size":  envelope.size,
                    "timestamp":    envelope.timestamp,
                    "scores":       {
                        ATTACK_CLASSES.get(j, str(j)): float(p)
                        for j, p in enumerate(proba)
                    },
                })
                with self._lock:
                    self._stats["alerts_sent"] += 1
            except Exception as e:
                with self._lock:
                    self._stats["api_errors"] += 1
                logger.debug(f"API post failed: {e}")

    def _post_detection(self, session: requests.Session, data: Dict) -> None:
        """POST a detection result to the FastAPI backend."""
        try:
            resp = session.post(
                f"{self.api_url}/api/v1/detections/ingest",
                json=data,
                timeout=2.0,
            )
            if resp.status_code not in (200, 201):
                logger.debug(f"API returned {resp.status_code}: {resp.text[:100]}")
        except requests.exceptions.ConnectionError:
            logger.debug("API not reachable — detection not posted")
        except requests.exceptions.Timeout:
            logger.debug("API timeout")

    @staticmethod
    def _get_severity(confidence: float) -> str:
        if confidence >= 0.95:
            return "critical"
        if confidence >= 0.85:
            return "high"
        if confidence >= 0.70:
            return "medium"
        return "low"

    # ─────────────────────────────────────────
    # Statistics
    # ─────────────────────────────────────────

    def stats(self) -> Dict:
        with self._lock:
            s = dict(self._stats)
        classified = max(s["packets_classified"], 1)
        return {
            **s,
            "avg_inference_ms": round(
                s["total_inference_ms"] / max(s["batches_processed"], 1), 2
            ),
            "attack_rate_pct": round(
                s["attacks_detected"] / classified * 100, 2
            ),
            "is_running": self.is_running,
        }


# ═══════════════════════════════════════════════════════════════
# Stats Reporter
# ═══════════════════════════════════════════════════════════════

class StatsReporter:
    """
    Periodically logs system-wide capture + inference statistics.
    Runs in its own daemon thread.
    """

    def __init__(
        self,
        sniffer: PacketSniffer,
        worker: InferenceWorker,
        interval_sec: int = 30,
    ):
        self.sniffer = sniffer
        self.worker = worker
        self.interval = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._report_loop,
            name="stats-reporter",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _report_loop(self) -> None:
        while not self._stop.wait(timeout=self.interval):
            self._print_stats()

    def _print_stats(self) -> None:
        s = self.sniffer.stats()
        w = self.worker.stats()
        logger.info(
            f"[STATS] "
            f"cap={s['captured']:,} pkt | "
            f"buf={s['buffer_fill_pct']:.0f}% | "
            f"pps={s['packets_per_sec']:.0f} | "
            f"classified={w['packets_classified']:,} | "
            f"attacks={w['attacks_detected']:,} | "
            f"inf={w['avg_inference_ms']:.1f}ms | "
            f"api_err={w['api_errors']}"
        )


# ═══════════════════════════════════════════════════════════════
# Live Capture Agent
# ═══════════════════════════════════════════════════════════════

class LiveCaptureAgent:
    """
    Top-level orchestrator for live network intrusion detection.

    Manages the full pipeline:
        Sniffer → Buffer → InferenceWorker → Alerts → API

    Handles SIGINT/SIGTERM for graceful shutdown.
    """

    def __init__(
        self,
        interface: str = "eth0",
        bpf_filter: str = "tcp or udp",
        buffer_size: int = 10_000,
        batch_size: int = 32,
        model_dir: str = "models",
        dataset: str = "nsl-kdd",
        api_url: str = "http://localhost:8000",
        confidence_threshold: float = 0.70,
        stats_interval: int = 30,
    ):
        self.interface = interface
        self.bpf_filter = bpf_filter
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.model_dir = Path(model_dir)
        self.dataset = dataset
        self.api_url = api_url
        self.confidence_threshold = confidence_threshold
        self.stats_interval = stats_interval

        # Components (initialized in run())
        self.buffer: Optional[PacketBuffer] = None
        self.sniffer: Optional[PacketSniffer] = None
        self.worker: Optional[InferenceWorker] = None
        self.reporter: Optional[StatsReporter] = None

        self._running = False

    def run(self) -> None:
        """
        Initialize all components and run until interrupted.
        Blocks until SIGINT/SIGTERM received.
        """
        logger.info("=" * 60)
        logger.info("NetGuard IDS — Live Capture Agent")
        logger.info(f"  Interface:  {self.interface}")
        logger.info(f"  Filter:     {self.bpf_filter}")
        logger.info(f"  Buffer:     {self.buffer_size:,} packets")
        logger.info(f"  Batch:      {self.batch_size}")
        logger.info(f"  API:        {self.api_url}")
        logger.info("=" * 60)

        # Load model artifacts
        normalizer, model = self._load_model()

        # Create shared buffer
        self.buffer = PacketBuffer(
            maxlen=self.buffer_size,
            overflow_policy="drop_oldest",
            name="live",
        )

        # Create sniffer
        self.sniffer = PacketSniffer(
            interface=self.interface,
            buffer=self.buffer,
            bpf_filter=self.bpf_filter,
            promisc=True,
        )

        # Create inference worker
        self.worker = InferenceWorker(
            buffer=self.buffer,
            normalizer=normalizer,
            model=model,
            api_url=self.api_url,
            batch_size=self.batch_size,
            confidence_threshold=self.confidence_threshold,
        )

        # Stats reporter
        self.reporter = StatsReporter(
            sniffer=self.sniffer,
            worker=self.worker,
            interval_sec=self.stats_interval,
        )

        # Register signal handlers
        signal.signal(signal.SIGINT,  self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # Start all components
        self._running = True
        self.reporter.start()
        self.worker.start()
        self.sniffer.start()

        logger.info("✅ All components started — monitoring network traffic")
        logger.info("   Press Ctrl+C to stop\n")

        # Block main thread
        try:
            while self._running:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            self._shutdown()

    def _load_model(self):
        """Load the trained ensemble (or best single model) from disk."""
        from src.detection.ensemble import EnsembleModel
        from src.preprocessing.normalizer import FeatureNormalizer

        # Load normalizer
        norm_path = Path("data/processed") / self.dataset / "normalizer.pkl"
        if not norm_path.exists():
            raise FileNotFoundError(
                f"Normalizer not found: {norm_path}\n"
                f"Run: python -m src.preprocessing.pipeline --dataset {self.dataset}"
            )
        normalizer = FeatureNormalizer.load(str(norm_path))
        logger.info(f"Normalizer loaded: {norm_path}")

        # Load ensemble
        model_path = self.model_dir / self.dataset
        try:
            model = EnsembleModel.load_from_dir(str(model_path))
            logger.info(f"Ensemble loaded: {model.model_names}")
        except Exception as e:
            logger.warning(f"Ensemble load failed ({e}), falling back to RandomForest")
            from src.detection.models.random_forest import RandomForestModel
            rf_path = model_path / "random_forest.pkl"
            if not rf_path.exists():
                raise FileNotFoundError(
                    f"No models found in {model_path}\n"
                    f"Run: python scripts/train_models.py --dataset {self.dataset}"
                )
            model = RandomForestModel.load(str(rf_path))

        return normalizer, model

    def _signal_handler(self, signum, frame) -> None:
        """Handle SIGINT/SIGTERM gracefully."""
        logger.info(f"\nReceived signal {signum} — shutting down...")
        self._running = False

    def _shutdown(self) -> None:
        """Gracefully stop all components in reverse order."""
        logger.info("Shutting down capture agent...")
        if self.sniffer:
            self.sniffer.stop()
        if self.worker:
            self.worker.stop()
        if self.reporter:
            self.reporter.stop()
        logger.info("✅ Shutdown complete")


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="NetGuard IDS — Live Packet Capture Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic live capture on eth0
  sudo python src/capture/live_capture.py --interface eth0

  # Custom filter and batch size
  sudo python src/capture/live_capture.py --interface eth0 --filter "tcp" --batch-size 64

  # Point to remote API
  sudo python src/capture/live_capture.py --interface eth0 --api-url http://192.168.1.100:8000

  # Use specific dataset model
  sudo python src/capture/live_capture.py --dataset cicids2017 --model-dir /models

  # Docker (no sudo needed — runs as root in container)
  docker compose --profile capture up capture
        """,
    )
    parser.add_argument("--interface", default="eth0",
                        help="Network interface (default: eth0)")
    parser.add_argument("--filter", default="tcp or udp",
                        dest="bpf_filter",
                        help="BPF filter expression (default: 'tcp or udp')")
    parser.add_argument("--buffer-size", type=int, default=10_000,
                        help="Max packets in buffer (default: 10000)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Inference batch size (default: 32)")
    parser.add_argument("--dataset", default="nsl-kdd",
                        choices=["nsl-kdd", "cicids2017", "unsw-nb15"],
                        help="Dataset the model was trained on")
    parser.add_argument("--model-dir", default="models",
                        help="Directory containing trained models")
    parser.add_argument("--api-url", default="http://localhost:8000",
                        help="FastAPI backend URL (default: http://localhost:8000)")
    parser.add_argument("--threshold", type=float, default=0.70,
                        help="Confidence threshold for alerting (default: 0.70)")
    parser.add_argument("--stats-interval", type=int, default=30,
                        help="Stats logging interval in seconds (default: 30)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING"])
    parser.add_argument("--list-interfaces", action="store_true",
                        help="List available network interfaces and exit")

    args = parser.parse_args()
    setup_logger(log_level=args.log_level)

    if args.list_interfaces:
        try:
            from scapy.all import get_if_list
            print("Available interfaces:")
            for iface in get_if_list():
                print(f"  {iface}")
        except ImportError:
            print("Scapy not installed. Run: pip install scapy")
        return

    # Check root privileges
    if os.geteuid() != 0:
        logger.warning(
            "⚠️  Not running as root. Raw packet capture may fail.\n"
            "   Run: sudo python src/capture/live_capture.py"
        )

    agent = LiveCaptureAgent(
        interface=args.interface,
        bpf_filter=args.bpf_filter,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        dataset=args.dataset,
        model_dir=args.model_dir,
        api_url=args.api_url,
        confidence_threshold=args.threshold,
        stats_interval=args.stats_interval,
    )
    agent.run()


if __name__ == "__main__":
    main()

"""
NetGuard IDS — Live Packet Sniffer
Captures raw network packets using Scapy in a background thread and feeds
them into the PacketBuffer for the inference pipeline.

Requires:
    - Scapy: pip install scapy
    - Root/admin privileges for raw socket access
    - Linux: any interface (eth0, lo, wlan0…)
    - macOS: en0, lo0 etc.
    - Windows: WinPcap/Npcap driver installed

Usage:
    sniffer = PacketSniffer(interface="eth0", buffer=my_buffer)
    sniffer.start()
    # ... capture happens in background thread ...
    sniffer.stop()
    stats = sniffer.stats()
"""

import time
import threading
from typing import Callable, List, Optional

from src.utils.logger import get_logger
from src.capture.packet_buffer import PacketBuffer, PacketEnvelope, get_default_buffer

logger = get_logger(__name__)

# Optional Scapy import — graceful degradation when not installed
try:
    from scapy.all import sniff, Packet, IP, TCP, UDP, ICMP, conf as scapy_conf
    # Suppress Scapy startup warnings
    scapy_conf.verb = 0
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False
    logger.warning(
        "Scapy not installed — live capture disabled. "
        "Install with: pip install scapy"
    )


# ─────────────────────────────────────────────
# BPF filter presets
# ─────────────────────────────────────────────

BPF_PRESETS = {
    "all":          "",                         # All traffic
    "tcp_udp":      "tcp or udp",               # TCP and UDP only
    "web":          "tcp port 80 or tcp port 443",
    "ssh":          "tcp port 22",
    "dns":          "udp port 53",
    "attack_likely": (
        "tcp[tcpflags] & tcp-syn != 0 or "      # SYN packets
        "icmp or "                              # ICMP (ping floods)
        "udp"                                   # UDP floods
    ),
    "no_arp":       "not arp",                  # Skip ARP broadcasts
    "ip_only":      "ip or ip6",               # IP traffic only
}


# ═══════════════════════════════════════════════════════════════
# Packet Sniffer
# ═══════════════════════════════════════════════════════════════

class PacketSniffer:
    """
    Background thread that captures live packets via Scapy and feeds
    them into a PacketBuffer.

    Thread safety:
        - start() / stop() are thread-safe
        - stats() can be called from any thread
        - Callbacks are invoked in the capture thread context

    Example:
        buffer = PacketBuffer(maxlen=5000)
        sniffer = PacketSniffer(
            interface="eth0",
            buffer=buffer,
            bpf_filter="tcp or udp",
            callbacks=[my_alert_fn],
        )
        sniffer.start()
        time.sleep(60)
        sniffer.stop()
        print(sniffer.stats())
    """

    def __init__(
        self,
        interface: str = "eth0",
        buffer: Optional[PacketBuffer] = None,
        bpf_filter: str = "tcp or udp",
        promisc: bool = True,
        store: bool = False,
        callbacks: Optional[List[Callable]] = None,
        log_interval: int = 1000,    # Log stats every N packets
    ):
        """
        Args:
            interface:    Network interface to sniff (eth0, wlan0, any, lo…)
            buffer:       PacketBuffer to push packets into (creates default if None)
            bpf_filter:   Berkeley Packet Filter expression
            promisc:      Promiscuous mode (capture all packets, not just addressed to us)
            store:        Scapy store=False to avoid memory accumulation
            callbacks:    Optional list of callables invoked per packet (for alerting)
            log_interval: Log capture stats every N packets captured
        """
        self.interface = interface
        self.buffer = buffer or get_default_buffer()
        self.bpf_filter = bpf_filter
        self.promisc = promisc
        self.store = store
        self.callbacks = callbacks or []
        self.log_interval = log_interval

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._packet_id = 0

        # Statistics (thread-safe via atomic int increments)
        self._stats = {
            "captured":    0,
            "buffered":    0,
            "dropped":     0,
            "callbacks_fired": 0,
            "errors":      0,
            "start_time":  None,
            "stop_time":   None,
        }
        self._stats_lock = threading.Lock()

    # ─────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────

    def start(self) -> None:
        """Start the capture thread. Returns immediately."""
        if not SCAPY_AVAILABLE:
            raise RuntimeError(
                "Scapy not installed. Run: pip install scapy\n"
                "For offline mode, use PcapReader instead."
            )

        if self._thread and self._thread.is_alive():
            logger.warning("Sniffer already running")
            return

        self._stop_event.clear()
        self._stats["start_time"] = time.time()

        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"sniffer-{self.interface}",
            daemon=True,   # Dies when main process exits
        )
        self._thread.start()

        logger.info(
            f"Sniffer started | "
            f"interface={self.interface} | "
            f"filter='{self.bpf_filter}' | "
            f"promisc={self.promisc}"
        )

    def stop(self, timeout: float = 5.0) -> None:
        """
        Signal the sniffer to stop and wait for the thread to finish.

        Args:
            timeout: Seconds to wait for graceful shutdown
        """
        logger.info("Stopping sniffer...")
        self._stop_event.set()
        self._stats["stop_time"] = time.time()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    f"Sniffer thread did not stop within {timeout}s "
                    "(it will stop on next packet or timeout)"
                )

        logger.info(f"Sniffer stopped | final stats: {self.stats()}")

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ─────────────────────────────────────────
    # Capture loop (runs in background thread)
    # ─────────────────────────────────────────

    def _capture_loop(self) -> None:
        """Main capture loop — runs in the sniffer thread."""
        logger.info(
            f"[sniffer-{self.interface}] Capture loop started"
        )
        try:
            sniff(
                iface=self.interface,
                filter=self.bpf_filter if self.bpf_filter else None,
                prn=self._packet_handler,
                store=self.store,
                promisc=self.promisc,
                stop_filter=lambda _: self._stop_event.is_set(),
            )
        except PermissionError:
            logger.error(
                "Permission denied — packet capture requires root/admin privileges.\n"
                "Run with: sudo python live_capture.py"
            )
        except OSError as e:
            if "No such device" in str(e):
                logger.error(
                    f"Interface '{self.interface}' not found.\n"
                    f"Available interfaces: {self._list_interfaces()}"
                )
            else:
                logger.error(f"Capture error: {e}")
        except Exception as e:
            logger.error(f"Unexpected capture error: {e}")
        finally:
            logger.info(f"[sniffer-{self.interface}] Capture loop ended")

    def _packet_handler(self, packet) -> None:
        """
        Called by Scapy for every captured packet.
        Runs in the sniffer thread — must be fast.
        """
        try:
            self._packet_id += 1
            with self._stats_lock:
                self._stats["captured"] += 1

            # Wrap in envelope with pre-parsed metadata
            envelope = PacketEnvelope.from_scapy(
                packet=packet,
                interface=self.interface,
                packet_id=self._packet_id,
            )

            # Push to buffer
            added = self.buffer.put(envelope)
            with self._stats_lock:
                if added:
                    self._stats["buffered"] += 1
                else:
                    self._stats["dropped"] += 1

            # Fire optional callbacks (e.g., for immediate alerting)
            for cb in self.callbacks:
                try:
                    cb(envelope)
                    with self._stats_lock:
                        self._stats["callbacks_fired"] += 1
                except Exception as e:
                    logger.debug(f"Callback error: {e}")

            # Periodic stats logging
            if self._stats["captured"] % self.log_interval == 0:
                self._log_stats()

        except Exception as e:
            with self._stats_lock:
                self._stats["errors"] += 1
            logger.debug(f"Packet handler error: {e}")

    # ─────────────────────────────────────────
    # Statistics
    # ─────────────────────────────────────────

    def stats(self) -> dict:
        """Return a snapshot of capture statistics."""
        with self._stats_lock:
            s = dict(self._stats)

        elapsed = 0.0
        if s["start_time"]:
            end = s["stop_time"] or time.time()
            elapsed = end - s["start_time"]

        pps = s["captured"] / max(elapsed, 0.001)
        drop_rate = s["dropped"] / max(s["captured"], 1) * 100

        return {
            "interface":       self.interface,
            "bpf_filter":      self.bpf_filter,
            "is_running":      self.is_running,
            "elapsed_sec":     round(elapsed, 1),
            "captured":        s["captured"],
            "buffered":        s["buffered"],
            "dropped":         s["dropped"],
            "errors":          s["errors"],
            "packets_per_sec": round(pps, 1),
            "drop_rate_pct":   round(drop_rate, 2),
            "buffer_qsize":    self.buffer.qsize,
            "buffer_fill_pct": round(self.buffer.fill_pct, 1),
        }

    def _log_stats(self) -> None:
        s = self.stats()
        logger.info(
            f"[sniffer] captured={s['captured']:,} | "
            f"buffered={s['buffered']:,} | "
            f"dropped={s['dropped']:,} | "
            f"pps={s['packets_per_sec']:.0f} | "
            f"buf={s['buffer_fill_pct']:.0f}%"
        )

    # ─────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────

    @staticmethod
    def _list_interfaces() -> List[str]:
        """List available network interfaces."""
        try:
            from scapy.all import get_if_list
            return get_if_list()
        except Exception:
            return ["(unknown — scapy error)"]

    def add_callback(self, fn: Callable) -> None:
        """Register a per-packet callback."""
        self.callbacks.append(fn)

    def remove_callback(self, fn: Callable) -> None:
        """Unregister a callback."""
        if fn in self.callbacks:
            self.callbacks.remove(fn)

    def set_bpf_filter(self, bpf: str) -> None:
        """
        Update BPF filter. Takes effect on next start() call.
        (Scapy does not support hot filter changes mid-capture.)
        """
        self.bpf_filter = bpf
        logger.info(f"BPF filter updated → '{bpf}' (restart required)")

    def __repr__(self) -> str:
        return (
            f"PacketSniffer("
            f"iface={self.interface}, "
            f"filter='{self.bpf_filter}', "
            f"running={self.is_running})"
        )


# ─────────────────────────────────────────────
# Convenience factory
# ─────────────────────────────────────────────

def create_sniffer(
    interface: str = "eth0",
    bpf_preset: str = "tcp_udp",
    buffer_size: int = 10_000,
    callbacks: Optional[List[Callable]] = None,
) -> PacketSniffer:
    """
    Factory that creates a sniffer with a pre-configured buffer.

    Args:
        interface:   Network interface
        bpf_preset:  Preset name from BPF_PRESETS or raw BPF string
        buffer_size: Max packets in buffer
        callbacks:   Per-packet callback list

    Returns:
        Ready-to-start PacketSniffer
    """
    bpf = BPF_PRESETS.get(bpf_preset, bpf_preset)

    buffer = PacketBuffer(
        maxlen=buffer_size,
        overflow_policy="drop_oldest",
        name=f"buf-{interface}",
    )

    return PacketSniffer(
        interface=interface,
        buffer=buffer,
        bpf_filter=bpf,
        callbacks=callbacks or [],
    )

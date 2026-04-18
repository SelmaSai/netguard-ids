"""
NetGuard IDS — PCAP File Reader
Reads .pcap / .pcapng files offline and feeds packets into the inference
pipeline via the same PacketBuffer interface as the live sniffer.

Use cases:
    - Replay known attack traffic for testing
    - Analyse capture files from tcpdump/Wireshark
    - Benchmark ML model accuracy on labelled PCAPs
    - CI/CD testing without live network access

Usage:
    reader = PcapReader("captures/attack.pcap", buffer=my_buffer)
    reader.read_all()                     # Synchronous
    reader.start(replay_speed=1.0)        # Async threaded with real timing
    reader.read_batch(count=100)          # Read N packets only
"""

import os
import time
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

from src.utils.logger import get_logger
from src.capture.packet_buffer import PacketBuffer, PacketEnvelope, get_default_buffer

logger = get_logger(__name__)

try:
    from scapy.all import PcapReader as ScapyPcapReader, rdpcap
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False

try:
    import pyshark
    PYSHARK_AVAILABLE = True
except ImportError:
    PYSHARK_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════
# PCAP Reader
# ═══════════════════════════════════════════════════════════════

class PcapReader:
    """
    Reads packets from a PCAP/PCAPNG file and pushes them into a PacketBuffer.

    Supports two modes:
        Synchronous: reader.read_all() — blocks until file exhausted
        Asynchronous: reader.start() — background thread, respects timing

    Replay speed:
        1.0 = real-time (inter-packet delays preserved)
        0.0 = as fast as possible (ignore timing)
        2.0 = double speed
    """

    def __init__(
        self,
        filepath: str,
        buffer: Optional[PacketBuffer] = None,
        replay_speed: float = 0.0,
        bpf_filter: Optional[str] = None,
        max_packets: Optional[int] = None,
        callbacks: Optional[List[Callable]] = None,
        loop: bool = False,
    ):
        """
        Args:
            filepath:      Path to .pcap or .pcapng file
            buffer:        Target PacketBuffer (creates default if None)
            replay_speed:  Timing multiplier (0.0 = max speed, 1.0 = real-time)
            bpf_filter:    Optional BPF string to filter packets during read
            max_packets:   Stop after N packets (None = read entire file)
            callbacks:     Per-packet callbacks (same as sniffer)
            loop:          Restart from beginning when file ends
        """
        self.filepath = str(filepath)
        self.buffer = buffer or get_default_buffer()
        self.replay_speed = replay_speed
        self.bpf_filter = bpf_filter
        self.max_packets = max_packets
        self.callbacks = callbacks or []
        self.loop = loop

        # Validate file exists
        if not Path(self.filepath).exists():
            raise FileNotFoundError(f"PCAP file not found: {self.filepath}")

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._stats = {
            "read":        0,
            "buffered":    0,
            "dropped":     0,
            "filtered":    0,
            "errors":      0,
            "loops":       0,
            "start_time":  None,
        }

        logger.info(
            f"PcapReader initialized | "
            f"file={Path(self.filepath).name} | "
            f"size={self._file_size_mb():.1f}MB | "
            f"speed={replay_speed}x"
        )

    # ─────────────────────────────────────────
    # Synchronous read
    # ─────────────────────────────────────────

    def read_all(self) -> Dict:
        """
        Read all packets from PCAP synchronously (blocking).

        Returns:
            Stats dict when complete
        """
        if not SCAPY_AVAILABLE:
            raise RuntimeError(
                "Scapy not installed. Run: pip install scapy"
            )

        logger.info(f"Reading PCAP: {self.filepath}")
        self._stats["start_time"] = time.time()

        packet_id = 0
        try:
            # Use streaming reader to avoid loading entire PCAP into memory
            with ScapyPcapReader(self.filepath) as reader:
                prev_ts = None
                for pkt in reader:
                    if self._stop_event.is_set():
                        break
                    if self.max_packets and packet_id >= self.max_packets:
                        break

                    packet_id += 1

                    # Replay timing
                    if self.replay_speed > 0 and prev_ts is not None:
                        try:
                            pkt_ts = float(pkt.time)
                            delay = (pkt_ts - prev_ts) / self.replay_speed
                            if 0 < delay < 5.0:  # Cap at 5s max delay
                                time.sleep(delay)
                            prev_ts = pkt_ts
                        except Exception:
                            pass
                    elif prev_ts is None:
                        try:
                            prev_ts = float(pkt.time)
                        except Exception:
                            prev_ts = time.time()

                    self._handle_packet(pkt, packet_id)

        except Exception as e:
            logger.error(f"PCAP read error: {e}")
            self._stats["errors"] += 1

        elapsed = time.time() - (self._stats["start_time"] or time.time())
        logger.info(
            f"PCAP read complete | "
            f"read={self._stats['read']:,} | "
            f"buffered={self._stats['buffered']:,} | "
            f"elapsed={elapsed:.1f}s | "
            f"pps={self._stats['read']/max(elapsed,0.001):.0f}"
        )

        return self.stats()

    def read_batch(self, count: int = 100) -> List[PacketEnvelope]:
        """
        Read exactly N packets from the file and return them directly
        (without going through the buffer). Useful for testing.

        Returns:
            List of PacketEnvelope objects
        """
        if not SCAPY_AVAILABLE:
            raise RuntimeError("Scapy not installed")

        envelopes = []
        packet_id = 0
        try:
            with ScapyPcapReader(self.filepath) as reader:
                for pkt in reader:
                    if len(envelopes) >= count:
                        break
                    packet_id += 1
                    env = PacketEnvelope.from_scapy(
                        packet=pkt,
                        interface=f"pcap:{Path(self.filepath).name}",
                        packet_id=packet_id,
                    )
                    envelopes.append(env)
        except Exception as e:
            logger.error(f"read_batch error: {e}")

        return envelopes

    # ─────────────────────────────────────────
    # Asynchronous (threaded) read
    # ─────────────────────────────────────────

    def start(self) -> None:
        """Start reading in a background thread. Returns immediately."""
        if self._thread and self._thread.is_alive():
            logger.warning("PcapReader already running")
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._read_loop,
            name=f"pcap-reader-{Path(self.filepath).stem}",
            daemon=True,
        )
        self._thread.start()
        logger.info(f"PcapReader started in background thread")

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the background reader thread."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        logger.info(f"PcapReader stopped | stats: {self.stats()}")

    def wait(self, timeout: Optional[float] = None) -> None:
        """Block until reading is complete or timeout."""
        if self._thread:
            self._thread.join(timeout=timeout)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _read_loop(self) -> None:
        """Background thread loop (supports loop=True for repeated replay)."""
        loop_count = 0
        while not self._stop_event.is_set():
            self.read_all()
            loop_count += 1
            self._stats["loops"] = loop_count
            if not self.loop:
                break
            if not self._stop_event.is_set():
                logger.info(f"PCAP loop {loop_count} complete, restarting...")
                time.sleep(0.1)

    # ─────────────────────────────────────────
    # Packet handling
    # ─────────────────────────────────────────

    def _handle_packet(self, pkt, packet_id: int) -> None:
        """Process a single packet from the PCAP."""
        try:
            self._stats["read"] += 1

            # Apply BPF-style filter (simplified IP-layer check)
            if self.bpf_filter and not self._matches_filter(pkt):
                self._stats["filtered"] += 1
                return

            env = PacketEnvelope.from_scapy(
                packet=pkt,
                interface=f"pcap:{Path(self.filepath).name}",
                packet_id=packet_id,
            )

            added = self.buffer.put(env)
            if added:
                self._stats["buffered"] += 1
            else:
                self._stats["dropped"] += 1

            for cb in self.callbacks:
                try:
                    cb(env)
                except Exception:
                    pass

        except Exception as e:
            self._stats["errors"] += 1
            logger.debug(f"Packet handling error: {e}")

    def _matches_filter(self, pkt) -> bool:
        """Simple filter check (only supports 'tcp', 'udp', 'icmp' keywords)."""
        if not self.bpf_filter:
            return True
        f = self.bpf_filter.lower()
        try:
            if "tcp" in f and pkt.haslayer("TCP"):
                return True
            if "udp" in f and pkt.haslayer("UDP"):
                return True
            if "icmp" in f and pkt.haslayer("ICMP"):
                return True
            if "ip" in f and pkt.haslayer("IP"):
                return True
            if f in ("", "all"):
                return True
            # Default: pass through if filter is complex (can't parse it)
            return True
        except Exception:
            return True

    # ─────────────────────────────────────────
    # Statistics / info
    # ─────────────────────────────────────────

    def stats(self) -> Dict:
        elapsed = 0.0
        if self._stats["start_time"]:
            elapsed = time.time() - self._stats["start_time"]
        pps = self._stats["read"] / max(elapsed, 0.001)
        return {
            "filepath":    self.filepath,
            "is_running":  self.is_running,
            "read":        self._stats["read"],
            "buffered":    self._stats["buffered"],
            "dropped":     self._stats["dropped"],
            "filtered":    self._stats["filtered"],
            "errors":      self._stats["errors"],
            "loops":       self._stats["loops"],
            "elapsed_sec": round(elapsed, 2),
            "packets_per_sec": round(pps, 1),
        }

    def _file_size_mb(self) -> float:
        try:
            return os.path.getsize(self.filepath) / (1024 * 1024)
        except Exception:
            return 0.0

    def get_packet_count(self) -> int:
        """Count total packets in file (reads entire file once)."""
        if not SCAPY_AVAILABLE:
            return 0
        count = 0
        try:
            with ScapyPcapReader(self.filepath) as r:
                for _ in r:
                    count += 1
        except Exception:
            pass
        return count

    def get_summary(self) -> Dict:
        """Return basic PCAP file summary."""
        info = {
            "filepath":    self.filepath,
            "filename":    Path(self.filepath).name,
            "size_mb":     round(self._file_size_mb(), 2),
            "exists":      Path(self.filepath).exists(),
        }
        if SCAPY_AVAILABLE:
            try:
                # Read first 10 packets for summary
                sample = []
                with ScapyPcapReader(self.filepath) as r:
                    for i, pkt in enumerate(r):
                        if i >= 10:
                            break
                        sample.append(pkt)

                protocols = set()
                for pkt in sample:
                    if pkt.haslayer("TCP"):
                        protocols.add("TCP")
                    if pkt.haslayer("UDP"):
                        protocols.add("UDP")
                    if pkt.haslayer("ICMP"):
                        protocols.add("ICMP")

                info["sample_size"] = len(sample)
                info["protocols_seen"] = list(protocols)

                if sample:
                    try:
                        first_ts = float(sample[0].time)
                        last_ts  = float(sample[-1].time)
                        info["duration_sample_sec"] = round(last_ts - first_ts, 3)
                    except Exception:
                        pass
            except Exception as e:
                info["error"] = str(e)

        return info

    def __repr__(self) -> str:
        return (
            f"PcapReader("
            f"file={Path(self.filepath).name}, "
            f"speed={self.replay_speed}x, "
            f"running={self.is_running})"
        )


# ═══════════════════════════════════════════════════════════════
# Multi-PCAP Processor
# ═══════════════════════════════════════════════════════════════

class PcapBatchProcessor:
    """
    Processes multiple PCAP files sequentially or in parallel.
    Useful for bulk analysis of a directory of capture files.

    Usage:
        processor = PcapBatchProcessor(buffer=my_buffer)
        processor.process_directory("captures/", pattern="*.pcap")
    """

    def __init__(self, buffer: Optional[PacketBuffer] = None):
        self.buffer = buffer or get_default_buffer()
        self._total_stats = {"files": 0, "packets": 0, "errors": 0}

    def process_file(self, filepath: str, **kwargs) -> Dict:
        """Process a single PCAP file."""
        reader = PcapReader(filepath, buffer=self.buffer, **kwargs)
        stats = reader.read_all()
        self._total_stats["files"] += 1
        self._total_stats["packets"] += stats.get("read", 0)
        return stats

    def process_directory(
        self,
        directory: str,
        pattern: str = "*.pcap",
        recursive: bool = False,
        **kwargs,
    ) -> List[Dict]:
        """
        Process all PCAP files matching pattern in a directory.

        Args:
            directory:  Path to directory
            pattern:    Glob pattern (*.pcap, *.pcapng, *.cap)
            recursive:  Search subdirectories
            **kwargs:   Passed to PcapReader

        Returns:
            List of stats dicts, one per file
        """
        from pathlib import Path as P

        dir_path = P(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        if recursive:
            files = sorted(dir_path.rglob(pattern))
        else:
            files = sorted(dir_path.glob(pattern))

        if not files:
            logger.warning(f"No {pattern} files found in {directory}")
            return []

        logger.info(f"Processing {len(files)} PCAP files from {directory}")
        results = []
        for i, fp in enumerate(files, 1):
            logger.info(f"  [{i}/{len(files)}] {fp.name}")
            try:
                stats = self.process_file(str(fp), **kwargs)
                results.append({"file": str(fp), "stats": stats})
            except Exception as e:
                logger.error(f"  Failed: {fp.name}: {e}")
                self._total_stats["errors"] += 1
                results.append({"file": str(fp), "error": str(e)})

        logger.info(
            f"Batch complete | "
            f"files={self._total_stats['files']} | "
            f"packets={self._total_stats['packets']:,} | "
            f"errors={self._total_stats['errors']}"
        )
        return results

    def total_stats(self) -> Dict:
        return dict(self._total_stats)

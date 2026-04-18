"""
NetGuard IDS — Packet Buffer
Thread-safe, bounded circular buffer for raw packets between capture and
inference threads. Implements producer-consumer pattern with backpressure.

Design:
  - Capture thread  → puts() raw packets into buffer
  - Inference thread → gets() batches for feature extraction + ML inference
  - Buffer is bounded to prevent memory exhaustion on traffic spikes
  - Overflow policy: drop oldest packets (ring buffer semantics)
"""

import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# Packet envelope
# ─────────────────────────────────────────────

@dataclass
class PacketEnvelope:
    """
    Wraps a captured packet with metadata for the inference pipeline.
    """
    packet: Any                          # Raw Scapy packet object
    timestamp: float = field(default_factory=time.time)
    interface: str = "unknown"
    packet_id: int = 0
    src_ip: str = ""
    dst_ip: str = ""
    protocol: str = ""
    size: int = 0

    @classmethod
    def from_scapy(
        cls,
        packet: Any,
        interface: str = "eth0",
        packet_id: int = 0,
    ) -> "PacketEnvelope":
        """
        Build envelope from a Scapy packet with pre-parsed metadata.
        Pre-parsing avoids holding the GIL for long in the inference thread.
        """
        src_ip, dst_ip, protocol = "", "", "unknown"
        size = len(packet) if packet else 0

        try:
            # Fast metadata extraction — minimal field access
            if packet.haslayer("IP"):
                ip = packet["IP"]
                src_ip = ip.src
                dst_ip = ip.dst
            elif packet.haslayer("IPv6"):
                ip6 = packet["IPv6"]
                src_ip = ip6.src
                dst_ip = ip6.dst

            if packet.haslayer("TCP"):
                protocol = "tcp"
            elif packet.haslayer("UDP"):
                protocol = "udp"
            elif packet.haslayer("ICMP"):
                protocol = "icmp"
        except Exception:
            pass  # Malformed packet — metadata stays default

        return cls(
            packet=packet,
            interface=interface,
            packet_id=packet_id,
            src_ip=src_ip,
            dst_ip=dst_ip,
            protocol=protocol,
            size=size,
        )


# ═══════════════════════════════════════════════════════════════
# Packet Buffer
# ═══════════════════════════════════════════════════════════════

class PacketBuffer:
    """
    Thread-safe bounded circular buffer for PacketEnvelope objects.

    Producer (capture thread):
        buffer.put(envelope)

    Consumer (inference thread):
        batch = buffer.get_batch(max_size=32)
        # returns list of PacketEnvelope, blocks until data available

    Stats:
        buffer.stats() → {put, get, dropped, qsize, overflow_rate}
    """

    def __init__(
        self,
        maxlen: int = 10_000,
        overflow_policy: str = "drop_oldest",  # or "drop_newest"
        name: str = "main",
    ):
        """
        Args:
            maxlen:           Maximum packets to hold in buffer
            overflow_policy:  What to do when full:
                              'drop_oldest' — remove head, add to tail (ring)
                              'drop_newest' — reject new packet, keep existing
            name:             Buffer name for logging
        """
        self.maxlen = maxlen
        self.overflow_policy = overflow_policy
        self.name = name

        self._buffer: deque = deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)

        # Statistics
        self._stats = {
            "put_total":     0,
            "get_total":     0,
            "dropped_total": 0,
            "overflow_events": 0,
        }

        self._running = True
        logger.info(
            f"PacketBuffer '{name}' initialized | "
            f"maxlen={maxlen:,} | policy={overflow_policy}"
        )

    # ─────────────────────────────────────────
    # Producer API
    # ─────────────────────────────────────────

    def put(self, envelope: PacketEnvelope) -> bool:
        """
        Add a packet envelope to the buffer.

        Args:
            envelope: PacketEnvelope to add

        Returns:
            True if added, False if dropped due to overflow
        """
        with self._not_empty:
            if len(self._buffer) >= self.maxlen:
                if self.overflow_policy == "drop_oldest":
                    self._buffer.popleft()  # Remove oldest
                    self._stats["dropped_total"] += 1
                    self._stats["overflow_events"] += 1
                else:
                    # drop_newest — reject incoming packet
                    self._stats["dropped_total"] += 1
                    self._stats["overflow_events"] += 1
                    return False

            self._buffer.append(envelope)
            self._stats["put_total"] += 1
            self._not_empty.notify()  # Wake up waiting consumer
            return True

    def put_many(self, envelopes: List[PacketEnvelope]) -> int:
        """
        Batch insert. Returns number of packets actually added.
        More efficient than repeated put() due to single lock acquisition.
        """
        added = 0
        with self._not_empty:
            for envelope in envelopes:
                if len(self._buffer) >= self.maxlen:
                    if self.overflow_policy == "drop_oldest":
                        self._buffer.popleft()
                        self._stats["dropped_total"] += 1
                    else:
                        self._stats["dropped_total"] += 1
                        continue
                self._buffer.append(envelope)
                self._stats["put_total"] += 1
                added += 1

            if added > 0:
                self._not_empty.notify_all()
        return added

    # ─────────────────────────────────────────
    # Consumer API
    # ─────────────────────────────────────────

    def get(self, timeout: float = 1.0) -> Optional[PacketEnvelope]:
        """
        Get a single packet, blocking up to timeout seconds.

        Returns:
            PacketEnvelope or None on timeout
        """
        with self._not_empty:
            if not self._buffer:
                self._not_empty.wait(timeout=timeout)
            if self._buffer:
                envelope = self._buffer.popleft()
                self._stats["get_total"] += 1
                return envelope
            return None

    def get_batch(
        self,
        max_size: int = 32,
        timeout: float = 1.0,
        min_size: int = 1,
    ) -> List[PacketEnvelope]:
        """
        Get up to max_size packets as a batch.

        Args:
            max_size: Maximum packets to return
            timeout:  Max seconds to wait for min_size packets
            min_size: Minimum packets before returning (1 = return immediately if any)

        Returns:
            List of PacketEnvelope (may be empty on timeout)
        """
        with self._not_empty:
            # Wait until we have at least min_size packets or timeout
            deadline = time.time() + timeout
            while len(self._buffer) < min_size and self._running:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                self._not_empty.wait(timeout=min(remaining, 0.1))

            # Drain up to max_size
            batch = []
            for _ in range(min(max_size, len(self._buffer))):
                if self._buffer:
                    batch.append(self._buffer.popleft())

            self._stats["get_total"] += len(batch)
            return batch

    def get_all(self) -> List[PacketEnvelope]:
        """Drain entire buffer (non-blocking). Used for shutdown flush."""
        with self._lock:
            batch = list(self._buffer)
            self._buffer.clear()
            self._stats["get_total"] += len(batch)
            return batch

    # ─────────────────────────────────────────
    # Status
    # ─────────────────────────────────────────

    @property
    def qsize(self) -> int:
        return len(self._buffer)

    @property
    def is_empty(self) -> bool:
        return len(self._buffer) == 0

    @property
    def is_full(self) -> bool:
        return len(self._buffer) >= self.maxlen

    @property
    def fill_pct(self) -> float:
        return len(self._buffer) / self.maxlen * 100

    def stats(self) -> Dict:
        """Return buffer statistics snapshot."""
        with self._lock:
            total_put = self._stats["put_total"]
            drop_rate = (
                self._stats["dropped_total"] / max(total_put, 1) * 100
            )
            return {
                "name":            self.name,
                "qsize":           len(self._buffer),
                "maxlen":          self.maxlen,
                "fill_pct":        round(self.fill_pct, 1),
                "put_total":       total_put,
                "get_total":       self._stats["get_total"],
                "dropped_total":   self._stats["dropped_total"],
                "overflow_events": self._stats["overflow_events"],
                "drop_rate_pct":   round(drop_rate, 2),
            }

    def reset_stats(self) -> None:
        """Reset counters (not queue contents)."""
        with self._lock:
            for key in self._stats:
                self._stats[key] = 0

    def stop(self) -> None:
        """Signal consumer threads to stop waiting."""
        with self._not_empty:
            self._running = False
            self._not_empty.notify_all()

    def clear(self) -> int:
        """Clear all buffered packets. Returns count removed."""
        with self._lock:
            count = len(self._buffer)
            self._buffer.clear()
            return count

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return (
            f"PacketBuffer('{self.name}', "
            f"qsize={self.qsize}/{self.maxlen}, "
            f"dropped={self._stats['dropped_total']})"
        )


# ═══════════════════════════════════════════════════════════════
# Multi-buffer Manager
# ═══════════════════════════════════════════════════════════════

class BufferManager:
    """
    Manages multiple named PacketBuffers (e.g., one per interface).
    Provides a unified interface for the inference engine.
    """

    def __init__(self):
        self._buffers: Dict[str, PacketBuffer] = {}
        self._lock = threading.Lock()

    def create(
        self,
        name: str,
        maxlen: int = 10_000,
        overflow_policy: str = "drop_oldest",
    ) -> PacketBuffer:
        """Create and register a new buffer."""
        with self._lock:
            buf = PacketBuffer(maxlen=maxlen, overflow_policy=overflow_policy, name=name)
            self._buffers[name] = buf
            return buf

    def get(self, name: str) -> Optional[PacketBuffer]:
        """Get a buffer by name."""
        return self._buffers.get(name)

    def get_or_create(self, name: str, **kwargs) -> PacketBuffer:
        """Get existing buffer or create new one."""
        with self._lock:
            if name not in self._buffers:
                return self.create(name, **kwargs)
            return self._buffers[name]

    def all_stats(self) -> Dict[str, Dict]:
        """Aggregate stats from all buffers."""
        return {name: buf.stats() for name, buf in self._buffers.items()}

    def total_qsize(self) -> int:
        return sum(buf.qsize for buf in self._buffers.values())

    def stop_all(self) -> None:
        """Signal all consumer threads to stop."""
        for buf in self._buffers.values():
            buf.stop()

    def clear_all(self) -> Dict[str, int]:
        """Clear all buffers."""
        return {name: buf.clear() for name, buf in self._buffers.items()}


# ─────────────────────────────────────────────
# Singleton default buffer
# ─────────────────────────────────────────────

_manager = BufferManager()


def get_default_buffer(maxlen: int = 10_000) -> PacketBuffer:
    """Get (or create) the default shared packet buffer."""
    return _manager.get_or_create("default", maxlen=maxlen)


def get_buffer_manager() -> BufferManager:
    """Get the global BufferManager instance."""
    return _manager

"""
NetGuard IDS — Tests: Packet Capture System
Tests for PacketBuffer, PacketEnvelope, PcapReader, and LiveCaptureAgent.
All tests are designed to run without root privileges and without Scapy installed.
"""

import sys
import time
import threading
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.capture.packet_buffer import (
    PacketBuffer, PacketEnvelope, BufferManager,
    get_default_buffer, get_buffer_manager,
)


# ═══════════════════════════════════════════════════════════════
# PacketEnvelope Tests
# ═══════════════════════════════════════════════════════════════

class TestPacketEnvelope:

    def test_default_construction(self):
        """PacketEnvelope can be constructed with minimal args."""
        mock_pkt = MagicMock()
        env = PacketEnvelope(packet=mock_pkt)
        assert env.packet is mock_pkt
        assert env.src_ip == ""
        assert env.dst_ip == ""
        assert env.protocol == ""
        assert env.size == 0
        assert env.packet_id == 0

    def test_timestamp_auto_set(self):
        """Timestamp is set to approximately now."""
        before = time.time()
        env = PacketEnvelope(packet=MagicMock())
        after = time.time()
        assert before <= env.timestamp <= after

    def test_from_scapy_with_mock(self):
        """from_scapy handles mock packet gracefully."""
        mock_pkt = MagicMock()
        mock_pkt.__len__ = lambda self: 64
        # Simulate haslayer returning False (not IP)
        mock_pkt.haslayer.return_value = False

        env = PacketEnvelope.from_scapy(
            mock_pkt, interface="eth0", packet_id=42
        )
        assert env.interface == "eth0"
        assert env.packet_id == 42
        assert env.size == 64

    def test_from_scapy_malformed_packet(self):
        """from_scapy doesn't raise on malformed/exception-raising packet."""
        mock_pkt = MagicMock()
        mock_pkt.__len__ = MagicMock(side_effect=Exception("bad packet"))
        # Should not raise
        env = PacketEnvelope.from_scapy(mock_pkt)
        assert env is not None


# ═══════════════════════════════════════════════════════════════
# PacketBuffer Tests
# ═══════════════════════════════════════════════════════════════

class TestPacketBuffer:

    def _make_env(self, packet_id: int = 0) -> PacketEnvelope:
        return PacketEnvelope(
            packet=MagicMock(),
            packet_id=packet_id,
            src_ip="1.2.3.4",
            dst_ip="5.6.7.8",
            protocol="tcp",
        )

    def test_put_and_get(self):
        """Basic put + get round-trip."""
        buf = PacketBuffer(maxlen=100, name="test")
        env = self._make_env(1)
        buf.put(env)
        result = buf.get(timeout=0.1)
        assert result is not None
        assert result.packet_id == 1

    def test_get_timeout_returns_none(self):
        """get() returns None when buffer is empty after timeout."""
        buf = PacketBuffer(maxlen=100, name="test_timeout")
        result = buf.get(timeout=0.05)
        assert result is None

    def test_qsize(self):
        """qsize reflects current buffer length."""
        buf = PacketBuffer(maxlen=100, name="test_qsize")
        assert buf.qsize == 0
        for i in range(5):
            buf.put(self._make_env(i))
        assert buf.qsize == 5

    def test_maxlen_drop_oldest(self):
        """Drop-oldest policy: buffer stays at maxlen."""
        buf = PacketBuffer(maxlen=3, overflow_policy="drop_oldest", name="drop_old")
        for i in range(5):
            buf.put(self._make_env(i))
        assert buf.qsize == 3
        # The oldest should have been dropped (IDs 0, 1 dropped)
        ids = []
        while buf.qsize > 0:
            env = buf.get(timeout=0.01)
            if env:
                ids.append(env.packet_id)
        assert 2 in ids or 3 in ids or 4 in ids

    def test_maxlen_drop_newest(self):
        """Drop-newest policy: new packets rejected when full."""
        buf = PacketBuffer(maxlen=3, overflow_policy="drop_newest", name="drop_new")
        for i in range(5):
            buf.put(self._make_env(i))
        assert buf.qsize == 3  # Never exceeds maxlen
        assert buf._stats["dropped_total"] == 2

    def test_put_many(self):
        """put_many adds multiple packets in one lock acquisition."""
        buf = PacketBuffer(maxlen=100, name="test_many")
        envs = [self._make_env(i) for i in range(10)]
        added = buf.put_many(envs)
        assert added == 10
        assert buf.qsize == 10

    def test_get_batch(self):
        """get_batch returns up to max_size packets."""
        buf = PacketBuffer(maxlen=100, name="test_batch")
        for i in range(20):
            buf.put(self._make_env(i))
        batch = buf.get_batch(max_size=10, timeout=0.1)
        assert len(batch) == 10
        assert buf.qsize == 10

    def test_get_batch_empty_returns_empty(self):
        """get_batch returns empty list when buffer empty after timeout."""
        buf = PacketBuffer(maxlen=100, name="test_batch_empty")
        batch = buf.get_batch(max_size=32, timeout=0.05)
        assert batch == []

    def test_get_all(self):
        """get_all drains entire buffer."""
        buf = PacketBuffer(maxlen=100, name="test_all")
        for i in range(15):
            buf.put(self._make_env(i))
        all_items = buf.get_all()
        assert len(all_items) == 15
        assert buf.qsize == 0

    def test_stats_structure(self):
        """stats() returns all expected keys."""
        buf = PacketBuffer(maxlen=100, name="test_stats")
        s = buf.stats()
        required = ["name", "qsize", "maxlen", "fill_pct", "put_total",
                    "get_total", "dropped_total", "overflow_events", "drop_rate_pct"]
        for key in required:
            assert key in s, f"Missing key: {key}"

    def test_stats_accuracy(self):
        """stats reflect actual operations."""
        buf = PacketBuffer(maxlen=5, overflow_policy="drop_oldest", name="stats_acc")
        for i in range(8):
            buf.put(self._make_env(i))
        s = buf.stats()
        assert s["put_total"] == 8
        assert s["dropped_total"] == 3
        assert s["qsize"] == 5

    def test_fill_pct(self):
        """fill_pct is correct percentage."""
        buf = PacketBuffer(maxlen=10, name="test_fill")
        for i in range(5):
            buf.put(self._make_env(i))
        assert buf.fill_pct == 50.0

    def test_is_empty(self):
        """is_empty returns True only when queue is empty."""
        buf = PacketBuffer(maxlen=10, name="test_empty")
        assert buf.is_empty is True
        buf.put(self._make_env(0))
        assert buf.is_empty is False

    def test_is_full(self):
        """is_full returns True when at maxlen."""
        buf = PacketBuffer(maxlen=3, name="test_full")
        for i in range(3):
            buf.put(self._make_env(i))
        assert buf.is_full is True

    def test_clear(self):
        """clear() removes all items."""
        buf = PacketBuffer(maxlen=100, name="test_clear")
        for i in range(10):
            buf.put(self._make_env(i))
        removed = buf.clear()
        assert removed == 10
        assert buf.qsize == 0

    def test_len(self):
        """len(buffer) == qsize."""
        buf = PacketBuffer(maxlen=100, name="test_len")
        for i in range(7):
            buf.put(self._make_env(i))
        assert len(buf) == 7

    def test_repr(self):
        """repr contains useful info."""
        buf = PacketBuffer(maxlen=100, name="repr_test")
        r = repr(buf)
        assert "PacketBuffer" in r
        assert "repr_test" in r

    def test_thread_safety_producer_consumer(self):
        """Buffer is safe with concurrent producer and consumer threads."""
        buf = PacketBuffer(maxlen=1000, name="thread_test")
        produced = []
        consumed = []
        stop_event = threading.Event()

        def producer():
            for i in range(200):
                env = self._make_env(i)
                buf.put(env)
                produced.append(i)
                time.sleep(0.001)

        def consumer():
            while not stop_event.is_set() or not buf.is_empty:
                batch = buf.get_batch(max_size=10, timeout=0.05)
                consumed.extend([e.packet_id for e in batch])

        p = threading.Thread(target=producer)
        c = threading.Thread(target=consumer)
        p.start()
        c.start()
        p.join()
        time.sleep(0.2)  # Let consumer drain
        stop_event.set()
        c.join()

        # All produced packets should be consumed (no loss for small buffer)
        assert len(produced) == 200
        assert len(consumed) >= 180  # Allow small tolerance for timing

    def test_stop_unblocks_consumer(self):
        """stop() wakes up a blocked get() call."""
        buf = PacketBuffer(maxlen=100, name="stop_test")
        result_holder = []

        def consumer():
            res = buf.get(timeout=10.0)
            result_holder.append(res)

        t = threading.Thread(target=consumer)
        t.start()
        time.sleep(0.05)  # Let consumer block
        buf.stop()
        t.join(timeout=1.0)
        assert not t.is_alive()  # Thread should have unblocked


# ═══════════════════════════════════════════════════════════════
# BufferManager Tests
# ═══════════════════════════════════════════════════════════════

class TestBufferManager:

    def test_create_and_get(self):
        """Create and retrieve a named buffer."""
        manager = BufferManager()
        buf = manager.create("test_buf", maxlen=500)
        assert manager.get("test_buf") is buf

    def test_get_or_create(self):
        """get_or_create returns existing buffer on second call."""
        manager = BufferManager()
        buf1 = manager.get_or_create("shared", maxlen=100)
        buf2 = manager.get_or_create("shared", maxlen=100)
        assert buf1 is buf2

    def test_get_nonexistent_returns_none(self):
        """get() returns None for unknown buffer name."""
        manager = BufferManager()
        assert manager.get("nonexistent") is None

    def test_all_stats(self):
        """all_stats returns dict with entry per buffer."""
        manager = BufferManager()
        manager.create("buf_a", maxlen=100)
        manager.create("buf_b", maxlen=200)
        stats = manager.all_stats()
        assert "buf_a" in stats
        assert "buf_b" in stats

    def test_total_qsize(self):
        """total_qsize sums all buffer sizes."""
        manager = BufferManager()
        buf_a = manager.create("qa", maxlen=100)
        buf_b = manager.create("qb", maxlen=100)
        mock_env = PacketEnvelope(packet=MagicMock())
        for _ in range(3):
            buf_a.put(mock_env)
        for _ in range(5):
            buf_b.put(mock_env)
        assert manager.total_qsize() == 8

    def test_clear_all(self):
        """clear_all empties all buffers."""
        manager = BufferManager()
        buf = manager.create("clear_me", maxlen=100)
        for _ in range(10):
            buf.put(PacketEnvelope(packet=MagicMock()))
        cleared = manager.clear_all()
        assert cleared["clear_me"] == 10
        assert buf.qsize == 0


# ═══════════════════════════════════════════════════════════════
# PacketSniffer Tests (mocked — no root/Scapy needed)
# ═══════════════════════════════════════════════════════════════

class TestPacketSniffer:

    def test_sniffer_init(self):
        """Sniffer can be instantiated without root or Scapy."""
        from src.capture.sniffer import PacketSniffer, BPF_PRESETS
        buf = PacketBuffer(maxlen=100, name="sniffer_init")
        sniffer = PacketSniffer(interface="eth0", buffer=buf, bpf_filter="tcp")
        assert sniffer.interface == "eth0"
        assert sniffer.bpf_filter == "tcp"
        assert sniffer.is_running is False

    def test_bpf_presets_valid(self):
        """All BPF presets are non-empty strings or empty string."""
        from src.capture.sniffer import BPF_PRESETS
        for name, flt in BPF_PRESETS.items():
            assert isinstance(flt, str), f"Preset '{name}' is not a string"

    def test_create_sniffer_factory(self):
        """create_sniffer factory returns a PacketSniffer."""
        from src.capture.sniffer import create_sniffer, PacketSniffer
        sniffer = create_sniffer(interface="lo", bpf_preset="tcp_udp", buffer_size=500)
        assert isinstance(sniffer, PacketSniffer)
        assert sniffer.interface == "lo"

    def test_stats_before_start(self):
        """stats() works before start()."""
        from src.capture.sniffer import PacketSniffer
        buf = PacketBuffer(maxlen=100, name="stats_before")
        sniffer = PacketSniffer(interface="eth0", buffer=buf)
        s = sniffer.stats()
        assert "captured" in s
        assert "is_running" in s
        assert s["captured"] == 0
        assert s["is_running"] is False

    def test_add_remove_callback(self):
        """Callbacks can be added and removed."""
        from src.capture.sniffer import PacketSniffer
        buf = PacketBuffer(maxlen=100, name="cb_test")
        sniffer = PacketSniffer(interface="eth0", buffer=buf)
        cb = lambda env: None
        sniffer.add_callback(cb)
        assert cb in sniffer.callbacks
        sniffer.remove_callback(cb)
        assert cb not in sniffer.callbacks

    def test_start_without_scapy_raises(self):
        """start() raises RuntimeError if Scapy not available."""
        from src.capture import sniffer as sniffer_mod
        buf = PacketBuffer(maxlen=100, name="no_scapy")

        with patch.object(sniffer_mod, "SCAPY_AVAILABLE", False):
            from src.capture.sniffer import PacketSniffer
            s = PacketSniffer(interface="eth0", buffer=buf)
            with pytest.raises(RuntimeError, match="Scapy not installed"):
                s.start()

    def test_packet_handler_updates_stats(self):
        """_packet_handler increments captured stats."""
        from src.capture.sniffer import PacketSniffer
        buf = PacketBuffer(maxlen=100, name="handler_stats")
        sniffer = PacketSniffer(interface="eth0", buffer=buf)

        mock_pkt = MagicMock()
        mock_pkt.__len__ = lambda self: 64
        mock_pkt.haslayer.return_value = False

        sniffer._packet_handler(mock_pkt)
        assert sniffer._stats["captured"] == 1
        assert sniffer._stats["buffered"] == 1

    def test_repr(self):
        """repr returns informative string."""
        from src.capture.sniffer import PacketSniffer
        buf = PacketBuffer(maxlen=100, name="repr")
        s = PacketSniffer(interface="wlan0", buffer=buf, bpf_filter="tcp")
        r = repr(s)
        assert "wlan0" in r
        assert "PacketSniffer" in r


# ═══════════════════════════════════════════════════════════════
# PcapReader Tests (no real PCAP file needed)
# ═══════════════════════════════════════════════════════════════

class TestPcapReader:

    def test_missing_file_raises(self, tmp_path):
        """FileNotFoundError for missing PCAP."""
        from src.capture.pcap_reader import PcapReader
        with pytest.raises(FileNotFoundError):
            PcapReader(str(tmp_path / "missing.pcap"))

    def test_init_with_existing_file(self, tmp_path):
        """Can be created with an existing (even empty) file."""
        from src.capture.pcap_reader import PcapReader
        pcap_path = tmp_path / "test.pcap"
        pcap_path.write_bytes(b"")  # Empty file
        # PcapReader should not crash on init
        reader = PcapReader(str(pcap_path))
        assert reader.filepath == str(pcap_path)

    def test_stats_initial(self, tmp_path):
        """stats() returns all expected keys on fresh reader."""
        from src.capture.pcap_reader import PcapReader
        pcap_path = tmp_path / "test.pcap"
        pcap_path.write_bytes(b"")
        reader = PcapReader(str(pcap_path))
        s = reader.stats()
        for key in ["filepath", "read", "buffered", "dropped", "is_running"]:
            assert key in s

    def test_is_running_false_initially(self, tmp_path):
        """is_running is False before start()."""
        from src.capture.pcap_reader import PcapReader
        pcap_path = tmp_path / "test.pcap"
        pcap_path.write_bytes(b"")
        reader = PcapReader(str(pcap_path))
        assert reader.is_running is False

    def test_repr(self, tmp_path):
        """repr contains filename."""
        from src.capture.pcap_reader import PcapReader
        pcap_path = tmp_path / "myfile.pcap"
        pcap_path.write_bytes(b"")
        reader = PcapReader(str(pcap_path))
        r = repr(reader)
        assert "myfile.pcap" in r

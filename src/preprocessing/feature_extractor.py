"""
NetGuard IDS — Feature Extractor
Converts raw network packets (Scapy) into a 41-dimensional NSL-KDD-compatible
feature vector. Maintains a sliding window of recent connections to compute
traffic-based features.

Reference: W. Lee & S. Stolfo (2000) — "A framework for constructing features
and models for intrusion detection systems" — ACM TISS Vol.3 No.4
"""

import time
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scapy.all import Packet, TCP, UDP, ICMP, IP, Raw
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────
# Feature column names (41 NSL-KDD features)
# ─────────────────────────────────────────────

FEATURE_NAMES = [
    # Basic (9)
    "duration",           # Length of connection in seconds
    "protocol_type",      # tcp, udp, icmp
    "service",            # Network service (http, ftp, ssh…)
    "flag",               # Normal or error status of connection
    "src_bytes",          # Bytes sent source→destination
    "dst_bytes",          # Bytes sent destination→source
    "land",               # 1 if same src/dst host:port
    "wrong_fragment",     # Number of wrong fragments
    "urgent",             # Number of urgent packets
    # Content / domain knowledge (13)
    "hot",                # Number of "hot" indicators
    "num_failed_logins",  # Failed login attempts
    "logged_in",          # 1 if successfully logged in
    "num_compromised",    # Compromised conditions
    "root_shell",         # 1 if root shell obtained
    "su_attempted",       # 1 if su root attempted
    "num_root",           # Number of root accesses
    "num_file_creations", # File creation operations
    "num_shells",         # Shell prompts
    "num_access_files",   # Operations on access control files
    "num_outbound_cmds",  # Outbound commands in ftp session
    "is_host_login",      # 1 if login belongs to "hot" list
    "is_guest_login",     # 1 if guest login
    # Traffic — 2-second window (9)
    "count",              # Connections to same host (last 2s)
    "srv_count",          # Connections to same service (last 2s)
    "serror_rate",        # % connections with SYN errors
    "srv_serror_rate",    # % same-service with SYN errors
    "rerror_rate",        # % connections with REJ errors
    "srv_rerror_rate",    # % same-service with REJ errors
    "same_srv_rate",      # % connections to same service
    "diff_srv_rate",      # % connections to different service
    "srv_diff_host_rate", # % different hosts (same service)
    # Traffic — 100-connection window (10)
    "dst_host_count",              # Count for destination host
    "dst_host_srv_count",          # Connections to same port
    "dst_host_same_srv_rate",      # % same service
    "dst_host_diff_srv_rate",      # % different service
    "dst_host_same_src_port_rate", # % same src port
    "dst_host_srv_diff_host_rate", # % different host
    "dst_host_serror_rate",        # % SYN errors
    "dst_host_srv_serror_rate",    # % SYN errors (same srv)
    "dst_host_rerror_rate",        # % REJ errors
    "dst_host_srv_rerror_rate",    # % REJ errors (same srv)
]

assert len(FEATURE_NAMES) == 41, f"Expected 41 features, got {len(FEATURE_NAMES)}"

# ─────────────────────────────────────────────
# Service mapping from port numbers
# ─────────────────────────────────────────────
PORT_SERVICE_MAP = {
    20:   "ftp_data",
    21:   "ftp",
    22:   "ssh",
    23:   "telnet",
    25:   "smtp",
    53:   "domain",
    80:   "http",
    110:  "pop_3",
    119:  "nntp",
    143:  "imap4",
    443:  "http_443",
    445:  "netbios_ssn",
    513:  "login",
    514:  "shell",
    515:  "printer",
    587:  "smtp",
    631:  "printer",
    993:  "imap4",
    995:  "pop_3",
    8080: "http_8001",
    8443: "http_443",
}

# TCP flag combinations → NSL-KDD flag codes
TCP_FLAG_MAP = {
    0x002:  "S0",   # SYN only
    0x012:  "S1",   # SYN+ACK
    0x018:  "SF",   # PSH+ACK (established)
    0x010:  "SF",   # ACK
    0x004:  "RSTO", # RST
    0x014:  "RSTR", # RST+ACK
    0x001:  "OTH",  # FIN
    0x011:  "SF",   # FIN+ACK
}


# ─────────────────────────────────────────────
# Connection record
# ─────────────────────────────────────────────

@dataclass
class ConnectionRecord:
    """Tracks a single TCP/UDP connection."""
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    service: str
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    src_bytes: int = 0
    dst_bytes: int = 0
    flag: str = "OTH"
    wrong_fragment: int = 0
    urgent: int = 0
    # Content features (requires DPI)
    hot: int = 0
    num_failed_logins: int = 0
    logged_in: int = 0
    num_compromised: int = 0
    root_shell: int = 0
    su_attempted: int = 0
    num_root: int = 0
    num_file_creations: int = 0
    num_shells: int = 0
    num_access_files: int = 0
    num_outbound_cmds: int = 0
    is_host_login: int = 0
    is_guest_login: int = 0

    @property
    def duration(self) -> float:
        if self.end_time:
            return self.end_time - self.start_time
        return time.time() - self.start_time

    @property
    def land(self) -> int:
        return int(
            self.src_ip == self.dst_ip and
            self.src_port == self.dst_port
        )

    @property
    def connection_key(self) -> str:
        return f"{self.src_ip}:{self.src_port}-{self.dst_ip}:{self.dst_port}"


# ═══════════════════════════════════════════════════════════════
# Main Feature Extractor
# ═══════════════════════════════════════════════════════════════

class FeatureExtractor:
    """
    Stateful feature extractor that maintains sliding windows of connections
    to compute time-based and host-based traffic features.

    Usage:
        extractor = FeatureExtractor()
        features = extractor.packet_to_features(scapy_packet)
        # returns pd.Series with 41 named features, or None if non-IP
    """

    def __init__(
        self,
        window_2s: float = 2.0,
        window_100: int = 100,
        max_history: int = 5000,
    ):
        self.window_2s = window_2s
        self.window_100 = window_100
        self.max_history = max_history

        # Active connections (key → ConnectionRecord)
        self._active: Dict[str, ConnectionRecord] = {}

        # Recent completed connections (for window features)
        self._history: deque = deque(maxlen=max_history)

        # Thread safety
        self._lock = threading.Lock()

    # ─────────────────────────────────────────
    # Packet → features (main entry point)
    # ─────────────────────────────────────────

    def packet_to_features(self, packet) -> Optional[pd.Series]:
        """
        Convert a Scapy packet to a 41-feature vector.

        Args:
            packet: Scapy Packet object

        Returns:
            pd.Series with FEATURE_NAMES index, or None if not IP
        """
        if not SCAPY_AVAILABLE:
            raise RuntimeError("Scapy not installed. Run: pip install scapy")

        if not packet.haslayer(IP):
            return None

        ip_layer = packet[IP]
        src_ip = ip_layer.src
        dst_ip = ip_layer.dst

        # Determine protocol and ports
        protocol, src_port, dst_port, flag = self._extract_transport(packet)
        if protocol is None:
            return None

        service = PORT_SERVICE_MAP.get(dst_port, "other")

        # Get or create connection record
        with self._lock:
            conn = self._get_or_create_connection(
                src_ip, dst_ip, src_port, dst_port,
                protocol, service, flag
            )

            # Update byte counts
            pkt_len = len(packet)
            conn.src_bytes += pkt_len

            # Check for urgent TCP
            if packet.haslayer(TCP):
                tcp = packet[TCP]
                if tcp.urgptr > 0:
                    conn.urgent += 1

            # Detect FIN/RST → close connection
            if packet.haslayer(TCP):
                tcp_flags = packet[TCP].flags
                if tcp_flags & 0x001 or tcp_flags & 0x004:  # FIN or RST
                    conn.end_time = time.time()
                    self._history.append(conn)
                    del self._active[conn.connection_key]

            # Compute all 41 features
            features = self._compute_features(conn)

        return pd.Series(features, index=FEATURE_NAMES)

    def dict_to_features(self, data: dict) -> pd.Series:
        """
        Convert a pre-parsed connection dict to features.
        Used when loading from CSV datasets.

        Args:
            data: dict with connection fields

        Returns:
            pd.Series with 41 named features
        """
        features = {}
        for name in FEATURE_NAMES:
            features[name] = data.get(name, 0)

        # Handle categorical as-is (normalizer handles encoding)
        return pd.Series(features, index=FEATURE_NAMES)

    # ─────────────────────────────────────────
    # Transport layer parsing
    # ─────────────────────────────────────────

    def _extract_transport(
        self, packet
    ) -> Tuple[Optional[str], int, int, str]:
        """Extract protocol, ports, and flag from packet."""
        if packet.haslayer(TCP):
            tcp = packet[TCP]
            src_port = tcp.sport
            dst_port = tcp.dport
            flag = TCP_FLAG_MAP.get(int(tcp.flags) & 0x03F, "OTH")
            return "tcp", src_port, dst_port, flag

        elif packet.haslayer(UDP):
            udp = packet[UDP]
            return "udp", udp.sport, udp.dport, "SF"

        elif packet.haslayer(ICMP):
            return "icmp", 0, 0, "SF"

        return None, 0, 0, "OTH"

    # ─────────────────────────────────────────
    # Connection management
    # ─────────────────────────────────────────

    def _get_or_create_connection(
        self,
        src_ip: str, dst_ip: str,
        src_port: int, dst_port: int,
        protocol: str, service: str, flag: str,
    ) -> ConnectionRecord:
        """Get existing connection or create new one."""
        key = f"{src_ip}:{src_port}-{dst_ip}:{dst_port}"
        if key not in self._active:
            self._active[key] = ConnectionRecord(
                src_ip=src_ip, dst_ip=dst_ip,
                src_port=src_port, dst_port=dst_port,
                protocol=protocol, service=service, flag=flag,
            )
        else:
            # Update flag if connection progressed
            conn = self._active[key]
            if flag != "OTH":
                conn.flag = flag
        return self._active[key]

    # ─────────────────────────────────────────
    # Feature computation
    # ─────────────────────────────────────────

    def _compute_features(self, conn: ConnectionRecord) -> Dict:
        """Compute all 41 features for a connection."""
        now = time.time()

        # ── Basic features ────────────────────────────────────
        features = {
            "duration":           conn.duration,
            "protocol_type":      conn.protocol,
            "service":            conn.service,
            "flag":               conn.flag,
            "src_bytes":          conn.src_bytes,
            "dst_bytes":          conn.dst_bytes,
            "land":               conn.land,
            "wrong_fragment":     conn.wrong_fragment,
            "urgent":             conn.urgent,
        }

        # ── Content features ──────────────────────────────────
        features.update({
            "hot":                conn.hot,
            "num_failed_logins":  conn.num_failed_logins,
            "logged_in":          conn.logged_in,
            "num_compromised":    conn.num_compromised,
            "root_shell":         conn.root_shell,
            "su_attempted":       conn.su_attempted,
            "num_root":           conn.num_root,
            "num_file_creations": conn.num_file_creations,
            "num_shells":         conn.num_shells,
            "num_access_files":   conn.num_access_files,
            "num_outbound_cmds":  conn.num_outbound_cmds,
            "is_host_login":      conn.is_host_login,
            "is_guest_login":     conn.is_guest_login,
        })

        # ── 2-second window features ──────────────────────────
        window_conns = self._get_window_2s(conn.dst_ip, now)
        tw = self._compute_time_window_features(conn, window_conns)
        features.update(tw)

        # ── 100-connection host features ──────────────────────
        host_conns = self._get_window_100(conn.dst_ip)
        hw = self._compute_host_window_features(conn, host_conns)
        features.update(hw)

        return features

    def _get_window_2s(
        self, dst_ip: str, now: float
    ) -> List[ConnectionRecord]:
        """Get connections to same host in last 2 seconds."""
        cutoff = now - self.window_2s
        return [
            c for c in self._history
            if c.dst_ip == dst_ip and c.start_time >= cutoff
        ]

    def _get_window_100(self, dst_ip: str) -> List[ConnectionRecord]:
        """Get last 100 connections to same host."""
        conns = [c for c in self._history if c.dst_ip == dst_ip]
        return conns[-self.window_100:]

    def _compute_time_window_features(
        self,
        conn: ConnectionRecord,
        window: List[ConnectionRecord],
    ) -> Dict:
        """Compute 2-second time window features (count, rates)."""
        n = len(window)
        if n == 0:
            return {
                "count": 0, "srv_count": 0,
                "serror_rate": 0.0, "srv_serror_rate": 0.0,
                "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
                "same_srv_rate": 0.0, "diff_srv_rate": 0.0,
                "srv_diff_host_rate": 0.0,
            }

        same_srv = [c for c in window if c.service == conn.service]
        syn_errors = sum(1 for c in window if c.flag in ("S0", "S1"))
        rej_errors = sum(1 for c in window if c.flag == "REJ")
        srv_syn = sum(1 for c in same_srv if c.flag in ("S0", "S1"))
        srv_rej = sum(1 for c in same_srv if c.flag == "REJ")
        diff_srv_hosts = len(set(c.src_ip for c in same_srv
                                 if c.dst_ip != conn.dst_ip))

        return {
            "count":               n,
            "srv_count":           len(same_srv),
            "serror_rate":         syn_errors / n,
            "srv_serror_rate":     srv_syn / max(len(same_srv), 1),
            "rerror_rate":         rej_errors / n,
            "srv_rerror_rate":     srv_rej / max(len(same_srv), 1),
            "same_srv_rate":       len(same_srv) / n,
            "diff_srv_rate":       (n - len(same_srv)) / n,
            "srv_diff_host_rate":  diff_srv_hosts / max(len(same_srv), 1),
        }

    def _compute_host_window_features(
        self,
        conn: ConnectionRecord,
        window: List[ConnectionRecord],
    ) -> Dict:
        """Compute 100-connection host-based features."""
        n = len(window)
        if n == 0:
            return {
                "dst_host_count": 0,
                "dst_host_srv_count": 0,
                "dst_host_same_srv_rate": 0.0,
                "dst_host_diff_srv_rate": 0.0,
                "dst_host_same_src_port_rate": 0.0,
                "dst_host_srv_diff_host_rate": 0.0,
                "dst_host_serror_rate": 0.0,
                "dst_host_srv_serror_rate": 0.0,
                "dst_host_rerror_rate": 0.0,
                "dst_host_srv_rerror_rate": 0.0,
            }

        same_srv = [c for c in window if c.service == conn.service]
        same_port = [c for c in window if c.dst_port == conn.dst_port]
        syn_err = sum(1 for c in window if c.flag in ("S0", "S1"))
        rej_err = sum(1 for c in window if c.flag == "REJ")
        srv_syn = sum(1 for c in same_srv if c.flag in ("S0", "S1"))
        srv_rej = sum(1 for c in same_srv if c.flag == "REJ")
        diff_hosts = len(set(c.src_ip for c in same_srv
                             if c.dst_ip != conn.dst_ip))

        return {
            "dst_host_count":               n,
            "dst_host_srv_count":           len(same_port),
            "dst_host_same_srv_rate":       len(same_srv) / n,
            "dst_host_diff_srv_rate":       (n - len(same_srv)) / n,
            "dst_host_same_src_port_rate":  len(same_port) / n,
            "dst_host_srv_diff_host_rate":  diff_hosts / max(len(same_srv), 1),
            "dst_host_serror_rate":         syn_err / n,
            "dst_host_srv_serror_rate":     srv_syn / max(len(same_srv), 1),
            "dst_host_rerror_rate":         rej_err / n,
            "dst_host_srv_rerror_rate":     srv_rej / max(len(same_srv), 1),
        }

    # ─────────────────────────────────────────
    # Batch extraction from DataFrame
    # ─────────────────────────────────────────

    def extract_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract/validate features from a loaded dataset DataFrame.
        Ensures all 41 columns exist and are correctly typed.

        Args:
            df: DataFrame with any set of columns

        Returns:
            DataFrame with exactly 41 FEATURE_NAMES columns
        """
        result = pd.DataFrame(index=df.index)

        for col in FEATURE_NAMES:
            if col in df.columns:
                result[col] = df[col]
            else:
                result[col] = 0  # Fill missing with zero

        return result


# ─────────────────────────────────────────────
# Standalone feature vector builder for API
# ─────────────────────────────────────────────

def build_feature_vector(
    duration: float = 0,
    protocol_type: str = "tcp",
    service: str = "http",
    flag: str = "SF",
    src_bytes: int = 0,
    dst_bytes: int = 0,
    **kwargs,
) -> pd.Series:
    """
    Build a feature vector from keyword arguments.
    Used by the API for manual/test classification requests.
    """
    data = {
        "duration": duration,
        "protocol_type": protocol_type,
        "service": service,
        "flag": flag,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
    }
    # Apply defaults for all other features
    for name in FEATURE_NAMES:
        if name not in data:
            data[name] = kwargs.get(name, 0)

    return pd.Series(data, index=FEATURE_NAMES)

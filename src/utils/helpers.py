"""
NetGuard IDS — Shared Utility Helpers
Common helper functions used across multiple modules.
"""

import time
import hashlib
import ipaddress
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
# Time helpers
# ─────────────────────────────────────────────

def now_utc() -> float:
    """Return current UTC timestamp as float."""
    return time.time()


def ts_to_iso(ts: float) -> str:
    """Convert Unix timestamp to ISO 8601 string."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def ts_to_human(ts: float) -> str:
    """Convert Unix timestamp to human-readable UTC string."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


def format_uptime(seconds: float) -> str:
    """Format seconds as human-readable uptime string."""
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    h = s // 3600
    m = (s % 3600) // 60
    return f"{h}h {m}m {s % 60}s"


# ─────────────────────────────────────────────
# Network helpers
# ─────────────────────────────────────────────

def is_valid_ip(ip: str) -> bool:
    """Return True if the string is a valid IPv4 or IPv6 address."""
    try:
        ipaddress.ip_address(ip)
        return True
    except ValueError:
        return False


def is_private_ip(ip: str) -> bool:
    """Return True if the IP is in a private/RFC1918 range."""
    try:
        return ipaddress.ip_address(ip).is_private
    except ValueError:
        return False


def sanitize_ip(ip: Optional[str]) -> str:
    """Return a safe IP string, defaulting to '0.0.0.0' if invalid."""
    if not ip:
        return "0.0.0.0"
    return ip if is_valid_ip(ip) else "0.0.0.0"


def port_to_service(port: int, protocol: str = "tcp") -> str:
    """Map common port numbers to service names."""
    PORT_MAP = {
        20: "ftp_data", 21: "ftp", 22: "ssh", 23: "telnet",
        25: "smtp", 53: "domain", 80: "http", 110: "pop_3",
        119: "nntp", 143: "imap4", 443: "http_443", 514: "shell",
        587: "smtp", 993: "imap4", 995: "pop_3", 3306: "sql_net",
        5432: "sql_net", 6379: "other", 8080: "http_8001",
        8443: "http_443",
    }
    return PORT_MAP.get(port, "other")


# ─────────────────────────────────────────────
# Hashing / ID helpers
# ─────────────────────────────────────────────

def make_connection_key(
    src_ip: str, src_port: int,
    dst_ip: str, dst_port: int,
    protocol: str = "tcp",
) -> str:
    """Create a canonical connection identifier string."""
    return f"{protocol}:{src_ip}:{src_port}-{dst_ip}:{dst_port}"


def short_hash(text: str, length: int = 8) -> str:
    """Return a short hex hash of the input string."""
    return hashlib.md5(text.encode()).hexdigest()[:length]


# ─────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────

def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value to [min_val, max_val]."""
    return max(min_val, min(max_val, value))


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide safely, returning default when denominator is zero."""
    if denominator == 0:
        return default
    return numerator / denominator


def flatten_dict(d: Dict, parent_key: str = "", sep: str = ".") -> Dict:
    """Flatten a nested dictionary with dot-separated keys."""
    items: List[Tuple] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """Split a list into chunks of at most chunk_size items."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


# ─────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────

def format_bytes(num_bytes: int) -> str:
    """Format byte count as human-readable string (KB, MB, GB)."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0  # type: ignore
    return f"{num_bytes:.1f} PB"


def format_count(n: int) -> str:
    """Format large integers with commas: 1234567 → '1,234,567'."""
    return f"{n:,}"


def truncate(text: str, max_len: int = 50, suffix: str = "…") -> str:
    """Truncate a string to max_len characters."""
    if len(text) <= max_len:
        return text
    return text[:max_len - len(suffix)] + suffix

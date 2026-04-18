"""
NetGuard IDS — Structured Logging Setup
Uses loguru for file + console logging with structured JSON output.
"""

import sys
import os
from pathlib import Path
from loguru import logger


def setup_logger(log_dir: str = "logs/", log_level: str = "INFO") -> None:
    """Configure loguru for structured, rotating file + console logging."""

    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Remove default handler
    logger.remove()

    # Console handler — human-readable
    logger.add(
        sys.stdout,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # File handler — JSON structured for log aggregation
    logger.add(
        os.path.join(log_dir, "netguard_{time:YYYY-MM-DD}.log"),
        level=log_level,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {name}:{line} | {message}",
        rotation="100 MB",
        retention="30 days",
        compression="gz",
        enqueue=True,  # Thread-safe async logging
        serialize=False,
    )

    # Separate alert log
    logger.add(
        os.path.join(log_dir, "alerts_{time:YYYY-MM-DD}.log"),
        level="WARNING",
        filter=lambda record: "ALERT" in record["extra"],
        format="{time} | {level} | {message} | {extra}",
        rotation="50 MB",
        retention="90 days",
        enqueue=True,
    )

    logger.info(f"Logger initialized — level={log_level}, dir={log_dir}")


def get_logger(name: str):
    """Get a named logger bound to a module context."""
    return logger.bind(module=name)


# ─────────────────────────────────────────────
# Convenience log functions for alerts
# ─────────────────────────────────────────────

def log_alert(
    attack_type: str,
    confidence: float,
    src_ip: str = "unknown",
    dst_ip: str = "unknown",
    protocol: str = "unknown",
    severity: str = "medium",
) -> None:
    """Structured alert log entry."""
    logger.bind(ALERT=True).warning(
        f"INTRUSION DETECTED | {attack_type} | conf={confidence:.3f} | "
        f"{src_ip} → {dst_ip} | proto={protocol} | severity={severity}"
    )


def log_packet(src_ip: str, dst_ip: str, proto: str, size: int) -> None:
    """Debug-level packet log."""
    logger.debug(f"PKT {proto} {src_ip} → {dst_ip} ({size}B)")

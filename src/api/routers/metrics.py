"""
NetGuard IDS — Metrics Router
Endpoints for system health and performance monitoring.

Routes:
    GET /api/v1/metrics           — Combined system metrics snapshot
    GET /api/v1/metrics/engine    — Detection engine metrics
    GET /api/v1/metrics/alerts    — Alert manager metrics
    GET /api/v1/metrics/system    — OS-level (CPU, RAM)
"""

import time
from typing import Optional

from fastapi import APIRouter

from src.api.schemas import (
    SystemMetricsResponse, EngineMetricsResponse,
    AlertManagerMetricsResponse, CaptureMetricsResponse,
)
from src.detection.engine import get_engine
from src.alerts.alert_manager import get_alert_manager
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/metrics", tags=["Metrics"])


def _get_system_resources() -> dict:
    """Get CPU and memory usage via psutil (optional dependency)."""
    try:
        import psutil
        return {
            "cpu_percent":  psutil.cpu_percent(interval=0.1),
            "memory_mb":    psutil.Process().memory_info().rss / (1024 * 1024),
            "memory_pct":   psutil.virtual_memory().percent,
        }
    except ImportError:
        return {"cpu_percent": None, "memory_mb": None, "memory_pct": None}


@router.get(
    "",
    response_model=SystemMetricsResponse,
    summary="Combined system metrics snapshot",
    description="Returns engine, alert manager, and capture agent metrics in one call.",
)
async def get_all_metrics() -> SystemMetricsResponse:
    """Full system metrics snapshot."""
    engine = get_engine()
    engine_status = engine.get_status()
    engine_metrics = engine_status.get("metrics", {})

    alert_stats = get_alert_manager().stats()

    return SystemMetricsResponse(
        engine=EngineMetricsResponse(
            is_loaded=engine_status.get("is_loaded", False),
            model_name=engine_status.get("model_name", "none"),
            dataset=engine_status.get("dataset", "none"),
            n_features=engine_status.get("n_features", 0),
            uptime_sec=engine_status.get("uptime_sec", 0.0),
            total_classified=engine_metrics.get("total_classified", 0),
            total_attacks=engine_metrics.get("total_attacks", 0),
            attack_rate_pct=engine_metrics.get("attack_rate_pct", 0.0),
            throughput_per_sec=engine_metrics.get("throughput_per_sec", 0.0),
            avg_latency_ms=engine_metrics.get("avg_latency_ms", 0.0),
            p95_latency_ms=engine_metrics.get("p95_latency_ms", 0.0),
            class_distribution=engine_metrics.get("class_distribution", {}),
        ),
        capture=CaptureMetricsResponse(
            is_running=False,  # Updated by capture agent via /detections/ingest
        ),
        alerts=AlertManagerMetricsResponse(
            evaluated=alert_stats.get("evaluated", 0),
            triggered=alert_stats.get("triggered", 0),
            suppressed_dedup=alert_stats.get("suppressed_dedup", 0),
            suppressed_rate=alert_stats.get("suppressed_rate", 0),
            suppressed_threshold=alert_stats.get("suppressed_threshold", 0),
            dispatched=alert_stats.get("dispatched", 0),
            dispatch_errors=alert_stats.get("dispatch_errors", 0),
            current_rate_per_min=alert_stats.get("current_rate_per_min", 0),
            history_size=alert_stats.get("history_size", 0),
            registered_notifiers=alert_stats.get("registered_notifiers", []),
        ),
        timestamp=time.time(),
    )


@router.get(
    "/engine",
    response_model=EngineMetricsResponse,
    summary="Detection engine performance metrics",
)
async def get_engine_metrics() -> EngineMetricsResponse:
    engine = get_engine()
    s = engine.get_status()
    m = s.get("metrics", {})
    return EngineMetricsResponse(
        is_loaded=s.get("is_loaded", False),
        model_name=s.get("model_name", "none"),
        dataset=s.get("dataset", "none"),
        n_features=s.get("n_features", 0),
        uptime_sec=s.get("uptime_sec", 0.0),
        total_classified=m.get("total_classified", 0),
        total_attacks=m.get("total_attacks", 0),
        attack_rate_pct=m.get("attack_rate_pct", 0.0),
        throughput_per_sec=m.get("throughput_per_sec", 0.0),
        avg_latency_ms=m.get("avg_latency_ms", 0.0),
        p95_latency_ms=m.get("p95_latency_ms", 0.0),
        class_distribution=m.get("class_distribution", {}),
    )


@router.get(
    "/alerts",
    response_model=AlertManagerMetricsResponse,
    summary="Alert manager statistics",
)
async def get_alert_metrics() -> AlertManagerMetricsResponse:
    s = get_alert_manager().stats()
    return AlertManagerMetricsResponse(
        evaluated=s.get("evaluated", 0),
        triggered=s.get("triggered", 0),
        suppressed_dedup=s.get("suppressed_dedup", 0),
        suppressed_rate=s.get("suppressed_rate", 0),
        suppressed_threshold=s.get("suppressed_threshold", 0),
        dispatched=s.get("dispatched", 0),
        dispatch_errors=s.get("dispatch_errors", 0),
        current_rate_per_min=s.get("current_rate_per_min", 0),
        history_size=s.get("history_size", 0),
        registered_notifiers=s.get("registered_notifiers", []),
    )


@router.get(
    "/system",
    summary="OS-level resource metrics (CPU, RAM)",
)
async def get_system_resources() -> dict:
    resources = _get_system_resources()
    return {
        "timestamp":    time.time(),
        **resources,
        "psutil_available": resources.get("cpu_percent") is not None,
    }


@router.get(
    "/websocket",
    summary="WebSocket connection stats",
)
async def get_websocket_stats() -> dict:
    from src.api.websocket import get_ws_manager
    return get_ws_manager().status()

"""
NetGuard IDS — Detection Router
REST endpoints for classifying network connections.

Routes:
    POST /api/v1/detect          — Classify a single connection
    POST /api/v1/detect/batch    — Classify up to 1000 connections
    POST /api/v1/detections/ingest — Receive from live capture agent
    GET  /api/v1/detect/status   — Engine status and metrics
"""

import time
import pandas as pd
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import (
    DetectionRequest, BatchDetectionRequest, DetectionResponse,
    BatchDetectionResponse, IngestDetectionRequest, EngineMetricsResponse,
    ErrorResponse,
)
from src.api.database import get_session, DetectionModel
from src.detection.engine import get_engine, DetectionResult
from src.alerts.alert_manager import get_alert_manager
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Detection"])


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _result_to_response(result: DetectionResult, inference_ms: float = 0.0) -> DetectionResponse:
    return DetectionResponse(
        predicted_class=result.predicted_class,
        predicted_label=result.predicted_label,
        confidence=result.confidence,
        is_attack=result.is_attack,
        severity=result.severity,
        scores=result.scores,
        model_used=result.model_used,
        timestamp=result.timestamp,
        src_ip=result.src_ip or None,
        dst_ip=result.dst_ip or None,
        protocol=result.protocol or None,
        inference_ms=round(inference_ms, 3),
        model_votes=result.model_votes or None,
    )


async def _persist_detection(
    result: DetectionResult,
    session: AsyncSession,
) -> None:
    """Background task: persist detection to DB."""
    try:
        from sqlalchemy import text
        src_ip = result.src_ip or "0.0.0.0"
        dst_ip = result.dst_ip or "0.0.0.0"
        await session.execute(
            text("""
                INSERT INTO detections
                    (timestamp, attack_type, confidence, is_attack, src_ip, dst_ip, protocol)
                VALUES
                    (to_timestamp(:ts), :attack_type, :confidence, :is_attack,
                     :src_ip::inet, :dst_ip::inet, :protocol)
            """),
            {
                "ts":          result.timestamp,
                "attack_type": result.predicted_label,
                "confidence":  round(result.confidence, 4),
                "is_attack":   result.is_attack,
                "src_ip":      src_ip,
                "dst_ip":      dst_ip,
                "protocol":    result.protocol or "unknown",
            }
        )
        await session.commit()
    except Exception as e:
        logger.debug(f"Detection persist error: {e}")


# ═══════════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════════

@router.post(
    "/detect",
    response_model=DetectionResponse,
    summary="Classify a single network connection",
    description=(
        "Submit one connection's feature vector for ML classification. "
        "Returns the predicted attack class, confidence score, and per-class probabilities. "
        "If an attack is detected above the configured threshold, an alert is automatically triggered."
    ),
    responses={
        200: {"description": "Classification result"},
        503: {"model": ErrorResponse, "description": "Detection engine not ready"},
    },
)
async def detect_single(
    request: DetectionRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_session),
) -> DetectionResponse:
    """Classify a single network connection."""
    engine = get_engine()
    if not engine.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection engine not loaded. Check model artifacts.",
        )

    t0 = time.time()
    try:
        features = request.to_feature_series()
        metadata = request.to_metadata()
        result = engine.detect(features, metadata=metadata)
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Classification failed: {str(e)}",
        )

    inference_ms = (time.time() - t0) * 1000

    # Evaluate for alerting
    alert_manager = get_alert_manager()
    alert_manager.evaluate(result)

    # Persist to DB in background (non-blocking)
    background_tasks.add_task(_persist_detection, result, db)

    logger.debug(
        f"detect: class={result.predicted_label} | "
        f"conf={result.confidence:.3f} | "
        f"ms={inference_ms:.1f}"
    )
    return _result_to_response(result, inference_ms)


@router.post(
    "/detect/batch",
    response_model=BatchDetectionResponse,
    summary="Classify a batch of connections (max 1000)",
    description=(
        "Submit up to 1000 connection feature vectors for bulk ML classification. "
        "More efficient than repeated single calls — uses vectorized inference. "
        "Attacks are automatically evaluated for alerting."
    ),
)
async def detect_batch(
    request: BatchDetectionRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_session),
) -> BatchDetectionResponse:
    """Classify a batch of connections."""
    engine = get_engine()
    if not engine.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection engine not loaded.",
        )

    t0 = time.time()
    connections = request.connections

    # Build DataFrame
    rows = []
    metadata_list = []
    for conn in connections:
        rows.append(conn.to_feature_series().to_dict())
        metadata_list.append(conn.to_metadata())

    features_df = pd.DataFrame(rows)

    try:
        results = engine.detect_batch(features_df, metadata_list=metadata_list)
    except Exception as e:
        logger.error(f"Batch detection error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch classification failed: {str(e)}",
        )

    batch_ms = (time.time() - t0) * 1000
    per_sample_ms = batch_ms / max(len(results), 1)

    # Trigger alerts
    alert_manager = get_alert_manager()
    for result in results:
        alert_manager.evaluate(result)

    responses = [_result_to_response(r, per_sample_ms) for r in results]
    attack_count = sum(1 for r in results if r.is_attack)

    logger.info(
        f"batch_detect: n={len(results)} | "
        f"attacks={attack_count} | "
        f"total_ms={batch_ms:.1f} | "
        f"per_sample={per_sample_ms:.2f}ms"
    )

    return BatchDetectionResponse(
        results=responses,
        total=len(results),
        attack_count=attack_count,
        normal_count=len(results) - attack_count,
        batch_ms=round(batch_ms, 2),
        per_sample_ms=round(per_sample_ms, 3),
    )


@router.post(
    "/detections/ingest",
    status_code=status.HTTP_201_CREATED,
    summary="Ingest detection from live capture agent",
    description=(
        "Endpoint called by the packet capture agent to record a detection result. "
        "Evaluates for alerting and persists to the detections table."
    ),
)
async def ingest_detection(
    request: IngestDetectionRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_session),
) -> dict:
    """Record a detection posted by the live capture agent."""
    # Reconstruct a minimal DetectionResult
    result = DetectionResult(
        predicted_class=request.predicted_class,
        predicted_label=request.attack_type,
        confidence=request.confidence,
        is_attack=request.is_attack,
        scores=request.scores or {},
        src_ip=request.src_ip or "",
        dst_ip=request.dst_ip or "",
        protocol=request.protocol or "",
        timestamp=request.timestamp or time.time(),
        model_used="live_capture",
    )

    # Alert evaluation
    if result.is_attack:
        alert_manager = get_alert_manager()
        alert_manager.evaluate(result)

    # Persist
    background_tasks.add_task(_persist_detection, result, db)

    return {"status": "recorded", "is_attack": result.is_attack}


@router.get(
    "/detect/status",
    response_model=EngineMetricsResponse,
    summary="Detection engine status and metrics",
)
async def get_detection_status() -> EngineMetricsResponse:
    """Return detection engine health and performance metrics."""
    engine = get_engine()
    status_data = engine.get_status()
    metrics = status_data.get("metrics", {})

    return EngineMetricsResponse(
        is_loaded=status_data["is_loaded"],
        model_name=status_data.get("model_name", "none"),
        dataset=status_data.get("dataset", "none"),
        n_features=status_data.get("n_features", 0),
        uptime_sec=status_data.get("uptime_sec", 0.0),
        total_classified=metrics.get("total_classified", 0),
        total_attacks=metrics.get("total_attacks", 0),
        attack_rate_pct=metrics.get("attack_rate_pct", 0.0),
        throughput_per_sec=metrics.get("throughput_per_sec", 0.0),
        avg_latency_ms=metrics.get("avg_latency_ms", 0.0),
        p95_latency_ms=metrics.get("p95_latency_ms", 0.0),
        class_distribution=metrics.get("class_distribution", {}),
    )

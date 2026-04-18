"""
NetGuard IDS — Alerts Router
REST endpoints for alert history, filtering, and management.

Routes:
    GET    /api/v1/alerts               — Paginated alert list
    GET    /api/v1/alerts/{alert_id}    — Single alert detail
    POST   /api/v1/alerts/acknowledge   — Acknowledge alerts
    GET    /api/v1/alerts/stats         — Aggregate statistics
    DELETE /api/v1/alerts/{alert_id}    — Delete (admin only)
    GET    /api/v1/alerts/recent        — Fast in-memory recent alerts
"""

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete, func, text
from uuid import UUID

from src.api.schemas import (
    AlertResponse, AlertListResponse, AlertStatsResponse,
    AcknowledgeRequest, SuccessResponse, ErrorResponse,
)
from src.api.database import (
    get_session, AlertModel,
    get_alerts_paginated, get_alert_stats, acknowledge_alert,
)
from src.alerts.alert_manager import get_alert_manager
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/alerts", tags=["Alerts"])


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _db_row_to_response(row: AlertModel) -> AlertResponse:
    return AlertResponse(
        alert_id=str(row.id),
        timestamp=row.timestamp.timestamp() if row.timestamp else 0.0,
        attack_type=row.attack_type,
        confidence=row.confidence,
        severity=row.severity,
        is_attack=True,
        src_ip=str(row.src_ip) if row.src_ip else None,
        dst_ip=str(row.dst_ip) if row.dst_ip else None,
        src_port=row.src_port,
        dst_port=row.dst_port,
        protocol=row.protocol,
        src_bytes=row.src_bytes,
        dst_bytes=row.dst_bytes,
        model_used=row.model_used,
        scores=row.raw_scores,
        acknowledged=row.acknowledged,
        notes=row.notes,
    )


# ═══════════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════════

@router.get(
    "",
    response_model=AlertListResponse,
    summary="List alerts with pagination and filtering",
    description=(
        "Retrieve paginated alert history. Supports filtering by attack type, "
        "severity, and time range. Results are sorted newest-first."
    ),
)
async def list_alerts(
    page: int = Query(default=1, ge=1, description="Page number"),
    page_size: int = Query(default=50, ge=1, le=200, description="Items per page"),
    attack_type: Optional[str] = Query(default=None, description="Filter by attack type"),
    severity: Optional[str] = Query(
        default=None,
        pattern="^(critical|high|medium|low)$",
        description="Filter by severity"
    ),
    since: Optional[datetime] = Query(default=None, description="Filter alerts after this datetime"),
    db: AsyncSession = Depends(get_session),
) -> AlertListResponse:
    """Return paginated alert list from database."""
    try:
        result = await get_alerts_paginated(
            session=db,
            page=page,
            page_size=page_size,
            attack_type=attack_type,
            severity=severity,
            since=since,
        )
    except Exception as e:
        logger.error(f"Alert list query failed: {e}")
        # Fallback: return from in-memory history
        manager = get_alert_manager()
        recent = manager.get_recent_alerts(limit=page_size)
        items = [AlertResponse.from_alert(a) for a in recent]
        return AlertListResponse(
            items=items,
            total=len(items),
            page=1,
            page_size=page_size,
            pages=1,
        )

    return AlertListResponse(
        items=[AlertResponse(**item) for item in result["items"]],
        total=result["total"],
        page=result["page"],
        page_size=result["page_size"],
        pages=result["pages"],
    )


@router.get(
    "/recent",
    response_model=List[AlertResponse],
    summary="Recent alerts from in-memory cache (fastest endpoint)",
    description=(
        "Returns the most recent alerts directly from the in-memory alert history. "
        "Much faster than the paginated DB query — ideal for dashboard polling."
    ),
)
async def get_recent_alerts(
    limit: int = Query(default=20, ge=1, le=200),
    attack_type: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
) -> List[AlertResponse]:
    """Return recent alerts from in-memory cache."""
    manager = get_alert_manager()
    alerts = manager.get_recent_alerts(
        limit=limit,
        attack_type=attack_type,
        severity=severity,
    )
    return [AlertResponse.from_alert(a) for a in alerts]


@router.get(
    "/stats",
    response_model=AlertStatsResponse,
    summary="Aggregate alert statistics",
)
async def get_alert_statistics(
    db: AsyncSession = Depends(get_session),
) -> AlertStatsResponse:
    """Return aggregated alert statistics from the database."""
    try:
        stats = await get_alert_stats(db)

        # Last alert timestamp
        last_row = (await db.execute(
            select(AlertModel.timestamp)
            .order_by(AlertModel.timestamp.desc())
            .limit(1)
        )).scalar()
        last_ts = last_row.timestamp() if last_row else None

        return AlertStatsResponse(
            total_alerts=stats["total_alerts"],
            unacknowledged=stats["unacknowledged"],
            by_attack_type=stats["by_attack_type"],
            by_severity=stats["by_severity"],
            last_alert_ts=last_ts,
        )
    except Exception as e:
        logger.error(f"Alert stats query failed: {e}")
        # Return from in-memory as fallback
        manager = get_alert_manager()
        mgr_stats = manager.stats()
        return AlertStatsResponse(
            total_alerts=mgr_stats.get("triggered", 0),
            unacknowledged=mgr_stats.get("triggered", 0),
            by_attack_type={},
            by_severity={},
        )


@router.get(
    "/{alert_id}",
    response_model=AlertResponse,
    summary="Get single alert by ID",
    responses={
        404: {"model": ErrorResponse, "description": "Alert not found"},
    },
)
async def get_alert(
    alert_id: str,
    db: AsyncSession = Depends(get_session),
) -> AlertResponse:
    """Retrieve a single alert by its ID."""
    # First check in-memory cache (fast path)
    manager = get_alert_manager()
    in_memory = manager.get_alert_by_id(alert_id)
    if in_memory:
        return AlertResponse.from_alert(in_memory)

    # Fall back to database
    try:
        uuid = UUID(alert_id)
        row = (await db.execute(
            select(AlertModel).where(AlertModel.id == uuid)
        )).scalar_one_or_none()

        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Alert not found: {alert_id}",
            )
        return _db_row_to_response(row)
    except ValueError:
        # Not a UUID format — could be our ALERT-TS-N format
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert not found: {alert_id}",
        )


@router.post(
    "/acknowledge",
    response_model=SuccessResponse,
    summary="Acknowledge one or more alerts",
    description="Mark alerts as reviewed. Optionally add notes.",
)
async def acknowledge_alerts(
    request: AcknowledgeRequest,
    db: AsyncSession = Depends(get_session),
) -> SuccessResponse:
    """Acknowledge a list of alerts by ID."""
    acknowledged_count = 0
    for alert_id in request.alert_ids:
        try:
            ok = await acknowledge_alert(
                session=db,
                alert_id=alert_id,
                notes=request.notes or "",
            )
            if ok:
                acknowledged_count += 1
        except Exception as e:
            logger.warning(f"Failed to acknowledge {alert_id}: {e}")

    if acknowledged_count == 0 and request.alert_ids:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No matching alerts found to acknowledge",
        )

    return SuccessResponse(
        message=f"Acknowledged {acknowledged_count}/{len(request.alert_ids)} alerts"
    )


@router.delete(
    "/{alert_id}",
    response_model=SuccessResponse,
    summary="Delete an alert (admin)",
    responses={
        404: {"model": ErrorResponse, "description": "Alert not found"},
    },
)
async def delete_alert(
    alert_id: str,
    db: AsyncSession = Depends(get_session),
) -> SuccessResponse:
    """Delete an alert record from the database."""
    try:
        uuid = UUID(alert_id)
        result = await db.execute(
            delete(AlertModel).where(AlertModel.id == uuid)
        )
        await db.commit()

        if result.rowcount == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Alert not found: {alert_id}",
            )
        return SuccessResponse(message=f"Alert {alert_id} deleted")
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid alert ID format",
        )

"""
NetGuard IDS — Database Layer
SQLAlchemy async ORM models and session factory for PostgreSQL.

Tables:
    alerts      — All triggered alerts with full metadata
    detections  — Complete detection log (normal + attack traffic)
    models      — Model registry with performance metrics
    system_metrics — Periodic system health snapshots

Connection pooling is configured for the FastAPI async context.
"""

import os
from datetime import datetime
from typing import AsyncGenerator, Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Float, Integer,
    String, Text, BigInteger, func,
)
from sqlalchemy.dialects.postgresql import INET, JSONB, UUID
from sqlalchemy.ext.asyncio import (
    AsyncSession, async_sessionmaker, create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.sql import text

from src.utils.logger import get_logger
from src.utils.config import load_config

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# Base model
# ─────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ─────────────────────────────────────────────
# ORM Models
# ─────────────────────────────────────────────

class AlertModel(Base):
    """SQLAlchemy model for the alerts table."""
    __tablename__ = "alerts"

    id            = Column(UUID(as_uuid=True), primary_key=True,
                           server_default=func.uuid_generate_v4())
    timestamp     = Column(DateTime(timezone=True), nullable=False,
                           server_default=func.now(), index=True)
    attack_type   = Column(String(50), nullable=False, index=True)
    confidence    = Column(Float, nullable=False)
    severity      = Column(String(20), nullable=False, index=True)
    src_ip        = Column(INET)
    dst_ip        = Column(INET)
    src_port      = Column(Integer)
    dst_port      = Column(Integer)
    protocol      = Column(String(10))
    duration      = Column(Float)
    src_bytes     = Column(BigInteger)
    dst_bytes     = Column(BigInteger)
    model_used    = Column(String(50))
    raw_scores    = Column(JSONB)
    acknowledged  = Column(Boolean, default=False)
    notes         = Column(Text)
    created_at    = Column(DateTime(timezone=True), server_default=func.now())

    def to_dict(self) -> dict:
        return {
            "id":           str(self.id),
            "timestamp":    self.timestamp.isoformat() if self.timestamp else None,
            "attack_type":  self.attack_type,
            "confidence":   self.confidence,
            "severity":     self.severity,
            "src_ip":       str(self.src_ip) if self.src_ip else None,
            "dst_ip":       str(self.dst_ip) if self.dst_ip else None,
            "src_port":     self.src_port,
            "dst_port":     self.dst_port,
            "protocol":     self.protocol,
            "src_bytes":    self.src_bytes,
            "dst_bytes":    self.dst_bytes,
            "model_used":   self.model_used,
            "acknowledged": self.acknowledged,
        }


class DetectionModel(Base):
    """Records ALL detections (normal + attack) for analytics."""
    __tablename__ = "detections"

    id          = Column(UUID(as_uuid=True), primary_key=True,
                         server_default=func.uuid_generate_v4())
    timestamp   = Column(DateTime(timezone=True), nullable=False,
                         server_default=func.now(), index=True)
    attack_type = Column(String(50), nullable=False)
    confidence  = Column(Float, nullable=False)
    is_attack   = Column(Boolean, nullable=False, index=True)
    src_ip      = Column(INET)
    dst_ip      = Column(INET)
    protocol    = Column(String(10))
    features    = Column(JSONB)


class ModelRegistry(Base):
    """Registry of trained model versions."""
    __tablename__ = "models"

    id            = Column(UUID(as_uuid=True), primary_key=True,
                           server_default=func.uuid_generate_v4())
    name          = Column(String(100), nullable=False)
    version       = Column(String(50), nullable=False)
    algorithm     = Column(String(50))
    dataset       = Column(String(50))
    accuracy      = Column(Float)
    f1_score      = Column(Float)
    is_active     = Column(Boolean, default=False)
    model_path    = Column(Text)
    training_date = Column(DateTime(timezone=True))
    metadata_     = Column("metadata", JSONB)
    created_at    = Column(DateTime(timezone=True), server_default=func.now())


class SystemMetric(Base):
    """Periodic system health snapshots."""
    __tablename__ = "system_metrics"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    timestamp       = Column(DateTime(timezone=True), nullable=False,
                             server_default=func.now(), index=True)
    packets_total   = Column(BigInteger, default=0)
    alerts_total    = Column(BigInteger, default=0)
    attacks_per_min = Column(Float, default=0)
    cpu_percent     = Column(Float)
    memory_mb       = Column(Float)
    inference_ms    = Column(Float)


# ─────────────────────────────────────────────
# Engine and session factory
# ─────────────────────────────────────────────

_engine = None
_async_session_factory = None


def get_database_url(config=None) -> str:
    """Build the async PostgreSQL URL from config or env vars."""
    cfg = config or load_config()
    db = cfg.database
    return (
        f"postgresql+asyncpg://{db.user}:{db.password}"
        f"@{db.host}:{db.port}/{db.name}"
    )


def init_engine(config=None, echo: bool = False):
    """Create the async SQLAlchemy engine (call once at startup)."""
    global _engine, _async_session_factory

    database_url = get_database_url(config)
    cfg = config or load_config()

    _engine = create_async_engine(
        database_url,
        echo=echo or cfg.database.echo,
        pool_size=cfg.database.pool_size,
        max_overflow=20,
        pool_pre_ping=True,      # Verify connection liveness before use
        pool_recycle=3600,       # Recycle connections every hour
    )

    _async_session_factory = async_sessionmaker(
        bind=_engine,
        class_=AsyncSession,
        expire_on_commit=False,  # Prevent lazy-load errors in async context
        autocommit=False,
        autoflush=False,
    )

    logger.info(
        f"Database engine initialized | "
        f"host={cfg.database.host}:{cfg.database.port} | "
        f"db={cfg.database.name} | "
        f"pool_size={cfg.database.pool_size}"
    )
    return _engine


async def create_tables() -> None:
    """Create all tables if they don't exist (dev/test helper)."""
    global _engine
    if _engine is None:
        raise RuntimeError("Engine not initialized. Call init_engine() first.")
    async with _engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS \"uuid-ossp\""))
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created/verified")


async def drop_tables() -> None:
    """Drop all tables — use in tests only."""
    global _engine
    if _engine is None:
        return
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency: yields an async database session.

    Usage in a route:
        @router.get("/alerts")
        async def get_alerts(db: AsyncSession = Depends(get_session)):
            ...
    """
    global _async_session_factory
    if _async_session_factory is None:
        raise RuntimeError("Database not initialized. Call init_engine() first.")

    async with _async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


def get_session_factory():
    """Return the async session factory (for use in notifiers)."""
    global _async_session_factory
    return _async_session_factory


# ─────────────────────────────────────────────
# CRUD helpers
# ─────────────────────────────────────────────

async def get_alerts_paginated(
    session: AsyncSession,
    page: int = 1,
    page_size: int = 50,
    attack_type: Optional[str] = None,
    severity: Optional[str] = None,
    since: Optional[datetime] = None,
) -> dict:
    """Paginated alert query with optional filters."""
    from sqlalchemy import select, and_

    query = select(AlertModel).order_by(AlertModel.timestamp.desc())
    conditions = []

    if attack_type:
        conditions.append(AlertModel.attack_type == attack_type)
    if severity:
        conditions.append(AlertModel.severity == severity)
    if since:
        conditions.append(AlertModel.timestamp >= since)

    if conditions:
        query = query.where(and_(*conditions))

    # Count query
    count_q = select(func.count()).select_from(
        query.subquery()
    )
    total = (await session.execute(count_q)).scalar() or 0

    # Paginate
    query = query.offset((page - 1) * page_size).limit(page_size)
    rows = (await session.execute(query)).scalars().all()

    return {
        "items":      [r.to_dict() for r in rows],
        "total":      total,
        "page":       page,
        "page_size":  page_size,
        "pages":      (total + page_size - 1) // page_size,
    }


async def get_alert_stats(session: AsyncSession) -> dict:
    """Aggregate alert statistics."""
    from sqlalchemy import select

    total = (await session.execute(
        select(func.count()).select_from(AlertModel)
    )).scalar() or 0

    unacked = (await session.execute(
        select(func.count()).select_from(AlertModel).where(
            AlertModel.acknowledged == False
        )
    )).scalar() or 0

    by_type = (await session.execute(
        select(AlertModel.attack_type, func.count().label("count"))
        .group_by(AlertModel.attack_type)
        .order_by(func.count().desc())
    )).all()

    by_severity = (await session.execute(
        select(AlertModel.severity, func.count().label("count"))
        .group_by(AlertModel.severity)
    )).all()

    return {
        "total_alerts":         total,
        "unacknowledged":       unacked,
        "by_attack_type":       {row[0]: row[1] for row in by_type},
        "by_severity":          {row[0]: row[1] for row in by_severity},
    }


async def acknowledge_alert(
    session: AsyncSession,
    alert_id: str,
    notes: str = "",
) -> bool:
    """Mark an alert as acknowledged."""
    from sqlalchemy import update
    from uuid import UUID

    result = await session.execute(
        update(AlertModel)
        .where(AlertModel.id == UUID(alert_id))
        .values(acknowledged=True, notes=notes)
    )
    await session.commit()
    return result.rowcount > 0

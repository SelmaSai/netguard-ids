#!/usr/bin/env python3
"""
NetGuard IDS — Database Setup Script
Creates all tables, indexes, and seeds initial data.
Run this once before starting the application.

Usage:
    python scripts/setup_db.py
    python scripts/setup_db.py --drop-existing   # Wipe and recreate
    python scripts/setup_db.py --check           # Verify connection only
"""

import sys
import asyncio
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import setup_logger, get_logger
from src.utils.config import load_config

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# Setup functions
# ─────────────────────────────────────────────

async def check_connection() -> bool:
    """Verify database connectivity."""
    try:
        from src.api.database import init_engine
        from sqlalchemy import text

        cfg = load_config()
        engine = init_engine(cfg)

        async with engine.connect() as conn:
            result = await conn.execute(text("SELECT version()"))
            row = result.fetchone()
            logger.info(f"✅ Database connected: {row[0][:60]}…")

        await engine.dispose()
        return True

    except Exception as e:
        logger.error(f"❌ Database connection failed: {e}")
        logger.error(
            "  Check your config:\n"
            "    DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD\n"
            "  Or copy configs/config.example.yaml → configs/config.yaml"
        )
        return False


async def create_extensions(conn) -> None:
    """Create required PostgreSQL extensions."""
    from sqlalchemy import text
    extensions = ["uuid-ossp", "pg_stat_statements"]
    for ext in extensions:
        try:
            await conn.execute(text(f'CREATE EXTENSION IF NOT EXISTS "{ext}"'))
            logger.info(f"  Extension: {ext} ✓")
        except Exception as e:
            logger.debug(f"  Extension {ext} skipped: {e}")


async def create_tables(drop_existing: bool = False) -> bool:
    """Create all database tables."""
    try:
        from src.api.database import init_engine, Base
        from sqlalchemy import text

        cfg = load_config()
        engine = init_engine(cfg)

        async with engine.begin() as conn:
            await create_extensions(conn)

            if drop_existing:
                logger.warning("Dropping existing tables…")
                await conn.run_sync(Base.metadata.drop_all)
                logger.info("Tables dropped")

            await conn.run_sync(Base.metadata.create_all)
            logger.info("Tables created/verified ✓")

            # Create additional indexes for performance
            indexes = [
                "CREATE INDEX IF NOT EXISTS idx_alerts_ts_desc ON alerts(timestamp DESC)",
                "CREATE INDEX IF NOT EXISTS idx_alerts_src_ip ON alerts(src_ip)",
                "CREATE INDEX IF NOT EXISTS idx_alerts_unacked ON alerts(acknowledged) WHERE acknowledged = false",
                "CREATE INDEX IF NOT EXISTS idx_detections_ts ON detections(timestamp DESC)",
                "CREATE INDEX IF NOT EXISTS idx_detections_is_attack ON detections(is_attack)",
            ]
            for sql in indexes:
                try:
                    await conn.execute(text(sql))
                except Exception:
                    pass  # Index may already exist
            logger.info("Indexes created ✓")

        await engine.dispose()
        return True

    except Exception as e:
        logger.error(f"❌ Table creation failed: {e}")
        return False


async def seed_data() -> None:
    """Insert seed data (default model entry etc.)."""
    try:
        from src.api.database import init_engine, get_session_factory
        from sqlalchemy import text

        cfg = load_config()
        engine = init_engine(cfg)

        # Build sync session for seeding
        from sqlalchemy.ext.asyncio import async_sessionmaker, AsyncSession
        session_factory = async_sessionmaker(
            bind=engine, class_=AsyncSession, expire_on_commit=False
        )

        async with session_factory() as session:
            # Seed model registry
            await session.execute(text("""
                INSERT INTO models (name, version, algorithm, is_active, training_date)
                VALUES ('ensemble_v1', '1.0.0', 'VotingEnsemble', true, NOW())
                ON CONFLICT DO NOTHING
            """))
            await session.commit()
            logger.info("Seed data inserted ✓")

        await engine.dispose()

    except Exception as e:
        logger.warning(f"Seed data skipped: {e}")


async def verify_schema() -> bool:
    """Verify all required tables and columns exist."""
    required_tables = [
        "alerts", "detections", "models", "system_metrics"
    ]
    try:
        from src.api.database import init_engine
        from sqlalchemy import text, inspect
        from sqlalchemy.ext.asyncio import AsyncConnection

        cfg = load_config()
        engine = init_engine(cfg)

        async with engine.connect() as conn:
            for table in required_tables:
                result = await conn.execute(text(
                    f"SELECT EXISTS (SELECT 1 FROM information_schema.tables "
                    f"WHERE table_name = '{table}')"
                ))
                exists = result.scalar()
                status = "✓" if exists else "✗ MISSING"
                logger.info(f"  Table '{table}': {status}")
                if not exists:
                    await engine.dispose()
                    return False

        await engine.dispose()
        return True

    except Exception as e:
        logger.error(f"Schema verification failed: {e}")
        return False


async def show_stats() -> None:
    """Show current database statistics."""
    try:
        from src.api.database import init_engine
        from sqlalchemy import text

        cfg = load_config()
        engine = init_engine(cfg)

        async with engine.connect() as conn:
            for table in ["alerts", "detections", "models", "system_metrics"]:
                try:
                    result = await conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                    count = result.scalar()
                    logger.info(f"  {table:<20} {count:>8,} rows")
                except Exception:
                    logger.info(f"  {table:<20}   (error reading)")

        await engine.dispose()

    except Exception as e:
        logger.error(f"Stats query failed: {e}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

async def main(args) -> int:
    """Run database setup."""
    cfg = load_config()
    logger.info("=" * 55)
    logger.info("NetGuard IDS — Database Setup")
    logger.info(f"  Host:     {cfg.database.host}:{cfg.database.port}")
    logger.info(f"  Database: {cfg.database.name}")
    logger.info(f"  User:     {cfg.database.user}")
    logger.info("=" * 55)

    # Step 1: Check connection
    logger.info("\n[1/4] Checking database connection…")
    if not await check_connection():
        return 1

    if args.check:
        logger.info("Connection check passed ✅")
        return 0

    # Step 2: Create tables
    logger.info("\n[2/4] Creating tables…")
    if not await create_tables(drop_existing=args.drop_existing):
        return 1

    # Step 3: Seed data
    logger.info("\n[3/4] Seeding initial data…")
    await seed_data()

    # Step 4: Verify
    logger.info("\n[4/4] Verifying schema…")
    if not await verify_schema():
        logger.error("Schema verification failed — some tables are missing")
        return 1

    logger.info("\n[Stats] Row counts:")
    await show_stats()

    logger.info("\n" + "=" * 55)
    logger.info("✅ Database setup complete!")
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Download dataset:")
    logger.info("       python scripts/download_datasets.py --dataset nsl-kdd")
    logger.info("  2. Preprocess data:")
    logger.info("       python -m src.preprocessing.pipeline --dataset nsl-kdd")
    logger.info("  3. Train models:")
    logger.info("       python scripts/train_models.py --dataset nsl-kdd")
    logger.info("  4. Start services:")
    logger.info("       uvicorn src.api.main:app --port 8000")
    logger.info("       streamlit run src/dashboard/app.py --server.port 8501")
    logger.info("=" * 55)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NetGuard IDS — Database Setup",
    )
    parser.add_argument(
        "--drop-existing", action="store_true",
        help="⚠️  DROP all existing tables before recreating (destructive!)",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Only verify database connectivity, don't create tables",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING"],
    )
    args = parser.parse_args()
    setup_logger(log_level=args.log_level)
    sys.exit(asyncio.run(main(args)))

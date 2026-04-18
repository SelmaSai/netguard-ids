"""
NetGuard IDS — FastAPI Application Entry Point
"""

import time
import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

try:
    from src.utils.logger import setup_logger, get_logger
    logger = get_logger(__name__)
except Exception:
    import logging
    logger = logging.getLogger(__name__)

_app_start_time = time.time()


def _load_cfg():
    """Load config safely. Returns AppConfig or None."""
    try:
        from src.utils.config import load_config
        return load_config()
    except Exception as e:
        logger.warning(f"Config load warning: {e}")
        return None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:

    # ── Config ────────────────────────────────────────────────
    cfg = _load_cfg()
    # AppConfig fields are TOP-LEVEL: cfg.name, cfg.version, cfg.log_level
    # NOT cfg.app.name — there is no .app sub-object
    app_name    = cfg.name     if cfg else "NetGuard IDS"
    app_version = cfg.version  if cfg else "1.0.0"
    log_level   = cfg.log_level if cfg else "INFO"
    log_dir     = cfg.logging.dir if cfg else "logs/"

    try:
        setup_logger(log_dir=log_dir, log_level=log_level)
    except Exception:
        pass

    logger.info("=" * 60)
    logger.info(f"Starting {app_name} v{app_version}")
    logger.info("=" * 60)

    # ── Database ──────────────────────────────────────────────
    try:
        from src.api.database import init_engine, create_tables
        init_engine(config=cfg)
        await create_tables()
        logger.info("✅ Database connected")
        app.state.db_connected = True
    except Exception as e:
        logger.warning(f"⚠️  Database unavailable: {e}")
        app.state.db_connected = False

    # ── Detection engine ──────────────────────────────────────
    try:
        from src.detection.engine import init_engine as init_ml
        init_ml(
            model_dir=cfg.models.model_dir,
            dataset=cfg.features.dataset,
            model_name=cfg.models.active,
        )
        logger.info("✅ Detection engine loaded")
    except Exception as e:
        logger.warning(f"⚠️  Detection engine not loaded: {e}")
        logger.warning("   Run: python scripts/train_models.py --dataset nsl-kdd --models random_forest xgboost")

    # ── Alert manager ─────────────────────────────────────────
    try:
        from src.alerts.alert_manager import get_alert_manager
        from src.alerts.notifiers import build_notifiers_from_config
        manager   = get_alert_manager()
        notifiers = build_notifiers_from_config(cfg)
        for name, notifier in notifiers.items():
            manager.register_notifier(name, notifier)
        logger.info(f"✅ Alert manager ready | notifiers: {list(notifiers.keys())}")
    except Exception as e:
        logger.warning(f"⚠️  Alert manager partial: {e}")

    # ── WebSocket ─────────────────────────────────────────────
    try:
        from src.api.websocket import get_ws_manager
        from src.alerts.alert_manager import get_alert_manager
        from src.alerts.notifiers import WebSocketNotifier
        ws_mgr    = get_ws_manager()
        alert_mgr = get_alert_manager()
        ws_n      = alert_mgr._notifiers.get("websocket")
        if isinstance(ws_n, WebSocketNotifier):
            ws_n.set_manager(ws_mgr)
        await ws_mgr.start_heartbeat()
        logger.info("✅ WebSocket ready")
    except Exception as e:
        logger.warning(f"⚠️  WebSocket partial: {e}")

    port = cfg.api.port if cfg else 8000
    logger.info(f"✅ {app_name} ready → http://localhost:{port}/docs")
    logger.info("=" * 60)

    yield  # ← app runs here

    # ── Shutdown ──────────────────────────────────────────────
    logger.info("Shutting down...")
    try:
        from src.api.websocket import get_ws_manager
        await get_ws_manager().stop_heartbeat()
    except Exception:
        pass
    try:
        from src.api.database import _engine
        if _engine:
            await _engine.dispose()
    except Exception:
        pass
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    cfg         = _load_cfg()
    app_version = cfg.version          if cfg else "1.0.0"
    cors_origins = cfg.api.cors_origins if cfg else ["http://localhost:8501"]

    app = FastAPI(
        title="NetGuard IDS API",
        description="🛡️ NetGuard — ML-Powered Network Intrusion Detection",
        version=app_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(CORSMiddleware,
        allow_origins=cors_origins, allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    @app.middleware("http")
    async def timing_middleware(request: Request, call_next):
        t0 = time.time()
        response = await call_next(request)
        ms = (time.time() - t0) * 1000
        response.headers["X-Process-Time-Ms"] = str(round(ms, 2))
        response.headers["X-Service"] = "NetGuard-IDS"
        return response

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {exc}")
        return JSONResponse(status_code=500,
            content={"error": "Internal server error", "detail": str(exc)})

    # ── Routers ───────────────────────────────────────────────
    try:
        from src.api.routers import detection, alerts, models, metrics
        app.include_router(detection.router)
        app.include_router(alerts.router)
        app.include_router(models.router)
        app.include_router(metrics.router)
        logger.info("✅ Routers registered")
    except Exception as e:
        logger.warning(f"⚠️  Router registration partial: {e}")

    # ── Health ────────────────────────────────────────────────
    @app.get("/health", tags=["Health"])
    async def health_check():
        try:
            from src.detection.engine import get_engine
            engine_ready = get_engine().is_loaded
        except Exception:
            engine_ready = False
        return {
            "status":       "healthy",
            "version":      app_version,
            "engine_ready": engine_ready,
            "db_connected": getattr(app.state, "db_connected", False),
            "uptime_sec":   round(time.time() - _app_start_time, 1),
        }

    @app.get("/", tags=["Health"], include_in_schema=False)
    async def root():
        return {"service": "NetGuard IDS API", "version": app_version,
                "docs": "/docs", "health": "/health"}

    # ── WebSocket ─────────────────────────────────────────────
    @app.websocket("/ws/stream")
    async def websocket_stream(websocket: WebSocket):
        try:
            from src.api.websocket import get_ws_manager
            ws_mgr = get_ws_manager()
            await ws_mgr.connect(websocket)
            await ws_mgr.handle_client(websocket)
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.debug(f"WebSocket error: {e}")

    @app.on_event("startup")
    async def start_broadcaster():
        asyncio.create_task(_metric_broadcast_loop())

    return app


async def _metric_broadcast_loop():
    while True:
        await asyncio.sleep(5.0)
        try:
            from src.api.websocket import get_ws_manager
            ws_mgr = get_ws_manager()
            if ws_mgr.active_connections == 0:
                continue
            from src.detection.engine import get_engine
            from src.alerts.alert_manager import get_alert_manager
            snap  = get_engine().metrics.snapshot()
            stats = get_alert_manager().stats()
            await ws_mgr.broadcast_metric({
                "engine": snap,
                "alerts": {"triggered": stats.get("triggered", 0),
                           "rate_per_min": stats.get("current_rate_per_min", 0)},
            })
        except Exception:
            pass


# ── App instance ──────────────────────────────────────────────
try:
    app = create_app()
except Exception as e:
    import logging as _log
    _log.error(f"CRITICAL: create_app() failed: {e}")
    from fastapi import FastAPI as _FA
    app = _FA(title="NetGuard IDS (startup error)")

    @app.get("/health")
    async def fallback_health():
        return {"status": "startup_error", "error": str(e)}


if __name__ == "__main__":
    import uvicorn
    cfg = _load_cfg()
    uvicorn.run("src.api.main:app",
                host=cfg.api.host if cfg else "0.0.0.0",
                port=cfg.api.port if cfg else 8000,
                reload=True)

"""
NetGuard IDS — Models Router
Endpoints for model registry, active model info, and retraining.

Routes:
    GET  /api/v1/models          — List all registered models
    GET  /api/v1/models/active   — Active model details
    POST /api/v1/models/reload   — Hot-reload model from disk
    POST /api/v1/models/retrain  — Trigger retraining (async)
"""

import time
import asyncio
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, status

from src.api.schemas import (
    ModelInfo, ModelListResponse, RetrainRequest, RetrainResponse,
    SuccessResponse, ErrorResponse,
)
from src.detection.engine import get_engine
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/models", tags=["Models"])

# Track background retrain tasks
_retrain_tasks: dict = {}


# ─────────────────────────────────────────────
# Background retraining
# ─────────────────────────────────────────────

async def _run_retrain(task_id: str, dataset: str, models: list, scaler: str, resample: bool):
    """Background task: run full training pipeline."""
    _retrain_tasks[task_id]["status"] = "running"
    _retrain_tasks[task_id]["started_at"] = time.time()

    try:
        import concurrent.futures
        loop = asyncio.get_event_loop()

        def _train():
            # Preprocessing
            from src.preprocessing.pipeline import PreprocessingPipeline
            pipeline = PreprocessingPipeline(
                dataset=dataset, scaler=scaler, resample=resample
            )
            pipeline.run()

            # Training
            from src.detection.trainer import Trainer
            trainer = Trainer(dataset=dataset)
            results = trainer.train_all(models=models)
            return results

        with concurrent.futures.ThreadPoolExecutor() as pool:
            results = await loop.run_in_executor(pool, _train)

        _retrain_tasks[task_id]["status"] = "completed"
        _retrain_tasks[task_id]["completed_at"] = time.time()
        _retrain_tasks[task_id]["results"] = {
            name: {
                "accuracy": m.get("accuracy"),
                "f1_macro": m.get("f1_macro"),
            }
            for name, m in results.get("metrics", {}).items()
        }
        logger.info(f"Retraining task {task_id} completed")

        # Hot-reload the engine
        engine = get_engine()
        if engine.is_loaded:
            engine.reload(dataset=dataset)

    except Exception as e:
        logger.error(f"Retraining task {task_id} failed: {e}")
        _retrain_tasks[task_id]["status"] = "failed"
        _retrain_tasks[task_id]["error"] = str(e)


# ═══════════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════════

@router.get(
    "",
    response_model=ModelListResponse,
    summary="List all available models",
)
async def list_models() -> ModelListResponse:
    """Return info about all trained models in the model directory."""
    import os
    from pathlib import Path

    cfg = load_config()
    engine = get_engine()
    engine_status = engine.get_status()
    active_model = engine_status.get("model_name", "none")
    dataset = engine_status.get("dataset", cfg.features.dataset)

    model_dir = Path(cfg.models.model_dir) / dataset
    models = []

    # Scan for model files
    model_files = {
        "random_forest": "random_forest.pkl",
        "xgboost":       "xgboost.pkl",
        "mlp":           "mlp.pt",
        "lstm":          "lstm.pt",
        "ensemble":      "ensemble_meta.json",
    }

    for name, filename in model_files.items():
        fpath = model_dir / filename
        if fpath.exists():
            mtime = os.path.getmtime(fpath)
            from datetime import datetime
            models.append(ModelInfo(
                name=name,
                algorithm=name.replace("_", " ").title(),
                dataset=dataset,
                is_active=(name == active_model),
                n_features=engine_status.get("n_features"),
                training_date=datetime.fromtimestamp(mtime).isoformat(),
                model_path=str(fpath),
            ))

    # Try loading metrics from training summary
    summary_path = model_dir / "training_summary.json"
    if summary_path.exists():
        try:
            import json
            with open(summary_path) as f:
                summary = json.load(f)
            for model in models:
                m_summary = summary.get("models", {}).get(model.name, {})
                model.accuracy = m_summary.get("accuracy")
                model.f1_score = m_summary.get("f1_macro")
        except Exception:
            pass

    return ModelListResponse(
        models=models,
        active_model=active_model,
    )


@router.get(
    "/active",
    summary="Active model details",
    response_model=ModelInfo,
    responses={
        503: {"model": ErrorResponse, "description": "No model loaded"},
    },
)
async def get_active_model() -> ModelInfo:
    """Return details about the currently loaded (active) model."""
    engine = get_engine()
    if not engine.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No model is currently loaded",
        )
    s = engine.get_status()
    return ModelInfo(
        name=s["model_name"],
        algorithm=s["model_name"].replace("_", " ").title(),
        dataset=s["dataset"],
        is_active=True,
        n_features=s["n_features"],
    )


@router.post(
    "/reload",
    response_model=SuccessResponse,
    summary="Hot-reload model from disk",
    description=(
        "Reload the trained model files without restarting the API server. "
        "Useful after retraining to apply the new model immediately."
    ),
)
async def reload_model(
    dataset: Optional[str] = Query(default=None, description="Dataset to reload from"),
    model_name: Optional[str] = Query(default=None, description="Specific model to load"),
) -> SuccessResponse:
    """Hot-reload the detection model."""
    engine = get_engine()
    cfg = load_config()

    try:
        engine.reload(
            model_dir=cfg.models.model_dir,
            dataset=dataset or cfg.features.dataset,
        )
        s = engine.get_status()
        return SuccessResponse(
            message=f"Model reloaded: {s['model_name']} on {s['dataset']}"
        )
    except Exception as e:
        logger.error(f"Model reload failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Reload failed: {str(e)}",
        )


@router.post(
    "/retrain",
    response_model=RetrainResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger model retraining (async)",
    description=(
        "Start a background retraining job. Returns a task_id to track progress. "
        "Retraining runs the full preprocessing + training pipeline. "
        "⚠️ Requires processed dataset files to exist in data/processed/."
    ),
)
async def retrain_models(
    request: RetrainRequest,
    background_tasks: BackgroundTasks,
) -> RetrainResponse:
    """Trigger async model retraining."""
    task_id = f"retrain-{int(time.time())}"
    _retrain_tasks[task_id] = {
        "task_id":    task_id,
        "status":     "queued",
        "dataset":    request.dataset,
        "models":     request.models,
        "queued_at":  time.time(),
    }

    background_tasks.add_task(
        _run_retrain,
        task_id=task_id,
        dataset=request.dataset,
        models=request.models,
        scaler=request.scaler,
        resample=request.resample,
    )

    logger.info(f"Retraining task queued: {task_id}")
    return RetrainResponse(
        task_id=task_id,
        status="queued",
        message=f"Retraining started for models: {request.models}",
        dataset=request.dataset,
        models=request.models,
    )


@router.get(
    "/retrain/{task_id}",
    summary="Check retraining job status",
)
async def get_retrain_status(task_id: str) -> dict:
    """Get the status of a retraining task."""
    task = _retrain_tasks.get(task_id)
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task not found: {task_id}",
        )
    return task

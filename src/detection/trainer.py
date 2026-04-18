"""
NetGuard IDS — Training Orchestrator
Coordinates: load processed data → train models → evaluate → save → report
"""

import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from src.utils.logger import get_logger
from src.utils.config import load_config, ATTACK_CLASSES
from src.preprocessing.pipeline import load_processed_data
from src.preprocessing.normalizer import ImbalanceHandler
from src.detection.models.random_forest import RandomForestModel
from src.detection.models.xgboost_model import XGBoostModel
from src.detection.models.mlp_torch import MLPModel
from src.detection.models.lstm_model import LSTMModel
from src.detection.ensemble import EnsembleModel
from src.detection.evaluator import ModelEvaluator

logger = get_logger(__name__)


class Trainer:
    """
    Full training pipeline orchestrator.

    Usage:
        trainer = Trainer(dataset="nsl-kdd")
        results = trainer.train_all()

    Or single model:
        model, metrics = trainer.train_model("xgboost")
    """

    def __init__(self, dataset: str = "nsl-kdd", model_dir: str = "models",
                 data_dir: str = "data/processed", config=None,
                 val_split: float = 0.15, random_state: int = 42):
        self.dataset = dataset
        self.model_dir = Path(model_dir) / dataset
        self.data_dir = data_dir
        self.config = config or load_config()
        self.val_split = val_split
        self.random_state = random_state
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.evaluator = ModelEvaluator(output_dir=str(self.model_dir / "reports"))

        self.X_train = self.X_val = self.X_test = None
        self.y_train = self.y_val = self.y_test = None
        self.feature_names: List[str] = []
        self.n_classes: int = 0
        self.class_weights: Optional[Dict] = None

    def _load_data(self) -> None:
        from sklearn.model_selection import train_test_split
        logger.info(f"Loading processed data: {self.dataset}")
        data = load_processed_data(self.dataset, self.data_dir)

        X_full = data["X_train"]
        y_full = data["y_train"]
        self.X_test = data["X_test"]
        self.y_test = data["y_test"]
        self.feature_names = data["normalizer"].feature_names

        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_full, y_full, test_size=self.val_split,
            stratify=y_full, random_state=self.random_state)

        self.n_classes = len(np.unique(y_full))
        self.class_weights = ImbalanceHandler.compute_class_weights(self.y_train)
        logger.info(f"  Train: {self.X_train.shape} | Val: {self.X_val.shape} | Test: {self.X_test.shape}")
        logger.info(f"  n_classes={self.n_classes}, features={len(self.feature_names)}")

    def train_random_forest(self) -> Tuple[Any, Dict]:
        cfg = self.config.models.random_forest
        model = RandomForestModel(
            n_estimators=cfg.n_estimators, max_depth=cfg.max_depth,
            min_samples_split=cfg.min_samples_split, n_jobs=cfg.n_jobs,
            class_weight="balanced", random_state=self.random_state)
        logger.info("=" * 50 + "\nTraining: Random Forest")
        t0 = time.time()
        # Use fit() — the correct method name in RandomForestModel
        model.fit(self.X_train, self.y_train, feature_names=self.feature_names)
        logger.info(f"  Time: {time.time()-t0:.1f}s")
        eval_metrics = self.evaluator.evaluate(model, self.X_test, self.y_test, "random_forest")
        model.save(str(self.model_dir / "random_forest.pkl"))
        self.evaluator.plot_confusion_matrix(eval_metrics)
        self.evaluator.plot_roc_curves(eval_metrics)
        self.evaluator.plot_feature_importance(model, "random_forest")
        self.evaluator.save_report(eval_metrics)
        return model, eval_metrics

    def train_xgboost(self) -> Tuple[Any, Dict]:
        cfg = self.config.models.xgboost
        model = XGBoostModel(
            n_estimators=cfg.n_estimators, max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate, subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree, random_state=self.random_state)
        logger.info("=" * 50 + "\nTraining: XGBoost")
        t0 = time.time()
        # Use fit() — the correct method name in XGBoostModel
        model.fit(self.X_train, self.y_train, X_val=self.X_val, y_val=self.y_val,
                  feature_names=self.feature_names)
        logger.info(f"  Time: {time.time()-t0:.1f}s")
        eval_metrics = self.evaluator.evaluate(model, self.X_test, self.y_test, "xgboost")
        model.save(str(self.model_dir / "xgboost.pkl"))
        self.evaluator.plot_confusion_matrix(eval_metrics)
        self.evaluator.plot_roc_curves(eval_metrics)
        self.evaluator.plot_feature_importance(model, "xgboost")
        self.evaluator.save_report(eval_metrics)
        return model, eval_metrics

    def train_mlp(self) -> Tuple[Any, Dict]:
        cfg = self.config.models.mlp
        cw_array = None
        if self.class_weights:
            cw_array = np.array([self.class_weights.get(i, 1.0) for i in range(self.n_classes)])
        # Class is MLPModel (not MLPTorch)
        model = MLPModel(hidden_dims=cfg.hidden_dims, dropout=cfg.dropout,
                         learning_rate=cfg.learning_rate, epochs=cfg.epochs,
                         batch_size=cfg.batch_size, random_state=self.random_state)
        logger.info("=" * 50 + "\nTraining: MLP (PyTorch)")
        t0 = time.time()
        # Use fit() — the correct method name in MLPModel
        model.fit(self.X_train, self.y_train, X_val=self.X_val, y_val=self.y_val,
                  feature_names=self.feature_names)
        logger.info(f"  Time: {time.time()-t0:.1f}s")
        eval_metrics = self.evaluator.evaluate(model, self.X_test, self.y_test, "mlp")
        model.save(str(self.model_dir / "mlp.pt"))
        self.evaluator.plot_confusion_matrix(eval_metrics)
        self.evaluator.plot_roc_curves(eval_metrics)
        self.evaluator.save_report(eval_metrics)
        return model, eval_metrics

    def train_lstm(self) -> Tuple[Any, Dict]:
        cfg = self.config.models.lstm
        model = LSTMModel(hidden_size=cfg.hidden_size, num_layers=cfg.num_layers,
                          dropout=cfg.dropout, sequence_length=cfg.sequence_length,
                          learning_rate=cfg.learning_rate, epochs=cfg.epochs,
                          batch_size=cfg.batch_size, random_state=self.random_state)
        logger.info("=" * 50 + "\nTraining: LSTM")
        t0 = time.time()
        # Use fit() — the correct method name in LSTMModel
        model.fit(self.X_train, self.y_train, X_val=self.X_val, y_val=self.y_val,
                  feature_names=self.feature_names)
        logger.info(f"  Time: {time.time()-t0:.1f}s")
        eval_metrics = self.evaluator.evaluate(model, self.X_test, self.y_test, "lstm")
        model.save(str(self.model_dir / "lstm.pt"))
        self.evaluator.plot_confusion_matrix(eval_metrics)
        self.evaluator.plot_roc_curves(eval_metrics)
        self.evaluator.save_report(eval_metrics)
        return model, eval_metrics

    def train_all(self, models: Optional[List[str]] = None) -> Dict:
        if models is None:
            models = ["random_forest", "xgboost", "mlp", "lstm"]

        logger.info("=" * 60)
        logger.info(f"NetGuard IDS — Training Pipeline | dataset={self.dataset} | models={models}")
        logger.info("=" * 60)

        self._load_data()

        trained_models: Dict[str, Any] = {}
        all_metrics: Dict[str, Dict] = {}
        trainers_map = {
            "random_forest": self.train_random_forest,
            "xgboost":       self.train_xgboost,
            "mlp":           self.train_mlp,
            "lstm":          self.train_lstm,
        }

        for model_name in models:
            if model_name not in trainers_map:
                logger.warning(f"Unknown model: {model_name}. Skipping.")
                continue
            try:
                model, metrics = trainers_map[model_name]()
                trained_models[model_name] = model
                all_metrics[model_name] = metrics
            except Exception as e:
                logger.error(f"Training failed for {model_name}: {e}")
                import traceback
                logger.error(traceback.format_exc())

        if len(trained_models) > 1:
            logger.info("=" * 50 + "\nBuilding Ensemble...")
            ensemble = EnsembleModel(n_classes=self.n_classes)
            for name, model in trained_models.items():
                ensemble.add_model(name, model)
            ensemble_metrics = self.evaluator.evaluate(
                ensemble, self.X_test, self.y_test, "ensemble")
            all_metrics["ensemble"] = ensemble_metrics
            trained_models["ensemble"] = ensemble
            ensemble.save(str(self.model_dir))
            self.evaluator.plot_confusion_matrix(ensemble_metrics)
            self.evaluator.plot_roc_curves(ensemble_metrics)
            self.evaluator.save_report(ensemble_metrics)

        if len(all_metrics) > 1:
            self.evaluator.compare_models(all_metrics)

        summary = {"dataset": self.dataset, "models": {
            n: {"accuracy": m.get("accuracy"), "f1_macro": m.get("f1_macro"),
                "detection_rate": m.get("detection_rate"),
                "false_positive_rate": m.get("false_positive_rate")}
            for n, m in all_metrics.items()
        }}
        with open(self.model_dir / "training_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"\n✅ Training complete. Artifacts → {self.model_dir}")
        return {"models": trained_models, "metrics": all_metrics}

    def train_model(self, model_name: str) -> Tuple[Any, Dict]:
        self._load_data()
        trainers = {
            "random_forest": self.train_random_forest,
            "xgboost":       self.train_xgboost,
            "mlp":           self.train_mlp,
            "lstm":          self.train_lstm,
        }
        if model_name not in trainers:
            raise ValueError(f"Unknown model '{model_name}'. Choose: {list(trainers.keys())}")
        return trainers[model_name]()

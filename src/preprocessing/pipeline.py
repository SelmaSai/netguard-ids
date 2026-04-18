"""
NetGuard IDS — Preprocessing Pipeline
Orchestrates the full data preparation flow:
  load dataset → extract features → normalize → (optionally) resample → save

This is the primary entry point for preparing data for model training.
Output artifacts (normalizer.pkl, X_train.npy, etc.) are saved to data/processed/.
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.logger import get_logger, setup_logger
from src.utils.config import load_config
from src.preprocessing.dataset_loader import load_dataset, LABEL_NAMES
from src.preprocessing.feature_extractor import FeatureExtractor, FEATURE_NAMES
from src.preprocessing.normalizer import FeatureNormalizer, ImbalanceHandler

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════

class PreprocessingPipeline:
    """
    Full preprocessing pipeline from raw dataset to ML-ready arrays.

    Output files (in data/processed/):
        X_train.npy         — Training features (scaled)
        X_test.npy          — Test features (scaled)
        y_train.npy         — Training labels (integer)
        y_test.npy          — Test labels (integer)
        normalizer.pkl      — Fitted FeatureNormalizer for inference
        feature_names.txt   — Feature column names

    Usage:
        pipeline = PreprocessingPipeline(dataset="nsl-kdd", scaler="standard")
        artifacts = pipeline.run()
    """

    def __init__(
        self,
        dataset: str = "nsl-kdd",
        scaler: str = "standard",
        resample: bool = False,
        resample_strategy: str = "smote",
        output_dir: str = "data/processed",
        config=None,
    ):
        self.dataset = dataset
        self.scaler = scaler
        self.resample = resample
        self.resample_strategy = resample_strategy
        self.output_dir = Path(output_dir)
        self.config = config or load_config()

        self.normalizer: Optional[FeatureNormalizer] = None
        self.feature_extractor = FeatureExtractor()

    def run(self) -> Dict[str, str]:
        """
        Execute the full pipeline.

        Returns:
            dict of artifact name → file path
        """
        start = time.time()
        logger.info(f"{'='*60}")
        logger.info(f"Preprocessing Pipeline: {self.dataset.upper()}")
        logger.info(f"  Scaler:    {self.scaler}")
        logger.info(f"  Resample:  {self.resample} ({self.resample_strategy})")
        logger.info(f"  Output:    {self.output_dir}")
        logger.info(f"{'='*60}")

        # Step 1 — Load dataset
        logger.info("[1/5] Loading dataset...")
        splits = load_dataset(self.dataset, self.config)
        X_train_raw, y_train = splits["train"]
        X_test_raw, y_test = splits["test"]

        logger.info(f"  Train: {X_train_raw.shape} | Test: {X_test_raw.shape}")

        # Step 2 — Ensure consistent feature columns
        logger.info("[2/5] Aligning feature columns...")
        X_train_raw = self._align_features(X_train_raw)
        X_test_raw = self._align_features(X_test_raw)

        logger.info(f"  Features: {X_train_raw.shape[1]} columns")

        # Step 3 — Fit and apply normalizer
        logger.info("[3/5] Fitting normalizer...")
        self.normalizer = FeatureNormalizer(scaler_type=self.scaler)
        X_train_scaled = self.normalizer.fit_transform(X_train_raw)
        X_test_scaled = self.normalizer.transform(X_test_raw)

        logger.info(
            f"  Normalized: train={X_train_scaled.shape}, "
            f"test={X_test_scaled.shape}"
        )

        # Step 4 — Handle class imbalance (optional)
        if self.resample:
            logger.info(f"[4/5] Resampling with {self.resample_strategy}...")
            handler = ImbalanceHandler(strategy=self.resample_strategy)
            X_train_scaled, y_train = handler.fit_resample(
                X_train_scaled, y_train
            )
        else:
            logger.info("[4/5] Skipping resampling")

        # Log class distribution summary
        self._log_class_distribution("Train", y_train)
        self._log_class_distribution("Test", y_test)

        # Step 5 — Save artifacts
        logger.info("[5/5] Saving artifacts...")
        artifacts = self._save_artifacts(
            X_train_scaled, X_test_scaled, y_train, y_test
        )

        elapsed = time.time() - start
        logger.info(f"Pipeline complete in {elapsed:.1f}s")
        logger.info(f"Artifacts: {list(artifacts.values())}")

        return artifacts

    # ─────────────────────────────────────────
    # Feature alignment
    # ─────────────────────────────────────────

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure the DataFrame has exactly the expected feature columns.
        Missing columns are filled with 0, extra columns are dropped.
        """
        if self.dataset == "nsl-kdd":
            expected = FEATURE_NAMES  # Exactly 41 NSL-KDD features
        else:
            # For CICIDS/UNSW, use whatever columns exist (normalizer handles it)
            expected = list(df.columns)

        # Add missing columns
        for col in expected:
            if col not in df.columns:
                df[col] = 0

        # Reorder to match expected
        available = [c for c in expected if c in df.columns]
        return df[available]

    # ─────────────────────────────────────────
    # Save / load artifacts
    # ─────────────────────────────────────────

    def _save_artifacts(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, str]:
        """Save all processed data artifacts to disk."""
        out = self.output_dir / self.dataset
        out.mkdir(parents=True, exist_ok=True)

        paths = {
            "X_train":    str(out / "X_train.npy"),
            "X_test":     str(out / "X_test.npy"),
            "y_train":    str(out / "y_train.npy"),
            "y_test":     str(out / "y_test.npy"),
            "normalizer": str(out / "normalizer.pkl"),
            "features":   str(out / "feature_names.txt"),
            "metadata":   str(out / "metadata.json"),
        }

        np.save(paths["X_train"], X_train)
        np.save(paths["X_test"], X_test)
        np.save(paths["y_train"], y_train)
        np.save(paths["y_test"], y_test)

        self.normalizer.save(paths["normalizer"])

        with open(paths["features"], "w") as f:
            f.write("\n".join(self.normalizer.feature_names))

        # Save metadata
        import json
        metadata = {
            "dataset": self.dataset,
            "scaler": self.scaler,
            "n_features": int(X_train.shape[1]),
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            "n_classes": int(len(np.unique(y_train))),
            "class_counts_train": {
                LABEL_NAMES.get(int(k), str(k)): int(v)
                for k, v in zip(*np.unique(y_train, return_counts=True))
            },
            "class_counts_test": {
                LABEL_NAMES.get(int(k), str(k)): int(v)
                for k, v in zip(*np.unique(y_test, return_counts=True))
            },
        }
        with open(paths["metadata"], "w") as f:
            json.dump(metadata, f, indent=2)

        for name, path in paths.items():
            size_kb = Path(path).stat().st_size / 1024 if Path(path).exists() else 0
            logger.info(f"  {name:<15} → {path} ({size_kb:.1f} KB)")

        return paths

    def _log_class_distribution(self, split: str, y: np.ndarray) -> None:
        """Log class distribution for a split."""
        unique, counts = np.unique(y, return_counts=True)
        total = len(y)
        lines = [f"\n  {split} Class Distribution ({total:,} samples):"]
        for cls, cnt in zip(unique, counts):
            name = LABEL_NAMES.get(int(cls), f"class_{cls}")
            pct = cnt / total * 100
            bar = "█" * int(pct / 2)
            lines.append(f"    {name:<12} {cnt:>7,} ({pct:5.1f}%) {bar}")
        logger.info("\n".join(lines))


# ═══════════════════════════════════════════════════════════════
# Artifact Loader (for training/inference)
# ═══════════════════════════════════════════════════════════════

def load_processed_data(
    dataset: str = "nsl-kdd",
    data_dir: str = "data/processed",
) -> Dict:
    """
    Load pre-processed data artifacts from disk.

    Returns:
        dict with X_train, X_test, y_train, y_test, normalizer, metadata
    """
    out = Path(data_dir) / dataset

    required = ["X_train.npy", "X_test.npy", "y_train.npy",
                 "y_test.npy", "normalizer.pkl"]

    for fname in required:
        if not (out / fname).exists():
            raise FileNotFoundError(
                f"Processed data not found: {out / fname}\n"
                f"Run: python -m src.preprocessing.pipeline --dataset {dataset}"
            )

    import json
    metadata = {}
    meta_path = out / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)

    return {
        "X_train":    np.load(out / "X_train.npy"),
        "X_test":     np.load(out / "X_test.npy"),
        "y_train":    np.load(out / "y_train.npy"),
        "y_test":     np.load(out / "y_test.npy"),
        "normalizer": FeatureNormalizer.load(str(out / "normalizer.pkl")),
        "metadata":   metadata,
    }


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NetGuard IDS — Run Preprocessing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic preprocessing
  python -m src.preprocessing.pipeline --dataset nsl-kdd

  # With SMOTE resampling and MinMax scaling
  python -m src.preprocessing.pipeline --dataset nsl-kdd --scaler minmax --resample

  # CICIDS2017 dataset
  python -m src.preprocessing.pipeline --dataset cicids2017 --scaler robust

  # UNSW-NB15 dataset
  python -m src.preprocessing.pipeline --dataset unsw-nb15
        """,
    )
    parser.add_argument(
        "--dataset", default="nsl-kdd",
        choices=["nsl-kdd", "cicids2017", "unsw-nb15"],
        help="Dataset to preprocess (default: nsl-kdd)",
    )
    parser.add_argument(
        "--scaler", default="standard",
        choices=["standard", "minmax", "robust"],
        help="Feature scaling method (default: standard)",
    )
    parser.add_argument(
        "--resample", action="store_true",
        help="Apply SMOTE resampling for class balance",
    )
    parser.add_argument(
        "--resample-strategy", default="smote",
        choices=["smote", "oversample", "undersample"],
        help="Resampling strategy when --resample is set",
    )
    parser.add_argument(
        "--output-dir", default="data/processed",
        help="Output directory for processed artifacts",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING"],
    )

    args = parser.parse_args()

    setup_logger(log_level=args.log_level)

    pipeline = PreprocessingPipeline(
        dataset=args.dataset,
        scaler=args.scaler,
        resample=args.resample,
        resample_strategy=args.resample_strategy,
        output_dir=args.output_dir,
    )

    artifacts = pipeline.run()

    print("\n✅ Preprocessing complete!")
    print(f"   Artifacts saved to: {args.output_dir}/{args.dataset}/")
    print(f"\nNext step — train models:")
    print(f"   python scripts/train_models.py --dataset {args.dataset}")

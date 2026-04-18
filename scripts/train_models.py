#!/usr/bin/env python3
"""
NetGuard IDS — Model Training CLI

Usage:
  python scripts/train_models.py --dataset nsl-kdd
  python scripts/train_models.py --dataset nsl-kdd --models random_forest xgboost
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logger import setup_logger, get_logger
from src.detection.trainer import Trainer

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="NetGuard IDS — Train ML Models")
    parser.add_argument("--dataset", default="nsl-kdd",
                        choices=["nsl-kdd", "cicids2017", "unsw-nb15"])
    parser.add_argument("--models", nargs="+",
                        choices=["random_forest", "xgboost", "mlp", "lstm"],
                        default=None, help="Models to train (default: all)")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args()

    setup_logger(log_level=args.log_level)

    data_path = Path(args.data_dir) / args.dataset / "X_train.npy"
    if not data_path.exists():
        print(f"\n❌ Preprocessed data not found: {data_path}")
        print(f"   Run: python -m src.preprocessing.pipeline --dataset {args.dataset}\n")
        sys.exit(1)

    trainer = Trainer(
        dataset=args.dataset, model_dir=args.model_dir,
        data_dir=args.data_dir, val_split=args.val_split,
    )
    results = trainer.train_all(models=args.models)

    print("\n" + "="*60 + "\n✅ TRAINING COMPLETE\n" + "="*60)
    for name, metrics in results["metrics"].items():
        print(f"  {name:<20} acc={metrics['accuracy']:.4f}  "
              f"f1={metrics['f1_macro']:.4f}  "
              f"DR={metrics['detection_rate']:.4f}  "
              f"FPR={metrics['false_positive_rate']:.4f}")
    print(f"\n  Models saved to: {args.model_dir}/{args.dataset}/")
    print("\nNext: uvicorn src.api.main:app --reload --port 8000")


if __name__ == "__main__":
    main()

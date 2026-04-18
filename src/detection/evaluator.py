"""
NetGuard IDS — Model Evaluator
Computes: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC/AUC,
Detection Rate, False Positive Rate, per-class metrics, and model comparison.
"""

import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.utils.logger import get_logger
from src.utils.config import ATTACK_CLASSES

logger = get_logger(__name__)


class ModelEvaluator:
    """
    Evaluates trained IDS models and generates performance reports.
    """

    def __init__(self, output_dir: str = "models/reports",
                 class_names: Optional[Dict[int, str]] = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.class_names = class_names or ATTACK_CLASSES

    def evaluate(self, model: Any, X_test: np.ndarray, y_test: np.ndarray,
                 model_name: str = "model", compute_roc: bool = True) -> Dict:
        logger.info(f"Evaluating: {model_name} | {X_test.shape[0]:,} samples")
        t0 = time.time()

        y_pred = model.predict(X_test)
        inference_ms = (time.time() - t0) * 1000 / len(X_test)

        classes = np.unique(np.concatenate([y_test, y_pred]))
        class_labels = [self.class_names.get(int(c), str(c)) for c in classes]

        accuracy      = float(accuracy_score(y_test, y_pred))
        prec_macro    = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        recall_macro  = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro      = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted   = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        attack_mask = y_test != 0
        detection_rate = float(accuracy_score(y_test[attack_mask], y_pred[attack_mask])) if attack_mask.sum() > 0 else 0.0

        normal_mask = y_test == 0
        fpr = float(((y_pred[normal_mask] != 0)).sum() / normal_mask.sum()) if normal_mask.sum() > 0 else 0.0

        cm = confusion_matrix(y_test, y_pred, labels=list(classes))

        per_class = {}
        for cls, label in zip(classes, class_labels):
            tp  = int(((y_test == cls) & (y_pred == cls)).sum())
            fp_ = int(((y_test != cls) & (y_pred == cls)).sum())
            fn  = int(((y_test == cls) & (y_pred != cls)).sum())
            tn  = int(len(y_test) - tp - fp_ - fn)
            n_true = int((y_test == cls).sum())
            prec = tp / (tp + fp_) if (tp + fp_) > 0 else 0.0
            rec  = tp / (tp + fn)  if (tp + fn)  > 0 else 0.0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            per_class[label] = {
                "n_samples": n_true, "true_positives": tp,
                "false_positives": fp_, "false_negatives": fn, "true_negatives": tn,
                "precision": round(prec, 4), "recall": round(rec, 4),
                "f1_score": round(f1, 4), "detection_rate": round(rec, 4),
                "false_positive_rate": round(fp_ / max(tn + fp_, 1), 4),
            }

        report_str = classification_report(
            y_test, y_pred, labels=list(classes),
            target_names=class_labels, zero_division=0)

        roc_data = {}
        if compute_roc:
            try:
                proba = model.predict_proba(X_test)
                roc_data = self._compute_roc(y_test, proba, classes)
            except Exception as e:
                logger.warning(f"ROC computation failed: {e}")

        metrics = {
            "model_name": model_name,
            "n_samples": int(len(y_test)),
            "n_classes": int(len(classes)),
            "classes": [int(c) for c in classes],
            "class_names": class_labels,
            "accuracy": round(accuracy, 4),
            "precision_macro": round(prec_macro, 4),
            "recall_macro": round(recall_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_weighted": round(f1_weighted, 4),
            "detection_rate": round(detection_rate, 4),
            "false_positive_rate": round(fpr, 4),
            "inference_ms_per_sample": round(inference_ms, 4),
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_labels": class_labels,
            "classification_report": report_str,
            "roc": roc_data,
        }

        logger.info(
            f"  accuracy={accuracy:.4f} | f1_macro={f1_macro:.4f} | "
            f"DR={detection_rate:.4f} | FPR={fpr:.4f} | "
            f"inference={inference_ms:.3f}ms/sample"
        )
        self._print_summary(metrics)
        return metrics

    def _compute_roc(self, y_true, y_proba, classes):
        roc_data = {}
        n_classes = len(classes)
        if n_classes == 2:
            y_bin = (y_true == classes[1]).astype(int)
            fpr_arr, tpr_arr, _ = roc_curve(y_bin, y_proba[:, 1])
            auc = float(roc_auc_score(y_bin, y_proba[:, 1]))
            label = self.class_names.get(int(classes[1]), str(classes[1]))
            roc_data[label] = {"fpr": fpr_arr.tolist(), "tpr": tpr_arr.tolist(), "auc": round(auc, 4)}
        else:
            y_bin = label_binarize(y_true, classes=list(classes))
            for i, cls in enumerate(classes):
                label = self.class_names.get(int(cls), str(cls))
                if y_bin[:, i].sum() == 0:
                    continue
                try:
                    fpr_arr, tpr_arr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
                    auc = float(roc_auc_score(y_bin[:, i], y_proba[:, i]))
                    roc_data[label] = {
                        "fpr": fpr_arr.tolist()[:100], "tpr": tpr_arr.tolist()[:100],
                        "auc": round(auc, 4)
                    }
                except Exception:
                    pass
            try:
                macro_auc = float(roc_auc_score(
                    y_bin, y_proba[:, :n_classes], multi_class="ovr", average="macro"))
                roc_data["macro_auc"] = round(macro_auc, 4)
            except Exception:
                pass
        return roc_data

    def plot_confusion_matrix(self, metrics: Dict, save: bool = True,
                               show: bool = False) -> Optional[str]:
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            logger.warning("matplotlib/seaborn not available")
            return None

        cm = np.array(metrics["confusion_matrix"])
        labels = metrics["confusion_matrix_labels"]
        model_name = metrics["model_name"]
        cm_norm = cm.astype(float)
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm = cm_norm / row_sums

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=axes[0])
        axes[0].set_title(f"{model_name} — Confusion Matrix (counts)", fontweight="bold")
        axes[0].set_ylabel("True Label")
        axes[0].set_xlabel("Predicted Label")
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
                    xticklabels=labels, yticklabels=labels, ax=axes[1], vmin=0, vmax=1)
        axes[1].set_title(f"{model_name} — Confusion Matrix (normalized)", fontweight="bold")
        axes[1].set_ylabel("True Label")
        axes[1].set_xlabel("Predicted Label")
        plt.tight_layout()

        save_path = None
        if save:
            save_path = str(self.output_dir / f"{model_name}_confusion_matrix.png")
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Confusion matrix saved → {save_path}")
        if show:
            plt.show()
        plt.close()
        return save_path

    def plot_roc_curves(self, metrics: Dict, save: bool = True,
                        show: bool = False) -> Optional[str]:
        roc_data = metrics.get("roc", {})
        if not roc_data:
            return None
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return None

        fig, ax = plt.subplots(figsize=(10, 8))
        colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"]
        for i, (label, roc) in enumerate(roc_data.items()):
            if label == "macro_auc":
                continue
            fpr_l = roc.get("fpr", [])
            tpr_l = roc.get("tpr", [])
            auc = roc.get("auc", 0)
            if not fpr_l:
                continue
            ax.plot(fpr_l, tpr_l, color=colors[i % len(colors)], lw=2,
                    label=f"{label} (AUC={auc:.3f})")

        macro_auc = roc_data.get("macro_auc")
        if macro_auc:
            ax.text(0.6, 0.1, f"Macro AUC = {macro_auc:.3f}", transform=ax.transAxes,
                    fontsize=12, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(f"{metrics['model_name']} — ROC Curves", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        save_path = None
        if save:
            save_path = str(self.output_dir / f"{metrics['model_name']}_roc_curves.png")
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        return save_path

    def plot_feature_importance(self, model: Any, model_name: str, top_n: int = 20,
                                 save: bool = True, show: bool = False) -> Optional[str]:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        try:
            # Try get_feature_importance() first, then feature_importance() as fallback
            if hasattr(model, "get_feature_importance"):
                result = model.get_feature_importance(top_n=top_n)
            elif hasattr(model, "feature_importance"):
                result = model.feature_importance(top_n=top_n)
            else:
                return None
            # Normalize: result can be dict {name: score} or list [(name, score)]
            if isinstance(result, dict):
                importance_pairs = sorted(result.items(), key=lambda x: x[1], reverse=True)[:top_n]
            else:
                importance_pairs = result
        except Exception:
            return None
        if not importance_pairs:
            return None

        features, scores = zip(*importance_pairs)
        y_pos = np.arange(len(features))
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(y_pos, scores, color=plt.cm.viridis(np.linspace(0.3, 0.9, len(features))))
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("Feature Importance")
        ax.set_title(f"{model_name} — Top {top_n} Features", fontweight="bold")
        plt.tight_layout()

        save_path = None
        if save:
            save_path = str(self.output_dir / f"{model_name}_feature_importance.png")
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        return save_path

    def save_report(self, metrics: Dict, filename: Optional[str] = None) -> str:
        if filename is None:
            filename = f"{metrics['model_name']}_metrics.json"
        path = self.output_dir / filename
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        logger.info(f"Report saved → {path}")
        return str(path)

    def compare_models(self, results: Dict[str, Dict], save: bool = True) -> pd.DataFrame:
        rows = []
        for name, m in results.items():
            row = {
                "Model": name,
                "Accuracy": f"{m['accuracy']:.4f}",
                "F1 (macro)": f"{m['f1_macro']:.4f}",
                "F1 (weighted)": f"{m['f1_weighted']:.4f}",
                "Detection Rate": f"{m['detection_rate']:.4f}",
                "False Pos Rate": f"{m['false_positive_rate']:.4f}",
                "ms/sample": f"{m['inference_ms_per_sample']:.3f}",
            }
            for cls_name, cls_m in m.get("per_class", {}).items():
                row[f"F1_{cls_name}"] = f"{cls_m['f1_score']:.4f}"
            rows.append(row)

        df = pd.DataFrame(rows).set_index("Model")
        print("\n" + "="*80 + "\nMODEL COMPARISON\n" + "="*80)
        print(df.to_string())
        print("="*80 + "\n")

        if save:
            csv_path = self.output_dir / "model_comparison.csv"
            df.to_csv(csv_path)
            logger.info(f"Comparison table saved → {csv_path}")
        return df

    def _print_summary(self, m: Dict) -> None:
        print(f"\n{'─'*60}")
        print(f"  Model:          {m['model_name']}")
        print(f"  Accuracy:       {m['accuracy']:.4f}")
        print(f"  F1 (macro):     {m['f1_macro']:.4f}")
        print(f"  Detection Rate: {m['detection_rate']:.4f}")
        print(f"  False Pos Rate: {m['false_positive_rate']:.4f}")
        print(f"  Inference:      {m['inference_ms_per_sample']:.3f} ms/sample")
        for cls, cm in m.get("per_class", {}).items():
            print(f"    {cls:<15} DR={cm['detection_rate']:.3f}  F1={cm['f1_score']:.3f}  (n={cm['n_samples']:,})")
        print(f"{'─'*60}\n")

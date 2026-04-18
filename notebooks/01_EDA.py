#!/usr/bin/env python
# coding: utf-8

# # NetGuard IDS — Exploratory Data Analysis
# 
# This notebook covers:
# 1. Dataset loading and inspection
# 2. Class distribution analysis
# 3. Feature correlation heatmap
# 4. Attack type visualizations
# 5. Feature importance preview

# ## 1. Setup

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sys.path.insert(0, str(Path(".").resolve()))

from src.utils.logger import setup_logger
from src.preprocessing.dataset_loader import NSLKDDLoader, LABEL_NAMES, UNIFIED_LABEL_MAP
from src.preprocessing.feature_extractor import FEATURE_NAMES
from src.preprocessing.normalizer import FeatureNormalizer

setup_logger(log_level="WARNING")  # Suppress verbose logs in notebook

# Plot style
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")
FIGSIZE = (14, 6)

print("✅ Setup complete")


# ## 2. Load NSL-KDD Dataset

# +
TRAIN_PATH = "data/raw/KDDTrain+.txt"
TEST_PATH  = "data/raw/KDDTest+.txt"

try:
    loader = NSLKDDLoader(TRAIN_PATH, TEST_PATH)
    X_train, y_train = loader.load_train()
    X_test, y_test = loader.load_test()
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
except FileNotFoundError:
    print("⚠️  Dataset not found. Generating synthetic data for demo...")
    np.random.seed(42)
    n = 1000
    X_train = pd.DataFrame(
        np.random.randn(n, 41), columns=FEATURE_NAMES
    )
    X_train["protocol_type"] = np.random.choice(["tcp", "udp", "icmp"], n)
    X_train["service"] = np.random.choice(["http", "ftp", "ssh", "other"], n)
    X_train["flag"] = np.random.choice(["SF", "S0", "REJ", "OTH"], n)
    X_train["src_bytes"] = np.abs(np.random.randn(n) * 1000).astype(int)
    y_train = np.random.choice([0,1,2,3,4], n, p=[0.67,0.18,0.10,0.03,0.02])
    X_test = X_train.copy()
    y_test = y_train.copy()
    print(f"Using synthetic data: Train={X_train.shape}, Test={X_test.shape}")


# ## 3. Basic Dataset Statistics

print("\n" + "="*60)
print("DATASET OVERVIEW")
print("="*60)
print(f"Training samples:  {len(X_train):>10,}")
print(f"Test samples:      {len(X_test):>10,}")
print(f"Features:          {X_train.shape[1]:>10}")
print(f"Attack classes:    {len(UNIFIED_LABEL_MAP):>10}")
print("\nFeature dtypes:")
print(X_train.dtypes.value_counts())
print("\nMissing values:")
print(X_train.isnull().sum().sum())
print("\nBasic statistics (numeric only):")
numeric_cols = X_train.select_dtypes(include=[np.number]).columns[:10]
print(X_train[numeric_cols].describe().round(2))


# ## 4. Class Distribution

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)

for ax, (y, title) in zip(axes, [(y_train, "Train"), (y_test, "Test")]):
    unique, counts = np.unique(y, return_counts=True)
    labels = [LABEL_NAMES.get(int(u), str(u)) for u in unique]
    colors = ["#2ecc71", "#e74c3c", "#f39c12", "#9b59b6", "#3498db"][:len(unique)]

    bars = ax.bar(labels, counts, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_title(f"{title} Set — Class Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Attack Class")
    ax.set_ylabel("Sample Count")

    for bar, count in zip(bars, counts):
        pct = count / len(y) * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=10)

plt.tight_layout()
plt.savefig("notebooks/class_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: notebooks/class_distribution.png")


# ## 5. Feature Correlation Heatmap (numeric only)

numeric_df = X_train.select_dtypes(include=[np.number]).copy()
numeric_df["label"] = y_train

# Select top 15 features by variance for readability
variances = numeric_df.var()
top_15_cols = variances.nlargest(15).index.tolist()
if "label" not in top_15_cols:
    top_15_cols.append("label")

corr = numeric_df[top_15_cols].corr()

plt.figure(figsize=(14, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap="RdYlGn", center=0, vmin=-1, vmax=1,
    square=True, linewidths=0.5,
    annot_kws={"size": 8}
)
plt.title("Feature Correlation Matrix (Top 15 by Variance)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("notebooks/correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: notebooks/correlation_heatmap.png")


# ## 6. Feature Distributions by Attack Class

# Select top 4 numeric features to visualize
plot_features = ["duration", "src_bytes", "dst_bytes", "count"]
plot_features = [f for f in plot_features if f in X_train.columns]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

label_colors = {
    "NORMAL": "#2ecc71", "DoS": "#e74c3c",
    "Probe": "#f39c12", "R2L": "#9b59b6", "U2R": "#3498db"
}

for ax, feat in zip(axes, plot_features):
    for label_idx, label_name in LABEL_NAMES.items():
        mask = y_train == label_idx
        if mask.sum() == 0:
            continue
        data = X_train.loc[mask, feat].astype(float)
        # Log transform for better visibility
        data = np.log1p(np.abs(data))
        ax.hist(
            data, bins=30, alpha=0.6,
            label=label_name,
            color=label_colors.get(label_name, "#95a5a6"),
            density=True
        )
    ax.set_title(f"log(1+{feat}) Distribution by Class", fontsize=11)
    ax.set_xlabel(feat)
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("notebooks/feature_distributions.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: notebooks/feature_distributions.png")


# ## 7. Protocol and Service Analysis

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Protocol distribution
if "protocol_type" in X_train.columns:
    proto_counts = X_train["protocol_type"].value_counts()
    axes[0].pie(
        proto_counts.values, labels=proto_counts.index,
        autopct="%1.1f%%", colors=sns.color_palette("husl", len(proto_counts))
    )
    axes[0].set_title("Protocol Distribution", fontweight="bold")

# Service top 10
if "service" in X_train.columns:
    top_services = X_train["service"].value_counts().head(10)
    axes[1].barh(top_services.index, top_services.values,
                 color=sns.color_palette("Blues_r", 10))
    axes[1].set_title("Top 10 Services", fontweight="bold")
    axes[1].set_xlabel("Count")

# Flag distribution
if "flag" in X_train.columns:
    flag_counts = X_train["flag"].value_counts()
    axes[2].bar(flag_counts.index, flag_counts.values,
                color=sns.color_palette("Set2", len(flag_counts)))
    axes[2].set_title("TCP Flag Distribution", fontweight="bold")
    axes[2].set_xlabel("Flag")
    axes[2].set_ylabel("Count")
    plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=45)

plt.tight_layout()
plt.savefig("notebooks/categorical_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: notebooks/categorical_analysis.png")


# ## 8. Preprocessing Preview

print("\n" + "="*60)
print("PREPROCESSING PREVIEW")
print("="*60)

normalizer = FeatureNormalizer(scaler_type="standard")
X_scaled = normalizer.fit_transform(X_train)

print(f"Before scaling: mean={X_train.select_dtypes(include=[np.number]).values.mean():.2f}, "
      f"std={X_train.select_dtypes(include=[np.number]).values.std():.2f}")
print(f"After scaling:  mean={X_scaled.mean():.4f}, std={X_scaled.std():.4f}")
print(f"Output features: {normalizer.n_features}")
print(f"Label encoders:  {list(normalizer._label_encoders.keys())}")

# Encoding examples
for col in ["protocol_type", "service", "flag"]:
    le = normalizer.get_label_encoder(col)
    if le:
        print(f"  {col} classes: {list(le.classes_[:5])} ...")


# ## 9. Class Imbalance Summary

print("\n" + "="*60)
print("CLASS IMBALANCE SUMMARY")
print("="*60)
print(f"{'Class':<15} {'Train':>10} {'Train%':>8} {'Test':>8} {'Test%':>7}")
print("-" * 50)

for idx, name in LABEL_NAMES.items():
    train_cnt = (y_train == idx).sum()
    test_cnt  = (y_test == idx).sum()
    train_pct = train_cnt / len(y_train) * 100
    test_pct  = test_cnt / len(y_test) * 100
    print(f"{name:<15} {train_cnt:>10,} {train_pct:>7.2f}% {test_cnt:>8,} {test_pct:>6.2f}%")

print("\n💡 Recommendation: Use SMOTE or class_weight='balanced' for U2R and R2L classes")
print("\n✅ EDA Complete — Run preprocessing:")
print("   python -m src.preprocessing.pipeline --dataset nsl-kdd")

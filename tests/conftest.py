"""
NetGuard IDS — Pytest Configuration & Shared Fixtures
"""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.feature_extractor import FEATURE_NAMES
from src.preprocessing.normalizer import FeatureNormalizer
from src.preprocessing.dataset_loader import UNIFIED_LABEL_MAP


# ─────────────────────────────────────────────
# Shared data fixtures
# ─────────────────────────────────────────────

@pytest.fixture(scope="session")
def label_map():
    return UNIFIED_LABEL_MAP


@pytest.fixture(scope="session")
def feature_names():
    return FEATURE_NAMES


@pytest.fixture
def random_feature_df():
    """Random DataFrame with all 41 features."""
    np.random.seed(123)
    n = 50
    data = {}
    for col in FEATURE_NAMES:
        data[col] = np.random.randn(n)
    data["protocol_type"] = np.random.choice(["tcp", "udp", "icmp"], n)
    data["service"] = np.random.choice(["http", "ftp", "ssh"], n)
    data["flag"] = np.random.choice(["SF", "S0", "REJ"], n)
    return pd.DataFrame(data)


@pytest.fixture
def binary_labels():
    """Binary classification labels."""
    np.random.seed(123)
    return np.random.choice([0, 1], 50, p=[0.7, 0.3])


@pytest.fixture
def multiclass_labels():
    """Multi-class labels (0-4)."""
    np.random.seed(123)
    return np.random.choice([0, 1, 2, 3, 4], 50, p=[0.6, 0.15, 0.15, 0.05, 0.05])


@pytest.fixture
def scaled_data(random_feature_df):
    """Pre-scaled feature array."""
    normalizer = FeatureNormalizer(scaler_type="standard")
    X_scaled = normalizer.fit_transform(random_feature_df)
    return X_scaled, normalizer


@pytest.fixture
def tmp_model_dir(tmp_path):
    """Temporary directory for model artifacts."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    return model_dir

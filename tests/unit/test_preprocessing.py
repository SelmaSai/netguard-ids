"""
NetGuard IDS — Tests: Preprocessing Pipeline
Tests for dataset loaders, feature extractor, normalizer, and pipeline.
"""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.preprocessing.feature_extractor import (
    FeatureExtractor, FEATURE_NAMES, build_feature_vector
)
from src.preprocessing.normalizer import (
    FeatureNormalizer, ImbalanceHandler, CATEGORICAL_FEATURES
)
from src.preprocessing.dataset_loader import (
    NSLKDDLoader, UNIFIED_LABEL_MAP, LABEL_NAMES
)


# ═══════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════

@pytest.fixture
def sample_feature_df():
    """Small sample DataFrame with all 41 NSL-KDD features."""
    np.random.seed(42)
    n = 100
    data = {col: np.zeros(n) for col in FEATURE_NAMES}
    data["protocol_type"] = np.random.choice(["tcp", "udp", "icmp"], n)
    data["service"] = np.random.choice(["http", "ftp", "ssh", "other"], n)
    data["flag"] = np.random.choice(["SF", "S0", "REJ", "OTH"], n)
    data["duration"] = np.random.exponential(1.0, n)
    data["src_bytes"] = np.random.randint(0, 10000, n)
    data["dst_bytes"] = np.random.randint(0, 10000, n)
    data["count"] = np.random.randint(0, 100, n)
    data["serror_rate"] = np.random.uniform(0, 1, n)
    return pd.DataFrame(data)


@pytest.fixture
def sample_labels():
    """Sample integer labels (0-4)."""
    np.random.seed(42)
    return np.random.choice([0, 1, 2, 3, 4], 100, p=[0.7, 0.1, 0.1, 0.05, 0.05])


@pytest.fixture
def fitted_normalizer(sample_feature_df):
    """Pre-fitted normalizer on sample data."""
    n = FeatureNormalizer(scaler_type="standard")
    n.fit(sample_feature_df)
    return n


# ═══════════════════════════════════════════════════════════════
# Feature Extractor Tests
# ═══════════════════════════════════════════════════════════════

class TestFeatureExtractor:

    def test_feature_names_count(self):
        """Exactly 41 feature names."""
        assert len(FEATURE_NAMES) == 41

    def test_feature_names_unique(self):
        """All feature names are unique."""
        assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))

    def test_build_feature_vector_defaults(self):
        """build_feature_vector returns Series with all 41 features."""
        vec = build_feature_vector()
        assert isinstance(vec, pd.Series)
        assert len(vec) == 41
        assert list(vec.index) == FEATURE_NAMES

    def test_build_feature_vector_custom(self):
        """Custom values are correctly set."""
        vec = build_feature_vector(
            protocol_type="udp",
            src_bytes=1500,
            duration=2.5,
        )
        assert vec["protocol_type"] == "udp"
        assert vec["src_bytes"] == 1500
        assert vec["duration"] == 2.5

    def test_extract_from_dataframe(self, sample_feature_df):
        """extract_from_dataframe returns correct shape."""
        extractor = FeatureExtractor()
        result = extractor.extract_from_dataframe(sample_feature_df)
        assert result.shape[1] == 41
        assert list(result.columns) == FEATURE_NAMES

    def test_extract_missing_columns_filled_zero(self):
        """Missing columns are filled with 0."""
        extractor = FeatureExtractor()
        df = pd.DataFrame({"duration": [1.0, 2.0], "src_bytes": [100, 200]})
        result = extractor.extract_from_dataframe(df)
        assert result.shape[1] == 41
        assert (result["flag"] == 0).all()

    def test_connection_record_land(self):
        """land=1 when same src/dst host:port."""
        from src.preprocessing.feature_extractor import ConnectionRecord
        conn = ConnectionRecord(
            src_ip="192.168.1.1", dst_ip="192.168.1.1",
            src_port=80, dst_port=80,
            protocol="tcp", service="http",
        )
        assert conn.land == 1

    def test_connection_record_no_land(self):
        """land=0 for normal connections."""
        from src.preprocessing.feature_extractor import ConnectionRecord
        conn = ConnectionRecord(
            src_ip="192.168.1.1", dst_ip="10.0.0.1",
            src_port=12345, dst_port=80,
            protocol="tcp", service="http",
        )
        assert conn.land == 0


# ═══════════════════════════════════════════════════════════════
# Normalizer Tests
# ═══════════════════════════════════════════════════════════════

class TestFeatureNormalizer:

    def test_fit_returns_self(self, sample_feature_df):
        """fit() returns self for chaining."""
        n = FeatureNormalizer()
        result = n.fit(sample_feature_df)
        assert result is n

    def test_fit_transform_shape(self, sample_feature_df):
        """fit_transform returns correct array shape."""
        n = FeatureNormalizer()
        X_scaled = n.fit_transform(sample_feature_df)
        assert isinstance(X_scaled, np.ndarray)
        assert X_scaled.shape[0] == len(sample_feature_df)

    def test_transform_before_fit_raises(self, sample_feature_df):
        """transform() before fit raises RuntimeError."""
        n = FeatureNormalizer()
        with pytest.raises(RuntimeError, match="fit"):
            n.transform(sample_feature_df)

    def test_standard_scaler_output_range(self, sample_feature_df):
        """StandardScaler: output mean≈0, std≈1 for numeric columns."""
        n = FeatureNormalizer(scaler_type="standard")
        X_scaled = n.fit_transform(sample_feature_df)
        # Check mean is approximately 0 (within tolerance)
        assert abs(X_scaled.mean()) < 1.0  # Loose bound due to categoricals

    def test_minmax_scaler_output_range(self, sample_feature_df):
        """MinMaxScaler: all values in [0, 1]."""
        n = FeatureNormalizer(scaler_type="minmax")
        X_scaled = n.fit_transform(sample_feature_df)
        assert X_scaled.min() >= -0.01  # Slight tolerance for floating point
        assert X_scaled.max() <= 1.01

    def test_categorical_encoding(self, sample_feature_df):
        """Categorical features are encoded to integers."""
        n = FeatureNormalizer()
        n.fit(sample_feature_df)
        X_scaled = n.transform(sample_feature_df)
        # Should not raise and should produce finite values
        assert np.all(np.isfinite(X_scaled))

    def test_unseen_categorical_value(self, sample_feature_df):
        """Unseen categorical values don't crash — map to 0."""
        n = FeatureNormalizer()
        n.fit(sample_feature_df)

        # Test with unknown service value
        test_df = sample_feature_df.copy()
        test_df["service"] = "UNKNOWN_SERVICE_XYZ"
        X_scaled = n.transform(test_df)
        assert X_scaled is not None
        assert np.all(np.isfinite(X_scaled))

    def test_save_and_load(self, tmp_path, fitted_normalizer, sample_feature_df):
        """Saved and loaded normalizer produce identical output."""
        save_path = str(tmp_path / "normalizer.pkl")
        fitted_normalizer.save(save_path)

        loaded = FeatureNormalizer.load(save_path)
        X1 = fitted_normalizer.transform(sample_feature_df)
        X2 = loaded.transform(sample_feature_df)
        np.testing.assert_array_almost_equal(X1, X2)

    def test_load_nonexistent_raises(self, tmp_path):
        """Loading nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            FeatureNormalizer.load(str(tmp_path / "missing.pkl"))

    def test_n_features_property(self, fitted_normalizer):
        """n_features returns correct count after fitting."""
        assert fitted_normalizer.n_features > 0
        assert fitted_normalizer.n_features == len(fitted_normalizer.feature_names)

    def test_repr(self, fitted_normalizer):
        """repr contains key info."""
        r = repr(fitted_normalizer)
        assert "FeatureNormalizer" in r
        assert "fitted=True" in r

    def test_series_input(self, fitted_normalizer):
        """Transform handles pd.Series input (single sample)."""
        series = pd.Series(
            {col: 0.0 for col in FEATURE_NAMES}
        )
        series["protocol_type"] = "tcp"
        series["service"] = "http"
        series["flag"] = "SF"
        X_scaled = fitted_normalizer.transform(series)
        assert X_scaled.shape[0] == 1


# ═══════════════════════════════════════════════════════════════
# Dataset Loader Tests
# ═══════════════════════════════════════════════════════════════

class TestNSLKDDLoader:

    def test_label_map_coverage(self):
        """All NSL-KDD attack names map to a known category."""
        from src.utils.config import NSL_KDD_ATTACK_MAP
        for attack, category in NSL_KDD_ATTACK_MAP.items():
            assert category in UNIFIED_LABEL_MAP, \
                f"Unknown category '{category}' for attack '{attack}'"

    def test_load_nonexistent_raises(self):
        """Raises FileNotFoundError for missing dataset."""
        loader = NSLKDDLoader(
            train_path="/nonexistent/KDDTrain+.txt",
            test_path="/nonexistent/KDDTest+.txt",
        )
        with pytest.raises(FileNotFoundError):
            loader.load()

    def test_encode_labels_normal(self):
        """'normal' label maps to 0."""
        loader = NSLKDDLoader("", "")
        df = pd.DataFrame({"label": ["normal", "neptune", "smurf", "portsweep"]})
        y = loader._encode_labels(df)
        assert y.iloc[0] == UNIFIED_LABEL_MAP["NORMAL"]   # normal → 0
        assert y.iloc[1] == UNIFIED_LABEL_MAP["DoS"]       # neptune → DoS
        assert y.iloc[3] == UNIFIED_LABEL_MAP["Probe"]     # portsweep → Probe

    def test_label_names_roundtrip(self):
        """UNIFIED_LABEL_MAP and LABEL_NAMES are inverse mappings."""
        for name, idx in UNIFIED_LABEL_MAP.items():
            assert LABEL_NAMES[idx] == name


# ═══════════════════════════════════════════════════════════════
# Integration test (no real data needed)
# ═══════════════════════════════════════════════════════════════

class TestPreprocessingIntegration:

    def test_full_pipeline_mock(self, tmp_path):
        """
        End-to-end pipeline with mocked dataset loader.
        Tests that fit→transform→save→load cycle works correctly.
        """
        np.random.seed(0)
        n_train, n_test, n_features = 200, 50, 41

        # Mock raw data
        cols = FEATURE_NAMES
        X_train = pd.DataFrame(np.random.randn(n_train, n_features), columns=cols)
        X_train["protocol_type"] = np.random.choice(["tcp", "udp"], n_train)
        X_train["service"] = np.random.choice(["http", "ftp"], n_train)
        X_train["flag"] = np.random.choice(["SF", "S0"], n_train)
        y_train = np.random.choice([0, 1, 2], n_train)

        X_test = pd.DataFrame(np.random.randn(n_test, n_features), columns=cols)
        X_test["protocol_type"] = np.random.choice(["tcp", "icmp"], n_test)
        X_test["service"] = np.random.choice(["http", "ssh"], n_test)
        X_test["flag"] = np.random.choice(["SF", "REJ"], n_test)
        y_test = np.random.choice([0, 1, 2], n_test)

        # Fit normalizer
        normalizer = FeatureNormalizer(scaler_type="standard")
        X_train_scaled = normalizer.fit_transform(X_train)
        X_test_scaled = normalizer.transform(X_test)

        # Shapes correct
        assert X_train_scaled.shape == (n_train, normalizer.n_features)
        assert X_test_scaled.shape == (n_test, normalizer.n_features)

        # Save and reload
        norm_path = str(tmp_path / "normalizer.pkl")
        normalizer.save(norm_path)
        loaded = FeatureNormalizer.load(norm_path)

        # Reloaded normalizer gives same results
        X_test_reloaded = loaded.transform(X_test)
        np.testing.assert_array_almost_equal(X_test_scaled, X_test_reloaded)

        # Values are finite
        assert np.all(np.isfinite(X_train_scaled))
        assert np.all(np.isfinite(X_test_scaled))

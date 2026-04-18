"""
NetGuard IDS — Normalizer
Handles all data transformations: categorical encoding, feature scaling,
and missing value imputation. Fits on training data and transforms consistently.

Supports:
  - StandardScaler, MinMaxScaler, RobustScaler
  - Label encoding for categorical features (protocol_type, service, flag)
  - Missing value imputation (median strategy)
  - Class imbalance handling via SMOTE
"""

import os
import pickle
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
)
from sklearn.impute import SimpleImputer

from src.utils.logger import get_logger
from src.preprocessing.feature_extractor import (
    FEATURE_NAMES,
)

logger = get_logger(__name__)

# ─────────────────────────────────────────────
# Categorical feature definitions
# ─────────────────────────────────────────────

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]

NUMERIC_FEATURES = [f for f in FEATURE_NAMES if f not in CATEGORICAL_FEATURES]

# All known values (from NSL-KDD) — ensures consistent encoding
PROTOCOL_TYPES = ["icmp", "tcp", "udp"]

SERVICE_VALUES = [
    "aol", "auth", "bgp", "courier", "csnet_ns", "ctf", "daytime",
    "discard", "domain", "domain_u", "echo", "eco_i", "ecr_i", "efs",
    "exec", "finger", "ftp", "ftp_data", "gopher", "harvest", "hostnames",
    "http", "http_2784", "http_443", "http_8001", "imap4", "IRC",
    "iso_tsap", "klogin", "kshell", "ldap", "link", "login", "mtp",
    "name", "netbios_dgm", "netbios_ns", "netbios_ssn", "netstat", "nnsp",
    "nntp", "ntp_u", "other", "pm_dump", "pop_2", "pop_3", "printer",
    "private", "red_i", "remote_job", "rje", "shell", "smtp", "sql_net",
    "ssh", "sunrpc", "supdup", "systat", "telnet", "tftp_u", "tim_i",
    "time", "urh_i", "urp_i", "uucp", "uucp_path", "vmnet", "whois",
    "X11", "Z39_50",
]

FLAG_VALUES = [
    "OTH", "REJ", "RSTO", "RSTOS0", "RSTR", "S0", "S1", "S2", "S3", "SF", "SH"
]

KNOWN_VALUES = {
    "protocol_type": PROTOCOL_TYPES,
    "service": SERVICE_VALUES,
    "flag": FLAG_VALUES,
}


# ═══════════════════════════════════════════════════════════════
# Feature Normalizer
# ═══════════════════════════════════════════════════════════════

class FeatureNormalizer:
    """
    Fits and applies all preprocessing transformations.

    Pipeline:
        1. Impute missing values (median for numeric, mode for categorical)
        2. Label-encode categorical features
        3. Scale numeric features (Standard / MinMax / Robust)

    Usage:
        normalizer = FeatureNormalizer(scaler_type="standard")
        X_train_scaled = normalizer.fit_transform(X_train)
        X_test_scaled  = normalizer.transform(X_test)
        normalizer.save("models/normalizer.pkl")
    """

    def __init__(
        self,
        scaler_type: str = "standard",
        categorical_features: Optional[List[str]] = None,
        numeric_features: Optional[List[str]] = None,
    ):
        self.scaler_type = scaler_type
        self.categorical_features = categorical_features or CATEGORICAL_FEATURES
        self.numeric_features = numeric_features or NUMERIC_FEATURES

        # Fitted transformers (populated by fit())
        self._label_encoders: Dict[str, LabelEncoder] = {}
        self._imputer_numeric: Optional[SimpleImputer] = None
        self._imputer_cat: Optional[SimpleImputer] = None
        self._scaler = None
        self._is_fitted: bool = False
        self._feature_names_out: List[str] = []

    # ─────────────────────────────────────────
    # Fit
    # ─────────────────────────────────────────

    def fit(self, X: pd.DataFrame) -> "FeatureNormalizer":
        """
        Fit all transformers on training data.

        Args:
            X: Training feature DataFrame (before encoding)

        Returns:
            self
        """
        logger.info(f"Fitting normalizer on {X.shape} data")
        X = self._ensure_dataframe(X)

        # 1. Impute missing numeric values
        numeric_cols = [c for c in self.numeric_features if c in X.columns]
        self._imputer_numeric = SimpleImputer(strategy="median")
        self._imputer_numeric.fit(X[numeric_cols].astype(float))

        # 2. Impute + encode categoricals
        for col in self.categorical_features:
            if col not in X.columns:
                continue

            # Fill missing with most frequent
            fill_val = X[col].mode()[0] if len(X[col].dropna()) > 0 else "other"
            X[col] = X[col].fillna(fill_val)

            # Build label encoder with all known values
            le = LabelEncoder()
            known = KNOWN_VALUES.get(col, [])
            all_vals = sorted(set(list(X[col].astype(str).unique()) + known))
            le.fit(all_vals)
            self._label_encoders[col] = le

        # 3. Prepare full numeric array for scaler
        X_encoded = self._encode_categoricals(X)
        all_numeric_cols = [c for c in X_encoded.columns]
        self._feature_names_out = all_numeric_cols

        # 4. Fit scaler
        self._scaler = self._build_scaler()
        self._scaler.fit(X_encoded.astype(float))

        self._is_fitted = True
        logger.info(
            f"Normalizer fitted | "
            f"features={len(self._feature_names_out)} | "
            f"scaler={self.scaler_type}"
        )
        return self

    # ─────────────────────────────────────────
    # Transform
    # ─────────────────────────────────────────

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Apply fitted transformations.

        Args:
            X: Feature DataFrame

        Returns:
            Scaled numpy array
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() or load() before transform()")

        X = self._ensure_dataframe(X).copy()

        # Impute numeric
        numeric_cols = [c for c in self.numeric_features if c in X.columns]
        if numeric_cols and self._imputer_numeric:
            X[numeric_cols] = self._imputer_numeric.transform(
                X[numeric_cols].astype(float)
            )

        # Encode categoricals
        X_encoded = self._encode_categoricals(X)

        # Ensure column order matches training
        missing_cols = set(self._feature_names_out) - set(X_encoded.columns)
        for col in missing_cols:
            X_encoded[col] = 0

        X_encoded = X_encoded[self._feature_names_out].astype(float)

        # Scale
        return self._scaler.transform(X_encoded)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit then transform (convenience method)."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> pd.DataFrame:
        """Inverse scale (for interpretability)."""
        if not self._is_fitted:
            raise RuntimeError("Not fitted")
        X_orig = self._scaler.inverse_transform(X_scaled)
        return pd.DataFrame(X_orig, columns=self._feature_names_out)

    # ─────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────

    def _build_scaler(self):
        scalers = {
            "standard": StandardScaler(),
            "minmax":   MinMaxScaler(feature_range=(0, 1)),
            "robust":   RobustScaler(),
        }
        if self.scaler_type not in scalers:
            logger.warning(f"Unknown scaler '{self.scaler_type}', using standard")
            return StandardScaler()
        return scalers[self.scaler_type]

    def _ensure_dataframe(self, X) -> pd.DataFrame:
        """Ensure input is a DataFrame."""
        if isinstance(X, np.ndarray):
            # Try to use stored feature names
            if self._feature_names_out:
                return pd.DataFrame(X, columns=self._feature_names_out)
            return pd.DataFrame(X)
        if isinstance(X, pd.Series):
            return X.to_frame().T
        return X.copy()

    def _encode_categoricals(self, X: pd.DataFrame) -> pd.DataFrame:
        """Label-encode all categorical columns."""
        X = X.copy()
        for col in self.categorical_features:
            if col not in X.columns:
                X[col] = 0
                continue

            le = self._label_encoders.get(col)
            if le is None:
                X[col] = 0
                continue

            # Handle unseen values → map to 'other' or 0
            def safe_encode(val):
                val_str = str(val).strip().lower()
                if val_str in le.classes_:
                    return le.transform([val_str])[0]
                # Try case-insensitive match
                for known in le.classes_:
                    if known.lower() == val_str:
                        return le.transform([known])[0]
                return 0  # Unknown value

            X[col] = X[col].apply(safe_encode)

        return X

    # ─────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────

    def save(self, path: str) -> None:
        """Serialize the fitted normalizer to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {
            "scaler_type": self.scaler_type,
            "categorical_features": self.categorical_features,
            "numeric_features": self.numeric_features,
            "label_encoders": self._label_encoders,
            "imputer_numeric": self._imputer_numeric,
            "scaler": self._scaler,
            "is_fitted": self._is_fitted,
            "feature_names_out": self._feature_names_out,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"Normalizer saved → {path}")

    @classmethod
    def load(cls, path: str) -> "FeatureNormalizer":
        """Load a fitted normalizer from disk."""
        if not Path(path).exists():
            raise FileNotFoundError(f"Normalizer file not found: {path}")

        with open(path, "rb") as f:
            state = pickle.load(f)

        normalizer = cls(scaler_type=state["scaler_type"])
        normalizer.categorical_features = state["categorical_features"]
        normalizer.numeric_features = state["numeric_features"]
        normalizer._label_encoders = state["label_encoders"]
        normalizer._imputer_numeric = state["imputer_numeric"]
        normalizer._scaler = state["scaler"]
        normalizer._is_fitted = state["is_fitted"]
        normalizer._feature_names_out = state["feature_names_out"]

        logger.info(f"Normalizer loaded ← {path} | fitted={normalizer._is_fitted}")
        return normalizer

    @property
    def feature_names(self) -> List[str]:
        return self._feature_names_out

    @property
    def n_features(self) -> int:
        return len(self._feature_names_out)

    def get_label_encoder(self, col: str) -> Optional[LabelEncoder]:
        return self._label_encoders.get(col)

    def __repr__(self) -> str:
        return (
            f"FeatureNormalizer("
            f"scaler={self.scaler_type}, "
            f"fitted={self._is_fitted}, "
            f"n_features={self.n_features})"
        )


# ═══════════════════════════════════════════════════════════════
# Class Imbalance Handler
# ═══════════════════════════════════════════════════════════════

class ImbalanceHandler:
    """
    Handles severe class imbalance in IDS datasets.
    U2R and R2L classes are severely underrepresented in NSL-KDD.

    Strategies:
      - SMOTE: Synthetic Minority Oversampling
      - RandomOverSampler: Simple duplication
      - class_weight: Pass weights to sklearn models
    """

    def __init__(self, strategy: str = "smote", random_state: int = 42):
        self.strategy = strategy
        self.random_state = random_state

    def fit_resample(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resample the dataset to address class imbalance.

        Args:
            X: Feature matrix (already scaled)
            y: Label array

        Returns:
            Resampled (X, y)
        """
        unique, counts = np.unique(y, return_counts=True)
        logger.info(f"Before resampling: {dict(zip(unique, counts))}")

        try:
            if self.strategy == "smote":
                from imblearn.over_sampling import SMOTE
                sampler = SMOTE(
                    random_state=self.random_state,
                    k_neighbors=min(5, min(counts) - 1),
                )
            elif self.strategy == "oversample":
                from imblearn.over_sampling import RandomOverSampler
                sampler = RandomOverSampler(random_state=self.random_state)
            elif self.strategy == "undersample":
                from imblearn.under_sampling import RandomUnderSampler
                sampler = RandomUnderSampler(random_state=self.random_state)
            else:
                logger.warning(f"Unknown strategy '{self.strategy}', skipping")
                return X, y

            X_res, y_res = sampler.fit_resample(X, y)
            unique2, counts2 = np.unique(y_res, return_counts=True)
            logger.info(f"After resampling:  {dict(zip(unique2, counts2))}")
            return X_res, y_res

        except ImportError:
            logger.warning(
                "imbalanced-learn not installed. "
                "Skipping resampling. "
                "Run: pip install imbalanced-learn"
            )
            return X, y
        except Exception as e:
            logger.warning(f"Resampling failed: {e}. Returning original data.")
            return X, y

    @staticmethod
    def compute_class_weights(y: np.ndarray) -> Dict[int, float]:
        """
        Compute balanced class weights for sklearn models.
        Use with: RandomForestClassifier(class_weight=weights)
        """
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y)
        weights = compute_class_weight("balanced", classes=classes, y=y)
        return dict(zip(classes.astype(int), weights))

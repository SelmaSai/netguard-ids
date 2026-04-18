"""
NetGuard IDS — Dataset Loader
Unified interface for loading NSL-KDD, CICIDS2017, and UNSW-NB15 datasets.
Each loader returns a standardized (X, y) tuple ready for the preprocessing pipeline.
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Optional, List

# Project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.logger import get_logger
from src.utils.config import (
    NSL_KDD_COLUMNS,
    NSL_KDD_CATEGORICAL,
    NSL_KDD_ATTACK_MAP,
    ATTACK_CLASSES,
)

logger = get_logger(__name__)

# ─────────────────────────────────────────────
# Label encodings — unified across datasets
# ─────────────────────────────────────────────
UNIFIED_LABEL_MAP = {
    "NORMAL":     0,
    "DoS":        1,
    "Probe":      2,
    "R2L":        3,
    "U2R":        4,
    "BruteForce": 5,
    "Malware":    6,
}

LABEL_NAMES = {v: k for k, v in UNIFIED_LABEL_MAP.items()}


# ═══════════════════════════════════════════════════════════════
# NSL-KDD Loader
# ═══════════════════════════════════════════════════════════════

class NSLKDDLoader:
    """
    Loads NSL-KDD dataset (.txt format, no header).
    Reference: Tavallaee et al. (2009) — A Detailed Analysis of the KDD CUP 99 Data Set
    
    Download: https://www.unb.ca/cic/datasets/nsl.html
    Files:    KDDTrain+.txt, KDDTest+.txt
    Format:   41 features + label + difficulty (43 columns, no header)
    """

    # 41 features + label + difficulty
    COLUMNS = NSL_KDD_COLUMNS

    # Categorical feature names
    CATEGORICAL = NSL_KDD_CATEGORICAL

    # All possible values (needed for consistent one-hot encoding)
    PROTOCOL_TYPES = ["tcp", "udp", "icmp"]
    SERVICES = [
        "aol", "auth", "bgp", "courier", "csnet_ns", "ctf", "daytime",
        "discard", "domain", "domain_u", "echo", "eco_i", "ecr_i", "efs",
        "exec", "finger", "ftp", "ftp_data", "gopher", "harvest", "hostnames",
        "http", "http_2784", "http_443", "http_8001", "imap4", "IRC", "iso_tsap",
        "klogin", "kshell", "ldap", "link", "login", "mtp", "name", "netbios_dgm",
        "netbios_ns", "netbios_ssn", "netstat", "nnsp", "nntp", "ntp_u", "other",
        "pm_dump", "pop_2", "pop_3", "printer", "private", "red_i", "remote_job",
        "rje", "shell", "smtp", "sql_net", "ssh", "sunrpc", "supdup", "systat",
        "telnet", "tftp_u", "tim_i", "time", "urh_i", "urp_i", "uucp",
        "uucp_path", "vmnet", "whois", "X11", "Z39_50",
    ]
    FLAGS = ["OTH", "REJ", "RSTO", "RSTOS0", "RSTR", "S0", "S1", "S2", "S3",
             "SF", "SH"]

    def __init__(self, train_path: str, test_path: str):
        self.train_path = train_path
        self.test_path = test_path

    def _load_file(self, path: str) -> pd.DataFrame:
        """Load a single NSL-KDD file."""
        logger.info(f"Loading NSL-KDD: {path}")

        if not Path(path).exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        df = pd.read_csv(
            path,
            names=self.COLUMNS,
            header=None,
            low_memory=False,
        )

        logger.info(f"  Loaded {len(df):,} records, {df.shape[1]} columns")
        return df

    def _encode_labels(self, df: pd.DataFrame) -> pd.Series:
        """Map raw attack names to unified integer labels."""
        attack_map = NSL_KDD_ATTACK_MAP

        def map_label(raw: str) -> int:
            raw = raw.strip().lower()
            unified = attack_map.get(raw, "U2R")  # unknown → U2R category
            return UNIFIED_LABEL_MAP.get(unified, 0)

        return df["label"].apply(map_label)

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract and clean 41-feature matrix."""
        # Drop label columns
        feature_cols = [c for c in self.COLUMNS if c not in ("label", "difficulty")]
        X = df[feature_cols].copy()

        # Ensure numeric types for numeric columns
        numeric_cols = [c for c in feature_cols if c not in self.CATEGORICAL]
        for col in numeric_cols:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

        return X

    def load(self) -> Dict[str, Tuple[pd.DataFrame, np.ndarray]]:
        """Load both train and test splits."""
        train_df = self._load_file(self.train_path)
        test_df = self._load_file(self.test_path)

        X_train = self._prepare_features(train_df)
        y_train = self._encode_labels(train_df).values

        X_test = self._prepare_features(test_df)
        y_test = self._encode_labels(test_df).values

        # Log class distribution
        for split, y in [("train", y_train), ("test", y_test)]:
            unique, counts = np.unique(y, return_counts=True)
            dist = {LABEL_NAMES[int(u)]: int(c) for u, c in zip(unique, counts)}
            logger.info(f"  {split} label distribution: {dist}")

        return {
            "train": (X_train, y_train),
            "test": (X_test, y_test),
        }

    def load_train(self) -> Tuple[pd.DataFrame, np.ndarray]:
        splits = self.load()
        return splits["train"]

    def load_test(self) -> Tuple[pd.DataFrame, np.ndarray]:
        splits = self.load()
        return splits["test"]


# ═══════════════════════════════════════════════════════════════
# CICIDS2017 Loader
# ═══════════════════════════════════════════════════════════════

class CICIDS2017Loader:
    """
    Loads CICIDS2017 dataset (CSV files, 80 CICFlowMeter features).
    Reference: Sharafaldin et al. (2018) — Toward Generating a New IDS Dataset
    
    Download: https://www.unb.ca/cic/datasets/ids-2017.html
    Format:   80 features + Label column, separate CSV per day
    """

    # Map CICIDS2017 raw labels to unified categories
    LABEL_MAP = {
        "BENIGN":                    "NORMAL",
        "DoS Hulk":                  "DoS",
        "DoS GoldenEye":             "DoS",
        "DoS slowloris":             "DoS",
        "DoS Slowhttptest":          "DoS",
        "Heartbleed":                "DoS",
        "DDoS":                      "DoS",
        "PortScan":                  "Probe",
        "FTP-Patator":               "BruteForce",
        "SSH-Patator":               "BruteForce",
        "Web Attack \x96 Brute Force": "BruteForce",
        "Web Attack – Brute Force":  "BruteForce",
        "Web Attack \x96 XSS":       "R2L",
        "Web Attack – XSS":          "R2L",
        "Web Attack \x96 Sql Injection": "R2L",
        "Web Attack – Sql Injection": "R2L",
        "Infiltration":              "Malware",
        "Bot":                       "Malware",
    }

    # Columns to drop (non-informative or leakage risk)
    DROP_COLS = [
        "Flow ID", "Source IP", "Destination IP",
        "Timestamp", "Source Port", "Destination Port",
    ]

    def __init__(self, data_dir: str):
        self.data_dir = data_dir

    def _load_directory(self) -> pd.DataFrame:
        """Load all CSV files from the data directory."""
        pattern = os.path.join(self.data_dir, "*.csv")
        csv_files = sorted(glob.glob(pattern))

        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in: {self.data_dir}\n"
                "Download from: https://www.unb.ca/cic/datasets/ids-2017.html"
            )

        dfs = []
        for f in csv_files:
            logger.info(f"  Loading {Path(f).name}...")
            try:
                df = pd.read_csv(f, low_memory=False)
                # Strip whitespace from column names (common issue in CICIDS)
                df.columns = df.columns.str.strip()
                dfs.append(df)
                logger.info(f"    → {len(df):,} records")
            except Exception as e:
                logger.warning(f"    ✗ Failed to load {f}: {e}")

        combined = pd.concat(dfs, ignore_index=True)
        logger.info(f"Total: {len(combined):,} records from {len(dfs)} files")
        return combined

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean CICIDS2017 dataframe."""
        # Drop non-feature columns
        cols_to_drop = [c for c in self.DROP_COLS if c in df.columns]
        df = df.drop(columns=cols_to_drop)

        # Replace inf values
        df = df.replace([np.inf, -np.inf], np.nan)

        # Handle NaN
        df = df.fillna(0)

        # Ensure numeric (all CICIDS features should be numeric)
        for col in df.columns:
            if col != "Label":
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        return df

    def _encode_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Map raw CICIDS labels to unified integer labels."""
        def map_label(raw: str) -> int:
            raw = str(raw).strip()
            unified = self.LABEL_MAP.get(raw, "R2L")
            return UNIFIED_LABEL_MAP.get(unified, 0)

        return df["Label"].apply(map_label).values

    def load(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Dict[str, Tuple[pd.DataFrame, np.ndarray]]:
        """Load and split CICIDS2017 data."""
        from sklearn.model_selection import train_test_split

        df = self._load_directory()
        df = self._clean(df)

        y = self._encode_labels(df)
        X = df.drop(columns=["Label"])

        # Stratified split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )

        logger.info(f"Split: {len(X_train):,} train, {len(X_test):,} test")

        # Log class distribution
        for split_name, y_arr in [("train", y_train), ("test", y_test)]:
            unique, counts = np.unique(y_arr, return_counts=True)
            dist = {LABEL_NAMES.get(int(u), str(u)): int(c)
                    for u, c in zip(unique, counts)}
            logger.info(f"  {split_name} distribution: {dist}")

        return {
            "train": (X_train.reset_index(drop=True), y_train),
            "test": (X_test.reset_index(drop=True), y_test),
        }


# ═══════════════════════════════════════════════════════════════
# UNSW-NB15 Loader
# ═══════════════════════════════════════════════════════════════

class UNSWNB15Loader:
    """
    Loads UNSW-NB15 dataset (49 features, modern attacks).
    Reference: Moustafa & Slay (2015) — UNSW-NB15 Comprehensive Dataset
    
    Download: https://research.unsw.edu.au/projects/unsw-nb15-dataset
    Files:    UNSW_NB15_training-set.csv, UNSW_NB15_testing-set.csv
    Format:   49 features + label + attack_cat
    """

    LABEL_MAP = {
        "Normal":          "NORMAL",
        "Fuzzers":         "Probe",
        "Analysis":        "Probe",
        "Backdoors":       "Malware",
        "DoS":             "DoS",
        "Exploits":        "R2L",
        "Generic":         "DoS",
        "Reconnaissance":  "Probe",
        "Shellcode":       "U2R",
        "Worms":           "Malware",
    }

    # Non-feature columns
    DROP_COLS = ["id", "attack_cat", "label"]

    # Categorical features in UNSW-NB15
    CATEGORICAL = ["proto", "service", "state"]

    def __init__(self, train_path: str, test_path: str):
        self.train_path = train_path
        self.test_path = test_path

    def _load_file(self, path: str) -> pd.DataFrame:
        logger.info(f"Loading UNSW-NB15: {path}")
        if not Path(path).exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip().str.lower()
        logger.info(f"  Loaded {len(df):,} records")
        return df

    def _encode_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Use attack_cat column for multi-class labels."""
        if "attack_cat" in df.columns:
            def map_label(raw) -> int:
                raw = str(raw).strip()
                if raw in ("", "nan", "None", "0"):
                    return UNIFIED_LABEL_MAP["NORMAL"]
                unified = self.LABEL_MAP.get(raw, "R2L")
                return UNIFIED_LABEL_MAP.get(unified, 0)
            return df["attack_cat"].apply(map_label).values
        else:
            # Fall back to binary label (0=normal, 1=attack)
            return df["label"].apply(
                lambda x: 0 if int(x) == 0 else 1
            ).values

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract feature matrix from UNSW-NB15."""
        drop = [c for c in self.DROP_COLS if c in df.columns]
        X = df.drop(columns=drop).copy()

        # Encode categoricals to numeric (label encoding for now)
        for col in self.CATEGORICAL:
            if col in X.columns:
                X[col] = X[col].astype("category").cat.codes

        # Numeric cleanup
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

        X = X.replace([np.inf, -np.inf], 0)
        return X

    def load(self) -> Dict[str, Tuple[pd.DataFrame, np.ndarray]]:
        train_df = self._load_file(self.train_path)
        test_df = self._load_file(self.test_path)

        X_train = self._prepare_features(train_df)
        y_train = self._encode_labels(train_df)

        X_test = self._prepare_features(test_df)
        y_test = self._encode_labels(test_df)

        for split, y in [("train", y_train), ("test", y_test)]:
            unique, counts = np.unique(y, return_counts=True)
            dist = {LABEL_NAMES.get(int(u), str(u)): int(c)
                    for u, c in zip(unique, counts)}
            logger.info(f"  {split} distribution: {dist}")

        return {
            "train": (X_train, y_train),
            "test": (X_test, y_test),
        }


# ═══════════════════════════════════════════════════════════════
# Unified Factory
# ═══════════════════════════════════════════════════════════════

def load_dataset(
    dataset: str,
    config=None,
) -> Dict[str, Tuple[pd.DataFrame, np.ndarray]]:
    """
    Factory function — load any supported dataset by name.

    Args:
        dataset: One of 'nsl-kdd', 'cicids2017', 'unsw-nb15'
        config:  AppConfig instance (uses defaults if None)

    Returns:
        dict with keys 'train' and 'test', each a (X, y) tuple
    """
    if config is None:
        from src.utils.config import load_config
        config = load_config()

    ds = config.datasets

    if dataset == "nsl-kdd":
        loader = NSLKDDLoader(
            train_path=ds.nsl_kdd_train,
            test_path=ds.nsl_kdd_test,
        )
        return loader.load()

    elif dataset == "cicids2017":
        loader = CICIDS2017Loader(data_dir=ds.cicids2017_dir)
        return loader.load()

    elif dataset == "unsw-nb15":
        loader = UNSWNB15Loader(
            train_path=ds.unsw_nb15_train,
            test_path=ds.unsw_nb15_test,
        )
        return loader.load()

    else:
        raise ValueError(
            f"Unknown dataset: '{dataset}'. "
            f"Supported: nsl-kdd, cicids2017, unsw-nb15"
        )


def get_dataset_info(dataset: str) -> Dict:
    """Return metadata about a dataset."""
    info = {
        "nsl-kdd": {
            "name": "NSL-KDD",
            "year": 2009,
            "n_features": 41,
            "n_classes": 5,
            "classes": ["NORMAL", "DoS", "Probe", "R2L", "U2R"],
            "train_size": 125973,
            "test_size": 22544,
            "reference": "Tavallaee et al. (2009)",
        },
        "cicids2017": {
            "name": "CICIDS2017",
            "year": 2018,
            "n_features": 78,
            "n_classes": 7,
            "classes": ["BENIGN", "DoS", "Probe", "BruteForce", "R2L", "Malware"],
            "train_size": "~2.2M",
            "test_size": "~560K",
            "reference": "Sharafaldin et al. (2018)",
        },
        "unsw-nb15": {
            "name": "UNSW-NB15",
            "year": 2015,
            "n_features": 49,
            "n_classes": 10,
            "classes": ["Normal", "Fuzzers", "Analysis", "Backdoors",
                        "DoS", "Exploits", "Generic", "Reconnaissance",
                        "Shellcode", "Worms"],
            "train_size": 175341,
            "test_size": 82332,
            "reference": "Moustafa & Slay (2015)",
        },
    }
    return info.get(dataset, {})


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and inspect IDS datasets")
    parser.add_argument("--dataset", required=True,
                        choices=["nsl-kdd", "cicids2017", "unsw-nb15"])
    parser.add_argument("--info", action="store_true")
    args = parser.parse_args()

    from src.utils.logger import setup_logger
    setup_logger()

    if args.info:
        import json
        info = get_dataset_info(args.dataset)
        print(json.dumps(info, indent=2))
    else:
        splits = load_dataset(args.dataset)
        X_train, y_train = splits["train"]
        X_test, y_test = splits["test"]
        print(f"\n✅ Dataset loaded: {args.dataset}")
        print(f"   Train: X={X_train.shape}, y={y_train.shape}")
        print(f"   Test:  X={X_test.shape},  y={y_test.shape}")
        print(f"   Features: {list(X_train.columns[:5])} ...")

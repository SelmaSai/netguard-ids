"""
NetGuard IDS — Configuration Loader
Loads config from YAML file + environment variable overrides.
"""

import os
from pathlib import Path
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# ─────────────────────────────────────────────
# Sub-config models
# ─────────────────────────────────────────────

class DatabaseConfig(BaseModel):
    host: str = "localhost"
    port: int = 5432
    name: str = "netguard"
    user: str = "netguard"
    password: str = "netguard"
    pool_size: int = 10
    echo: bool = False

    @property
    def url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.name}"
        )

    @property
    def sync_url(self) -> str:
        return (
            f"postgresql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.name}"
        )


class RedisConfig(BaseModel):
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: Optional[str] = None

    @property
    def url(self) -> str:
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    cors_origins: List[str] = ["http://localhost:8501"]


class CaptureConfig(BaseModel):
    interface: str = "eth0"
    bpf_filter: str = "tcp or udp"
    buffer_size: int = 10000
    batch_size: int = 32
    timeout: int = 30


class RandomForestConfig(BaseModel):
    n_estimators: int = 100
    max_depth: int = 20
    min_samples_split: int = 2
    n_jobs: int = -1


class XGBoostConfig(BaseModel):
    n_estimators: int = 200
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8


class MLPConfig(BaseModel):
    hidden_dims: List[int] = [256, 128, 64]
    dropout: float = 0.3
    learning_rate: float = 0.001
    epochs: int = 50
    batch_size: int = 256


class LSTMConfig(BaseModel):
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    sequence_length: int = 10
    learning_rate: float = 0.001
    epochs: int = 30


class ModelsConfig(BaseModel):
    active: str = "ensemble"
    model_dir: str = "models/"
    random_forest: RandomForestConfig = RandomForestConfig()
    xgboost: XGBoostConfig = XGBoostConfig()
    mlp: MLPConfig = MLPConfig()
    lstm: LSTMConfig = LSTMConfig()


class FeaturesConfig(BaseModel):
    dataset: str = "nsl-kdd"
    scaler: str = "standard"
    n_features: int = 41
    feature_selection: bool = False
    n_selected: int = 20


class AlertThresholds(BaseModel):
    critical: float = 0.95
    high: float = 0.85
    medium: float = 0.70


class EmailConfig(BaseModel):
    enabled: bool = False
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    from_address: str = ""
    to: List[str] = []
    username: str = ""
    password: str = ""


class WebhookConfig(BaseModel):
    enabled: bool = False
    url: str = ""


class AlertsConfig(BaseModel):
    thresholds: AlertThresholds = AlertThresholds()
    cooldown_seconds: int = 60
    max_alerts_per_minute: int = 100
    email: EmailConfig = EmailConfig()
    webhook: WebhookConfig = WebhookConfig()


class LoggingConfig(BaseModel):
    dir: str = "logs/"
    max_size: str = "100MB"
    retention: str = "30 days"
    structured: bool = True


class DatasetPathsConfig(BaseModel):
    nsl_kdd_train: str = "data/raw/KDDTrain+.txt"
    nsl_kdd_test: str = "data/raw/KDDTest+.txt"
    cicids2017_dir: str = "data/raw/cicids2017/"
    unsw_nb15_train: str = "data/raw/UNSW_NB15_training-set.csv"
    unsw_nb15_test: str = "data/raw/UNSW_NB15_testing-set.csv"


# ─────────────────────────────────────────────
# Root config
# ─────────────────────────────────────────────

class AppConfig(BaseModel):
    name: str = "NetGuard IDS"
    version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"

    database: DatabaseConfig = DatabaseConfig()
    redis: RedisConfig = RedisConfig()
    api: APIConfig = APIConfig()
    capture: CaptureConfig = CaptureConfig()
    models: ModelsConfig = ModelsConfig()
    features: FeaturesConfig = FeaturesConfig()
    alerts: AlertsConfig = AlertsConfig()
    logging: LoggingConfig = LoggingConfig()
    datasets: DatasetPathsConfig = DatasetPathsConfig()


# ─────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────

_config: Optional[AppConfig] = None


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """
    Load configuration from YAML file.
    Environment variables override YAML values.
    Priority: ENV > YAML > defaults
    """
    global _config

    if _config is not None:
        return _config

    # Locate config file
    if config_path is None:
        config_path = os.getenv("NETGUARD_CONFIG", "configs/config.yaml")

    config_file = Path(config_path)

    raw: dict = {}
    if config_file.exists():
        with open(config_file, "r") as f:
            raw = yaml.safe_load(f) or {}
    else:
        # Fall back to example config
        example = Path("configs/config.example.yaml")
        if example.exists():
            with open(example, "r") as f:
                raw = yaml.safe_load(f) or {}

    # Flatten dataset paths
    if "datasets" in raw:
        ds = raw["datasets"]
        raw["datasets"] = {
            "nsl_kdd_train": ds.get("nsl_kdd", {}).get("train", "data/raw/KDDTrain+.txt"),
            "nsl_kdd_test": ds.get("nsl_kdd", {}).get("test", "data/raw/KDDTest+.txt"),
            "cicids2017_dir": ds.get("cicids2017", {}).get("dir", "data/raw/cicids2017/"),
            "unsw_nb15_train": ds.get("unsw_nb15", {}).get("train", "data/raw/UNSW_NB15_training-set.csv"),
            "unsw_nb15_test": ds.get("unsw_nb15", {}).get("test", "data/raw/UNSW_NB15_testing-set.csv"),
        }

    # Environment variable overrides
    env_overrides = {
        "database": {
            "host": os.getenv("DB_HOST"),
            "port": os.getenv("DB_PORT"),
            "name": os.getenv("DB_NAME"),
            "user": os.getenv("DB_USER"),
            "password": os.getenv("DB_PASSWORD"),
        },
        "redis": {
            "host": os.getenv("REDIS_HOST"),
            "port": os.getenv("REDIS_PORT"),
            "password": os.getenv("REDIS_PASSWORD"),
        },
        "capture": {
            "interface": os.getenv("CAPTURE_INTERFACE"),
        },
        "app": {
            "debug": os.getenv("DEBUG"),
            "log_level": os.getenv("LOG_LEVEL"),
        },
    }

    # Apply non-None overrides
    for section, values in env_overrides.items():
        if section not in raw:
            raw[section] = {}
        for key, val in values.items():
            if val is not None:
                raw[section][key] = val

    _config = AppConfig(**raw)
    return _config


def get_config() -> AppConfig:
    """Get cached config (loads if needed)."""
    return load_config()


# ─────────────────────────────────────────────
# Attack label constants
# ─────────────────────────────────────────────

ATTACK_CLASSES = {
    0: "NORMAL",
    1: "DoS",
    2: "Probe",
    3: "R2L",
    4: "U2R",
    5: "BruteForce",
    6: "Malware",
}

ATTACK_SEVERITY = {
    "NORMAL": "info",
    "DoS": "critical",
    "Probe": "medium",
    "R2L": "high",
    "U2R": "critical",
    "BruteForce": "high",
    "Malware": "critical",
}

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]

NSL_KDD_CATEGORICAL = ["protocol_type", "service", "flag"]

NSL_KDD_ATTACK_MAP = {
    "normal": "NORMAL",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "mailbomb": "DoS",
    "processtable": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}

# Inverse mapping: int → attack name
LABEL_NAMES = {v: k for k, v in {
    "NORMAL":     0,
    "DoS":        1,
    "Probe":      2,
    "R2L":        3,
    "U2R":        4,
    "BruteForce": 5,
    "Malware":    6,
}.items()}

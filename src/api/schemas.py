"""
NetGuard IDS — API Schemas
Pydantic v2 models for all request/response bodies.
Provides validation, serialization, and OpenAPI documentation.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


# ═══════════════════════════════════════════════════════════════
# Detection Schemas
# ═══════════════════════════════════════════════════════════════

class DetectionRequest(BaseModel):
    """Single connection feature vector for classification."""

    # Basic features (required)
    protocol_type: str = Field(
        default="tcp",
        description="Network protocol: tcp, udp, icmp",
        examples=["tcp"],
    )
    service: str = Field(
        default="http",
        description="Network service on destination",
        examples=["http"],
    )
    flag: str = Field(
        default="SF",
        description="TCP connection flag (SF, S0, REJ, OTH…)",
        examples=["SF"],
    )

    # Traffic bytes
    src_bytes: int = Field(default=0, ge=0, description="Bytes from source to destination")
    dst_bytes: int = Field(default=0, ge=0, description="Bytes from destination to source")
    duration:  float = Field(default=0.0, ge=0.0, description="Connection duration in seconds")

    # Optional metadata (not features — used for alert context)
    src_ip:   Optional[str] = Field(default=None, description="Source IP address")
    dst_ip:   Optional[str] = Field(default=None, description="Destination IP address")
    src_port: Optional[int] = Field(default=None, ge=0, le=65535)
    dst_port: Optional[int] = Field(default=None, ge=0, le=65535)

    # All other NSL-KDD features (optional, default 0)
    land:               int   = Field(default=0, ge=0, le=1)
    wrong_fragment:     int   = Field(default=0, ge=0)
    urgent:             int   = Field(default=0, ge=0)
    hot:                int   = Field(default=0, ge=0)
    num_failed_logins:  int   = Field(default=0, ge=0)
    logged_in:          int   = Field(default=0, ge=0, le=1)
    num_compromised:    int   = Field(default=0, ge=0)
    root_shell:         int   = Field(default=0, ge=0, le=1)
    su_attempted:       int   = Field(default=0, ge=0, le=1)
    num_root:           int   = Field(default=0, ge=0)
    num_file_creations: int   = Field(default=0, ge=0)
    num_shells:         int   = Field(default=0, ge=0)
    num_access_files:   int   = Field(default=0, ge=0)
    num_outbound_cmds:  int   = Field(default=0, ge=0)
    is_host_login:      int   = Field(default=0, ge=0, le=1)
    is_guest_login:     int   = Field(default=0, ge=0, le=1)
    count:              int   = Field(default=0, ge=0)
    srv_count:          int   = Field(default=0, ge=0)
    serror_rate:        float = Field(default=0.0, ge=0.0, le=1.0)
    srv_serror_rate:    float = Field(default=0.0, ge=0.0, le=1.0)
    rerror_rate:        float = Field(default=0.0, ge=0.0, le=1.0)
    srv_rerror_rate:    float = Field(default=0.0, ge=0.0, le=1.0)
    same_srv_rate:      float = Field(default=0.0, ge=0.0, le=1.0)
    diff_srv_rate:      float = Field(default=0.0, ge=0.0, le=1.0)
    srv_diff_host_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    dst_host_count:               int   = Field(default=0, ge=0)
    dst_host_srv_count:           int   = Field(default=0, ge=0)
    dst_host_same_srv_rate:       float = Field(default=0.0, ge=0.0, le=1.0)
    dst_host_diff_srv_rate:       float = Field(default=0.0, ge=0.0, le=1.0)
    dst_host_same_src_port_rate:  float = Field(default=0.0, ge=0.0, le=1.0)
    dst_host_srv_diff_host_rate:  float = Field(default=0.0, ge=0.0, le=1.0)
    dst_host_serror_rate:         float = Field(default=0.0, ge=0.0, le=1.0)
    dst_host_srv_serror_rate:     float = Field(default=0.0, ge=0.0, le=1.0)
    dst_host_rerror_rate:         float = Field(default=0.0, ge=0.0, le=1.0)
    dst_host_srv_rerror_rate:     float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("protocol_type")
    @classmethod
    def validate_protocol(cls, v: str) -> str:
        allowed = {"tcp", "udp", "icmp"}
        v = v.lower().strip()
        if v not in allowed:
            raise ValueError(f"protocol_type must be one of {allowed}")
        return v

    def to_feature_series(self):
        """Convert to pandas Series for the detection engine."""
        import pandas as pd
        data = self.model_dump(
            exclude={"src_ip", "dst_ip", "src_port", "dst_port"}
        )
        return pd.Series(data)

    def to_metadata(self) -> Dict:
        return {
            "src_ip":   self.src_ip or "",
            "dst_ip":   self.dst_ip or "",
            "src_port": self.src_port or 0,
            "dst_port": self.dst_port or 0,
        }


class BatchDetectionRequest(BaseModel):
    """Batch of connections for bulk classification."""

    connections: List[DetectionRequest] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of connection feature vectors (max 1000)",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "connections": [
                    {"protocol_type": "tcp", "service": "http",
                     "flag": "SF", "src_bytes": 500, "dst_bytes": 1200},
                    {"protocol_type": "udp", "service": "dns",
                     "flag": "SF", "src_bytes": 50, "dst_bytes": 120},
                ]
            }
        }


class RawDetectionRequest(BaseModel):
    """Pre-extracted feature dict (advanced use — skips validation)."""
    features: Dict[str, Any] = Field(
        ..., description="Raw feature dict matching the trained model's feature names"
    )
    metadata: Optional[Dict[str, Any]] = Field(default=None)


class DetectionResponse(BaseModel):
    """Classification result for a single connection."""

    predicted_class:  int   = Field(description="Integer class index (0=Normal, 1=DoS…)")
    predicted_label:  str   = Field(description="Human-readable attack label")
    confidence:       float = Field(description="Classification confidence [0, 1]")
    is_attack:        bool  = Field(description="True if classified as any attack type")
    severity:         str   = Field(description="Alert severity: critical/high/medium/low")
    scores:           Dict[str, float] = Field(description="Per-class probability scores")
    model_used:       str   = Field(description="Model that produced this prediction")
    timestamp:        float = Field(description="Unix timestamp of detection")
    src_ip:           Optional[str] = None
    dst_ip:           Optional[str] = None
    protocol:         Optional[str] = None
    inference_ms:     Optional[float] = Field(default=None, description="Inference latency")
    model_votes:      Optional[Dict[str, Any]] = Field(
        default=None, description="Per-model vote breakdown (ensemble only)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "predicted_class": 1,
                "predicted_label": "DoS",
                "confidence": 0.9731,
                "is_attack": True,
                "severity": "critical",
                "scores": {"NORMAL": 0.0201, "DoS": 0.9731, "Probe": 0.0068},
                "model_used": "ensemble",
                "timestamp": 1700000000.0,
                "src_ip": "10.0.0.5",
                "dst_ip": "192.168.1.100",
                "protocol": "tcp",
            }
        }


class BatchDetectionResponse(BaseModel):
    """Results for a batch classification request."""
    results:         List[DetectionResponse]
    total:           int
    attack_count:    int
    normal_count:    int
    batch_ms:        float = Field(description="Total batch inference time in ms")
    per_sample_ms:   float = Field(description="Average per-sample inference time in ms")


class IngestDetectionRequest(BaseModel):
    """Payload posted by the live capture agent to record a detection."""
    attack_type:     str
    predicted_class: int
    confidence:      float
    is_attack:       bool
    src_ip:          Optional[str] = None
    dst_ip:          Optional[str] = None
    protocol:        Optional[str] = None
    packet_size:     Optional[int] = None
    timestamp:       Optional[float] = None
    scores:          Optional[Dict[str, float]] = None


# ═══════════════════════════════════════════════════════════════
# Alert Schemas
# ═══════════════════════════════════════════════════════════════

class AlertResponse(BaseModel):
    """Single alert record."""
    alert_id:       str
    timestamp:      float
    attack_type:    str
    confidence:     float
    severity:       str
    is_attack:      bool
    src_ip:         Optional[str] = None
    dst_ip:         Optional[str] = None
    src_port:       Optional[int] = None
    dst_port:       Optional[int] = None
    protocol:       Optional[str] = None
    src_bytes:      Optional[int] = None
    dst_bytes:      Optional[int] = None
    model_used:     Optional[str] = None
    scores:         Optional[Dict[str, float]] = None
    acknowledged:   bool = False
    notes:          Optional[str] = None

    @classmethod
    def from_alert(cls, alert) -> "AlertResponse":
        """Build from an Alert domain object."""
        return cls(
            alert_id=alert.alert_id,
            timestamp=alert.timestamp,
            attack_type=alert.attack_type,
            confidence=alert.confidence,
            severity=alert.severity,
            is_attack=alert.is_attack,
            src_ip=alert.src_ip or None,
            dst_ip=alert.dst_ip or None,
            src_port=alert.src_port or None,
            dst_port=alert.dst_port or None,
            protocol=alert.protocol or None,
            src_bytes=alert.src_bytes or None,
            dst_bytes=alert.dst_bytes or None,
            model_used=alert.model_used,
            scores=alert.scores,
            acknowledged=alert.acknowledged,
        )


class AlertListResponse(BaseModel):
    """Paginated list of alerts."""
    items:     List[AlertResponse]
    total:     int
    page:      int
    page_size: int
    pages:     int


class AlertStatsResponse(BaseModel):
    """Aggregate alert statistics."""
    total_alerts:    int
    unacknowledged:  int
    by_attack_type:  Dict[str, int]
    by_severity:     Dict[str, int]
    last_alert_ts:   Optional[float] = None


class AcknowledgeRequest(BaseModel):
    """Request to acknowledge one or more alerts."""
    alert_ids: List[str] = Field(..., min_length=1, max_length=100)
    notes:     Optional[str] = Field(default=None, max_length=500)


# ═══════════════════════════════════════════════════════════════
# Model Schemas
# ═══════════════════════════════════════════════════════════════

class ModelInfo(BaseModel):
    """Information about a single trained model."""
    name:          str
    algorithm:     str
    dataset:       str
    is_active:     bool
    accuracy:      Optional[float] = None
    f1_score:      Optional[float] = None
    n_features:    Optional[int]   = None
    training_date: Optional[str]   = None
    model_path:    Optional[str]   = None


class ModelListResponse(BaseModel):
    models:        List[ModelInfo]
    active_model:  str


class RetrainRequest(BaseModel):
    """Trigger model retraining."""
    dataset:    str = Field(default="nsl-kdd",
                            pattern="^(nsl-kdd|cicids2017|unsw-nb15)$")
    models:     List[str] = Field(
        default=["random_forest", "xgboost"],
        description="Models to retrain",
    )
    scaler:     str = Field(default="standard",
                            pattern="^(standard|minmax|robust)$")
    resample:   bool = Field(default=False,
                             description="Apply SMOTE resampling")


class RetrainResponse(BaseModel):
    task_id:    str
    status:     str
    message:    str
    dataset:    str
    models:     List[str]


# ═══════════════════════════════════════════════════════════════
# Metrics Schemas
# ═══════════════════════════════════════════════════════════════

class EngineMetricsResponse(BaseModel):
    """Real-time detection engine performance metrics."""
    is_loaded:           bool
    model_name:          str
    dataset:             str
    n_features:          int
    uptime_sec:          float
    total_classified:    int
    total_attacks:       int
    attack_rate_pct:     float
    throughput_per_sec:  float
    avg_latency_ms:      float
    p95_latency_ms:      float
    class_distribution:  Dict[str, int]


class CaptureMetricsResponse(BaseModel):
    """Live capture agent statistics."""
    interface:        Optional[str]   = None
    bpf_filter:       Optional[str]   = None
    is_running:       bool            = False
    captured:         int             = 0
    buffered:         int             = 0
    dropped:          int             = 0
    packets_per_sec:  float           = 0.0
    drop_rate_pct:    float           = 0.0
    buffer_fill_pct:  float           = 0.0


class AlertManagerMetricsResponse(BaseModel):
    """Alert manager statistics."""
    evaluated:              int
    triggered:              int
    suppressed_dedup:       int
    suppressed_rate:        int
    suppressed_threshold:   int
    dispatched:             int
    dispatch_errors:        int
    current_rate_per_min:   int
    history_size:           int
    registered_notifiers:   List[str]


class SystemMetricsResponse(BaseModel):
    """Combined system health snapshot."""
    engine:   EngineMetricsResponse
    capture:  CaptureMetricsResponse
    alerts:   AlertManagerMetricsResponse
    timestamp: float = Field(default_factory=time.time)


# ═══════════════════════════════════════════════════════════════
# Health & General
# ═══════════════════════════════════════════════════════════════

class HealthResponse(BaseModel):
    """Service health check."""
    status:       str
    version:      str
    engine_ready: bool
    db_connected: bool
    uptime_sec:   float
    timestamp:    float = Field(default_factory=time.time)


class ErrorResponse(BaseModel):
    """Standard error body."""
    error:   str
    detail:  Optional[str] = None
    code:    Optional[int] = None


class SuccessResponse(BaseModel):
    """Generic success acknowledgement."""
    success: bool = True
    message: str  = "OK"


# ═══════════════════════════════════════════════════════════════
# WebSocket message schemas
# ═══════════════════════════════════════════════════════════════

class WSMessage(BaseModel):
    """WebSocket message envelope."""
    type:    str   = Field(description="Message type: alert | metric | ping | pong")
    payload: Any   = Field(default=None)
    ts:      float = Field(default_factory=time.time)


class WSAlertMessage(BaseModel):
    type:    str = "alert"
    payload: AlertResponse


class WSMetricMessage(BaseModel):
    type:    str = "metric"
    payload: Dict[str, Any]

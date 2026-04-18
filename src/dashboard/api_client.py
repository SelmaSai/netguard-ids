"""
NetGuard IDS — Dashboard API Client
Thin wrapper around the FastAPI backend for all dashboard data fetching.
Uses requests with caching to minimise repeated calls on Streamlit reruns.
"""

import time
import requests
from typing import Any, Dict, List, Optional

import streamlit as st

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

def get_api_url() -> str:
    import os
    return os.getenv("API_URL", "http://localhost:8000")


# ─────────────────────────────────────────────
# Cached fetchers (TTL via st.cache_data)
# ─────────────────────────────────────────────

@st.cache_data(ttl=5)
def fetch_health() -> Dict:
    try:
        r = requests.get(f"{get_api_url()}/health", timeout=3)
        return r.json()
    except Exception:
        return {"status": "unreachable", "engine_ready": False,
                "db_connected": False, "uptime_sec": 0, "version": "?"}


@st.cache_data(ttl=5)
def fetch_metrics() -> Dict:
    try:
        r = requests.get(f"{get_api_url()}/api/v1/metrics", timeout=3)
        return r.json()
    except Exception:
        return _empty_metrics()


@st.cache_data(ttl=5)
def fetch_engine_metrics() -> Dict:
    try:
        r = requests.get(f"{get_api_url()}/api/v1/metrics/engine", timeout=3)
        return r.json()
    except Exception:
        return {}


@st.cache_data(ttl=3)
def fetch_recent_alerts(limit: int = 50) -> List[Dict]:
    try:
        r = requests.get(
            f"{get_api_url()}/api/v1/alerts/recent",
            params={"limit": limit},
            timeout=3,
        )
        return r.json()
    except Exception:
        return []


@st.cache_data(ttl=10)
def fetch_alert_list(
    page: int = 1,
    page_size: int = 50,
    attack_type: Optional[str] = None,
    severity: Optional[str] = None,
) -> Dict:
    try:
        params: Dict = {"page": page, "page_size": page_size}
        if attack_type:
            params["attack_type"] = attack_type
        if severity:
            params["severity"] = severity
        r = requests.get(
            f"{get_api_url()}/api/v1/alerts",
            params=params,
            timeout=5,
        )
        return r.json()
    except Exception:
        return {"items": [], "total": 0, "page": 1, "page_size": page_size, "pages": 0}


@st.cache_data(ttl=10)
def fetch_alert_stats() -> Dict:
    try:
        r = requests.get(f"{get_api_url()}/api/v1/alerts/stats", timeout=3)
        return r.json()
    except Exception:
        return {"total_alerts": 0, "unacknowledged": 0,
                "by_attack_type": {}, "by_severity": {}}


@st.cache_data(ttl=15)
def fetch_models() -> Dict:
    try:
        r = requests.get(f"{get_api_url()}/api/v1/models", timeout=3)
        return r.json()
    except Exception:
        return {"models": [], "active_model": "none"}


def classify_connection(features: Dict) -> Optional[Dict]:
    """Submit a connection for classification."""
    try:
        r = requests.post(
            f"{get_api_url()}/api/v1/detect",
            json=features,
            timeout=5,
        )
        return r.json()
    except Exception as e:
        st.error(f"Classification failed: {e}")
        return None


def acknowledge_alert(alert_ids: List[str], notes: str = "") -> bool:
    """Acknowledge one or more alerts."""
    try:
        r = requests.post(
            f"{get_api_url()}/api/v1/alerts/acknowledge",
            json={"alert_ids": alert_ids, "notes": notes},
            timeout=5,
        )
        return r.status_code == 200
    except Exception:
        return False


def _empty_metrics() -> Dict:
    return {
        "engine": {
            "is_loaded": False, "model_name": "none", "dataset": "none",
            "n_features": 0, "uptime_sec": 0,
            "total_classified": 0, "total_attacks": 0,
            "attack_rate_pct": 0.0, "throughput_per_sec": 0.0,
            "avg_latency_ms": 0.0, "p95_latency_ms": 0.0,
            "class_distribution": {},
        },
        "alerts": {
            "evaluated": 0, "triggered": 0, "suppressed_dedup": 0,
            "suppressed_rate": 0, "suppressed_threshold": 0,
            "dispatched": 0, "dispatch_errors": 0,
            "current_rate_per_min": 0, "history_size": 0,
            "registered_notifiers": [],
        },
        "capture": {"is_running": False},
        "timestamp": time.time(),
    }

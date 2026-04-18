"""
NetGuard IDS — Live Monitor Page
Real-time network traffic monitoring with auto-refresh.
Shows KPIs, live attack feed, class distribution, and timeline.
"""

import time
import streamlit as st
from src.dashboard.api_client import (
    fetch_health, fetch_metrics, fetch_recent_alerts,
)
from src.dashboard.components.ui import (
    inject_css, page_header, section_header,
    kpi_row, engine_status_badge, capture_status_badge,
    attack_distribution_donut, severity_bar_chart,
    attack_timeline_chart, alert_feed, throughput_gauge,
    metric_card, no_data_placeholder,
)


def render() -> None:
    """Render the live monitor page."""
    inject_css()

    # ── Header ──────────────────────────────────────────────
    page_header(
        "Live Monitor",
        subtitle="REAL-TIME INTRUSION DETECTION · AUTO-REFRESH 5s",
        icon="📡",
    )

    # ── Refresh control ─────────────────────────────────────
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 1])
    with col_ctrl1:
        auto_refresh = st.toggle("Auto-refresh (5s)", value=True, key="live_auto_refresh")
    with col_ctrl2:
        if st.button("⟳ Refresh Now", key="live_refresh_btn", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    with col_ctrl3:
        alert_limit = st.selectbox("Feed size", [10, 20, 50, 100], index=1,
                                   key="live_alert_limit", label_visibility="collapsed")

    # ── Fetch data ───────────────────────────────────────────
    health   = fetch_health()
    metrics  = fetch_metrics()
    alerts   = fetch_recent_alerts(limit=int(alert_limit))
    engine_m = metrics.get("engine", {})
    alert_m  = metrics.get("alerts", {})
    capture  = metrics.get("capture", {})

    # ── Status bar ──────────────────────────────────────────
    st.markdown('<div style="display:flex; gap:32px; margin-bottom:8px;">', unsafe_allow_html=True)
    engine_status_badge(engine_m)
    st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # ── KPI row ─────────────────────────────────────────────
    section_header("Key Performance Indicators")
    kpi_row(metrics)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Main content (3-column layout) ──────────────────────
    col_left, col_mid, col_right = st.columns([1.2, 1.5, 1])

    # ── Left: Attack distribution donut ─────────────────────
    with col_left:
        section_header("Traffic Classification")
        class_dist = engine_m.get("class_distribution", {})
        if class_dist:
            attack_distribution_donut(class_dist, height=300)
        else:
            no_data_placeholder("Awaiting traffic data…")

        st.markdown("<br>", unsafe_allow_html=True)
        section_header("Throughput")
        throughput_gauge(
            engine_m.get("throughput_per_sec", 0.0),
            max_throughput=500,
        )

    # ── Middle: Alert timeline ───────────────────────────────
    with col_mid:
        section_header(f"Alert Timeline  ·  {len(alerts)} recent")
        attack_timeline_chart(alerts, height=260)

        st.markdown("<br>", unsafe_allow_html=True)
        section_header("Alert Severity Distribution")
        by_severity = alert_m.get(
            "by_severity",
            _count_severities(alerts),
        )
        if any(v > 0 for v in by_severity.values()):
            severity_bar_chart(by_severity, height=200)
        else:
            no_data_placeholder("No severity data")

    # ── Right: Live alert feed ───────────────────────────────
    with col_right:
        section_header("Live Alert Feed")
        alert_feed(alerts, max_rows=int(alert_limit))

    st.divider()

    # ── Bottom metrics row ──────────────────────────────────
    section_header("Inference Performance")
    m_cols = st.columns(5)
    stats = [
        ("Avg Latency",  f"{engine_m.get('avg_latency_ms', 0):.2f}ms",  "ok"),
        ("P95 Latency",  f"{engine_m.get('p95_latency_ms', 0):.2f}ms",
         "high" if engine_m.get("p95_latency_ms", 0) > 20 else "ok"),
        ("Alerts / Min", str(alert_m.get("current_rate_per_min", 0)),
         "high" if alert_m.get("current_rate_per_min", 0) > 10 else "ok"),
        ("Suppressed",   str(alert_m.get("suppressed_dedup", 0)),       "ok"),
        ("Dispatch Err", str(alert_m.get("dispatch_errors", 0)),
         "critical" if alert_m.get("dispatch_errors", 0) > 0 else "ok"),
    ]
    for col, (label, value, cls) in zip(m_cols, stats):
        with col:
            metric_card(label, value, card_class=cls)

    # ── Footer: last update time ─────────────────────────────
    st.markdown(f"""
    <div style="text-align:right; color:#475569; font-size:0.68rem;
                margin-top:16px; font-family:'JetBrains Mono',monospace;">
        Last updated: {time.strftime('%H:%M:%S')} UTC
        &nbsp;·&nbsp; Model: {engine_m.get('model_name','—')}
        &nbsp;·&nbsp; Dataset: {engine_m.get('dataset','—')}
        &nbsp;·&nbsp; Features: {engine_m.get('n_features', 0)}
    </div>
    """, unsafe_allow_html=True)

    # ── Auto-refresh ────────────────────────────────────────
    if auto_refresh:
        time.sleep(5)
        st.cache_data.clear()
        st.rerun()


def _count_severities(alerts):
    counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for a in alerts:
        sev = a.get("severity", "low")
        if sev in counts:
            counts[sev] += 1
    return counts

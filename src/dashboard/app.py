"""
NetGuard IDS — Streamlit Dashboard
Entry point for the multi-page dashboard application.

Run:
    streamlit run src/dashboard/app.py --server.port 8501

Pages:
    📡 Live Monitor    — Real-time traffic, KPIs, alert feed
    📋 Alert History   — Paginated history, filter, export, acknowledge
    🤖 Model Metrics   — Confusion matrix, ROC, per-class metrics
    🔬 Classify        — Manual single-connection classifier
    ⚙️  System Status  — Engine + DB + capture health
"""

import sys
import os
import time
from pathlib import Path

import streamlit as st

# Make project root importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.dashboard.components.ui import inject_css, PALETTE
from src.dashboard.api_client import fetch_health, get_api_url


# ─────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NetGuard IDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help":          "https://github.com/yourname/netguard-ids",
        "Report a bug":      "https://github.com/yourname/netguard-ids/issues",
        "About":             "**NetGuard IDS** — ML-Powered Network Intrusion Detection",
    },
)


# ─────────────────────────────────────────────
# Navigation definition
# ─────────────────────────────────────────────
PAGES = {
    "📡 Live Monitor":   "live_monitor",
    "📋 Alert History":  "alert_history",
    "🤖 Model Metrics":  "model_metrics",
    "🔬 Classify":       "classify_tool",
    "⚙️ System Status":  "system_status",
}


def render_sidebar(health: dict) -> str:
    """Render sidebar navigation and return selected page."""
    with st.sidebar:
        # Logo / title
        st.markdown(f"""
        <div style="padding:16px 0 24px;">
            <div style="font-family:'Syne',sans-serif; font-size:1.6rem;
                        font-weight:800; color:#e2e8f0; letter-spacing:-0.03em;
                        line-height:1.1;">
                🛡️ NetGuard
            </div>
            <div style="font-size:0.65rem; color:#64748b;
                        letter-spacing:0.15em; text-transform:uppercase;
                        margin-top:4px;">
                Intrusion Detection System
            </div>
        </div>
        """, unsafe_allow_html=True)

        # API health indicator
        api_ok     = health.get("status") not in ("unreachable", "error")
        engine_ok  = health.get("engine_ready", False)
        db_ok      = health.get("db_connected", False)

        _status_row("API",    api_ok)
        _status_row("Engine", engine_ok)
        _status_row("DB",     db_ok)

        st.markdown(
            f'<div style="color:#475569; font-size:0.65rem; margin-top:4px;'
            f'            font-family:\'JetBrains Mono\',monospace;">'
            f'    v{health.get("version","?")} · '
            f'    up {_fmt_uptime(health.get("uptime_sec", 0))}'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<hr style='border-color:#1e293b; margin:16px 0;'>",
                    unsafe_allow_html=True)

        # Page navigation
        st.markdown("""
        <div style="font-size:0.65rem; color:#64748b; letter-spacing:0.15em;
                    text-transform:uppercase; margin-bottom:8px;">Navigation</div>
        """, unsafe_allow_html=True)

        selected = st.radio(
            "Navigation",
            list(PAGES.keys()),
            key="nav_radio",
            label_visibility="collapsed",
        )

        st.markdown("<hr style='border-color:#1e293b; margin:16px 0;'>",
                    unsafe_allow_html=True)

        # API URL info
        st.markdown(f"""
        <div style="font-size:0.65rem; color:#475569;
                    font-family:'JetBrains Mono',monospace;">
            API: <span style="color:#94a3b8">{get_api_url()}</span><br>
            Docs: <a href="{get_api_url()}/docs" target="_blank"
                      style="color:#00d4ff; text-decoration:none;">
                /docs ↗
            </a>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Clear cache button
        if st.button("🗑 Clear Cache", key="clear_cache_btn",
                     use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    return selected


def _status_row(label: str, ok: bool) -> None:
    color = "#22c55e" if ok else "#ef4444"
    dot   = "●" if ok else "○"
    text  = "online" if ok else "offline"
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:8px; margin-bottom:3px;">
        <span style="color:{color}; font-size:0.65rem;">{dot}</span>
        <span style="font-size:0.7rem; color:#94a3b8; font-family:'JetBrains Mono',monospace;">
            {label:<8} <span style="color:{color}">{text}</span>
        </span>
    </div>
    """, unsafe_allow_html=True)


def _fmt_uptime(seconds: float) -> str:
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    h = s // 3600
    m = (s % 3600) // 60
    return f"{h}h {m}m"


# ─────────────────────────────────────────────
# System status page (inline — no extra file)
# ─────────────────────────────────────────────

def render_system_status(health: dict) -> None:
    """Simple inline system status page."""
    from src.dashboard.components.ui import (
        page_header, section_header, metric_card,
    )
    from src.dashboard.api_client import fetch_metrics

    inject_css()
    page_header("System Status", subtitle="ENGINE · DATABASE · CAPTURE · NOTIFIERS", icon="⚙️")

    metrics = fetch_metrics()
    engine  = metrics.get("engine", {})
    alert_m = metrics.get("alerts", {})

    section_header("Service Health")
    h_cols = st.columns(4)
    services = [
        ("API Server",        health.get("status") == "healthy",
         health.get("version", "?")),
        ("Detection Engine",  health.get("engine_ready", False),
         engine.get("model_name", "none")),
        ("Database",          health.get("db_connected", False),
         "PostgreSQL"),
        ("Alert System",      len(alert_m.get("registered_notifiers", [])) > 0,
         ", ".join(alert_m.get("registered_notifiers", []) or ["none"])),
    ]
    for col, (name, ok, detail) in zip(h_cols, services):
        with col:
            color = PALETTE["low"] if ok else PALETTE["critical"]
            st.markdown(f"""
            <div style="background:{PALETTE['surface']}; border:1px solid {PALETTE['border']};
                        border-top:3px solid {color}; border-radius:8px;
                        padding:16px; text-align:center;">
                <div style="font-size:2rem;">{'✅' if ok else '❌'}</div>
                <div style="font-family:'Syne',sans-serif; font-weight:700;
                            color:{PALETTE['text']}; margin-top:6px;">{name}</div>
                <div style="color:{PALETTE['muted']}; font-size:0.75rem;
                            margin-top:4px; word-break:break-all;">{detail}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section_header("Engine Details")

    e_cols = st.columns(4)
    e_items = [
        ("Model",    engine.get("model_name", "—")),
        ("Dataset",  engine.get("dataset",    "—")),
        ("Features", str(engine.get("n_features", 0))),
        ("Uptime",   _fmt_uptime(engine.get("uptime_sec", 0))),
    ]
    for col, (lbl, val) in zip(e_cols, e_items):
        with col:
            metric_card(lbl, val, card_class="ok" if engine.get("is_loaded") else "critical")

    st.markdown("<br>", unsafe_allow_html=True)
    section_header("Alert Manager")

    a_cols = st.columns(4)
    a_items = [
        ("Evaluated",   str(alert_m.get("evaluated", 0))),
        ("Triggered",   str(alert_m.get("triggered", 0))),
        ("Suppressed",  str(alert_m.get("suppressed_dedup", 0) +
                            alert_m.get("suppressed_threshold", 0))),
        ("Notifiers",   str(len(alert_m.get("registered_notifiers", [])))),
    ]
    for col, (lbl, val) in zip(a_cols, a_items):
        with col:
            metric_card(lbl, val)

    st.markdown("<br>", unsafe_allow_html=True)
    section_header("Raw API Response")
    with st.expander("Health JSON"):
        st.json(health)
    with st.expander("Metrics JSON"):
        st.json(metrics)


# ─────────────────────────────────────────────
# Main app loop
# ─────────────────────────────────────────────

def main() -> None:
    inject_css()

    # Always fetch health for sidebar (fast, cached 5s)
    health = fetch_health()

    # Render sidebar and get selected page
    selected_page = render_sidebar(health)
    page_key = PAGES.get(selected_page, "live_monitor")

    # Route to page
    if page_key == "live_monitor":
        from src.dashboard.pages.live_monitor import render
        render()

    elif page_key == "alert_history":
        from src.dashboard.pages.alert_history import render
        render()

    elif page_key == "model_metrics":
        from src.dashboard.pages.model_metrics import render
        render()

    elif page_key == "classify_tool":
        from src.dashboard.pages.classify_tool import render
        render()

    elif page_key == "system_status":
        render_system_status(health)


if __name__ == "__main__":
    main()

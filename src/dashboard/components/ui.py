"""
NetGuard IDS — Dashboard UI Components
Reusable Streamlit widgets with a dark industrial aesthetic.
All components are pure functions that render directly into the Streamlit page.
"""

import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ─────────────────────────────────────────────
# Design tokens
# ─────────────────────────────────────────────

PALETTE = {
    "bg":        "#0a0e1a",
    "surface":   "#111827",
    "border":    "#1e293b",
    "text":      "#e2e8f0",
    "muted":     "#64748b",
    "accent":    "#00d4ff",
    "critical":  "#ef4444",
    "high":      "#f97316",
    "medium":    "#eab308",
    "low":       "#22c55e",
    "normal":    "#3b82f6",
    "dos":       "#ef4444",
    "probe":     "#f97316",
    "r2l":       "#a855f7",
    "u2r":       "#ec4899",
    "brute":     "#f59e0b",
    "malware":   "#6366f1",
}

ATTACK_COLORS = {
    "NORMAL":     PALETTE["normal"],
    "DoS":        PALETTE["dos"],
    "Probe":      PALETTE["probe"],
    "R2L":        PALETTE["r2l"],
    "U2R":        PALETTE["u2r"],
    "BruteForce": PALETTE["brute"],
    "Malware":    PALETTE["malware"],
}

SEVERITY_COLORS = {
    "critical": PALETTE["critical"],
    "high":     PALETTE["high"],
    "medium":   PALETTE["medium"],
    "low":      PALETTE["low"],
}

SEVERITY_ICONS = {
    "critical": "🔴",
    "high":     "🟠",
    "medium":   "🟡",
    "low":      "🟢",
}

ATTACK_ICONS = {
    "NORMAL":     "✅",
    "DoS":        "💥",
    "Probe":      "🔍",
    "R2L":        "🔓",
    "U2R":        "🔑",
    "BruteForce": "🔨",
    "Malware":    "🦠",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="'JetBrains Mono', monospace", color=PALETTE["text"], size=12),
    margin=dict(l=10, r=10, t=30, b=10),
)

# Default legend style — merge manually when needed
PLOTLY_LEGEND = dict(
    bgcolor="rgba(0,0,0,0)",
    bordercolor=PALETTE["border"],
    borderwidth=1,
)


# ═══════════════════════════════════════════════════════════════
# CSS injection
# ═══════════════════════════════════════════════════════════════

def inject_css() -> None:
    """Inject global dashboard CSS."""
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Syne:wght@400;600;700;800&display=swap');

    /* ── Root ── */
    :root {
        --bg:       #0a0e1a;
        --surface:  #111827;
        --border:   #1e293b;
        --text:     #e2e8f0;
        --muted:    #64748b;
        --accent:   #00d4ff;
        --critical: #ef4444;
        --high:     #f97316;
        --medium:   #eab308;
        --low:      #22c55e;
    }

    /* ── App background ── */
    .stApp {
        background: var(--bg) !important;
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: var(--surface) !important;
        border-right: 1px solid var(--border) !important;
    }

    /* ── Headers ── */
    h1, h2, h3 {
        font-family: 'Syne', sans-serif !important;
        color: var(--text) !important;
        letter-spacing: -0.02em;
    }

    /* ── Metric cards ── */
    .metric-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 16px 20px;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: var(--accent);
    }
    .metric-card.critical::before { background: var(--critical); }
    .metric-card.high::before     { background: var(--high); }
    .metric-card.ok::before       { background: var(--low); }
    .metric-value {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        color: var(--text);
        line-height: 1;
    }
    .metric-label {
        font-size: 0.7rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-top: 4px;
    }
    .metric-delta {
        font-size: 0.75rem;
        margin-top: 6px;
    }
    .metric-delta.up   { color: var(--critical); }
    .metric-delta.down { color: var(--low); }

    /* ── Severity badge ── */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 4px;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .badge.critical { background: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }
    .badge.high     { background: rgba(249,115,22,0.15); color: #f97316; border: 1px solid rgba(249,115,22,0.3); }
    .badge.medium   { background: rgba(234,179,8,0.15);  color: #eab308; border: 1px solid rgba(234,179,8,0.3); }
    .badge.low      { background: rgba(34,197,94,0.15);  color: #22c55e; border: 1px solid rgba(34,197,94,0.3); }
    .badge.normal   { background: rgba(59,130,246,0.15); color: #3b82f6; border: 1px solid rgba(59,130,246,0.3); }

    /* ── Alert row ── */
    .alert-row {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 12px;
        transition: border-color 0.2s;
    }
    .alert-row:hover { border-color: var(--accent); }
    .alert-row.critical { border-left: 3px solid var(--critical); }
    .alert-row.high     { border-left: 3px solid var(--high); }
    .alert-row.medium   { border-left: 3px solid var(--medium); }

    /* ── Status indicator ── */
    .status-dot {
        width: 8px; height: 8px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 6px;
    }
    .status-dot.online  { background: var(--low); box-shadow: 0 0 6px var(--low); }
    .status-dot.offline { background: var(--critical); }
    .status-dot.pulse   {
        background: var(--accent);
        box-shadow: 0 0 6px var(--accent);
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50%       { opacity: 0.4; }
    }

    /* ── Scrollable container ── */
    .scroll-box {
        max-height: 420px;
        overflow-y: auto;
        padding-right: 4px;
    }
    .scroll-box::-webkit-scrollbar { width: 4px; }
    .scroll-box::-webkit-scrollbar-track { background: transparent; }
    .scroll-box::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

    /* ── Streamlit overrides ── */
    .stDataFrame { background: var(--surface) !important; }
    .stSelectbox > div, .stMultiSelect > div {
        background: var(--surface) !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
    }
    div[data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 12px 16px;
    }
    .stTabs [data-baseweb="tab-list"] {
        background: transparent;
        border-bottom: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        color: var(--muted) !important;
        font-family: 'JetBrains Mono', monospace !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent) !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# Metric cards
# ═══════════════════════════════════════════════════════════════

def metric_card(
    label: str,
    value: str,
    delta: Optional[str] = None,
    delta_up: bool = True,
    card_class: str = "",
) -> None:
    """Render a styled metric card."""
    delta_html = ""
    if delta:
        direction = "up" if delta_up else "down"
        arrow = "▲" if delta_up else "▼"
        delta_html = f'<div class="metric-delta {direction}">{arrow} {delta}</div>'

    st.markdown(f"""
    <div class="metric-card {card_class}">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


def kpi_row(metrics: Dict) -> None:
    """Render a row of 4 KPI metric cards."""
    engine = metrics.get("engine", {})
    alert_m = metrics.get("alerts", {})

    total     = engine.get("total_classified", 0)
    attacks   = engine.get("total_attacks", 0)
    rate      = engine.get("attack_rate_pct", 0.0)
    latency   = engine.get("avg_latency_ms", 0.0)
    triggered = alert_m.get("triggered", 0)

    card_class = "critical" if rate > 10 else ("high" if rate > 2 else "ok")

    cols = st.columns(4)
    with cols[0]:
        metric_card("Total Classified", f"{total:,}", card_class="ok")
    with cols[1]:
        metric_card(
            "Attacks Detected", f"{attacks:,}",
            delta=f"{rate:.1f}% attack rate",
            delta_up=(rate > 5),
            card_class=card_class,
        )
    with cols[2]:
        metric_card("Alerts Triggered", f"{triggered:,}",
                    card_class="high" if triggered > 0 else "ok")
    with cols[3]:
        metric_card("Avg Latency", f"{latency:.1f}ms",
                    card_class="critical" if latency > 50 else "ok")


# ═══════════════════════════════════════════════════════════════
# Status indicators
# ═══════════════════════════════════════════════════════════════

def engine_status_badge(engine_metrics: Dict) -> None:
    """Render engine status with dot indicator."""
    is_loaded = engine_metrics.get("is_loaded", False)
    model     = engine_metrics.get("model_name", "—")
    dataset   = engine_metrics.get("dataset", "—")
    n_feat    = engine_metrics.get("n_features", 0)

    dot_class = "online" if is_loaded else "offline"
    status    = "ONLINE" if is_loaded else "OFFLINE"

    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:16px; padding:10px 0;">
        <span>
            <span class="status-dot {dot_class}"></span>
            <span style="color:{'#22c55e' if is_loaded else '#ef4444'};
                  font-weight:700; font-size:0.75rem; letter-spacing:0.1em;">
                ENGINE {status}
            </span>
        </span>
        <span style="color:#64748b; font-size:0.75rem;">
            Model: <span style="color:#e2e8f0">{model}</span>
        </span>
        <span style="color:#64748b; font-size:0.75rem;">
            Dataset: <span style="color:#e2e8f0">{dataset}</span>
        </span>
        <span style="color:#64748b; font-size:0.75rem;">
            Features: <span style="color:#e2e8f0">{n_feat}</span>
        </span>
    </div>
    """, unsafe_allow_html=True)


def capture_status_badge(is_running: bool, interface: str = "eth0") -> None:
    dot = "pulse" if is_running else "offline"
    label = f"CAPTURING ({interface})" if is_running else "CAPTURE OFFLINE"
    color = "#00d4ff" if is_running else "#ef4444"
    st.markdown(f"""
    <span class="status-dot {dot}"></span>
    <span style="color:{color}; font-weight:700;
          font-size:0.75rem; letter-spacing:0.1em;">{label}</span>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# Charts
# ═══════════════════════════════════════════════════════════════

def attack_distribution_donut(class_distribution: Dict, height: int = 320) -> None:
    """Donut chart of attack class distribution."""
    if not class_distribution:
        st.info("No classification data yet")
        return

    labels = list(class_distribution.keys())
    values = list(class_distribution.values())
    colors = [ATTACK_COLORS.get(l, PALETTE["muted"]) for l in labels]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.6,
        marker=dict(
            colors=colors,
            line=dict(color=PALETTE["bg"], width=2),
        ),
        textinfo="label+percent",
        textfont=dict(family="JetBrains Mono", size=11, color=PALETTE["text"]),
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
    ))

    total = sum(values)
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:10px'>total</span>",
        font=dict(family="Syne", size=20, color=PALETTE["text"]),
        showarrow=False,
    )

    _lo = {**PLOTLY_LAYOUT, "height": height, "showlegend": True,
             "legend": dict(bgcolor="rgba(0,0,0,0)", orientation="v",
                            x=1.05, y=0.5, font=dict(size=11))}
    fig.update_layout(**_lo)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def severity_bar_chart(by_severity: Dict, height: int = 260) -> None:
    """Horizontal bar chart of alerts by severity."""
    if not by_severity:
        st.info("No alert severity data")
        return

    order = ["critical", "high", "medium", "low"]
    labels = [s for s in order if s in by_severity]
    values = [by_severity[s] for s in labels]
    colors = [SEVERITY_COLORS.get(s, PALETTE["muted"]) for s in labels]
    icons  = [SEVERITY_ICONS.get(s, "⚠️") + " " + s.upper() for s in labels]

    fig = go.Figure(go.Bar(
        y=icons,
        x=values,
        orientation="h",
        marker=dict(
            color=colors,
            opacity=0.85,
            line=dict(width=0),
        ),
        text=values,
        textposition="outside",
        textfont=dict(family="JetBrains Mono", size=12, color=PALETTE["text"]),
        hovertemplate="<b>%{y}</b><br>%{x} alerts<extra></extra>",
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=height,
        xaxis=dict(
            showgrid=True, gridcolor=PALETTE["border"],
            showline=False, color=PALETTE["muted"],
        ),
        yaxis=dict(showgrid=False, color=PALETTE["text"]),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def attack_timeline_chart(alerts: List[Dict], height: int = 280) -> None:
    """Time-series scatter plot of alerts coloured by attack type."""
    if not alerts:
        st.info("No alert history to display")
        return

    df = pd.DataFrame(alerts)
    if "timestamp" not in df.columns:
        return

    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["attack_type"] = df.get("attack_type", "unknown")
    df["color"] = df["attack_type"].map(lambda x: ATTACK_COLORS.get(x, PALETTE["muted"]))

    fig = go.Figure()
    for attack in df["attack_type"].unique():
        sub = df[df["attack_type"] == attack]
        fig.add_trace(go.Scatter(
            x=sub["datetime"],
            y=[attack] * len(sub),
            mode="markers",
            name=attack,
            marker=dict(
                color=ATTACK_COLORS.get(attack, PALETTE["muted"]),
                size=10,
                symbol="circle",
                line=dict(width=1, color=PALETTE["bg"]),
                opacity=0.85,
            ),
            hovertemplate=(
                f"<b>{attack}</b><br>"
                "Time: %{x}<br>"
                "Confidence: %{customdata:.1%}<extra></extra>"
            ),
            customdata=sub.get("confidence", [0] * len(sub)),
        ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=height,
        xaxis=dict(showgrid=True, gridcolor=PALETTE["border"], color=PALETTE["muted"]),
        yaxis=dict(showgrid=False, color=PALETTE["text"]),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def confidence_histogram(alerts: List[Dict], height: int = 260) -> None:
    """Histogram of alert confidence scores."""
    if not alerts:
        return

    confidences = [a.get("confidence", 0) for a in alerts]
    fig = go.Figure(go.Histogram(
        x=confidences,
        nbinsx=20,
        marker=dict(
            color=PALETTE["accent"],
            opacity=0.7,
            line=dict(color=PALETTE["bg"], width=1),
        ),
        hovertemplate="Confidence: %{x:.2f}<br>Count: %{y}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=height,
        xaxis=dict(
            title="Confidence Score",
            showgrid=True, gridcolor=PALETTE["border"],
            color=PALETTE["muted"], range=[0, 1],
        ),
        yaxis=dict(
            title="Count",
            showgrid=True, gridcolor=PALETTE["border"],
            color=PALETTE["muted"],
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def throughput_gauge(throughput: float, max_throughput: float = 1000) -> None:
    """Gauge chart for packet classification throughput."""
    pct = min(throughput / max_throughput, 1.0)
    color = PALETTE["low"] if pct < 0.5 else (PALETTE["medium"] if pct < 0.8 else PALETTE["critical"])

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=throughput,
        number=dict(
            suffix=" /s",
            font=dict(family="Syne", size=28, color=PALETTE["text"]),
        ),
        gauge=dict(
            axis=dict(
                range=[0, max_throughput],
                tickcolor=PALETTE["muted"],
                tickfont=dict(size=10, color=PALETTE["muted"]),
            ),
            bar=dict(color=color, thickness=0.25),
            bgcolor=PALETTE["surface"],
            bordercolor=PALETTE["border"],
            borderwidth=1,
            steps=[
                dict(range=[0, max_throughput * 0.5],   color="rgba(34,197,94,0.1)"),
                dict(range=[max_throughput * 0.5, max_throughput * 0.8], color="rgba(234,179,8,0.1)"),
                dict(range=[max_throughput * 0.8, max_throughput],       color="rgba(239,68,68,0.1)"),
            ],
        ),
        title=dict(
            text="Throughput",
            font=dict(family="JetBrains Mono", size=11, color=PALETTE["muted"]),
        ),
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=220)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ═══════════════════════════════════════════════════════════════
# Alert components
# ═══════════════════════════════════════════════════════════════

def severity_badge(severity: str) -> str:
    """Return HTML for a severity badge."""
    icon  = SEVERITY_ICONS.get(severity, "⚠️")
    return f'<span class="badge {severity}">{icon} {severity.upper()}</span>'


def format_timestamp(ts: float) -> str:
    """Format a Unix timestamp as a readable UTC string."""
    try:
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return "—"


def alert_feed(alerts: List[Dict], max_rows: int = 20) -> None:
    """Render a live scrollable alert feed."""
    if not alerts:
        st.markdown("""
        <div style="text-align:center; color:#64748b; padding:40px 0;">
            <div style="font-size:2rem; margin-bottom:8px;">🛡️</div>
            <div style="font-size:0.9rem;">No alerts detected — system is clean</div>
        </div>
        """, unsafe_allow_html=True)
        return

    st.markdown('<div class="scroll-box">', unsafe_allow_html=True)
    for alert in alerts[:max_rows]:
        sev     = alert.get("severity", "low")
        a_type  = alert.get("attack_type", "Unknown")
        conf    = alert.get("confidence", 0)
        src_ip  = alert.get("src_ip") or "—"
        dst_ip  = alert.get("dst_ip") or "—"
        ts      = alert.get("timestamp", 0)
        icon    = ATTACK_ICONS.get(a_type, "⚠️")
        ts_str  = format_timestamp(ts)

        badge_html = severity_badge(sev)
        st.markdown(f"""
        <div class="alert-row {sev}">
            <span style="font-size:1.2rem">{icon}</span>
            <div style="flex:1; min-width:0;">
                <div style="color:#e2e8f0; font-weight:700; font-size:0.85rem;">
                    {a_type}
                    {badge_html}
                </div>
                <div style="color:#64748b; font-size:0.72rem; margin-top:2px;">
                    {src_ip} → {dst_ip}
                    &nbsp;·&nbsp; conf: <span style="color:#e2e8f0">{conf:.1%}</span>
                    &nbsp;·&nbsp; {ts_str}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def alert_table(alerts: List[Dict]) -> Optional[pd.DataFrame]:
    """Render an interactive filterable/sortable alert table."""
    if not alerts:
        st.info("No alerts to display")
        return None

    rows = []
    for a in alerts:
        rows.append({
            "Severity":    SEVERITY_ICONS.get(a.get("severity",""), "⚠️") + " " + a.get("severity","").upper(),
            "Attack":      ATTACK_ICONS.get(a.get("attack_type",""), "") + " " + a.get("attack_type",""),
            "Confidence":  f"{a.get('confidence', 0):.1%}",
            "Source IP":   a.get("src_ip") or "—",
            "Dest IP":     a.get("dst_ip") or "—",
            "Protocol":    (a.get("protocol") or "—").upper(),
            "Time":        format_timestamp(a.get("timestamp", 0)),
            "Model":       a.get("model_used") or "—",
            "Ack":         "✅" if a.get("acknowledged") else "⬜",
        })

    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        height=min(400, 60 + len(df) * 35),
        column_config={
            "Severity":   st.column_config.TextColumn(width="small"),
            "Attack":     st.column_config.TextColumn(width="medium"),
            "Confidence": st.column_config.TextColumn(width="small"),
        },
    )
    return df


# ═══════════════════════════════════════════════════════════════
# Page header
# ═══════════════════════════════════════════════════════════════

def page_header(title: str, subtitle: str = "", icon: str = "🛡️") -> None:
    """Render the dashboard page header."""
    st.markdown(f"""
    <div style="
        padding: 24px 0 16px;
        border-bottom: 1px solid {PALETTE['border']};
        margin-bottom: 24px;
    ">
        <div style="
            font-family: 'Syne', sans-serif;
            font-size: 1.8rem;
            font-weight: 800;
            color: {PALETTE['text']};
            letter-spacing: -0.03em;
            line-height: 1;
        ">{icon} {title}</div>
        {f'<div style="color:{PALETTE["muted"]}; font-size:0.8rem; margin-top:6px; letter-spacing:0.05em;">{subtitle}</div>' if subtitle else ''}
    </div>
    """, unsafe_allow_html=True)


def section_header(title: str) -> None:
    """Render a section divider with title."""
    st.markdown(f"""
    <div style="
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 700;
        color: {PALETTE['accent']};
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin: 20px 0 10px;
        padding-bottom: 6px;
        border-bottom: 1px solid {PALETTE['border']};
    ">{title}</div>
    """, unsafe_allow_html=True)


def no_data_placeholder(message: str = "No data available") -> None:
    st.markdown(f"""
    <div style="
        background: {PALETTE['surface']};
        border: 1px dashed {PALETTE['border']};
        border-radius: 8px;
        padding: 40px;
        text-align: center;
        color: {PALETTE['muted']};
        font-size: 0.85rem;
    ">{message}</div>
    """, unsafe_allow_html=True)

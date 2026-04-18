"""
NetGuard IDS — Alert History Page
Searchable, filterable alert history with export and acknowledge actions.
"""

import time
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.dashboard.api_client import (
    fetch_alert_list, fetch_alert_stats,
    acknowledge_alert,
)
from src.dashboard.components.ui import (
    inject_css, page_header, section_header,
    severity_bar_chart, confidence_histogram,
    format_timestamp, severity_badge,
    no_data_placeholder, PALETTE, ATTACK_COLORS, SEVERITY_COLORS,
    SEVERITY_ICONS, ATTACK_ICONS, PLOTLY_LAYOUT,
)


def render() -> None:
    inject_css()

    page_header(
        "Alert History",
        subtitle="SEARCHABLE LOG · FILTER · EXPORT · ACKNOWLEDGE",
        icon="📋",
    )

    # ── Filters sidebar ──────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style="font-family:'Syne',sans-serif; font-size:1rem;
                    font-weight:700; color:#e2e8f0; margin-bottom:16px;">
            🔍 Filter Alerts
        </div>
        """, unsafe_allow_html=True)

        severity_filter = st.selectbox(
            "Severity",
            ["All", "critical", "high", "medium", "low"],
            key="hist_sev_filter",
        )
        attack_filter = st.selectbox(
            "Attack Type",
            ["All", "DoS", "Probe", "R2L", "U2R", "BruteForce", "Malware"],
            key="hist_attack_filter",
        )
        page_size = st.select_slider(
            "Results per page",
            options=[10, 25, 50, 100, 200],
            value=50,
            key="hist_page_size",
        )
        page_num = st.number_input(
            "Page", min_value=1, value=1, step=1,
            key="hist_page_num",
        )

        st.markdown("---")
        if st.button("⟳ Refresh", key="hist_refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    # ── Fetch paginated data ─────────────────────────────────
    sev_param    = None if severity_filter == "All" else severity_filter
    attack_param = None if attack_filter   == "All" else attack_filter

    data  = fetch_alert_list(
        page=int(page_num),
        page_size=int(page_size),
        attack_type=attack_param,
        severity=sev_param,
    )
    stats = fetch_alert_stats()

    alerts    = data.get("items", [])
    total     = data.get("total", 0)
    pages     = data.get("pages", 1)

    # ── Summary stats row ───────────────────────────────────
    section_header("Summary")
    s_cols = st.columns(4)
    summary_items = [
        ("Total Alerts",    str(stats.get("total_alerts", 0))),
        ("Unacknowledged",  str(stats.get("unacknowledged", 0))),
        ("This Page",       str(len(alerts))),
        (f"Page {page_num}/{pages}", f"{total:,} total"),
    ]
    for col, (lbl, val) in zip(s_cols, summary_items):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="font-size:1.6rem">{val}</div>
                <div class="metric-label">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts row ──────────────────────────────────────────
    chart_l, chart_r = st.columns(2)
    with chart_l:
        section_header("Alerts by Severity")
        severity_bar_chart(stats.get("by_severity", {}), height=220)
    with chart_r:
        section_header("Alerts by Attack Type")
        by_type = stats.get("by_attack_type", {})
        if by_type:
            _attack_type_chart(by_type)
        else:
            no_data_placeholder("No attack type data")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Confidence histogram (from current page) ────────────
    if alerts:
        section_header("Confidence Distribution (Current Page)")
        confidence_histogram(alerts, height=200)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Alert table ──────────────────────────────────────────
    section_header(f"Alert Records  ·  {len(alerts)} of {total:,}")

    if not alerts:
        no_data_placeholder("No alerts match the current filters")
    else:
        # Build DataFrame for display
        rows = []
        for a in alerts:
            rows.append({
                "ID":          a.get("alert_id", "")[-12:],  # Truncate
                "Severity":    SEVERITY_ICONS.get(a.get("severity",""), "") + " " + a.get("severity","").upper(),
                "Attack Type": ATTACK_ICONS.get(a.get("attack_type",""), "") + " " + a.get("attack_type",""),
                "Confidence":  f"{a.get('confidence', 0):.1%}",
                "Source IP":   a.get("src_ip") or "—",
                "Dest IP":     a.get("dst_ip") or "—",
                "Protocol":    (a.get("protocol") or "—").upper(),
                "Bytes →":     f"{a.get('src_bytes', 0):,}",
                "Bytes ←":     f"{a.get('dst_bytes', 0):,}",
                "Time (UTC)":  format_timestamp(a.get("timestamp", 0)),
                "Model":       a.get("model_used") or "—",
                "Ack":         "✅" if a.get("acknowledged") else "⬜",
                "_id":         a.get("alert_id", ""),
            })

        df = pd.DataFrame(rows)
        display_df = df.drop(columns=["_id"])

        # Selection for acknowledge
        selected_indices = st.multiselect(
            "Select alerts to acknowledge:",
            options=list(range(len(df))),
            format_func=lambda i: f"{df.iloc[i]['Attack Type']} · {df.iloc[i]['Time (UTC)']}",
            key="hist_select",
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            height=min(500, 60 + len(df) * 36),
            column_config={
                "ID":          st.column_config.TextColumn(width="small"),
                "Severity":    st.column_config.TextColumn(width="small"),
                "Attack Type": st.column_config.TextColumn(width="medium"),
                "Confidence":  st.column_config.TextColumn(width="small"),
                "Protocol":    st.column_config.TextColumn(width="small"),
                "Ack":         st.column_config.TextColumn(width="small"),
            },
        )

        # ── Action buttons ──────────────────────────────────
        act_cols = st.columns([1, 1, 1, 2])
        with act_cols[0]:
            if st.button("✅ Acknowledge Selected", key="ack_btn",
                         disabled=not selected_indices, use_container_width=True):
                ids_to_ack = [df.iloc[i]["_id"] for i in selected_indices
                              if df.iloc[i]["_id"]]
                if ids_to_ack:
                    ok = acknowledge_alert(ids_to_ack, notes="Reviewed via dashboard")
                    if ok:
                        st.success(f"Acknowledged {len(ids_to_ack)} alerts")
                        st.cache_data.clear()
                        time.sleep(0.5)
                        st.rerun()
                    else:
                        st.error("Acknowledge failed — check API connection")

        with act_cols[1]:
            csv_data = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇ Export CSV",
                data=csv_data,
                file_name=f"netguard_alerts_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
                key="export_csv",
            )

        with act_cols[2]:
            if st.button("⟳ Refresh Page", key="hist_refresh_main",
                         use_container_width=True):
                st.cache_data.clear()
                st.rerun()

    # ── Pagination controls ─────────────────────────────────
    if pages > 1:
        st.markdown(f"""
        <div style="text-align:center; color:#64748b; font-size:0.8rem;
                    margin-top:16px; font-family:'JetBrains Mono',monospace;">
            Page {page_num} of {pages} &nbsp;·&nbsp;
            {total:,} total alerts
        </div>
        """, unsafe_allow_html=True)


def _attack_type_chart(by_type: dict, height: int = 220) -> None:
    """Horizontal bar chart by attack type."""
    labels  = list(by_type.keys())
    values  = list(by_type.values())
    colors  = [ATTACK_COLORS.get(l, PALETTE["muted"]) for l in labels]
    icons   = [ATTACK_ICONS.get(l, "⚠️") + " " + l for l in labels]

    fig = go.Figure(go.Bar(
        y=icons, x=values, orientation="h",
        marker=dict(color=colors, opacity=0.85, line=dict(width=0)),
        text=values, textposition="outside",
        textfont=dict(family="JetBrains Mono", size=11, color=PALETTE["text"]),
        hovertemplate="<b>%{y}</b><br>%{x} alerts<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT, height=height,
        xaxis=dict(showgrid=True, gridcolor=PALETTE["border"], color=PALETTE["muted"]),
        yaxis=dict(showgrid=False, color=PALETTE["text"]),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

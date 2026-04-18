"""
NetGuard IDS — Classify Tool Page
Interactive form to manually submit a connection for classification.
Useful for testing the model with custom feature values.
"""

import time
import streamlit as st
import plotly.graph_objects as go

from src.dashboard.api_client import classify_connection
from src.dashboard.components.ui import (
    inject_css, page_header, section_header,
    no_data_placeholder, PALETTE, PLOTLY_LAYOUT,
    ATTACK_COLORS, ATTACK_ICONS, SEVERITY_COLORS, SEVERITY_ICONS,
)


def render() -> None:
    inject_css()

    page_header(
        "Classify Connection",
        subtitle="MANUAL CLASSIFICATION · TEST THE DETECTION ENGINE",
        icon="🔬",
    )

    st.markdown("""
    <div style="background:#111827; border:1px solid #1e293b; border-radius:8px;
                padding:12px 16px; margin-bottom:20px; font-size:0.8rem; color:#94a3b8;">
        💡 Submit a network connection's feature vector and the ML engine will classify it.
        Use this to test specific attack patterns or validate the model.
    </div>
    """, unsafe_allow_html=True)

    # ── Two-column layout: form | result ────────────────────
    col_form, col_result = st.columns([1.4, 1])

    with col_form:
        section_header("Connection Features")

        with st.form("classify_form"):
            # Basic features
            f1, f2, f3 = st.columns(3)
            with f1:
                protocol = st.selectbox("Protocol Type", ["tcp", "udp", "icmp"],
                                        key="cf_protocol")
            with f2:
                service = st.selectbox(
                    "Service",
                    ["http", "ftp", "ssh", "smtp", "dns", "telnet",
                     "https", "pop3", "imap", "other"],
                    key="cf_service",
                )
            with f3:
                flag = st.selectbox("TCP Flag",
                                    ["SF", "S0", "S1", "S2", "S3", "REJ",
                                     "RSTO", "RSTR", "OTH"],
                                    key="cf_flag")

            b1, b2, b3 = st.columns(3)
            with b1:
                src_bytes = st.number_input("Src Bytes", min_value=0, value=500,
                                             step=100, key="cf_src_bytes")
            with b2:
                dst_bytes = st.number_input("Dst Bytes", min_value=0, value=1200,
                                             step=100, key="cf_dst_bytes")
            with b3:
                duration = st.number_input("Duration (s)", min_value=0.0, value=0.0,
                                            step=0.1, format="%.1f", key="cf_duration")

            # Optional metadata
            with st.expander("Network Metadata (optional)"):
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    src_ip = st.text_input("Source IP", value="", key="cf_src_ip")
                with m2:
                    dst_ip = st.text_input("Dest IP", value="", key="cf_dst_ip")
                with m3:
                    src_port = st.number_input("Src Port", 0, 65535, 0, key="cf_src_port")
                with m4:
                    dst_port = st.number_input("Dst Port", 0, 65535, 80, key="cf_dst_port")

            # Traffic features
            with st.expander("Traffic / Statistical Features"):
                t1, t2 = st.columns(2)
                with t1:
                    count          = st.slider("count", 0, 511, 1, key="cf_count")
                    srv_count      = st.slider("srv_count", 0, 511, 1, key="cf_srv_count")
                    serror_rate    = st.slider("serror_rate", 0.0, 1.0, 0.0, 0.01, key="cf_serr")
                    rerror_rate    = st.slider("rerror_rate", 0.0, 1.0, 0.0, 0.01, key="cf_rerr")
                with t2:
                    same_srv_rate  = st.slider("same_srv_rate", 0.0, 1.0, 1.0, 0.01, key="cf_same_srv")
                    diff_srv_rate  = st.slider("diff_srv_rate", 0.0, 1.0, 0.0, 0.01, key="cf_diff_srv")
                    dst_host_count = st.slider("dst_host_count", 0, 255, 10, key="cf_dst_cnt")

            # Content features
            with st.expander("Content / Behaviour Features"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    logged_in        = st.checkbox("Logged In",      value=False, key="cf_logged")
                    root_shell       = st.checkbox("Root Shell",     value=False, key="cf_root")
                    su_attempted     = st.checkbox("su Attempted",   value=False, key="cf_su")
                with c2:
                    num_failed_logins = st.number_input("Failed Logins", 0, 20, 0, key="cf_fails")
                    num_compromised   = st.number_input("Compromised",   0, 200, 0, key="cf_comp")
                    hot               = st.number_input("Hot",           0, 100, 0, key="cf_hot")
                with c3:
                    num_root          = st.number_input("Root Accesses", 0, 50, 0, key="cf_nroot")
                    num_file_creations = st.number_input("File Creates",  0, 50, 0, key="cf_nfile")
                    is_guest_login    = st.checkbox("Guest Login", value=False, key="cf_guest")

            # Quick test presets
            section_header("Quick Presets")
            preset_cols = st.columns(5)
            presets_selected = []
            for i, (preset_name, preset_color) in enumerate([
                ("Normal HTTP",  "#22c55e"),
                ("DoS Flood",    "#ef4444"),
                ("Port Scan",    "#f97316"),
                ("SSH Brute",    "#eab308"),
                ("Malware C2",   "#6366f1"),
            ]):
                with preset_cols[i]:
                    st.markdown(f"""
                    <div style="text-align:center; background:{preset_color}20;
                                border:1px solid {preset_color}40; border-radius:6px;
                                padding:6px; font-size:0.72rem; color:{preset_color};
                                font-weight:700; letter-spacing:0.05em;">
                        {preset_name}
                    </div>
                    """, unsafe_allow_html=True)

            submit = st.form_submit_button(
                "🔍 Classify Connection",
                use_container_width=True,
                type="primary",
            )

    # ── Result panel ─────────────────────────────────────────
    with col_result:
        section_header("Classification Result")

        if "last_result" not in st.session_state:
            st.markdown("""
            <div style="background:#111827; border:1px dashed #1e293b; border-radius:8px;
                        padding:60px 20px; text-align:center; color:#64748b;">
                <div style="font-size:2.5rem; margin-bottom:12px;">🎯</div>
                <div style="font-size:0.85rem;">
                    Fill in the features and click<br>
                    <strong style="color:#00d4ff">Classify Connection</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            _render_result(st.session_state.last_result)

    # ── Process form submission ──────────────────────────────
    if submit:
        features = {
            "protocol_type":   protocol,
            "service":         service,
            "flag":            flag,
            "src_bytes":       int(src_bytes),
            "dst_bytes":       int(dst_bytes),
            "duration":        float(duration),
            "count":           int(count),
            "srv_count":       int(srv_count),
            "serror_rate":     float(serror_rate),
            "rerror_rate":     float(rerror_rate),
            "same_srv_rate":   float(same_srv_rate),
            "diff_srv_rate":   float(diff_srv_rate),
            "dst_host_count":  int(dst_host_count),
            "logged_in":       int(logged_in),
            "root_shell":      int(root_shell),
            "su_attempted":    int(su_attempted),
            "num_failed_logins": int(num_failed_logins),
            "num_compromised":   int(num_compromised),
            "hot":               int(hot),
            "num_root":          int(num_root),
            "num_file_creations": int(num_file_creations),
            "is_guest_login":    int(is_guest_login),
        }
        if src_ip:
            features["src_ip"] = src_ip
        if dst_ip:
            features["dst_ip"] = dst_ip
        if src_port > 0:
            features["src_port"] = int(src_port)
        if dst_port > 0:
            features["dst_port"] = int(dst_port)

        with st.spinner("Classifying…"):
            result = classify_connection(features)

        if result:
            st.session_state.last_result = result
            st.rerun()


def _render_result(result: dict) -> None:
    """Render the classification result panel."""
    label      = result.get("predicted_label", "—")
    confidence = result.get("confidence", 0)
    is_attack  = result.get("is_attack", False)
    severity   = result.get("severity", "low")
    scores     = result.get("scores", {})
    model      = result.get("model_used", "—")
    inf_ms     = result.get("inference_ms", 0)

    icon  = ATTACK_ICONS.get(label, "⚠️")
    color = ATTACK_COLORS.get(label, PALETTE["muted"])
    sev_icon = SEVERITY_ICONS.get(severity, "⚠️")

    # Main verdict card
    bg_opacity = "40" if is_attack else "20"
    st.markdown(f"""
    <div style="background:{color}{bg_opacity}; border:2px solid {color};
                border-radius:12px; padding:24px; text-align:center; margin-bottom:16px;">
        <div style="font-size:3rem; margin-bottom:8px;">{icon}</div>
        <div style="font-family:'Syne',sans-serif; font-size:2rem; font-weight:800;
                    color:{color}; letter-spacing:-0.02em;">{label}</div>
        <div style="font-size:1.4rem; font-weight:700; color:{PALETTE['text']};
                    margin-top:8px;">{confidence:.1%}</div>
        <div style="color:{PALETTE['muted']}; font-size:0.75rem; margin-top:4px;">
            confidence
        </div>
        <div style="margin-top:12px;">
            <span style="background:{color}30; border:1px solid {color}60;
                          border-radius:4px; padding:3px 12px; font-size:0.75rem;
                          font-weight:700; color:{color}; letter-spacing:0.1em;">
                {sev_icon} {severity.upper()}
            </span>
        </div>
        <div style="color:{PALETTE['muted']}; font-size:0.7rem; margin-top:10px;">
            {model} · {inf_ms:.2f}ms inference
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Probability bar chart
    if scores:
        _render_score_bars(scores)


def _render_score_bars(scores: dict) -> None:
    """Render probability scores as a horizontal bar chart."""
    labels = list(scores.keys())
    values = [scores[l] for l in labels]
    colors = [ATTACK_COLORS.get(l, PALETTE["muted"]) for l in labels]
    icons  = [ATTACK_ICONS.get(l, "⚠️") + " " + l for l in labels]

    fig = go.Figure(go.Bar(
        y=icons, x=values,
        orientation="h",
        marker=dict(color=colors, opacity=0.85, line=dict(width=0)),
        text=[f"{v:.1%}" for v in values],
        textposition="outside",
        textfont=dict(family="JetBrains Mono", size=11, color=PALETTE["text"]),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=240,
        xaxis=dict(
            showgrid=True, gridcolor=PALETTE["border"],
            range=[0, 1.1], color=PALETTE["muted"],
        ),
        yaxis=dict(showgrid=False, color=PALETTE["text"]),
        title=dict(
            text="Class Probabilities",
            font=dict(family="Syne", size=12, color=PALETTE["muted"]),
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

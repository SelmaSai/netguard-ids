"""
NetGuard IDS — Model Metrics Page
Displays trained model performance: confusion matrix, ROC curves,
feature importance, and cross-model comparison table.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.dashboard.api_client import fetch_models
from src.dashboard.components.ui import (
    inject_css, page_header, section_header,
    no_data_placeholder, PALETTE, PLOTLY_LAYOUT, ATTACK_COLORS,
)


def render() -> None:
    inject_css()

    page_header(
        "Model Metrics",
        subtitle="PERFORMANCE ANALYSIS · CONFUSION MATRIX · ROC · FEATURE IMPORTANCE",
        icon="🤖",
    )

    # ── Load model registry ──────────────────────────────────
    model_data   = fetch_models()
    models       = model_data.get("models", [])
    active_model = model_data.get("active_model", "none")

    if not models:
        no_data_placeholder(
            "No trained models found.\n"
            "Run: python scripts/train_models.py --dataset nsl-kdd"
        )
        return

    # ── Model selector ───────────────────────────────────────
    section_header("Select Model")
    model_names = [m["name"] for m in models]
    selected = st.selectbox(
        "Model",
        model_names,
        index=model_names.index(active_model) if active_model in model_names else 0,
        key="model_select",
        label_visibility="collapsed",
    )

    selected_model = next((m for m in models if m["name"] == selected), {})

    # ── Model info card ──────────────────────────────────────
    _render_model_info(selected_model, active_model)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Load report file ─────────────────────────────────────
    report = _load_report(selected, model_data)

    if not report:
        st.info(
            f"No evaluation report found for `{selected}`.\n\n"
            "Reports are generated automatically during training. "
            "Run training to generate reports."
        )
        # Show model registry table anyway
        _render_model_comparison(models)
        return

    # ── Summary metrics ──────────────────────────────────────
    section_header("Performance Summary")
    _render_summary_metrics(report)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs for detailed views ──────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Confusion Matrix",
        "📈 ROC Curves",
        "🏆 Feature Importance",
        "📋 Per-Class Metrics",
    ])

    with tab1:
        _render_confusion_matrix(report)

    with tab2:
        _render_roc_curves(report)

    with tab3:
        _render_feature_importance(selected, model_data)

    with tab4:
        _render_per_class_metrics(report)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Model comparison ─────────────────────────────────────
    section_header("Model Comparison")
    _render_model_comparison(models)


# ─────────────────────────────────────────────
# Sub-components
# ─────────────────────────────────────────────

def _render_model_info(model: Dict, active: str) -> None:
    cols = st.columns(5)
    fields = [
        ("Algorithm",    model.get("algorithm", "—")),
        ("Dataset",      model.get("dataset",   "—")),
        ("Features",     str(model.get("n_features") or "—")),
        ("Accuracy",     f"{model.get('accuracy', 0)*100:.2f}%" if model.get("accuracy") else "—"),
        ("F1 Score",     f"{model.get('f1_score', 0)*100:.2f}%" if model.get("f1_score") else "—"),
    ]
    for col, (label, value) in zip(cols, fields):
        with col:
            is_active = (model.get("name") == active)
            border = f"2px solid {PALETTE['accent']}" if is_active else f"1px solid {PALETTE['border']}"
            st.markdown(f"""
            <div style="background:{PALETTE['surface']}; border:{border};
                        border-radius:8px; padding:14px 16px;">
                <div style="font-size:1.1rem; font-weight:700; color:{PALETTE['text']};
                            font-family:'Syne',sans-serif;">{value}</div>
                <div style="font-size:0.7rem; color:{PALETTE['muted']};
                            text-transform:uppercase; letter-spacing:0.1em;
                            margin-top:4px;">{label}</div>
            </div>
            """, unsafe_allow_html=True)


def _render_summary_metrics(report: Dict) -> None:
    metrics = [
        ("Accuracy",       report.get("accuracy", 0),       ">99%"),
        ("F1 (Macro)",     report.get("f1_macro", 0),       ">0.99"),
        ("F1 (Weighted)",  report.get("f1_weighted", 0),    ">0.99"),
        ("Detection Rate", report.get("detection_rate", 0), ">99%"),
        ("False Pos Rate", report.get("false_positive_rate", 0), "<1%"),
        ("Inference/ms",   report.get("inference_ms_per_sample", 0), "<10ms"),
    ]
    cols = st.columns(len(metrics))
    for col, (label, val, target) in zip(cols, metrics):
        with col:
            if "Rate" in label and "False" not in label or "Accuracy" in label or "F1" in label:
                display = f"{val * 100:.2f}%"
                is_good = val > 0.9
            elif "False" in label:
                display = f"{val * 100:.2f}%"
                is_good = val < 0.02
            else:
                display = f"{val:.2f}ms"
                is_good = val < 10

            color  = PALETTE["low"] if is_good else PALETTE["critical"]
            st.markdown(f"""
            <div style="background:{PALETTE['surface']}; border:1px solid {PALETTE['border']};
                        border-top:2px solid {color}; border-radius:8px; padding:14px;">
                <div style="font-size:1.4rem; font-weight:800; color:{PALETTE['text']};
                            font-family:'Syne',sans-serif;">{display}</div>
                <div style="font-size:0.65rem; color:{PALETTE['muted']};
                            text-transform:uppercase; letter-spacing:0.1em;
                            margin-top:4px;">{label}</div>
                <div style="font-size:0.65rem; color:{color}; margin-top:3px;">
                    Target: {target}
                </div>
            </div>
            """, unsafe_allow_html=True)


def _render_confusion_matrix(report: Dict) -> None:
    cm_data = report.get("confusion_matrix")
    labels  = report.get("confusion_matrix_labels", [])
    if not cm_data or not labels:
        no_data_placeholder("No confusion matrix data in report")
        return

    cm = np.array(cm_data)
    cm_norm = cm.astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = cm_norm / row_sums

    view = st.radio(
        "View", ["Normalized (row %)", "Raw counts"],
        horizontal=True, key="cm_view",
    )
    display_cm = cm_norm if "Normalized" in view else cm
    fmt_fn = lambda z: f"{z:.2f}" if "Normalized" in view else f"{int(z):,}"

    text_matrix = [[fmt_fn(display_cm[i][j]) for j in range(len(labels))]
                   for i in range(len(labels))]

    fig = go.Figure(go.Heatmap(
        z=display_cm,
        x=labels, y=labels,
        text=text_matrix,
        texttemplate="%{text}",
        textfont=dict(family="JetBrains Mono", size=12, color="white"),
        colorscale=[
            [0,   "rgba(17,24,39,0.9)"],
            [0.5, "rgba(0,180,220,0.5)"],
            [1,   "rgba(0,212,255,0.95)"],
        ],
        showscale=True,
        hovertemplate=(
            "True: <b>%{y}</b><br>"
            "Predicted: <b>%{x}</b><br>"
            "Value: %{text}<extra></extra>"
        ),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=420,
        xaxis=dict(title="Predicted", color=PALETTE["text"], side="bottom"),
        yaxis=dict(title="True Label", color=PALETTE["text"], autorange="reversed"),
        title=dict(
            text="Confusion Matrix",
            font=dict(family="Syne", size=14, color=PALETTE["text"]),
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_roc_curves(report: Dict) -> None:
    roc_data = report.get("roc", {})
    if not roc_data:
        no_data_placeholder("No ROC data in report")
        return

    fig = go.Figure()
    colors = list(ATTACK_COLORS.values())

    for i, (label, roc) in enumerate(roc_data.items()):
        if label == "macro_auc":
            continue
        fpr = roc.get("fpr", [])
        tpr = roc.get("tpr", [])
        auc = roc.get("auc", 0)
        if not fpr:
            continue
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode="lines",
            name=f"{label} (AUC={auc:.3f})",
            line=dict(color=colors[i % len(colors)], width=2.5),
            hovertemplate=f"<b>{label}</b><br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
        ))

    # Random baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines", name="Random",
        line=dict(color=PALETTE["muted"], dash="dash", width=1),
        showlegend=True,
    ))

    macro_auc = roc_data.get("macro_auc")
    if macro_auc:
        fig.add_annotation(
            x=0.65, y=0.12,
            text=f"Macro AUC = {macro_auc:.4f}",
            showarrow=False,
            font=dict(family="JetBrains Mono", size=13, color=PALETTE["accent"]),
            bgcolor=PALETTE["surface"],
            bordercolor=PALETTE["border"],
            borderwidth=1,
            borderpad=8,
        )

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=460,
        xaxis=dict(
            title="False Positive Rate", range=[0, 1],
            showgrid=True, gridcolor=PALETTE["border"], color=PALETTE["muted"],
        ),
        yaxis=dict(
            title="True Positive Rate", range=[0, 1.02],
            showgrid=True, gridcolor=PALETTE["border"], color=PALETTE["muted"],
        ),
        title=dict(
            text="ROC Curves — One vs. Rest",
            font=dict(family="Syne", size=14, color=PALETTE["text"]),
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_feature_importance(model_name: str, model_data: Dict) -> None:
    """Try to load feature importance from training report."""
    cfg_path = Path("models") / model_data.get("active_model", "ensemble")
    report = _load_report(model_name, model_data)

    # Build from per-class data if no dedicated importance
    if not report:
        no_data_placeholder("Feature importance requires a training report")
        return

    # Use per-class precision as a proxy if no importance data
    per_class = report.get("per_class", {})
    if not per_class:
        no_data_placeholder("No per-class data available for importance proxy")
        return

    # Show Detection Rate per class as a proxy
    labels = list(per_class.keys())
    drs    = [per_class[l].get("detection_rate", 0) for l in labels]
    fprs   = [per_class[l].get("false_positive_rate", 0) for l in labels]
    f1s    = [per_class[l].get("f1_score", 0) for l in labels]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=drs,
        name="Detection Rate",
        marker_color=PALETTE["low"],
        opacity=0.85,
    ))
    fig.add_trace(go.Bar(
        x=labels, y=fprs,
        name="False Positive Rate",
        marker_color=PALETTE["critical"],
        opacity=0.85,
    ))
    fig.add_trace(go.Bar(
        x=labels, y=f1s,
        name="F1 Score",
        marker_color=PALETTE["accent"],
        opacity=0.85,
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=360,
        barmode="group",
        xaxis=dict(color=PALETTE["text"]),
        yaxis=dict(
            title="Score (0–1)",
            showgrid=True, gridcolor=PALETTE["border"], color=PALETTE["muted"],
            range=[0, 1.05],
        ),
        title=dict(
            text="Per-Class Detection Rate · FPR · F1",
            font=dict(family="Syne", size=14, color=PALETTE["text"]),
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_per_class_metrics(report: Dict) -> None:
    per_class = report.get("per_class", {})
    if not per_class:
        no_data_placeholder("No per-class metrics in report")
        return

    rows = []
    for cls, m in per_class.items():
        rows.append({
            "Class":           cls,
            "N Samples":       f"{m.get('n_samples', 0):,}",
            "True Positives":  f"{m.get('true_positives', 0):,}",
            "False Positives": f"{m.get('false_positives', 0):,}",
            "False Negatives": f"{m.get('false_negatives', 0):,}",
            "Precision":       f"{m.get('precision', 0):.4f}",
            "Recall":          f"{m.get('recall', 0):.4f}",
            "F1 Score":        f"{m.get('f1_score', 0):.4f}",
            "Det. Rate":       f"{m.get('detection_rate', 0):.4f}",
            "FP Rate":         f"{m.get('false_positive_rate', 0):.4f}",
        })

    df = pd.DataFrame(rows)
    st.dataframe(
        df, use_container_width=True, hide_index=True,
        height=min(400, 60 + len(df) * 40),
        column_config={
            "Class": st.column_config.TextColumn(width="medium"),
            "F1 Score": st.column_config.TextColumn(width="small"),
        },
    )

    st.markdown(f"""
    <div style="color:{PALETTE['muted']}; font-size:0.75rem; margin-top:8px;
                font-family:'JetBrains Mono',monospace;">
        {report.get('classification_report', '')}
    </div>
    """, unsafe_allow_html=True)


def _render_model_comparison(models: List[Dict]) -> None:
    if not models:
        no_data_placeholder("No model data available")
        return

    rows = []
    for m in models:
        rows.append({
            "Model":     "★ " + m["name"] if m.get("is_active") else m["name"],
            "Algorithm": m.get("algorithm", "—"),
            "Dataset":   m.get("dataset",   "—"),
            "Accuracy":  f"{m.get('accuracy', 0) * 100:.2f}%" if m.get("accuracy") else "—",
            "F1 Score":  f"{m.get('f1_score', 0) * 100:.2f}%" if m.get("f1_score") else "—",
            "Features":  str(m.get("n_features") or "—"),
            "Trained":   (m.get("training_date") or "—")[:16],
            "Active":    "✅" if m.get("is_active") else "",
        })

    df = pd.DataFrame(rows)
    st.dataframe(
        df, use_container_width=True, hide_index=True,
        height=min(300, 60 + len(df) * 40),
    )


def _load_report(model_name: str, model_data: Dict) -> Optional[Dict]:
    """Try to load the JSON evaluation report from disk."""
    models = model_data.get("models", [])
    model_info = next((m for m in models if m["name"] == model_name), {})
    model_path = model_info.get("model_path", "")

    if model_path:
        report_dir = Path(model_path).parent / "reports"
        report_file = report_dir / f"{model_name}_metrics.json"
        if report_file.exists():
            try:
                with open(report_file) as f:
                    return json.load(f)
            except Exception:
                pass

    # Fallback: check common paths
    for base in ["models", "models/nsl-kdd", "models/cicids2017", "models/unsw-nb15"]:
        for subdir in ["reports", ""]:
            candidate = Path(base) / subdir / f"{model_name}_metrics.json"
            if candidate.exists():
                try:
                    with open(candidate) as f:
                        return json.load(f)
                except Exception:
                    pass
    return None

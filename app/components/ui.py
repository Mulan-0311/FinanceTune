"""Shared UI shell, styles and small components for the FinanceTune dashboard."""

from __future__ import annotations

import html
from datetime import datetime, timezone

import streamlit as st

from src.services import experiments as experiment_service
from src.utils.config import DB_PATH

PALETTE = {
    "navy950": "#101828",
    "navy900": "#172033",
    "navy800": "#243149",
    "blue600": "#2563EB",
    "blue100": "#DBEAFE",
    "white": "#FFFFFF",
    "gray50": "#F8FAFC",
    "gray100": "#F1F5F9",
    "gray200": "#E2E8F0",
    "gray400": "#94A3B8",
    "gray600": "#475569",
    "gray800": "#1E293B",
    "success": "#16A34A",
    "warning": "#D97706",
    "error": "#DC2626",
    "info": "#0284C7",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #1E293B;
}
.stApp { background: #F8FAFC; }
code, pre, .stCode, textarea { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }

header[data-testid="stHeader"] { background: rgba(248,250,252,0.85); }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; padding-left: 2.5rem; padding-right: 2.5rem; max-width: 1180px; }

section[data-testid="stSidebar"] {
    background: #101828;
    width: 248px !important;
    min-width: 248px !important;
    border-right: 1px solid #243149;
}
section[data-testid="stSidebar"] * { color: #E2E8F0; }
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg { fill: #94A3B8; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 8px 12px; border-radius: 8px; font-size: 14px; font-weight: 500;
    width: 100%; color: #CBD5E1; transition: background 120ms ease;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #243149; color: #FFFFFF; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #2563EB; color: #FFFFFF;
}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {
    outline: 2px solid #93C5FD; outline-offset: 2px;
}

.ft-brand { display:flex; align-items:center; gap:10px; padding: 4px 4px 12px; }
.ft-brand-mark {
    width: 34px; height: 34px; border-radius: 9px; background:#2563EB;
    display:flex; align-items:center; justify-content:center;
    font-weight:700; font-size:15px; color:#FFFFFF;
}
.ft-brand-name { font-size:16px; font-weight:600; color:#FFFFFF; line-height:1.1; }
.ft-brand-sub { font-size:11px; color:#94A3B8; letter-spacing:.04em; text-transform:uppercase; }

.ft-page-head { display:flex; justify-content:space-between; align-items:flex-start; gap:24px; margin-bottom: 20px; }
.ft-title { font-size:26px; font-weight:600; color:#101828; margin:0; letter-spacing:-0.01em; }
.ft-subtitle { font-size:14px; color:#475569; margin:6px 0 0; max-width: 760px; }
.ft-meta { font-size:12px; color:#64748B; margin-top:10px; line-height:1.5; }

.ft-card {
    background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px;
    padding:16px 18px; margin-bottom:12px;
}
.ft-section-title { font-size:17px; font-weight:600; color:#101828; margin: 4px 0 2px; }
.ft-section-help { font-size:13px; color:#64748B; margin: 0 0 10px; }

.ft-metric-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:12px; margin-bottom:16px; }
.ft-metric {
    background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; padding:14px 16px;
}
.ft-metric-label { font-size:12px; font-weight:600; letter-spacing:.03em; text-transform:uppercase; color:#64748B; }
.ft-metric-value { font-size:26px; font-weight:600; color:#101828; line-height:1.25; margin-top:4px; font-variant-numeric: tabular-nums; }
.ft-metric-help { font-size:12px; color:#64748B; margin-top:2px; }

.ft-badge {
    display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px;
    font-size:12px; font-weight:600; border:1px solid transparent; line-height:1.6;
}
.ft-badge::before { content:''; width:7px; height:7px; border-radius:50%; background: currentColor; }
.ft-badge--success { background:#DCFCE7; color:#15803D; border-color:#BBF7D0; }
.ft-badge--warning { background:#FEF3C7; color:#B45309; border-color:#FDE68A; }
.ft-badge--error { background:#FEE2E2; color:#B91C1C; border-color:#FECACA; }
.ft-badge--info { background:#DBEAFE; color:#1D4ED8; border-color:#BFDBFE; }
.ft-badge--neutral { background:#F1F5F9; color:#475569; border-color:#E2E8F0; }

.ft-empty {
    background:#FFFFFF; border:1px dashed #CBD5E1; border-radius:12px;
    padding:28px 24px; text-align:left;
}
.ft-empty-title { font-size:15px; font-weight:600; color:#1E293B; margin-bottom:4px; }
.ft-empty-text { font-size:13px; color:#64748B; }

.ft-note { font-size:13px; color:#475569; background:#F1F5F9; border-left:3px solid #94A3B8; padding:10px 14px; border-radius:6px; }
.ft-note--info { background:#EFF6FF; border-left-color:#2563EB; }
.ft-note--warning { background:#FFFBEB; border-left-color:#D97706; }
.ft-note--error { background:#FEF2F2; border-left-color:#DC2626; }

.ft-code { font-family:'JetBrains Mono', monospace; font-size:12px; background:#F8FAFC; border:1px solid #E2E8F0;
    border-radius:8px; padding:10px 12px; white-space:pre-wrap; color:#1E293B; }
.ft-sidebar-foot { font-size:11px; color:#94A3B8; border-top:1px solid #243149; padding-top:12px; margin-top:16px; line-height:1.7; word-break:break-all; }
.ft-sidebar-foot strong { color:#E2E8F0; font-weight:600; }

div[data-testid="stMetricValue"] { font-size: 24px; }
.stButton > button, .stDownloadButton > button {
    border-radius:8px; font-weight:600; font-size:14px; padding:8px 14px; min-height:38px;
}
.stButton > button[kind="primary"] { background:#2563EB; border-color:#2563EB; }
.stButton > button[kind="primary"]:hover { background:#1D4ED8; border-color:#1D4ED8; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
    outline:2px solid #2563EB; outline-offset:2px;
}
div[data-testid="stFileUploader"] section { border-radius:8px; }
.stTabs [data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid #E2E8F0; }
.stTabs [data-baseweb="tab"] { font-size:14px; font-weight:500; padding:8px 14px; }
.stTabs [aria-selected="true"] { color:#2563EB; }
hr { border-color:#E2E8F0; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.sidebar.markdown(
        """
        <div class="ft-brand">
          <div class="ft-brand-mark">FT</div>
          <div>
            <div class="ft-brand-name">FinanceTune</div>
            <div class="ft-brand-sub">Fine-tuning workspace</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_footer(extra: str = "") -> None:
    st.sidebar.markdown(
        f"""
        <div class="ft-sidebar-foot">
          <strong>Storage</strong><br>{html.escape(str(DB_PATH))}<br>
          <strong>Training</strong><br>External GPU run, imported results
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, meta: str = "") -> None:
    meta_html = f'<div class="ft-meta">{html.escape(meta)}</div>' if meta else ""
    st.markdown(
        f"""
        <div class="ft-page-head">
          <div>
            <h1 class="ft-title">{html.escape(title)}</h1>
            <p class="ft-subtitle">{html.escape(subtitle)}</p>
            {meta_html}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, help_text: str = "") -> None:
    st.markdown(
        f'<div class="ft-section-title">{html.escape(title)}</div>'
        + (
            f'<p class="ft-section-help">{html.escape(help_text)}</p>'
            if help_text
            else ""
        ),
        unsafe_allow_html=True,
    )


def metric_cards(items: list[dict]) -> None:
    """items: [{label, value, help}]"""
    cells = []
    for item in items:
        cells.append(f"""<div class="ft-metric">
              <div class="ft-metric-label">{html.escape(str(item.get('label','')))}</div>
              <div class="ft-metric-value">{html.escape(str(item.get('value','—')))}</div>
              <div class="ft-metric-help">{html.escape(str(item.get('help','')))}</div>
            </div>""")
    st.markdown(
        f'<div class="ft-metric-grid">{"".join(cells)}</div>', unsafe_allow_html=True
    )


_BADGE_CLASS = {
    "success": "success",
    "completed": "success",
    "imported": "info",
    "configured": "info",
    "evaluated": "success",
    "training_imported": "info",
    "warning": "warning",
    "stale": "warning",
    "unknown": "neutral",
    "draft": "neutral",
    "failed": "error",
    "error": "error",
    "improved": "success",
    "regressed": "error",
    "mixed": "warning",
    "no_change": "neutral",
}


def status_badge(label: str, tone: str | None = None) -> str:
    key = (tone or label).strip().lower().replace(" ", "_")
    css = _BADGE_CLASS.get(key, "neutral")
    return f'<span class="ft-badge ft-badge--{css}">{html.escape(label)}</span>'


def badge_html(label: str, tone: str | None = None) -> str:
    return status_badge(label, tone)


def empty_state(title: str, text: str) -> None:
    st.markdown(
        f"""
        <div class="ft-empty">
          <div class="ft-empty-title">{html.escape(title)}</div>
          <div class="ft-empty-text">{html.escape(text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def note(text: str, tone: str = "info") -> None:
    st.markdown(
        f'<div class="ft-note ft-note--{tone}">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def code_block(text: str) -> None:
    st.markdown(
        f'<div class="ft-code">{html.escape(text)}</div>', unsafe_allow_html=True
    )


def experiment_picker(
    key: str, empty_text: str = "Create an experiment first."
) -> dict | None:
    experiments = experiment_service.list_experiments()
    if not experiments:
        empty_state("No experiments yet", empty_text)
        return None
    labels = {
        f"{item['id']} · {item['model']['name']} · {item['dataset_name']}": item
        for item in experiments
    }
    choice = st.selectbox("Experiment", list(labels), key=key)
    return labels[choice]


def fmt_time(value: str | None) -> str:
    if not value:
        return "—"
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return value


def pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def experiment_status(experiment: dict) -> str:
    return status_badge(
        experiment.get("status", "configured").replace("_", " ").title(),
        experiment.get("status"),
    )

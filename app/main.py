"""FinanceTune Streamlit dashboard entry point.

Run with:  streamlit run app/main.py --server.port 3000
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.components import ui
from app.views import (
    dashboard,
    datasets,
    evaluation,
    experiments,
    export,
    playground,
    training,
)
from src.db import init_db
from src.utils.config import ensure_dirs

PAGES = {
    "Dashboard": dashboard,
    "Datasets": datasets,
    "Experiments": experiments,
    "Training": training,
    "Evaluation": evaluation,
    "Model Playground": playground,
    "Model Export": export,
}


def main() -> None:
    st.set_page_config(
        page_title="FinanceTune",
        page_icon="◎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_db()
    ensure_dirs()
    ui.inject_css()
    ui.sidebar_brand()
    page = st.sidebar.radio(
        "Navigation", list(PAGES), key="nav", label_visibility="collapsed"
    )
    st.sidebar.markdown(
        '<div style="font-size:11px;color:#94A3B8;padding:10px 12px;">'
        "Settings · planned</div>",
        unsafe_allow_html=True,
    )
    ui.sidebar_footer()
    PAGES[page].render()


main()

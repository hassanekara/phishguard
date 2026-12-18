"""PhishGuard: URL threat classification platform.

Run from the project root (venv active):
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for p in (str(ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ui  # noqa: E402

st.set_page_config(page_title="PhishGuard", page_icon=":material/shield:", layout="wide",
                   initial_sidebar_state="expanded")
ui.apply_theme()

VIEWS = APP_DIR / "views"
pages = {
    "Monitor": [
        st.Page(VIEWS / "overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
        st.Page(VIEWS / "analyzer.py", title="URL Analyzer", icon=":material/travel_explore:", url_path="analyzer"),
        st.Page(VIEWS / "explain.py", title="Explainable AI", icon=":material/insights:", url_path="explain"),
    ],
    "Model": [
        st.Page(VIEWS / "dataset.py", title="Dataset Explorer", icon=":material/table_view:", url_path="dataset"),
        st.Page(VIEWS / "training.py", title="Training & Evaluation", icon=":material/model_training:",
                url_path="training"),
    ],
    "Adversarial": [
        st.Page(VIEWS / "redteam.py", title="Red Team Lab", icon=":material/bug_report:", url_path="redteam"),
        st.Page(VIEWS / "defense.py", title="Defensive Lab", icon=":material/shield:", url_path="defense"),
    ],
}

st.logo(str(APP_DIR / "static" / "logo.svg"), size="large")
nav = st.navigation(pages, position="sidebar")
ui.sidebar_status()
nav.run()

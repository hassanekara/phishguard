"""Shared UI layer for PhishGuard: theme, cached loaders and small components.

Every page imports this module. Loaders read the real artifacts produced by
the pipeline (models/, reports/, data/processed/) and return None when an
artifact is missing, so pages can show the command that creates it.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.history import History  # noqa: E402

COLORS = config.CLASS_COLORS
ACCENT = "#6b9bd8"
MUTED = "#8b9096"
GRID = "#26282c"
TEXT = "#e3e4e6"
MODEL_LABELS = {"defended": "Defended model", "base": "Base model"}

CSS = """
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px;}
  h1 {font-size: 1.3rem !important; font-weight: 600 !important; letter-spacing: -.005em;
      padding: 0 0 .1rem 0 !important;}
  h2 {font-size: 1.05rem !important; font-weight: 600 !important;}
  h3 {font-size: .95rem !important; font-weight: 600 !important; margin: 1.4rem 0 .4rem !important;
      padding: 0 !important; color: #d6d7d9;}
  p, li {font-size: .9rem;}
  [data-testid="stSidebar"] {background: #0d0e10; border-right: 1px solid #1f2124;}
  [data-testid="stSidebarHeader"] img {height: 1.75rem !important;}
  [data-testid="stSidebarNav"] a span {font-size: .88rem;}
  [data-testid="stCaptionContainer"] {color: #8b9096;}
  .pg-sub {color: #8b9096; font-size: .86rem; margin: -.2rem 0 1.2rem 0; max-width: 820px; line-height: 1.5;}
  .pg-muted {color: #8b9096; font-size: .82rem;}
  .pg-mono {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .82rem;
            color: #c9cacc; word-break: break-all;}
  .pg-brand {font-size: 1.02rem; font-weight: 650; color: #e3e4e6; letter-spacing: .01em;}
  .pg-brand span {color: #6b9bd8;}
  .pg-kpis {display: grid; border-top: 1px solid #26282c; border-bottom: 1px solid #26282c;
            margin: .3rem 0 1.1rem 0;}
  .pg-kpi {padding: .75rem 1rem .8rem 0;}
  .pg-kpi + .pg-kpi {border-left: 1px solid #26282c; padding-left: 1rem;}
  .pg-kpi-label {color: #8b9096; font-size: .74rem; text-transform: uppercase; letter-spacing: .06em;}
  .pg-kpi-value {font-size: 1.45rem; font-weight: 600; color: #e3e4e6; margin-top: .15rem;
                 font-variant-numeric: tabular-nums;}
  .pg-kpi-note {color: #8b9096; font-size: .76rem; margin-top: .1rem;}
  .pg-verdict {display: inline-block; font-size: .78rem; font-weight: 600; letter-spacing: .06em;
               text-transform: uppercase; padding: .12rem .55rem; border-radius: 3px; border: 1px solid;}
  .pg-bar-row {display: flex; align-items: center; gap: .7rem; margin: .32rem 0; font-size: .84rem;}
  .pg-bar-label {width: 92px; color: #c9cacc;}
  .pg-bar-track {flex: 1; background: #1d1f22; height: 8px; border-radius: 2px;}
  .pg-bar-fill {height: 8px; border-radius: 2px;}
  .pg-bar-value {width: 56px; text-align: right; color: #c9cacc; font-variant-numeric: tabular-nums;}
  .pg-note {border-left: 2px solid #3a3d42; padding: .2rem 0 .2rem .8rem; color: #a9abaf;
            font-size: .85rem; margin: .6rem 0;}
  .pg-status {font-size: .78rem; color: #8b9096; line-height: 1.7;}
  .pg-dot {display: inline-block; width: 6px; height: 6px; border-radius: 50%; margin-right: .45rem;
           vertical-align: middle;}
  div[data-testid="stForm"] {border: none; padding: 0;}
  .stTabs [data-baseweb="tab-list"] {gap: 1.4rem;}
  .stTabs [data-baseweb="tab"] {font-size: .86rem; padding-left: 0; padding-right: 0;}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------
def header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="pg-sub">{subtitle}</div>', unsafe_allow_html=True)


def kpis(items: list[tuple]) -> None:
    """items: (label, value) or (label, value, note)."""
    cells = []
    for item in items:
        label, value, note = (item + ("",))[:3]
        cells.append(f'<div class="pg-kpi"><div class="pg-kpi-label">{html.escape(str(label))}</div>'
                     f'<div class="pg-kpi-value">{html.escape(str(value))}</div>'
                     f'<div class="pg-kpi-note">{html.escape(str(note))}</div></div>')
    st.markdown(f'<div class="pg-kpis" style="grid-template-columns: repeat({len(items)}, 1fr)">'
                + "".join(cells) + "</div>", unsafe_allow_html=True)


def verdict(cls: str) -> str:
    c = COLORS.get(cls, MUTED)
    return f'<span class="pg-verdict" style="color:{c}; border-color:{c}55">{html.escape(cls)}</span>'


def prob_bars(probs: dict) -> str:
    rows = []
    for cls, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        rows.append(f'<div class="pg-bar-row"><span class="pg-bar-label">{cls}</span>'
                    f'<div class="pg-bar-track"><div class="pg-bar-fill" style="width:{p * 100:.1f}%;'
                    f'background:{COLORS[cls]}"></div></div><span class="pg-bar-value">{p:.1%}</span></div>')
    return "".join(rows)


def note(text: str) -> None:
    st.markdown(f'<div class="pg-note">{text}</div>', unsafe_allow_html=True)


def mono(text: str) -> None:
    st.markdown(f'<div class="pg-mono">{html.escape(text)}</div>', unsafe_allow_html=True)


def missing(what: str, command: str) -> None:
    st.info(f"{what} not found. Create it from the project folder with:\n\n`{command}`")


def pct(v, digits: int = 1) -> str:
    return "n/a" if v is None else f"{v:.{digits}%}"


def color_verdicts(df: pd.DataFrame, column: str = "verdict"):
    return df.style.map(lambda v: f"color: {COLORS.get(v, TEXT)}", subset=[column])


# --------------------------------------------------------------------------
# Charts (Altair, transparent background, muted axes)
# --------------------------------------------------------------------------
def _axis(**kw):
    return alt.Axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID, tickColor=GRID, **kw)


def finish(chart: alt.Chart, height: int | None = None) -> alt.Chart:
    if height:
        chart = chart.properties(height=height)
    return (chart.configure(background="transparent").configure_view(strokeWidth=0)
            .configure_legend(labelColor=MUTED, titleColor=MUTED, orient="bottom")
            .configure_axis(labelFontSize=11, titleFontSize=11))


def hbar(df: pd.DataFrame, x: str, y: str, color: str = ACCENT, x_title: str = "", fmt: str = ".3f",
         sort=None) -> alt.Chart:
    return finish(alt.Chart(df).mark_bar(color=color, height=13).encode(
        x=alt.X(f"{x}:Q", title=x_title, axis=_axis()),
        y=alt.Y(f"{y}:N", sort=sort or "-x", title=None, axis=_axis(grid=False, labelLimit=260)),
        tooltip=[y, alt.Tooltip(f"{x}:Q", format=fmt)]), height=max(120, 24 * len(df)))


def confusion_chart(cm: list[list[int]], normalise: bool = True) -> alt.Chart:
    cmf = pd.DataFrame(cm, index=config.CLASSES, columns=config.CLASSES)
    share = cmf.div(cmf.sum(axis=1).replace(0, 1), axis=0)
    long = share.reset_index().melt(id_vars="index", var_name="predicted", value_name="share")
    long["count"] = cmf.reset_index().melt(id_vars="index")["value"].to_numpy()
    long = long.rename(columns={"index": "true"})
    long["label"] = long["share"].map(lambda v: f"{v:.1%}") if normalise else long["count"].map(lambda v: f"{v:,}")
    base = alt.Chart(long).encode(
        x=alt.X("predicted:N", sort=config.CLASSES, title="predicted", axis=_axis(labelAngle=0, grid=False)),
        y=alt.Y("true:N", sort=config.CLASSES, title="true", axis=_axis(grid=False)))
    heat = base.mark_rect(stroke="#111214", strokeWidth=2).encode(
        color=alt.Color("share:Q", scale=alt.Scale(range=["#17191c", "#5d7fa8"], domain=[0, 1]), legend=None),
        tooltip=["true", "predicted", alt.Tooltip("share:Q", format=".1%"), alt.Tooltip("count:Q", format=",")])
    text = base.mark_text(fontSize=11).encode(
        text="label:N", color=alt.condition("datum.share > 0.55", alt.value("#0d0e10"), alt.value("#d6d7d9")))
    return finish(heat + text, height=280)


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime: float):
    return json.loads(Path(path).read_text())


def load_json(name: str):
    path = config.REPORTS_DIR / name
    if not path.exists():
        return None
    try:
        return _read_json(str(path), _mtime(path))
    except json.JSONDecodeError:
        st.warning(f"{name} is not valid JSON; re-run the step that writes it.")
        return None


@st.cache_resource(show_spinner="Loading models...")
def load_models() -> dict:
    from src.predict import URLAnalyzer
    out = {}
    if config.DEFENDED_MODEL_FILE.exists():
        out["defended"] = URLAnalyzer(config.DEFENDED_MODEL_FILE, config.DEFENDED_MODEL_META)
    if config.MODEL_FILE.exists():
        out["base"] = URLAnalyzer(config.MODEL_FILE, config.MODEL_META)
    return out


def require_models() -> dict:
    models = load_models()
    if not models:
        missing("Trained models", "python -m src.train && python -m src.redteam.defenses")
        st.stop()
    return models


@st.cache_resource(show_spinner="Loading feature table (560K URLs)...")
def load_features() -> pd.DataFrame | None:
    if not config.FEATURES_PARQUET.exists():
        return None
    return pd.read_parquet(config.FEATURES_PARQUET)


@st.cache_resource(show_spinner="Loading cleaned dataset...")
def load_clean_urls() -> pd.DataFrame | None:
    if not config.CLEAN_PARQUET.exists():
        return None
    return pd.read_parquet(config.CLEAN_PARQUET, columns=["url", "label", "split_group", "registered_domain"])


@st.cache_resource
def history() -> History:
    return History()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
def sidebar_status() -> None:
    models = load_models()
    meta = models["defended"].meta if "defended" in models else {}
    checks = [
        ("Dataset", config.CLEAN_PARQUET.exists()),
        ("Features", config.FEATURES_PARQUET.exists()),
        ("Models", bool(models)),
        ("Red Team results", (config.REPORTS_DIR / "redteam_comparison.json").exists()),
    ]
    from src.llm_explainer import credentials_available
    rows = "".join(
        f'<div><span class="pg-dot" style="background:{"#3fb950" if ok else "#5c6066"}"></span>{name}</div>'
        for name, ok in checks)
    llm = credentials_available()
    rows += (f'<div><span class="pg-dot" style="background:{"#3fb950" if llm else "#5c6066"}"></span>'
             f'LLM {"connected" if llm else "off (template mode)"}</div>')
    thr = meta.get("phishing_threshold")
    st.sidebar.markdown(
        f'<div class="pg-muted" style="margin:.2rem 0 .35rem;text-transform:uppercase;letter-spacing:.06em;font-size:.7rem">System status</div><div class="pg-status">{rows}<div style="margin-top:.6rem">Model: LightGBM, '
        f'{len(meta.get("features", []))} features'
        + (f", phishing threshold {thr}" if thr else "") + "</div>"
        '<div>URLs are analysed as text, never opened.</div></div>', unsafe_allow_html=True)

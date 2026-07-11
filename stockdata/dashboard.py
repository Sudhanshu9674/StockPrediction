"""
Interactive Stock Analysis Dashboard
Run: streamlit run stockdata/dashboard.py
"""
import logging
import random
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
from io import StringIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests as _requests
import streamlit as st
import yfinance as yf

# ── yfinance rate-limit helpers ──────────────────────────────────────────────
_YF_MAX_RETRIES = 3
_YF_BACKOFF_BASE = 2.0           # exponential backoff multiplier


def _yf_session():
    """Shared curl_cffi Chrome session (the Yahoo 429 fix). Using it on the
    Summary/history fetches means they're far more reliable and don't need the
    slow defensive sleeps — the main reason the first load felt sluggish."""
    try:
        from data_source import _get_yf_session
        return _get_yf_session()
    except Exception:
        return None


def _yf_ticker(ticker_str: str):
    sess = _yf_session()
    return yf.Ticker(ticker_str, session=sess) if sess is not None else yf.Ticker(ticker_str)


@st.cache_resource(show_spinner=False)
def _warm_yf_crumb() -> bool:
    """Prime the shared session's Yahoo crumb/cookie exactly once per app run so
    concurrent fetches don't each try to bootstrap it (the 401 "Invalid Crumb"
    race). Cached as a resource → runs a single time, then is a no-op."""
    try:
        _yf_ticker("AAPL").fast_info
    except Exception:
        pass
    return True


@contextmanager
def tab_timer(label: str):
    """Show an animated spinner + 'Loading…' badge while a view's data loads,
    then replace the badge with the elapsed time ('✅ … loaded in X.XXs'). Wrap a
    view's load body with this so you can see how long each view takes."""
    t0 = time.perf_counter()
    badge = st.empty()
    badge.markdown(
        f"<div class='sp-timer sp-timer-load'>⏳ Loading {label}…</div>",
        unsafe_allow_html=True,
    )
    ok = True
    try:
        with st.spinner(f"Loading {label}…"):
            yield
    except Exception:
        ok = False
        raise
    finally:
        dt = time.perf_counter() - t0
        if ok:
            badge.markdown(
                f"<div class='sp-timer sp-timer-done'>✅ {label} loaded in {dt:.2f}s</div>",
                unsafe_allow_html=True,
            )
        else:
            badge.markdown(
                f"<div class='sp-timer sp-timer-fail'>⚠️ {label} failed after {dt:.2f}s</div>",
                unsafe_allow_html=True,
            )


def yf_history_safe(ticker_str: str, **kwargs):
    """Fetch yf.Ticker(ticker).history(**kwargs) with retry on 429 / transient errors.

    Uses the shared Chrome session and only sleeps *after* a rate-limit error
    (not before every call), so warm requests are fast.
    """
    for attempt in range(_YF_MAX_RETRIES):
        try:
            tk = _yf_ticker(ticker_str)
            data = tk.history(**kwargs)
            return tk, data
        except Exception as exc:
            msg = str(exc).lower()
            if "429" in msg or "too many" in msg or "rate" in msg:
                wait = _YF_BACKOFF_BASE ** (attempt + 1) + random.uniform(0, 1)
                time.sleep(wait)
            else:
                raise
    # last-ditch attempt without retry guard
    tk = _yf_ticker(ticker_str)
    return tk, tk.history(**kwargs)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import STOCK_CATEGORIES, STOCK_SYMBOLS
from market_hours import (
    AFTERHOURS_CLOSE,
    PREMARKET_OPEN,
    REGULAR_OPEN,
    get_market_status,
)
from dashboard_utils import (
    merge_resource_urls,
    normalize_congress_pressure,
    validate_selected_symbols,
)
from prediction._shared import apply_momentum_overlay, compute_momentum
from top_stocks import (
    SP500_WIKI_URL,
    load_sp500_universe,
    screen_top_stocks,
)

st.set_page_config(
    page_title="Stock Prediction Pro",
    page_icon="\U0001f4c8",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "### 📈 Stock Prediction Pro\nML-powered stock analysis dashboard.\n\nSee **Resources Used** in the sidebar for data sources."},
)

# ── Theme: Day (light) · Night (dark) · Hybrid (dark sidebar + light content) ──
# Read the choice from session_state up front so the CSS below reflects it; the
# picker (keyed "sp_theme") lives in the sidebar and re-runs the app on change.
_THEME = st.session_state.setdefault("sp_theme", "Day")


def _theme_css(theme: str) -> str:
    """Return a <style> block overriding the design tokens for the chosen theme.
    Day is the base (no override); Night recolors surfaces dark; Hybrid keeps a
    light content area with a dark sidebar."""
    if theme == "Night":
        return """
<style>
:root {
  --sp-primary:#818cf8; --sp-primary-dark:#6366f1; --sp-accent:#22d3ee;
  --sp-bg:#12141c; --sp-card:#1b1e29; --sp-border:#2b2f3d;
  --sp-text:#e6e8ef; --sp-muted:#9aa3b2;
}
.stApp, [data-testid="stAppViewContainer"] { background:#0e1016; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#161923; }
.stApp, .stMarkdown, p, li, label, [data-testid="stMarkdownContainer"] { color:var(--sp-text); }
h1,h2,h3,h4,h5 { color:#f3f4f7 !important; }
[data-testid="stMetric"] { background:var(--sp-card); }
[data-testid="stMetricValue"] { color:#f5f6fa !important; }
[data-baseweb="select"]>div, .stTextInput input, .stNumberInput input,
[data-baseweb="input"], [data-baseweb="popover"], [data-baseweb="menu"] {
  background:#232735 !important; color:var(--sp-text) !important; border-color:var(--sp-border) !important;
}
[data-testid="stExpander"] summary { color:var(--sp-text) !important; }
[data-testid="stAlert"] { background:#1b1e29; }
</style>"""
    if theme == "Hybrid":
        return """
<style>
[data-testid="stSidebar"] { background:#151827; }
[data-testid="stSidebar"] * { color:#e6e8ef; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color:#c7d2fe !important; }
[data-testid="stSidebar"] [data-baseweb="select"]>div,
[data-testid="stSidebar"] .stTextInput input, [data-testid="stSidebar"] .stNumberInput input {
  background:#20243400 !important; border-color:#2b2f3d !important; color:#e6e8ef !important;
}
[data-testid="stSidebar"] hr { border-color:#2b2f3d; }
</style>"""
    return ""


st.markdown("""
<style>
:root {
  --sp-primary:#6366f1; --sp-primary-dark:#4f46e5;
  --sp-accent:#22d3ee; --sp-bg:#f6f7fb; --sp-card:#ffffff;
  --sp-border:#e6e8ef; --sp-text:#1e2233; --sp-muted:#6b7280;
}
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
.stApp { background: var(--sp-bg); }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1400px; }

/* ── Hero header ─────────────────────────────────────────── */
.sp-hero {
  background: linear-gradient(120deg, var(--sp-primary-dark) 0%, var(--sp-primary) 45%, var(--sp-accent) 130%);
  border-radius: 18px; padding: 22px 28px; margin-bottom: 20px;
  box-shadow: 0 10px 30px -12px rgba(79,70,229,.55);
  display:flex; align-items:center; gap:16px;
}
.sp-hero h1 { color:#fff; font-size:1.7rem; font-weight:800; margin:0; letter-spacing:-.5px; }
.sp-hero p  { color:rgba(255,255,255,.85); margin:.25rem 0 0; font-size:.9rem; }
.sp-hero .sp-logo { font-size:2.4rem; line-height:1; }

/* ── Tabs → pill style ───────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] { gap:6px; flex-wrap:wrap; background:transparent; border-bottom:none; }
.stTabs [data-baseweb="tab"] {
  padding:9px 16px; border-radius:10px; background:var(--sp-card);
  border:1px solid var(--sp-border); font-weight:600; font-size:.86rem;
  color:var(--sp-muted); transition:all .15s ease;
}
.stTabs [data-baseweb="tab"]:hover { border-color:var(--sp-primary); color:var(--sp-primary); }
.stTabs [aria-selected="true"] {
  background:linear-gradient(120deg,var(--sp-primary-dark),var(--sp-primary)) !important;
  color:#fff !important; border-color:transparent !important;
  box-shadow:0 6px 16px -8px rgba(79,70,229,.7);
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* ── Metric cards ────────────────────────────────────────── */
[data-testid="stMetric"] {
  background:var(--sp-card); border:1px solid var(--sp-border);
  border-radius:14px; padding:14px 18px;
  box-shadow:0 2px 8px -4px rgba(30,34,51,.08);
}
[data-testid="stMetricLabel"] p { font-weight:600; color:var(--sp-muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.4px; }
[data-testid="stMetricValue"] { font-weight:800; color:var(--sp-text); }

/* ── Buttons ─────────────────────────────────────────────── */
.stButton>button {
  border-radius:10px; font-weight:600; border:1px solid var(--sp-border);
  background:linear-gradient(120deg,var(--sp-primary-dark),var(--sp-primary));
  color:#fff; transition:all .15s ease;
}
.stButton>button:hover { filter:brightness(1.07); border-color:transparent; box-shadow:0 6px 16px -8px rgba(79,70,229,.7); }

/* ── Dataframes / expanders ──────────────────────────────── */
[data-testid="stDataFrame"] { border-radius:12px; overflow:hidden; border:1px solid var(--sp-border); }
[data-testid="stExpander"] { border-radius:12px; border:1px solid var(--sp-border); background:var(--sp-card); box-shadow:0 1px 3px -1px rgba(30,34,51,.06); }
[data-testid="stExpander"] summary { font-weight:600; }
h2, h3 { font-weight:700; letter-spacing:-.3px; color:var(--sp-text); }
h2 { font-size:1.35rem; } h3 { font-size:1.1rem; }

/* ── Alerts (info / warning / success) → softer, rounded ──── */
[data-testid="stAlert"] { border-radius:12px; border:1px solid var(--sp-border); }

/* ── Sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"] { background:var(--sp-card); border-right:1px solid var(--sp-border); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color:var(--sp-primary-dark); }
[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] h2 { font-size:1.15rem; }
[data-testid="stSidebar"] hr { margin:.6rem 0; border-color:var(--sp-border); }

/* ── Sidebar nav menu: turn the radio into pro nav items ──── */
.sp-brand {
  display:flex; align-items:center; gap:8px; font-weight:800; font-size:1.05rem;
  color:var(--sp-text); margin:0 0 14px 2px; letter-spacing:-.2px;
}
.sp-brand span { background:linear-gradient(120deg,var(--sp-primary-dark),var(--sp-accent));
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; }
.sp-nav-title {
  font-size:.72rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase;
  color:var(--sp-muted); margin:2px 0 8px 4px;
}
[data-testid="stSidebar"] div[role="radiogroup"] { gap:3px; }
[data-testid="stSidebar"] div[role="radiogroup"] > label {
  display:flex; align-items:center; width:100%; margin:0;
  padding:9px 12px; border-radius:10px; cursor:pointer;
  font-weight:600; font-size:.9rem; color:var(--sp-text);
  border:1px solid transparent; transition:background .15s ease, border-color .15s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  background:rgba(127,131,163,.14);
  border-color:var(--sp-border);
}
/* hide the default radio dot */
[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display:none; }
[data-testid="stSidebar"] div[role="radiogroup"] > label > div { color:inherit; }
/* active item (uses :has — modern browsers) */
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background:linear-gradient(120deg,var(--sp-primary-dark),var(--sp-primary));
  color:#fff; border-color:transparent;
  box-shadow:0 6px 16px -10px rgba(79,70,229,.9);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) div { color:#fff !important; }

/* ── Inputs & selects → rounded, on-surface ──────────────── */
[data-baseweb="select"]>div, .stTextInput input, .stNumberInput input {
  border-radius:10px !important; border-color:var(--sp-border) !important;
}
[data-baseweb="tag"] { border-radius:8px !important; background:var(--sp-primary) !important; }

/* ── Progress bar → brand gradient ───────────────────────── */
.stProgress > div > div > div > div { background:linear-gradient(90deg,var(--sp-primary),var(--sp-accent)); }

/* ── Charts → sit on a rounded card ──────────────────────── */
[data-testid="stPlotlyChart"] {
  background:var(--sp-card); border:1px solid var(--sp-border);
  border-radius:14px; padding:8px 10px 4px;
  box-shadow:0 2px 8px -4px rgba(30,34,51,.08);
}

/* ── Per-tab load timer badge ────────────────────────────── */
.sp-timer {
  display:inline-block; padding:4px 14px; border-radius:999px;
  font-size:.8rem; font-weight:700; margin:0 0 12px; letter-spacing:.2px;
}
.sp-timer-load { background:#eef2ff; color:#4f46e5; border:1px solid #c7d2fe; }
.sp-timer-done { background:#ecfdf5; color:#047857; border:1px solid #a7f3d0; }
.sp-timer-fail { background:#fef2f2; color:#b91c1c; border:1px solid #fecaca; }

/* ── Market-status strip ─────────────────────────────────── */
.sp-market {
  display:flex; flex-wrap:wrap; align-items:center; gap:10px 14px;
  background:var(--sp-card); border:1px solid var(--sp-border);
  border-radius:14px; padding:10px 14px; margin:0 0 16px;
  box-shadow:0 2px 8px -4px rgba(30,34,51,.08);
}
.sp-market-badge {
  display:inline-flex; align-items:center; gap:8px; flex-wrap:wrap;
  font-weight:800; font-size:.95rem; padding:6px 14px; border-radius:999px;
}
.sp-market-badge .sp-market-detail { font-weight:600; font-size:.8rem; opacity:.8; }
.sp-mk-open   { background:#ecfdf5; color:#047857; border:1px solid #a7f3d0; }
.sp-mk-pre    { background:#fffbeb; color:#b45309; border:1px solid #fde68a; }
.sp-mk-after  { background:#eef2ff; color:#4338ca; border:1px solid #c7d2fe; }
.sp-mk-closed { background:#f8fafc; color:#64748b; border:1px solid #e2e8f0; }
.sp-sessions { display:flex; flex-wrap:wrap; gap:8px; margin-left:auto; }
.sp-sess {
  display:flex; flex-direction:column; line-height:1.25;
  padding:5px 12px; border-radius:10px; border:1px solid var(--sp-border);
  background:var(--sp-bg); min-width:0;
}
.sp-sess-name { font-weight:700; font-size:.78rem; color:var(--sp-text); }
.sp-sess-time { font-size:.72rem; color:var(--sp-muted); font-variant-numeric:tabular-nums; }
.sp-sess-active {
  background:linear-gradient(120deg,var(--sp-primary-dark),var(--sp-primary));
  border-color:transparent; box-shadow:0 6px 16px -8px rgba(79,70,229,.7);
}
.sp-sess-active .sp-sess-name, .sp-sess-active .sp-sess-time { color:#fff; }
.sp-sess-dim { opacity:.5; }

/* ══ Responsive ══════════════════════════════════════════════ */
/* Let Streamlit column rows wrap instead of squishing on narrow screens. */
@media (max-width: 760px) {
  [data-testid="stHorizontalBlock"] { flex-wrap:wrap; gap:.5rem; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    flex:1 1 46% !important; min-width:46% !important;
  }
  .block-container { padding-left:.7rem; padding-right:.7rem; padding-top:.8rem; }
  .sp-hero { padding:16px 18px; border-radius:14px; }
  .sp-hero h1 { font-size:1.3rem; }
  .sp-hero p  { font-size:.8rem; }
  .sp-hero .sp-logo { font-size:1.9rem; }
  .sp-sessions { margin-left:0; width:100%; }
  .sp-sess { flex:1 1 30%; }
  .stTabs [data-baseweb="tab"] { padding:7px 11px; font-size:.8rem; }
  [data-testid="stMetricValue"] { font-size:1.3rem; }
}
@media (max-width: 460px) {
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    flex:1 1 100% !important; min-width:100% !important;
  }
  .sp-sess { flex:1 1 100%; }
}
/* Wide content (tables/charts) must scroll within their box, never the page. */
[data-testid="stDataFrame"], [data-testid="stTable"] { max-width:100%; overflow-x:auto; }
img, [data-testid="stPlotlyChart"] { max-width:100%; }
</style>
""", unsafe_allow_html=True)

# Apply the selected theme's overrides on top of the base (light) styles.
st.markdown(_theme_css(_THEME), unsafe_allow_html=True)

st.markdown("""
<div class="sp-hero">
  <div class="sp-logo">\U0001f4c8</div>
  <div>
    <h1>Stock Prediction Pro</h1>
    <p>ML-powered forecasts, buy signals &amp; market screening — Prophet · ARIMA · XGBoost</p>
  </div>
</div>
""", unsafe_allow_html=True)


def _fmt_clock(t) -> str:
    """Format a datetime.time as e.g. '9:30 AM' (platform-independent)."""
    hour = t.hour % 12 or 12
    return f"{hour}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def render_market_status() -> None:
    """Render the NYSE market-status strip (Eastern Time): live session badge +
    pre-market / regular / after-hours windows, closed on weekends & holidays."""
    s = get_market_status()
    session = s["session"]
    tz = s["tz"]
    now_str = _fmt_clock(s["now"].time())
    reg_close = s["regular_close"]

    state = {
        "Open":        ("open",   "🟢", "Market Open"),
        "Pre-Market":  ("pre",    "🌅", "Pre-Market"),
        "After-Hours": ("after",  "🌆", "After-Hours"),
        "Closed":      ("closed", "🔴", "Market Closed"),
    }
    cls, icon, label = state[session]

    if session == "Closed" and s.get("reason"):
        detail = f"{s['reason']} · {now_str} {tz}"
    elif s.get("early_close"):
        detail = f"{now_str} {tz} · Half-day, closes {_fmt_clock(reg_close)}"
    else:
        detail = f"{now_str} {tz} · Mon–Fri"

    pills = [
        ("Pre-Market", PREMARKET_OPEN, REGULAR_OPEN, "🌅", "Pre-Market"),
        ("Regular",    REGULAR_OPEN,   reg_close,    "🟢", "Open"),
        ("After-Hours", reg_close,     AFTERHOURS_CLOSE, "🌆", "After-Hours"),
    ]
    closed_all = session == "Closed"
    pill_html = ""
    for name, a, b, ic, active_when in pills:
        active = "sp-sess-active" if (session == active_when and not closed_all) else ""
        dim = "sp-sess-dim" if closed_all else ""
        pill_html += (
            f"<div class='sp-sess {active} {dim}'>"
            f"<span class='sp-sess-name'>{ic} {name}</span>"
            f"<span class='sp-sess-time'>{_fmt_clock(a)} – {_fmt_clock(b)} ET</span>"
            f"</div>"
        )

    st.markdown(
        f"<div class='sp-market'>"
        f"<div class='sp-market-badge sp-mk-{cls}'>{icon} <b>{label}</b>"
        f"<span class='sp-market-detail'>{detail}</span></div>"
        f"<div class='sp-sessions'>{pill_html}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


render_market_status()

# ======================================================================
# CHART THEME — one validated palette + a shared Plotly template
# ======================================================================
# Categorical palette (CVD-validated: worst adjacent ΔE 24.2, well above the
# ≥12 target). Assigned in fixed order, never cycled.
CHART_PALETTE = [
    "#2a78d6",  # 1 blue
    "#1baf7a",  # 2 aqua
    "#eda100",  # 3 yellow
    "#008300",  # 4 green
    "#4a3aa7",  # 5 violet
    "#e34948",  # 6 red
    "#e87ba4",  # 7 magenta
    "#eb6834",  # 8 orange
]
# Semantic colors for up/down/flat (status palette — reserved, never a series).
C_PRIMARY = "#2a78d6"   # single-series marks
C_ACCENT  = "#1baf7a"
C_UP      = "#0ca30c"   # good / gain / bullish / buy
C_DOWN    = "#d03b3b"   # critical / loss / bearish / sell
C_FLAT    = "#e0a416"   # warning / neutral
C_REF     = "#52514e"   # recessive reference lines (secondary ink)

_INK        = "#1e2233"
_MUTED      = "#6b7280"
_GRID       = "#e6e8ef"
_AXIS       = "#c3c2b7"

import plotly.io as _pio

_pio.templates["stockpro"] = go.layout.Template(
    layout=dict(
        colorway=CHART_PALETTE,
        font=dict(family="Inter, system-ui, -apple-system, 'Segoe UI', sans-serif",
                  color=_INK, size=13),
        title=dict(font=dict(size=16, color=_INK), x=0.01, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        colorscale=dict(sequential=[
            [0.0, "#cde2fb"], [0.5, "#3987e5"], [1.0, "#0d366b"]]),
        margin=dict(l=48, r=24, t=52, b=44),
        xaxis=dict(gridcolor=_GRID, linecolor=_AXIS, zerolinecolor=_GRID,
                   ticks="outside", tickcolor=_AXIS, tickfont=dict(color=_MUTED, size=11),
                   title=dict(font=dict(color=_MUTED, size=12))),
        yaxis=dict(gridcolor=_GRID, linecolor=_AXIS, zerolinecolor=_GRID,
                   tickfont=dict(color=_MUTED, size=11),
                   title=dict(font=dict(color=_MUTED, size=12))),
        legend=dict(bgcolor="rgba(255,255,255,0)", font=dict(color=_INK, size=11),
                    orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=_GRID,
                        font=dict(family="Inter, system-ui, sans-serif", color=_INK, size=12)),
    )
)

# Dark chart theme for Night mode — same palette, dark surfaces/ink.
_DINK, _DMUTED, _DGRID, _DAXIS = "#e6e8ef", "#9aa3b2", "#2b2f3d", "#3a3f4f"
_pio.templates["stockpro_dark"] = go.layout.Template(
    layout=dict(
        colorway=CHART_PALETTE,
        font=dict(family="Inter, system-ui, -apple-system, 'Segoe UI', sans-serif",
                  color=_DINK, size=13),
        title=dict(font=dict(size=16, color=_DINK), x=0.01, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1b1e29",
        colorscale=dict(sequential=[[0.0, "#0d366b"], [0.5, "#3987e5"], [1.0, "#cde2fb"]]),
        margin=dict(l=48, r=24, t=52, b=44),
        xaxis=dict(gridcolor=_DGRID, linecolor=_DAXIS, zerolinecolor=_DGRID,
                   ticks="outside", tickcolor=_DAXIS, tickfont=dict(color=_DMUTED, size=11),
                   title=dict(font=dict(color=_DMUTED, size=12))),
        yaxis=dict(gridcolor=_DGRID, linecolor=_DAXIS, zerolinecolor=_DGRID,
                   tickfont=dict(color=_DMUTED, size=11),
                   title=dict(font=dict(color=_DMUTED, size=12))),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=_DINK, size=11),
                    orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#232735", bordercolor=_DGRID,
                        font=dict(family="Inter, system-ui, sans-serif", color=_DINK, size=12)),
    )
)

# Charts reference CHART_TEMPLATE so they follow the selected theme.
CHART_TEMPLATE = "stockpro_dark" if _THEME == "Night" else "stockpro"
_pio.templates.default = CHART_TEMPLATE

# Silence yfinance's own console noise (e.g. the multi-line "N Failed
# downloads: [...] YFRateLimitError" dump when a bulk request is throttled).
# We detect and handle those failures ourselves and surface a clean message.
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

YAHOO_FINANCE_URL = "https://finance.yahoo.com"
QUIVER_QUANT_URL = "https://www.quiverquant.com"
RESOURCE_SESSION_KEY = "consumed_resource_urls"


def record_resource_urls(*urls: str) -> None:
    """Track unique base URLs consumed during this dashboard session."""
    current_urls = st.session_state.get(RESOURCE_SESSION_KEY, [])
    st.session_state[RESOURCE_SESSION_KEY] = merge_resource_urls(current_urls, list(urls))


def record_resource_urls_from_frames(frames: list[pd.DataFrame], column: str = "url") -> None:
    """Extract and track base URLs from dataframe URL columns."""
    urls = []
    for frame in frames:
        if frame is None or frame.empty or column not in frame.columns:
            continue
        urls.extend(frame[column].dropna().astype(str).tolist())
    record_resource_urls(*urls)


def get_recorded_resource_urls() -> list[str]:
    """Return tracked base URLs in first-seen order."""
    return st.session_state.get(RESOURCE_SESSION_KEY, [])


# Resource URL tracking is handled via session_state only;
# st.set_page_config() can only be called once per app (line 27).

# -----------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------
# -----------------------------------------------------------------------
# Views — a lazy sidebar menu. Only the selected view's code runs each rerun,
# so the app loads fast and no per-tab checkbox is needed. Each entry:
#   (key, menu label, one-line write-up shown at the top of the view)
# -----------------------------------------------------------------------
VIEWS: list[tuple[str, str, str]] = [
    ("summary",   "📋 Summary",            "Key fundamentals for your selected stocks — price, P/E, market cap, dividend, beta, 52-week range — with sector mix."),
    ("live",      "⚡ Live / Day Trading",  "Intraday candles with VWAP, EMA, RSI & MACD, pivot support/resistance, and a Buy/Sell/Wait read. Auto-refreshes; Yahoo data is ~15 min delayed."),
    ("elite",     "🏆 Elite Stocks",        "Screens the S&P 500 for elite growth, predictability and moat quality — plus top price gainers and index membership changes."),
    ("targets",   "🎯 Price Targets",       "Prophet forecasts a price for each stock at +30 days, +180 days and +1 year, with the % move implied."),
    ("buysignals","🛒 Buy Signals",         "A 0–100 composite buy score from six signals: seasonality, price-vs-low, momentum, Prophet upside, news and congressional flow."),
    ("history",   "📊 Price History",       "Normalised return comparison and per-stock price charts over your chosen window, optionally overlaid with the auto-best forecast."),
    ("prophet",   "🔮 Prophet Forecast",    "12-month Prophet forecast with confidence bands, plus a sentiment-enhanced 30-day variant."),
    ("arima",     "📉 ARIMA Forecast",      "30-day ARIMA(5,1,2) forecast on log-prices with a momentum overlay and a 90% confidence interval."),
    ("master",    "🧠 Master Predictor",    "ML predictor: XGBoost direction + ARIMA/Prophet magnitude + fundamentals → a blended price forecast."),
    ("backtest",  "🔬 Backtest",            "Train/test accuracy of the forecast models — MAE, RMSE, MAPE and directional accuracy at a chosen cutoff."),
    ("news",      "📰 News & Sentiment",    "VADER-scored recent headlines per stock (bullish / bearish / neutral) from Yahoo Finance."),
    ("congress",  "🏛 Congress Trades",     "Congressional and insider buy/sell pressure from QuiverQuant (requires QUIVER_USERNAME / QUIVER_PASSWORD)."),
    ("williams",  "📈 Williams Prediction", "Larry-Williams-inspired strategy: %R, accumulation/distribution, momentum breakouts and seasonality for high-conviction trades."),
]
_VIEW_LABEL = {k: lbl for k, lbl, _ in VIEWS}
_VIEW_BLURB = {k: blurb for k, _, blurb in VIEWS}


def view_header(key: str) -> None:
    """Render the menu label as a heading + the view's write-up caption."""
    st.markdown(f"### {_VIEW_LABEL[key]}")
    st.caption(_VIEW_BLURB[key])


with st.sidebar:
    st.markdown(
        "<div class='sp-brand'>📈 <span>Stock Prediction Pro</span></div>",
        unsafe_allow_html=True,
    )
    # ── Primary navigation (lazy: only the chosen view runs) ──────────
    st.markdown("<div class='sp-nav-title'>Menu</div>", unsafe_allow_html=True)
    _view = st.radio(
        "View",
        [k for k, _, _ in VIEWS],
        format_func=lambda k: _VIEW_LABEL[k],
        label_visibility="collapsed",
        key="active_view",
    )
    st.markdown("---")
    st.markdown("<div class='sp-nav-title'>Appearance</div>", unsafe_allow_html=True)
    st.selectbox(
        "Theme",
        ["Day", "Night", "Hybrid"],
        key="sp_theme",
        label_visibility="collapsed",
        format_func=lambda t: {"Day": "☀️ Day", "Night": "🌙 Night", "Hybrid": "🌗 Hybrid"}[t],
        help="Day = light · Night = dark · Hybrid = dark sidebar with a light workspace.",
    )
    st.markdown("---")
    st.header("Settings")

    # Category filter — the `# Header` comments in config.yaml become selectable
    # groups, so you can narrow "Select stocks" to e.g. Technology or Beena Stocks.
    _cat_names = list(STOCK_CATEGORIES.keys())
    # Default to "Beena Stocks" on load when present, else all categories.
    DEFAULT_CATEGORY = "Beena Stocks"
    _default_cats = [DEFAULT_CATEGORY] if DEFAULT_CATEGORY in _cat_names else _cat_names
    chosen_cats = st.multiselect(
        "Category",
        _cat_names,
        default=_default_cats,
        help="Pick one or more categories (from the # headers in config.yaml) to "
             "filter which tickers appear in 'Select stocks'.",
    )
    # Union of tickers in the chosen categories, de-duped, in config order.
    if chosen_cats:
        _allowed = {t for c in chosen_cats for t in STOCK_CATEGORIES.get(c, [])}
        cat_symbols = [t for t in STOCK_SYMBOLS if t in _allowed]
    else:
        cat_symbols = list(STOCK_SYMBOLS)

    # "Select stocks" uses session_state (not `default=`, which Streamlit ignores
    # after the first render) so that changing the Category actually re-selects
    # the new group's tickers. When one or more categories are chosen and the
    # choice changed, auto-select every ticker in that category (e.g. all Beena
    # Stocks on load). Clearing all categories leaves the current picks intact
    # rather than dumping all ~70 tickers on you.
    if chosen_cats and st.session_state.get("_prev_chosen_cats") != chosen_cats:
        st.session_state["selected_stocks"] = cat_symbols
    st.session_state["_prev_chosen_cats"] = chosen_cats
    # Keep only tickers that are still valid options for the current filter.
    st.session_state["selected_stocks"] = [
        t for t in st.session_state.get("selected_stocks", cat_symbols) if t in cat_symbols
    ]
    # Only Summary/Price-History run on load; heavy models stay opt-in, so a
    # full category still loads reasonably.
    selected = st.multiselect("Select stocks", cat_symbols, key="selected_stocks")
    period = st.selectbox("History period", ["3mo","6mo","1y","2y","3y","5y"], index=2)
    st.markdown("---")
    st.subheader("Forecasting")
    st.caption("Heavy models are off by default for a fast load — tick to run them.")
    run_prophet = st.checkbox("Prophet 12-Month", value=True)
    run_prophet_sentiment = st.checkbox("Sentiment-Enhanced Prophet (30d)", value=True)
    run_arima = st.checkbox("ARIMA 30-Day", value=True)
    run_master = st.checkbox("🧠 Master Predictor (ML)", value=True)
    master_days = st.selectbox("Master Forecast Horizon", [60, 180], index=0, format_func=lambda x: f"{x} days") if run_master else 60
    st.markdown("---")
    st.subheader("Backtest")
    bt_model = st.radio("Model", ["ARIMA","Prophet","Both","Auto Best"], index=2)
    bt_cutoff = st.slider("Cutoff (days ago)", 60, 1825, 180, step=30)
    run_backtest = st.checkbox("Run Backtest", value=True)
    st.markdown("---")
    # Lazy menu navigation means only the open view fetches its own data, so the
    # old "pre-load every tab up front" behaviour would only slow the first paint.
    prewarm_all = False
    st.markdown("---")
    if st.button("Clear Cache & Refresh", width="stretch"):
        st.cache_data.clear()
        st.session_state.pop(RESOURCE_SESSION_KEY, None)
        st.rerun()
    st.caption(f"Cache TTL: 1hr | {datetime.now().strftime('%b %d %Y %H:%M')}")
    st.markdown("---")
    st.subheader("🔗 Resources Used")
    _res_urls = get_recorded_resource_urls()
    if _res_urls:
        for _u in _res_urls:
            st.markdown(f"- [{_u}]({_u})")
    else:
        st.caption("No external resources recorded yet. Load one of the data tabs first.")

if not selected:
    st.warning("Select at least one stock from the sidebar.")
    st.stop()
if len(selected) > 10:
    st.info(f"Showing all {len(selected)} selected stocks. Large selections may load more slowly.")

# Validate symbols
selected = validate_selected_symbols(selected)

# Establish Yahoo's auth "crumb" once per session before any view fires its
# parallel fetches. With the lazy menu (no prewarm) this is the single place
# that warms it, preventing the "Invalid Crumb" 401s that otherwise make the
# first parallel batch (e.g. Price Targets) come back empty.
_warm_yf_crumb()

MONTH_NAMES = ["","Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

# -----------------------------------------------------------------------
# Views render lazily below: each `if _view == "<key>":` block only runs when
# that menu item is selected, so unopened views cost nothing.
# -----------------------------------------------------------------------


# ======================================================================
# CACHED DATA FUNCTIONS
# ======================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def load_info(ticker: str) -> dict:
    info: dict = {}
    for _attempt in range(3):
        try:
            info = _yf_ticker(ticker).info or {}
            if info and info.get("regularMarketPrice") is not None:
                return info
            # Empty or missing key fields — might be rate-limited, back off + retry.
            if _attempt < 2:
                time.sleep(2 ** (_attempt + 1) + random.uniform(0, 1))
        except Exception as _exc:
            if "429" in str(_exc) or "Too Many" in str(_exc):
                time.sleep(2 ** (_attempt + 1) + random.uniform(0, 1))
            else:
                return {}
    return info if info else {}


@st.cache_data(ttl=3600, show_spinner=False)
def load_history(ticker: str, period: str) -> pd.DataFrame:
    try:
        _, df = yf_history_safe(ticker, period=period)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)
def load_intraday(ticker: str, interval: str, period: str) -> pd.DataFrame:
    """Intraday OHLCV for the Live view (short 60s cache so refreshes get fresh
    bars). Index is converted to Eastern Time. Note: Yahoo intraday is ~15 min
    delayed."""
    try:
        _, df = yf_history_safe(ticker, period=period, interval=interval)
        if df is None or df.empty:
            return pd.DataFrame()
        if df.index.tz is not None:
            df.index = df.index.tz_convert("America/New_York").tz_localize(None)
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def prev_day_hlc(ticker: str) -> tuple | None:
    """Prior completed session's (High, Low, Close) — used for pivot points."""
    try:
        _, d = yf_history_safe(ticker, period="5d", interval="1d")
        if d is None or len(d) < 2:
            return None
        prev = d.iloc[-2]
        return float(prev["High"]), float(prev["Low"]), float(prev["Close"])
    except Exception:
        return None


@st.cache_data(ttl=43200, show_spinner=False)
def get_top_stocks_screen_result(
    shortlist_predictability_weight: float = 55.0,
    shortlist_efficiency_weight: float = 45.0,
    moat_sector_weight: float = 25.0,
    moat_fcf_weight: float = 35.0,
    moat_ecosystem_weight: float = 25.0,
    moat_peg_weight: float = 15.0,
    final_shortlist_weight: float = 65.0,
    final_moat_weight: float = 35.0,
) -> tuple[dict, str]:
    try:
        universe, source = load_sp500_universe()
        result = screen_top_stocks(
            universe,
            shortlist_predictability_weight=shortlist_predictability_weight,
            shortlist_efficiency_weight=shortlist_efficiency_weight,
            moat_sector_weight=moat_sector_weight,
            moat_fcf_weight=moat_fcf_weight,
            moat_ecosystem_weight=moat_ecosystem_weight,
            moat_peg_weight=moat_peg_weight,
            final_shortlist_weight=final_shortlist_weight,
            final_moat_weight=final_moat_weight,
        )
        result["universe_source"] = source
        return result, ""
    except Exception as e:
        return {}, f"Elite Stocks screen unavailable: {e}"


@st.cache_data(ttl=3600, show_spinner=False)
def prophet_multi_horizon(ticker: str) -> dict:
    """Run Prophet once -> 30d / 180d / 1yr price targets."""
    try:
        from prediction.prophet_utils import prepare_prophet_training_series, run_prophet_forecast
        _, raw = yf_history_safe(ticker, period="max")
        if raw.empty:
            return {}
        close = raw["Close"].dropna()
        close.index = close.index.tz_localize(None) if close.index.tz else close.index
        training = prepare_prophet_training_series(close, max_years=5)
        train_close = training["series"]
        prophet_result = run_prophet_forecast(train_close, periods=365, freq="B")
        df_p = prophet_result["history_frame"]
        last = df_p["ds"].iloc[-1]
        fc_f = prophet_result["forecast_future"].copy()
        current = float(train_close.iloc[-1])

        def _p(d):
            r = fc_f[fc_f["ds"] >= last + pd.Timedelta(days=d)]
            return float(r["yhat"].iloc[0]) if not r.empty else None

        def _c(t):
            return round((t - current) / current * 100, 1) if t else None

        p30, p180, p365 = _p(30), _p(180), _p(365)
        return {
            "current": round(current, 2),
            "p30": round(p30, 2) if p30 else None, "chg30": _c(p30),
            "p180": round(p180, 2) if p180 else None, "chg180": _c(p180),
            "p365": round(p365, 2) if p365 else None, "chg365": _c(p365),
            "ds_forecast": fc_f["ds"].values, "yhat": fc_f["yhat"].values,
            "yhat_lower": fc_f["yhat_lower"].values, "yhat_upper": fc_f["yhat_upper"].values,
            "ds_history": df_p["ds"].values, "y_history": df_p["y"].values,
            "selected_config": prophet_result["selected_config_name"],
            "training_window": training["window_label"],
        }
    except Exception:
        return {}


# Backwards-compat alias for any code that still references the old private name.
_compute_momentum = compute_momentum


@st.cache_data(ttl=3600, show_spinner=False)
def get_arima_cached(ticker: str, days: int = 30):
    """ARIMA(5,1,2) on log-prices with momentum overlay + 90% CI. Uses 2yr history."""
    try:
        import numpy as np
        from statsmodels.tsa.arima.model import ARIMA
        _, data = yf_history_safe(ticker, period="2y")
        if data.empty:
            return None, None, None
        close = data["Close"].dropna()
        if len(close) < 60:
            return None, None, None
        close.index = close.index.tz_localize(None) if close.index.tz else close.index
        log_close = np.log(close)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ARIMA(log_close, order=(5, 1, 2), trend="t").fit()
            fc_r = fitted.get_forecast(steps=days)
        vals = np.exp(fc_r.predicted_mean).values
        conf = fc_r.conf_int(alpha=0.10)
        lo = np.exp(conf.iloc[:, 0].values)
        hi = np.exp(conf.iloc[:, 1].values)

        vals, lo, hi = apply_momentum_overlay(vals, close, days, lower=lo, upper=hi)

        dates = pd.bdate_range(start=close.index[-1] + pd.Timedelta(days=1), periods=days)
        return (
            pd.Series(vals, index=dates).round(2),
            pd.Series(lo, index=dates).round(2),
            pd.Series(hi, index=dates).round(2),
        )
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"ARIMA forecast failed for {ticker}: {e}")
        return None, None, None


@st.cache_data(ttl=3600, show_spinner=False)
def get_auto_best_forecast(ticker: str, days: int = 30, cutoff_days_ago: int = 90, fast: bool = True) -> dict:
    try:
        from prediction.AutoForecast import forecast_auto_best
        return forecast_auto_best(ticker, days=days, cutoff_days_ago=cutoff_days_ago, fast=fast)
    except Exception:
        return {}


@st.cache_resource(show_spinner=False)
def _get_master_predictor(forecast_days: int):
    """A single MasterStockPredictor per (forecast_days) — keeps the per-ticker
    XGBoost model cache alive across reruns instead of retraining on each call."""
    from prediction.MasterPredictor import MasterStockPredictor
    return MasterStockPredictor(forecast_days=forecast_days)


@st.cache_data(ttl=3600, show_spinner=False)
def get_master_prediction(ticker: str, days: int = 30) -> dict:
    """Master Predictor: XGBoost direction + ARIMA/Prophet magnitude + fundamentals."""
    try:
        predictor = _get_master_predictor(days)
        return predictor.predict(ticker, days=days)
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Master prediction failed for {ticker}: {e}")
        return {"status": "error", "ticker": ticker, "error": str(e)}


@st.cache_data(ttl=1800, show_spinner=False)
def get_news_all(tickers_tuple: tuple) -> pd.DataFrame:
    try:
        from prediction.NewsSentiment import NewsSentimentAnalyzer
        return NewsSentimentAnalyzer(list(tickers_tuple)).get_all_latest()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def get_news_ticker(ticker: str) -> pd.DataFrame:
    try:
        from prediction.NewsSentiment import NewsSentimentAnalyzer
        return NewsSentimentAnalyzer([ticker]).get_sentiment_df(ticker)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def get_buy_signal(ticker: str):
    """Returns (analyzer, best_month_dict, seasonal_profile_df)."""
    try:
        from prediction.BestBuyAnalyzer import BestBuyAnalyzer
        a = BestBuyAnalyzer(ticker, years=5)
        return a, a.best_month(), a.seasonal_profile()
    except Exception:
        return None, {}, pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def get_congress_pressure_result(tickers_tuple: tuple, days_back: int, runtime_key: str) -> tuple[pd.DataFrame, str]:
    try:
        from quiver_scraper import QuiverScraper, get_quiver_credentials_error

        credentials_error = get_quiver_credentials_error()
        if credentials_error:
            return pd.DataFrame(), credentials_error

        return normalize_congress_pressure(
            QuiverScraper().buy_sell_pressure(list(tickers_tuple), days_back=days_back)
        ), ""
    except Exception as e:
        return pd.DataFrame(), f"QuiverQuant congress data unavailable: {e}"


def get_congress_pressure(tickers_tuple: tuple, days_back: int, runtime_key: str = "") -> pd.DataFrame:
    df, _ = get_congress_pressure_result(tickers_tuple, days_back, runtime_key)
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def get_congress_trades_result(ticker: str, runtime_key: str) -> tuple[pd.DataFrame, str]:
    try:
        from quiver_scraper import QuiverScraper, get_quiver_credentials_error

        credentials_error = get_quiver_credentials_error()
        if credentials_error:
            return pd.DataFrame(), credentials_error

        return QuiverScraper().congress_trades(ticker), ""
    except Exception as e:
        return pd.DataFrame(), f"QuiverQuant congress data unavailable for {ticker}: {e}"


def get_congress_trades(ticker: str, runtime_key: str = "") -> pd.DataFrame:
    df, _ = get_congress_trades_result(ticker, runtime_key)
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def get_insider_pressure_result(tickers_tuple: tuple, days_back: int, runtime_key: str) -> tuple[pd.DataFrame, str]:
    try:
        from quiver_scraper import QuiverScraper

        return normalize_congress_pressure(
            QuiverScraper().insider_buy_sell_pressure(list(tickers_tuple), days_back=days_back)
        ), ""
    except Exception as e:
        return pd.DataFrame(), f"QuiverQuant insider data unavailable: {e}"


def get_insider_pressure(tickers_tuple: tuple, days_back: int, runtime_key: str = "") -> pd.DataFrame:
    df, _ = get_insider_pressure_result(tickers_tuple, days_back, runtime_key)
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def get_insider_trades_result(ticker: str, runtime_key: str) -> tuple[pd.DataFrame, str]:
    try:
        from quiver_scraper import QuiverScraper

        return QuiverScraper().insider_trades(ticker), ""
    except Exception as e:
        return pd.DataFrame(), f"QuiverQuant insider data unavailable for {ticker}: {e}"


def get_insider_trades(ticker: str, runtime_key: str = "") -> pd.DataFrame:
    df, _ = get_insider_trades_result(ticker, runtime_key)
    return df


def get_congress_runtime_key() -> str:
    try:
        from quiver_scraper import get_quiver_cache_key
        return get_quiver_cache_key()
    except Exception:
        return "quiver-cache-unavailable"


# ======================================================================
# HELPERS
# ======================================================================

def _clr_pct(val):
    """Color-code a % change value."""
    if not isinstance(val, (int, float)):
        return ""
    if val > 5:
        return "background-color:#c6efce;color:#276221"
    if val > 0:
        return "background-color:#e8f5e9;color:#276221"
    if val > -5:
        return "background-color:#fce4ec;color:#9c0006"
    return "background-color:#ffc7ce;color:#9c0006"


def _fmt_mcap(val):
    if not isinstance(val, (int, float)) or pd.isna(val):
        return "N/A"
    if val >= 1e12:
        return f"${val/1e12:.2f}T"
    if val >= 1e9:
        return f"${val/1e9:.1f}B"
    if val >= 1e6:
        return f"${val/1e6:.0f}M"
    return f"${val:,.0f}"


def _fmt_div(val):
    if not isinstance(val, (int, float)) or pd.isna(val):
        return "—"
    return f"{val:.2f}%"


def _download_universe_closes(symbols: tuple, period: str) -> pd.DataFrame | None:
    """Fast path: batched ``yf.download`` over the whole universe, in chunks.

    Downloading all ~500 tickers in one concurrent burst reliably trips Yahoo's
    429 rate limiter (and dumps a huge "N Failed downloads" list). Instead we
    fetch in small chunks over the shared curl_cffi Chrome session, pausing
    between chunks — far gentler on the rate limiter, and a throttled chunk only
    loses its own tickers rather than the whole scan. Returns a DataFrame of
    adjusted closes (columns = tickers), or ``None`` if nothing came back.
    """
    try:
        from data_source import _get_yf_session
        session = _get_yf_session()
    except Exception:
        session = None

    syms = list(symbols)
    chunk_size = 25
    frames: list[pd.DataFrame] = []
    for start in range(0, len(syms), chunk_size):
        chunk = syms[start:start + chunk_size]
        try:
            kwargs = dict(
                tickers=chunk, period=period, interval="1d",
                auto_adjust=True, progress=False, threads=True, group_by="column",
            )
            if session is not None:
                kwargs["session"] = session
            raw = yf.download(**kwargs)
        except Exception:
            continue
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" in raw.columns.get_level_values(0):
                frames.append(raw["Close"])
        elif "Close" in raw.columns:
            # Single-ticker chunk collapses to a flat frame.
            frames.append(raw[["Close"]].rename(columns={"Close": chunk[0]}))
        if start + chunk_size < len(syms):
            time.sleep(0.6)  # let the rate limiter breathe between chunks

    if not frames:
        return None
    return pd.concat(frames, axis=1)


def _fallback_universe_closes(symbols: tuple, period: str) -> pd.DataFrame:
    """Reliable path: per-ticker fetch via the hardened, disk-cached data layer.

    Slower on a cold cache but resilient to throttling and persistent across
    restarts. Kept at low concurrency because the biggest cause of Yahoo 429s
    is concurrency.
    """
    try:
        from data_source import get_history
    except Exception:
        return pd.DataFrame()

    series: dict[str, pd.Series] = {}

    def _one(sym: str):
        try:
            df = get_history(sym, period=period)
            if df is None or df.empty or "Close" not in df:
                return sym, None
            return sym, df["Close"].dropna()
        except Exception:
            return sym, None

    with ThreadPoolExecutor(max_workers=3) as ex:
        for sym, s in ex.map(_one, symbols):
            if s is not None and not s.empty:
                series[sym] = s

    return pd.DataFrame(series) if series else pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def _top_price_gainers(symbols: tuple, period: str, min_len: int, start_label: str) -> pd.DataFrame:
    """Return the top 50 tickers by % price change over `period`.

    Speed: instead of ~500 individual ``history()`` + ~500 heavy ``.info`` calls,
    this pulls *all* price history in one batched ``yf.download`` request, ranks
    the tickers, then fetches company info (market cap / dividend) for **only the
    top 50** — turning ~1000 round-trips into 1 batch download + 50 info calls.

    Defined at module scope so the @st.cache_data key is stable across reruns.
    """
    if not symbols:
        return pd.DataFrame()

    # ── 1. Collect a {ticker: close-series} view for the universe ────────
    # Fast path: one batched download over the shared Chrome (curl_cffi)
    # session that fixes Yahoo 429s. Fall back to the hardened per-ticker
    # data layer (disk-cached + backoff) if the batch comes back thin.
    closes = _download_universe_closes(symbols, period)
    if closes is None or closes.empty or closes.shape[1] < max(20, len(symbols) // 4):
        closes = _fallback_universe_closes(symbols, period)
    if closes is None or closes.empty:
        return pd.DataFrame()

    # ── 2. Compute % change per ticker and rank ──────────────────────────
    rows = []
    for sym in closes.columns:
        close = closes[sym].dropna()
        if len(close) < min_len:
            continue
        start_price = float(close.iloc[0])
        end_price = float(close.iloc[-1])
        if start_price <= 0:
            continue
        rows.append({
            "Ticker": sym,
            start_label: round(start_price, 2),
            "Current Price ($)": round(end_price, 2),
            "Change ($)": round(end_price - start_price, 2),
            "Change (%)": round((end_price - start_price) / start_price * 100, 1),
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("Change (%)", ascending=False).head(50).reset_index(drop=True)

    # ── 3. Enrich ONLY the top 50 with market cap / dividend yield ───────
    def _enrich(sym: str) -> tuple[str, float | None, float | None]:
        try:
            info = yf.Ticker(sym).info or {}
            mcap = info.get("marketCap")
            dy = info.get("dividendYield")
            dy = round(dy * 100, 2) if isinstance(dy, (int, float)) else None
            return sym, mcap if isinstance(mcap, (int, float)) else None, dy
        except Exception:
            return sym, None, None

    enrich_map: dict[str, tuple] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for sym, mcap, dy in ex.map(_enrich, df["Ticker"].tolist()):
            enrich_map[sym] = (mcap, dy)

    df["Market Cap"] = df["Ticker"].map(lambda s: enrich_map.get(s, (None, None))[0])
    df["Dividend Yield (%)"] = df["Ticker"].map(lambda s: enrich_map.get(s, (None, None))[1])

    df = df[["Ticker", "Market Cap", "Dividend Yield (%)", start_label,
             "Current Price ($)", "Change ($)", "Change (%)"]]
    df.index = df.index + 1  # 1-based rank
    df.index.name = "Rank"
    return df


def _par(fn, items, *args, n=6):
    """Run fn(item, *args) in parallel threads."""
    items = list(items)
    if not items:
        return {}
    # Don't spawn more workers than tasks — avoids thread-creation overhead
    # for small selections (e.g. one ticker).
    workers = max(1, min(n, len(items)))
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it, *args): it for it in items}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
    return out


def _par_progress(fn, items, *args, n=6, label="items"):
    """Run fn(item, *args) in parallel with a visible progress bar."""
    items = list(items)
    total = len(items)
    if total == 0:
        return {}
    workers = max(1, min(n, total))
    progress_bar = st.progress(0)
    status_text = st.empty()
    out = {}
    done = 0
    status_text.caption(f"⏳ Loading {label}: 0 / {total}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it, *args): it for it in items}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
            done += 1
            progress_bar.progress(done / total)
            status_text.caption(f"⏳ Loading {label}: {done} / {total}")
    status_text.caption(f"✅ Loaded {label}: {total} / {total}")
    progress_bar.empty()
    return out


# ======================================================================
# PARALLEL PREFETCH — populate every tab's @st.cache_data entry up front
# ======================================================================
def _prewarm_all_tabs(symbols: list[str]) -> None:
    """Run every enabled per-ticker fetch in one parallel batch.

    Streamlit renders tab bodies sequentially in a single Python thread, so
    without this each tab kicks off its own yfinance round-trips when opened —
    feeling like "tabs wait for each other". By calling every cached function
    once up front, we populate ``@st.cache_data`` so each tab body's later call
    returns from cache instantly. Already-warm caches make this a no-op.
    """
    if not symbols:
        return

    # Establish Yahoo's auth "crumb" once before the parallel batch, so the
    # workers don't each race to bootstrap it (the "Invalid Crumb" 401 race).
    _warm_yf_crumb()

    # Only prewarm what the always-on tabs (Summary + Price History) need, plus
    # any heavy models the user explicitly enabled. Buy Signals / News are now
    # opt-in, so we don't fetch them up front — that keeps first load fast.
    tasks: list[tuple[str, callable]] = []
    for t in symbols:
        tasks.append((f"info:{t}",    lambda x=t: load_info(x)))
        tasks.append((f"history:{t}", lambda x=t: load_history(x, period)))
        if run_prophet:
            tasks.append((f"prophet:{t}", lambda x=t: prophet_multi_horizon(x)))
        if run_arima:
            tasks.append((f"arima:{t}", lambda x=t: get_arima_cached(x)))
        if run_master:
            tasks.append((f"master:{t}", lambda x=t: get_master_prediction(x, master_days)))

    progress_bar = st.progress(0)
    status_text = st.empty()
    total = len(tasks)
    status_text.caption(
        f"⚡ Pre-loading {total} fetches in parallel — every tab will open instantly when this finishes…"
    )
    done = 0
    # Cap workers at task count: avoid spinning idle threads when, say, the
    # user picked one ticker and Prophet/ARIMA/Master are all off. The shared
    # Chrome session keeps a higher concurrency reliable, so a full category
    # (e.g. 18 Beena Stocks) loads quickly.
    workers = max(1, min(10, total))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn) for _, fn in tasks]
        for _ in as_completed(futs):
            done += 1
            progress_bar.progress(done / total)
            status_text.caption(f"⚡ Pre-loading {done} / {total} (parallel)…")
    progress_bar.empty()
    status_text.caption(f"✅ Prefetch complete — {total} fetches cached, all tabs are instant.")


_PREWARM_KEY = "_prewarm_fingerprint"

if prewarm_all:
    # Streamlit reruns the whole script on every widget interaction. Without
    # this gate, _prewarm_all_tabs() spins up a ThreadPoolExecutor and re-renders
    # the progress bar on every click, even when caches are already warm.
    # Fingerprint = everything that influences the task list; if nothing has
    # changed we skip the prewarm entirely.
    _fingerprint = (
        tuple(selected),
        period,
        bool(run_prophet),
        bool(run_arima),
        bool(run_master),
        int(master_days) if run_master else None,
    )
    if st.session_state.get(_PREWARM_KEY) != _fingerprint:
        _prewarm_all_tabs(selected)
        st.session_state[_PREWARM_KEY] = _fingerprint


# ======================================================================
# VIEW - LIVE / DAY TRADING
# ======================================================================
if _view == "live":
    try:
        view_header("live")
        from indicators import ema, macd, pivot_points, rsi, signal_summary, vwap

        _mk = get_market_status()
        _mk_txt = {
            "Open": "🟢 Market is OPEN (regular hours)",
            "Pre-Market": "🌅 Pre-market session",
            "After-Hours": "🌆 After-hours session",
            "Closed": f"🔴 Market closed — {_mk.get('reason') or _mk.get('holiday') or ''}",
        }[_mk["session"]]
        st.caption(f"{_mk_txt} · {_fmt_clock(_mk['now'].time())} {_mk['tz']}")

        c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
        _live_opts = selected or list(STOCK_SYMBOLS)
        lt = c1.selectbox("Ticker", _live_opts, key="live_ticker")
        interval = c2.selectbox("Interval", ["1m", "5m", "15m"], index=1, key="live_interval")
        period = c3.selectbox("Session", ["1d", "5d"], index=0, key="live_period")
        refresh = c4.selectbox("Auto-refresh", ["Off", "15s", "30s", "60s"], index=2, key="live_refresh")
        run_every = {"Off": None, "15s": 15, "30s": 30, "60s": 60}[refresh]

        st.caption(
            "⚠️ Educational only — not financial advice. Yahoo intraday data is "
            "delayed ~15 min; add a real-time feed key for true live trading."
        )

        def _live_panel():
            df = load_intraday(lt, interval, period)
            if df is None or df.empty or "Close" not in df:
                st.warning(
                    "No intraday data right now — the market may be closed, this "
                    "ticker may not stream, or Yahoo is rate-limiting. Try again shortly."
                )
                return

            close = df["Close"].dropna()
            vw = vwap(df)
            ema9, ema20 = ema(close, 9), ema(close, 20)
            r = rsi(close, 14)
            macd_line, macd_sig, macd_hist = macd(close)
            sig = signal_summary(df)
            price = float(close.iloc[-1])
            first = float(close.iloc[0])
            chg = price - first
            chg_pct = chg / first * 100 if first else 0.0

            # ── Signal banner ────────────────────────────────────────
            sig_cls = {"BUY": "sp-mk-open", "SELL": "sp-timer-fail", "WAIT": "sp-mk-closed"}[sig["label"]]
            sig_icon = {"BUY": "🟢", "SELL": "🔴", "WAIT": "🟡"}[sig["label"]]
            st.markdown(
                f"<div class='sp-market' style='margin-bottom:10px'>"
                f"<div class='sp-market-badge {sig_cls}' style='font-size:1.15rem'>"
                f"{sig_icon} {sig['label']} "
                f"<span class='sp-market-detail'>signal score {sig['score']:+d} · {lt} intraday</span></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            m = st.columns(5)
            m[0].metric("Price", f"${price:,.2f}", f"{chg:+.2f} ({chg_pct:+.2f}%)")
            last = sig.get("last", {})
            if last.get("vwap") == last.get("vwap"):  # not NaN
                m[1].metric("VWAP", f"${last['vwap']:,.2f}",
                            f"{price - last['vwap']:+.2f} vs price")
            m[2].metric("RSI(14)", f"{last.get('rsi', float('nan')):.0f}")
            m[3].metric("EMA 9/20", f"${last.get('ema9', 0):.2f}",
                        f"{last.get('ema9', 0) - last.get('ema20', 0):+.2f} vs EMA20")
            m[4].metric("MACD hist", f"{last.get('macd_hist', 0):+.3f}")

            # ── Candlestick + VWAP/EMA + pivots ──────────────────────
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                name=lt, increasing_line_color=C_UP, decreasing_line_color=C_DOWN,
            ))
            fig.add_trace(go.Scatter(x=df.index, y=vw, name="VWAP",
                                     line={"color": C_ACCENT, "width": 2, "dash": "dot"}))
            fig.add_trace(go.Scatter(x=close.index, y=ema9, name="EMA 9",
                                     line={"color": C_PRIMARY, "width": 1.5}))
            fig.add_trace(go.Scatter(x=close.index, y=ema20, name="EMA 20",
                                     line={"color": "#eb6834", "width": 1.5}))
            hlc = prev_day_hlc(lt)
            if hlc:
                piv = pivot_points(*hlc)
                for name, col in [("P", C_REF), ("R1", C_DOWN), ("S1", C_UP)]:
                    fig.add_hline(y=piv[name], line_dash="dash", line_color=col,
                                  opacity=0.5, annotation_text=name,
                                  annotation_position="right")
            fig.update_layout(height=460, template=CHART_TEMPLATE,
                              xaxis_rangeslider_visible=False,
                              title=f"{lt} — {interval} candles ({period})")
            st.plotly_chart(fig, width="stretch")

            # ── RSI & MACD panels ────────────────────────────────────
            cc1, cc2 = st.columns(2)
            fig_r = go.Figure(go.Scatter(x=r.index, y=r, name="RSI", line={"color": C_PRIMARY}))
            fig_r.add_hline(y=70, line_dash="dash", line_color=C_DOWN, opacity=0.5)
            fig_r.add_hline(y=30, line_dash="dash", line_color=C_UP, opacity=0.5)
            fig_r.update_layout(height=240, template=CHART_TEMPLATE, title="RSI (14)",
                                yaxis={"range": [0, 100]})
            cc1.plotly_chart(fig_r, width="stretch")

            fig_m = go.Figure()
            fig_m.add_trace(go.Bar(x=macd_hist.index, y=macd_hist, name="Histogram",
                                   marker_color=[C_UP if v >= 0 else C_DOWN for v in macd_hist]))
            fig_m.add_trace(go.Scatter(x=macd_line.index, y=macd_line, name="MACD", line={"color": C_PRIMARY}))
            fig_m.add_trace(go.Scatter(x=macd_sig.index, y=macd_sig, name="Signal", line={"color": "#eb6834"}))
            fig_m.update_layout(height=240, template=CHART_TEMPLATE, title="MACD (12,26,9)")
            cc2.plotly_chart(fig_m, width="stretch")

            # ── Why this signal ──────────────────────────────────────
            with st.expander("Why this signal?", expanded=True):
                for reason in sig["reasons"]:
                    st.markdown(f"- {reason}")
                st.caption(
                    "Composite of price-vs-VWAP, EMA9/20 trend, RSI momentum and MACD. "
                    "Score ≥ +2 → BUY, ≤ −2 → SELL, otherwise WAIT."
                )
            st.caption(f"Updated {datetime.now().strftime('%H:%M:%S')} · refresh: {refresh}")

        record_resource_urls(YAHOO_FINANCE_URL)
        st.fragment(run_every=run_every)(_live_panel)()

    except Exception as e:
        st.error(f"Live / Day Trading error: {e}")


# ======================================================================
# TAB 1 - SUMMARY
# ======================================================================
if _view == "summary":
    try:
        view_header("summary")
        st.subheader("Key Financial Metrics")
        run_summary = st.checkbox("Run Summary", value=True, key="run_summary")
        if not run_summary:
            st.info("Enable **Run Summary** above.")
        else:
            with tab_timer("Summary"):
                record_resource_urls(YAHOO_FINANCE_URL)
                info_map = _par_progress(load_info, selected, n=3, label="financial metrics")

                rows = []
                for t in selected:
                    i = info_map.get(t, {})
                    rows.append({
                        "Ticker": t,
                        "Company": (i.get("longName") or t)[:28],
                        "Sector": i.get("sector", "N/A"),
                        "Price ($)": i.get("currentPrice") or i.get("regularMarketPrice"),
                        "Mkt Cap ($B)": round(i["marketCap"] / 1e9, 1) if i.get("marketCap") else None,
                        "P/E (TTM)": round(i["trailingPE"], 1) if i.get("trailingPE") else None,
                        "Fwd P/E": round(i["forwardPE"], 1) if i.get("forwardPE") else None,
                        "EPS": i.get("trailingEps"),
                        "Div%": round(i["dividendYield"] * 100, 2) if i.get("dividendYield") else None,
                        "52W High": i.get("fiftyTwoWeekHigh"),
                        "52W Low": i.get("fiftyTwoWeekLow"),
                        "Beta": round(i["beta"], 2) if i.get("beta") else None,
                    })

                df_s = pd.DataFrame(rows)

                def _pe_clr(v):
                    if not isinstance(v, (int, float)):
                        return ""
                    if v > 50:
                        return "background-color:#ffc7ce;color:#9c0006"
                    if v < 15:
                        return "background-color:#c6efce;color:#276221"
                    return ""

                st.dataframe(
                    df_s.style.map(_pe_clr, subset=["P/E (TTM)"]),
                    width="stretch", hide_index=True
                )

                # KPI row
                kc = st.columns(4)
                pes = [r["P/E (TTM)"] for r in rows if isinstance(r.get("P/E (TTM)"), (int, float))]
                betas = [r["Beta"] for r in rows if isinstance(r.get("Beta"), (int, float))]
                divs = [r["Div%"] for r in rows if isinstance(r.get("Div%"), (int, float))]
                caps = [r["Mkt Cap ($B)"] for r in rows if isinstance(r.get("Mkt Cap ($B)"), (int, float))]
                kc[0].metric("Avg P/E", f"{sum(pes)/len(pes):.1f}" if pes else "N/A")
                kc[1].metric("Avg Beta", f"{sum(betas)/len(betas):.2f}" if betas else "N/A")
                kc[2].metric("Avg Div Yield", f"{sum(divs)/len(divs):.2f}%" if divs else "N/A")
                kc[3].metric("Total Mkt Cap", f"${sum(caps):.0f}B" if caps else "N/A")

                # Sector chart
                sc = df_s["Sector"].value_counts().reset_index()
                sc.columns = ["Sector", "Count"]
                fig_sec = go.Figure(go.Bar(
                    x=sc["Sector"], y=sc["Count"], marker_color=C_PRIMARY,
                    text=sc["Count"], textposition="outside"
                ))
                fig_sec.update_layout(
                    xaxis_title="Sector", yaxis_title="# Stocks",
                    height=320, template=CHART_TEMPLATE
                )
                st.plotly_chart(fig_sec, width="stretch")

    except Exception as e:
        st.error(f"Summary tab error: {e}")


# ======================================================================
# TAB 2 - TOP STOCKS
# ======================================================================
if _view == "elite":
    try:
        view_header("elite")
        st.subheader("🏆 Elite Stocks")
        st.caption(
            "S&P 500 Elite workflow: efficiency filter → predictability test → institutional moat ranking. "
            "Uses cached Yahoo Finance fundamentals/statements and a cached S&P 500 universe."
        )
        record_resource_urls(YAHOO_FINANCE_URL, "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")

        with st.expander("Methodology", expanded=False):
            st.markdown(
                "- **Efficiency Filter:** Revenue CAGR ≥ 18%, EPS CAGR ≥ 18%, Rule of 40 ≥ 40%, and ROIC > 15%.\n"
                "- **Predictability Test:** Quarterly revenue R² ≥ 0.90, positive earnings surprise in at least 6 of the last 8 quarters, plus a low-beta growth signal when available.\n"
                "- **Institutional Moat Ranking:** Finalists are ranked on sector dominance, FCF quality, ecosystem-style moat signals, and PEG discipline to produce the elite top 10."
            )
            st.caption(
                "Note: moat inputs use financial-data proxies. Sector leadership, FCF quality, ecosystem language in industry labels, "
                "and PEG valuation discipline are used as institutional-style signals."
            )

        with st.expander("Elite scoring weights", expanded=False):
            st.caption("Adjust ranking emphasis. Each weight group is normalized automatically.")

            s1, s2 = st.columns(2)
            shortlist_predictability_weight = s1.slider(
                "Shortlist: Predictability",
                min_value=0,
                max_value=100,
                value=55,
                step=5,
                key="elite_shortlist_predictability_weight",
            )
            shortlist_efficiency_weight = s2.slider(
                "Shortlist: Efficiency",
                min_value=0,
                max_value=100,
                value=45,
                step=5,
                key="elite_shortlist_efficiency_weight",
            )

            m1, m2 = st.columns(2)
            moat_sector_weight = m1.slider(
                "Moat: Sector Dominance",
                min_value=0,
                max_value=100,
                value=25,
                step=5,
                key="elite_moat_sector_weight",
            )
            moat_fcf_weight = m2.slider(
                "Moat: FCF Quality",
                min_value=0,
                max_value=100,
                value=35,
                step=5,
                key="elite_moat_fcf_weight",
            )

            m3, m4 = st.columns(2)
            moat_ecosystem_weight = m3.slider(
                "Moat: Ecosystem",
                min_value=0,
                max_value=100,
                value=25,
                step=5,
                key="elite_moat_ecosystem_weight",
            )
            moat_peg_weight = m4.slider(
                "Moat: PEG Discipline",
                min_value=0,
                max_value=100,
                value=15,
                step=5,
                key="elite_moat_peg_weight",
            )

            f1, f2 = st.columns(2)
            final_shortlist_weight = f1.slider(
                "Final Ranking: Shortlist Score",
                min_value=0,
                max_value=100,
                value=65,
                step=5,
                key="elite_final_shortlist_weight",
            )
            final_moat_weight = f2.slider(
                "Final Ranking: Moat Score",
                min_value=0,
                max_value=100,
                value=35,
                step=5,
                key="elite_final_moat_weight",
            )

        run_top_stocks = st.checkbox("Run S&P 500 Elite Top Stocks screen", value=True, key="run_top_stocks")
        if not run_top_stocks:
            st.info("Enable **Run S&P 500 Elite Top Stocks screen** above.")
        else:
            with tab_timer("Elite Stocks screen"):
                with st.spinner("Screening S&P 500 companies for elite growth, predictability, and moat quality..."):
                    screen_result, screen_error = get_top_stocks_screen_result(
                        shortlist_predictability_weight=shortlist_predictability_weight,
                        shortlist_efficiency_weight=shortlist_efficiency_weight,
                        moat_sector_weight=moat_sector_weight,
                        moat_fcf_weight=moat_fcf_weight,
                        moat_ecosystem_weight=moat_ecosystem_weight,
                        moat_peg_weight=moat_peg_weight,
                        final_shortlist_weight=final_shortlist_weight,
                        final_moat_weight=final_moat_weight,
                    )

                if screen_error:
                    st.error(screen_error)
                else:
                    all_rows = screen_result.get("all_rows", pd.DataFrame())
                    quant_pass = screen_result.get("quant_pass", pd.DataFrame())
                    predictability_pass = screen_result.get("predictability_pass", pd.DataFrame())
                    moat_pool = screen_result.get("moat_pool", pd.DataFrame())
                    top_10 = screen_result.get("top_10", pd.DataFrame())
                    universe_size = int(screen_result.get("universe_size", 0))
                    source = screen_result.get("universe_source", "Unknown source")

                    if "fallback" in source.lower():
                        st.warning(f"S&P 500 list could not be loaded live, so the screen used: **{source}**.")
                    else:
                        st.success(f"Universe loaded from **{source}**.")

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Universe", f"{universe_size:,}")
                    c2.metric("Quant Pass", f"{len(quant_pass):,}")
                    c3.metric("Predictability Pass", f"{len(predictability_pass):,}")
                    c4.metric("Elite Top 10", f"{len(top_10):,}")

                    if top_10.empty:
                        st.warning("No companies passed the current screen. Try refreshing later in case live fundamentals have changed.")
                    else:
                        display_cols = [
                            "Ticker", "Company", "Sector", "Revenue CAGR", "EPS CAGR", "Rule of 40",
                            "ROIC", "Quarterly Revenue R²", "Positive Surprise Quarters", "Beta",
                            "FCF Yield", "PEG Ratio", "Final Score", "Moat Notes",
                        ]
                        top_display = top_10[display_cols].copy()
                        st.dataframe(
                            top_display.style.format({
                                "Revenue CAGR": "{:.1%}",
                                "EPS CAGR": "{:.1%}",
                                "Rule of 40": "{:.1%}",
                                "ROIC": "{:.1%}",
                                "Quarterly Revenue R²": "{:.3f}",
                                "Beta": "{:.2f}",
                                "FCF Yield": "{:.1%}",
                                "PEG Ratio": "{:.2f}",
                                "Final Score": "{:.3f}",
                            }),
                            width="stretch",
                            hide_index=True,
                        )

                        fig_top = go.Figure()
                        fig_top.add_trace(
                            go.Bar(
                                x=top_10["Ticker"],
                                y=top_10["Final Score"],
                                marker_color=C_PRIMARY,
                                text=top_10["Final Score"].map(lambda v: f"{v:.2f}" if pd.notna(v) else ""),
                                textposition="outside",
                            )
                        )
                        fig_top.update_layout(
                            title="Elite Top Stocks Final Ranking",
                            height=360,
                            template=CHART_TEMPLATE,
                            yaxis_title="Final Score",
                        )
                        st.plotly_chart(fig_top, width="stretch")

                        matching_selected = [ticker for ticker in selected if ticker in set(top_10["Ticker"])]
                        if matching_selected:
                            st.info("Selected stocks that also made the final Elite Stocks list: " + ", ".join(matching_selected))

                    with st.expander("Show predictability-approved moat pool"):
                        if moat_pool.empty:
                            st.caption("No moat-analysis pool available.")
                        else:
                            st.dataframe(
                                moat_pool[[
                                    "Ticker", "Company", "Sector", "Shortlist Score", "Predictability Score",
                                    "Moat Score", "Sector Dominance Score", "FCF Quality Score",
                                    "Ecosystem Score", "PEG Ratio", "Final Score", "Moat Notes",
                                ]].style.format({
                                    "Shortlist Score": "{:.3f}",
                                    "Predictability Score": "{:.3f}",
                                    "Moat Score": "{:.3f}",
                                    "Sector Dominance Score": "{:.3f}",
                                    "FCF Quality Score": "{:.3f}",
                                    "Ecosystem Score": "{:.3f}",
                                    "PEG Ratio": "{:.2f}",
                                    "Final Score": "{:.3f}",
                                }),
                                width="stretch",
                                hide_index=True,
                            )

                    with st.expander("Show all quantitative-screen passers"):
                        if quant_pass.empty:
                            st.caption("No companies passed the quantitative screen.")
                        else:
                            st.dataframe(
                                quant_pass[[
                                    "Ticker", "Company", "Sector", "Revenue CAGR", "EPS CAGR",
                                    "Rule of 40", "ROIC", "Quarterly Revenue R²",
                                    "Positive Surprise Quarters", "Shortlist Score",
                                ]].style.format({
                                    "Revenue CAGR": "{:.1%}",
                                    "EPS CAGR": "{:.1%}",
                                    "Rule of 40": "{:.1%}",
                                    "ROIC": "{:.1%}",
                                    "Quarterly Revenue R²": "{:.3f}",
                                    "Shortlist Score": "{:.3f}",
                                }),
                                width="stretch",
                                hide_index=True,
                            )

                    with st.expander("Show companies that passed the predictability test"):
                        if predictability_pass.empty:
                            st.caption("No companies passed the predictability test.")
                        else:
                            st.dataframe(
                                predictability_pass[[
                                    "Ticker", "Company", "Sector", "Quarterly Revenue R²",
                                    "Positive Surprise Quarters", "Earnings Surprise Std (%)",
                                    "Beta", "Low-Vol Growth", "Predictability Score", "Final Score",
                                ]].style.format({
                                    "Quarterly Revenue R²": "{:.3f}",
                                    "Earnings Surprise Std (%)": "{:.2f}",
                                    "Beta": "{:.2f}",
                                    "Predictability Score": "{:.3f}",
                                    "Final Score": "{:.3f}",
                                }),
                                width="stretch",
                                hide_index=True,
                            )

                    with st.expander("Show full screened universe"):
                        if all_rows.empty:
                            st.caption("No screen results available.")
                        else:
                            st.dataframe(
                                all_rows[[
                                    "Ticker", "Company", "Sector", "Passed Quant Screen",
                                    "Passed Predictability Test", "Revenue CAGR", "EPS CAGR",
                                    "Rule of 40", "ROIC", "Quarterly Revenue R²", "Final Score",
                                ]].style.format({
                                    "Revenue CAGR": "{:.1%}",
                                    "EPS CAGR": "{:.1%}",
                                    "Rule of 40": "{:.1%}",
                                    "ROIC": "{:.1%}",
                                    "Quarterly Revenue R²": "{:.3f}",
                                    "Final Score": "{:.3f}",
                                }),
                                width="stretch",
                                hide_index=True,
                            )

    except Exception as e:
        st.error(f"Top Stocks error: {e}")

    # ── Top 50 Price Gainers (Last 3 Years) — independent of Elite screen ─
    try:
        st.markdown("---")
        st.subheader("📈 Top 50 Price Gainers — Last 3 Years")
        st.caption("Stocks from the S&P 500 universe ranked by highest price increase over the past 3 years.")

        run_gainers = st.checkbox("Run Top 50 Gainers", value=True, key="run_gainers_3y")
        if not run_gainers:
            st.info("Enable **Run Top 50 Gainers** above.")
        else:
            with tab_timer("Top 50 Gainers (3Y)"):
                with st.spinner("Fetching 3-year price data for S&P 500 universe..."):
                    universe_syms, _ = load_sp500_universe()
                    gainers_df = _top_price_gainers(tuple(universe_syms), "3y", 60, "Price 3Y Ago ($)")

                if gainers_df.empty:
                    st.warning(
                        "Could not retrieve price data — Yahoo is likely rate-limiting this "
                        "500-stock scan. Wait a few minutes and retry, or set a free-tier "
                        "`TWELVEDATA_API_KEY` / `FMP_API_KEY` as a fallback (see README)."
                    )
                else:
                    st.dataframe(
                        gainers_df.style.format({
                            "Market Cap": _fmt_mcap,
                            "Dividend Yield (%)": _fmt_div,
                            "Price 3Y Ago ($)": "${:.2f}",
                            "Current Price ($)": "${:.2f}",
                            "Change ($)": "${:+.2f}",
                            "Change (%)": "{:+.1f}%",
                        }).map(_clr_pct, subset=["Change (%)"]),
                        width="stretch",
                    )

    except Exception as e:
        st.error(f"Top 50 Gainers error: {e}")

    # ── Top 50 Price Gainers (Last 1 Year) — independent of Elite screen ─
    try:
        st.markdown("---")
        st.subheader("📈 Top 50 Price Gainers — Last 1 Year")
        st.caption("Stocks from the S&P 500 universe ranked by highest price increase over the past 1 year.")

        run_gainers_1y = st.checkbox("Run Top 50 Gainers (1Y)", value=True, key="run_gainers_1y")
        if not run_gainers_1y:
            st.info("Enable **Run Top 50 Gainers (1Y)** above.")
        else:
            with tab_timer("Top 50 Gainers (1Y)"):
                with st.spinner("Fetching 1-year price data for S&P 500 universe..."):
                    universe_syms_1y, _ = load_sp500_universe()
                    gainers_1y_df = _top_price_gainers(tuple(universe_syms_1y), "1y", 20, "Price 1Y Ago ($)")

                if gainers_1y_df.empty:
                    st.warning(
                        "Could not retrieve price data — Yahoo is likely rate-limiting this "
                        "500-stock scan. Wait a few minutes and retry, or set a free-tier "
                        "`TWELVEDATA_API_KEY` / `FMP_API_KEY` as a fallback (see README)."
                    )
                else:
                    st.dataframe(
                        gainers_1y_df.style.format({
                            "Market Cap": _fmt_mcap,
                            "Dividend Yield (%)": _fmt_div,
                            "Price 1Y Ago ($)": "${:.2f}",
                            "Current Price ($)": "${:.2f}",
                            "Change ($)": "${:+.2f}",
                            "Change (%)": "{:+.1f}%",
                        }).map(_clr_pct, subset=["Change (%)"]),
                        width="stretch",
                    )

    except Exception as e:
        st.error(f"Top 50 Gainers (1Y) error: {e}")

    # ── S&P 500 Membership Changes (Last Year) ──────────────────────────
    try:
        st.markdown("---")
        st.subheader("🔄 S&P 500 Membership Changes — Last Year")
        st.caption(
            "Stocks added to and removed from the S&P 500 in the past year, "
            "sourced from the Wikipedia historical changes table."
        )
        record_resource_urls("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")

        @st.cache_data(ttl=3600, show_spinner=False)
        def _load_sp500_changes() -> pd.DataFrame:
            """Parse the S&P 500 historical-changes table from Wikipedia."""
            resp = _requests.get(
                SP500_WIKI_URL,
                headers={"User-Agent": "StockDashboard/1.0 (educational project)"},
                timeout=15,
            )
            resp.raise_for_status()
            # Wrap in StringIO: pandas 2+/3 treats a bare HTML string as a file
            # path ("No such file or directory: <!DOCTYPE html>…").
            tables = pd.read_html(StringIO(resp.text))
            if len(tables) < 2:
                return pd.DataFrame()
            changes = tables[1]
            # Flatten multi-level columns if present
            if isinstance(changes.columns, pd.MultiIndex):
                changes.columns = [
                    " ".join(str(c) for c in col).strip() for col in changes.columns
                ]
            return changes

        run_changes = st.checkbox("Run S&P 500 Membership Changes", value=True, key="run_sp500_changes")
        changes_df = pd.DataFrame()
        if run_changes:
            with st.spinner("Loading S&P 500 membership changes..."):
                changes_df = _load_sp500_changes()

        if not run_changes:
            st.info("Enable **Run S&P 500 Membership Changes** above.")
        elif changes_df.empty:
            st.warning("Could not retrieve S&P 500 changes data.")
        else:
            with tab_timer("S&P 500 changes"):
                # Identify the date column
                date_col = None
                for c in changes_df.columns:
                    if "date" in c.lower():
                        date_col = c
                        break
                if date_col is None:
                    date_col = changes_df.columns[0]

                changes_df[date_col] = pd.to_datetime(changes_df[date_col], errors="coerce")
                one_year_ago = pd.Timestamp.now() - pd.Timedelta(days=365)
                recent = changes_df[changes_df[date_col] >= one_year_ago].copy()

                if recent.empty:
                    st.info("No S&P 500 membership changes found in the last year.")
                else:
                    # Identify added / removed ticker columns
                    added_ticker_col = None
                    added_name_col = None
                    removed_ticker_col = None
                    removed_name_col = None
                    reason_col = None
                    for c in recent.columns:
                        cl = c.lower()
                        if "added" in cl and "ticker" in cl:
                            added_ticker_col = c
                        elif "added" in cl and ("security" in cl or "name" in cl):
                            added_name_col = c
                        elif "removed" in cl and "ticker" in cl:
                            removed_ticker_col = c
                        elif "removed" in cl and ("security" in cl or "name" in cl):
                            removed_name_col = c
                        elif "reason" in cl:
                            reason_col = c

                    # -- Fetch price / market-cap data for all tickers in changes --
                    @st.cache_data(ttl=3600, show_spinner=False)
                    def _fetch_change_prices(tickers_tuple: tuple) -> dict:
                        """Return {ticker: {price_1y, price_now, mcap}} via yfinance."""
                        def _one(sym):
                            try:
                                tk, hist = yf_history_safe(sym, period="1y")
                                if hist.empty:
                                    return sym, {}
                                hist.index = hist.index.tz_localize(None) if hist.index.tz else hist.index
                                close = hist["Close"].dropna()
                                price_1y = float(close.iloc[0]) if len(close) > 0 else None
                                price_now = float(close.iloc[-1]) if len(close) > 0 else None
                                info = tk.info or {}
                                mcap = info.get("marketCap", None)
                                return sym, {"price_1y": price_1y, "price_now": price_now, "mcap": mcap}
                            except Exception:
                                return sym, {}
                        out = {}
                        with ThreadPoolExecutor(max_workers=5) as ex:
                            for sym, data in ex.map(lambda s: _one(s), tickers_tuple):
                                out[sym] = data
                        return out

                    all_change_tickers = set()
                    if added_ticker_col:
                        all_change_tickers.update(
                            recent[added_ticker_col].dropna().astype(str).str.strip().loc[lambda s: s != ""].tolist()
                        )
                    if removed_ticker_col:
                        all_change_tickers.update(
                            recent[removed_ticker_col].dropna().astype(str).str.strip().loc[lambda s: s != ""].tolist()
                        )

                    price_data = {}
                    if all_change_tickers:
                        with st.spinner(f"Fetching price data for {len(all_change_tickers)} tickers..."):
                            price_data = _fetch_change_prices(tuple(sorted(all_change_tickers)))

                    def _fmt_mcap_chg(val):
                        if not isinstance(val, (int, float)) or pd.isna(val):
                            return "N/A"
                        if val >= 1e12:
                            return f"${val/1e12:.2f}T"
                        if val >= 1e9:
                            return f"${val/1e9:.1f}B"
                        if val >= 1e6:
                            return f"${val/1e6:.0f}M"
                        return f"${val:,.0f}"

                    def _enrich(disp_df, ticker_col_name):
                        """Add Price 1Y Ago, Current Price, Market Cap columns."""
                        p1y, pnow, mcaps = [], [], []
                        for t in disp_df[ticker_col_name]:
                            d = price_data.get(str(t).strip(), {})
                            p1y.append(d.get("price_1y"))
                            pnow.append(d.get("price_now"))
                            mcaps.append(d.get("mcap"))
                        disp_df["Price 1Y Ago ($)"] = p1y
                        disp_df["Current Price ($)"] = pnow
                        disp_df["Market Cap"] = mcaps
                        return disp_df

                    # ── Newly Joined ──
                    st.subheader("🟢 Newly Added to S&P 500 (Last Year)")
                    if added_ticker_col:
                        joined = recent[recent[added_ticker_col].notna() & (recent[added_ticker_col].astype(str).str.strip() != "")].copy()
                        if joined.empty:
                            st.info("No additions found in the last year.")
                        else:
                            display_cols = [date_col, added_ticker_col]
                            if added_name_col:
                                display_cols.append(added_name_col)
                            if reason_col:
                                display_cols.append(reason_col)
                            disp = joined[display_cols].copy()
                            disp[date_col] = disp[date_col].dt.strftime("%b %d, %Y")
                            disp = disp.rename(columns={
                                date_col: "Effective Date",
                                added_ticker_col: "Ticker",
                                **(({added_name_col: "Company"}) if added_name_col else {}),
                                **(({reason_col: "Reason"}) if reason_col else {}),
                            })
                            disp = _enrich(disp, "Ticker")
                            disp = disp.reset_index(drop=True)
                            disp.index = disp.index + 1
                            disp.index.name = "#"
                            st.dataframe(
                                disp.style.format({
                                    "Price 1Y Ago ($)": lambda v: f"${v:.2f}" if isinstance(v, (int, float)) and pd.notna(v) else "N/A",
                                    "Current Price ($)": lambda v: f"${v:.2f}" if isinstance(v, (int, float)) and pd.notna(v) else "N/A",
                                    "Market Cap": _fmt_mcap_chg,
                                }),
                                width="stretch",
                            )
                    else:
                        st.warning("Could not identify the 'Added' ticker column in the changes table.")

                    # ── Removed ──
                    st.subheader("🔴 Removed from S&P 500 (Last Year)")
                    if removed_ticker_col:
                        left = recent[recent[removed_ticker_col].notna() & (recent[removed_ticker_col].astype(str).str.strip() != "")].copy()
                        if left.empty:
                            st.info("No removals found in the last year.")
                        else:
                            display_cols = [date_col, removed_ticker_col]
                            if removed_name_col:
                                display_cols.append(removed_name_col)
                            if reason_col:
                                display_cols.append(reason_col)
                            disp = left[display_cols].copy()
                            disp[date_col] = disp[date_col].dt.strftime("%b %d, %Y")
                            disp = disp.rename(columns={
                                date_col: "Effective Date",
                                removed_ticker_col: "Ticker",
                                **(({removed_name_col: "Company"}) if removed_name_col else {}),
                                **(({reason_col: "Reason"}) if reason_col else {}),
                            })
                            disp = _enrich(disp, "Ticker")
                            disp = disp.reset_index(drop=True)
                            disp.index = disp.index + 1
                            disp.index.name = "#"
                            st.dataframe(
                                disp.style.format({
                                    "Price 1Y Ago ($)": lambda v: f"${v:.2f}" if isinstance(v, (int, float)) and pd.notna(v) else "N/A",
                                    "Current Price ($)": lambda v: f"${v:.2f}" if isinstance(v, (int, float)) and pd.notna(v) else "N/A",
                                    "Market Cap": _fmt_mcap_chg,
                                }),
                                width="stretch",
                            )
                    else:
                        st.warning("Could not identify the 'Removed' ticker column in the changes table.")

    except Exception as e:
        st.error(f"S&P 500 Membership Changes error: {e}")


# ======================================================================
# TAB 3 - PRICE TARGETS
# ======================================================================
if _view == "targets":
    try:
        view_header("targets")
        st.subheader("Prophet Price Targets")
        st.caption("Predicted prices at +30d, +180d, +1yr. Cached 1hr after first run.")
        run_t = st.checkbox("Run Price Targets (Prophet)", value=True, key="run_targets")

        if not run_t:
            st.info("Enable **Run Price Targets** above.")
        else:
            with tab_timer("Price Targets"):
                tgt = []
                record_resource_urls(YAHOO_FINANCE_URL)

                def _f(p, c):
                    if not p:
                        return "N/A"
                    arrow = "▲" if (c or 0) > 0 else "▼"
                    return f"${p:.2f} ({arrow}{abs(c or 0):.1f}%)"

                # Run every ticker's Prophet fit in parallel. Prophet (cmdstanpy) is
                # native and releases the GIL, so threads give a real speedup - much
                # faster than the old one-at-a-time loop with per-ticker sleeps.
                pt_results = _par_progress(prophet_multi_horizon, selected, n=6, label="price targets")
                for t in selected:
                    r = pt_results.get(t)
                    if r:
                        tgt.append({
                            "Ticker": t, "Current ($)": r["current"],
                            "+30 Days": _f(r["p30"], r["chg30"]),
                            "+180 Days": _f(r["p180"], r["chg180"]),
                            "+1 Year": _f(r["p365"], r["chg365"]),
                            "30d%": r["chg30"], "180d%": r["chg180"], "1yr%": r["chg365"],
                        })

                if not tgt:
                    try:
                        import prophet  # noqa: F401
                        st.warning(
                            "No forecasts came back for the selected stocks. This is "
                            "usually a **data** issue, not Prophet: Yahoo may be "
                            "rate-limiting (wait a minute and retry / Clear Cache), or "
                            "the tickers are too new to have enough price history for a "
                            "forecast. Try larger, established tickers (e.g. AAPL, QQQ)."
                        )
                    except ImportError:
                        st.error("Prophet isn't installed. Run: `pip install prophet`")
                else:
                    df_t = pd.DataFrame(tgt)
                    st.dataframe(
                        df_t[["Ticker","Current ($)","+30 Days","30d%","+180 Days","180d%","+1 Year","1yr%"]].style.map(
                            _clr_pct, subset=["30d%","180d%","1yr%"]
                        ),
                        width="stretch", hide_index=True
                    )

                    st.subheader("Individual Charts")
                    for t in selected:
                        r = prophet_multi_horizon(t)
                        if not r or not len(r.get("ds_forecast", [])):
                            continue
                        label = f"{t}  |  Now:${r['current']:.2f}  30d:${r.get('p30') or 0:.2f}  180d:${r.get('p180') or 0:.2f}  1yr:${r.get('p365') or 0:.2f}"
                        with st.expander(label):
                            fig = go.Figure()
                            dh = pd.to_datetime(r["ds_history"])
                            df_fc = pd.to_datetime(r["ds_forecast"])
                            fig.add_trace(go.Scatter(x=dh, y=r["y_history"], name="Historical",
                                                      mode="lines", line={"color": C_PRIMARY}))
                            fig.add_trace(go.Scatter(
                                x=list(df_fc) + list(df_fc[::-1]),
                                y=list(r["yhat_upper"]) + list(r["yhat_lower"][::-1]),
                                fill="toself", fillcolor="rgba(0,180,100,0.1)",
                                line={"color": "rgba(0,0,0,0)"}, name="90% CI"
                            ))
                            fig.add_trace(go.Scatter(x=df_fc, y=r["yhat"], name="Forecast",
                                                      mode="lines", line={"color": "green", "width": 2}))
                            today = pd.Timestamp.now()
                            fc_s = pd.Series(r["yhat"], index=df_fc)
                            for days, lbl, col in [(30, "+30d", "blue"), (180, "+180d", "purple"), (365, "+1yr", "red")]:
                                near = fc_s[fc_s.index >= today + pd.Timedelta(days=days)]
                                if not near.empty:
                                    fig.add_trace(go.Scatter(
                                        x=[near.index[0]], y=[near.iloc[0]], mode="markers+text",
                                        marker={"size": 12, "color": col, "symbol": "diamond"},
                                        text=[f"{lbl}:${near.iloc[0]:.2f}"],
                                        textposition="top center", name=lbl
                                    ))
                            for yr in range(dh.min().year, pd.to_datetime(df_fc[-1]).year + 2):
                                fig.add_vline(
                                    x=pd.Timestamp(f"{yr}-01-01").timestamp() * 1000,
                                    line_dash="dot", line_color="lightgray", line_width=1,
                                    annotation_text=str(yr), annotation_position="top"
                                )
                            fig.update_layout(title=f"{t} \u2014 Price Targets", xaxis_title="Date",
                                              yaxis_title="Price ($)", height=560, template=CHART_TEMPLATE)
                            st.plotly_chart(fig, width="stretch")
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Current", f"${r['current']:.2f}")
                            c2.metric("+30d", f"${r.get('p30') or 0:.2f}", delta=f"{r.get('chg30') or 0:+.1f}%")
                            c3.metric("+180d", f"${r.get('p180') or 0:.2f}", delta=f"{r.get('chg180') or 0:+.1f}%")
                            c4.metric("+1yr", f"${r.get('p365') or 0:.2f}", delta=f"{r.get('chg365') or 0:+.1f}%")

    except Exception as e:
        st.error(f"Price Targets error: {e}")


# ======================================================================
# TAB 3 - BUY SIGNALS
# ======================================================================
if _view == "buysignals":
    try:
        view_header("buysignals")
        st.subheader("Buy Signal Analysis")
        st.caption("6 signals -> composite buy score (0-100). Cached 30min.")

        run_buysignal = st.checkbox("Run Buy Signals", value=True, key="run_buysignal")
        if not run_buysignal:
            st.info("Enable **Run Buy Signals** above.")
        else:
            with tab_timer("Buy Signals"):
                record_resource_urls(YAHOO_FINANCE_URL, QUIVER_QUANT_URL)

                sent_map = {}
                try:
                    sn = get_news_all(tuple(selected))
                    if not sn.empty:
                        sent_map = dict(zip(sn["Ticker"], sn["Avg Sentiment"].fillna(0.0), strict=False))
                except Exception:
                    pass
                cong_map = {}
                try:
                    pres = get_congress_pressure(tuple(selected), 90, get_congress_runtime_key())
                    if not pres.empty:
                        cong_map = {
                            row["Ticker"]: (int(row["Buys"]), int(row["Sells"]))
                            for _, row in pres.iterrows()
                        }
                except Exception:
                    pass

                sumrows, allsig = [], {}
                _bs_prog = st.progress(0)
                _bs_status = st.empty()
                for i, t in enumerate(selected):
                    _bs_prog.progress((i + 1) / len(selected))
                    _bs_status.caption(f"⏳ Buy signals: {i + 1} / {len(selected)} — {t}")
                    if i > 0:
                        time.sleep(0.4 + random.uniform(0, 0.3))
                    try:
                        az, bm, _ = get_buy_signal(t)
                        if az is None:
                            continue
                        buys, sells = cong_map.get(t, (0, 0))
                        sent = sent_map.get(t, 0.0)
                        try:
                            p30 = (prophet_multi_horizon(t) or {}).get("p30")
                        except Exception:
                            p30 = None
                        sig = az.today_signal(p30=p30, sentiment_score=sent,
                                               congress_buys=buys, congress_sells=sells)
                        allsig[t] = (sig, az)
                        sp = int(sig["composite_score"] * 100)
                        sumrows.append({
                            "Ticker": t, "Current ($)": sig["current_price"],
                            "Today Score": f"{sp}/100",
                            "Recommendation": sig["recommendation"],
                            "Best Month": f"{bm['best_month_name']} ({bm['best_vs_avg']:+.1f}%)",
                            "Worst Month": f"{bm['worst_month_name']} ({bm['worst_vs_avg']:+.1f}%)",
                        })
                    except Exception as ex:
                        st.warning(f"{t}: {ex}")
                _bs_prog.empty()
                _bs_status.caption(f"✅ Buy signals: {len(selected)} / {len(selected)}")

                if sumrows:
                    def _rec(v):
                        return {
                            "STRONG BUY": "background-color:#c6efce;color:#276221;font-weight:bold",
                            "BUY": "background-color:#d5e8d4;color:#276221",
                            "HOLD / WATCH": "background-color:#fff2cc;color:#7d6608",
                            "WAIT": "background-color:#fce4ec;color:#9c0006",
                            "AVOID TODAY": "background-color:#ffc7ce;color:#9c0006;font-weight:bold",
                        }.get(v, "")

                    st.dataframe(
                        pd.DataFrame(sumrows)[["Ticker","Current ($)","Today Score","Recommendation","Best Month","Worst Month"]].style.map(
                            _rec, subset=["Recommendation"]
                        ),
                        width="stretch", hide_index=True,
                    )

                    st.subheader("Signal Breakdown by Stock")
                    for t, (sig, _az) in allsig.items():
                        sp = int(sig["composite_score"] * 100)
                        bc = C_UP if sp >= 70 else C_FLAT if sp >= 45 else C_DOWN
                        with st.expander(f"{t}  |  {sp}/100  |  {sig['recommendation']}  |  ${sig['current_price']:.2f}"):
                            st.markdown(
                                f'<div style="background:#eee;border-radius:8px;height:30px;width:100%;margin-bottom:10px">'
                                f'<div style="background:{bc};border-radius:8px;height:30px;width:{sp}%;'
                                f'display:flex;align-items:center;justify-content:center;color:white;font-weight:bold">'
                                f'{sp}/100 \u2014 {sig["recommendation"]}</div></div>',
                                unsafe_allow_html=True
                            )
                            srows = []
                            for sname, score in sig["scores"].items():
                                srows.append({
                                    "Signal": sname,
                                    "Score": f"{score:.2f}",
                                    "Weight": f"{int(sig['weights'][sname]*100)}%",
                                    "Stars": "\u2605" * max(0, round(score * 5)),
                                    "Detail": sig["notes"][sname],
                                })

                            def _sc(v):
                                try:
                                    v2 = float(v)
                                    if v2 >= 0.7: return "background-color:#c6efce;color:#276221"
                                    if v2 >= 0.5: return "background-color:#fff2cc;color:#7d6608"
                                    return "background-color:#fce4ec;color:#9c0006"
                                except Exception:
                                    return ""

                            st.dataframe(
                                pd.DataFrame(srows).style.map(_sc, subset=["Score"]),
                                width="stretch", hide_index=True,
                            )
                            _, _, prof = get_buy_signal(t)
                            if not prof.empty:
                                st.markdown("**Monthly Seasonal Profile** (lower = historically cheaper)")
                                cm = pd.Timestamp.now().month
                                cmn = MONTH_NAMES[cm]
                                cols_s = [
                                    C_UP if r == 1 else C_UP if r <= 3
                                    else C_FLAT if r <= 9 else C_DOWN
                                    for r in prof["rank"]
                                ]
                                fg = go.Figure(go.Bar(
                                    x=prof["month_name"], y=prof["vs_avg_%"],
                                    marker_color=cols_s,
                                    text=[f"{v:+.1f}%" for v in prof["vs_avg_%"]],
                                    textposition="outside"
                                ))
                                fg.add_shape(type="line", x0=cmn, x1=cmn, y0=0, y1=1, yref="paper",
                                             line={"dash": "dash", "color": C_REF, "width": 2})
                                fg.add_annotation(x=cmn, y=1.05, yref="paper", text="Today",
                                                   showarrow=False, font={"color": C_REF, "size": 11})
                                fg.update_layout(
                                    title=f"{t} \u2014 Seasonal Profile",
                                    xaxis_title="Month", yaxis_title="% vs Avg",
                                    height=280, template=CHART_TEMPLATE,
                                    yaxis={"ticksuffix": "%"}
                                )
                                st.plotly_chart(fg, width="stretch")

    except Exception as e:
        st.error(f"Buy Signals error: {e}")


# ======================================================================
# TAB 4 - PRICE HISTORY
# ======================================================================
if _view == "history":
    try:
        view_header("history")
        st.subheader(f"Price History ({period})")
        run_history = st.checkbox("Run Price History", value=True, key="run_history")
        if not run_history:
            st.info("Enable **Run Price History** above.")
        else:
            with tab_timer("Price History"):
                record_resource_urls(YAHOO_FINANCE_URL)
                from prediction.candle_behavior import analyze_candle_behavior

                run_auto_overlay = st.checkbox("Overlay Auto Best Forecast (runs ARIMA+Prophet per stock)", value=True, key="run_auto_overlay")
                hmap = _par_progress(load_history, selected, period, n=12, label="price history")
                auto_map = _par_progress(get_auto_best_forecast, selected, 30, bt_cutoff, True, n=12, label="auto forecasts") if run_auto_overlay else {}

                st.markdown("**Normalised Return Comparison** (base = 100)")
                fig_c = go.Figure()
                for t in selected:
                    h = hmap.get(t, pd.DataFrame())
                    if not h.empty:
                        norm = h["Close"] / h["Close"].iloc[0] * 100
                        fig_c.add_trace(go.Scatter(x=h.index, y=norm, mode="lines", name=t))
                fig_c.add_hline(y=100, line_dash="dot", line_color="gray", line_width=1)
                fig_c.update_layout(xaxis_title="Date", yaxis_title="Index",
                                     height=380, template=CHART_TEMPLATE)
                st.plotly_chart(fig_c, width="stretch")

                st.markdown("---")
                if run_auto_overlay:
                    st.caption("Dashed line = Auto Best 30-day forecast chosen from recent backtest accuracy.")
                cols2 = st.columns(2)
                for i, t in enumerate(selected):
                    h = hmap.get(t, pd.DataFrame())
                    if h.empty:
                        continue
                    cur = float(h["Close"].iloc[-1])
                    pct = (cur - float(h["Close"].iloc[0])) / float(h["Close"].iloc[0]) * 100
                    auto = auto_map.get(t, {})
                    behavior = analyze_candle_behavior(h)
                    bias_color = {
                        "bullish": "seagreen",
                        "bearish": "crimson",
                    }.get(behavior["bias"], "darkorange")
                    confidence_pct = int(round(float(behavior["confidence"]) * 100))
                    fig = go.Figure()
                    fig.add_trace(go.Candlestick(
                        x=h.index,
                        open=h["Open"],
                        high=h["High"],
                        low=h["Low"],
                        close=h["Close"],
                        name="Candles",
                        increasing_line_color="seagreen",
                        decreasing_line_color="crimson",
                    ))
                    fig.add_trace(go.Bar(
                        x=h.index, y=h["Volume"], name="Volume", yaxis="y2",
                        marker_color="rgba(200,200,200,0.3)", showlegend=False
                    ))

                    title = f"{t} | {behavior['prediction']} | {pct:+.1f}%"
                    if auto and isinstance(auto.get("forecast"), pd.Series) and not auto["forecast"].empty:
                        fc = auto["forecast"]
                        lo = auto.get("forecast_lower")
                        hi = auto.get("forecast_upper")
                        model_name = auto.get("model", "Auto Best")
                        forecast_color = "darkorange" if model_name == "Prophet" else "firebrick"
                        band_color = "rgba(255,165,0,0.12)" if model_name == "Prophet" else "rgba(220,50,50,0.10)"
                        if isinstance(lo, pd.Series) and isinstance(hi, pd.Series) and not lo.empty and not hi.empty:
                            fig.add_trace(go.Scatter(
                                x=list(fc.index) + list(fc.index[::-1]),
                                y=list(hi.values) + list(lo.values[::-1]),
                                fill="toself", fillcolor=band_color,
                                line={"color": "rgba(0,0,0,0)"}, name="Auto Best CI"
                            ))
                        fig.add_trace(go.Scatter(
                            x=fc.index, y=fc.values, name=f"Auto Best ({model_name})",
                            mode="lines+markers",
                            line={"color": forecast_color, "dash": "dash", "width": 2}
                        ))
                        day30 = float(fc.iloc[-1])
                        day30_pct = (day30 - cur) / cur * 100 if cur else None
                        mape = auto.get("metrics", {}).get("MAPE (%)")
                        title += f" | {model_name}"
                        if isinstance(mape, (int, float)):
                            title += f" MAPE {mape:.1f}%"
                        if isinstance(day30_pct, (int, float)):
                            title += f" | Day-30 {day30_pct:+.1f}%"

                    if behavior.get("breakout_level") is not None:
                        fig.add_hline(
                            y=float(behavior["breakout_level"]),
                            line_dash="dot",
                            line_color="rgba(46, 204, 113, 0.65)",
                            annotation_text="Breakout Level",
                            annotation_position="top left",
                        )
                    if behavior.get("breakdown_level") is not None:
                        fig.add_hline(
                            y=float(behavior["breakdown_level"]),
                            line_dash="dot",
                            line_color="rgba(231, 76, 60, 0.65)",
                            annotation_text="Support Level",
                            annotation_position="bottom left",
                        )

                    fig.add_annotation(
                        xref="paper", yref="paper",
                        x=1.01, y=0.98,
                        xanchor="left", yanchor="top",
                        showarrow=False,
                        align="left",
                        bordercolor=bias_color,
                        borderwidth=1,
                        borderpad=6,
                        bgcolor="rgba(255,255,255,0.94)",
                        font={"color": bias_color, "size": 12},
                        text=(
                            f"<b>Candle Prediction</b><br>{behavior['prediction']}"
                            f"<br>Bias: {behavior['bias'].title()}"
                            f"<br>Confidence: {confidence_pct}%"
                        ),
                    )

                    fig.update_layout(
                        title=title,
                        yaxis2={"overlaying": "y", "side": "right", "showgrid": False},
                        height=380,
                        template=CHART_TEMPLATE,
                        legend={"x": 1.01, "y": 0.72, "xanchor": "left", "yanchor": "top"},
                        margin={"r": 190},
                        xaxis_rangeslider_visible=False,
                    )
                    cols2[i % 2].plotly_chart(fig, width="stretch")
                    m1, m2, m3, m4 = cols2[i % 2].columns(4)
                    m1.metric("Current", f"${cur:.2f}")
                    m2.metric("Period Return", f"{pct:+.1f}%")
                    m3.metric("Candle Behavior", behavior["prediction"])
                    m4.metric("Confidence", f"{confidence_pct}%")
                    cols2[i % 2].caption(behavior["summary"])

    except Exception as e:
        st.error(f"Price History error: {e}")


# ======================================================================
# TAB 5 - PROPHET FORECAST
# ======================================================================
if _view == "prophet":
    try:
        view_header("prophet")
        st.subheader("12-Month Prophet Forecast")
        if not run_prophet:
            st.info("Enable **Prophet 12-Month** in the sidebar.")
        else:
            with tab_timer("Prophet Forecast"):
                record_resource_urls(YAHOO_FINANCE_URL)
                try:
                    from prediction.prophet_utils import (
                        prepare_prophet_training_series,
                        run_prophet_forecast,
                        summarize_prophet_outlook,
                    )
                except ImportError:
                    st.error("Run: pip install prophet")
                    st.stop()

                from prediction.candle_behavior import analyze_candle_behavior as _acb_prophet

                _proph_prog = st.progress(0)
                _proph_status = st.empty()
                for _pi, t in enumerate(selected):
                    _proph_prog.progress((_pi + 1) / len(selected))
                    _proph_status.caption(f"⏳ Prophet forecasts: {_pi + 1} / {len(selected)} — {t}")
                    if _pi > 0:
                        time.sleep(0.5 + random.uniform(0, 0.5))
                    h = load_history(t, "max")
                    if h.empty:
                        st.warning(f"No data for {t}")
                        continue
                    close = h["Close"].dropna()
                    close.index = close.index.tz_localize(None) if close.index.tz else close.index
                    training = prepare_prophet_training_series(close, max_years=5)
                    train_close = training["series"]
                    if train_close.empty:
                        st.warning(f"No usable history for {t}")
                        continue
                    prophet_result = run_prophet_forecast(train_close, periods=252, freq="B")
                    dfp = prophet_result["history_frame"]
                    fcf = prophet_result["forecast_future"].copy()
                    outlook = summarize_prophet_outlook(dfp, fcf)
                    behavior = _acb_prophet(h)
                    forecast_color = {
                        "up": "seagreen",
                        "down": "crimson",
                    }.get(outlook["forecast_direction"], "darkorange")

                    last_tr = dfp["ds"].iloc[-1]
                    cur = float(dfp["y"].iloc[-1])
                    ep = float(fcf["yhat"].iloc[-1])
                    chg = (ep - cur) / cur * 100

                    with st.expander(
                        f"{t}  |  Current:${cur:.2f}  12mo:${ep:.2f}  ({chg:+.1f}%)",
                        expanded=True
                    ):
                        rec = dfp  # show full history from stock creation
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=rec["ds"], y=rec["y"], name="Historical",
                                                  mode="lines", line={"color": C_PRIMARY}))
                        fig.add_trace(go.Scatter(
                            x=list(fcf["ds"]) + list(fcf["ds"][::-1]),
                            y=list(fcf["yhat_upper"]) + list(fcf["yhat_lower"][::-1]),
                            fill="toself", fillcolor="rgba(255,165,0,0.15)",
                            line={"color": "rgba(0,0,0,0)"}, name="95% CI"
                        ))
                        fig.add_trace(go.Scatter(x=fcf["ds"], y=fcf["yhat"], name="Forecast",
                                                  mode="lines", line={"color": forecast_color, "dash": "dot", "width": 2}))
                        for yr in range(rec["ds"].min().year, fcf["ds"].max().year + 1):
                            fig.add_vline(
                                x=pd.Timestamp(f"{yr}-01-01").timestamp() * 1000,
                                line_dash="dot", line_color="lightgray", line_width=1,
                                annotation_text=str(yr), annotation_position="top"
                            )
                        # --- Chart Behavior annotation (right side, below legend) ---
                        conf_pct = int(behavior["confidence"] * 100)
                        bias_color = {"bullish": "seagreen", "bearish": "crimson", "neutral": "darkorange"}.get(behavior["bias"], "gray")
                        bk_up = f"${behavior['breakout_level']:.2f}" if behavior.get("breakout_level") else "N/A"
                        bk_dn = f"${behavior['breakdown_level']:.2f}" if behavior.get("breakdown_level") else "N/A"
                        sr = f"{behavior['short_return_pct']:+.1f}%" if behavior.get("short_return_pct") is not None else "N/A"
                        fig.add_annotation(
                            xref="paper", yref="paper",
                            x=1.01, y=0.78,
                            xanchor="left", yanchor="top",
                            showarrow=False,
                            align="left",
                            bordercolor=bias_color,
                            borderwidth=1,
                            borderpad=6,
                            bgcolor="rgba(255,255,255,0.94)",
                            font={"color": bias_color, "size": 11},
                            text=(
                                f"<b>Chart Behavior</b><br>"
                                f"{behavior['prediction']}<br>"
                                f"Bias: {behavior['bias'].title()}<br>"
                                f"Confidence: {conf_pct}%<br>"
                                f"5d Return: {sr}<br>"
                                f"Breakout: {bk_up}<br>"
                                f"Support: {bk_dn}"
                            ),
                        )

                        # Clip x-axis to actual data range so chart doesn't show empty future years
                        fig.update_layout(title=f"{t} \u2014 Prophet 12-Month",
                                          xaxis_title="Date", yaxis_title="Price ($)",
                                          xaxis_range=[rec["ds"].min(), fcf["ds"].max() + pd.Timedelta(days=10)],
                                          height=620, template=CHART_TEMPLATE,
                                          legend={"x": 1.01, "y": 1.0, "xanchor": "left", "yanchor": "top"},
                                          margin={"r": 180})
                        st.plotly_chart(fig, width="stretch")

                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Current", f"${cur:.2f}")
                        c2.metric("12mo Target", f"${ep:.2f}")
                        c3.metric("Expected Return", f"{chg:+.1f}%", delta=f"{chg:+.1f}%")
                        c4.metric("Trend Outlook", outlook["label"])
                        st.caption(outlook["summary"])
                _proph_prog.empty()
                _proph_status.caption(f"✅ Prophet forecasts: {len(selected)} / {len(selected)}")

        # Sentiment-Enhanced Prophet
        st.markdown("---")
        st.subheader("Sentiment-Enhanced Prophet (30d)")
        if not run_prophet_sentiment:
            st.info("Enable **Sentiment-Enhanced Prophet** in the sidebar.")
        else:
            with tab_timer("Sentiment Prophet"):
                try:
                    from prediction.StockPredictorProphetSentiment import StockPredictorProphetSentiment
                except ImportError:
                    st.error("Could not import StockPredictorProphetSentiment.")
                    st.stop()

                ps = StockPredictorProphetSentiment(forecast_days=30)
                crows = []
                _sp_prog = st.progress(0)
                _sp_status = st.empty()
                for _si, t in enumerate(selected):
                    _sp_prog.progress((_si + 1) / len(selected))
                    _sp_status.caption(f"⏳ Sentiment Prophet: {_si + 1} / {len(selected)} — {t}")
                    if _si > 0:
                        time.sleep(0.5 + random.uniform(0, 0.5))
                    res = ps.forecast(t)
                    if not res:
                        st.warning(f"Could not forecast {t}.")
                        continue
                    mx = ps.compare_metrics(res)
                    crows.append(mx)
                    dh = pd.to_datetime(res["ds_history"])
                    yh = res["y_history"]
                    msk = dh >= (pd.Timestamp.now() - pd.Timedelta(days=90))
                    df_fc = pd.to_datetime(res["ds_forecast"])
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=dh[msk], y=yh[msk], name="Historical",
                                              mode="lines", line={"color": C_PRIMARY}))
                    fig.add_trace(go.Scatter(x=df_fc, y=res["yhat_plain"], name="Plain",
                                              mode="lines+markers", line={"color": "gray", "dash": "dot"}))
                    fig.add_trace(go.Scatter(x=df_fc, y=res["yhat_sentiment"], name="Sentiment-Adj",
                                              mode="lines+markers", line={"color": "darkorange", "width": 2.5}))
                    fig.add_trace(go.Scatter(
                        x=list(df_fc) + list(df_fc[::-1]),
                        y=list(res["yhat_upper"]) + list(res["yhat_lower"][::-1]),
                        fill="toself", fillcolor="rgba(255,165,0,0.12)",
                        line={"color": "rgba(0,0,0,0)"}, name="CI"
                    ))
                    sd = "Bullish" if res["adjustment_pct"] > 0 else "Bearish" if res["adjustment_pct"] < 0 else "Neutral"
                    fig.update_layout(
                        title=f"{t} | {sd} ({res['sentiment_score']:+.3f}) | Adj:{res['adjustment_pct']:+.1f}%",
                        xaxis_title="Date", yaxis_title="Price ($)",
                        height=400, template=CHART_TEMPLATE
                    )
                    st.plotly_chart(fig, width="stretch")
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Current", f"${res['current_price']:.2f}")
                    c2.metric("Plain 30d", mx["Plain Prophet (30d)"])
                    c3.metric("Sentiment 30d", mx["Sentiment-Adjusted (30d)"])
                    c4.metric("Lift", mx["Sentiment Lift ($)"])
                    c5.metric("Adj", mx["Adjustment Applied"])
                    st.markdown("---")
                _sp_prog.empty()
                _sp_status.caption(f"✅ Sentiment Prophet: {len(selected)} / {len(selected)}")
                if crows:
                    st.subheader("Summary")
                    cd = pd.DataFrame(crows)[["Ticker","Current Price","Plain Prophet (30d)",
                                               "Sentiment-Adjusted (30d)","Sentiment Lift ($)","Adjustment Applied","Signal"]]
                    st.dataframe(cd, width="stretch", hide_index=True)

    except Exception as e:
        st.error(f"Prophet tab error: {e}")


# ======================================================================
# TAB 6 - ARIMA FORECAST
# ======================================================================
if _view == "arima":
    try:
        view_header("arima")
        st.subheader("30-Day ARIMA Forecast")
        st.caption("ARIMA(5,1,0) with 90% confidence intervals. Cached 1hr.")
        if not run_arima:
            st.info("Enable **ARIMA 30-Day** in the sidebar.")
        else:
            with tab_timer("ARIMA Forecast"):
                record_resource_urls(YAHOO_FINANCE_URL)
                arows = []
                _ar_prog = st.progress(0)
                _ar_status = st.empty()
                for i, t in enumerate(selected):
                    _ar_prog.progress((i + 1) / len(selected))
                    _ar_status.caption(f"⏳ ARIMA forecasts: {i + 1} / {len(selected)} — {t}")
                    if i > 0:
                        time.sleep(0.5 + random.uniform(0, 0.5))
                    fc, lo, hi = get_arima_cached(t)
                    if fc is None:
                        st.warning(f"Could not forecast {t}. Not enough data or model failed to converge.")
                        continue
                    h = load_history(t, "1y")
                    if h.empty:
                        continue
                    cur = float(h["Close"].iloc[-1])
                    d30 = float(fc.iloc[-1])
                    pct = (d30 - cur) / cur * 100
                    arows.append({
                        "Ticker": t, "Current ($)": round(cur, 2),
                        "Day-1": round(float(fc.iloc[0]), 2),
                        "Day-30": round(d30, 2),
                        "Change (%)": round(pct, 2),
                        "90% CI Low": round(float(lo.iloc[-1]), 2) if lo is not None else None,
                        "90% CI High": round(float(hi.iloc[-1]), 2) if hi is not None else None,
                    })
                    with st.expander(f"{t}  |  Current:${cur:.2f}  Day-30:${d30:.2f}  ({pct:+.1f}%)"):
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=h.index, y=h["Close"], name="Historical",
                                                  mode="lines", line={"color": C_PRIMARY}))
                        if lo is not None and hi is not None:
                            fig.add_trace(go.Scatter(
                                x=list(fc.index) + list(fc.index[::-1]),
                                y=list(hi.values) + list(lo.values[::-1]),
                                fill="toself", fillcolor="rgba(220,50,50,0.1)",
                                line={"color": "rgba(0,0,0,0)"}, name="90% CI"
                            ))
                        fig.add_trace(go.Scatter(x=fc.index, y=fc.values, name="ARIMA Forecast",
                                                  mode="lines+markers",
                                                  line={"color": "firebrick", "dash": "dash", "width": 2}))
                        fig.update_layout(title=f"{t} \u2014 ARIMA 30-Day",
                                          xaxis_title="Date", yaxis_title="Price ($)",
                                          height=380, template=CHART_TEMPLATE)
                        st.plotly_chart(fig, width="stretch")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Current", f"${cur:.2f}")
                        c2.metric("Day-30", f"${d30:.2f}", delta=f"{pct:+.1f}%")
                        c3.metric("90% CI", f"${float(lo.iloc[-1]):.2f}\u2013${float(hi.iloc[-1]):.2f}" if lo is not None else "N/A")
                _ar_prog.empty()
                _ar_status.caption(f"✅ ARIMA forecasts: {len(selected)} / {len(selected)}")
                if arows:
                    st.subheader("ARIMA Summary")
                    ad = pd.DataFrame(arows)
                    st.dataframe(ad.style.map(_clr_pct, subset=["Change (%)"]),
                                  width="stretch", hide_index=True)

    except Exception as e:
        st.error(f"ARIMA error: {e}")


# ======================================================================
# TAB 7 - MASTER PREDICTOR (ML)
# ======================================================================
if _view == "master":
    try:
        view_header("master")
        st.subheader("🧠 Master Predictor — ML-Powered Forecast")
        st.caption(
            "XGBoost direction classifier (65+ features) × ARIMA+Prophet magnitude | "
            "Fundamentals + Technical + Cash Flow analysis"
        )
        if not run_master:
            st.info("Enable **🧠 Master Predictor (ML)** in the sidebar.")
        else:
            with tab_timer("Master Predictor"):
                import plotly.graph_objects as go
                record_resource_urls(YAHOO_FINANCE_URL)
                mrows = []
                _mp_prog = st.progress(0)
                _mp_status = st.empty()
                for i, t in enumerate(selected):
                    _mp_prog.progress((i + 1) / len(selected))
                    _mp_status.caption(f"⏳ Master Predictions: {i + 1} / {len(selected)} — {t}")
                    if i > 0:
                        time.sleep(0.5 + random.uniform(0, 0.5))
                    res = get_master_prediction(t, days=master_days)
                    if res.get("status") != "success":
                        st.warning(f"{t}: {res.get('status', 'error')} — {res.get('error', '')}")
                        continue

                    direction = res.get("final_direction", res["predicted_direction"])
                    model_direction = res.get("model_direction", res["predicted_direction"])
                    conf = res["direction_confidence"]
                    cur = res["current_price"]
                    target = res["final_target"]
                    ret_pct = res["final_return_pct"]
                    cv_acc = res["direction_cv_accuracy"]
                    fund_score = res["fundamental_score"]
                    agreement = res["agreement"]

                    dir_color = "🟢" if direction == "UP" else "🔴"
                    dir_emoji = "▲" if direction == "UP" else "▼"

                    mrows.append({
                        "Ticker": t, "Direction": f"{dir_color} {direction}",
                        "Confidence": f"{conf:.1f}%",
                        "Target": f"${target:.2f}",
                        "Return": f"{ret_pct:+.1f}%",
                        "CV Accuracy": f"{cv_acc:.1f}%",
                        "Fund Score": f"{fund_score}/100",
                        "Agreement": agreement,
                        "ret_val": ret_pct,
                    })

                    with st.expander(f"{dir_color} {t} — {direction} {dir_emoji}{abs(ret_pct):.1f}% | Conf: {conf:.1f}%", expanded=(i < 3)):
                        # Metrics row
                        c1, c2, c3, c4, c5 = st.columns(5)
                        c1.metric("Current", f"${cur:.2f}")
                        c2.metric(f"{master_days}d Target", f"${target:.2f}", delta=f"{ret_pct:+.1f}%")
                        c3.metric("Direction Conf.", f"{conf:.1f}%")
                        c4.metric("CV Accuracy", f"{cv_acc:.1f}%")
                        c5.metric("Fund. Score", f"{fund_score}/100")

                        # Chart
                        fc_vals = res.get("forecast_values")
                        fc_lo = res.get("forecast_lower")
                        fc_hi = res.get("forecast_upper")
                        if fc_vals is not None and len(fc_vals) > 0:
                            import pandas as pd
                            fc_dates = pd.bdate_range(start=pd.Timestamp.now(), periods=len(fc_vals))
                            fig = go.Figure()
                            fig.add_hline(y=cur, line_dash="dot", line_color="gray",
                                          annotation_text=f"Current ${cur:.2f}")
                            if fc_lo is not None and fc_hi is not None:
                                fig.add_trace(go.Scatter(
                                    x=list(fc_dates) + list(fc_dates[::-1]),
                                    y=list(fc_hi) + list(fc_lo[::-1]),
                                    fill="toself", fillcolor="rgba(100,149,237,0.15)",
                                    line={"width": 0}, name="90% CI", showlegend=True
                                ))
                            fc_color = "seagreen" if direction == "UP" else "firebrick"
                            fig.add_trace(go.Scatter(
                                x=fc_dates, y=fc_vals, name="Forecast",
                                mode="lines+markers", line={"color": fc_color, "width": 2.5}
                            ))
                            fig.update_layout(
                                title=f"{t} — Master Predictor {master_days}-Day Forecast",
                                xaxis_title="Date", yaxis_title="Price ($)",
                                height=380, template=CHART_TEMPLATE
                            )
                            st.plotly_chart(fig, width="stretch")

                        # Direction details
                        st.markdown(
                            f"**ML view:** {model_direction} | ⬆ UP {res['prob_up']}% | "
                            f"⬇ DOWN {res['prob_down']}% | Agreement: **{agreement}**"
                        )

                        if model_direction != direction:
                            st.caption(f"Final displayed direction follows the ensemble forecast, while the ML classifier leaned {model_direction}.")

                        # Top features
                        top_feats = res.get("top_features", [])
                        if top_feats:
                            st.markdown("**Top Predictive Features:**")
                            feat_df = pd.DataFrame(top_feats, columns=["Feature", "Importance"])
                            feat_df["Importance"] = feat_df["Importance"].apply(lambda x: f"{x:.4f}")
                            st.dataframe(feat_df, width="stretch", hide_index=True)

                        # Fundamentals summary
                        fund = res.get("fundamentals", {})
                        if fund:
                            st.markdown("**Key Fundamentals:**")
                            fc1, fc2, fc3, fc4 = st.columns(4)
                            fc1.metric("P/E", f"{fund.get('PE_trailing', 'N/A'):.1f}" if isinstance(fund.get('PE_trailing'), (int, float)) and fund.get('PE_trailing') == fund.get('PE_trailing') else "N/A")
                            fc2.metric("ROE", f"{fund.get('ROE', 0)*100:.1f}%" if isinstance(fund.get('ROE'), (int, float)) and fund.get('ROE') == fund.get('ROE') else "N/A")
                            fc3.metric("Debt/Equity", f"{fund.get('Debt_Equity', 'N/A'):.0f}" if isinstance(fund.get('Debt_Equity'), (int, float)) and fund.get('Debt_Equity') == fund.get('Debt_Equity') else "N/A")
                            fc4.metric("Piotroski F", f"{fund.get('Piotroski_F', 'N/A'):.0f}" if isinstance(fund.get('Piotroski_F'), (int, float)) else "N/A")

                        st.markdown("---")
                _mp_prog.empty()
                _mp_status.caption(f"✅ Master Predictions: {len(selected)} / {len(selected)}")
                if mrows:
                    st.subheader("Master Predictor Summary")
                    md = pd.DataFrame(mrows)
                    display_cols = ["Ticker", "Direction", "Confidence", "Target", "Return", "CV Accuracy", "Fund Score", "Agreement"]
                    st.dataframe(
                        md[display_cols + ["ret_val"]].style.map(_clr_pct, subset=["ret_val"]),
                        width="stretch", hide_index=True
                    )

    except Exception as e:
        st.error(f"Master Predictor error: {e}")



# ======================================================================
# TAB 8 - BACKTEST
# ======================================================================
if _view == "backtest":
    try:
        view_header("backtest")
        st.subheader("Prediction Accuracy Backtester")
        st.markdown(
            f"Train on data before **{bt_cutoff} days ago** -> forecast 30 business days "
            f"-> compare to actual prices. Metrics: MAE, RMSE, MAPE, Directional Accuracy."
        )
        if not run_backtest:
            st.info("Enable **Run Backtest** in the sidebar.")
        else:
            with tab_timer("Backtest"):
                record_resource_urls(YAHOO_FINANCE_URL)
                try:
                    from prediction.Backtester import StockBacktester
                except ImportError:
                    st.error("Could not import Backtester.")
                    st.stop()

                mk = bt_model.lower()
                bt_obj = StockBacktester(tickers=selected, cutoff_days_ago=bt_cutoff, forecast_days=30)
                res = []
                _bt_prog = st.progress(0)
                _bt_status = st.empty()
                for i, t in enumerate(selected):
                    _bt_prog.progress((i + 1) / len(selected))
                    _bt_status.caption(f"⏳ Backtesting: {i + 1} / {len(selected)} — {t}")
                    if mk == "auto best":
                        r = bt_obj.backtest_best(t)
                        if r:
                            res.append(r)
                    if mk in ("arima", "both"):
                        r = bt_obj.backtest_arima(t)
                        if r:
                            res.append(r)
                    if mk in ("prophet", "both"):
                        r = bt_obj.backtest_prophet(t)
                        if r:
                            res.append(r)
                _bt_prog.empty()
                _bt_status.caption(f"✅ Backtest: {len(selected)} / {len(selected)}")

                if not res:
                    st.error("No results. Ensure stocks have enough history (at least ~65 trading days).")
                else:
                    sdf = bt_obj.summary_table(res)

                    def _mp(v):
                        if not isinstance(v, (int, float)): return ""
                        if v < 5: return "background-color:#c6efce;color:#276221"
                        if v < 10: return "background-color:#ffeb9c;color:#9c5700"
                        return "background-color:#ffc7ce;color:#9c0006"

                    def _da(v):
                        if not isinstance(v, (int, float)): return ""
                        if v >= 60: return "background-color:#c6efce;color:#276221"
                        if v >= 50: return "background-color:#ffeb9c;color:#9c5700"
                        return "background-color:#ffc7ce;color:#9c0006"

                    st.subheader("Accuracy Summary")
                    if mk == "auto best":
                        st.caption("Auto Best selects the lowest-backtest-error model per ticker using MAPE, then RMSE, then directional accuracy.")
                    st.dataframe(
                        sdf.style.map(_mp, subset=["MAPE (%)"]).map(_da, subset=["Directional Accuracy (%)"]),
                        width="stretch", hide_index=True
                    )
                    if mk == "both":
                        best_df = bt_obj.best_model_table(res)
                        if not best_df.empty:
                            st.subheader("Best Model Per Ticker")
                            st.caption("Recommended using lowest MAPE, then RMSE, then higher directional accuracy.")
                            st.dataframe(
                                best_df.style.map(_mp, subset=["MAPE (%)"]).map(_da, subset=["Directional Accuracy (%)"]),
                                width="stretch", hide_index=True
                            )
                    if "MAPE (%)" in sdf.columns and len(sdf) > 1:
                        cb, cw = st.columns(2)
                        b = sdf.loc[sdf["MAPE (%)"].idxmin()]
                        w = sdf.loc[sdf["MAPE (%)"].idxmax()]
                        cb.success(f"Best: **{b['Ticker']}** ({b['Model']}) MAPE {b['MAPE (%)']:.1f}%")
                        cw.error(f"Worst: **{w['Ticker']}** ({w['Model']}) MAPE {w['MAPE (%)']:.1f}%")

                    st.subheader("Model + News Combined Signal")
                    try:
                        sn2 = get_news_all(tuple(selected))
                        sm2 = {} if sn2.empty else dict(zip(sn2["Ticker"], sn2["Avg Sentiment"].fillna(0), strict=False))
                        sigrows = []
                        signal_results = bt_obj.best_results_by_ticker(res) if mk == "both" else res
                        for r2 in signal_results:
                            tk = r2["ticker"]
                            sg = bt_obj.sentiment_signal(r2, sm2.get(tk, 0.0))
                            if sg:
                                sg["Ticker"] = tk
                                sigrows.append(sg)
                        if sigrows:
                            sgdf = pd.DataFrame(sigrows)[["Ticker","Model Direction","News Sentiment","Combined Signal","Confidence"]]

                            def _sg(v):
                                return {
                                    "STRONG BUY": "background-color:#c6efce;color:#276221;font-weight:bold",
                                    "BUY": "background-color:#d5e8d4;color:#276221",
                                    "HOLD": "background-color:#fff2cc;color:#7d6608",
                                    "SELL": "background-color:#f8cecc;color:#9c0006",
                                    "STRONG SELL": "background-color:#ffc7ce;color:#9c0006;font-weight:bold",
                                }.get(v, "")

                            st.dataframe(
                                sgdf.style.map(_sg, subset=["Combined Signal"]),
                                width="stretch", hide_index=True
                            )
                    except Exception as ex:
                        st.warning(f"Signal error: {ex}")

                    st.subheader("Forecast vs Actual Charts")
                    for r2 in res:
                        tk = r2["ticker"]
                        mx = r2.get("metrics", {})
                        mape_s = f"{mx.get('MAPE (%)','N/A')}%"
                        da_s = f"{mx.get('Directional Accuracy (%)','N/A')}%"
                        with st.expander(f"{tk} \u2014 {r2['model']}  |  MAPE:{mape_s}  |  DirAcc:{da_s}"):
                            fig = go.Figure()
                            tr = r2["train"].tail(60)
                            fig.add_trace(go.Scatter(x=tr.index, y=tr.values, name="Train (60d)",
                                                      mode="lines", line={"color": C_PRIMARY}))
                            fig.add_trace(go.Scatter(x=r2["actual"].index, y=r2["actual"].values,
                                                      name="Actual", mode="lines",
                                                      line={"color": "green", "width": 2}))
                            fig.add_trace(go.Scatter(x=r2["forecast"].index, y=r2["forecast"].values,
                                                      name=r2["model"], mode="lines+markers",
                                                      line={"color": "firebrick", "dash": "dash"}))
                            if r2["model"] == "Prophet" and "forecast_lower" in r2:
                                lo2, hi2 = r2["forecast_lower"], r2["forecast_upper"]
                                fig.add_trace(go.Scatter(
                                    x=list(hi2.index) + list(lo2.index[::-1]),
                                    y=list(hi2.values) + list(lo2.values[::-1]),
                                    fill="toself", fillcolor="rgba(255,0,0,0.08)",
                                    line={"color": "rgba(0,0,0,0)"}, name="CI"
                                ))
                            fig.add_vline(
                                x=r2["cutoff"].timestamp() * 1000,
                                line_dash="dot", line_color="gray",
                                annotation_text="Cutoff", annotation_position="top left"
                            )
                            fig.update_layout(
                                title=f"{tk} Backtest",
                                xaxis_title="Date", yaxis_title="Price ($)",
                                height=360, template=CHART_TEMPLATE
                            )
                            st.plotly_chart(fig, width="stretch")
                            if mx:
                                mc = st.columns(len(mx))
                                for col, (k, v) in zip(mc, mx.items(), strict=False):
                                    col.metric(k, v)

    except Exception as e:
        st.error(f"Backtest error: {e}")


# ======================================================================
# TAB 8 - NEWS & SENTIMENT
# ======================================================================
if _view == "news":
    try:
        view_header("news")
        st.subheader("News Sentiment Analysis")
        st.caption("VADER scores: -1=very bearish, +1=very bullish. Source: Yahoo Finance. Cached 30min.")
        run_news = st.checkbox("Run News & Sentiment", value=True, key="run_news")
        if not run_news:
            st.info("Enable **Run News & Sentiment** above.")
        else:
            with tab_timer("News & Sentiment"):
                record_resource_urls(YAHOO_FINANCE_URL)

                sn3 = get_news_all(tuple(selected))
                news_details = _par_progress(get_news_ticker, selected, label="news sentiment")
                record_resource_urls_from_frames(list(news_details.values()))

                if not sn3.empty:
                    def _ns(v):
                        if v == "Bullish": return "background-color:#c6efce;color:#276221"
                        if v == "Bearish": return "background-color:#ffc7ce;color:#9c0006"
                        return "background-color:#ffeb9c;color:#9c5700"

                    st.dataframe(sn3.style.map(_ns, subset=["Signal"]),
                                  width="stretch", hide_index=True)
                    fig_s2 = go.Figure(go.Bar(
                        x=sn3["Ticker"],
                        y=sn3["Avg Sentiment"],
                        marker_color=[
                            C_UP if v >= 0.05 else C_DOWN if v <= -0.05 else C_FLAT
                            for v in sn3["Avg Sentiment"].fillna(0)
                        ],
                        text=sn3["Signal"], textposition="outside"
                    ))
                    fig_s2.add_hline(y=0.05, line_dash="dash", line_color="green", annotation_text="Bullish")
                    fig_s2.add_hline(y=-0.05, line_dash="dash", line_color="red", annotation_text="Bearish")
                    fig_s2.update_layout(title="Avg Sentiment by Stock",
                                          yaxis={"range": [-1, 1]}, height=320, template=CHART_TEMPLATE)
                    st.plotly_chart(fig_s2, width="stretch")

                st.subheader("Individual News")
                for t in selected:
                    with st.expander(f"{t}"):
                        dn = news_details.get(t, pd.DataFrame())
                        if dn.empty:
                            st.warning("No news found.")
                            continue
                        avg = dn["sentiment"].mean()
                        st.caption(f"Avg sentiment: {avg:+.3f}  |  {len(dn)} articles")
                        for _, row in dn.iterrows():
                            sc = row["sentiment"]
                            bg = "\U0001f7e2" if sc >= 0.05 else "\U0001f534" if sc <= -0.05 else "\U0001f7e1"
                            ds = row["date"].strftime("%b %d") if pd.notnull(row["date"]) else "?"
                            url = row.get("url", "")
                            if url:
                                st.markdown(f"{bg} `{ds}` [{row['title']}]({url}) \u2014 **{sc:+.3f}**")
                            else:
                                st.markdown(f"{bg} `{ds}` {row['title']} \u2014 **{sc:+.3f}**")

    except Exception as e:
        st.error(f"News error: {e}")


# ======================================================================
# TAB 9 - CONGRESS TRADES
# ======================================================================
if _view == "congress":
    try:
        view_header("congress")
        st.subheader("Congressional Stock Trades")
        st.caption("Live from QuiverQuant \u2014 US House & Senate disclosure filings. Cached 30min.")
        run_congress = st.checkbox("Run Congress & Insider Trades", value=True, key="run_congress")
        if not run_congress:
            st.info("Enable **Run Congress & Insider Trades** above. (Requires QUIVER_USERNAME / QUIVER_PASSWORD.)")
        else:
            with tab_timer("Congress & Insider"):
                record_resource_urls(QUIVER_QUANT_URL)

                db = st.slider("Last N days", 30, 365, 30, step=30, key="quiver_days")
                since2 = pd.Timestamp.now() - pd.Timedelta(days=db)

                congress_details = {}
                congress_errors = []
                quiver_runtime_key = get_congress_runtime_key()
                _cg_prog = st.progress(0)
                _cg_status = st.empty()
                _cg_status.caption(f"⏳ Congress trades: 1 / {len(selected) + 1} — fetching pressure summary")
                pres2, pressure_error = get_congress_pressure_result(tuple(selected), db, quiver_runtime_key)
                _cg_prog.progress(1 / (len(selected) + 1))
                if pressure_error:
                    congress_errors.append(pressure_error)
                else:
                    for _ci, t in enumerate(selected):
                        _cg_prog.progress((_ci + 2) / (len(selected) + 1))
                        _cg_status.caption(f"⏳ Congress trades: {_ci + 2} / {len(selected) + 1} — {t}")
                        df_cg, trade_error = get_congress_trades_result(t, quiver_runtime_key)
                        congress_details[t] = df_cg
                        if trade_error:
                            congress_errors.append(trade_error)
                _cg_prog.empty()
                _cg_status.caption(f"✅ Congress trades: {len(selected) + 1} / {len(selected) + 1}")

                congress_errors = list(dict.fromkeys(err for err in congress_errors if err))
                if congress_errors:
                    st.error("\n\n".join(congress_errors))
                elif not pres2.empty or any(not df.empty for df in congress_details.values()):
                    pass  # progress caption already shows completion
                else:
                    st.warning("No congressional trade data was returned for the selected stocks.")

                if not pres2.empty:
                    def _cq(v):
                        if v == "BUY PRESSURE": return "background-color:#c6efce;color:#276221"
                        if v == "SELL PRESSURE": return "background-color:#ffc7ce;color:#9c0006"
                        return "background-color:#fff2cc;color:#7d6608"

                    if "Signal" in pres2.columns:
                        st.dataframe(pres2.style.map(_cq, subset=["Signal"]),
                                      width="stretch", hide_index=True)
                    else:
                        st.dataframe(pres2, width="stretch", hide_index=True)

                    fig_cg = go.Figure()
                    fig_cg.add_trace(go.Bar(name="Buys", x=pres2["Ticker"], y=pres2["Buys"], marker_color=C_UP))
                    fig_cg.add_trace(go.Bar(name="Sells", x=pres2["Ticker"], y=pres2["Sells"], marker_color=C_DOWN))
                    fig_cg.update_layout(
                        barmode="group",
                        title=f"Congressional Buys vs Sells (last {db}d)",
                        height=320, template=CHART_TEMPLATE
                    )
                    st.plotly_chart(fig_cg, width="stretch")

                st.subheader("Trade Details by Stock")
                for t in selected:
                    df_cg = congress_details.get(t, pd.DataFrame())
                    if df_cg.empty:
                        continue
                    rec = df_cg[df_cg["Trade Date"] >= since2]
                    b2 = (rec["Transaction"] == "Purchase").sum()
                    s2 = (rec["Transaction"] == "Sale").sum()
                    with st.expander(f"{t}  |  Buys:{b2}  Sells:{s2}  (last {db}d)"):
                        if rec.empty:
                            st.info("No trades in this period.")
                        else:
                            disp = rec[[
                                "Transaction", "Amount Range", "Politician", "Party",
                                "Chamber", "Trade Date", "Filed Date", "Description"
                            ]].copy()
                            disp["Trade Date"] = disp["Trade Date"].dt.strftime("%b %d, %Y")
                            disp["Filed Date"] = disp["Filed Date"].dt.strftime("%b %d, %Y")

                            def _ct(v):
                                if v == "Purchase": return "background-color:#d5e8d4;color:#276221"
                                if v == "Sale": return "background-color:#fce4ec;color:#9c0006"
                                return ""

                            def _cp(v):
                                if v == "Democrat": return "color:#1a5eb8;font-weight:bold"
                                if v == "Republican": return "color:#c0392b;font-weight:bold"
                                return ""

                            st.dataframe(
                                disp.style.map(_ct, subset=["Transaction"]).map(_cp, subset=["Party"]),
                                width="stretch", hide_index=True
                            )

                st.markdown("---")
                st.subheader("Insider Trading")
                st.caption("Live from QuiverQuant — insider purchase and sale filings for each selected stock. Cached 30min.")

                insider_details = {}
                insider_errors = []
                _in_prog = st.progress(0)
                _in_status = st.empty()
                _in_status.caption(f"⏳ Insider trades: 1 / {len(selected) + 1} — fetching pressure summary")
                insider_pres, insider_pressure_error = get_insider_pressure_result(tuple(selected), db, quiver_runtime_key)
                _in_prog.progress(1 / (len(selected) + 1))
                if insider_pressure_error:
                    insider_errors.append(insider_pressure_error)

                for _ii, t in enumerate(selected):
                    _in_prog.progress((_ii + 2) / (len(selected) + 1))
                    _in_status.caption(f"⏳ Insider trades: {_ii + 2} / {len(selected) + 1} — {t}")
                    df_insider, trade_error = get_insider_trades_result(t, quiver_runtime_key)
                    insider_details[t] = df_insider
                    if trade_error:
                        insider_errors.append(trade_error)
                _in_prog.empty()
                _in_status.caption(f"✅ Insider trades: {len(selected) + 1} / {len(selected) + 1}")

                insider_errors = list(dict.fromkeys(err for err in insider_errors if err))
                if insider_errors:
                    st.error("\n\n".join(insider_errors))
                elif not insider_pres.empty or any(not df.empty for df in insider_details.values()):
                    pass  # progress caption already shows completion
                else:
                    st.warning("No insider trade data was returned for the selected stocks.")

                if not insider_pres.empty:
                    def _iq(v):
                        if v == "BUY PRESSURE": return "background-color:#c6efce;color:#276221"
                        if v == "SELL PRESSURE": return "background-color:#ffc7ce;color:#9c0006"
                        return "background-color:#fff2cc;color:#7d6608"

                    insider_styler = insider_pres.style.map(_iq, subset=["Signal"])
                    insider_formats = {}
                    for col in ["Buy Shares", "Sell Shares", "Net Shares"]:
                        if col in insider_pres.columns:
                            insider_formats[col] = "{:,.0f}"
                    for col in ["Buy Value", "Sell Value", "Net Value"]:
                        if col in insider_pres.columns:
                            insider_formats[col] = "${:,.2f}"
                    if insider_formats:
                        insider_styler = insider_styler.format(insider_formats)

                    if "Signal" in insider_pres.columns:
                        st.dataframe(
                            insider_styler,
                            width="stretch",
                            hide_index=True,
                        )
                    else:
                        st.dataframe(insider_pres, width="stretch", hide_index=True)

                    fig_insider = go.Figure()
                    fig_insider.add_trace(
                        go.Bar(name="Buys", x=insider_pres["Ticker"], y=insider_pres["Buys"], marker_color=C_UP)
                    )
                    fig_insider.add_trace(
                        go.Bar(name="Sells", x=insider_pres["Ticker"], y=insider_pres["Sells"], marker_color=C_DOWN)
                    )
                    fig_insider.update_layout(
                        barmode="group",
                        title=f"Insider Buys vs Sells (last {db}d)",
                        height=320,
                        template=CHART_TEMPLATE,
                    )
                    st.plotly_chart(fig_insider, width="stretch")

                    if {"Buy Value", "Sell Value"}.issubset(insider_pres.columns):
                        fig_insider_value = go.Figure()
                        fig_insider_value.add_trace(
                            go.Bar(name="Buy Value", x=insider_pres["Ticker"], y=insider_pres["Buy Value"], marker_color=C_UP)
                        )
                        fig_insider_value.add_trace(
                            go.Bar(name="Sell Value", x=insider_pres["Ticker"], y=insider_pres["Sell Value"], marker_color="#c0392b")
                        )
                        fig_insider_value.update_layout(
                            barmode="group",
                            title=f"Estimated Insider Buy vs Sell Value (last {db}d)",
                            height=320,
                            template=CHART_TEMPLATE,
                            yaxis_title="Estimated $ Value",
                        )
                        st.plotly_chart(fig_insider_value, width="stretch")

                st.subheader("Insider Details by Stock")
                for t in selected:
                    df_insider = insider_details.get(t, pd.DataFrame())
                    if df_insider.empty:
                        continue

                    rec = df_insider[df_insider["Trade Date"] >= since2]
                    b2 = (rec["Transaction"] == "Purchase").sum()
                    s2 = (rec["Transaction"] == "Sale").sum()
                    with st.expander(f"{t}  |  Insider Buys:{b2}  Sells:{s2}  (last {db}d)"):
                        if rec.empty:
                            st.info("No insider trades in this period.")
                        else:
                            disp = rec[[
                                "Transaction", "Insider", "Title", "Shares", "Price", "Trade Value",
                                "Shares Held", "Shares Change Pct", "Trade Date", "Reported"
                            ]].copy()
                            disp["Shares"] = disp["Shares"].map(lambda v: f"{int(v):,}" if pd.notna(v) else "")
                            disp["Price"] = disp["Price"].map(lambda v: f"${v:,.2f}" if pd.notna(v) else "")
                            disp["Trade Value"] = disp["Trade Value"].map(lambda v: f"${v:,.2f}" if pd.notna(v) else "")
                            disp["Shares Held"] = disp["Shares Held"].map(lambda v: f"{int(v):,}" if pd.notna(v) else "")
                            disp["Shares Change Pct"] = disp["Shares Change Pct"].map(
                                lambda v: f"{v * 100:,.2f}%" if pd.notna(v) else ""
                            )
                            disp["Trade Date"] = disp["Trade Date"].dt.strftime("%b %d, %Y").fillna("")
                            disp["Reported"] = disp["Reported"].dt.strftime("%b %d, %Y %H:%M").fillna("")

                            def _it(v):
                                if v == "Purchase": return "background-color:#d5e8d4;color:#276221"
                                if v == "Sale": return "background-color:#fce4ec;color:#9c0006"
                                return ""

                            st.dataframe(
                                disp.style.map(_it, subset=["Transaction"]),
                                width="stretch",
                                hide_index=True,
                            )

    except Exception as e:
        st.error(f"Congress Trades error: {e}")


# ======================================================================
# TAB: Williams Prediction
# ======================================================================
if _view == "williams":
    try:
        view_header("williams")
        st.subheader("📈 Williams Prediction — $10K → $1M Strategy")
        st.caption(
            "Inspired by **Larry Williams'** 1987 World Cup Championship strategy. "
            "Combines Williams %R, Accumulation/Distribution, momentum breakouts, "
            "seasonality cycles, and sentiment extremes to find high-conviction trades."
        )

        run_williams = st.checkbox("Run Williams Analysis", value=True, key="run_williams")
        if not run_williams:
            st.info("Enable **Run Williams Analysis** above.")
        else:
            with tab_timer("Williams"):
                from prediction.WilliamsPredictor import (
                    analyse_stock,
                    compound_projection,
                    deterministic_projection,
                )

                # ── Analyse all selected stocks ──────────────────────────
                _w_prog = st.progress(0)
                _w_status = st.empty()
                w_results = {}
                for _wi, t in enumerate(selected):
                    _w_prog.progress((_wi + 1) / len(selected))
                    _w_status.caption(f"⏳ Williams analysis: {_wi + 1} / {len(selected)} — {t}")
                    if _wi > 0:
                        time.sleep(0.4 + random.uniform(0, 0.3))
                    h = load_history(t, "2y")
                    if h.empty:
                        continue
                    res = analyse_stock(h, ticker=t)
                    if res:
                        w_results[t] = res
                _w_prog.empty()
                _w_status.caption(f"✅ Williams analysis: {len(w_results)} / {len(selected)}")

                if not w_results:
                    st.warning("No Williams results available.")
                else:
                    # ── Rankings Table ────────────────────────────────────
                    st.markdown("### 🏆 Williams Ranking — Top Trading Candidates")
                    st.caption(
                        "Ranked by composite Williams Score (0-100). "
                        "Higher = stronger momentum + contrarian buy signal."
                    )
                    rank_rows = []
                    for t, r in sorted(w_results.items(),
                                       key=lambda x: x[1]["score"]["composite"],
                                       reverse=True):
                        sc = r["score"]
                        brk = r["breakout"]
                        brk_label = f"{'🟢' if brk['direction']=='bullish' else '🔴' if brk['direction']=='bearish' else '⚪'} {brk['direction'].title()}"
                        rank_rows.append({
                            "Ticker": t,
                            "Price ($)": r["current_price"],
                            "Williams %R": r["williams_r"],
                            "A/D Trend": r["ad_slope"],
                            "Breakout": brk_label,
                            "Sentiment": r["sentiment"]["signal"].replace("_", " ").title(),
                            "RSI": r["sentiment"]["rsi"],
                            "Season Score": r["seasonality"]["cycle_score"],
                            "Williams Score": sc["composite"],
                            "Signal": sc["recommendation"],
                        })
                    df_rank = pd.DataFrame(rank_rows)

                    def _w_color(val):
                        if val in ("STRONG BUY",):
                            return "background-color:#c6efce;color:#276221;font-weight:bold"
                        if val in ("BUY",):
                            return "background-color:#d5f5e3;color:#276221"
                        if val in ("HOLD",):
                            return "background-color:#ffeb9c;color:#9c5700"
                        if val in ("SELL",):
                            return "background-color:#fce4ec;color:#9c0006"
                        if val in ("STRONG SELL",):
                            return "background-color:#ffc7ce;color:#9c0006;font-weight:bold"
                        return ""

                    st.dataframe(
                        df_rank.style.map(_w_color, subset=["Signal"]),
                        width="stretch", hide_index=True,
                    )

                    # ── Score Breakdown Bar Chart ─────────────────────────
                    st.markdown("### 📊 Williams Score Breakdown")
                    top_n = sorted(w_results.items(),
                                   key=lambda x: x[1]["score"]["composite"], reverse=True)[:15]
                    brk_tickers = [t for t, _ in top_n]
                    brk_components = {
                        "Williams %R": [w_results[t]["score"]["wr_score"] for t in brk_tickers],
                        "A/D Trend": [w_results[t]["score"]["ad_score"] for t in brk_tickers],
                        "Breakout": [w_results[t]["score"]["breakout_score"] for t in brk_tickers],
                        "Seasonality": [w_results[t]["score"]["seasonality_score"] for t in brk_tickers],
                        "Sentiment": [w_results[t]["score"]["sentiment_score"] for t in brk_tickers],
                    }
                    fig_brk = go.Figure()
                    colors = ["#3498db", C_UP, C_DOWN, C_FLAT, "#9b59b6"]
                    for idx, (comp_name, vals) in enumerate(brk_components.items()):
                        fig_brk.add_trace(go.Bar(
                            name=comp_name, x=brk_tickers, y=vals,
                            marker_color=colors[idx % len(colors)]
                        ))
                    fig_brk.update_layout(
                        barmode="group", height=420, template=CHART_TEMPLATE,
                        yaxis_title="Component Score", xaxis_title="Ticker",
                        legend={"orientation": "h", "y": 1.12}
                    )
                    st.plotly_chart(fig_brk, width="stretch")

                    # ── Top 5 Detailed Charts ─────────────────────────────
                    st.markdown("### 🔍 Top 5 — Detailed Williams Charts")
                    top5 = sorted(w_results.items(),
                                  key=lambda x: x[1]["score"]["composite"], reverse=True)[:5]

                    for t, r in top5:
                        sc = r["score"]
                        bc = C_UP if sc["composite"] >= 60 else C_FLAT if sc["composite"] >= 45 else C_DOWN
                        with st.expander(
                            f"{'🟢' if sc['composite']>=60 else '🟡' if sc['composite']>=45 else '🔴'} "
                            f"{t}  |  Score: {sc['composite']}/100  |  {sc['recommendation']}  |  ${r['current_price']:.2f}",
                            expanded=True
                        ):
                            # Score bar
                            sp = int(sc["composite"])
                            st.markdown(
                                f'<div style="background:#eee;border-radius:8px;height:30px;width:100%;margin-bottom:12px">'
                                f'<div style="background:{bc};border-radius:8px;height:30px;width:{sp}%;'
                                f'display:flex;align-items:center;justify-content:center;color:white;font-weight:bold">'
                                f'{sp}/100 — {sc["recommendation"]}</div></div>',
                                unsafe_allow_html=True,
                            )

                            # Metrics row
                            m1, m2, m3, m4, m5 = st.columns(5)
                            m1.metric("Williams %R", f"{r['williams_r']:.0f}")
                            m2.metric("ATR", f"${r['atr']:.2f}")
                            m3.metric("RSI", f"{r['sentiment']['rsi']:.0f}")
                            m4.metric("Avg Monthly", f"{r['avg_monthly_return_pct']:.1f}%")
                            m5.metric("Ann. Vol", f"{r['annualised_volatility_pct']:.0f}%")

                            # Williams %R + A/D dual chart
                            wr_s = r["williams_r_series"].dropna().tail(120)
                            ad_s = r["williams_ad_series"].dropna().tail(120)
                            from plotly.subplots import make_subplots
                            fig_w = make_subplots(
                                rows=2, cols=1, shared_xaxes=True,
                                subplot_titles=["Williams %R (14-day)", "Accumulation / Distribution"],
                                vertical_spacing=0.08, row_heights=[0.5, 0.5]
                            )
                            # %R
                            fig_w.add_trace(go.Scatter(
                                x=wr_s.index, y=wr_s.values, mode="lines",
                                line={"color": "#3498db", "width": 1.5}, name="Williams %R"
                            ), row=1, col=1)
                            fig_w.add_hline(y=-20, line_dash="dash", line_color="red",
                                            annotation_text="Overbought (-20)", row=1, col=1)
                            fig_w.add_hline(y=-80, line_dash="dash", line_color="green",
                                            annotation_text="Oversold (-80)", row=1, col=1)
                            fig_w.add_hrect(y0=-100, y1=-80, fillcolor="green", opacity=0.07, row=1, col=1)
                            fig_w.add_hrect(y0=-20, y1=0, fillcolor="red", opacity=0.07, row=1, col=1)
                            # A/D
                            fig_w.add_trace(go.Scatter(
                                x=ad_s.index, y=ad_s.values, mode="lines",
                                line={"color": C_UP, "width": 1.5}, name="A/D Line"
                            ), row=2, col=1)
                            fig_w.update_layout(height=520, template=CHART_TEMPLATE,
                                                showlegend=False)
                            st.plotly_chart(fig_w, width="stretch")

                            # Seasonality bar chart
                            seas = r["seasonality"]
                            if seas["monthly_returns"]:
                                months_list = list(range(1, 13))
                                month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                                               "Jul","Aug","Sep","Oct","Nov","Dec"]
                                vals = [seas["monthly_returns"].get(m, 0) for m in months_list]
                                cur_m = pd.Timestamp.now().month
                                bar_colors = ["#3498db" if m != cur_m else C_DOWN for m in months_list]
                                fig_seas = go.Figure(go.Bar(
                                    x=month_names, y=vals, marker_color=bar_colors,
                                    text=[f"{v:.1f}%" for v in vals], textposition="outside"
                                ))
                                fig_seas.update_layout(
                                    title="Monthly Seasonality (avg return %)",
                                    height=320, template=CHART_TEMPLATE,
                                    yaxis_title="Avg Return %"
                                )
                                st.plotly_chart(fig_seas, width="stretch")

                            # Breakout & Sentiment info
                            brk = r["breakout"]
                            sent = r["sentiment"]
                            info_cols = st.columns(2)
                            with info_cols[0]:
                                st.markdown("**Breakout Status**")
                                if brk["breakout"]:
                                    emoji = "🟢" if brk["direction"] == "bullish" else "🔴"
                                    st.success(f"{emoji} **{brk['direction'].upper()} BREAKOUT** — Strength: {brk['strength']:.1%}")
                                else:
                                    st.info("⚪ No breakout detected — consolidation phase")
                            with info_cols[1]:
                                st.markdown("**Sentiment / Crowd Position**")
                                if "extreme" in sent["signal"]:
                                    st.warning(f"⚠️ **{sent['signal'].replace('_',' ').upper()}** — RSI: {sent['rsi']:.0f} — Contrarian opportunity!")
                                else:
                                    st.info(f"Sentiment: {sent['signal'].title()} — RSI: {sent['rsi']:.0f}")

                    # ── $10K → $1M Compounding Simulator ──────────────────
                    st.markdown("---")
                    st.markdown("### 💰 $10K → $1M Compounding Simulator")
                    st.caption(
                        "Larry Williams turned $10K into $1.1M in 12 months using aggressive compounding. "
                        "This simulator shows what's needed — and how your top stocks could perform."
                    )

                    sim_cols = st.columns(4)
                    initial_cap = sim_cols[0].number_input("Starting Capital ($)", value=10000, step=1000, key="w_cap")
                    target_val = sim_cols[1].number_input("Target ($)", value=1000000, step=100000, key="w_target")
                    sim_months = sim_cols[2].number_input("Months", value=12, min_value=1, max_value=60, key="w_months")
                    trades_pm = sim_cols[3].number_input("Trades/Month", value=10, min_value=1, max_value=50, key="w_trades")

                    sim_cols2 = st.columns(3)
                    win_rate = sim_cols2[0].slider("Win Rate %", 40, 80, 58, key="w_winrate") / 100
                    risk_pct = sim_cols2[1].slider("Risk per Trade %", 1, 15, 5, key="w_risk")
                    avg_trade = sim_cols2[2].slider("Avg Win %", 1, 30, 8, key="w_avgtrade")

                    # Required monthly return
                    req = deterministic_projection(0, initial_cap, sim_months, target_val)
                    st.info(f"📐 To go from **${initial_cap:,.0f}** → **${target_val:,.0f}** in {sim_months} months, "
                            f"you need **{req['required_monthly_return_pct']:.1f}% compound monthly return**.")

                    # Run simulation
                    import numpy as np
                    np_seed = st.checkbox("Fix random seed (reproducible)", value=True, key="w_seed")
                    if np_seed:
                        np.random.seed(42)
                    sim = compound_projection(
                        avg_trade_return_pct=avg_trade,
                        trades_per_month=trades_pm,
                        win_rate=win_rate,
                        risk_per_trade_pct=risk_pct,
                        initial_capital=initial_cap,
                        months=sim_months,
                        target=target_val,
                    )

                    # Equity curve chart
                    df_curve = pd.DataFrame(sim["curve"])
                    fig_eq = go.Figure()
                    fig_eq.add_trace(go.Scatter(
                        x=df_curve["month"], y=df_curve["equity"],
                        mode="lines+markers", name="Portfolio Value",
                        line={"color": C_UP if sim["target_reached"] else C_DOWN, "width": 3},
                        fill="tozeroy", fillcolor="rgba(46,204,113,0.1)" if sim["target_reached"] else "rgba(231,76,60,0.1)",
                    ))
                    fig_eq.add_hline(y=target_val, line_dash="dash", line_color="gold", line_width=2,
                                     annotation_text=f"Target: ${target_val:,.0f}")
                    fig_eq.update_layout(
                        title="Equity Curve — Williams Compounding Strategy",
                        xaxis_title="Month", yaxis_title="Portfolio Value ($)",
                        height=480, template=CHART_TEMPLATE,
                        yaxis_type="log",
                    )
                    st.plotly_chart(fig_eq, width="stretch")

                    # Results
                    r1, r2, r3, r4 = st.columns(4)
                    r1.metric("Final Equity", f"${sim['final_equity']:,.0f}")
                    r2.metric("Total Return", f"{sim['total_return_pct']:,.0f}%")
                    r3.metric("Target Reached", "✅ YES" if sim["target_reached"] else "❌ NO")
                    r4.metric("Required Monthly", f"{sim['required_monthly_return_pct']:.1f}%")

                    if sim["target_reached"]:
                        st.success(f"🎉 With these parameters, **${initial_cap:,.0f} → ${sim['final_equity']:,.0f}** in {sim_months} months!")
                    else:
                        st.warning(
                            f"With current settings, portfolio reaches **${sim['final_equity']:,.0f}** — "
                            f"short of ${target_val:,.0f}. Try increasing win rate, avg win %, or trades/month."
                        )

                    # ── Per-Stock Projection ──────────────────────────────
                    st.markdown("### 📈 Per-Stock Growth Potential (Deterministic)")
                    st.caption("Based on each stock's historical average monthly return, compounded over the chosen period.")
                    proj_rows = []
                    for t, r in sorted(w_results.items(),
                                       key=lambda x: x[1]["avg_monthly_return_pct"], reverse=True):
                        proj = deterministic_projection(
                            r["avg_monthly_return_pct"], initial_cap, sim_months, target_val
                        )
                        proj_rows.append({
                            "Ticker": t,
                            "Avg Monthly %": r["avg_monthly_return_pct"],
                            "Williams Score": r["score"]["composite"],
                            f"${initial_cap:,.0f} → (in {sim_months}mo)": f"${proj['final_equity']:,.0f}",
                            "Total Return %": f"{proj['total_return_pct']:,.1f}%",
                            "Target?": "✅" if proj["target_reached"] else "❌",
                        })
                    df_proj = pd.DataFrame(proj_rows)
                    st.dataframe(df_proj, width="stretch", hide_index=True)

    except Exception as e:
        st.error(f"Williams Prediction error: {e}")

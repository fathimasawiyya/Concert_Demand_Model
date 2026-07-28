"""app.py — Live Demand Stage: a multi-artist concert demand dashboard.

Takes any number of artist/venue/date shows, runs the same analysis engine as
main.py, and renders it as a live, comparison-friendly dashboard — including
the market-competition adjustment (which only kicks in once you've got more
than one show to compare).

Run with:  streamlit run app.py
"""

import json
import re
from datetime import date, timedelta
from urllib.parse import quote

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from main import analyze_artist, HistoryStore, _DATA_SOURCES, _build_internal_calc, _parse_date
from metrics import same_genre_family, competition_adjustment, set_competition

try:
    import docx as _docx
except ImportError:
    _docx = None

try:
    import pypdf as _pypdf
except ImportError:
    _pypdf = None
from data import GROQ_API_KEY, GROQ_MODEL, GROQ_PRICE_INPUT, GROQ_PRICE_OUTPUT, parse_count


def _to_int(v):
    try:
        n = parse_count(v)
        return n if n > 0 else None
    except Exception:
        return None


def _entries_from_dataframe(df):
    """Reads a CSV/Excel table into {name, venue, date, youtube_handle}
    entries — same column names as main.py's own --input CSV format
    (artist_name/venue/concert_date/youtube_handle, case-insensitive), with
    the first column as a fallback for a file that's just a bare name list."""
    cols = {str(c).lower().strip(): c for c in df.columns}
    name_col  = cols.get("artist_name") or cols.get("artist") or cols.get("name") or df.columns[0]
    venue_col = cols.get("venue") or cols.get("location")
    date_col  = cols.get("concert_date") or cols.get("date")
    yt_col    = cols.get("youtube_handle")

    entries = []
    for _, row in df.iterrows():
        nm = str(row.get(name_col, "")).strip()
        if not nm or nm.lower() == "nan":
            continue
        venue = str(row.get(venue_col, "")).strip() if venue_col else ""
        if venue.lower() == "nan":
            venue = ""
        raw_date = str(row.get(date_col, "")).strip() if date_col else ""
        try:
            dt = (_parse_date(raw_date) if raw_date and raw_date.lower() != "nan"
                  else date.today() + timedelta(days=30))
        except ValueError:
            dt = date.today() + timedelta(days=30)
        yt = str(row.get(yt_col, "")).strip() if yt_col else ""
        if yt.lower() == "nan":
            yt = ""
        entries.append({"name": nm, "venue": venue, "date": dt, "youtube_handle": yt})
    return entries


def _entries_from_text(text):
    """One artist per line, or comma/semicolon-separated within a line —
    for the unstructured formats (Word/PDF/plain text), which carry no venue
    or date per artist, only names."""
    names = []
    for line in text.splitlines():
        line = line.strip(" \t•-–—")   # strip common bullet/dash markers
        if not line:
            continue
        for part in re.split(r"[,;]", line):
            part = part.strip()
            if part:
                names.append(part)
    seen, entries = set(), []
    for nm in names:
        key = nm.lower()
        if key in seen:
            continue
        seen.add(key)
        entries.append({"name": nm, "venue": "", "date": date.today() + timedelta(days=30),
                        "youtube_handle": ""})
    return entries


def parse_artist_file(uploaded_file):
    """Pulls a list of {name, venue, date, youtube_handle} entries out of an
    uploaded CSV, Excel, Word, PDF, or plain-text file. Returns
    (entries, error_message) — error_message is None on success."""
    fname = uploaded_file.name.lower()
    try:
        if fname.endswith(".csv"):
            entries = _entries_from_dataframe(pd.read_csv(uploaded_file))
        elif fname.endswith((".xlsx", ".xls")):
            entries = _entries_from_dataframe(pd.read_excel(uploaded_file))
        elif fname.endswith(".docx"):
            if _docx is None:
                return [], "Word file support isn't installed on this server (python-docx missing)."
            doc = _docx.Document(uploaded_file)
            entries = _entries_from_text("\n".join(p.text for p in doc.paragraphs))
        elif fname.endswith(".pdf"):
            if _pypdf is None:
                return [], "PDF support isn't installed on this server (pypdf missing)."
            reader = _pypdf.PdfReader(uploaded_file)
            entries = _entries_from_text("\n".join((p.extract_text() or "") for p in reader.pages))
        elif fname.endswith(".txt"):
            entries = _entries_from_text(uploaded_file.read().decode("utf-8", errors="ignore"))
        else:
            return [], f"Unrecognized file type: {uploaded_file.name}"
    except Exception as e:
        return [], f"Couldn't read {uploaded_file.name}: {e}"

    if not entries:
        return [], "No artist names were found in that file."
    return entries, None

try:
    from groq import Groq
    _GROQ_OK = True
except ImportError:
    Groq = None
    _GROQ_OK = False


MAX_ARTISTS = 15

# ==============================================================================
# PALETTE  (validated categorical / status palette — see dataviz skill)
# ==============================================================================

# Consulting-dashboard color discipline: ONE brand accent (Tredence orange)
# for everything that isn't status, a small neutral gray ramp for
# de-emphasized series, and red/amber/green reserved strictly for RAG status
# (outlook, confidence, trajectory, sentiment). Never more than a handful of
# distinct colors on one page — identity in multi-artist charts is carried by
# "accent = the artist in focus, gray = everyone else," not a rainbow per artist.
# Light-surface steps (soft/white theme) — same hue family throughout, just
# the light-mode column of the validated palette instead of the dark one.
ACCENT = "#eb6834"          # Tredence-style brand orange, validated light-surface step
GRAY_SCALE = ["#8a8a86", "#6f6f6b", "#a8a8a4", "#565652"]   # de-emphasized series only

# For charts whose whole point IS telling named artists apart (multi-artist
# line/area comparisons), identity needs a real distinct color per line — a
# single flat gray for "everyone but one" makes small values disappear and
# makes it impossible to tell which artist is which without hovering. This is
# the validated colorblind-checked categorical set (light-surface steps), kept
# muted rather than neon. Reserved for THIS use only — RAG stays reserved for
# status, and single-series/KPI accents stay the one brand orange.
ARTIST_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                  "#e87ba4", "#4a3aa7", "#e34948", "#2f8f86"]


def artist_color_map(names: list) -> dict:
    """One fixed, distinct color per artist name, in slate order — so the
    same artist is always the same color across every chart on the page."""
    return {name: ARTIST_PALETTE[i % len(ARTIST_PALETTE)] for i, name in enumerate(names)}

# Status colors are mode-invariant by design (never themed) — reserved for RAG.
# NEUTRAL ("nothing found / no signal") is a real color, not flat gray — flat
# gray reads as invisible, not as "informational." Darkened for AA contrast
# against a white card (a light slate-blue would be too pale to read).
GOOD, WARNING, SERIOUS, CRITICAL, NEUTRAL = "#0ca30c", "#fab219", "#ec835a", "#d03b3b", "#3d6a85"
SUCCESS_INK = "#006300"   # "delta good" text — light-surface step
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, PAGE_BG, GRID, BASELINE = "#fcfcfb", "#f9f9f7", "#e1e0d9", "#c3c2b7"

STATUS_COLOR = {"good": GOOD, "warning": WARNING, "serious": SERIOUS,
                "critical": CRITICAL, "neutral": NEUTRAL}

# A distinct color per data-source type on the "Data Sources" page — each
# type (web scraper, API, LLM, ...) gets its own fixed hue instead of one
# flat gray for all of them, so the grid is actually scannable by type.
SRC_TYPE_COLORS = {
    "Web scraper":          "#2a78d6",
    "API":                  "#1baf7a",
    "API / open database":  "#2f8f86",
    "LLM (generative AI)":  "#4a3aa7",
    "NLP libraries":        "#e87ba4",
    "NLP / rule-based":     "#eda100",
    "Internal calculation": "#eb6834",
    "API + Internal calculation": "#e34948",
}


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def trends_explore_url(terms: list, timeframe: str) -> str:
    """A live Google Trends URL for the exact query this dashboard's numbers
    are read from — the same terms and timeframe data.py's scraper uses — so
    the reading can be checked against the source, the same way a sentiment
    score can be checked against its source articles."""
    q = ",".join(quote(t) for t in terms)
    return f"https://trends.google.com/trends/explore?date={quote(timeframe)}&geo=US&q={q}"


def weather_check_url(location: str, date_str: str) -> str:
    """A plain weather search for the venue and date, so the reading can be
    sanity-checked by eye. Not a precision replay of the Open-Meteo/WeatherAPI
    call (the exact lat/lon used for that call isn't kept once scoring is
    done) — showing a slightly different coordinate as if it "matched" would
    invite more confusion, not less, so this points at a plain, honest search
    instead of a fake byte-exact reproduction."""
    q = quote(f"weather forecast for {location} on {date_str}")
    return f"https://www.google.com/search?q={q}"


def outlook_status(outlook: str) -> str:
    return {"LIKELY SELL OUT": "good", "MODERATE": "warning"}.get(outlook, "critical")


def confidence_status(level: str) -> str:
    return {"High": "good", "Medium": "warning", "Low": "critical"}.get(level, "neutral")


def trajectory_status(label: str) -> str:
    return {"Surging": "good", "Rising": "good", "Stable": "neutral",
            "Declining": "warning", "Fading": "critical"}.get(label, "neutral")


def tier_color(outlook: str) -> str:
    """Green for a strong show, amber for moderate, red for weak — a
    performance-tier color, not an artist-identity color. Right for a ranked
    leaderboard, where color should mean 'how good', not 'which artist'."""
    return STATUS_COLOR[outlook_status(outlook)]


def provenance_status(text: str) -> str:
    """Classifies a data-status string (already produced by the scraper —
    see audience_source / social_data_status / search_interest_status /
    ticket_demand_status / tourism_data_status / weather_data_type) into
    working / fallback / neutral, so real data, a fallback estimate, and
    'nothing found' each get their own color instead of all reading the same.
    "Climate Average" is a real weather ESTIMATE (a seasonal-average lookup,
    which is exactly what the Weather tab plainly displays) — it belongs with
    the fallback-estimate cases, not with genuine blanks like 'N/A'."""
    t = (text or "").lower()
    if "climate average" in t or "fallback" in t or "partial" in t or "estimate" in t:
        return "warning"
    if "unavailable" in t or "default" in t or t in ("", "n/a"):
        return "neutral"
    return "good"   # live / complete / forecast / actual reading


def why_top(row: dict) -> str:
    """A short, evidence-grounded reason for the ranking — built only from
    signals the scoring engine already produced, never invented."""
    reasons = []
    band = row.get("popularity_band")
    if band in ("Superstar", "Major"):
        reasons.append(f"{band.lower()} popularity")
    traj = row.get("trajectory_label")
    if traj in ("Surging", "Rising"):
        reasons.append("rising momentum")
    elif traj in ("Declining", "Fading"):
        reasons.append("cooling momentum")
    sent = row.get("net_sentiment_category")
    if sent in ("Very Positive", "Positive"):
        reasons.append("positive press")
    elif sent in ("Negative", "Very Negative"):
        reasons.append("negative press")
    if row.get("competing_events"):
        reasons.append("local competition nearby")
    if not reasons:
        return "No standout signal either way this run."
    return "Why: " + ", ".join(reasons[:3]) + "."


def pluralize(n: int, word: str) -> str:
    """'1 show', '5 shows' — never a leaked '(s)' placeholder."""
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def kpi_delta_html(current, prior):
    """A small up/down arrow with a real % change — rendered ONLY when an
    actual prior reading exists. No arrow is shown rather than a fabricated
    one when there's no history to compare against yet."""
    if (prior is None or not isinstance(current, (int, float))
            or not isinstance(prior, (int, float)) or prior == 0):
        return '<span style="color:%s; font-size:.74rem;">First reading — no prior period yet</span>' % MUTED
    pct = (current - prior) / abs(prior) * 100
    up = pct >= 0
    color = SUCCESS_INK if up else CRITICAL
    arrow = "▲" if up else "▼"
    return f'<span style="color:{color}; font-size:.78rem; font-weight:700;">{arrow} {abs(pct):.0f}% vs prior reading</span>'


def build_insight(filtered_rows, ranked_rows) -> str:
    """One computed headline sentence for the callout box — built only from
    numbers already on the slate, never invented."""
    if not ranked_rows:
        return ""
    top = ranked_rows[0]
    scored = [r.get("overall_demand_score") for r in filtered_rows if r.get("overall_demand_score") is not None]
    n_sellout = sum(1 for r in filtered_rows if r.get("demand_outlook") == "LIKELY SELL OUT")
    bits = [f"{top['artist_name']} leads the slate at {top.get('overall_demand_score','?')}/10"]
    reason = why_top(top)
    if reason.startswith("Why: "):
        bits.append("driven by " + reason[len("Why: "):].rstrip("."))
    if len(filtered_rows) > 1 and n_sellout:
        bits.append(f"{pluralize(n_sellout, 'show')} of {len(filtered_rows)} "
                   f"{'is' if n_sellout == 1 else 'are'} tracking LIKELY SELL OUT")
    if scored:
        bits.append(f"average demand across the slate is {sum(scored)/len(scored):.1f}/10")
    return " — ".join(bits) + "."


# ==============================================================================
# PAGE SETUP + STYLING
# ==============================================================================

st.set_page_config(
    page_title="Live Concert Demand Model",
    page_icon="\U0001f3ab",
    layout="wide",
    initial_sidebar_state="expanded",
)

# One-color nav discipline: color here means "selected", not "which page" —
# no per-item rainbow, no bullet dots. The active item is a solid accent
# chip; every other item is quiet until hovered, when it picks up a soft
# accent-tinted background — the standard modern-sidebar affordance instead
# of a plain bulleted list.
_nav_accent_css = f'''
    section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{
        background: {ACCENT} !important; color: #ffffff !important;
        box-shadow: 0 6px 16px -4px {_rgba(ACCENT, 0.45)} !important;
    }}
'''

st.markdown(f"""
<style>
    * {{ font-variant-numeric: tabular-nums; }}

    /* Ambient gradient backdrop — fixed so it reads as one continuous surface
       behind the page, not a background that scrolls with content. Very low
       opacity: it should register as atmosphere, not color. */
    .stApp {{
        background:
            radial-gradient(circle at 6% 4%,   {_rgba(ACCENT,0.06)} 0%, transparent 34%),
            radial-gradient(circle at 96% 100%, {_rgba(ACCENT,0.04)} 0%, transparent 40%),
            {PAGE_BG};
        background-attachment: fixed;
    }}
    .block-container {{ padding-top: 1.6rem; max-width: 1220px; }}

    ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
    ::-webkit-scrollbar-thumb {{ background: {GRID}; border-radius: 8px; }}
    ::-webkit-scrollbar-thumb:hover {{ background: {BASELINE}; }}

    .hero-banner {{
        padding: 1.3rem 1.6rem; margin-bottom: 1.4rem; border-radius: 16px;
        background: {_rgba(SURFACE, 0.7)}; backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid {GRID};
        box-shadow: 0 12px 32px -12px {_rgba(ACCENT,0.25)}, 0 1px 2px rgba(0,0,0,0.2);
    }}
    .hero-title {{
        font-size: 1.55rem; font-weight: 700; color: {INK}; margin: 0;
        letter-spacing: -.01em;
    }}
    .hero-accent {{
        display: inline-block; width: 4px; height: 1.15rem; margin-right: .6rem;
        background: {ACCENT}; vertical-align: -2px; border-radius: 2px;
    }}
    .hero-sub {{ color: {INK2}; margin-top: .35rem; font-size: .92rem; }}

    .card {{
        border-radius: 14px; padding: 1.2rem 1.4rem; margin-bottom: 1rem;
        background: {SURFACE}; border: 1px solid {GRID};
        box-shadow: 0 1px 2px rgba(11,11,11,0.03), 0 6px 20px -10px rgba(11,11,11,0.07);
    }}
    .lb-card {{
        border-radius: 14px; padding: 1.05rem 1.3rem; margin-bottom: .8rem;
        background: {SURFACE}; border: 1px solid {GRID}; border-left: 3px solid var(--accent, {ACCENT});
        box-shadow: 0 1px 2px rgba(11,11,11,0.03), 0 8px 22px -10px rgba(11,11,11,0.08);
        transition: box-shadow .18s ease, transform .18s ease;
    }}
    .lb-card:hover {{
        box-shadow: 0 2px 4px rgba(11,11,11,0.04), 0 14px 30px -10px rgba(11,11,11,0.12);
        transform: translateY(-1px);
    }}
    .metric-card {{
        border-radius: 16px; padding: 1rem 1.2rem; height: 100%;
        background: {SURFACE}; border: 1px solid {GRID};
        box-shadow: 0 1px 2px rgba(11,11,11,0.03), 0 6px 18px -10px rgba(11,11,11,0.06);
        transition: box-shadow .18s ease, transform .18s ease;
    }}
    .metric-card.tinted {{
        background: linear-gradient(150deg, {_rgba(ACCENT,0.14)} 0%, {SURFACE} 65%);
    }}
    /* The gauge sits in a native st.container(border=True) next to the
       tinted metric cards — give it the exact same treatment (marked via a
       hidden span inside it) so the row reads as one designed component
       instead of two different card styles side by side. */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.gauge-kpi-marker) {{
        border-radius: 16px !important; border: 1px solid {GRID} !important;
        background: linear-gradient(150deg, {_rgba(ACCENT,0.14)} 0%, {SURFACE} 65%) !important;
        box-shadow: 0 1px 2px rgba(11,11,11,0.03), 0 6px 18px -10px rgba(11,11,11,0.06) !important;
    }}
    .metric-card:hover {{
        box-shadow: 0 2px 4px rgba(11,11,11,0.04), 0 10px 24px -8px rgba(11,11,11,0.10);
        transform: translateY(-1px);
    }}
    .metric-label {{ font-size: .72rem; color: {MUTED}; text-transform: uppercase;
                     letter-spacing: .06em; margin-bottom: .3rem; font-weight: 700; }}
    .metric-value {{ font-size: 1.55rem; font-weight: 700; color: {INK}; line-height: 1.15; }}
    .metric-sub   {{ font-size: .78rem; color: {INK2}; margin-top: .25rem; font-weight: 400; }}

    .callout {{
        border-radius: 10px; padding: .85rem 1.1rem; margin-bottom: 1rem;
        background: {_rgba(ACCENT, 0.10)}; border: 1px solid {_rgba(ACCENT, 0.35)};
        border-left: 3px solid {ACCENT}; color: {INK}; font-size: .9rem; font-weight: 400;
    }}
    .callout b {{ font-weight: 700; }}

    .status {{
        display: inline-flex; align-items: center; gap: .45rem;
        font-weight: 600; font-size: .82rem; color: {INK2};
    }}
    .status-dot {{
        display: inline-block; width: 8px; height: 8px; border-radius: 50%; flex: none;
    }}
    .tag {{
        display: inline-flex; align-items: center; gap: .35rem;
        padding: .12rem .55rem .12rem .45rem; border-radius: 4px;
        font-weight: 600; font-size: .68rem; letter-spacing: .01em;
        color: {INK2}; background: {PAGE_BG}; border: 1px solid {GRID};
        border-left: 3px solid var(--tagcolor, {MUTED});
    }}
    .stat-grid {{
        display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
        gap: .9rem; background: {PAGE_BG}; border-radius: 8px; padding: .7rem .9rem;
    }}
    .stat {{ display: flex; flex-direction: column; }}
    .stat-label {{ font-size: .66rem; color: {MUTED}; text-transform: uppercase;
                   letter-spacing: .05em; font-weight: 600; }}
    .stat-value {{ font-size: .92rem; font-weight: 700; color: {INK}; margin-top: .15rem; }}

    .calc-row {{
        display: flex; justify-content: space-between; align-items: baseline;
        padding: .38rem 0; border-bottom: 1px solid {GRID};
    }}
    .calc-row:last-child {{ border-bottom: none; }}
    .calc-label {{ color: {INK2}; font-size: .85rem; }}
    .calc-value {{ font-weight: 700; font-size: .88rem; font-variant-numeric: tabular-nums; }}

    .news-card {{
        border-radius: 10px; padding: .85rem 1.05rem; margin-bottom: .6rem;
        background: {SURFACE}; border: 1px solid {GRID}; border-left: 3px solid var(--accent, {MUTED});
        box-shadow: 0 1px 2px rgba(11,11,11,0.03), 0 4px 14px -8px rgba(11,11,11,0.06);
    }}
    .src-card {{
        border-radius: 12px; padding: .95rem 1.1rem; margin-bottom: .8rem; height: 100%;
        background: {SURFACE}; border: 1px solid {GRID};
        box-shadow: 0 1px 2px rgba(11,11,11,0.03), 0 6px 18px -10px rgba(11,11,11,0.06);
        transition: box-shadow .18s ease, transform .18s ease;
    }}
    .src-card:hover {{
        box-shadow: 0 2px 4px rgba(11,11,11,0.04), 0 10px 22px -8px rgba(11,11,11,0.09);
        transform: translateY(-1px);
    }}

    h5, .stMarkdown h5 {{ font-weight: 600 !important; color: {INK}; }}

    div[data-testid="stSegmentedControl"] label {{ border-radius: 8px !important; font-size: .88rem !important; }}

    /* Real Streamlit containers (border=True) used for chart cards — match the
       same elevated-card language instead of the default flat 1px box. */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(div[data-testid="stPlotlyChart"]) {{
        border-radius: 14px !important; border-color: {GRID} !important;
        box-shadow: 0 1px 2px rgba(11,11,11,0.03), 0 8px 22px -10px rgba(11,11,11,0.07);
    }}

    /* Primary buttons (Analyze the slate, etc.) — solid brand accent. The
       sidebar's own primary-button rule above has higher specificity and
       wins there, so this only affects main-content buttons. */
    [data-testid="stBaseButton-primary"] {{
        background: {ACCENT} !important;
        border: none !important; color: white !important;
        box-shadow: 0 4px 14px -4px {_rgba(ACCENT,0.45)} !important;
        transition: box-shadow .18s ease, transform .18s ease !important;
    }}
    [data-testid="stBaseButton-primary"]:hover {{
        box-shadow: 0 6px 18px -4px {_rgba(ACCENT,0.55)} !important;
        transform: translateY(-1px);
    }}

    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {SURFACE} 0%, {PAGE_BG} 100%);
        border-right: 1px solid {GRID};
    }}
    section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
    section[data-testid="stSidebar"] h3 {{
        font-size: .78rem !important; font-weight: 700 !important; color: {MUTED} !important;
        text-transform: uppercase; letter-spacing: .08em; margin-bottom: .7rem !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {{ gap: .35rem !important; }}
    section[data-testid="stSidebar"] .stButton button {{
        text-align: left !important; justify-content: flex-start !important;
        border-radius: 10px !important; font-weight: 600 !important; font-size: .9rem !important;
        border: 1px solid transparent !important; padding: .62rem .9rem !important;
        transition: background-color .15s ease, color .15s ease, border-color .15s ease !important;
    }}
    /* Streamlit wraps the button label in its own inner div/p/span, which
       carries its own centered justify-content — override those too, or the
       outer button's left-align above is silently ignored. */
    section[data-testid="stSidebar"] .stButton button div,
    section[data-testid="stSidebar"] .stButton button p,
    section[data-testid="stSidebar"] .stButton button span {{
        text-align: left !important; justify-content: flex-start !important; width: 100% !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{
        background: transparent !important; color: {INK2} !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {{
        background: {_rgba(ACCENT,0.09)} !important; color: {INK} !important;
        border-color: {_rgba(ACCENT,0.22)} !important;
    }}
    {_nav_accent_css}

    /* The native "reopen sidebar" control (the ">>" shown once the sidebar is
       collapsed) — label it "Menu" instead of leaving it as a bare icon. */
    [data-testid="stExpandSidebarButton"] {{
        display: inline-flex !important; align-items: center !important;
        width: auto !important; gap: .3rem; padding: .3rem .7rem !important;
        border-radius: 6px; background: {SURFACE} !important; border: 1px solid {GRID};
    }}
    [data-testid="stExpandSidebarButton"]::after {{
        content: "Menu"; font-size: .82rem; font-weight: 600; color: {INK2};
        font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    }}
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# CACHED RESOURCES
# ==============================================================================

@st.cache_resource(show_spinner=False)
def get_client():
    if _GROQ_OK and GROQ_API_KEY:
        try:
            return Groq(api_key=GROQ_API_KEY)
        except Exception:
            return None
    return None


@st.cache_resource(show_spinner=False)
def get_history():
    return HistoryStore()


# ==============================================================================
# SMALL DISPLAY HELPERS
# ==============================================================================

def status(text: str, status_key: str) -> str:
    """A minimal status indicator: a small colored dot plus text — no colored
    background box, no emoji. This is the professional-dashboard idiom for
    state (outlook, confidence, trajectory) instead of a bright pill button."""
    color = STATUS_COLOR.get(status_key, NEUTRAL)
    return (f'<span class="status"><span class="status-dot" '
            f'style="background:{color};"></span>{text}</span>')


def tag(text: str, color: str) -> str:
    return f'<span class="tag" style="--tagcolor:{color};">{text}</span>'


def stat(label: str, value: str) -> str:
    """One entry in a horizontal stat row: small caps label above a bold
    value, separated from its neighbour by a hairline divider."""
    return (f'<span class="stat"><span class="stat-label">{label}</span>'
            f'<span class="stat-value">{value}</span></span>')


def sparkline_svg(values, width=76, height=24):
    """A tiny inline trend line for inside a KPI tile — cheap (no Plotly
    instance per tile) and only ever called with real historical points;
    returns nothing if there isn't enough real history to draw one.

    Colored by the ACTUAL first-to-last direction (green up / red down),
    never a fixed accent color — a line that can visually dip while its
    color claims "up" is exactly the mixed signal to avoid. A dot marks the
    latest (rightmost) point so the current reading is unambiguous even if
    the path in between wiggles."""
    idx_vals = [(i, v) for i, v in enumerate(values) if isinstance(v, (int, float))]
    if len(idx_vals) < 2:
        return ""
    vs = [v for _, v in idx_vals]
    lo, hi = min(vs), max(vs)
    span = (hi - lo) or 1
    step = width / (len(values) - 1)
    pts = [(i * step, height - ((v - lo) / span) * height) for i, v in idx_vals]
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    color = SUCCESS_INK if vs[-1] >= vs[0] else CRITICAL
    last_x, last_y = pts[-1]
    return (f'<svg width="{width}" height="{height}" style="display:block; margin-top:.4rem;">'
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
            f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="2.5" fill="{color}"/></svg>')


def metric_card(label, value, sub="", color=None, accent=None, sparkline=None):
    """`color` tints the number; `accent` additionally washes the card in a
    soft gradient tint of that color (the "colorful KPI tile" pattern) rather
    than a flat top border. `sparkline`, when given real historical values,
    draws a tiny trend line under the number."""
    color = color or accent
    color_style = f"color:{color};" if color else ""
    card_class = "metric-card tinted" if accent else "metric-card"
    spark_html = sparkline_svg(sparkline) if sparkline else ""
    st.markdown(
        f'<div class="{card_class}"><div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="{color_style}">{value}</div>'
        f'<div class="metric-sub">{sub}</div>{spark_html}</div>',
        unsafe_allow_html=True,
    )


_CHART_FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def gauge_chart(value, max_value, title, color, height=190, suffix=""):
    """A speedometer-style gauge for one headline score — a single value
    against its own known ceiling, which is exactly the case a gauge suits
    (not a comparison across artists — those stay as lines elsewhere)."""
    value = value if isinstance(value, (int, float)) else 0
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number=dict(suffix=suffix, font=dict(size=26, color=INK, family=_CHART_FONT)),
        title=dict(text=title, font=dict(size=12.5, color=MUTED, family=_CHART_FONT)),
        gauge=dict(
            axis=dict(range=[0, max_value], tickcolor=MUTED, tickfont=dict(size=9, color=MUTED)),
            bar=dict(color=color, thickness=0.28),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            steps=[dict(range=[0, max_value], color=_rgba(color, 0.14))],
        ),
    ))
    fig.update_layout(
        height=height, margin=dict(l=18, r=18, t=44, b=6),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=_CHART_FONT),
    )
    return fig


def donut_chart(labels, values, colors, height=280, center_value="", center_caption=""):
    """A donut for a genuine part-to-whole read (percentages that sum to
    100) — used for the press sentiment mix, not for comparing artists. The
    center carries a bold headline number with a small caption beneath it,
    rather than one small line of text lost in the middle of the ring."""
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.66,
        marker=dict(colors=colors, line=dict(color=SURFACE, width=2)),
        textinfo="percent", textfont=dict(size=12, color="#ffffff", family=_CHART_FONT),
        hovertemplate="%{label}: %{value:g}%<extra></extra>",
        sort=False,
    ))
    fig.update_layout(
        height=height, showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5,
                    font=dict(color=INK2, size=11.5, family=_CHART_FONT), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(text=f"<b>{center_value}</b>", x=0.5, y=0.56, showarrow=False,
                font=dict(size=26, color=INK, family=_CHART_FONT)),
            dict(text=center_caption, x=0.5, y=0.40, showarrow=False,
                font=dict(size=11.5, color=MUTED, family=_CHART_FONT)),
        ],
    )
    return fig


def line_chart(x, series: dict, y_title="", height=300, show_values=False, area=False):
    """A restrained single-axis line+marker chart. `series` maps a name to
    (y_values, color). Straight segments (not a spline) — these are discrete
    category comparisons, not a continuous curve, so a smoothed line would
    imply data between the points that doesn't exist. `area` fills a single
    series down to zero, the standard treatment for a real time trend."""
    fig = go.Figure()
    for name, (y, color) in series.items():
        fig.add_trace(go.Scatter(
            x=x, y=y, name=name, mode="lines+markers+text" if show_values else "lines+markers",
            line=dict(color=color, width=2.25, shape="linear"),
            marker=dict(size=6, color=color, line=dict(color=SURFACE, width=1.5)),
            fill="tozeroy" if (area and len(series) == 1) else None,
            fillcolor=_rgba(color, 0.08) if (area and len(series) == 1) else None,
            text=[("" if v is None else f"{v:g}") for v in y] if show_values else None,
            textposition="top center",
            textfont=dict(size=11, color=INK2, family=_CHART_FONT),
            cliponaxis=False,
            hovertemplate="%{x}: <b>%{y}</b><extra>" + name + "</extra>",
        ))
    fig.update_layout(
        height=height, plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        margin=dict(l=4, r=20, t=(34 if len(series) > 1 else 10), b=4),
        font=dict(color=INK2, size=12, family=_CHART_FONT),
        showlegend=len(series) > 1,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                     font=dict(color=INK2, size=11.5), bgcolor="rgba(0,0,0,0)",
                     itemsizing="constant"),
        yaxis=dict(title=dict(text=y_title, font=dict(color=MUTED, size=11)),
                    gridcolor=GRID, griddash="dot", zeroline=True, zerolinecolor=BASELINE,
                    zerolinewidth=1, showline=False, color=MUTED, tickfont=dict(size=11)),
        xaxis=dict(showgrid=False, showline=True, linecolor=GRID, color=MUTED,
                    tickfont=dict(size=11), ticks=""),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=SURFACE, font=dict(color=INK, size=12, family=_CHART_FONT),
                        bordercolor=GRID),
    )
    return fig


def contribution_bars(pairs, height=None):
    """A horizontal bar per leaf component that adds up to a reported score —
    magnitude-by-category is the correct chart form here (these genuinely sum).
    Colored with the brand accent (+ neutral gray for negative values) rather
    than red/green — this is a magnitude, not a status, so RAG stays reserved
    for outlook/confidence/sentiment. Direct-labeled so the reader never has
    to hover for the number."""
    labels = [p[0] for p in pairs]
    values = [p[1] for p in pairs]
    height = height or (32 * len(pairs) + 24)
    has_negative = any(v < 0 for v in values)
    colors = ([ACCENT if v >= 0 else GRAY_SCALE[1] for v in values]
              if has_negative else [ACCENT] * len(values))
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker=dict(color=colors, cornerradius=3),
        text=[f"{v:+g}" if has_negative else f"{v:g}" for v in values],
        textposition="outside", textfont=dict(size=11.5, color=INK2, family=_CHART_FONT),
        cliponaxis=False,
        hovertemplate="%{y}: %{x}<extra></extra>",
    ))
    fig.update_layout(
        height=height, plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        margin=dict(l=4, r=34, t=4, b=4), showlegend=False,
        font=dict(size=11.5, family=_CHART_FONT, color=INK2),
        xaxis=dict(gridcolor=GRID, griddash="dot", zeroline=True, zerolinecolor=BASELINE,
                    color=MUTED, tickfont=dict(size=11)),
        yaxis=dict(showgrid=False, color=INK, autorange="reversed", tickfont=dict(size=12)),
    )
    return fig


def fmt_k(v):
    """One number-formatting rule, applied everywhere a large count shows up
    (chart axes, hover, tiles) — K/M abbreviations, never a bare 6-digit count
    in one place and a formatted one next to it."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(v) >= 1_000_000:
        return f"{v/1_000_000:g}M"
    if abs(v) >= 1_000:
        return f"{v/1_000:g}K"
    return f"{v:g}"


def grouped_bar_chart(x, series: dict, y_title="", y_max=None, height=400):
    """Clustered bars — one bar per artist per category, side by side, never
    stacked. Each artist keeps its ONE fixed color from everywhere else on
    the dashboard (see ARTIST_PALETTE / artist_color_map), so the same
    artist is always the same color on every chart. Value labels sit on top
    of every bar; the y-axis is pinned to the metric's real ceiling rather
    than autoscaling, so the same chart always reads at the same scale."""
    colors = artist_color_map(list(series.keys()))
    fig = go.Figure()
    for name, (y, _c) in series.items():
        fig.add_trace(go.Bar(
            x=x, y=y, name=name,
            marker=dict(color=colors[name], cornerradius=3),
            texttemplate="%{y:g}", textposition="outside",
            textfont=dict(size=11, color=INK, family=_CHART_FONT),
            cliponaxis=False,
            hovertemplate="%{x}: %{y}<extra>" + name + "</extra>",
        ))
    fig.update_layout(
        barmode="group", height=height, plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        margin=dict(l=4, r=16, t=(46 if len(series) > 1 else 12), b=4),
        font=dict(color=INK2, size=12, family=_CHART_FONT),
        showlegend=len(series) > 1,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0,
                     font=dict(color=INK2, size=11.5), bgcolor="rgba(0,0,0,0)"),
        yaxis=dict(title=dict(text=y_title, font=dict(color=MUTED, size=11)),
                    range=[0, y_max] if y_max else None,
                    gridcolor=GRID, griddash="dot", zeroline=True, zerolinecolor=BASELINE,
                    color=MUTED, tickfont=dict(size=11)),
        xaxis=dict(showgrid=False, color=MUTED, tickfont=dict(size=12)),
        bargap=0.22, bargroupgap=0.12,
        hoverlabel=dict(bgcolor=SURFACE, font=dict(color=INK, size=12, family=_CHART_FONT),
                        bordercolor=GRID),
    )
    return fig


# ==============================================================================
# HERO
# ==============================================================================

st.markdown(
    '<div class="hero-banner"><div class="hero-title">'
    '<span class="hero-accent"></span>Live Concert Demand Model</div>'
    '<div class="hero-sub">Compare shows side by side and forecast ticket demand '
    'before you commit to a market.</div></div>',
    unsafe_allow_html=True,
)


# ==============================================================================
# MULTI-ARTIST INPUT BUILDER
# ==============================================================================

if "row_ids" not in st.session_state:
    st.session_state.row_ids = [0]
    st.session_state.row_seq = 1


def _add_row():
    if len(st.session_state.row_ids) < MAX_ARTISTS:
        st.session_state.row_ids.append(st.session_state.row_seq)
        st.session_state.row_seq += 1


def _remove_row(rid):
    if rid in st.session_state.row_ids:
        st.session_state.row_ids.remove(rid)
    for pfx in ("name_", "venue_", "date_"):
        st.session_state.pop(f"{pfx}{rid}", None)


DASHBOARD_UPLOAD_CAP = 60   # see the note in the upload tab for why this is capped

st.markdown("##### Build your show slate")
input_tabs = st.tabs(["Manual entry", "Upload a file"])

with input_tabs[0]:
    st.caption("Add every artist you want to size up. Put two or more shows in the "
               "same city within a few days of each other to see the market-rivalry adjustment kick in.")

    for pos, rid in enumerate(st.session_state.row_ids):
        c1, c2, c3, c4 = st.columns([2.6, 2.2, 1.5, 0.4])
        lbl_vis = "visible" if pos == 0 else "collapsed"
        with c1:
            st.text_input("Artist", key=f"name_{rid}", placeholder="e.g. Billie Eilish",
                          label_visibility=lbl_vis)
        with c2:
            st.text_input("Venue / location", key=f"venue_{rid}", placeholder="e.g. Austin, TX",
                          label_visibility=lbl_vis)
        with c3:
            st.date_input("Concert date", key=f"date_{rid}",
                          value=st.session_state.get(f"date_{rid}", date.today() + timedelta(days=30)),
                          min_value=date.today() - timedelta(days=365 * 3),
                          label_visibility=lbl_vis)
        with c4:
            if pos == 0:
                st.write("")
            if len(st.session_state.row_ids) > 1:
                st.button("✕", key=f"rm_{rid}", on_click=_remove_row, args=(rid,),
                          help="Remove this show")

    st.button("+ Add another artist", on_click=_add_row,
              disabled=len(st.session_state.row_ids) >= MAX_ARTISTS,
              use_container_width=True)
    if len(st.session_state.row_ids) >= MAX_ARTISTS:
        st.caption(f"Slate is full at {MAX_ARTISTS} shows.")

with input_tabs[1]:
    st.markdown(
        "- **Formats:** CSV, Excel, Word, PDF, or plain text\n"
        "- **CSV/Excel columns:** `artist_name`, `venue`, `concert_date`, `youtube_handle` "
        "(same format `main.py --input` reads)\n"
        "- **Anything else:** read as a plain list of names, one per line"
    )
    if "uploader_key_suffix" not in st.session_state:
        st.session_state.uploader_key_suffix = 0
    uploaded = st.file_uploader("Artist file", type=["csv", "xlsx", "xls", "docx", "pdf", "txt"],
                                key=f"artist_file_{st.session_state.uploader_key_suffix}",
                                label_visibility="collapsed")

    if uploaded is not None:
        entries_up, err = parse_artist_file(uploaded)
        if err:
            st.error(err)
            st.session_state.pop("uploaded_entries", None)
        else:
            st.session_state["uploaded_entries"] = entries_up
            n = len(entries_up)
            est_sec = n * 60   # ~60s/artist: several live scrapes + API calls each
            est_txt = f"{est_sec // 60} min" if est_sec < 3600 else f"{est_sec / 3600:.1f} hr"
            st.success(f"Found {pluralize(n, 'artist name')} in {uploaded.name}. "
                       f"Estimated time to analyze all of them here: ~{est_txt}.")
            preview_df = pd.DataFrame(entries_up[:15]).rename(
                columns={"name": "Artist", "venue": "Venue", "date": "Date",
                        "youtube_handle": "YouTube handle"})
            st.dataframe(preview_df, use_container_width=True, hide_index=True)
            if n > 15:
                st.caption(f"...and {n - 15} more.")

            if n > DASHBOARD_UPLOAD_CAP:
                st.warning(
                    f"{n} artists is more than this live dashboard can reliably run in one sitting — "
                    f"a browser tab held open for {est_txt} is likely to drop before it finishes. "
                    f"For a batch this size, run it from the command line instead: it has no such "
                    f"limit, survives interruptions better, and writes a full Excel report.\n\n"
                    f"```\npython main.py --input your_file.csv\n```\n\n"
                    f"(main.py reads CSV directly — if you uploaded Excel/Word/PDF, save the list as "
                    f"a CSV with an `artist_name` column first.) Clicking **Analyze the slate** below "
                    f"will run just the first {DASHBOARD_UPLOAD_CAP} here instead of all {n}."
                )
    elif "uploaded_entries" in st.session_state:
        st.caption(f"{pluralize(len(st.session_state['uploaded_entries']), 'artist')} loaded from a "
                   "previous upload. Upload a new file to replace them.")

    if "uploaded_entries" in st.session_state:
        if st.button("Clear uploaded file"):
            st.session_state.pop("uploaded_entries", None)
            st.session_state.uploader_key_suffix += 1   # forces a fresh, empty uploader widget
            st.rerun()

analyze_clicked = st.button("Analyze the slate", type="primary", use_container_width=True)


# ==============================================================================
# BATCH ANALYSIS  (mirrors main.py's competition-adjustment pass)
# ==============================================================================

def _apply_competition(rows, window_days: int = 3):
    placeable = [r for r in rows if r.get("_comp_coords") and r.get("_comp_date")]
    for r in placeable:
        diff_ct = sim_ct = 0
        for other in placeable:
            if other is r:
                continue
            if other["_comp_coords"] != r["_comp_coords"]:
                continue
            if abs((other["_comp_date"] - r["_comp_date"]).days) > window_days:
                continue
            if same_genre_family(r["_comp_genre"], other["_comp_genre"]):
                sim_ct += 1
            else:
                diff_ct += 1
        if diff_ct == 0 and sim_ct == 0:
            continue
        total_rivals = diff_ct + sim_ct
        r["competing_events"] = (f"{total_rivals} in batch"
                                 + (f" ({sim_ct} same-genre)" if sim_ct else ""))
        comp_adj = competition_adjustment(diff_ct, sim_ct)
        if comp_adj != 0.0:
            set_competition(r["_scores"], comp_adj)
            r["overall_demand_score"]   = r["_scores"]["overall_demand_score"]
            r["demand_outlook"]         = r["_scores"]["demand_outlook"]
            r["competition_adjustment"] = comp_adj
            r["_internal_calc"] = _build_internal_calc(
                r["artist_name"], r["_scores"], r["_artist_data"])
    for r in rows:
        for k in ("_scores", "_artist_data", "_comp_coords", "_comp_genre", "_comp_date"):
            r.pop(k, None)
    return rows


if analyze_clicked:
    uploaded_entries = st.session_state.get("uploaded_entries")
    truncated_from = None
    if uploaded_entries:
        if len(uploaded_entries) > DASHBOARD_UPLOAD_CAP:
            truncated_from = len(uploaded_entries)
            uploaded_entries = uploaded_entries[:DASHBOARD_UPLOAD_CAP]
        entries = [(e["name"], e["venue"], e["date"], e.get("youtube_handle") or None)
                  for e in uploaded_entries]
    else:
        entries = []
        for rid in st.session_state.row_ids:
            nm = st.session_state.get(f"name_{rid}", "").strip()
            vn = st.session_state.get(f"venue_{rid}", "").strip()
            dt = st.session_state.get(f"date_{rid}", date.today() + timedelta(days=30))
            if nm:
                entries.append((nm, vn, dt, None))

    if not entries:
        st.error("Add at least one artist name before analyzing.")
    else:
        if truncated_from:
            st.info(f"Running the first {len(entries)} of {truncated_from} uploaded artists here — "
                   f"see the file-upload tab for the command-line option to run all of them.")
        client  = get_client()
        history = get_history()
        rows, failures = [], []
        progress = st.progress(0.0, text="Warming up the stage lights...")
        for i, (nm, vn, dt, yt) in enumerate(entries):
            progress.progress(i / len(entries), text=f"Gathering live data for {nm} ({i+1}/{len(entries)})...")
            try:
                row = analyze_artist(artist=nm, venue=vn, concert_date=dt,
                                     client=client, history=history, youtube_handle=yt)
                rows.append(row)
            except Exception as e:
                failures.append((nm, str(e)))
        if rows:
            progress.progress(0.97, text="Checking for market rivals in the slate...")
            rows = _apply_competition(rows)
        progress.empty()
        for nm, err in failures:
            st.warning(f"Couldn't analyze **{nm}**: {err}")
        if rows:
            st.session_state["results"] = rows
        elif not failures:
            st.session_state.pop("results", None)


# ==============================================================================
# RESULTS
# ==============================================================================

results = st.session_state.get("results", [])

if not results:
    st.info("Build your slate above and click **Analyze the slate** to light up the dashboard.")
else:
    filtered = results
    artist_order = [r["artist_name"] for r in filtered]
    multi = len(filtered) > 1
    sorted_rows = sorted(filtered, key=lambda r: (r.get("overall_demand_score") is None,
                                                  -(r.get("overall_demand_score") or 0)))

    def pick_artist(label="Focus on"):
        if not multi:
            return filtered[0]
        choice = st.segmented_control(label, artist_order, default=artist_order[0],
                                       key="artist_pick_" + label)
        choice = choice or artist_order[0]
        return next(r for r in filtered if r["artist_name"] == choice)

    # A small icon per item speeds up scanning — the label text (used for
    # nav_section / section.endswith(...) matching everywhere) is unaffected
    # since it's always the trailing part of the string.
    NAV_ITEMS = ["\U0001f9ed Overview", "\U0001f4ca Score Breakdown", "\U0001f4f0 Sentiment",
                 "\U0001f4f1 Social & Streaming", "☁️ Weather & Economy",
                 "\U0001f9ee How Scores Are Built", "\U0001f5c2️ Data Sources"]
    if "nav_section" not in st.session_state or st.session_state.nav_section not in NAV_ITEMS:
        st.session_state.nav_section = NAV_ITEMS[0]

    def _select_nav(item):
        # An on_click callback runs BEFORE the script reruns, so by the time
        # this same loop re-renders the buttons below, session_state is
        # already updated — the clicked item highlights immediately instead
        # of lagging one click behind (the "primary" type below would
        # otherwise be computed from the stale pre-click value).
        st.session_state.nav_section = item

    with st.sidebar:
        st.markdown("### Menu")
        for item in NAV_ITEMS:
            is_active = st.session_state.nav_section == item
            st.button(item, key=f"nav_{item}", use_container_width=True,
                     type="primary" if is_active else "secondary",
                     on_click=_select_nav, args=(item,))
        st.caption(f"{pluralize(len(results), 'show')} on the slate.")

    section = st.session_state.nav_section
    st.write("")

    # ── OVERVIEW ─────────────────────────────────────────────────────────────
    if section.endswith("Overview"):
        spotlight_names = [r["artist_name"] for r in sorted_rows]

        # ── Insight callout — a computed headline, not a decorative banner ──
        insight = build_insight(filtered, sorted_rows)
        if insight:
            st.markdown(f'<div class="callout">{insight}</div>', unsafe_allow_html=True)

        # ── Row 1: KPI scorecards — headline scores for a chosen artist
        # (defaults to the slate leader, switchable to anyone on the slate),
        # each with a real trend where we actually have history to compare
        # against. ──────────────────────────────────────────────────────
        top = None
        if spotlight_names:
            hcol1, hcol2 = st.columns([3, 1.6])
            with hcol2:
                spotlight_name = st.selectbox("Headline scores for", spotlight_names,
                                              index=0, key="spotlight_artist")
            top = next(r for r in sorted_rows if r["artist_name"] == spotlight_name)
            with hcol1:
                suffix = " (top of slate)" if spotlight_name == spotlight_names[0] else ""
                st.markdown(f"##### Headline scores · {top['artist_name']}{suffix}")

        history = get_history()
        traj_prior, traj_series = None, None
        if top:
            try:
                snaps = sorted(history._snapshots(top["artist_name"]), key=lambda s: s["day"])
                cutoffs = [(date.today() - timedelta(days=d)).isoformat() for d in (30, 15, 7)]
                points = []
                for cutoff in cutoffs:
                    past = [s for s in snaps if s["day"] <= cutoff]
                    points.append(past[-1]["trajectory_score"] if past else None)
                points.append(top.get("trajectory_score"))
                traj_prior = points[2]   # the ~7-day-old reading, for the % delta
                if sum(v is not None for v in points) >= 2:
                    traj_series = points   # enough real points for a sparkline
            except Exception:
                traj_prior, traj_series = None, None

        if top:
            gcol, kcol = st.columns([1, 3])
            with gcol:
                with st.container(border=True):
                    # Marks this container so the CSS below can give it the
                    # same tinted, borderless look as the metric cards next to
                    # it — otherwise a native bordered container and our
                    # custom cards read as two different components in one row.
                    st.markdown('<span class="gauge-kpi-marker"></span>', unsafe_allow_html=True)
                    st.plotly_chart(
                        gauge_chart(top.get("overall_demand_score", 0), 10, "Overall Demand",
                                   tier_color(top.get("demand_outlook", ""))),
                        use_container_width=True,
                    )
            with kcol:
                k2, k3, k4, k5, k6 = st.columns(5)
                traj = top.get("trajectory_score")
                kpis = [
                    (k2, "Popularity", f"{top.get('popularity_score','?')}/100", None, None),
                    (k3, "Net Sentiment", f"{top.get('net_sentiment_score','?')}/100", None, None),
                    (k4, "Trajectory", f"{traj:+}/10" if isinstance(traj, (int, float)) else "?/10",
                     (traj, traj_prior), traj_series),
                    (k5, "Audience Strength", f"{top.get('audience_strength_score','?')}/100", None, None),
                    (k6, "Demand Confidence", str(top.get("demand_confidence", "N/A")), None, None),
                ]
                no_prior_shown = False
                for col, label, value, delta_pair, spark in kpis:
                    with col:
                        if delta_pair:
                            delta_html = kpi_delta_html(*delta_pair)
                        elif not no_prior_shown:
                            delta_html = f'<span style="color:{MUTED}; font-size:.74rem;">No prior score to compare</span>'
                            no_prior_shown = True
                        else:
                            delta_html = f'<span style="color:{MUTED}; font-size:.85rem;">—</span>'
                        metric_card(label, value, delta_html, accent=ACCENT, sparkline=spark)

        # ── Row 2: trend over time — real history only (listener momentum) ──
        if top:
            artist = top["artist_name"]
            use_lastfm = top.get("audience_source") == "Last.fm (fallback)"
            pts_days = [60, 30, 15, 7, 0]
            pts_y = []
            for d in pts_days:
                if d == 0:
                    val = (top.get("lastfm_listeners") if use_lastfm
                           else _to_int(top.get("spotify_monthly_listeners")))
                elif use_lastfm:
                    val = history.lastfm_listeners_days_ago(artist, d)
                else:
                    val = history.listeners_days_ago(artist, d)
                pts_y.append(val)
            if any(v is not None for v in pts_y[:-1]):
                st.write("")
                with st.container(border=True):
                    st.markdown(f"##### Trend · {artist} listeners over time")
                    labels = [f"{d}d ago" if d else "Today" for d in pts_days]
                    st.plotly_chart(
                        line_chart(labels, {artist: (pts_y, ACCENT)}, y_title="Monthly listeners", area=True),
                        use_container_width=True,
                    )

        st.write("")
        st.markdown("##### Leaderboard")
        for rank, row in enumerate(sorted_rows, 1):
            demand  = row.get("overall_demand_score")
            outlook = row.get("demand_outlook", "N/A")
            conf    = row.get("demand_confidence", "N/A")
            accent  = tier_color(outlook)
            note    = row.get("demand_note", "")
            comp    = row.get("competing_events", "")
            traj = row.get("trajectory_score")
            traj_txt = f"{traj:+}/10" if isinstance(traj, (int, float)) else "?/10"

            status_html = (status(outlook, outlook_status(outlook)) + " &nbsp; "
                          + status("Confidence: " + str(conf), confidence_status(conf)))
            if comp:
                status_html += " &nbsp; " + status(comp, "warning")

            extra_html = ""
            if note:
                extra_html += (f'<div style="color:{MUTED}; font-size:.76rem; margin-top:.3rem; '
                               f'font-style:italic;">{note}</div>')
            extra_html += (f'<div style="color:{INK2}; font-size:.8rem; margin-top:.35rem;">'
                           f'{why_top(row)}</div>')

            # The six headline scores, plainly labelled, laid out as an even grid
            # rather than a run of divider-separated inline chips.
            scores_html = "".join([
                stat("Popularity", f"{row.get('popularity_score','?')}/100"),
                stat("Net Sentiment", f"{row.get('net_sentiment_score','?')}/100"),
                stat("Trajectory", traj_txt),
                stat("Audience Strength", f"{row.get('audience_strength_score','?')}/100"),
                stat("Demand Confidence", str(conf)),
            ])

            card_html = (
                f'<div class="lb-card" style="--accent:{accent};">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.8rem;">'
                f'<div>'
                f'<div style="font-size:.98rem; font-weight:700; color:{INK}; display:flex; align-items:center; gap:.55rem;">'
                f'<span style="display:inline-flex; align-items:center; justify-content:center; '
                f'width:24px; height:24px; border-radius:50%; flex:none; '
                f'background:{_rgba(accent,0.18)}; color:{INK}; font-size:.74rem; font-weight:700;">'
                f'{rank}</span>{row["artist_name"]}</div>'
                f'<div style="color:{INK2}; font-size:.82rem; margin-top:.15rem;">'
                f'{row.get("concert_loc_display","N/A")} &middot; {row.get("concert_date","")} '
                f'&middot; {row.get("days_until_show_actual","?")} days away</div>'
                f'<div style="margin-top:.5rem;">{status_html}</div>'
                f'{extra_html}'
                f'</div>'
                f'<div style="text-align:right;">'
                f'<div style="font-size:1.7rem; font-weight:800; color:{INK};">{demand}/10</div>'
                f'<div style="font-size:.68rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.05em;">'
                f'overall demand</div>'
                f'</div>'
                f'</div>'
                f'<div class="stat-grid" style="margin-top:.8rem;">{scores_html}</div>'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)

        # ── Row 3: demand profile — clustered bars, one per artist per
        # category, each artist in its own fixed color everywhere. ────────
        st.write("")
        with st.container(border=True):
            st.markdown("##### Demand profile — side by side")
            st.caption("One bar per artist per category — colors match the legend above and are "
                       "the same for that artist everywhere on this dashboard. Overall demand is "
                       "shown ×10 so it sits on the same 0-100 scale as the others.")
            dims = ["Popularity", "Net Sentiment", "Audience Strength", "Overall Demand (×10)"]
            series = {}
            for r in filtered:
                y = [r.get("popularity_score"), r.get("net_sentiment_score"),
                     r.get("audience_strength_score"),
                     (r.get("overall_demand_score") * 10) if r.get("overall_demand_score") is not None else None]
                series[r["artist_name"]] = (y, None)
            st.plotly_chart(grouped_bar_chart(dims, series, y_title="Score (0-100)", y_max=100),
                            use_container_width=True)

        # ── Row 4: detailed table with drill-down ──────────────────────────
        st.write("")
        st.markdown("##### Detail table")
        table_rows = [{
            "Artist": r["artist_name"], "Venue": r.get("concert_loc_display", "N/A"),
            "Date": r.get("concert_date", ""), "Overall Demand": r.get("overall_demand_score"),
            "Outlook": r.get("demand_outlook", "N/A"), "Popularity": r.get("popularity_score"),
            "Net Sentiment": r.get("net_sentiment_score"), "Trajectory": r.get("trajectory_score"),
            "Audience Strength": r.get("audience_strength_score"),
            "Confidence": r.get("demand_confidence", "N/A"),
        } for r in sorted_rows]
        st.dataframe(
            pd.DataFrame(table_rows),
            use_container_width=True, hide_index=True,
            column_config={
                "Overall Demand": st.column_config.NumberColumn(format="%.1f /10"),
                "Popularity": st.column_config.NumberColumn(format="%.1f /100"),
                "Net Sentiment": st.column_config.NumberColumn(format="%.1f /100"),
                "Trajectory": st.column_config.NumberColumn(format="%+.1f /10"),
                "Audience Strength": st.column_config.NumberColumn(format="%.1f /100"),
            },
        )

        raw = json.dumps(results, default=str, indent=2)
        st.download_button("Download full slate (JSON)", raw, file_name="demand_slate.json",
                            mime="application/json")

    # ── SCORE BREAKDOWN ──────────────────────────────────────────────────────
    elif section.endswith("Score Breakdown"):
        with st.container(border=True):
            st.markdown("##### What's driving each show's demand score")
            st.caption("One bar per artist per category, each artist in its own fixed color — "
                       "same colors as everywhere else on this dashboard.")
            dims = ["Social/Audience", "Album Release", "Marketing/Press", "Genre & Legacy", "Controversy"]
            series = {}
            for r in filtered:
                y = [r.get("_bd_social_media"), r.get("_bd_album_release"), r.get("_bd_marketing"),
                     r.get("_bd_genre_legacy"), r.get("_bd_controversy")]
                series[r["artist_name"]] = (y, None)
            st.plotly_chart(grouped_bar_chart(dims, series, y_title="Points (0-10)", y_max=10),
                            use_container_width=True)

        st.write("")
        row = pick_artist("Zoom in on")
        st.caption(f"Base demand for {row['artist_name']} (average of the five drivers above): "
                   f"{row.get('_bd_base_demand', '?')}")

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown(f"##### Score adjustments · {row['artist_name']}")
                adj_pairs = [
                    ("Trajectory", row.get("trajectory_adjustment", 0)),
                    ("Sentiment", row.get("sentiment_adjustment", 0)),
                    ("Economic", row.get("economic_adjustment", 0)),
                    ("Weather", row.get("weather_adjustment", 0)),
                    ("Competition", row.get("competition_adjustment", 0)),
                    ("Tourism", row.get("tourism_adjustment", 0)),
                ]
                st.plotly_chart(contribution_bars(adj_pairs, height=260), use_container_width=True)
        with c2:
            with st.container(border=True):
                st.markdown("##### Press sentiment mix")
                pos, neg, neu = (row.get("positive_pct", 0), row.get("negative_pct", 0),
                                 row.get("neutral_pct", 0))
                st.plotly_chart(
                    donut_chart(["Positive", "Negative", "Neutral"], [pos, neg, neu],
                               [GOOD, CRITICAL, NEUTRAL], center_value=f"{pos:g}%", center_caption="positive"),
                    use_container_width=True,
                )
                st.caption(f"Controversy score: {row.get('controversy_score','?')}/10 · "
                           f"Sample: {row.get('nlp_article_count','?')} articles "
                           f"({row.get('sentiment_data_quality','?')}) · "
                           f"NLP confidence: {row.get('nlp_confidence','?')}")

    # ── SENTIMENT ────────────────────────────────────────────────────────────
    elif section.endswith("Sentiment"):
        row = pick_artist("Show sentiment for")
        st.markdown(f"##### What the press is saying about {row['artist_name']}")
        all_articles = row.get("_sentiment_articles", [])

        def _article_age_days(art):
            try:
                return (date.today() - date.fromisoformat(art.get("published_date", ""))).days
            except (ValueError, TypeError):
                return None   # unparsable/blank date — only ever shown under "All"

        window = st.segmented_control(
            "Window", ["Past 7 days", "Past 30 days", "All"], default="Past 7 days",
            key="sentiment_window",
        ) or "Past 7 days"
        if window == "Past 7 days":
            articles = [a for a in all_articles if (_article_age_days(a) or 999) <= 7]
        elif window == "Past 30 days":
            articles = [a for a in all_articles if (_article_age_days(a) or 999) <= 30]
        else:
            articles = all_articles
        st.caption(f"Showing {len(articles)} of {len(all_articles)} articles · "
                   f"press pace on record: {row.get('press_7d','?')} in the last 7 days, "
                   f"{row.get('press_30d','?')} in the last 30.")

        if not all_articles:
            st.info("No news articles were found for this artist.")
        elif not articles:
            st.info(f"No articles fall in the {window.lower()} window — try widening it above.")
        else:
            for art in articles:
                label = str(art.get("sentiment_label", "not analyzed"))
                accent = {"positive": GOOD, "negative": CRITICAL}.get(label.lower(), MUTED)
                controversy = art.get("controversy_flag")
                score = art.get("sentiment_score")
                score_txt = f"{score:+.2f}" if isinstance(score, (int, float)) else "n/a"

                tags_html = tag(label.title(), accent)
                if score is not None:
                    tags_html += " " + tag("sentiment " + score_txt, MUTED)
                if controversy:
                    tags_html += " " + tag("CONTROVERSY", CRITICAL)

                card_html = (
                    f'<div class="news-card" style="--accent:{accent};">'
                    f'<div style="font-weight:700; color:{INK}; font-size:.95rem;">'
                    f'{art.get("news_headline", "(no headline)")}</div>'
                    f'<div style="color:{MUTED}; font-size:.78rem; margin-top:.2rem;">'
                    f'{art.get("source", "")} &middot; {art.get("published_date", "")}</div>'
                    f'<div style="color:{INK2}; font-size:.85rem; margin-top:.45rem;">'
                    f'{art.get("article_summary", "")}</div>'
                    f'<div style="margin-top:.5rem;">{tags_html}</div>'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)
                link = art.get("news_link")
                if link:
                    st.markdown(f"[Read the full article ↗]({link})")

    # ── SOCIAL & STREAMING ───────────────────────────────────────────────────
    elif section.endswith("Social & Streaming"):
        row = pick_artist("Show socials for")
        cols = st.columns(4)
        with cols[0]:
            metric_card("Spotify Listeners", row.get("spotify_monthly_listeners", "N/A"),
                        f"Rank #{row.get('spotify_listener_rank','N/A')} · "
                        f"daily {row.get('spotify_daily_change','N/A')}", accent=ACCENT)
        with cols[1]:
            metric_card("Instagram", row.get("instagram_followers", "N/A"), "", accent=ACCENT)
        with cols[2]:
            metric_card("YouTube", row.get("youtube_subscribers", "N/A"), "", accent=ACCENT)
        with cols[3]:
            metric_card("TikTok", row.get("tiktok_followers", "N/A"), "", accent=ACCENT)

        st.write("")
        history = get_history()
        artist = row["artist_name"]
        use_lastfm = row.get("audience_source") == "Last.fm (fallback)"
        pts_days = [60, 30, 15, 7, 0]
        pts_y = []
        for d in pts_days:
            if d == 0:
                val = (row.get("lastfm_listeners") if use_lastfm
                       else _to_int(row.get("spotify_monthly_listeners")))
            elif use_lastfm:
                val = history.lastfm_listeners_days_ago(artist, d)
            else:
                val = history.listeners_days_ago(artist, d)
            pts_y.append(val)
        if any(v is not None for v in pts_y[:-1]):
            with st.container(border=True):
                st.markdown(f"##### Listener momentum · {artist}")
                st.caption(f"{'Last.fm' if use_lastfm else 'Spotify'} listeners over time")
                labels = [f"{d}d ago" if d else "Today" for d in pts_days]
                st.plotly_chart(
                    line_chart(labels, {artist: (pts_y, ACCENT)}, y_title="Monthly listeners",
                              height=280, area=True),
                    use_container_width=True,
                )
        else:
            st.caption("Not enough saved history yet to chart momentum — run this artist again "
                       "on a later day to build a trend.")

        st.write("")
        st.markdown(
            status("Social data: " + str(row.get("social_data_status", "N/A")), "neutral")
            + " &nbsp; "
            + status(str(row.get("press_30d", 0)) + " articles / 30d", "neutral")
            + " &nbsp; "
            + status("Viral: " + str(row.get("viral_flag", "No")),
                    "good" if row.get("viral_flag") == "Yes" else "neutral"),
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown("###### Search-interest evidence")
        st.caption("These two Popularity inputs come from Google Trends — the same terms "
                   "the scraper reads are linked below, so you can check the live reading yourself.")
        def _link(url, text):
            return f'<a href="{url}" target="_blank" style="color:{ACCENT};">{text}</a>'

        ev1, ev2 = st.columns(2)
        with ev1:
            si_url = trends_explore_url([artist], "now 7-d")
            link_txt = "View on Google Trends" if row.get("search_interest_level") is not None else "Check manually"
            sub = f"{row.get('search_interest_status','')} &middot; {_link(si_url, link_txt)}"
            metric_card("General search interest",
                        f"{row['search_interest_level']}/100" if row.get("search_interest_level") is not None else "N/A",
                        sub)
        with ev2:
            ti_url = trends_explore_url(
                [f"{artist} tickets", f"{artist} tour", f"{artist} concert", f"{artist} presale"],
                "today 12-m",
            )
            if row.get("ticket_demand_intent") is not None:
                sub = (f"vs. own {row.get('ticket_demand_annual_peak','?')} annual peak &middot; "
                       f"{_link(ti_url, 'View on Google Trends')}")
                val = f"{row['ticket_demand_intent']:.0f}th percentile"
            else:
                sub = f"{row.get('ticket_demand_status','')} &middot; {_link(ti_url, 'Check manually')}"
                val = "N/A"
            metric_card("Ticket-buying intent", val, sub)

    # ── WEATHER & ECONOMY ────────────────────────────────────────────────────
    elif section.endswith("Weather & Economy"):
        row = pick_artist("Show conditions for")
        left, right = st.columns(2)
        with left:
            st.markdown("**Concert-day weather**")
            metric_card("Condition", row.get("weather_condition", "N/A"),
                        f"High {row.get('weather_temp_high_f','N/A')}°F · "
                        f"{row.get('weather_precip_pct','N/A')}% chance of rain")
            wx_url = weather_check_url(row.get("concert_loc_display", row.get("venue", "")),
                                       row.get("concert_date", ""))
            st.markdown(f"Source type: {row.get('weather_data_type','N/A')} · "
                       f"[Check this forecast ↗]({wx_url})")
        with right:
            st.markdown("**Local economy**")
            metric_card("Unemployment", f"{row.get('unemployment_pct','N/A')}%",
                        str(row.get("unemployment_level", "N/A")))
            st.caption(f"Consumer confidence: {row.get('consumer_confidence','N/A')} · "
                       f"Per capita income: {row.get('per_capita_income','N/A')} · "
                       f"Median household income: {row.get('median_hhi','N/A')}")

        st.write("")
        st.markdown("**Travel & tourism**")
        metric_card("Tourism & Access Index", f"{row.get('tourism_access_index','N/A')}/100",
                    f"{row.get('tourism_lodging_hotels','N/A')} nearby hotels · "
                    f"{row.get('tourism_data_status','N/A')}")

    # ── HOW SCORES ARE BUILT ─────────────────────────────────────────────────
    elif section.endswith("How Scores Are Built"):
        row = pick_artist("Show the math for")
        st.markdown(f"##### How {row['artist_name']}'s scores were calculated")
        st.caption("Each score, laid out the way a model would document it: the inputs it read, "
                   "the calculation it ran, and the result — with a reconciliation check at the end.")

        def _grid(pairs):
            return '<div class="stat-grid">' + "".join(stat(l, v) for l, v in pairs) + "</div>"

        for i, (title, cols) in enumerate(row.get("_internal_calc", [])):
            friendly = title.split("—")[0].strip()
            friendly = friendly.split(".", 1)[1].strip().title() if friendly[:1].isdigit() else friendly.title()

            inputs = [(l, v) for l, v, ck, fmt in cols if ck in ("blue", "slate")]

            # Leaf components that literally sum to the reported score — a bar
            # chart is the right form here (real magnitude-by-category), unlike
            # the cross-artist comparisons elsewhere on the dashboard.
            leaf_labels = {l for l, v, ck, fmt in cols
                          if ck == "purple" and fmt == "pts" and "Check" not in l and "Raw Sum" not in l}
            components = [(l.replace(" Points", ""), v) for l, v, ck, fmt in cols if l in leaf_labels]

            # Everything else purple stays in the plain calculation grid — the
            # leaf rows are dropped here so they aren't shown twice.
            calc  = [(l, v) for l, v, ck, fmt in cols if ck == "purple" and l not in leaf_labels]
            final = [(l, v) for l, v, ck, fmt in cols if ck == "green"]
            match = next(((l, v) for l, v, ck, fmt in cols if ck == "orange"), None)

            final_bits = " · ".join(str(v) for _, v in final)
            with st.expander(f"{friendly}    {final_bits}", expanded=(i == 0)):
                if inputs:
                    st.markdown("**Inputs**")
                    st.markdown(_grid(inputs), unsafe_allow_html=True)
                    st.write("")

                if calc:
                    st.markdown("**Calculation**")
                    st.markdown(_grid(calc), unsafe_allow_html=True)
                    st.write("")

                if len(components) >= 2:
                    st.markdown("**Contribution to the score**")
                    st.plotly_chart(contribution_bars(components), use_container_width=True)
                    st.write("")

                if final:
                    st.markdown("**Result**")
                    result_pairs = [(l, f'<span style="color:{SUCCESS_INK};">{v}</span>') for l, v in final]
                    st.markdown(_grid(result_pairs), unsafe_allow_html=True)

                if match:
                    m_label, m_val = match
                    ok = str(m_val).strip().lower() == "yes"
                    st.caption(("Reconciles — " if ok else "Does not reconcile — ")
                              + f"{m_label.lower()}: {m_val}")

    # ── DATA SOURCES ─────────────────────────────────────────────────────────
    elif section.endswith("Data Sources"):
        st.markdown("##### Data Sources")
        st.caption("Where every figure on this dashboard is read from, and what "
                   "ran the AI calls behind it.")

        # ── Per-artist provenance — did we get a REAL reading, a fallback
        # estimate, or nothing at all, for each artist and each data domain?
        def _short_status(text, key):
            if key == "good":
                for tag in ("Forecast", "Historical", "Complete", "Live"):
                    if tag.lower() in (text or "").lower():
                        return tag
                return "Live"
            if key == "warning":
                if "climate average" in (text or "").lower():
                    return "Climate avg"
                return "Fallback"
            return "Unavailable"

        st.markdown("###### Data provenance by artist")
        st.caption("Green = a live/actual reading. Amber = a real fallback estimate — e.g. a "
                   "climate-average weather read when the concert date is outside forecast range, "
                   "or a partial social-follower count. Gray = nothing was found at all, so a "
                   "neutral default was used instead.")

        prov_cols = [
            ("Audience", "audience_source"), ("Social", "social_data_status"),
            ("Search Interest", "search_interest_status"), ("Ticket Intent", "ticket_demand_status"),
            ("Weather", "weather_data_type"), ("Tourism", "tourism_data_status"),
        ]
        th_style = (f'text-align:left; padding:.5rem .7rem; color:{MUTED}; font-size:.7rem; '
                   f'text-transform:uppercase; letter-spacing:.04em; font-weight:700; '
                   f'border-bottom:1px solid {GRID};')
        td_style = f'padding:.55rem .7rem; border-bottom:1px solid {GRID}; font-size:.82rem;'

        header = f'<th style="{th_style}">Artist</th>' + "".join(
            f'<th style="{th_style}">{label}</th>' for label, _ in prov_cols)
        body = ""
        for r in filtered:
            cells = ""
            for _, field in prov_cols:
                raw = r.get(field, "N/A")
                key = provenance_status(raw)
                cells += f'<td style="{td_style}">{status(_short_status(raw, key), key)}</td>'
            body += (f'<tr><td style="{td_style} font-weight:700; color:{INK};">'
                    f'{r["artist_name"]}</td>{cells}</tr>')
        st.markdown(
            f'<div style="overflow-x:auto;"><table style="width:100%; border-collapse:collapse;">'
            f'<thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>',
            unsafe_allow_html=True,
        )
        st.write("")

        all_calls = [c for r in filtered for c in r.get("_llm_calls", [])]
        if all_calls:
            total_cost = sum(c.get("total_cost_usd", 0) for c in all_calls)
            total_prompt = sum(c.get("prompt_tokens", 0) for c in all_calls)
            total_completion = sum(c.get("completion_tokens", 0) for c in all_calls)
            total_tokens = sum(c.get("total_tokens", 0) for c in all_calls)

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                metric_card("AI calls made", len(all_calls), accent=ACCENT)
            with c2:
                metric_card("Tokens used", fmt_k(total_tokens),
                            f"{fmt_k(total_prompt)} prompt · {fmt_k(total_completion)} completion",
                            accent=ACCENT)
            with c3:
                metric_card("Total AI cost", f"${total_cost:.4f}", accent=ACCENT)
            with c4:
                metric_card("Avg. cost / call", f"${(total_cost/len(all_calls)):.5f}", accent=ACCENT)

            st.write("")
            by_purpose = {}
            for c in all_calls:
                p = c.get("call_purpose", "LLM Call")
                agg = by_purpose.setdefault(p, {"prompt": 0, "completion": 0})
                agg["prompt"] += c.get("prompt_tokens", 0)
                agg["completion"] += c.get("completion_tokens", 0)

            with st.container(border=True):
                st.markdown("##### Tokens by call type")
                purposes = list(by_purpose.keys())
                prompt_vals = [by_purpose[p]["prompt"] for p in purposes]
                completion_vals = [by_purpose[p]["completion"] for p in purposes]

                fig = go.Figure()
                fig.add_trace(go.Bar(
                    y=purposes, x=prompt_vals, name="Prompt", orientation="h",
                    marker=dict(color=ACCENT, cornerradius=3), legendrank=1,
                    text=[fmt_k(v) for v in prompt_vals],
                    textposition="inside", insidetextfont=dict(color="white", size=11, family=_CHART_FONT),
                    hovertemplate="Prompt: %{x:,}<extra></extra>",
                ))
                fig.add_trace(go.Bar(
                    y=purposes, x=completion_vals, name="Completion", orientation="h",
                    marker=dict(color=GRAY_SCALE[0], cornerradius=3), legendrank=2,
                    text=[fmt_k(v) for v in completion_vals],
                    textposition="inside", insidetextfont=dict(color="white", size=11, family=_CHART_FONT),
                    hovertemplate="Completion: %{x:,}<extra></extra>",
                ))
                fig.update_layout(
                    barmode="stack", height=max(160, 46 * len(purposes) + 70), bargap=0.45,
                    plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
                    margin=dict(l=4, r=16, t=36, b=4), font=dict(size=11.5, family=_CHART_FONT, color=INK2),
                    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                                traceorder="normal", font=dict(color=INK2, size=11.5),
                                bgcolor="rgba(0,0,0,0)"),
                    xaxis=dict(title=dict(text="Tokens", font=dict(color=MUTED, size=11)),
                                gridcolor=GRID, griddash="dot", color=MUTED, tickfont=dict(size=11),
                                tickformat="~s"),
                    yaxis=dict(showgrid=False, color=INK, tickfont=dict(size=12)),
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption(
                    f"Model: {GROQ_MODEL} — billed at USD {GROQ_PRICE_INPUT:.2f} per "
                    f"million input tokens, USD {GROQ_PRICE_OUTPUT:.2f} per million output tokens."
                )
        else:
            st.caption("No AI calls were needed for this run (Groq unavailable, or nothing needed it).")

        st.write("")
        st.markdown("###### Where every number comes from")
        st.caption("Each source type has its own color — Web scraper, API, LLM, NLP, and Internal "
                   "calculation are never the same color, so you can scan by type at a glance.")
        cols = st.columns(3)
        for i, (output, src_type, tool, what) in enumerate(_DATA_SOURCES):
            with cols[i % 3]:
                type_color = SRC_TYPE_COLORS.get(src_type, NEUTRAL)
                card_html = (
                    f'<div class="src-card">{tag(src_type, type_color)}'
                    f'<div style="font-weight:700; color:{INK}; margin-top:.5rem; font-size:.92rem;">{tool}</div>'
                    f'<div style="color:{MUTED}; font-size:.76rem; margin-top:.15rem;">{output}</div>'
                    f'<div style="color:{INK2}; font-size:.82rem; margin-top:.45rem;">{what}</div></div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

"""main.py — Concert Ticket Demand Analyzer.

This is the main program you run. You give it artists and concerts, and it hands
back a colorful Excel report guessing how much demand each show will have. It gets
the facts, works out the scores, remembers today's numbers so it can spot trends
later, tracks what the AI costs, and opens the report for you at the end.

A couple of words you'll see: a "CSV" is a simple spreadsheet saved as plain text,
and the "AI" (Groq) is a service that reads text for us and charges by how much
text it handles.

HOW TO RUN IT
-------------
    python main.py                          # asks you questions interactively
    python main.py --input my_artists.csv   # reads a list from a CSV file instead
    python main.py --input my_artists.csv --output results.xlsx --verbose
"""

# These lines borrow ready-made tools so we don't have to build them ourselves.
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import truststore; truststore.inject_into_ssl()   # helps secure internet connections work smoothly
import pandas as pd                               # the tool for handling tables of data

# Bring in the helpers from our own three companion files (data, scores, weather/economy).
from data    import (get_artist_data, calculate_sentiment_score,
                     parse_count, fmt_count, GROQ_API_KEY, GROQ_MODEL,
                     GROQ_PRICE_INPUT, GROQ_PRICE_OUTPUT,
                     # make_groq_client builds an AI client that auto-rotates across
                     # any pooled Groq keys; GROQ_API_KEYS is the list it draws from.
                     make_groq_client, GROQ_API_KEYS)
from metrics import (compute_metrics, competition_adjustment,
                     same_genre_family, set_competition)
from context import get_weather_and_economic_context

# If the AI toolkit isn't installed, keep going without the AI features instead of crashing.
try:
    from groq import Groq
    _GROQ_OK = True
except ImportError:
    Groq     = None
    _GROQ_OK = False

# ==============================================================================
# ARTIST HISTORY  (daily snapshot store)
# ==============================================================================
# The program's memory. Each run jots down today's key numbers so a later run can
# compare then and now and see whether an artist is rising or fading.

# Where the memory file lives: right next to this program.
_HISTORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artist_history.json")


@dataclass
class Snapshot:
    """Holds one day's key numbers for a single artist. We keep these so we can
    line up many days later and see which way an artist is trending."""
    day: str
    monthly_listeners: int
    press_30d: int
    press_7d: int
    trajectory_score: float
    peak_listeners: int = 0
    # Last.fm listener count, saved so small/mid artists (who have no Spotify
    # figure) still build up a day-over-day trend for their momentum score.
    lastfm_listeners: int = 0


class HistoryStore:
    """The filing cabinet for the daily numbers. It reads the memory file, adds
    today's figures, and saves it again, giving the program a memory across runs so
    it can answer things like how many listeners an artist had a month ago."""

    def __init__(self, path: str = _HISTORY_FILE):
        # Sets up the filing cabinet and loads whatever was saved last time.
        self._path = path
        self._data: dict = {}
        self._load()

    def _load(self) -> None:
        # Reads the saved history when the program starts. If the file is missing or
        # damaged, we just start with a blank memory instead of crashing.
        if os.path.exists(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception:
                self._data = {}

    def save(self) -> None:
        # Writes the memory back to the file. If saving fails, we carry on quietly.
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2)
        except Exception:
            pass

    def record(self, artist: str, snapshot: Snapshot) -> None:
        # Files today's numbers under the artist's name. Names are treated the same
        # whatever the capitalisation, re-running on the same day just updates that
        # day, and we keep only the last 400 days so the file never grows forever.
        key = artist.strip().lower()
        if key not in self._data:
            self._data[key] = []
        entry = asdict(snapshot)
        for i, s in enumerate(self._data[key]):
            if s.get("day") == snapshot.day:
                self._data[key][i] = entry
                return
        self._data[key].append(entry)
        self._data[key] = sorted(self._data[key], key=lambda s: s["day"])[-400:]

    def _snapshots(self, artist: str) -> list:
        # Hands back all the saved days for one artist.
        return self._data.get(artist.strip().lower(), [])

    def listeners_days_ago(self, artist: str, days: int) -> Optional[int]:
        # Looks up roughly how many monthly listeners an artist had a given number
        # of days ago. We use this to measure how fast they are growing.
        snaps  = self._snapshots(artist)
        target = (date.today() - timedelta(days=days)).isoformat()
        best   = None
        for s in sorted(snaps, key=lambda x: x["day"]):
            if s["day"] <= target:
                best = s
        return best["monthly_listeners"] if best is not None else None

    def lastfm_listeners_days_ago(self, artist: str, days: int) -> Optional[int]:
        # Same idea as listeners_days_ago, but for the Last.fm listener count — used
        # to measure momentum for small/mid artists who have no Spotify figure. We
        # only consider snapshots that actually recorded a Last.fm number (older
        # snapshots, taken before we saved it, are skipped).
        snaps  = self._snapshots(artist)
        target = (date.today() - timedelta(days=days)).isoformat()
        best   = None
        for s in sorted(snaps, key=lambda x: x["day"]):
            if s["day"] <= target and s.get("lastfm_listeners"):
                best = s
        return best["lastfm_listeners"] if best is not None else None


# On/off flag confirming the memory feature is ready to use.
_HISTORY_OK = True


# ==============================================================================
# HELPERS
# ==============================================================================
# Small everyday tools used all over the file, each doing one tiny job.

def _parse_date(raw: str) -> date:
    # Turns a date someone typed into a real calendar date. People write dates in
    # many styles, so we try several common ones. We need this so typing feels easy.
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(raw.strip(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Cannot parse date: '{raw}'")


def _days_until(concert_date: date) -> int:
    # Works out how many days are left until the concert. A show that's close by
    # creates more urgency to buy tickets, so this matters to the scoring.
    return max(0, (concert_date - date.today()).days)


def _na(val) -> str:
    # Shows a blank or missing value as "N/A" so the report never has empty gaps.
    if val is None:
        return "N/A"
    s = str(val).strip()
    return s if s else "N/A"


def _fred_val(indicators: dict, key: str, numeric: bool = True):
    # Pulls one economic figure (like the unemployment rate) out of the public US
    # government data we looked up. We show this to give a feel for how much spare
    # money people in the concert's area have. Missing values come back as nothing.
    if not indicators:
        return None
    raw = indicators.get(key, {}).get("value")
    if raw is None or str(raw).strip() in ("", "."):
        return None
    if numeric:
        try:
            return round(float(raw), 2)
        except (ValueError, TypeError):
            return None
    return str(raw).strip()


def _fred_meta(indicators: dict, key: str, field: str):
    # Pulls a plain-English label that comes with an economic figure (for example
    # whether unemployment is "Low" or "High"), rather than the number itself.
    if not indicators:
        return None
    val = indicators.get(key, {}).get(field)
    return str(val).strip() if val is not None else None


def _build_sentiment_rows(artist: str, venue: str, concert_date: str,
                          artist_data: dict, nlp_result) -> list:
    # Makes one row per news story for the "Sentiment Details" tab, listing the
    # headline, a short summary, the link, and how positive or negative it was. We
    # show these so a reader can see the stories behind the overall mood score.
    from data import _CONTROVERSY_KEYWORDS as CONTROVERSY_KEYWORDS
    headlines      = artist_data.get("headlines",       [])
    links          = artist_data.get("news_links",      [])
    texts          = artist_data.get("news_texts",      [])
    pub_dates      = artist_data.get("published_dates", [])
    sources        = artist_data.get("news_sources",    [])
    per_article    = nlp_result.per_article if nlp_result else []
    # When NO article had music-relevant body text, calculate_sentiment_score falls
    # back to scoring the headlines themselves, so per_article lines up with the
    # headlines rather than the (all-empty) texts. Detect that so those rows show
    # their real mood scores instead of a misleading "not analyzed".
    headline_fallback = not any(t for t in texts)

    rows = []
    # We list every story so nothing looks hidden, even the ones we didn't score.
    art_idx = 0
    for i, headline in enumerate(headlines):
        text        = texts[i] if i < len(texts) else ""
        link        = links[i] if i < len(links) else ""
        pub_date    = pub_dates[i] if i < len(pub_dates) else ""
        source      = sources[i] if i < len(sources) else "Google News"
        nlp_text    = text

        if text:   # a music story, so it was scored for mood
            art = per_article[art_idx] if art_idx < len(per_article) else None
            art_idx += 1
        elif headline_fallback and headline.strip():
            # Headline-fallback mode: this row's score was computed from the headline.
            art = per_article[art_idx] if art_idx < len(per_article) else None
            art_idx += 1
            nlp_text = headline
        else:
            art = None

        kw_found = ""
        if art and art.controversy_flag:
            kw_found = ", ".join(
                kw for kw in CONTROVERSY_KEYWORDS if kw in nlp_text.lower()
            )

        rows.append({
            "artist_name":       artist,
            "venue":             venue,
            "concert_date":      concert_date,
            "article_number":    i + 1,
            "news_headline":     headline,
            "article_summary":   nlp_text[:250] if nlp_text else headline,
            "news_link":         link,
            "sentiment_label":   art.label          if art else "not analyzed",
            "sentiment_score":   art.combined_score if art else None,
            "vader_score":       art.vader_compound  if art else None,
            "textblob_score":    art.textblob_polarity if art else None,
            "controversy_flag":  art.controversy_flag if art else False,
            "controversy_keywords": kw_found,
            "published_date":    pub_date,
            "source":            source,
        })
    return rows


def _build_internal_calc(artist: str, scores: dict, artist_data: dict) -> list:
    # Builds the "Internal Calculations" tab data for ONE artist, laid out the way
    # a reader scans it: five numbered sections (one per reported score), each a
    # horizontal metric → value strip. Returns a list of (section_title, columns),
    # where every column is a (label, value, colour, numfmt) tuple placed left to
    # right. Colours follow the workbook legend: PURPLE for inputs & working-out,
    # GREEN for the final score/label outputs, ORANGE for the "Match" self-check.
    #
    # No score is recomputed here. Every reported number is read straight from the
    # `scores` dict metrics.py already produced. The only values derived locally are
    # (a) the individual platform norms — reproduced with the SAME log-normaliser and
    # ceilings the model uses, purely for display — and (b) the "Points Check"
    # columns, which re-add the parts to prove they reconcile to the reported score.
    from metrics import _log_norm     # the exact log-normaliser the scores are built on

    def _f(v):
        # Coerce to float for arithmetic; anything non-numeric → None.
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def _int(v):
        # Coerce to a whole number (accepts "7", 7, 7.0); non-numeric → None.
        f = _f(str(v).replace(",", "").strip() if isinstance(v, str) else v)
        return int(f) if f is not None else None

    def _signed(v):
        # Parse a possibly-comma/sign-formatted change figure (e.g. "-107,596").
        return _int(v)

    def _div(a, b):
        # Recover an intermediate norm from its points (pts = weight × norm × 100),
        # e.g. Social Norm = social_pts / 20. Returns None if the points are missing.
        fa = _f(a)
        return round(fa / b, 3) if fa is not None else None

    def _pnorm(count, ceiling):
        # Mirror metrics' per-platform rule for these display norms: a real count is
        # log-normalised; a missing one shows the neutral 0.5 "average" default the
        # score actually used — so this tab reconciles with the blended Social Norm
        # (derived from the score) instead of showing 0 for a platform we gap-filled.
        return round(_log_norm(count, ceiling), 3) if count and count > 0 else 0.5

    def _match(a, b, tol):
        # "Yes" when the independent re-sum lands on the reported score (within a
        # rounding tolerance); "No" flags a mismatch (e.g. a clamp kicked in).
        fa, fb = _f(a), _f(b)
        if fa is None or fb is None:
            return "No"
        return "Yes" if abs(fa - fb) <= tol else "No"

    P, G, O = "purple", "green", "orange"
    pb  = scores.get("popularity_breakdown", {}) or {}
    tb  = scores.get("trajectory_breakdown", {}) or {}
    ab  = scores.get("audience_breakdown", {}) or {}
    db  = scores.get("demand_score_breakdown", {}) or {}
    adj = scores.get("adjustments", {}) or {}

    # Raw counts straight from the collected data — the same values metrics.py fed
    # into its normaliser, so the per-platform norms below reproduce it exactly.
    ig = parse_count(artist_data.get("instagram_followers") or 0)
    yt = parse_count(artist_data.get("youtube_subscribers") or 0)
    tt = parse_count(artist_data.get("tiktok_followers") or 0)
    fb = parse_count(artist_data.get("facebook_likes") or 0)
    # Per-platform ceilings — MUST stay in sync with _score_popularity /
    # _score_audience_strength in metrics.py (they're defined inline there, so they
    # can't be imported). Display-only: no score depends on this copy.
    IG_CEIL, YT_CEIL, TT_CEIL, FB_CEIL = 650_000_000, 320_000_000, 200_000_000, 200_000_000

    sections = []

    # ── 1. POPULARITY — 100 · (0.35·listeners + 0.20·social + 0.10·press + 0.15·search + 0.20·ticket)
    li = pb.get("listeners_pts"); so = pb.get("social_pts"); pr = pb.get("press_pts")
    se = pb.get("search_interest_pts"); ti = pb.get("ticket_intent_pts")
    press_score = artist_data.get("press_score", 0)
    pop_final = scores.get("popularity_score")
    pop_check = round(sum(x for x in (li, so, pr, se, ti) if isinstance(x, (int, float))), 1)
    sections.append(("1. POPULARITY SCORE — Internal Calculation", [
        ("Artist Name",               artist,                                    P, "text"),
        ("Spotify Monthly Listeners", parse_count(artist_data.get("spotify_monthly_listeners") or 0), P, "int"),
        ("Listeners Norm",            _div(li, 35),                              P, "norm"),
        ("Listeners Points",          li,                                        P, "pts"),
        ("Instagram Followers",       ig,                                        P, "int"),
        ("Instagram Norm",            _pnorm(ig, IG_CEIL),                       P, "norm"),
        ("YouTube Subscribers",       yt,                                        P, "int"),
        ("YouTube Norm",              _pnorm(yt, YT_CEIL),                       P, "norm"),
        ("TikTok Followers",          tt,                                        P, "int"),
        ("TikTok Norm",               _pnorm(tt, TT_CEIL),                       P, "norm"),
        ("Facebook Likes",            fb,                                        P, "int"),
        ("Facebook Norm",             _pnorm(fb, FB_CEIL),                       P, "norm"),
        ("Social Norm (blended)",     _div(so, 20),                              P, "norm"),
        ("Social Points",             so,                                        P, "pts"),
        ("Press Score",               press_score,                              P, "int"),
        ("Press Norm",                _div(_f(press_score), 100) if _f(press_score) is not None else None, P, "norm"),
        ("Press Points",              pr,                                        P, "pts"),
        ("Search Interest Level",     scores.get("search_interest_level"),       P, "num1"),
        ("Search Norm",               _div(se, 15),                              P, "norm"),
        ("Search Points",             se,                                        P, "pts"),
        ("Ticket Demand Intent",      scores.get("ticket_demand_intent"),        P, "num1"),
        ("Ticket Norm",               _div(ti, 20),                              P, "norm"),
        ("Ticket Points",             ti,                                        P, "pts"),
        ("Popularity Score",          pop_final,                                 G, "pts"),
        ("Points Check",              pop_check,                                 P, "pts"),
        ("Match",                     _match(pop_check, pop_final, 0.3),         O, "text"),
    ]))

    # ── 2. TRAJECTORY — clamp(-10, 10, spotify + press + viral + trends)
    sc = tb.get("spotify_clue"); pc = tb.get("press_clue")
    vc = tb.get("viral_clue"); trc = tb.get("trends_clue")
    traj_final = scores.get("trajectory_score")
    traj_raw = round(sum(x for x in (sc, pc, vc, trc) if isinstance(x, (int, float))), 1)
    sections.append(("2. TRAJECTORY SCORE — Internal Calculation", [
        ("Artist Name",               artist,                                    P, "text"),
        ("Spotify Monthly Listeners", parse_count(artist_data.get("spotify_monthly_listeners") or 0), P, "int"),
        ("Spotify Daily Change",      _signed(artist_data.get("spotify_daily_change")), P, "int"),
        ("Pct Change",                tb.get("pct_change"),                      P, "num1"),
        ("Spotify Clue",              sc,                                        P, "pts"),
        ("Press 30d",                 artist_data.get("press_30d", 0),           P, "int"),
        ("Press 7d",                  artist_data.get("press_7d", 0),            P, "int"),
        ("Press Ratio",               tb.get("press_ratio"),                     P, "num1"),
        ("Press Clue",                pc,                                        P, "pts"),
        ("Viral Flag",                (1 if artist_data.get("viral_flag") else 0), P, "int"),
        ("Viral Clue",                vc,                                        P, "pts"),
        ("Trends Clue",               trc,                                       P, "pts"),
        ("Trajectory Score (Raw Sum)", traj_raw,                                 P, "pts"),
        ("Trajectory Score (Final)",  traj_final,                                G, "pts"),
        ("Trajectory Label",          scores.get("trajectory_label"),            G, "text"),
        ("Points Check",              traj_raw,                                  P, "pts"),
        ("Match",                     _match(traj_raw, traj_final, 0.06),        O, "text"),
    ]))

    # ── 3. AUDIENCE STRENGTH — 100 · (0.40·stickiness + 0.25·youtube + 0.20·tiktok + 0.15·breadth)
    sp = ab.get("staying_power"); yp = ab.get("youtube_pts")
    tp = ab.get("tiktok_pts"); bp = ab.get("breadth_pts")
    aud_final = scores.get("audience_strength_score")
    aud_check = round(sum(x for x in (sp, yp, tp, bp) if isinstance(x, (int, float))), 1)
    sections.append(("3. AUDIENCE STRENGTH SCORE — Internal Calculation", [
        ("Artist Name",           artist,                                        P, "text"),
        ("Spotify Listener Rank", _int(artist_data.get("spotify_listener_rank")), P, "int"),
        ("Stickiness Norm",       _div(sp, 40),                                  P, "norm"),
        ("Staying Power Points",  sp,                                            P, "pts"),
        ("YouTube Subscribers",   yt,                                            P, "int"),
        ("YouTube Norm",          _div(yp, 25),                                  P, "norm"),
        ("YouTube Points",        yp,                                            P, "pts"),
        ("TikTok Followers",      tt,                                            P, "int"),
        ("TikTok Norm",           _div(tp, 20),                                  P, "norm"),
        ("TikTok Points",         tp,                                            P, "pts"),
        ("Active Platforms",      ab.get("active_platforms"),                    P, "int"),
        ("Breadth Points",        bp,                                            P, "pts"),
        ("Audience Strength Score", aud_final,                                   G, "pts"),
        ("Points Check",          aud_check,                                     P, "pts"),
        ("Match",                 _match(aud_check, aud_final, 0.3),             O, "text"),
    ]))

    # ── 4. OVERALL DEMAND — clamp(1, 10, base + adjustments)
    base = adj.get("base_demand")
    tadj = adj.get("trajectory_adjustment"); sadj = adj.get("sentiment_adjustment")
    eadj = adj.get("economic_adjustment"); wadj = adj.get("weather_adjustment")
    cadj = adj.get("competition_adjustment"); ep = adj.get("evidence_penalty")
    turadj = adj.get("tourism_adjustment")
    dem_final = scores.get("overall_demand_score")
    dem_raw = round(sum(x for x in (base, tadj, sadj, eadj, wadj, cadj, turadj, ep)
                        if isinstance(x, (int, float))), 1)
    sections.append(("4. OVERALL DEMAND SCORE — Internal Calculation", [
        ("Artist Name",                  artist,                                 P, "text"),
        ("D Social (audience band)",     db.get("social_media"),                 P, "int"),
        ("D Album (freshness band)",     db.get("album_release"),                P, "int"),
        ("D Marketing (press band)",     db.get("marketing"),                    P, "int"),
        ("D Genre (career x genre)",     db.get("genre_legacy"),                 P, "int"),
        ("D Controversy (scandal band)", db.get("controversy_demand"),           P, "int"),
        ("Base Demand",                  base,                                   P, "num1"),
        ("Trajectory Adjustment",        tadj,                                   P, "num1"),
        ("Sentiment Adjustment",         sadj,                                   P, "num1"),
        ("Economic Adjustment",          eadj,                                   P, "num1"),
        ("Weather Adjustment",           wadj,                                   P, "num1"),
        ("Competition Adjustment",       cadj,                                   P, "num1"),
        ("Tourism Adjustment",           turadj,                                 P, "num1"),
        ("Evidence Penalty",             ep,                                     P, "num1"),
        ("Overall Demand (Raw Sum)",     dem_raw,                                P, "num1"),
        ("Overall Demand Score",         dem_final,                              G, "num1"),
        ("Demand Outlook",               scores.get("demand_outlook"),           G, "text"),
        ("Points Check",                 dem_raw,                                P, "num1"),
        ("Match",                        _match(dem_raw, dem_final, 0.06),       O, "text"),
    ]))

    # ── 5. DEMAND CONFIDENCE — weighted data-completeness score (0-10), banded,
    #      then capped at Medium unless BOTH a real audience figure and live ticket
    #      intent are present. "Expected" is re-derived here from the reported score
    #      and cap flag using the SAME bands as _score_demand_confidence, so Match
    #      proves the label reconciles with the maths.
    conf   = scores.get("demand_confidence")
    sig    = scores.get("demand_confidence_signals")        # e.g. "6.5/10 (65%)"
    cscore = _f(scores.get("demand_confidence_score"))      # numeric out of 10
    capped = bool(scores.get("_confidence_capped"))
    expected = None
    if cscore is not None:
        raw = "High" if cscore >= 7.0 else "Medium" if cscore >= 4.5 else "Low"
        expected = "Medium" if (capped and raw == "High") else raw
    sections.append(("5. DEMAND CONFIDENCE — Internal Calculation", [
        ("Artist Name",        artist,                                          P, "text"),
        ("Signals (weighted)", sig,                                             P, "text"),
        ("Confidence Score",   cscore,                                          P, "num1"),
        ("Capped at Medium",   ("Yes" if capped else "No"),                     P, "text"),
        ("Expected Level",     expected,                                        P, "text"),
        ("Demand Confidence",  conf,                                            G, "text"),
        ("Match",              ("Yes" if expected is not None and expected == conf else "No"), O, "text"),
    ]))

    # Recolour so every header maps to EXACTLY one legend meaning:
    #   SLATE = row label / identifier (the artist name)
    #   BLUE  = raw data read straight from a source (streaming, social, press &
    #           search counts, the viral fact) — NOT the derived clues built on them
    #   (everything else keeps the colour set above: PURPLE for the intermediate
    #    working-out — norms, points, ratios, bands, adjustments, sums, checks —
    #    GREEN for the final reported score/label outputs, and ORANGE for the Match
    #    self-check, which is a data-quality note.)
    _IDENT = {"Artist Name"}
    _RAW = {"Spotify Monthly Listeners", "Spotify Daily Change", "Spotify Listener Rank",
            "Instagram Followers", "YouTube Subscribers", "TikTok Followers",
            "Facebook Likes", "Press 30d", "Press 7d", "Viral Flag",
            "Search Interest Level", "Ticket Demand Intent"}

    def _legend_colour(lbl, clr):
        # Override a column's working-out colour for the two header kinds that carry
        # their own legend meaning: the artist name is an identifier (slate), and raw
        # source readings are data (blue). Everything else keeps its passed-in colour.
        if lbl in _IDENT: return "slate"
        if lbl in _RAW:   return "blue"
        return clr

    sections = [(title, [(lbl, val, _legend_colour(lbl, clr), fmt)
                         for (lbl, val, clr, fmt) in cols])
                for (title, cols) in sections]

    return sections


# What produces each piece of data in the pipeline — the "Data Sources" tab.
# Static because the same tools run for every artist; it answers "what is the
# LLM / NLP / the APIs / the web scrapers actually doing?"
_DATA_SOURCES = [
    # (output / field, source type, specific tool, what it does)
    ("Spotify monthly listeners, rank, daily change, peak", "Web scraper", "Kworb.net",
     "Scrapes the public Spotify listeners/artists charts."),
    ("Past listener counts (15/30/60 days ago)", "Web scraper", "Wayback Machine",
     "Pulls old Kworb snapshots so momentum can be measured over time."),
    ("Social followers — Instagram / TikTok / Facebook", "Web scraper", "SocialBlade + direct site scrape",
     "Scrapes follower counts; falls back to the LLM only if scraping fails."),
    ("YouTube subscribers", "API", "mixerno.space live-counter",
     "Real-time subscriber count (the source behind live-count sites); "
     "resolves the artist's channel by name. Falls back to the LLM if unreachable."),
    ("News headlines & article text", "Web scraper", "Google News RSS",
     "Scrapes recent coverage; the raw material for sentiment and press volume."),
    ("Album year — backup source", "Web scraper", "Wikipedia discography page",
     "Used when MusicBrainz has nothing."),
    ("Album year — primary source", "API / open database", "MusicBrainz",
     "Official structured discography — the most trusted album-year source."),
    ("Search interest & ticket-demand intent", "API", "Google Trends (via trendspy)",
     "Name-search curiosity and ticket-term buying intent."),
    ("Weather for the concert date", "API", "Open-Meteo / WeatherAPI",
     "Forecast, historical, or climate-average depending on the date."),
    ("Local economics — US (unemployment, income, CPI…)", "API", "FRED (Federal Reserve)",
     "Gauges local spending power near a US venue (metro → state → national)."),
    ("Local economics — Canada (unemployment, CPI)", "API", "Statistics Canada WDS + Bank of Canada Valet",
     "Canada's FRED equivalent: province-level unemployment and national CPI from "
     "Statistics Canada, with the Bank of Canada as a national CPI fallback. Chosen "
     "over Bank-of-Canada-only because StatCan has the regional depth the model needs."),
    ("Venue → map coordinates + country", "API", "Nominatim / OpenStreetMap",
     "Geocodes the venue (searching the US and Canada) so weather and economics can "
     "be looked up, and tells us which country's economic source to use."),
    ("Genre & career stage", "LLM (generative AI)", "Groq — llama-3.3-70b",
     "Classifies the artist from the model's own knowledge (a judgment, not data)."),
    ("Social handles / usernames", "LLM (generative AI)", "Groq — llama-3.3-70b",
     "Supplies the handles the scrapers then look up."),
    ("Follower counts — fallback only", "LLM (generative AI)", "Groq — llama-3.3-70b",
     "Rough estimates used only when the real scrape fails."),
    ("Album year — last resort", "LLM (generative AI)", "Groq — llama-3.3-70b",
     "Used only if both MusicBrainz and Wikipedia fail."),
    ("Headline mood (sentiment)", "NLP libraries", "VADER (nltk) + TextBlob",
     "Scores each headline −1..+1; blended 60% VADER / 40% TextBlob."),
    ("Controversy detection", "NLP / rule-based", "Scandal-keyword matching",
     "Flags headlines containing scandal words (not an AI judgment)."),
    ("All six scores (Popularity, Net Sentiment, Trajectory, Audience Strength, "
     "Overall Demand, Demand Confidence)", "Internal calculation", "metrics.py",
     "Deterministic maths computed from all of the inputs above."),
    ("Competition adjustment on Overall Demand", "Internal calculation", "main.py + metrics.py",
     "Small demand penalty when other shows IN THIS BATCH share the city and week "
     "(-0.10 each; -0.20 and a bigger cap for same-genre rivals). Capped -0.3/-0.5; "
     "counts only batch shows with a venue, not the true live market."),
    ("Tourism & Access index + adjustment on Overall Demand", "API + Internal calculation",
     "FRED + geocoding + Geoapify",
     "Blends state tourism-orientation (FRED Leisure & Hospitality share), regional "
     "access (major metros within ~160km), and lodging capacity (Geoapify hotel "
     "count) into a 0-100 index; nudges demand +/-0.25 for destination/isolated venues."),
]


# ==============================================================================
# HEADER LABELS  (snake_case column keys → friendly Title Case for display)
# ==============================================================================
# The tables are built with terse snake_case keys because every styling rule below
# keys off those exact names. But a reader shouldn't have to squint at
# "days_until_show_actual". So, as the very last step of writing each tab, we swap
# only the visible header text in row 1 for a proper-English label from this map —
# the data and all the colour/data-bar/number-format logic stay keyed to the
# original names underneath. Anything not listed falls back to a generic
# "underscores → spaces, Title Case, fix known acronyms" rule so a new column still
# reads cleanly.

_HEADER_LABELS = {
    # Identity & profile
    "artist_name": "Artist Name", "venue": "Venue", "concert_date": "Concert Date",
    "concert_loc_display": "Concert Location",
    "days_until_show_actual": "Days Until Show (Actual)",
    "days_until_show_scoring": "Days Until Show (Scoring)",
    "concert_date_status": "Concert Status",
    "career_stage": "Career Stage", "genre": "Genre",
    "recent_album_year": "Recent Album Year",
    # Headline scores
    "overall_demand_score": "Overall Demand Score", "demand_outlook": "Demand Outlook",
    "demand_confidence": "Demand Confidence",
    "demand_confidence_signals": "Demand Confidence Signals",
    "demand_note": "Demand Note",
    "popularity_score": "Popularity Score", "popularity_band": "Popularity Band",
    "net_sentiment_score": "Net Sentiment Score",
    "net_sentiment_category": "Net Sentiment Category",
    "sentiment_data_quality": "Sentiment Data Quality",
    "positive_pct": "Positive %", "negative_pct": "Negative %", "neutral_pct": "Neutral %",
    "controversy_score": "Controversy Score",
    "trajectory_score": "Trajectory Score", "trajectory_label": "Trajectory Label",
    "audience_strength_score": "Audience Strength Score",
    "nlp_confidence": "NLP Confidence", "nlp_article_count": "NLP Article Count",
    # Spotify / audience
    "spotify_monthly_listeners": "Spotify Monthly Listeners",
    "spotify_daily_change": "Spotify Daily Change",
    "spotify_listener_rank": "Spotify Listener Rank",
    "spotify_peak_listeners": "Spotify Peak Listeners",
    "spotify_total_streams_B": "Spotify Total Streams (Billions)",
    "audience_source": "Audience Source", "lastfm_listeners": "Last.fm Listeners",
    # Social
    "instagram_followers": "Instagram Followers",
    "youtube_subscribers": "YouTube Subscribers",
    "tiktok_followers": "TikTok Followers", "facebook_likes": "Facebook Likes",
    "instagram_followers_raw": "Instagram Followers (Raw)",
    "youtube_subscribers_raw": "YouTube Subscribers (Raw)",
    "tiktok_followers_raw": "TikTok Followers (Raw)",
    "facebook_likes_raw": "Facebook Likes (Raw)",
    "social_data_status": "Social Data Status",
    # Press
    "press_30d": "Press (30 Days)", "press_7d": "Press (7 Days)",
    "viral_flag": "Viral Flag",
    # Google Trends
    "search_interest_level": "Search Interest Level",
    "search_interest_status": "Search Interest Status",
    "ticket_demand_intent": "Ticket Demand Intent",
    "ticket_demand_change_pct": "Ticket Demand Change %",
    "ticket_demand_raw_level": "Ticket Demand Raw Level",
    "ticket_demand_annual_peak": "Ticket Demand Annual Peak",
    "ticket_demand_status": "Ticket Demand Status",
    # Weather
    "weather_condition": "Weather Condition",
    "weather_temp_high_f": "Weather High Temp (°F)",
    "weather_precip_pct": "Weather Precip %",
    "weather_data_type": "Weather Data Type",
    # Economy
    "unemployment_pct": "Unemployment %", "unemployment_level": "Unemployment Level",
    "consumer_confidence": "Consumer Confidence",
    "per_capita_income": "Per Capita Income",
    "median_hhi": "Median Household Income",
    # Adjustments
    "trajectory_adjustment": "Trajectory Adjustment",
    "sentiment_adjustment": "Sentiment Adjustment",
    "economic_adjustment": "Economic Adjustment",
    "weather_adjustment": "Weather Adjustment",
    "competition_adjustment": "Competition Adjustment",
    "competing_events": "Competing Events (in batch)",
    "tourism_adjustment": "Tourism Adjustment",
    "tourism_access_index": "Tourism & Access Index",
    "tourism_orientation_pct": "Tourism Orientation (state L&H %)",
    "tourism_access_norm": "Regional Access (0-1)",
    "tourism_lodging_hotels": "Lodging (nearby hotels)",
    "tourism_data_status": "Tourism Data Status",
    # Score Breakdown component columns (already de-underscored to pop_*/…_score)
    "pop_listeners_pts": "Popularity: Listeners Pts",
    "pop_social_pts": "Popularity: Social Pts",
    "pop_press_pts": "Popularity: Press Pts",
    "pop_search_interest_pts": "Popularity: Search Interest Pts",
    "pop_ticket_intent_pts": "Popularity: Ticket Intent Pts",
    "social_media_score": "Social Media Score",
    "album_release_score": "Album Release Score",
    "marketing_score": "Marketing Score",
    "genre_legacy_score": "Genre / Legacy Score",
    "controversy_score_component": "Controversy Score (Component)",
    "base_demand": "Base Demand",
    # Sentiment Details
    "article_number": "Article #", "news_headline": "News Headline",
    "article_summary": "Article Summary", "news_link": "News Link",
    "sentiment_label": "Sentiment Label", "sentiment_score": "Sentiment Score",
    "vader_score": "VADER Score", "textblob_score": "TextBlob Score",
    "controversy_flag": "Controversy Flag",
    "controversy_keywords": "Controversy Keywords",
    "published_date": "Published Date", "source": "Source",
    # LLM Usage
    "call_purpose": "Call Purpose", "model": "Model",
    "prompt_tokens": "Prompt Tokens", "completion_tokens": "Completion Tokens",
    "total_tokens": "Total Tokens",
    "input_cost_usd": "Input Cost (USD)", "output_cost_usd": "Output Cost (USD)",
    "total_cost_usd": "Total Cost (USD)",
    # Data Sources
    "output": "Output", "source_type": "Source Type",
    "specific_tool": "Specific Tool", "what_it_does": "What It Does",
}

# Word-level fixups for the generic fallback: Title Case mangles these, so restore
# the correct capitalisation / symbol after the naive .capitalize() pass.
_HEADER_ACRONYMS = {
    "Llm": "LLM", "Nlp": "NLP", "Usd": "USD", "Cpi": "CPI", "Hhi": "HHI",
    "Vader": "VADER", "Textblob": "TextBlob", "Youtube": "YouTube",
    "Tiktok": "TikTok", "Rss": "RSS", "Id": "ID", "Url": "URL",
    "Api": "API", "Pct": "%", "Lastfm": "Last.fm",
}


def _prettify_header(name: str) -> str:
    # Turn a snake_case column key into a friendly, properly-capitalised label for
    # display. Known columns come straight from the map above; anything unlisted
    # falls back to a generic rule so a brand-new column still reads cleanly.
    if name in _HEADER_LABELS:
        return _HEADER_LABELS[name]
    words = str(name).replace("_", " ").split()
    return " ".join(_HEADER_ACRONYMS.get(w.capitalize(), w.capitalize()) for w in words)


# ==============================================================================
# LLM TOKEN TRACKING
# ==============================================================================
# Keeps a receipt for every question we ask the AI, so at the end we can show how
# much it cost.

def _classify_prompt(messages: list) -> str:
    # Guesses what each AI request was for by its wording, so the cost report is
    # easy to read (for example "Artist Data" versus "News Article Links").
    text = " ".join(str(m.get("content", "")) for m in (messages or [])).lower()
    if "instagram_followers" in text and "career_stage" in text:
        return "Artist Data"
    if "news relevance filter" in text or "return only the url" in text:
        return "News Article Links"
    return "LLM Call"


class TrackedClient:
    """A middleman that sits between our program and the AI service. It passes every
    request straight through, but quietly notes how much was used and what it cost.
    We use it so we can measure AI cost without changing the rest of the program."""

    # These two small inner helpers just copy the shape of the real AI toolkit so
    # the middleman can slot in without anything else needing to change.
    class _Completions:
        def __init__(self, parent):
            # Keep a link back to the TrackedClient so create() can route through it.
            self._p = parent

        def create(self, **kwargs):
            # Stands in for groq.chat.completions.create — routes the call through
            # the parent so it gets counted, then returns the real response.
            return self._p._tracked_create(**kwargs)

    # Mirrors groq's `client.chat.completions` shape so callers reach the tracked
    # create() through the same `.chat.completions.create(...)` path as the real SDK.
    class _Chat:
        def __init__(self, parent):
            # Build the tracked completions object under the expected `.completions`.
            self.completions = TrackedClient._Completions(parent)

    def __init__(self, groq_client):
        # Sets up the middleman with an empty list of receipts.
        self._groq  = groq_client
        self._calls = []
        self.chat   = self._Chat(self)

    def _tracked_create(self, **kwargs):
        # Makes the real AI call, then notes how much text went in and came back and
        # works out the cost. The AI charges by the amount of text it handles.
        resp  = self._groq.chat.completions.create(**kwargs)
        usage = getattr(resp, "usage", None)
        if usage:
            pt = getattr(usage, "prompt_tokens",     0) or 0
            ct = getattr(usage, "completion_tokens", 0) or 0
            self._calls.append({
                "call_purpose":      _classify_prompt(kwargs.get("messages", [])),
                "model":             kwargs.get("model", GROQ_MODEL),
                "prompt_tokens":     pt,
                "completion_tokens": ct,
                "total_tokens":      pt + ct,
                "input_cost_usd":    round(pt  / 1_000_000 * GROQ_PRICE_INPUT,  6),
                "output_cost_usd":   round(ct  / 1_000_000 * GROQ_PRICE_OUTPUT, 6),
                "total_cost_usd":    round((pt / 1_000_000 * GROQ_PRICE_INPUT)
                                         + (ct / 1_000_000 * GROQ_PRICE_OUTPUT), 6),
            })
        return resp


# ==============================================================================
# PER-ARTIST ANALYSIS
# ==============================================================================
# The heart of the program. It runs once per artist and pulls together every piece
# for that one artist and concert.

def analyze_artist(
    artist:       str,
    venue:        str,
    concert_date: date,
    client,
    history,
    verbose: bool = False,
    youtube_handle: str = None,
) -> dict:
    # Does the full analysis for one artist at one concert: gets the data, reads the
    # mood of the news, looks up the city's weather and economy, works out the
    # scores, saves today's numbers, prints a summary, and bundles it all into one
    # row for the report. This is the worker that runs once for each artist.
    print(f"\n[{artist}]  {concert_date.isoformat()}  @  {venue or 'N/A'}")
    days_until = _days_until(concert_date)

    # Put our cost-tracking middleman in front of the AI so every request is counted.
    tracker = TrackedClient(client) if client else None
    client  = tracker

    # Step 1: gather everything about the artist (streaming, social media, news).
    artist_data = get_artist_data(artist, venue, concert_date, client, verbose=verbose,
                                  youtube_handle=youtube_handle)

    # Step 2: read the mood of the news coverage (how positive or negative it is).
    news_proxy = {
        "headlines": artist_data.get("headlines",  []),
        "texts":     artist_data.get("news_texts", []),
    }
    nlp_result = calculate_sentiment_score(news_proxy, client=client,
                                            artist=artist, verbose=verbose)

    # Step 3: look up the concert city's weather and local economy.
    context       = get_weather_and_economic_context(venue, concert_date, verbose=verbose)
    location_info = context["location_info"]
    weather       = context["weather"]
    indicators    = context["indicators"]
    tourism       = context.get("tourism")

    # Step 4: turn all the raw data into the final scores, including overall demand.
    scores = compute_metrics(
        artist_data     = artist_data,
        nlp_result      = nlp_result,
        weather         = weather,
        indicators      = indicators,
        tourism         = tourism,
        history         = history,
        artist_name     = artist,
        verbose         = verbose,
    )

    # Step 5: save today's numbers so future runs can measure momentum.
    listeners_raw = parse_count(artist_data.get("spotify_monthly_listeners", "0"))
    if _HISTORY_OK and history is not None and Snapshot is not None:
        try:
            history.record(artist, Snapshot(
                day               = date.today().isoformat(),
                monthly_listeners = listeners_raw,
                press_30d         = artist_data.get("press_30d", 0),
                press_7d          = artist_data.get("press_7d",  0),
                trajectory_score  = scores["trajectory_score"],
                peak_listeners    = parse_count(artist_data.get("spotify_peak_listeners", "0")),
                lastfm_listeners  = int(artist_data.get("lastfm_listeners") or 0),
            ))
            history.save()
        except Exception:
            pass

    # A tidy, readable name for the concert location for the report.
    concert_loc_display = (
        location_info.get("display_name", venue or "") if location_info
        else (venue.split(",")[0].strip() if venue else "N/A")
    )

    # Rounded venue coordinates (~11 km grid) used only to group shows into the same
    # city for the market-competition check in main(); None when we have no venue or
    # geocoding failed, in which case this show simply doesn't compete with anything.
    _comp_coords = None
    if location_info and location_info.get("lat") is not None and location_info.get("lon") is not None:
        try:
            _comp_coords = (round(float(location_info["lat"]), 1),
                            round(float(location_info["lon"]), 1))
        except (TypeError, ValueError):
            _comp_coords = None

    # Step 6: print a readable summary of this artist to the screen.
    D = "-" * 60
    # Prefer the Spotify figure; if Kworb had none, show the Last.fm fallback count
    # (clearly labelled) instead of a bare "N/A", so the screen matches the report.
    _aud_src = artist_data.get("audience_source", "Spotify (Kworb)")
    if _aud_src == "Last.fm (fallback)" and artist_data.get("lastfm_listeners"):
        listeners_disp = f"{int(artist_data['lastfm_listeners']):,} (Last.fm)"
    else:
        listeners_disp = _na(artist_data.get("spotify_monthly_listeners"))
    daily_disp     = _na(artist_data.get("spotify_daily_change"))
    rank_disp      = _na(artist_data.get("spotify_listener_rank"))

    def _fmt_social(v):
        # Tidies a follower count for display, e.g. turns 1200000 into "1.2M".
        if v is None: return "N/A"
        try: return fmt_count(int(v))
        except: return str(v)

    ig  = _fmt_social(artist_data.get("instagram_followers"))
    yt  = _fmt_social(artist_data.get("youtube_subscribers"))
    tt  = _fmt_social(artist_data.get("tiktok_followers"))

    demand_s  = scores.get("overall_demand_score", "?")
    outlook   = scores.get("demand_outlook", "?")
    conf_lvl  = scores.get("demand_confidence", "?")   # how much solid data backs the score
    pop_s     = scores.get("popularity_score", "?")
    pop_band  = scores.get("popularity_band", "")
    sent_s    = scores.get("net_sentiment_score", "?")
    sent_cat  = scores.get("net_sentiment_category", "")
    traj_s    = scores.get("trajectory_score", "?")
    traj_l    = scores.get("trajectory_label", "?")
    aud_s     = scores.get("audience_strength_score", "?")
    controv   = nlp_result.controversy_score
    conf      = nlp_result.confidence
    career_stage = artist_data.get("career_stage", "?")

    weather_disp = "N/A"
    if weather and not weather.get("skip") and not weather.get("error"):
        _wdt = weather.get("weather_data_type", "")
        hist_tag = (
            "  [ACTUAL]"      if weather.get("historical")          else
            "  [CLIMATE AVG]" if _wdt == "Climate Average"          else
            "  [FORECAST]"
        )
        weather_disp = (f"{weather.get('condition','?')}  "
                        f"{weather.get('temp_high_f','?')}°F high  "
                        f"{weather.get('precip_probability_pct','?')}% precip"
                        f"{hist_tag}")
    elif weather and (weather.get("skip") or weather.get("error")):
        weather_disp = weather.get("note") or weather.get("error") or "unavailable"

    econ_disp = "N/A"
    if indicators:
        u = indicators.get("unemployment", {})
        econ_disp = f"Unemployment {u.get('value','?')}% [{u.get('level','?')}]"

    print(f"\n{D}")
    print(f"  RESULTS  —  {artist}")
    print(f"  {concert_date.strftime('%B %d, %Y')}  |  {concert_loc_display}  "
          f"({days_until} days away)")
    print(D)
    print(f"  Career Stage   : {career_stage}  |  Genre: {artist_data.get('genre','N/A')}  "
          f"|  Album Year: {_na(artist_data.get('recent_album_year'))}")
    print()
    print(f"  Spotify Listeners : {listeners_disp}  (daily: {daily_disp}  rank: #{rank_disp})")
    print(f"  Instagram         : {ig}")
    print(f"  YouTube           : {yt}")
    print(f"  TikTok            : {tt}")
    print(f"  Press (30d / 7d)  : {artist_data.get('press_30d',0)} / {artist_data.get('press_7d',0)}"
          f"  viral={'YES' if artist_data.get('viral_flag') else 'no'}")
    print()
    print(f"  Sentiment         : {sent_s}/100  [{sent_cat}]  "
          f"confidence={conf}  controversy={controv}/10")
    print(f"  Pos / Neg / Neu   : {nlp_result.positive_pct}% / "
          f"{nlp_result.negative_pct}% / {nlp_result.neutral_pct}%")
    print()
    print(f"  Popularity        : {pop_s}/100  [{pop_band}]")
    # Show how the popularity score was built up, so the number isn't a black box.
    # Each figure is the points that ingredient contributed (out of its weight),
    # and where we have live Google Trends data we tack the raw reading on in
    # brackets: search interest 0-100, and ticket intent as a percentile telling
    # us where this week sits in the artist's own year (100th = at their peak).
    _pbd = scores.get("popularity_breakdown", {}) or {}
    if _pbd:
        # None when Trends had no data — we check for it below so we print the raw
        # reading only when it's real, rather than show a made-up number.
        _si = scores.get("search_interest_level")
        _ti = scores.get("ticket_demand_intent")
        print(f"     listeners {_pbd.get('listeners_pts',0)}  social {_pbd.get('social_pts',0)}  "
              f"press {_pbd.get('press_pts',0)}  "
              f"search {_pbd.get('search_interest_pts',0)}"
              f"{'' if _si is None else f' (interest {_si})'}  "
              f"ticket-intent {_pbd.get('ticket_intent_pts',0)}"
              f"{'' if _ti is None else f' ({_ti:.0f}th pct-in-year)'}")
    print(f"  Trajectory        : {traj_s:+}/10  [{traj_l}]")
    print(f"  Audience Strength : {aud_s}/100")
    print()
    print(f"  Weather           : {weather_disp}")
    print(f"  Economics         : {econ_disp}")
    print()
    print(f"  *** OVERALL DEMAND : {demand_s}/10  —  {outlook}  (confidence: {conf_lvl}) ***")
    if (concert_date - date.today()).days < 0:
        print("  [NOTE] Past concert — demand score is a retroactive estimate")
        print("         based on current artist metrics, not metrics at show time.")
    print(D)

    # ===========================================================================
    # Assemble output row
    # ===========================================================================
    # Pack everything into one bundle. Each entry below becomes one column in the
    # report, grouped by theme so it's easy to find things.
    row = {
        # Identification
        "artist_name":             artist,
        "venue":                   _na(venue),
        "concert_date":            concert_date.isoformat(),
        "concert_loc_display":     concert_loc_display,
        "days_until_show_actual":  (concert_date - date.today()).days,
        "days_until_show_scoring": days_until,
        "concert_date_status":     ("Past" if (concert_date - date.today()).days < 0
                                    else "Today" if (concert_date - date.today()).days == 0
                                    else "Upcoming"),

        # Artist profile
        "career_stage":            career_stage,
        "genre":                   _na(artist_data.get("genre")),
        "recent_album_year":       _na(artist_data.get("recent_album_year")),

        # Spotify. These figures only exist for artists on Kworb's public chart;
        # for anyone else they'll be missing and the normalization pass later shows
        # them as a quiet "—". The audience_source column says whether Spotify was
        # the source at all, so a blank here reads as "not on the chart", not broken.
        "spotify_monthly_listeners": _na(artist_data.get("spotify_monthly_listeners")),
        "spotify_daily_change":      _na(artist_data.get("spotify_daily_change")),
        "spotify_listener_rank":     _na(artist_data.get("spotify_listener_rank")),
        "spotify_peak_listeners":    _na(artist_data.get("spotify_peak_listeners")),
        "spotify_total_streams_B":   _na(artist_data.get("spotify_total_streams_B")),
        # Where the audience-size figure came from, and the Last.fm listener count
        # when it was the fallback — so a non-Spotify number is never mistaken for
        # a Spotify one, and a "Not found" is visible rather than a silent zero.
        "audience_source":           artist_data.get("audience_source", "Spotify (Kworb)"),
        "lastfm_listeners":          artist_data.get("lastfm_listeners"),

        # Social media — a tidy display version plus the plain number
        "instagram_followers":     _fmt_social(artist_data.get("instagram_followers")),
        "youtube_subscribers":     _fmt_social(artist_data.get("youtube_subscribers")),
        "tiktok_followers":        _fmt_social(artist_data.get("tiktok_followers")),
        "facebook_likes":          _fmt_social(artist_data.get("facebook_likes")),
        "instagram_followers_raw": artist_data.get("instagram_followers") or None,
        "youtube_subscribers_raw": artist_data.get("youtube_subscribers")  or None,
        "tiktok_followers_raw":    artist_data.get("tiktok_followers")     or None,
        "facebook_likes_raw":      artist_data.get("facebook_likes")       or None,
        # Whether those follower counts are complete or include neutral "average"
        # placeholders for platforms we couldn't find — so a gap-filled score is
        # never mistaken for one backed by real data (see metrics.compute_metrics).
        "social_data_status":      scores.get("social_data_status"),

        # Press
        "press_30d":               artist_data.get("press_30d", 0),
        "press_7d":                artist_data.get("press_7d",  0),
        "viral_flag":              "Yes" if artist_data.get("viral_flag") else "No",

        # Scores
        "popularity_score":        scores.get("popularity_score"),
        "popularity_band":         scores.get("popularity_band"),
        # The pieces that make up the popularity score, each in points out of its
        # weight (Spotify listeners, social reach, press, general search interest,
        # ticket/concert demand intent). The leading "_" marks these as breakdown
        # detail — the same convention the demand-score pieces use below — so the
        # report can group them on a "why this score" tab rather than up front.
        "_pop_listeners_pts":      scores.get("popularity_breakdown", {}).get("listeners_pts"),
        "_pop_social_pts":         scores.get("popularity_breakdown", {}).get("social_pts"),
        "_pop_press_pts":          scores.get("popularity_breakdown", {}).get("press_pts"),
        "_pop_search_interest_pts": scores.get("popularity_breakdown", {}).get("search_interest_pts"),
        "_pop_ticket_intent_pts":  scores.get("popularity_breakdown", {}).get("ticket_intent_pts"),
        # The raw readings the two Trends factors were built from (blank when
        # Google Trends gave us nothing). search_interest_level is a 0-100 "how
        # much are people looking them up this week" figure.
        "search_interest_level":   scores.get("search_interest_level"),
        # ticket_demand_intent = 0-100 percentile of current ticket-search interest
        # within the artist's own trailing year (100 = at their yearly peak). The
        # change %, current raw level, and yearly peak come along so the percentile
        # can be read in context rather than as a bare number.
        "ticket_demand_intent":     scores.get("ticket_demand_intent"),
        "ticket_demand_change_pct": scores.get("ticket_demand_change_pct"),
        "ticket_demand_raw_level":  scores.get("ticket_demand_raw_level"),
        "ticket_demand_annual_peak": scores.get("ticket_demand_annual_peak"),
        # Whether the two Trends factors used real live Google data or fell back
        # to a neutral placeholder — so a defaulted 7.5/10 is never mistaken for
        # a genuine reading in the saved report.
        "search_interest_status":   scores.get("search_interest_status"),
        "ticket_demand_status":     scores.get("ticket_demand_status"),
        "net_sentiment_score":     scores.get("net_sentiment_score"),
        "net_sentiment_category":  scores.get("net_sentiment_category"),
        "controversy_score":       nlp_result.controversy_score,
        "trajectory_score":        scores.get("trajectory_score"),
        "trajectory_label":        scores.get("trajectory_label"),
        "audience_strength_score": scores.get("audience_strength_score"),
        "overall_demand_score":    scores.get("overall_demand_score"),
        "demand_outlook":          scores.get("demand_outlook"),
        # How much solid data backed the score: "High" means plenty, "Low" means we
        # had to guess more. "signals" is simply how many data points we had.
        "demand_confidence":         scores.get("demand_confidence"),
        "demand_confidence_signals": scores.get("demand_confidence_signals"),
        "demand_note":             ("Retroactive estimate — based on current artist metrics"
                                    if (concert_date - date.today()).days < 0 else ""),

        # Sentiment detail
        "positive_pct":            nlp_result.positive_pct,
        "negative_pct":            nlp_result.negative_pct,
        "neutral_pct":             nlp_result.neutral_pct,
        "nlp_confidence":          nlp_result.confidence,
        "nlp_article_count":       nlp_result.article_count,
        "sentiment_data_quality":  ("No relevant articles" if nlp_result.article_count == 0
                                    else "Low sample size" if nlp_result.article_count < 5
                                    else "Usable"),


        # Weather
        "weather_condition":       (weather.get("condition")          if weather and not weather.get("skip") else "N/A"),
        "weather_temp_high_f":     (weather.get("temp_high_f")        if weather and not weather.get("skip") else "N/A"),
        "weather_precip_pct":      (weather.get("precip_probability_pct") if weather and not weather.get("skip") else "N/A"),
        "weather_data_type":       (weather.get("weather_data_type")  if weather and not weather.get("skip") else "N/A"),

        # Local economy figures for the concert's area
        "unemployment_pct":    _fred_val(indicators, "unemployment",        numeric=True),
        "unemployment_level":  _fred_meta(indicators, "unemployment",       "level"),
        "consumer_confidence": _fred_val(indicators, "consumer_confidence", numeric=True),
        "per_capita_income":   _fred_val(indicators, "income",              numeric=False),
        "median_hhi":          _fred_val(indicators, "median_hhi",          numeric=False),

        # Small nudges up or down on the demand score for momentum, news mood, the
        # local economy, and the concert-day weather.
        "trajectory_adjustment":   scores.get("adjustments", {}).get("trajectory_adjustment", 0),
        "sentiment_adjustment":    scores.get("adjustments", {}).get("sentiment_adjustment",  0),
        "economic_adjustment":     scores.get("adjustments", {}).get("economic_adjustment", 0),
        "weather_adjustment":      scores.get("adjustments", {}).get("weather_adjustment",  0),

        # Market competition — finalised in main() once every show's city and genre
        # are known. `competition_adjustment` starts at the scored 0.0 and is patched
        # for contested shows; `competing_events` is a plain count of same-city rivals
        # in this batch. The hidden "_comp_*"/"_scores"/"_artist_data" scratch fields
        # feed that pass and are removed before the report is built.
        "competition_adjustment":  scores.get("adjustments", {}).get("competition_adjustment", 0.0),
        "competing_events":        "",

        # Travel & tourism — corrects the local-economics view for venues that draw
        # travellers: the demand nudge, the 0-100 blended index, and the three facet
        # readings behind it (state tourism-orientation %, regional-access norm, and
        # nearby hotel count), plus a status flag noting any neutral gap-fills.
        "tourism_adjustment":      scores.get("adjustments", {}).get("tourism_adjustment", 0.0),
        "tourism_access_index":    scores.get("tourism_access_index"),
        "tourism_orientation_pct": scores.get("tourism_orientation_share_pct"),
        "tourism_access_norm":     scores.get("tourism_access_norm"),
        "tourism_lodging_hotels":  scores.get("tourism_lodging_hotels"),
        "tourism_data_status":     scores.get("tourism_data_status"),
        "_scores":                 scores,
        "_artist_data":            artist_data,
        "_comp_coords":            _comp_coords,
        "_comp_genre":             artist_data.get("genre"),
        "_comp_date":              concert_date,

        # The pieces that make up the demand score (used for the Score Breakdown tab)
        "_bd_social_media":        scores.get("demand_score_breakdown", {}).get("social_media",       None),
        "_bd_album_release":       scores.get("demand_score_breakdown", {}).get("album_release",      None),
        "_bd_marketing":           scores.get("demand_score_breakdown", {}).get("marketing",          None),
        "_bd_genre_legacy":        scores.get("demand_score_breakdown", {}).get("genre_legacy",       None),
        "_bd_controversy":         scores.get("demand_score_breakdown", {}).get("controversy_demand", None),
        "_bd_base_demand":         scores.get("adjustments", {}).get("base_demand",         None),

        # The news stories behind the mood score (used for the Sentiment Details tab)
        "_sentiment_articles": _build_sentiment_rows(
            artist, venue, concert_date.isoformat(), artist_data, nlp_result
        ),

        # Section-by-section metric → value data (used for the Internal Calculations tab)
        "_internal_calc": _build_internal_calc(artist, scores, artist_data),

        # The AI cost receipts for this artist (used for the LLM Usage tab)
        "_llm_calls": tracker._calls if tracker else [],
    }

    return row


# ==============================================================================
# INTERACTIVE INPUT FALLBACK
# ==============================================================================
# If you don't give the program a CSV file, this asks you the questions instead.

def _prompt_interactive() -> "pd.DataFrame":
    # Asks you on screen for the artists, dates, and venues. This lets the tool be
    # used with no file at all, just run it and answer the questions.
    SEP = "-" * 50
    print()
    print("=" * 50)
    print("  Concert Ticket Demand Analyzer")
    print("=" * 50)

    # Step 1: collect all the artist names at once.
    print("\nEnter one or more artist names separated by commas.")
    print('  Example:  Taylor Swift, Drake, Billie Eilish\n')
    while True:
        raw = input("Artist name(s) : ").strip()
        if not raw:
            print("  Please enter at least one artist name.")
            continue
        artists = [a.strip() for a in raw.split(",") if a.strip()]
        if artists:
            break
        print("  Could not parse any names — try again.")

    print(f"\n  {len(artists)} artist(s) added: {', '.join(artists)}")

    # Step 2: for each artist, ask for the concert date and venue.
    records = []
    for i, artist in enumerate(artists, 1):
        print(f"\n{SEP}")
        print(f"  [{i}/{len(artists)}]  {artist}")
        print(SEP)

        # Ask for the concert date (blank means today).
        while True:
            date_raw = input("  Concert date  (YYYY-MM-DD, leave blank for today) : ").strip()
            if not date_raw:
                concert_date = date.today().isoformat()
                print(f"  Using today: {concert_date}")
                break
            try:
                concert_date = _parse_date(date_raw).isoformat()
                break
            except ValueError:
                print(f"  Could not parse '{date_raw}'. Try YYYY-MM-DD (e.g. 2026-10-15).")

        # Venue / location
        venue = input("  Venue / city  (e.g. Austin TX, leave blank to skip)  : ").strip()
        if not venue:
            print("  No venue — weather and economic context will be skipped.")

        records.append({
            "artist_name":  artist,
            "venue":        venue,
            "concert_date": concert_date,
        })

    # Show a recap of what was entered before the work begins.
    print(f"\n{'=' * 50}")
    print("  Confirmed — starting analysis:")
    print(f"{'=' * 50}")
    for r in records:
        print(f"  {r['artist_name']:<28}  {r['concert_date']}  |  {r['venue'] or 'No venue'}")
    print()

    return pd.DataFrame(records)


# ==============================================================================
# MAIN
# ==============================================================================
# The conductor. This is what runs when you start the program.

def main():
    # Runs the whole thing start to finish: reads your options, loads the artist
    # list (from a file or by asking), sets up the AI and the memory, analyses each
    # artist (one bad artist won't stop the rest), tidies the numbers, writes the
    # colorful multi-tab Excel report, opens it, and prints recaps.
    # Force UTF-8 on our console streams so the summaries' Unicode (the "→" in the
    # competition line, em dashes, "°F", "·") never crash on a Windows code page —
    # notably when output is redirected to a file, which flips Python to cp1252.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass   # not a reconfigurable stream — nothing to do

    parser = argparse.ArgumentParser(description="Concert Ticket Demand Analyzer")
    parser.add_argument("--input",   default=None,                  help="Input CSV file (optional)")
    parser.add_argument("--output",  default="demand_results.xlsx", help="Output Excel file")
    parser.add_argument("--verbose", action="store_true",           help="Print detailed module output")
    args = parser.parse_args()

    # Load the artist list from the CSV file if given, otherwise ask on screen. We
    # also check the file is usable and fall back to asking if anything is off.
    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"[ERROR] Input file not found: {input_path}")
            sys.exit(1)
        try:
            df_in = pd.read_csv(input_path)
        except Exception as e:
            print(f"[ERROR] Could not read CSV: {e}")
            sys.exit(1)
        required_cols = {"artist_name"}
        if not required_cols.issubset(set(df_in.columns)):
            print(f"[ERROR] CSV must have at least 'artist_name'. Found: {list(df_in.columns)}")
            sys.exit(1)
        if df_in.empty:
            print(f"[WARN] {input_path} is empty — switching to interactive input")
            df_in = _prompt_interactive()
    else:
        df_in = _prompt_interactive()

    # Set up the AI connection and the memory. The AI is optional; without it we
    # simply run without the AI features.
    # Build the AI client via make_groq_client, which hands back a client that
    # automatically rotates across any pooled Groq keys as each one hits its
    # daily free-tier token limit. It returns None if the Groq SDK is missing or
    # no real key is set, in which case we run without AI.
    client = make_groq_client() if _GROQ_OK else None
    if client is not None:
        n_keys = len(GROQ_API_KEYS)
        owners = ", ".join(o for (_k, o) in GROQ_API_KEYS)
        # Say how many keys are pooled and whose, so it's clear up front how much
        # daily headroom we have and which accounts will be drawn on.
        print(f"Groq client ready  ({GROQ_MODEL})"
              + (f"  |  {n_keys} keys auto-rotating: {owners}" if n_keys > 1
                 else f"  |  1 key: {owners}"))
    else:
        print("[WARN] Groq unavailable — LLM features disabled")

    history = None
    if _HISTORY_OK and HistoryStore:
        history = HistoryStore()
        print("Artist history store loaded")

    # Analyse each artist in turn, collecting the finished rows.
    rows = []
    total = len(df_in)
    for idx, record in df_in.iterrows():
        artist       = str(record.get("artist_name", "")).strip()
        venue        = str(record.get("venue", "")).strip()
        date_raw     = str(record.get("concert_date", "")).strip()
        # Optional CSV column: a YouTube handle to pin the right channel for an
        # artist whose name is shared with a bigger channel (blank for most rows).
        yt_handle    = str(record.get("youtube_handle", "")).strip()
        if yt_handle.lower() == "nan":
            yt_handle = ""

        if not artist:
            print(f"[SKIP] Row {idx+1}: empty artist_name")
            continue

        try:
            concert_date = _parse_date(date_raw) if date_raw and date_raw.lower() != "nan" else date.today()
        except ValueError as e:
            print(f"[WARN] Row {idx+1} ({artist}): {e} — using today")
            concert_date = date.today()

        print(f"\n{'='*60}")
        print(f"  [{idx+1}/{total}]  Processing: {artist}")
        print(f"{'='*60}")

        # Safety net: if one artist fails, note an "ERROR" row and carry on, so one
        # bad artist never stops the whole batch.
        try:
            row = analyze_artist(
                artist       = artist,
                venue        = venue if venue and venue.lower() != "nan" else "",
                concert_date = concert_date,
                client       = client,
                history      = history,
                verbose      = args.verbose,
                youtube_handle = yt_handle or None,
            )
            rows.append(row)
        except Exception as e:
            print(f"  [ERROR] {artist}: {e}")
            rows.append({
                "artist_name": artist, "venue": venue,
                "concert_date": concert_date.isoformat(),
                "demand_outlook": "ERROR",
                "overall_demand_score": None,
            })

        time.sleep(1.0)   # brief pause so we don't overload the online services

    # Gather all the rows into one table, then build the Excel file.
    if not rows:
        print("\n[ERROR] No results to export.")
        sys.exit(1)

    # ── Market-competition adjustment ────────────────────────────────────────
    # Now that every artist has been analysed, we know each show's city and genre,
    # so we can spot concerts that compete for the same audience. For each show we
    # count the OTHER shows in this batch in the same city within ±3 days, split by
    # whether they share a genre family, and fold a small penalty into the demand
    # score (see metrics.competition_adjustment / set_competition). Two honest
    # limits — both surfaced in the "Competing Events" label — apply: we only see
    # shows in the loaded batch (not the true live market), and a show with no venue
    # can't be placed on the map, so it neither competes nor is competed against.
    COMPETITION_WINDOW_DAYS = 3
    placeable = [r for r in rows if r.get("_comp_coords") and r.get("_comp_date")]
    for r in placeable:
        diff_ct = sim_ct = 0
        for other in placeable:
            if other is r:
                continue
            if other["_comp_coords"] != r["_comp_coords"]:
                continue                                   # different city
            if abs((other["_comp_date"] - r["_comp_date"]).days) > COMPETITION_WINDOW_DAYS:
                continue                                   # outside the time window
            if same_genre_family(r["_comp_genre"], other["_comp_genre"]):
                sim_ct += 1                                # direct, same-audience rival
            else:
                diff_ct += 1                               # co-located, different crowd
        if diff_ct == 0 and sim_ct == 0:
            continue                                       # no rivals — leave as scored
        total_rivals = diff_ct + sim_ct
        r["competing_events"] = (f"{total_rivals} in batch"
                                 + (f" ({sim_ct} same-genre)" if sim_ct else ""))
        comp_adj = competition_adjustment(diff_ct, sim_ct)
        if comp_adj != 0.0:
            # Fold the nudge into the demand score (metrics owns the maths), then
            # refresh the derived row fields and rebuild this artist's Internal
            # Calculations section from the updated scores so the tab reconciles.
            set_competition(r["_scores"], comp_adj)
            r["overall_demand_score"]  = r["_scores"]["overall_demand_score"]
            r["demand_outlook"]        = r["_scores"]["demand_outlook"]
            r["competition_adjustment"] = comp_adj
            r["_internal_calc"] = _build_internal_calc(
                r["artist_name"], r["_scores"], r["_artist_data"])
            print(f"  [competition] {r['artist_name']}: {r['competing_events']}  "
                  f"→ demand {comp_adj:+.2f} (now {r['overall_demand_score']}/10)")

    # Remove the hidden competition scratch fields so they never reach the report.
    for r in rows:
        for _k in ("_scores", "_artist_data", "_comp_coords", "_comp_genre", "_comp_date"):
            r.pop(_k, None)

    # Put all the artists' rows into one table.
    df_out = pd.DataFrame(rows)

    # Round the numbers so they look clean in the report.
    # Scores and percentages: one decimal place.
    score_cols_1dp = [
        "overall_demand_score", "popularity_score", "net_sentiment_score",
        "controversy_score", "trajectory_score", "audience_strength_score",
        "positive_pct", "negative_pct", "neutral_pct", "tourism_access_index",
        "trajectory_adjustment", "sentiment_adjustment",
        "economic_adjustment", "weather_adjustment", "competition_adjustment",
        "_bd_base_demand", "_bd_social_media", "_bd_album_release",
        "_bd_marketing", "_bd_genre_legacy", "_bd_controversy",
    ]
    for col in score_cols_1dp:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(df_out[col], errors="coerce").round(1)

    # Final tidy-up: computers store decimals imperfectly, so 36.3 can come out as
    # 36.2999999. This rounds every decimal cleanly to scrub away that noise.
    for col in df_out.select_dtypes(include="float").columns:
        df_out[col] = df_out[col].map(
            lambda x: round(float(x), 4) if pd.notna(x) else x
        )

    # Declutter missing values: everywhere a value is absent we used a mix of
    # "N/A", "not charted", "not found", "None" and blanks, which — repeated across
    # a wide sheet and coloured as cautions — read as noisy and alarming. Collapse
    # them all to a single quiet em dash so a missing value just looks like "nothing
    # here" instead of shouting. (The audience_source column is left alone, because
    # its "Not found" is a real, useful statement about where the number came from.)
    MISSING = "—"
    _missing_tokens = {"N/A", "n/a", "NA", "None", "none", "nan", "NaN",
                       "not charted", "not found", ""}
    for col in df_out.columns:
        if col == "audience_source":
            continue
        df_out[col] = df_out[col].map(
            lambda v: MISSING if (isinstance(v, str) and v.strip() in _missing_tokens) else v
        )

    # Split the one big table into focused tabs. Each list below names the columns
    # that go on that tab, and we only keep ones that actually exist. The workbook
    # ends up with eight sheets, written/styled further down:
    #   "Executive Summary" — the at-a-glance headline view for a busy reader.
    #   "Raw Metrics"       — every underlying number, for the detail-minded.
    #   "Score Breakdown"   — how the demand score was built up, plus the nudges.
    #   "Internal Calculations" — per-score sections, metric → value, with a Match self-check.
    #   "Data Sources"      — a fixed reference of what produces each figure.
    #   "Sentiment Details" — one row per news story and its mood.
    #   "LLM Usage"         — the AI cost receipts, with subtotals and a grand total.
    #   "Legend"            — the colour key for the whole report.

    # Tab 1: Executive Summary
    exec_cols = [
        # Identity
        "artist_name", "venue", "concert_date", "concert_loc_display",
        "days_until_show_actual", "days_until_show_scoring", "concert_date_status",

        # Headline scores
        "overall_demand_score", "demand_outlook", "demand_confidence", "demand_note",
        "competing_events",
        "popularity_score", "popularity_band",

        # Sentiment
        "net_sentiment_score", "net_sentiment_category", "sentiment_data_quality",
        "positive_pct", "negative_pct",
        "controversy_score",

        # Trajectory
        "trajectory_score", "trajectory_label",

        # Audience strength
        "audience_strength_score",

        # Artist profile
        "career_stage", "genre", "recent_album_year",

        # Spotify (+ audience source, so a Last.fm fallback shows a real number
        # here instead of the Spotify columns just reading N/A)
        "spotify_monthly_listeners", "spotify_daily_change", "spotify_listener_rank",
        "audience_source", "lastfm_listeners",

        # Social
        "instagram_followers", "youtube_subscribers", "tiktok_followers",

        # Press
        "press_30d", "viral_flag",

        # Weather
        "weather_condition", "weather_temp_high_f", "weather_precip_pct", "weather_data_type",

        # Economics
        "unemployment_pct", "unemployment_level", "consumer_confidence",
    ]
    df_exec = df_out[[c for c in exec_cols if c in df_out.columns]].copy()

    # Tab 2: Raw Metrics
    raw_cols = [
        "artist_name", "venue", "concert_date",
        "days_until_show_actual", "days_until_show_scoring", "concert_date_status",
        "overall_demand_score", "demand_outlook",
        "demand_confidence", "demand_confidence_signals", "demand_note",
        "popularity_score", "net_sentiment_score", "controversy_score",
        "trajectory_score", "audience_strength_score",
        "positive_pct", "negative_pct", "neutral_pct",
        "nlp_confidence", "nlp_article_count", "sentiment_data_quality",
        "spotify_monthly_listeners", "spotify_daily_change",
        "spotify_listener_rank", "spotify_peak_listeners", "spotify_total_streams_B",
        "audience_source", "lastfm_listeners",
        "instagram_followers", "instagram_followers_raw",
        "youtube_subscribers",  "youtube_subscribers_raw",
        "tiktok_followers",     "tiktok_followers_raw",
        "facebook_likes",       "facebook_likes_raw",
        "press_30d", "press_7d", "viral_flag",
        # Google Trends readings behind the popularity score (blank if Trends had
        # no data): general name-search interest, and the ticket-demand signals.
        "search_interest_level", "search_interest_status",
        "ticket_demand_intent", "ticket_demand_change_pct",
        "ticket_demand_raw_level", "ticket_demand_annual_peak", "ticket_demand_status",
        "weather_condition", "weather_temp_high_f", "weather_precip_pct", "weather_data_type",
        "unemployment_pct", "unemployment_level", "consumer_confidence",
        "per_capita_income", "median_hhi",
        # Travel & tourism context (corrects the local-resident economic view)
        "tourism_access_index", "tourism_orientation_pct", "tourism_access_norm",
        "tourism_lodging_hotels", "tourism_data_status",
        "economic_adjustment", "weather_adjustment",
        "competition_adjustment", "competing_events", "tourism_adjustment",
    ]
    df_raw = df_out[[c for c in raw_cols if c in df_out.columns]].copy()

    # Tab 3: Score Breakdown
    bd_cols = [
        "artist_name", "venue", "concert_date",
        # How the popularity score was built up — each ingredient in points out of
        # its weight (35/20/10/15/20), so a reader can see what drove the number.
        "popularity_score",
        "_pop_listeners_pts", "_pop_social_pts", "_pop_press_pts",
        "_pop_search_interest_pts", "_pop_ticket_intent_pts",
        # How the overall demand score was built up.
        "_bd_social_media", "_bd_album_release", "_bd_marketing",
        "_bd_genre_legacy", "_bd_controversy",
        "_bd_base_demand",
        "trajectory_adjustment", "sentiment_adjustment",
        "economic_adjustment", "weather_adjustment", "competition_adjustment",
        "competing_events", "tourism_adjustment", "tourism_access_index",
        "overall_demand_score", "demand_outlook",
    ]
    df_bd = df_out[[c for c in bd_cols if c in df_out.columns]].copy()
    # Give these columns friendly titles for readers.
    df_bd = df_bd.rename(columns={
        "_pop_listeners_pts":       "pop_listeners_pts",
        "_pop_social_pts":          "pop_social_pts",
        "_pop_press_pts":           "pop_press_pts",
        "_pop_search_interest_pts": "pop_search_interest_pts",
        "_pop_ticket_intent_pts":   "pop_ticket_intent_pts",
        "_bd_social_media":   "social_media_score",
        "_bd_album_release":  "album_release_score",
        "_bd_marketing":      "marketing_score",
        "_bd_genre_legacy":   "genre_legacy_score",
        "_bd_controversy":    "controversy_score_component",
        "_bd_base_demand":    "base_demand",
    })

    # Tab 4: Sentiment Details
    # Each artist carried a hidden list of its news stories; unpack them into one
    # table with a row per story.
    sent_detail_rows = []
    if "_sentiment_articles" in df_out.columns:
        for cell in df_out["_sentiment_articles"]:
            if isinstance(cell, list):
                sent_detail_rows.extend(cell)
        df_out = df_out.drop(columns=["_sentiment_articles"])
    df_sent = pd.DataFrame(sent_detail_rows) if sent_detail_rows else pd.DataFrame()

    # Tab: Internal Calculations — regroup each artist's per-section metric → value
    # data into one structure PER SECTION: a shared header (labels/colours/formats)
    # and one value row per artist. Every artist's sections come out in the same
    # order from _build_internal_calc, so aligning them by position is safe.
    internal_sections = []
    if "_internal_calc" in df_out.columns:
        per_artist = [c for c in df_out["_internal_calc"] if isinstance(c, list)]
        if per_artist:
            for si, (title, cols) in enumerate(per_artist[0]):
                headers = [(label, colour, fmt) for (label, _v, colour, fmt) in cols]
                value_rows = [
                    [v for (_l, v, _c, _f) in artist_secs[si][1]]
                    for artist_secs in per_artist
                ]
                internal_sections.append({"title": title, "headers": headers,
                                          "rows": value_rows})
        df_out = df_out.drop(columns=["_internal_calc"])

    # Tab: Data Sources — a fixed reference of what produces each output.
    df_sources = pd.DataFrame(_DATA_SOURCES,
                              columns=["output", "source_type", "specific_tool", "what_it_does"])

    # Tab 5: LLM Usage
    # Same idea: unpack each artist's hidden AI-cost receipts into one table.
    llm_detail_rows = []
    if "_llm_calls" in df_out.columns:
        for _, row in df_out[["artist_name", "_llm_calls"]].iterrows():
            calls = row["_llm_calls"]
            # An ERROR row (an artist that failed) has no _llm_calls, so pandas
            # stores NaN (a float) there. `NaN or []` returns NaN (truthy!), which
            # would crash `for call in ...` — and this runs BEFORE the Excel
            # try/except, so it would kill the whole run with no report. Guard with
            # an explicit list check, matching the other _*_ unpackers above.
            if isinstance(calls, list):
                for call in calls:
                    llm_detail_rows.append({"artist_name": row["artist_name"], **call})
        df_out = df_out.drop(columns=["_llm_calls"])

    if llm_detail_rows:
        df_llm_detail = pd.DataFrame(llm_detail_rows)
        # Add a subtotal line adding up the cost for each artist.
        subtotals = (
            df_llm_detail
            .groupby("artist_name", sort=False)[
                ["prompt_tokens","completion_tokens","total_tokens",
                 "input_cost_usd","output_cost_usd","total_cost_usd"]
            ].sum()
            .reset_index()
        )
        subtotals.insert(1, "call_purpose", "SUBTOTAL")
        subtotals.insert(2, "model",        "—")
        # Add one grand-total line adding up every artist.
        grand = subtotals[["prompt_tokens","completion_tokens","total_tokens",
                            "input_cost_usd","output_cost_usd","total_cost_usd"]].sum()
        grand_row = pd.DataFrame([{
            "artist_name":       "GRAND TOTAL",
            "call_purpose":      "ALL ARTISTS",
            "model":             "—",
            "prompt_tokens":     int(grand["prompt_tokens"]),
            "completion_tokens": int(grand["completion_tokens"]),
            "total_tokens":      int(grand["total_tokens"]),
            "input_cost_usd":    round(grand["input_cost_usd"],  6),
            "output_cost_usd":   round(grand["output_cost_usd"], 6),
            "total_cost_usd":    round(grand["total_cost_usd"],  6),
        }])
        # Stack it together: the receipts, a blank spacer, the per-artist subtotals,
        # then the grand total at the bottom.
        blank = pd.DataFrame([{c: None for c in df_llm_detail.columns}])
        df_llm = pd.concat([df_llm_detail, blank, subtotals, grand_row],
                           ignore_index=True)
    else:
        df_llm = pd.DataFrame()

    # Write and style the Excel report. If anything here fails, the safety net far
    # below saves a plain CSV instead so your work isn't lost.
    output_path = Path(args.output)
    try:
        from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
        from openpyxl.formatting.rule import DataBarRule
        from openpyxl.utils import get_column_letter

        # ── The colour system ────────────────────────────────────────────────
        # Every header (and some cells) is tinted by WHAT KIND of value it holds,
        # so a reader can tell results from raw data from working-out at a glance.
        # A "Legend" tab (built at the end) spells these out. The five meanings:
        #   GREEN  = final scores / outputs (the model's answers)
        #   BLUE   = raw data pulled straight from a source (streaming, social, …)
        #   PURPLE = formula parts / intermediate calculations (the working-out)
        #   ORANGE = caution — a fallback/default value, or a data-quality note
        #   RED    = errors, missing values, or flagged problems
        LEGEND_GREEN  = PatternFill("solid", fgColor="C6EFCE")
        LEGEND_BLUE   = PatternFill("solid", fgColor="BDD7EE")
        LEGEND_PURPLE = PatternFill("solid", fgColor="D9D2E9")
        LEGEND_ORANGE = PatternFill("solid", fgColor="FCE4D6")
        LEGEND_RED    = PatternFill("solid", fgColor="FFC7CE")
        # Traffic-light fills used for the demand outlook and sentiment cells.
        GREEN  = LEGEND_GREEN                              # good/strong
        YELLOW = PatternFill("solid", fgColor="FFEB9C")   # middling
        RED    = LEGEND_RED                               # weak/risk
        # Header styling. Category headers get a light tint + dark text; plain
        # identifier headers (names, dates) get a deep-slate bar + white text.
        HEADER_NEUTRAL_FILL = PatternFill("solid", fgColor="2B2D42")
        HEADER_FONT_LIGHT   = Font(color="FFFFFF", bold=True, size=11)   # on the dark slate bar
        HEADER_FONT_DARK    = Font(color="1A1A2E", bold=True, size=11)   # on a light category tint
        ZEBRA_FILL  = PatternFill("solid", fgColor="F5F4F8")   # faint stripe on alternate rows
        TOTAL_FILL  = PatternFill("solid", fgColor="FCE3D6")   # light orange for TOTAL rows
        SOFT        = Side(style="thin", color="E4E1EA")       # gentle row separator, not a heavy grid
        HRULE       = Side(style="medium", color="2B2D42")     # rule under the header
        # Cell fonts that call out special values within the data.
        MISMATCH_FONT = Font(bold=True,  color="9C0006")   # red bold  — a MISMATCH warning
        CAUTION_FONT  = Font(italic=True, color="974706")  # orange italic — a genuine fallback
        MUTED_FONT    = Font(color="B7B7B7")               # light grey — an empty "—" that should recede
        # Columns holding long prose/formulas — these get extra width + text wrapping
        # so nothing is cramped or cut off.
        WIDE_COLS = {"formula", "what_it_does", "output", "specific_tool",
                     "article_summary", "news_headline", "news_link", "demand_note"}

        # Columns that are plain labels/identifiers (not data) — kept on the neutral
        # slate header so the eye treats them as row labels, not values.
        _ID_COLS = {
            "artist_name", "venue", "concert_date", "concert_loc_display",
            "days_until_show_actual", "days_until_show_scoring", "concert_date_status",
            "score", "component", "article_number", "call_purpose", "model", "source",
            "output", "source_type", "specific_tool", "what_it_does",
        }
        # The finished scores/outputs — GREEN. Includes the NLP mood percentages:
        # positive/negative/neutral % are the sentiment model's own answers about the
        # coverage, not raw data lifted from a source, so they belong here (not BLUE).
        _GREEN_COLS = {
            "overall_demand_score", "demand_outlook", "demand_confidence",
            "popularity_score", "popularity_band",
            "net_sentiment_score", "net_sentiment_category", "controversy_score",
            "trajectory_score", "trajectory_label", "audience_strength_score",
            "value", "sentiment_label", "sentiment_score",
            "positive_pct", "negative_pct", "neutral_pct",
        }
        # Renamed demand-breakdown components on the Score Breakdown tab — PURPLE.
        _PURPLE_COLS = {
            "social_media_score", "album_release_score", "marketing_score",
            "genre_legacy_score", "controversy_score_component", "base_demand",
        }
        # Provenance/fallback notes — ORANGE. audience_source states WHERE the
        # audience figure came from (Spotify, a Last.fm fallback, or "Not found"),
        # which is a data-quality note, not raw data — so it reads as a caution.
        _ORANGE_COLS = {"audience_source"}

        def _category_fill(hdr: str):
            # Decides which legend colour a column's header should get from its name.
            # Returns None for identifier columns (they stay on the neutral slate bar).
            h = hdr.lower()
            if hdr in _ID_COLS:
                return None
            if hdr in _GREEN_COLS:
                return LEGEND_GREEN
            # The working-out: points out of a weight, normalised 0-1 values,
            # adjustments, the raw formula text, trajectory clues, breakdown pieces.
            if hdr in _PURPLE_COLS or any(k in h for k in
                    ("_pts", "_norm", "adjustment", "base_demand", "formula",
                     "_clue", "breakdown")):
                return LEGEND_PURPLE
            # Caution flags: a data source that fell back to a default, or a note
            # about how trustworthy/complete the data is.
            if hdr in _ORANGE_COLS or any(k in h for k in
                    ("status", "quality", "_note", "confidence")):
                return LEGEND_ORANGE
            # Everything else is raw data lifted straight from a source — BLUE.
            return LEGEND_BLUE

        # Values that should be called out inside the grid (missing data / fallbacks).
        def _is_caution_value(v) -> bool:
            if not isinstance(v, str):
                return False
            s = v.strip().lower()
            return (s == "n/a" or "unavailable" in s or "default used" in s
                    or "retroactive" in s or s == "error")

        def _style_sheet(ws, zebra=True, freeze="A2", autofilter=True, plain_header=False):
            # The standard clean look: colour-coded headers, gentle zebra stripes,
            # soft row lines (instead of a heavy black grid), wrapped prose columns,
            # tidy widths, and a filter dropdown on every column.
            #   plain_header=True forces every header onto the neutral slate bar
            #   (used where the ROW colour already carries the meaning, e.g. Data Sources).
            headers = [c.value for c in ws[1]]
            for cell in ws[1]:
                hdr  = str(cell.value) if cell.value is not None else ""
                fill = None if plain_header else _category_fill(hdr)
                if fill is not None:                     # a category colour → dark text
                    cell.fill = fill
                    cell.font = HEADER_FONT_DARK
                else:                                    # identifier / plain → slate bar
                    cell.fill = HEADER_NEUTRAL_FILL
                    cell.font = HEADER_FONT_LIGHT
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border    = Border(bottom=HRULE)
            ws.row_dimensions[1].height = 30
            ws.freeze_panes = freeze   # keep the header (and optionally first column) in view
            # A filter dropdown on each column so a reader can sort/filter in place.
            if autofilter and ws.max_row >= 1 and ws.max_column >= 1:
                ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"

            for r in range(2, ws.max_row + 1):
                stripe = zebra and (r % 2 == 0)
                for ci, cell in enumerate(ws[r]):
                    hdr  = str(headers[ci]) if ci < len(headers) else ""
                    cell.alignment = Alignment(horizontal="left", vertical="top",
                                               wrap_text=(hdr in WIDE_COLS))
                    cell.border    = Border(bottom=SOFT)
                    if stripe:
                        cell.fill = ZEBRA_FILL
                    # Call out special values: red/bold for a MISMATCH warning,
                    # a quiet light-grey for an empty "—" so it recedes instead of
                    # cluttering, and orange/italic only for a genuine caution
                    # (e.g. a Trends fallback), which is rarer and worth noticing.
                    if isinstance(cell.value, str) and "MISMATCH" in cell.value:
                        cell.font = MISMATCH_FONT
                    elif cell.value == "—":
                        cell.font = MUTED_FONT
                    elif _is_caution_value(cell.value):
                        cell.font = CAUTION_FONT

            for col_cells in ws.columns:
                hdr = str(col_cells[0].value or "")
                # Width: fixed-wide for prose columns, autosized (capped) for the rest.
                if hdr in WIDE_COLS:
                    width = 60 if hdr in ("formula", "what_it_does", "output") else 38
                else:
                    longest = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells)
                    width = min(longest + 3, 32)
                ws.column_dimensions[col_cells[0].column_letter].width = max(width, 10)
                # Number formats: normalised 0-1 values to 3 dp, other scores to 1 dp.
                if "_norm" in hdr or hdr == "listeners_norm":
                    for cell in col_cells[1:]:
                        if isinstance(cell.value, float):
                            cell.number_format = "0.000"
                elif any(h in hdr for h in ("score", "pct", "adjustment", "confidence",
                                             "demand", "unemployment")):
                    for cell in col_cells[1:]:
                        if isinstance(cell.value, float):
                            cell.number_format = "0.0"
                # Thousands separators for big counts, so long numbers are readable.
                if hdr.endswith("_raw") or any(h in hdr for h in
                        ("listeners", "followers", "subscribers", "tokens")):
                    for cell in col_cells[1:]:
                        if isinstance(cell.value, (int, float)) and abs(cell.value) >= 1000:
                            cell.number_format = "#,##0"

        def _write_legend(wb):
            # Builds a small "Legend" tab explaining the header/cell colour system,
            # so the report is self-documenting for anyone opening it cold.
            ws = wb.create_sheet("Legend")
            ws["A1"] = "Colour legend — what each header/cell colour means"
            ws["A1"].font = Font(bold=True, size=13, color="1A1A2E")
            ws.merge_cells("A1:B1")
            rows = [
                (LEGEND_GREEN,  "Green",  "Final scores & outputs — the model's answers (also: a strong / positive result)"),
                (LEGEND_BLUE,   "Blue",   "Raw data pulled from a source (streaming, social, news, weather, economy)"),
                (LEGEND_PURPLE, "Purple", "Formula parts & intermediate calculations (the working-out)"),
                (LEGEND_ORANGE, "Orange", "Caution — a fallback/default value, or a data-quality note"),
                (YELLOW,        "Amber",  "A middling result — a Moderate outlook or Neutral sentiment (traffic-light)"),
                (LEGEND_RED,    "Red",    "Errors, missing values, or flagged problems (also: a weak / at-risk result)"),
                (HEADER_NEUTRAL_FILL, "Slate", "Row labels / identifiers (artist, venue, date)"),
            ]
            for i, (fill, name, meaning) in enumerate(rows, start=3):
                swatch = ws.cell(row=i, column=1, value=name)
                swatch.fill = fill
                # Slate swatch needs light text; the pale tints need dark text.
                swatch.font = HEADER_FONT_LIGHT if fill is HEADER_NEUTRAL_FILL else HEADER_FONT_DARK
                swatch.alignment = Alignment(horizontal="center", vertical="center")
                ws.cell(row=i, column=2, value=meaning).alignment = Alignment(vertical="center")
            ws.column_dimensions["A"].width = 12
            ws.column_dimensions["B"].width = 78
            ws.sheet_view.showGridLines = False

        def _apply_demand_colors(ws, df, col_name):
            # Traffic-light coloring for the demand outlook: green for a likely
            # sell-out, yellow for moderate, red for low demand. Helps it stand out.
            if col_name not in df.columns:
                return
            col_idx = df.columns.get_loc(col_name) + 1
            col_letter = get_column_letter(col_idx)
            for row_idx, val in enumerate(df[col_name], start=2):
                cell = ws[f"{col_letter}{row_idx}"]
                if val == "LIKELY SELL OUT":
                    cell.fill = GREEN
                    cell.font = Font(bold=True, color="375623")
                elif val == "MODERATE":
                    cell.fill = YELLOW
                    cell.font = Font(bold=True, color="7D6608")
                elif val == "LOW DEMAND RISK":
                    cell.fill = RED
                    cell.font = Font(bold=True, color="9C0006")
                # An "ERROR" outlook (a failed artist) is left unstyled on purpose.

        def _apply_databars(ws, df, col_name, min_val=0, max_val=100):
            # Adds little in-cell bars behind a number column, like mini progress
            # bars, so you can see big versus small at a glance.
            if col_name not in df.columns:
                return
            col_idx    = df.columns.get_loc(col_name) + 1
            col_letter = get_column_letter(col_idx)
            last_row   = len(df) + 1
            cell_range = f"{col_letter}2:{col_letter}{last_row}"
            rule = DataBarRule(
                start_type="num", start_value=min_val,
                end_type="num",   end_value=max_val,
                color="638EC6",
            )
            ws.conditional_formatting.add(cell_range, rule)

        def _write_internal_calc(ws, sections):
            # Renders the Internal Calculations tab as a VERTICAL STACK OF SECTIONS,
            # one per reported score. Each section is a bold navy banner spanning its
            # width, then a colour-coded header row of metric names (purple = working,
            # green = final output, orange = the Match self-check), then one value row
            # per artist. This is the clean metric → value layout — no formula column;
            # the numbers come straight from the model and reconcile via Points Check.
            ws.sheet_view.showGridLines = False
            COLOUR_FILL = {"purple": LEGEND_PURPLE, "green": LEGEND_GREEN,
                           "orange": LEGEND_ORANGE, "blue": LEGEND_BLUE,
                           "slate": HEADER_NEUTRAL_FILL}
            NUMFMT = {"norm": "0.000", "pts": "0.0", "num1": "0.0", "int": "#,##0"}
            # Tokens that mean "no value" — shown as a quiet em dash so gaps recede.
            MISSING = {"", "N/A", "n/a", "NA", "None", "none", "nan", "NaN", "—"}

            max_ncol = 1
            r = 1
            for sec in sections:
                headers = sec["headers"]
                ncol    = len(headers)
                max_ncol = max(max_ncol, ncol)
                # ── Banner row: navy bar spanning the section, naming the score.
                ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncol)
                banner = ws.cell(row=r, column=1, value=sec["title"])
                banner.fill      = HEADER_NEUTRAL_FILL
                banner.font      = Font(color="FFFFFF", bold=True, size=12)
                banner.alignment = Alignment(horizontal="left", vertical="center", indent=1)
                ws.row_dimensions[r].height = 24
                r += 1
                # ── Header row: metric names, colour-coded by their legend meaning.
                for ci, (label, colour, _fmt) in enumerate(headers, start=1):
                    c = ws.cell(row=r, column=ci, value=label)
                    c.fill      = COLOUR_FILL.get(colour, LEGEND_PURPLE)
                    # Slate needs light text; the pale legend tints need dark text.
                    c.font      = HEADER_FONT_LIGHT if colour == "slate" else HEADER_FONT_DARK
                    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                    c.border    = Border(bottom=HRULE)
                ws.row_dimensions[r].height = 30
                r += 1
                # ── One value row per artist.
                for value_row in sec["rows"]:
                    for ci, ((label, colour, fmt), val) in enumerate(
                            zip(headers, value_row), start=1):
                        missing = (val is None or
                                   (isinstance(val, str) and val.strip() in MISSING))
                        display = "—" if missing else val
                        c = ws.cell(row=r, column=ci, value=display)
                        # Text columns (and the artist name) left-align; numbers right.
                        c.alignment = Alignment(
                            horizontal=("left" if (ci == 1 or fmt == "text") else "right"),
                            vertical="center")
                        c.border = Border(bottom=SOFT)
                        nf = NUMFMT.get(fmt)
                        if nf and isinstance(display, (int, float)):
                            c.number_format = nf
                        if missing:
                            c.font = MUTED_FONT
                        elif colour == "orange":     # the Match self-check
                            c.font = (Font(bold=True, color="375623") if display == "Yes"
                                      else MISMATCH_FONT)
                    r += 1
                r += 2   # blank spacer rows before the next section

            # Sensible widths: a roomy artist-name column, even width for the rest.
            # Long metric headers wrap within these (the header rows are tall enough).
            ws.column_dimensions["A"].width = 26
            for ci in range(2, max_ncol + 1):
                ws.column_dimensions[get_column_letter(ci)].width = 18
            # Freeze the artist-name column (A) so it stays in view while scrolling
            # right through a section's many columns — matching the other tabs.
            ws.freeze_panes = "B1"

        # Write each table onto its own tab, then style them.
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            df_exec.to_excel(writer, index=False, sheet_name="Executive Summary")
            df_raw.to_excel(writer,  index=False, sheet_name="Raw Metrics")
            df_bd.to_excel(writer,   index=False, sheet_name="Score Breakdown")
            # Internal Calculations is written by hand (as titled sections) further
            # down, not via to_excel — so nothing to write here.
            df_sources.to_excel(writer, index=False, sheet_name="Data Sources")
            if not df_sent.empty:
                df_sent.to_excel(writer, index=False, sheet_name="Sentiment Details")
            if not df_llm.empty:
                df_llm.to_excel(writer, index=False, sheet_name="LLM Usage")

            # Style the three main tabs: standard look, traffic-light demand colors,
            # and in-cell bars on the key scores.
            for sheet_name, df_sheet in [
                ("Executive Summary", df_exec),
                ("Raw Metrics",       df_raw),
                ("Score Breakdown",   df_bd),
            ]:
                ws = writer.sheets[sheet_name]
                # Freeze the artist column (B2) on all three tabs so the artist name
                # stays pinned in view while scrolling right through the wide columns.
                _style_sheet(ws, freeze="B2")
                _apply_demand_colors(ws, df_sheet, "demand_outlook")
                # In-cell bars: the 0-100 scores on a 0-100 scale, and the headline
                # 1-10 demand score on its own 1-10 scale.
                for score_col in ["popularity_score", "net_sentiment_score",
                                   "audience_strength_score"]:
                    _apply_databars(ws, df_sheet, score_col, 0, 100)
                _apply_databars(ws, df_sheet, "overall_demand_score", 1, 10)

            # On the Score Breakdown tab, flag the two Trends-based point columns as
            # guesses (caution colour) for any artist whose Trends data was missing —
            # so the 7.5 / 10 placeholders read as fallbacks here too, matching the
            # status columns on Raw Metrics. The status lives in df_out, aligned
            # row-for-row with the Score Breakdown rows.
            ws_bd = writer.sheets["Score Breakdown"]
            for status_col, pts_col in [("search_interest_status", "pop_search_interest_pts"),
                                        ("ticket_demand_status",   "pop_ticket_intent_pts")]:
                if pts_col in df_bd.columns and status_col in df_out.columns:
                    pts_letter = get_column_letter(df_bd.columns.get_loc(pts_col) + 1)
                    for row_idx, status in enumerate(df_out[status_col], start=2):
                        if isinstance(status, str) and "Unavailable" in status:
                            ws_bd[f"{pts_letter}{row_idx}"].font = Font(italic=True, color="974706")

            # Style the Sentiment Details tab (only if we found any stories).
            if not df_sent.empty:
                ws_sent = writer.sheets["Sentiment Details"]
                # Freeze the artist column (B2) so you can always see which artist
                # each news story belongs to while scrolling right.
                _style_sheet(ws_sent, freeze="B2")

                # Color each story's mood: green positive, red negative, yellow neutral.
                if "sentiment_label" in df_sent.columns:
                    lbl_idx = df_sent.columns.get_loc("sentiment_label") + 1
                    lbl_col = get_column_letter(lbl_idx)
                    for row_idx, val in enumerate(df_sent["sentiment_label"], start=2):
                        cell = ws_sent[f"{lbl_col}{row_idx}"]
                        if val == "positive":
                            cell.fill = GREEN
                            cell.font = Font(bold=True, color="375623")
                        elif val == "negative":
                            cell.fill = RED
                            cell.font = Font(bold=True, color="9C0006")
                        elif val == "neutral":
                            cell.fill = YELLOW
                            cell.font = Font(bold=True, color="7D6608")

                # Paint the controversy column red wherever a story was flagged.
                if "controversy_flag" in df_sent.columns:
                    cf_idx = df_sent.columns.get_loc("controversy_flag") + 1
                    cf_col = get_column_letter(cf_idx)
                    for row_idx, val in enumerate(df_sent["controversy_flag"], start=2):
                        if val is True or val == "True":
                            ws_sent[f"{cf_col}{row_idx}"].fill = RED

                # In-cell bars on each story's mood score.
                _apply_databars(ws_sent, df_sent, "sentiment_score", -1, 1)

            # Style the AI cost tab.
            if not df_llm.empty:
                ws_llm = writer.sheets["LLM Usage"]
                # Freeze the artist column (B2) so the artist stays in view across
                # the token/cost columns.
                _style_sheet(ws_llm, freeze="B2")

                # Make the subtotal and grand-total rows stand out so totals are easy
                # to spot.
                SUBTOTAL_FILL = PatternFill("solid", fgColor="D9E1F2")
                GRAND_FILL    = PatternFill("solid", fgColor="1F4E79")
                GRAND_FONT    = Font(color="FFFFFF", bold=True)
                if "call_purpose" in df_llm.columns:
                    for row_idx, val in enumerate(df_llm["call_purpose"], start=2):
                        if val == "SUBTOTAL":
                            for cell in ws_llm[row_idx]:
                                cell.fill = SUBTOTAL_FILL
                                cell.font = Font(bold=True)
                        elif val == "ALL ARTISTS":
                            for cell in ws_llm[row_idx]:
                                cell.fill = GRAND_FILL
                                cell.font = GRAND_FONT

                # In-cell bars on the total-usage column, scaled to the biggest value.
                _apply_databars(ws_llm, df_llm, "total_tokens", 0,
                                int(df_llm["total_tokens"].max(skipna=True) or 1000))

            # Build the Internal Calculations tab as stacked, titled per-score
            # sections (metric → value). We create the sheet by hand (so it isn't a
            # flat table) and slot it in right after Score Breakdown to keep the tab
            # order sensible.
            if internal_sections:
                wb = writer.book
                insert_at = wb.sheetnames.index("Score Breakdown") + 1
                ws_calc = wb.create_sheet("Internal Calculations", insert_at)
                _write_internal_calc(ws_calc, internal_sections)

            # Style the Data Sources reference tab. Headers stay neutral here because
            # the ROW colour carries the meaning: each row is tinted by the KIND of
            # source it describes, using the same legend as everywhere else —
            # blue for data pulled from the web/an API, purple for AI/NLP judgement,
            # green for our own internal calculation.
            ws_src = writer.sheets["Data Sources"]
            _style_sheet(ws_src, zebra=False, plain_header=True)
            SOURCE_ROW_FILLS = {
                "Web scraper":          LEGEND_BLUE,
                "API":                  LEGEND_BLUE,
                "API / open database":  LEGEND_BLUE,
                "LLM (generative AI)":  LEGEND_PURPLE,
                "NLP libraries":        LEGEND_PURPLE,
                "NLP / rule-based":     LEGEND_PURPLE,
                "Internal calculation": LEGEND_GREEN,
            }
            if "source_type" in df_sources.columns:
                for row_idx, stype in enumerate(df_sources["source_type"], start=2):
                    fill = SOURCE_ROW_FILLS.get(str(stype).strip())
                    if fill is not None:
                        for cell in ws_src[row_idx]:
                            cell.fill = fill

            # Add the colour-key tab so the report explains its own coding.
            _write_legend(writer.book)

            # Finally — now that every tab is fully styled and all the colour /
            # data-bar / number-format logic (which keys off the raw snake_case
            # column names) has already run — swap the visible header text in row 1
            # for friendly, properly-capitalised labels. Nothing underneath changes;
            # only the words a reader sees. The Internal Calculations and Legend tabs
            # are laid out by hand (their row 1 is a banner/title, not column
            # headers, and their metric labels are already friendly), so they're
            # left untouched.
            _PRETTY_SKIP = {"Internal Calculations", "Legend"}
            for ws_any in writer.book.worksheets:
                if ws_any.title in _PRETTY_SKIP:
                    continue
                for cell in ws_any[1]:
                    if isinstance(cell.value, str):
                        cell.value = _prettify_header(cell.value)

        print(f"\n{'='*60}")
        print(f"  Excel exported : {output_path}  ({len(df_out)} artist(s))")
        calc_note = f" | Internal Calculations ({len(internal_sections)} sections)" if internal_sections else ""
        sent_note = f" | Sentiment Details ({len(df_sent)} articles)" if not df_sent.empty else ""
        llm_note  = f" | LLM Usage ({len(df_llm)} rows)" if not df_llm.empty else ""
        print(f"  Sheets         : Executive Summary | Raw Metrics | Score Breakdown"
              f"{calc_note} | Data Sources{sent_note}{llm_note} | Legend")
        print(f"{'='*60}\n")

    except Exception as e:
        # Safety net: if the Excel report couldn't be written, save a plain CSV so
        # nothing is lost.
        print(f"\n[ERROR] Could not write Excel: {e}")
        csv_fallback = output_path.with_suffix(".csv")
        df_out.to_csv(csv_fallback, index=False)
        print(f"  Saved CSV fallback: {csv_fallback}")

    # Open the finished report automatically so you don't have to go find it.
    try:
        import os as _os
        target = output_path if output_path.exists() else output_path.with_suffix(".csv")
        _os.startfile(target.resolve())
    except Exception:
        pass

    # Print a quick one-line-per-artist recap to the screen.
    print("SUMMARY")
    print("-" * 60)
    for _, row in df_out.iterrows():
        outlook = row.get("demand_outlook", "?")
        demand  = row.get("overall_demand_score", "?")
        print(f"  {str(row.get('artist_name','?')):<30}  {str(demand):<6}  {outlook}")
    print()

    # Print the AI cost summary to the screen (per artist and a total).
    if not df_llm.empty:
        detail = df_llm[df_llm["call_purpose"].notna()
                        & ~df_llm["call_purpose"].isin(["SUBTOTAL", "ALL ARTISTS", ""])]
        if not detail.empty:
            print("LLM USAGE SUMMARY")
            print("-" * 72)
            print(f"  {'Artist':<28}  {'Calls':>5}  {'Prompt':>8}  {'Output':>7}  {'Total':>8}  {'Cost (USD)':>11}")
            print(f"  {'-'*28}  {'-----':>5}  {'------':>8}  {'------':>7}  {'------':>8}  {'-----------':>11}")
            for artist_name, grp in detail.groupby("artist_name", sort=False):
                calls  = len(grp)
                pt     = int(grp["prompt_tokens"].sum())
                ct     = int(grp["completion_tokens"].sum())
                total  = int(grp["total_tokens"].sum())
                cost   = grp["total_cost_usd"].sum()
                print(f"  {str(artist_name):<28}  {calls:>5}  {pt:>8,}  {ct:>7,}  {total:>8,}  ${cost:>10.6f}")
            print(f"  {'-'*28}  {'-----':>5}  {'------':>8}  {'------':>7}  {'------':>8}  {'-----------':>11}")
            gpt   = int(detail["prompt_tokens"].sum())
            gct   = int(detail["completion_tokens"].sum())
            gtot  = int(detail["total_tokens"].sum())
            gcost = detail["total_cost_usd"].sum()
            print(f"  {'TOTAL':<28}  {len(detail):>5}  {gpt:>8,}  {gct:>7,}  {gtot:>8,}  ${gcost:>10.6f}")
            print(f"  Model: {GROQ_MODEL}  |  "
                  f"Input rate: ${GROQ_PRICE_INPUT}/M  |  Output rate: ${GROQ_PRICE_OUTPUT}/M")
            print()


# The starting line: running "python main.py" kicks everything off here.
if __name__ == "__main__":
    main()
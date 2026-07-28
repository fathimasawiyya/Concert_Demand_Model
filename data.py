"""data.py — collects all the facts about a music artist.

This is the research assistant for a Concert Ticket Demand Analyzer. It gathers
the facts we need before guessing ticket sales: how popular the artist is, if
they're trending up or down, what the press is saying, and how big their social
following is. Everyone uses one function, get_artist_data() at the bottom: give
it an artist, venue, and date, and it hands back one package of everything found.

The facts come from many sources, each with a fallback:
  - Spotify listener numbers from Kworb, with older counts from the Wayback Machine.
  - Last.fm as the audience fallback when Kworb doesn't list a (small/mid) artist —
    it supplies listeners, plays, and a genre tag, and its listeners feed momentum.
  - YouTube subscriber counts from the mixerno.space live counter.
  - Social follower counts from Social Blade / the platforms, or the AI as a backup.
  - News headlines from Google News RSS (for press volume and sentiment).
  - Album year from MusicBrainz, then Wikipedia, then the AI as a last resort.
  - Google Trends (via trendspy) for general search interest AND ticket-buying intent.
  - One Groq AI question for social handles, genre, career stage, and rough counts.
Everyone uses one function, get_artist_data() at the bottom: give it an artist,
venue, and date, and it hands back one package of everything found.
"""

# Ready-made helpers we borrow so we don't have to build them ourselves.
import os                    # reads saved settings like secret keys
import re                    # finds patterns inside text
import time                  # lets us pause between requests to be polite
import json as _json         # reads the tidy data format computers swap
import math                  # basic maths
import unicodedata           # folds accents so "Beyonce" matches "Beyoncé"
import urllib3               # internet plumbing
from dataclasses import dataclass, field
from datetime import datetime, date, timezone, timedelta   # dates and times
from typing import List, Optional
from urllib.parse import quote                # safely puts artist names into web addresses

import truststore; truststore.inject_into_ssl()   # trusts company network security
import requests                                    # fetches web pages
from bs4 import BeautifulSoup                       # reads messy web-page text so we can pick out bits

# Keeps the output clean by silencing harmless security-certificate warnings.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==============================================================================
# CONFIG  (API keys + runtime constants)
# ==============================================================================
# The program's settings, kept in one place so they're easy to find and change.

# How long to wait between web requests, so we stay polite and don't get blocked.
REQUEST_DELAY  = 1.8

# Keys are like passwords for paid or private services. They live in a local
# .env file (never committed to git) and are loaded into the environment here.
from dotenv import load_dotenv
load_dotenv()

FRED_API_KEY      = os.environ.get("FRED_API_KEY", "")
WEATHERAPI_KEY    = os.environ.get("WEATHERAPI_KEY", "")

# ── Groq API keys (pooled across up to three accounts on the same model) ──
# Groq's free tier caps EACH account at 100,000 tokens per day. By pooling
# several teammates' keys we get roughly that much more headroom: when the key
# in use runs out for the day, RotatingGroqClient (below) automatically
# switches to the next one. GROQ_API_KEY is required; the _2/_3 slots are
# optional — set them in .env only if you have extra accounts to pool.
GROQ_API_KEY      = os.environ.get("GROQ_API_KEY", "")
GROQ_API_KEY_2    = os.environ.get("GROQ_API_KEY_2", "")
GROQ_API_KEY_3    = os.environ.get("GROQ_API_KEY_3", "")
# Optional owner labels (e.g. "Alex") so screen messages can say WHOSE key is
# active rather than just a slot number. Purely cosmetic — safe to leave unset.
GROQ_KEY_OWNER_1  = os.environ.get("GROQ_KEY_OWNER_1", "Key 1")
GROQ_KEY_OWNER_2  = os.environ.get("GROQ_KEY_OWNER_2", "Key 2")
GROQ_KEY_OWNER_3  = os.environ.get("GROQ_KEY_OWNER_3", "Key 3")
# The keys we'll actually rotate through, paired with their owner names. We keep
# a slot only if it holds a real key, so an unset _2/_3 is quietly skipped
# instead of causing a dud rotation.
GROQ_API_KEYS  = [(k, o) for (k, o) in (
    (GROQ_API_KEY,   GROQ_KEY_OWNER_1),
    (GROQ_API_KEY_2, GROQ_KEY_OWNER_2),
    (GROQ_API_KEY_3, GROQ_KEY_OWNER_3),
) if k]

# Last.fm powers our audience-size fallback: when Kworb has no Spotify figure for
# an artist (mainly small/mid acts, which Kworb's top-artists table doesn't list),
# we look them up on Last.fm instead so their audience size is a real number, not 0.
LASTFM_API_KEY    = os.environ.get("LASTFM_API_KEY", "")
# Geoapify powers the lodging-capacity facet of the Tourism & Access index: it
# counts hotels near the venue, a proxy for how well the area can host travelling
# concertgoers. Chosen over OSM/Overpass because the free Overpass mirrors stalled
# and rate-limited in testing, whereas Geoapify's free tier answered every call.
GEOAPIFY_API_KEY  = os.environ.get("GEOAPIFY_API_KEY", "")
GROQ_MODEL     = "llama-3.3-70b-versatile"        # which AI model to ask

# What Groq charges, so we can estimate the cost later.
GROQ_PRICE_INPUT  = 0.59
GROQ_PRICE_OUTPUT = 0.79


# ==============================================================================
# GROQ KEY ROTATION  (pool several accounts' daily free budgets)
# ==============================================================================
# Groq's free plan gives EACH account 100,000 tokens per day. Once that's used up,
# every request from that account is refused with a "429" error until the next day.
# When more than one key is configured, we can keep going: when one key is spent
# for the day we quietly switch to the next one. This class is the thing that does
# that switching. It's built to look EXACTLY like a normal Groq client from the
# outside — it has the same `.chat.completions.create(...)` call — so the rest of
# the program (and the cost tracker in main.py) can use it without knowing or caring
# that key-swapping is happening underneath.

class RotatingGroqClient:
    """A stand-in for a Groq client that holds several API keys and moves to the
    next one whenever the current key hits its daily limit. Two kinds of "429" can
    come back: a *daily* one (tokens-per-day used up — that key is done until
    tomorrow, so we rotate) and a *per-minute* burst one (we simply sent a little
    too fast — that budget refills within seconds, so we just wait and try the same
    key again). When every key is spent for the day we let the error through, so the
    program falls back to running without the AI exactly as it would today."""

    # These two tiny inner classes copy the shape of the real Groq toolkit, so a
    # caller can reach our create() through the very same
    # `client.chat.completions.create(...)` path they'd use on the real SDK.
    class _Completions:
        def __init__(self, parent):
            # Remember the parent so create() can route the call back through it.
            self._p = parent

        def create(self, **kwargs):
            # Looks like groq's create(), but runs through our retry/rotate logic.
            return self._p._create(**kwargs)

    class _Chat:
        def __init__(self, parent):
            # Expose the tracked completions object under the expected `.completions`.
            self.completions = RotatingGroqClient._Completions(parent)

    def __init__(self, keys_with_owners, max_minute_retries: int = 3):
        # keys_with_owners is a list of (key, owner_name) pairs, tried in order.
        from groq import Groq          # imported here so a missing SDK fails softly
        self._Groq      = Groq
        self._keys      = [k for (k, _o) in keys_with_owners]
        self._owners    = [o for (_k, o) in keys_with_owners]
        self._idx       = 0            # which key we're using right now
        self._exhausted = set()        # indexes of keys that are spent for the day
        self._max_minute_retries = max_minute_retries
        self._client    = self._Groq(api_key=self._keys[0])   # live client for key #1
        self.chat       = self._Chat(self)   # the `.chat.completions.create` entry point

    def _is_daily_limit(self, err) -> bool:
        # True when the 429 is the tokens/requests-PER-DAY cap — the signal to switch
        # keys, because this key won't recover until tomorrow.
        s = str(err).lower()
        looks_429 = ("429" in s or "rate_limit" in s or "rate limit" in s)
        return looks_429 and ("tokens per day" in s or "tpd" in s
                              or "requests per day" in s or "rpd" in s)

    def _is_minute_limit(self, err) -> bool:
        # True when the 429 is a PER-MINUTE burst cap — the signal to wait briefly
        # and retry the SAME key, since that budget refills on its own in seconds.
        s = str(err).lower()
        looks_429 = ("429" in s or "rate_limit" in s or "rate limit" in s)
        return looks_429 and ("per minute" in s or "tpm" in s or "rpm" in s)

    @staticmethod
    def _retry_after(err, default: float = 5.0) -> float:
        # Groq often tells us how long to wait ("Please try again in 3m50s" or
        # "...in 4.2s"). Read that hint if it's there so our wait matches reality,
        # capped so we never sleep absurdly long; otherwise fall back to a default.
        import re as _re
        m = _re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(err))
        if m:
            try:
                mins = float(m.group(1)) if m.group(1) else 0.0
                return min(mins * 60 + float(m.group(2)) + 0.5, 20.0)
            except (ValueError, TypeError):
                pass
        return default

    def _rotate(self) -> bool:
        # Mark the current key spent and move to the next key that still has budget.
        # Returns True if we found one, False if every key is now exhausted.
        self._exhausted.add(self._idx)
        for j in range(len(self._keys)):
            if j not in self._exhausted:
                self._idx    = j
                self._client = self._Groq(api_key=self._keys[j])
                print(f"  [groq] switched to {self._owners[j]} ({j + 1}/{len(self._keys)}) — "
                      f"{len(self._exhausted)}/{len(self._keys)} keys spent for today")
                return True
        return False

    def _create(self, **kwargs):
        # Make the AI call, handling the two 429 cases. Per-minute bursts wait and
        # retry the same key; daily exhaustion rotates to the next key; when nothing
        # is left we re-raise so the caller degrades gracefully (no AI, as today).
        import time as _t
        minute_tries = 0
        while True:
            try:
                return self._client.chat.completions.create(**kwargs)
            except Exception as e:
                # Case 1: a per-minute burst — pause the suggested time, retry same key.
                if self._is_minute_limit(e) and minute_tries < self._max_minute_retries:
                    minute_tries += 1
                    _t.sleep(self._retry_after(e, default=5.0))
                    continue
                # Case 2: this key's daily budget is gone (or per-minute retries ran
                # out) — try to hand off to the next key and start fresh on it.
                if self._is_daily_limit(e) or self._is_minute_limit(e):
                    print(f"  [groq] {self._owners[self._idx]} hit its limit")
                    if self._rotate():
                        minute_tries = 0
                        continue
                    print(f"  [groq] ALL {len(self._keys)} keys are exhausted for today "
                          f"— continuing without the AI")
                # Anything else (or nothing left to rotate to) bubbles up to the caller.
                raise


def make_groq_client():
    """Build the AI client the program should use. If several keys are configured we
    return a RotatingGroqClient (auto-switches keys on the daily limit); with just
    one key it still works — it simply never has another key to rotate to. Returns
    None when the Groq SDK isn't installed or no real key is set, in which case the
    program runs without the AI features."""
    if not GROQ_API_KEYS:
        return None
    try:
        return RotatingGroqClient(GROQ_API_KEYS)
    except Exception as e:
        # A missing SDK or bad key shouldn't crash the run — just disable the AI.
        print(f"[WARN] Groq init failed: {e} — LLM features disabled")
        return None

# We pretend to be an ordinary Chrome browser so websites treat us like a normal
# visitor instead of blocking us.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# A phone book for cities: give it a city name and it gives back the code
# numbers a government economics website uses for that city's jobs, income, etc.
METRO_DATA = {
    "austin":        {"unemployment": "AUST448URN",   "income": "AUST448PCPI",   "payroll": "SMU48113800000000001SA", "median_hhi": "MHITX48453A052NCEN", "cpi": None},
    "houston":       {"unemployment": "HOUS448URN",   "income": "HOUS448PCPI",   "payroll": "SMU48267600000000001SA", "median_hhi": "MHITX48201A052NCEN", "cpi": "CUURA318SA0"},
    "dallas":        {"unemployment": "DALL148URN",   "income": "DALL148PCPI",   "payroll": "SMU48191000000000001SA", "median_hhi": "MHITX48113A052NCEN", "cpi": "CUURA316SA0"},
    "san antonio":   {"unemployment": "SANA748UR",    "income": "SANA748PCPI",   "payroll": "SMU48412000000000001SA", "median_hhi": "MHITX48029A052NCEN", "cpi": None},
    "new york":      {"unemployment": "NEWY636URN",   "income": "NYPCPI",        "payroll": "SMU36935600000000001SA", "median_hhi": "MHINY36061A052NCEN", "cpi": "CUURA101SA0"},
    "los angeles":   {"unemployment": "CALOSA7URN",   "income": "PCPI06037",     "payroll": "SMU06310840000000001SA", "median_hhi": "MHICA06037A052NCEN", "cpi": "CUURA421SA0"},
    "chicago":       {"unemployment": "CHIC917URN",   "income": "CHIC917PCPI",   "payroll": "SMU17169800000000001SA", "median_hhi": "MHIIL17031A052NCEN", "cpi": "CUURA207SA0"},
    "miami":         {"unemployment": "FLMIAM6URN",   "income": "PCPI12086",     "payroll": "SMU12331000000000001SA", "median_hhi": "MHIFL12086A052NCEN", "cpi": "CUURA320SA0"},
    "atlanta":       {"unemployment": "ATLA013URN",   "income": "ATLA013PCPI",   "payroll": "SMU13120600000000001SA", "median_hhi": "MHIGA13121A052NCEN", "cpi": "CUURA319SA0"},
    "seattle":       {"unemployment": "SEAT653URN",   "income": "SEAT653PCPI",   "payroll": "SMU53426600000000001SA", "median_hhi": "MHIWA53033A052NCEN", "cpi": "CUURA423SA0"},
    "denver":        {"unemployment": "DENV708URN",   "income": "DENV708PCPI",   "payroll": "SMU08197400000000001SA", "median_hhi": "MHICO08031A052NCEN", "cpi": None},
    "nashville":     {"unemployment": "NASH947URN",   "income": "NASH947PCPI",   "payroll": "SMU47348200000000001SA", "median_hhi": "MHITN47037A052NCEN", "cpi": None},
    "boston":        {"unemployment": "BOST625URN",   "income": "BOST625PCPI",   "payroll": "SMU25716540000000001SA", "median_hhi": "MHIMA25025A052NCEN", "cpi": "CUURA103SA0"},
    "phoenix":       {"unemployment": "PHOE004UR",    "income": "PHOE004PCPI",   "payroll": "SMU04380600000000001SA", "median_hhi": "MHIAZ04013A052NCEN", "cpi": None},
    "minneapolis":   {"unemployment": "MINN427URN",   "income": "MINN427PCPI",   "payroll": "SMU27334600000000001SA", "median_hhi": "MHIMN27053A052NCEN", "cpi": "CUURA209SA0"},
    "portland":      {"unemployment": "PORT941UR",    "income": "PORT941PCPI",   "payroll": "SMU41389000000000001SA", "median_hhi": "MHIOR41051A052NCEN", "cpi": None},
    "san francisco": {"unemployment": "CASANF0URN",   "income": "CASANF0PCPI",   "payroll": "SMU06418840000000001SA", "median_hhi": "MHICA06075A052NCEN", "cpi": "CUURA422SA0"},
    "las vegas":     {"unemployment": "LASV832URN",   "income": "LASV832PCPI",   "payroll": "SMU32295200000000001SA", "median_hhi": "MHINV32003A052NCEN", "cpi": None},
    "orlando":       {"unemployment": "ORLA712URN",   "income": "ORLA712PCPI",   "payroll": "SMU12367400000000001SA", "median_hhi": "MHIFL12095A052NCEN", "cpi": None},
    "charlotte":     {"unemployment": "CHAR737URN",   "income": "CHAR737PCPI",   "payroll": "SMU37167400000000001SA", "median_hhi": "MHINC37119A052NCEN", "cpi": None},
    "raleigh":       {"unemployment": "RALE537URN",   "income": "RALE537PCPI",   "payroll": "SMU37390600000000001SA", "median_hhi": "MHINC37183A052NCEN", "cpi": None},
    "kansas city":   {"unemployment": "KANS129UR",    "income": "KANS129PCPI",   "payroll": "SMU29281400000000001SA", "median_hhi": "MHIMO29095A052NCEN", "cpi": None},
    "st. louis":     {"unemployment": "STLUR",        "income": "STLPCPI",       "payroll": "SMU29418200000000001SA", "median_hhi": "MHIMO29189A052NCEN", "cpi": "CUURA209SA0"},
    "pittsburgh":    {"unemployment": "PITT342UR",    "income": "PITT342PCPI",   "payroll": "SMU42383000000000001SA", "median_hhi": "MHIPA42003A052NCEN", "cpi": None},
    "cleveland":     {"unemployment": "CLEV439URN",   "income": "CLEV439PCPI",   "payroll": "SMU39174600000000001SA", "median_hhi": "MHIOH39035A052NCEN", "cpi": None},
    "indianapolis":  {"unemployment": "INDI918URN",   "income": "INDI918PCPI",   "payroll": "SMU18262000000000001SA", "median_hhi": "MHIIN18097A052NCEN", "cpi": None},
    "columbus":      {"unemployment": "COLU139URN",   "income": "COLU139PCPI",   "payroll": "SMU39179600000000001SA", "median_hhi": "MHIOH39049A052NCEN", "cpi": None},
    "detroit":       {"unemployment": "DETR826URN",   "income": "DETR826PCPI",   "payroll": "SMU26198200000000001SA", "median_hhi": "MHIMI26163A052NCEN", "cpi": "CUURA208SA0"},
    "memphis":       {"unemployment": "MPHUR",        "income": "MPHPCPI",       "payroll": "SMU47326200000000001SA", "median_hhi": "MHITN47157A052NCEN", "cpi": None},
    "sacramento":    {"unemployment": "SACR906UR",    "income": "SACR906PCPI",   "payroll": "SMU06402000000000001SA", "median_hhi": "MHICA06067A052NCEN", "cpi": None},
}

# Same idea, but the unemployment code for each whole state.
STATE_UNEMPLOYMENT = {
    "AL": "ALUR", "AK": "AKUR", "AZ": "AZUR", "AR": "ARUR",
    "CA": "CAUR", "CO": "COUR", "CT": "CTUR", "DE": "DEUR",
    "FL": "FLUR", "GA": "GAUR", "HI": "HIUR", "ID": "IDUR",
    "IL": "ILUR", "IN": "INUR", "IA": "IAUR", "KS": "KSUR",
    "KY": "KYUR", "LA": "LAUR", "ME": "MEUR", "MD": "MDUR",
    "MA": "MAUR", "MI": "MIUR", "MN": "MNUR", "MS": "MSUR",
    "MO": "MOUR", "MT": "MTUR", "NE": "NEUR", "NV": "NVUR",
    "NH": "NHUR", "NJ": "NJUR", "NM": "NMUR", "NY": "NYUR",
    "NC": "NCUR", "ND": "NDUR", "OH": "OHUR", "OK": "OKUR",
    "OR": "ORUR", "PA": "PAUR", "RI": "RIUR", "SC": "SCUR",
    "SD": "SDUR", "TN": "TNUR", "TX": "TXUR", "UT": "UTUR",
    "VT": "VTUR", "VA": "VAUR", "WA": "WAUR", "WV": "WVUR",
    "WI": "WIUR", "WY": "WYUR", "DC": "DCUR",
}

# And again, but the total-jobs code for each state.
STATE_PAYROLL = {
    "AL": "ALNA",  "AK": "AKNA",  "AZ": "AZNA",  "AR": "ARNA",
    "CA": "CANA",  "CO": "CONA",  "CT": "CTNA",  "DE": "DENA",
    "FL": "FLNA",  "GA": "GANA",  "HI": "HINA",  "ID": "IDNA",
    "IL": "ILNA",  "IN": "INNA",  "IA": "IANA",  "KS": "KSNA",
    "KY": "KYNA",  "LA": "LANA",  "ME": "MENA",  "MD": "MDNA",
    "MA": "MANA",  "MI": "MINA",  "MN": "MNNA",  "MS": "MSNA",
    "MO": "MONA",  "MT": "MTNA",  "NE": "NENA",  "NV": "NVNA",
    "NH": "NHNA",  "NJ": "NJNA",  "NM": "NMNA",  "NY": "NYNA",
    "NC": "NCNA",  "ND": "NDNA",  "OH": "OHNA",  "OK": "OKNA",
    "OR": "ORNA",  "PA": "PANA",  "RI": "RINA",  "SC": "SCNA",
    "SD": "SDNA",  "TN": "TNNA",  "TX": "TXNA",  "UT": "UTNA",
    "VT": "VTNA",  "VA": "VANA",  "WA": "WANA",  "WV": "WVNA",
    "WI": "WINA",  "WY": "WYNA",
}

# ==============================================================================
# UTILITIES
# ==============================================================================
# Small helpers used again and again throughout the file.

def safe_get(url: str, timeout: int = 10, headers: dict = None) -> requests.Response | None:
    """Opens a web page and brings back its contents. We need this because the
    internet is unreliable, and it lets a failed page be skipped instead of
    stopping the whole program. `headers` lets a caller override the default
    browser identity — MusicBrainz, for example, wants an app-identifying
    User-Agent rather than a generic browser one.
    """
    try:
        r = requests.get(url, headers=headers or HEADERS, timeout=timeout, verify=False)
        r.raise_for_status()
        # Fix silent mis-decoding: when a server doesn't declare a charset, requests
        # falls back to ISO-8859-1, which mangles UTF-8 pages — e.g. Kworb's "Beyoncé"
        # arrives as "BeyoncÃ©", breaking name matches, and accented news headlines
        # get garbled before sentiment reads them. In that case sniff the true
        # encoding from the bytes so every downstream `.text` read is correct. JSON
        # callers use `.json()`/`.content` and are unaffected by this.
        if "charset" not in r.headers.get("Content-Type", "").lower():
            r.encoding = r.apparent_encoding or r.encoding
        return r
    except Exception:
        # Any problem at all — we just report "no page" and carry on.
        return None


def _norm_name(s) -> str:
    """Folds accents and case so a plainly-typed name matches a source's accented
    spelling — e.g. an input "Beyonce" matches Kworb's "Beyoncé". We strip the
    diacritics (NFKD, then drop the combining marks) rather than hard-code swaps,
    so it works for any accented name. The comparison stays a WHOLE-string match,
    so this never reintroduces the substring mix-ups the exact match fixed.
    """
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.strip().lower()


def parse_count(raw) -> int:
    """Turns a messy written number like "1.2M" into a plain number like 1200000.
    We need this because websites write follower counts in shorthand, but the
    program needs plain numbers to do maths.
    """
    if not raw or raw == "N/A":
        return 0
    raw = str(raw).replace(",", "").strip()
    raw = re.sub(r"\s*\(approx\)", "", raw, flags=re.IGNORECASE).strip()
    # K means thousand, M million, B billion.
    multipliers = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
    m = re.match(r"^([\d.]+)([KMB]?)$", raw, re.IGNORECASE)
    if m:
        # The regex allows odd shapes like "1.2.3M" or a lone ".", which make
        # float() raise — so guard here too and fall back to 0 rather than crash
        # the caller on a malformed scraped value.
        try:
            return int(float(m.group(1)) * multipliers.get(m.group(2).upper(), 1))
        except ValueError:
            return 0
    try:
        return int(float(raw))
    except ValueError:
        return 0


def fmt_count(n: int) -> str:
    """The opposite of parse_count: turns 1200000 into "1.2M". We use this so
    the progress messages on screen are easy for a person to read.
    """
    if n <= 0:
        return "N/A"
    if n >= 1_000_000_000:
        return f"{n/1_000_000_000:.1f}B"
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(n)


def _safe_float(val, default: float = 0.0) -> float:
    """Turns a value into a decimal number, cleaning up stray commas and spaces
    first. We need this so odd or missing values fall back to a safe number
    instead of breaking the program.
    """
    try:
        return float(str(val).replace(",", "").replace("+", "").strip())
    except (TypeError, ValueError):
        return default


# ==============================================================================
# NLP SENTIMENT  (VADER 60% + TextBlob 40%)
# ==============================================================================
# This part reads news headlines about the artist and measures the mood of the
# press — positive, negative, or neutral. It uses two mood-reading tools, VADER
# and TextBlob, and trusts VADER a bit more because it handles news wording
# better.

# Load VADER, one of the mood tools. If it can't be set up (not installed, or a
# company network blocks the download), we note it's off and carry on.
try:
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer as _VaderAnalyzer
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    _vader    = _VaderAnalyzer()
    _VADER_OK = True
except Exception:
    _vader    = None
    _VADER_OK = False

# Same for the second tool, TextBlob. If it's missing, carry on without it.
try:
    from textblob import TextBlob as _TextBlob
    _TEXTBLOB_OK = True
except ImportError:
    _TextBlob    = None
    _TEXTBLOB_OK = False


# The mood scorecard for ONE headline: what each tool made of it, the blended
# score, a plain label, and whether it looks like a scandal.
@dataclass
class ArticleSentiment:
    text: str                     # the headline itself
    vader_compound: float         # VADER's overall score, very negative to very positive
    vader_positive: float         # how positive VADER found it
    vader_negative: float         # how negative VADER found it
    vader_neutral: float          # how neutral VADER found it
    textblob_polarity: float      # TextBlob's positive/negative score
    textblob_subjectivity: float  # how opinionated vs. factual TextBlob found it
    combined_score: float         # the two scores blended together
    label: str                    # the plain word: positive, negative, or neutral
    controversy_flag: bool        # true if the headline has scandal-type words


# The summary scorecard for ALL the headlines together — the big-picture mood
# report handed back to the rest of the program.
@dataclass
class SentimentResult:
    positive_pct: float           # share of headlines that were positive
    negative_pct: float           # share that were negative
    neutral_pct:  float           # share that were neutral
    net_sentiment: float          # one overall mood score from 0 to 100
    controversy_score: float      # a scandal score from 0 to 10
    sentiment_category: str       # plain label like "Very Positive" or "Neutral"
    confidence: str               # how much to trust this, based on how many articles
    article_count: int            # how many articles were looked at
    per_article: List[ArticleSentiment] = field(default_factory=list)   # the individual scorecards
    summary_text: str = ""        # a one-line summary for people to read
    text_source: str = "Google News headlines"                          # where the text came from
    controversy_article_count: int = 0                                  # how many looked scandalous
    controversy_examples: List[str] = field(default_factory=list)       # a few example scandalous headlines
    relevant_article_count: int = 0                                     # how many were about music


# Words that hint at scandal or trouble. If a headline contains any of them, we
# flag it as possibly controversial. It's just word-spotting, not a judgement.
_CONTROVERSY_KEYWORDS = [
    "arrested", "lawsuit", "sued", "court", "charges", "convicted",
    "settlement", "investigation", "police", "detained",
    "cancelled", "canceled", "boycott", "backlash", "outrage",
    "controversy", "controversial", "problematic", "offensive",
    "racist", "sexist", "homophobic", "slur",
    "feud", "fight", "beef", "drama", "split", "cheating",
    "scandal", "exposed", "leaked", "apology", "apologized",
    "overdose", "rehab", "hospitalized", "assault", "abuse",
]


def _analyze_one_article(text: str) -> ArticleSentiment:
    """Reads one headline and scores its mood: positive, negative, or neutral,
    and whether it smells like a scandal. This is the per-headline worker the
    bigger analysis below leans on.
    """
    text = text.strip()
    if not text:
        # Empty headline — hand back a blank, neutral scorecard.
        return ArticleSentiment(
            text="", vader_compound=0, vader_positive=0, vader_negative=0,
            vader_neutral=1, textblob_polarity=0, textblob_subjectivity=0,
            combined_score=0, label="neutral", controversy_flag=False,
        )
    if _VADER_OK:
        # Ask VADER for its mood scores.
        vs             = _vader.polarity_scores(text)
        vader_compound = vs["compound"]
        vader_positive = vs["pos"]
        vader_negative = vs["neg"]
        vader_neutral  = vs["neu"]
    else:
        # VADER is off — treat the headline as neutral.
        vader_compound = vader_positive = vader_negative = 0.0
        vader_neutral  = 1.0
    if _TEXTBLOB_OK:
        # Ask TextBlob for its second opinion.
        blob            = _TextBlob(text)
        tb_polarity     = blob.sentiment.polarity
        tb_subjectivity = blob.sentiment.subjectivity
    else:
        tb_polarity = tb_subjectivity = 0.0
    # Blend the two opinions, leaning more on VADER; use whatever is available.
    if _VADER_OK and _TEXTBLOB_OK:
        combined = (vader_compound * 0.60) + (tb_polarity * 0.40)
    elif _VADER_OK:
        combined = vader_compound
    else:
        combined = 0.0
    combined = max(-1.0, min(1.0, combined))
    # Turn the score into a plain word.
    label = "positive" if combined >= 0.05 else ("negative" if combined <= -0.05 else "neutral")
    # Flag it if any scandal word shows up.
    controversy_flag = any(kw in text.lower() for kw in _CONTROVERSY_KEYWORDS)
    return ArticleSentiment(
        text=text,
        vader_compound=round(vader_compound, 3), vader_positive=round(vader_positive, 3),
        vader_negative=round(vader_negative, 3), vader_neutral=round(vader_neutral,   3),
        textblob_polarity=round(tb_polarity, 3), textblob_subjectivity=round(tb_subjectivity, 3),
        combined_score=round(combined, 3), label=label, controversy_flag=controversy_flag,
    )


def _analyze_sentiment(article_summaries: list,
                       text_source: str = "Google News headlines + RSS snippets") -> SentimentResult:
    """Reads a whole batch of headlines and boils them down to one mood report:
    the share that were positive, negative, and neutral, an overall mood score,
    a scandal score, and how much to trust it. This is the press-mood verdict.
    """
    if not _VADER_OK:
        # Main mood tool is off — hand back a safe neutral result and say so.
        return SentimentResult(
            positive_pct=50.0, negative_pct=10.0, neutral_pct=40.0,
            net_sentiment=50.0, controversy_score=0.0,
            sentiment_category="Neutral", confidence="Low (VADER unavailable)",
            article_count=0, summary_text="VADER not available — run: pip install nltk",
            text_source=text_source,
        )
    cleaned = [s.strip() for s in article_summaries if s.strip()]   # drop the blanks
    if not cleaned:
        # No usable headlines — again hand back a safe neutral result.
        return SentimentResult(
            positive_pct=50.0, negative_pct=10.0, neutral_pct=40.0,
            net_sentiment=50.0, controversy_score=0.0,
            sentiment_category="Neutral", confidence="Low (fewer than 5 articles analyzed)",
            article_count=0, summary_text="No music-relevant articles available.",
            text_source=text_source,
        )
    per_article  = [_analyze_one_article(s) for s in cleaned]       # score each headline
    n            = len(per_article)
    # Count how many were positive, negative, and neutral.
    pos_count    = sum(1 for a in per_article if a.label == "positive")
    neg_count    = sum(1 for a in per_article if a.label == "negative")
    neu_count    = sum(1 for a in per_article if a.label == "neutral")
    # Turn those counts into percentages.
    positive_pct = round((pos_count / n) * 100, 1)
    negative_pct = round((neg_count / n) * 100, 1)
    neutral_pct  = round((neu_count / n) * 100, 1)
    avg_combined = sum(a.combined_score for a in per_article) / n   # average mood across all headlines
    # Put the average mood onto a friendly 0-100 scale, where 50 means neutral.
    net_sentiment = round(max(0.0, min(100.0, 50 + (avg_combined * 50))), 1)
    controversy_articles = sum(1 for a in per_article if a.controversy_flag)   # how many were flagged
    if controversy_articles > 0:
        # Scandal score: based on how many were flagged, and worse if those
        # flagged headlines were also negative in tone.
        flagged_scores      = [a.combined_score for a in per_article if a.controversy_flag]
        avg_flagged         = sum(flagged_scores) / len(flagged_scores)
        severity_multiplier = 1.0 + max(0.0, -avg_flagged) * 0.5
        controversy_score   = min(10.0, (controversy_articles / n) * 10 * severity_multiplier)
    else:
        controversy_score = 0.0
    controversy_score    = round(controversy_score, 1)
    controversy_examples = [a.text[:100] for a in per_article if a.controversy_flag][:3]   # keep a few examples
    # Turn the score into a plain label.
    if   net_sentiment >= 80: category = "Very Positive"
    elif net_sentiment >= 60: category = "Positive"
    elif net_sentiment >= 40: category = "Neutral"
    elif net_sentiment >= 20: category = "Negative"
    else:                     category = "Very Negative"
    # The more headlines we saw, the more we can trust the verdict.
    if   n >= 10: confidence = "High (10+ articles analyzed)"
    elif n >= 5:  confidence = "Medium (5–9 articles analyzed)"
    else:         confidence = "Low (fewer than 5 articles analyzed)"
    nlp_method = "VADER (60%) + TextBlob (40%)" if _TEXTBLOB_OK else "VADER only"
    summary_text = (
        f"NLP pipeline: {text_source} · {nlp_method}. "
        f"Analyzed {n} music-relevant article(s). "
        f"Overall tone: {positive_pct}% positive, {negative_pct}% negative, {neutral_pct}% neutral."
    )
    return SentimentResult(
        positive_pct=positive_pct, negative_pct=negative_pct, neutral_pct=neutral_pct,
        net_sentiment=net_sentiment, controversy_score=controversy_score,
        sentiment_category=category, confidence=confidence, article_count=n,
        per_article=per_article, summary_text=summary_text, text_source=text_source,
        controversy_article_count=controversy_articles, controversy_examples=controversy_examples,
        relevant_article_count=n,
    )


def calculate_sentiment_score(news: dict, client=None, artist: str = "",
                               verbose: bool = False) -> SentimentResult:
    """The front door for the mood analysis: takes the news that get_artist_data()
    collected, pulls out the headline texts, and runs them through the scorer
    above. This is what connects the collected news to the press-mood verdict.
    """
    nlp_texts  = [t for t in news.get("texts", []) if t]   # the music-related texts, blanks removed
    nlp_source = news.get("_text_source", "Google News headlines + RSS snippets")
    # Verbose just prints progress to the screen; it doesn't change the result.
    if verbose:
        total  = news.get("_total_fetched", "?")
        relv   = news.get("_relevant_nlp", len(nlp_texts))
        method = "VADER (60%) + TextBlob (40%)" if _TEXTBLOB_OK else "VADER only"
        print(f"  +- NLP sentiment ({relv}/{total} music-relevant)  method: {method} ...",
              end=" ", flush=True)
    # Do the scoring, falling back to plain headlines if we have nothing richer.
    result = _analyze_sentiment(nlp_texts or news.get("headlines", []), text_source=nlp_source)
    if verbose:
        print(f"{result.sentiment_category}  net={result.net_sentiment:.1f}/100")
        print(f"     Confidence  : {result.confidence}")
        print(f"     Controversy : {result.controversy_article_count}/{result.relevant_article_count} "
              f"flagged  score={result.controversy_score}/10")
        if result.controversy_examples:
            print("     Flagged headlines:")
            for ex in result.controversy_examples:
                print(f"       · {ex[:100]}")
    return result


# ==============================================================================
# LLM PROMPT  (one Groq call for social handles, genre, career stage, album year,
# and rough follower estimates — the handles then feed the real scrapers below)
# ==============================================================================
# The written question we send to the AI. The {curly braces} are blanks we fill
# in later with the real artist, venue, and date. We ask for a strict, tidy
# answer so the program can read it back reliably.

_ARTIST_DATA_PROMPT = """\
Today is {today}. Provide accurate data for the music artist "{artist}" \
(performing in {venue} on {concert_date}).

Return ONLY a JSON object — no explanation, no markdown, no code fences:

{{
  "genre": "<primary genre>",
  "career_stage": "<career stage>",
  "recent_album_year": <4-digit year or null>,
  "instagram_handle": "<official handle without @, or null>",
  "youtube_handle":   "<channel name as used on YouTube, or null>",
  "tiktok_handle":    "<official handle without @, or null>",
  "instagram_followers": <integer or null>,
  "youtube_subscribers": <integer or null>,
  "tiktok_followers":    <integer or null>,
  "facebook_likes":      <integer or null>
}}

Rules:
- genre        : pop | hip-hop | r&b | latin | country | rock | dance | electronic | indie | or similar
- career_stage : one of exactly "Coldstart" | "Emerging" | "Mid-Tier" | "Established" | "Top Sellers"
- recent_album_year : 4-digit year of their most recent studio album; null if you are not sure — do NOT guess a recent year
- handles      : exact official handle used on each platform — null if unsure
- follower counts : approximate whole numbers, no commas/K/M/B (e.g. 52000000). Round freely; use null if you are not reasonably sure — a precise-looking number you are guessing at is worse than null
- Prefer null over a guess: an honest "unknown" is more useful to us than an invented value, and we would rather have a gap than a wrong number
- Return ACTUAL values for "{artist}" — never placeholder text or example numbers"""

# A simpler backup question, used only if reading follower counts off the
# websites failed and we just want the AI's best guess at the missing numbers.
_SOCIAL_FALLBACK_PROMPT = """\
What are the current approximate follower/subscriber counts for the music artist "{artist}" \
on these platforms: {platforms}?

Return ONLY a JSON object — no explanation, no markdown, no code fences.
Use plain integers (no commas, no K/M/B). Prefer null over a guess: use null
whenever you are not reasonably sure, rather than inventing a number.

{{
  "instagram_followers": <integer or null>,
  "youtube_subscribers": <integer or null>,
  "tiktok_followers":    <integer or null>,
  "facebook_likes":      <integer or null>
}}"""


# ==============================================================================
# PRIVATE — Wikipedia album year
# ==============================================================================

def _scrape_wiki_album_year(artist_name: str) -> Optional[int]:
    """Finds the year of the artist's most recent album from their Wikipedia
    album page. We want this because how recently an artist put out new music is
    a good sign of how active and in-demand they are right now.
    """
    slug       = artist_name.strip().replace(" ", "_")   # Wikipedia web addresses use underscores
    # Wikipedia might file the album list under any of these names, so try each.
    candidates = [f"{slug}_discography", f"{slug}_albums_discography", f"{slug}_albums"]

    # Helper: should we ignore this row? We skip albums that aren't out yet.
    def _skip_row(text: str) -> bool:
        return any(kw in text.lower() for kw in (
            "to be released", "upcoming", "unreleas", "announced", "tba", "tbd",
            "not yet", "scheduled", "tentative", "cancelled", "canceled",
        ))

    # Helper: pull a 4-digit year out of a piece of text.
    def _extract_year(text: str, today_yr: int) -> Optional[int]:
        # Try the most reliable wordings first, like "Released: January 5, 2024".
        for pat in [
            r"(?i)released[:\s]+\w+\.?\s+\d+,\s*(\d{4})",
            r"(?i)released[:\s]+(\d{4})",
            r"\((\d{4})\)",
        ]:
            m = re.search(pat, text)
            if m:
                y = int(m.group(1))
                if 1950 <= y <= today_yr:   # only believable, not-future years
                    return y
        # Otherwise grab every believable year and keep the most recent one.
        years = [int(y) for y in re.findall(r"\b((?:19[5-9]|20[012])\d)\b", text)
                 if int(y) <= today_yr]
        return max(years) if years else None

    # Try each candidate page name until one works.
    for page_title in candidates:
        resp = safe_get(f"https://en.wikipedia.org/wiki/{page_title}", timeout=10)
        if not resp:
            continue   # no such page — try the next name
        soup     = BeautifulSoup(resp.text, "lxml")
        today_yr = date.today().year
        best_year = None   # the newest year found so far

        # First try: find the "Studio albums" heading and read the table after it.
        for h in soup.find_all(["h2", "h3", "h4"]):
            if "studio album" in h.get_text(strip=True).lower():
                tbl = h.find_next("table")
                if tbl:
                    for row in tbl.find_all("tr")[1:]:
                        row_text = " ".join(c.get_text(strip=True) for c in row.find_all("td"))
                        if _skip_row(row_text):
                            continue                     # skip not-yet-released albums
                        y = _extract_year(row_text, today_yr)
                        if y and (best_year is None or y > best_year):
                            best_year = y                # keep the most recent year
                if best_year:
                    return best_year

        # Second try, if that found nothing: scan any album-like table the same way.
        for tbl in soup.find_all("table", class_=re.compile("wikitable")):
            hdr = " ".join(th.get_text(strip=True).lower() for th in tbl.find_all("th"))
            if not any(w in hdr for w in ("album", "title", "year", "released", "release")):
                continue   # not an album table
            for row in tbl.find_all("tr")[1:]:
                row_text = " ".join(c.get_text(strip=True) for c in row.find_all("td"))
                if _skip_row(row_text):
                    continue
                y = _extract_year(row_text, today_yr)
                if y and (best_year is None or y > best_year):
                    best_year = y
        if best_year:
            return best_year
    return None   # found nothing


# MusicBrainz asks callers to identify their app in the User-Agent rather than
# pose as a browser, so we send a proper one for that lookup.
_MB_HEADERS = {"User-Agent": "ConcertDemandAnalyzer/2.0 (concert-ticket-demand-analyzer)"}

# Secondary album types we don't count as a "most recent studio album".
_MB_SKIP_TYPES = {"compilation", "live", "remix", "dj-mix", "mixtape/street", "demo"}


def _musicbrainz_album_year(artist_name: str) -> Optional[int]:
    """Looks up the year of the artist's most recent studio album from
    MusicBrainz, the open, community-run music database. This is our most
    trusted source for the album year: it reads an official, structured
    discography instead of guessing, so it is far less likely to be wrong than
    the AI's memory. Returns None if the artist or a usable release date can't
    be found, so the caller can fall back to Wikipedia and then the AI.
    """
    # Ask for this artist's official studio-album release groups, newest logic
    # applied on our side. quote() escapes the name for a safe URL.
    query = requests.utils.quote(f'artist:"{artist_name}" AND primarytype:album')
    url   = f"https://musicbrainz.org/ws/2/release-group/?query={query}&fmt=json&limit=50"
    resp  = safe_get(url, timeout=15, headers=_MB_HEADERS)
    if not resp:
        return None   # lookup failed — caller falls back
    try:
        groups = resp.json().get("release-groups", [])
    except Exception:
        return None

    today_yr  = date.today().year
    want_name = _norm_name(artist_name)   # accent-folded, like every other name match
    best_year = None
    for g in groups:
        # Keep only primary-type Album groups, and skip live/compilation/remix etc.
        if (g.get("primary-type") or "").lower() != "album":
            continue
        if any((s or "").lower() in _MB_SKIP_TYPES for s in g.get("secondary-types", [])):
            continue
        # Make sure this release is actually by our artist, not a same-named act
        # or a compilation the search matched loosely.
        credits = g.get("artist-credit", [])
        credited = _norm_name(credits[0].get("name", "")) if credits else ""
        if credited != want_name:
            continue
        # first-release-date looks like "2024", "2024-05" or "2024-05-17".
        m = re.match(r"^(\d{4})", g.get("first-release-date", "") or "")
        if not m:
            continue
        y = int(m.group(1))
        if 1950 <= y <= today_yr and (best_year is None or y > best_year):
            best_year = y   # keep the most recent believable studio-album year
    return best_year


# ==============================================================================
# PRIVATE — Kworb / Spotify
# ==============================================================================

def _scrape_kworb(artist: str, verbose: bool = False) -> dict:
    """Looks up the artist's Spotify numbers on the Kworb website: how many
    people listen each month, the daily change, and their rank. This is our main
    read on how popular the artist is right now.
    """
    # Start with everything blank; we fill in whatever we find.
    result = {
        "spotify_monthly_listeners": "N/A",
        "spotify_daily_change":      "N/A",
        "spotify_listener_rank":     None,
        "spotify_peak_rank":         "N/A",
        "spotify_peak_listeners":    "N/A",
        "spotify_total_streams_B":   "N/A",
        "_spotify_artist_id":        None,
    }
    resp = safe_get("https://kworb.net/spotify/listeners.html")
    if resp:
        # Decode from raw bytes as UTF-8: Kworb serves UTF-8 but doesn't declare a
        # charset, so requests' .text falls back to Latin-1 and mangles accented
        # names ("Beyoncé" -> "BeyoncÃ©"), which then fail the name match below.
        soup         = BeautifulSoup(resp.content, "lxml", from_encoding="utf-8")
        artist_norm  = _norm_name(artist)   # accent- and case-folded so the name matches regardless
        # Go down the table looking for our artist's row. We match the name EXACTLY
        # (not "contains"), because the old contains-match would grab the wrong row
        # for short names — e.g. "Joy" would latch onto the first "Joyner Lucas" it
        # saw and copy that bigger artist's numbers. Accent-folded so a plainly-typed
        # "Beyonce" still matches Kworb's "Beyoncé"; an exact miss now simply falls
        # through to the Last.fm fallback instead of returning someone else's data.
        for row in soup.select("table tr"):
            cells_td = row.find_all("td")
            cells    = [c.get_text(strip=True) for c in cells_td]      # the text of each column
            if len(cells) >= 6 and _norm_name(cells[1]) == artist_norm:
                # Copy down the figures from their columns.
                result["spotify_listener_rank"]     = int(cells[0]) if cells[0].isdigit() else None
                result["spotify_monthly_listeners"] = cells[2]
                result["spotify_daily_change"]      = cells[3]
                result["spotify_peak_rank"]         = cells[4]
                result["spotify_peak_listeners"]    = cells[5]
                # The name also links to the artist's page; grab their Spotify ID from it.
                a_tag = cells_td[1].find("a", href=True)
                if a_tag:
                    basename = a_tag["href"].rstrip("/").split("/")[-1]
                    raw_id   = re.sub(r"_\w+\.html$|\.html$", "", basename)
                    result["_spotify_artist_id"] = raw_id if raw_id else None
                break   # found them — stop looking
    time.sleep(REQUEST_DELAY)   # polite pause before the next request

    # A second Kworb page for total lifetime streams.
    resp2 = safe_get("https://kworb.net/spotify/artists.html")
    if resp2:
        soup2 = BeautifulSoup(resp2.content, "lxml", from_encoding="utf-8")
        for row in soup2.select("table tr"):
            cells = [c.get_text(strip=True) for c in row.find_all("td")]
            if len(cells) >= 2 and _norm_name(cells[0]) == _norm_name(artist):
                try:
                    streams_m = float(cells[1].replace(",", ""))
                    result["spotify_total_streams_B"] = f"{streams_m/1000:.1f}B"
                except ValueError:
                    pass
                break

    if verbose:
        print(f"  +- Kworb: {result['spotify_monthly_listeners']} listeners  "
              f"daily:{result['spotify_daily_change']}")
    return result


def _scrape_lastfm_artist(artist: str, verbose: bool = False) -> Optional[dict]:
    """Looks an artist up on Last.fm and returns their audience size — the number
    of listeners and total global plays (scrobbles). This is our fallback for the
    small/mid-size artists Kworb's top-artists chart doesn't list, so their
    audience size becomes a real figure instead of a zero. Returns None if the
    lookup fails or the artist can't be found, so callers can carry on.

    Note: Last.fm's "listeners" is a cumulative count of people who've ever played
    the artist (across the services Last.fm tracks), NOT Spotify's 28-day monthly
    listeners — it's a different, smaller-scale popularity signal, so the scoring
    normalises it against its own Last.fm-scale ceiling rather than Spotify's.
    """
    if not LASTFM_API_KEY:
        return None
    try:
        resp = safe_get(
            "https://ws.audioscrobbler.com/2.0/"
            f"?method=artist.getInfo&artist={quote(artist)}"
            f"&api_key={LASTFM_API_KEY}&format=json&autocorrect=1"
        )
        if not resp:
            return None
        data = resp.json()
        if "error" in data:               # Last.fm signals "not found" etc. this way
            return None
        artist_obj = data.get("artist", {})
        stats = artist_obj.get("stats", {})
        listeners = int(stats.get("listeners", 0) or 0)
        playcount = int(stats.get("playcount", 0) or 0)
        if listeners <= 0:
            return None                   # nothing usable
        name = artist_obj.get("name", artist)
        # Top user-applied tag, used as a genre hint for niche artists the LLM may
        # not know (e.g. "shoegaze"). Tags come back most-popular first; we skip the
        # generic "seen live" tag and take the first real style tag.
        top_tag = ""
        try:
            for t in artist_obj.get("tags", {}).get("tag", []):
                nm = str(t.get("name", "")).strip()
                if nm and nm.lower() != "seen live":
                    top_tag = nm
                    break
        except Exception:
            top_tag = ""
        if verbose:
            print(f"  +- Last.fm: {listeners:,} listeners  {playcount:,} plays  ({name})"
                  f"{'  tag=' + top_tag if top_tag else ''}")
        return {"lastfm_listeners": listeners, "lastfm_playcount": playcount,
                "lastfm_name": name, "lastfm_tag": top_tag}
    except Exception as e:
        if verbose:
            print(f"  [!] Last.fm lookup failed: {e}")
        return None


# ==============================================================================
# PRIVATE — Geoapify lodging capacity  (Tourism & Access index facet)
# ==============================================================================
# One call per venue counts nearby hotels, standing in for how much lodging the
# area has to absorb travelling fans. Backtesting showed Geoapify's free tier is
# fast and un-rate-limited, so no special pacing is needed beyond the module-wide
# REQUEST_DELAY; we memoise by rounded coordinates so several artists at the same
# venue cost a single call, and treat any failure as "unknown" (None) so the score
# falls back to a neutral placeholder rather than a punishing zero.

_GEOAPIFY_MEMO: dict = {}   # (round(lat,2), round(lon,2)) -> hotel count (or None)


def _geoapify_hotel_count(lat, lon, radius_m: int = 50000, verbose: bool = False):
    """Counts hotels within radius_m of a venue via the Geoapify Places API and
    returns the integer count, or None if we have no coordinates, no key, or the
    call fails. The count is capped by the API's 500-feature page, which is fine:
    anything at the cap already reads as "maximal lodging density" for scoring.
    """
    if lat is None or lon is None:
        return None
    key = (round(float(lat), 2), round(float(lon), 2))
    if key in _GEOAPIFY_MEMO:            # already looked this venue up this run
        return _GEOAPIFY_MEMO[key]
    if not GEOAPIFY_API_KEY:
        _GEOAPIFY_MEMO[key] = None
        return None
    # Geoapify's circle filter is lon,lat order (GeoJSON convention).
    url = ("https://api.geoapify.com/v2/places"
           f"?categories=accommodation.hotel&filter=circle:{lon},{lat},{radius_m}"
           f"&limit=500&apiKey={GEOAPIFY_API_KEY}")
    count = None
    resp = safe_get(url, timeout=20)
    if resp is not None:
        try:
            count = len(resp.json().get("features", []))
        except Exception:
            count = None                 # unexpected body — treat as unknown
    _GEOAPIFY_MEMO[key] = count           # cache the answer (incl. a None) for the run
    if verbose:
        print(f"  +- Geoapify hotels within {radius_m // 1000}km: "
              f"{count if count is not None else 'unavailable'}")
    return count


# ==============================================================================
# PRIVATE — Wayback Machine listener history
# ==============================================================================

def _wayback_find_snapshot(target_ts: str) -> Optional[str]:
    """Finds a saved old copy of the Kworb listeners page from near a given date.
    The Wayback Machine is an internet time machine that stores old web pages; we
    use it to look back at what the listener numbers used to be.
    """
    # First, ask the Wayback Machine's simple "closest saved copy" service.
    avail_url = (
        "https://archive.org/wayback/available"
        f"?url=kworb.net/spotify/listeners.html&timestamp={target_ts}"
    )
    resp = safe_get(avail_url, timeout=10)
    if resp:
        try:
            # Pull out the address of the closest saved copy.
            snap = resp.json().get("archived_snapshots", {}).get("closest", {})
            if snap.get("available") and snap.get("url"):
                return snap["url"]
        except Exception:
            pass   # unexpected reply — fall through to plan B
    # Plan B: the Wayback Machine's more detailed search, for the first saved
    # copy on or after the target date.
    cdx_url = (
        "https://web.archive.org/cdx/search/cdx"
        f"?url=kworb.net/spotify/listeners.html"
        f"&output=json&from={target_ts}&limit=1&fl=timestamp&filter=statuscode:200"
    )
    resp2 = safe_get(cdx_url, timeout=10)
    if resp2:
        try:
            data = resp2.json()
            if len(data) >= 2 and data[1]:          # first row is a header; next is the first result
                ts = data[1][0]                      # the saved copy's date stamp
                return f"https://web.archive.org/web/{ts}/https://kworb.net/spotify/listeners.html"
        except Exception:
            pass
    return None


def _scrape_wayback_history(artist: str, verbose: bool = False) -> dict:
    """Looks up what the artist's listener count was 15, 30, and 60 days ago,
    using old saved copies of the Kworb page. We need this to tell whether the
    artist is growing or fading over recent weeks.
    """
    today   = date.today()
    history = {}
    for days in (15, 30, 60):   # look back these many days
        target_ts   = (today - timedelta(days=days)).strftime("%Y%m%d")
        archive_url = _wayback_find_snapshot(target_ts)                    # a saved copy from around then
        if not archive_url:
            if verbose:
                print(f"     +- Wayback {days}d: no snapshot found")
            continue
        page_resp = safe_get(archive_url, timeout=25)   # open that old saved page
        if not page_resp:
            if verbose:
                print(f"     +- Wayback {days}d: snapshot unreachable")
            continue
        soup = BeautifulSoup(page_resp.content, "lxml", from_encoding="utf-8")
        # Same as the live Kworb read: find our artist's row and take the count.
        # EXACT name match (not "contains") — a substring match would latch onto a
        # different, bigger artist whose name contains this one (e.g. "Joy" →
        # "Joyner Lucas"), giving a bogus historical count and a fake trend. This
        # mirrors the exact-match fix already applied to the live Kworb scrape.
        for row in soup.select("table tr"):
            cells = [c.get_text(strip=True) for c in row.find_all("td")]
            if len(cells) >= 3 and _norm_name(cells[1]) == _norm_name(artist):
                count = parse_count(cells[2])
                if count > 0:
                    history[days] = count
                    if verbose:
                        print(f"     +- Wayback {days}d: {count:,}")
                break
        time.sleep(1)   # brief pause between fetches
    if not history and verbose:
        print("     +- Wayback: no historical data (proxy may block archive.org)")
    return history


# ==============================================================================
# PRIVATE — Google News RSS
# ==============================================================================

# Music-related words. We use them to tell whether a headline is really about
# the artist's music, and not some unrelated story that just mentions the name.
_MUSIC_KEYWORDS = {
    "music", "artist", "album", "song", "tour", "concert", "rapper",
    "singer", "spotify", "billboard", "grammy", "label", "festival",
    "track", "single", "ep", "release", "stream", "chart", "lyric",
    "verse", "producer", "remix", "feat", "perform", "record", "studio",
    "mixtape", "playlist", "award", "debut", "show", "gig",
    "collab", "collaboration", "listener", "fan", "merch",
}


def _scrape_news(artist: str, verbose: bool = False) -> dict:
    """Gathers recent news about the artist from Google News: the headlines,
    how many articles ran in the last 7 and 30 days, and whether coverage is
    suddenly spiking. This tells us how much buzz the press is giving the artist.
    """
    # Build the search: the artist's name together with music-related words, so
    # we get music stories rather than random mentions.
    music_terms = "music+OR+album+OR+song+OR+tour+OR+concert+OR+rapper+OR+singer+OR+Spotify"
    artist_q    = artist.replace(" ", "+")
    query       = f'%22{artist_q}%22+%28{music_terms}%29'
    url         = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    # Start with empty containers to fill in.
    result = {
        "headlines": [], "links": [], "texts": [], "published_dates": [], "sources": [],
        "press_30d": 0, "press_7d": 0, "viral_flag": False, "press_score": 0,
    }
    resp = safe_get(url)
    if not resp:
        if verbose:
            print("  [!] Google News unavailable — zero press counts")
        return result   # couldn't reach Google News — return the empty result

    soup   = BeautifulSoup(resp.text, "xml")
    now    = datetime.now(timezone.utc)
    cut_30 = now - timedelta(days=30)   # the "30 days ago" line
    cut_7  = now - timedelta(days=7)    # the "7 days ago" line
    total_fetched    = 0   # how many articles we saw
    relevant_for_nlp = 0   # how many were about music

    # Each item in the feed is one article. Go through them one by one.
    for item in soup.find_all("item"):
        title_el = item.find("title")         # the headline
        link_el  = item.find("link")          # the article's link
        desc_el  = item.find("description")   # a short snippet
        if title_el:
            total_fetched += 1
            raw   = title_el.get_text(strip=True)
            # Google News RSS titles are "Headline - Publisher", so the publisher is
            # after the LAST " - ". Strip only that final segment (rsplit, maxsplit 1)
            # rather than splitting on the first dash — the old first-split truncated
            # legitimate headlines that contain an internal " - Word" (e.g.
            # "Drake - Certified Lover Boy tops the charts - Billboard" lost everything
            # after "Drake").
            clean = raw.rsplit(" - ", 1)[0].strip() if " - " in raw else raw
            snippet = ""
            if desc_el:
                # Take the snippet as plain text, up to 200 characters.
                snippet = re.sub(r"<[^>]+>", " ", desc_el.get_text(strip=True)).strip()[:200]
            # Join headline and snippet together for a richer mood read.
            combined = (clean + ". " + snippet).strip() if snippet else clean
            if len(result["headlines"]) < 20:   # keep up to 20 headlines
                result["headlines"].append(clean[:120])
                link_text = ""
                if link_el:
                    link_text = str(link_el.get_text(strip=True) or link_el.next_sibling or "").strip()
                result["links"].append(link_text)
                # Keep only music-related articles for the mood analysis.
                if any(kw in combined.lower() for kw in _MUSIC_KEYWORDS):
                    result["texts"].append(combined[:300])
                    relevant_for_nlp += 1
                else:
                    result["texts"].append("")

        # Work out when the article ran, and count the last-7 and last-30-day totals.
        pub_date_str = ""
        pub_el = item.find("pubDate")
        if pub_el:
            try:
                # Turn the date text into a real date the computer can compare.
                dt = datetime.strptime(
                    pub_el.get_text().strip(), "%a, %d %b %Y %H:%M:%S %Z"
                ).replace(tzinfo=timezone.utc)
                pub_date_str = dt.strftime("%Y-%m-%d")
                if dt > cut_30: result["press_30d"] += 1   # count if within last 30 days
                if dt > cut_7:  result["press_7d"]  += 1   # count if within last 7 days
            except Exception:
                pass   # unreadable date — skip counting this one

        # Keep the dates and sources lined up with the headlines.
        if title_el and len(result["headlines"]) > len(result["published_dates"]):
            result["published_dates"].append(pub_date_str)
            source_el = item.find("source")
            result["sources"].append(source_el.get_text(strip=True) if source_el else "Google News")

    # If the music search found nothing, try again on just the artist's name so
    # we at least get a press count.
    if total_fetched == 0:
        broad_url = f"https://news.google.com/rss/search?q=%22{artist_q}%22&hl=en-US&gl=US&ceid=US:en"
        resp2 = safe_get(broad_url)
        if resp2:
            soup2 = BeautifulSoup(resp2.text, "xml")
            for item2 in soup2.find_all("item"):
                t2 = item2.find("title")
                if not t2:
                    continue
                total_fetched += 1
                pub2 = item2.find("pubDate")
                if not pub2:
                    continue
                try:
                    dt2 = datetime.strptime(
                        pub2.get_text().strip(), "%a, %d %b %Y %H:%M:%S %Z"
                    ).replace(tzinfo=timezone.utc)
                    if dt2 > cut_30: result["press_30d"] += 1
                    if dt2 > cut_7:  result["press_7d"]  += 1
                except Exception:
                    pass
            if verbose and result["press_30d"] > 0:
                print(f"     +- Broad fallback: {result['press_30d']} articles/30d")

    # Sometimes the feed only returns a limited window, so the 7-day and 30-day
    # counts come out the same — a sign the data was cut short. When that
    # happens, we estimate a fairer 7-day number.
    press_7d_raw   = result["press_7d"]
    press_30d_raw  = result["press_30d"]
    news_truncated = (press_7d_raw == press_30d_raw and press_30d_raw > 0)
    if news_truncated:
        result["press_7d"] = round(press_30d_raw * 7 / 30)

    # "Viral" means a real burst of very recent coverage: lots of articles this
    # week, and this week makes up a big share of the whole month.
    _p7  = result["press_7d"]
    _p30 = max(result["press_30d"], 1)
    result["viral_flag"]  = _p7 > 30 and not news_truncated and (_p7 / _p30) > 0.35
    # A press score from 0 to 100. Early articles count for a lot and later ones
    # add less, so a modest amount of coverage already scores well.
    result["press_score"] = min(100, int(math.log1p(result["press_30d"]) / math.log1p(100) * 100))

    if verbose:
        print(f"  +- News: {result['press_30d']} articles/30d  {result['press_7d']}/7d  "
              f"relevant={relevant_for_nlp}/{total_fetched}  "
              f"viral={'YES' if result['viral_flag'] else 'no'}")
        if news_truncated:
            print("     [!] RSS truncation detected")
    return result


# ==============================================================================
# PRIVATE — Google Trends  (via trendspy)
# ==============================================================================
# We use trendspy rather than pytrends: Google changed the Trends API and
# pytrends (unmaintained since 2023) now gets a hard 400 on every request.
# trendspy is actively maintained and speaks the current API.

_TRENDS_CLIENT      = None   # built once, reused so session cookies + pacing carry over
_TRENDS_CLIENT_TRIED = False


def _get_trends_client():
    """Builds (once) a trendspy client wired for this network and reuses it.
    Returns None if trendspy isn't installed or the client can't be built, so
    callers fall back to neutral defaults instead of crashing.

    We build it once and hand the same client back every time because a fresh
    client would re-fetch Google's session cookie and forget how recently we
    last called — both of which make Google more likely to start blocking us.
    Reusing one client keeps the cookie warm and the request pacing honest.
    """
    global _TRENDS_CLIENT, _TRENDS_CLIENT_TRIED
    # _TRENDS_CLIENT_TRIED guards the build so we only attempt it once; if the
    # first try failed (no library, no network) we don't keep retrying per artist.
    if _TRENDS_CLIENT_TRIED:
        return _TRENDS_CLIENT
    _TRENDS_CLIENT_TRIED = True
    try:
        from trendspy import Trends
    except ImportError:
        return None   # library not installed — callers use neutral defaults
    try:
        import urllib3
        urllib3.disable_warnings()   # we skip TLS verification below; quiet the noise
    except Exception:
        pass
    try:
        import urllib.request as _ur
        proxies = _ur.getproxies()
        # request_delay puts a pause between calls so Google Trends doesn't flag us
        # for hammering it and start returning rate-limit (429) errors. We make two
        # pulls per artist (general + ticket). trendspy itself warns that once 429s
        # start appearing you should raise this to 8s to avoid a *long-term* block,
        # so we use 8s here. The cost is bounded: the daily cache means each artist
        # is fetched at most once per day, and the retry/back-off below rides out
        # the occasional 429 that still slips through.
        client = Trends(request_delay=8.0, proxy=proxies or None)
        # Corporate networks often intercept TLS (they re-sign traffic with their
        # own certificate), which makes normal certificate checks fail. We skip
        # verification here, exactly like the other scrapers in this module do,
        # so the request can actually go through.
        try:
            client.session.verify = False
        except Exception:
            pass
        _TRENDS_CLIENT = client
    except Exception:
        _TRENDS_CLIENT = None
    return _TRENDS_CLIENT


# ------------------------------------------------------------------------------
# Google Trends — daily disk cache
# ------------------------------------------------------------------------------
# Google Trends is the one source most prone to occasional blocking, so we keep
# a small file remembering each day's readings. If we already looked an artist up
# today (in an earlier run, or earlier in the same batch), we reuse that answer
# instead of asking Google again. Fewer requests means we're far less likely to
# be rate-limited, and repeat runs on the same day stay consistent. Only real
# ("trendspy") readings are cached — failures are never cached, so a later run
# is always free to try again and get live data.

_TRENDS_CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trends_cache.json")


def _trends_cache_key(kind: str, artist: str) -> str:
    # One cache slot per artist per kind ("general" or "ticket") per day. Naming
    # the day in the key means yesterday's entries are simply never matched.
    return f"{date.today().isoformat()}|{kind}|{artist.strip().lower()}"


def _trends_cache_get(kind: str, artist: str):
    # Returns today's saved reading for this artist/kind, or None if we haven't
    # fetched it yet today (or the cache file is missing/unreadable).
    try:
        with open(_TRENDS_CACHE_FILE, "r", encoding="utf-8") as f:
            cache = _json.load(f)
        return cache.get(_trends_cache_key(kind, artist))
    except Exception:
        return None


def _trends_cache_put(kind: str, artist: str, value: dict) -> None:
    # Saves a real reading under today's key. We reload-then-write each time so
    # separate artists in the same run all land in one file. Any failure here is
    # ignored — caching is a nicety, not something worth crashing over.
    try:
        try:
            with open(_TRENDS_CACHE_FILE, "r", encoding="utf-8") as f:
                cache = _json.load(f)
        except Exception:
            cache = {}
        # Drop any entries from previous days so the file can't grow forever.
        today = date.today().isoformat()
        cache = {k: v for k, v in cache.items() if k.startswith(today + "|")}
        cache[_trends_cache_key(kind, artist)] = value
        with open(_TRENDS_CACHE_FILE, "w", encoding="utf-8") as f:
            _json.dump(cache, f, indent=2)
    except Exception:
        pass


def _trends_interest_over_time(client, terms, timeframe, geo, attempts: int = 3):
    """Calls Google Trends (via trendspy) with a few retries. Google sometimes
    answers a burst of requests with a temporary block (HTTP 429) or a flaky
    error; a short, growing pause between tries usually clears it. Raises the
    last error if every attempt fails, so the caller can fall back to defaults.
    """
    delay   = 5.0    # seconds to wait after the first failure; doubles each retry
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return client.interest_over_time(terms, timeframe=timeframe, geo=geo)
        except Exception as e:
            last_exc = e
            if attempt < attempts:
                time.sleep(delay)
                delay *= 2   # back off further before the next try
    raise last_exc


def _trend_week_means(values: list):
    """Splits a Google Trends series into its recent half and older half and
    returns (recent_mean, older_mean) — a resolution-agnostic 'this vs last'
    comparison that works whether the series is hourly or daily.

    We split by half instead of counting off a fixed 7 days because Google can
    hand back hourly points (168 of them for a week) or daily points depending
    on the timeframe. Halving the list gets us "recent stretch vs the stretch
    before it" without having to know or care how finely time was sliced.
    """
    vals = [v for v in values if v is not None]
    n = len(vals)
    if n == 0:
        return None, None      # empty series — caller falls back to defaults
    if n == 1:
        return vals[0], vals[0]   # a single point: no change to measure
    half   = n // 2
    older  = vals[:half]       # the earlier stretch ("last week")
    recent = vals[half:]       # the later stretch ("this week")
    return sum(recent) / len(recent), sum(older) / len(older)


def _scrape_google_trends(artist: str, verbose: bool = False) -> dict:
    """Checks whether people are searching for the artist more or less lately,
    comparing the recent stretch to the one before it on Google Trends. We want
    this because a rise in searches is an early sign of demand, before tickets
    even go on sale.
    """
    # Neutral default, used whenever we can't get real data. 50 is "average
    # interest" and change 0 means "no swing", so a missing signal reads as
    # unremarkable rather than dragging the artist up or down.
    result = {"this_week": 50.0, "last_week": 50.0, "change_pct": 0.0, "_source": "default"}

    # If we already fetched this artist's general interest today, reuse it rather
    # than asking Google again (see the daily cache note above).
    cached = _trends_cache_get("general", artist)
    if cached:
        if verbose:
            print(f"  +- Trends (cached): {cached.get('this_week')} vs {cached.get('last_week')}")
        return cached

    client = _get_trends_client()
    if client is None:
        # Visible warning: the tool is running WITHOUT real Google data, so the
        # popularity search factor will use a neutral placeholder. Printed (not
        # just in verbose) so a defaulted score is never a silent surprise.
        print(f"  [!] Google Trends unavailable (trendspy not ready) — "
              f"using neutral search-interest default for '{artist}'")
        return result
    try:
        # Hourly data over the last 7 days in the US (trendspy caps "now N-d" at 7).
        # A short window is right here: general search interest is about "are
        # people looking them up more *this week*", which is a short-term mood.
        # The retry wrapper rides out an occasional Google block (429) or blip.
        df = _trends_interest_over_time(client, [artist], "now 7-d", "US")
        if df is None or df.empty or artist not in df.columns:
            print(f"  [!] Google Trends returned no data for '{artist}' — "
                  f"using neutral search-interest default")
            return result   # nothing came back — use defaults
        this_week, last_week = _trend_week_means(df[artist].tolist())
        if this_week is None:
            return result
        # How much searches went up or down from the earlier stretch to the recent
        # one. max(last_week, 1) avoids dividing by zero on a dead-quiet artist.
        change_pct = (this_week - last_week) / max(last_week, 1) * 100
        out = {"this_week":  round(this_week,  1), "last_week": round(last_week, 1),
               "change_pct": round(change_pct, 1), "_source":   "trendspy"}
        _trends_cache_put("general", artist, out)   # remember today's real reading
        if verbose:
            print(f"  +- Trends: {out['this_week']} vs {out['last_week']} ({out['change_pct']:+.1f}%)")
        return out
    except Exception as e:
        # Every retry failed — fall back to the neutral default, but say so loudly
        # so the run makes clear it's a placeholder, not a real Google reading.
        print(f"  [!] Google Trends failed for '{artist}' after retries ({e}) — "
              f"using neutral search-interest default")
        return result


def _scrape_ticket_demand(artist: str, verbose: bool = False) -> dict:
    """Measures how strongly people are searching with real buying intent —
    phrases like "<artist> tickets", "<artist> tour", "<artist> concert", and
    "<artist> presale". Plain search interest only tells us someone is curious;
    these terms tell us someone is close to actually buying a seat, which is the
    demand this tool exists to spot.

    Rather than a raw 7-day snapshot, we pull the last 12 months in one request
    and report where *this moment* sits inside the artist's own yearly range —
    a 0-100 percentile. Ticket demand is spiky and seasonal (it explodes for a
    few weeks around a tour announcement or presale, then collapses), so a bare
    weekly number can't tell a genuinely hot week from a random quiet one. The
    percentile answers the question the tool actually cares about: "is this
    artist unusually hot for a show *right now*?" Pulling one 12-month series
    also keeps the current reading and the yearly baseline on the same Google
    scale, so they are directly comparable.

    The ticket phrases are queried on their own (never alongside the bare artist
    name), because Google Trends scales every term in a request against the
    biggest one — mixing in the plain name would crush the ticket terms to zero.

    Returns (all keys always present):
      intent_level  — 0-100 percentile of the current reading within the year
      change_pct    — recent 4 weeks vs the prior 4 weeks
      raw_level     — the current blended interest value, before percentile
      annual_peak   — the artist's highest blended week over the year
      _source, terms
    """
    # Neutral default, used whenever we can't get real data. A missing signal
    # reads as "middle of the year" (50) so the factor stays neutral, matching
    # how the popularity score treats absent trends data.
    result = {"intent_level": 50.0, "change_pct": 0.0, "raw_level": 0.0,
              "annual_peak": 0.0, "_source": "default", "terms": []}

    # Reuse today's reading if we already fetched it (daily cache, see note above).
    cached = _trends_cache_get("ticket", artist)
    if cached:
        if verbose:
            print(f"  +- Ticket demand (cached): {cached.get('intent_level')}th pct-in-year")
        return cached

    client = _get_trends_client()
    if client is None:
        # Visible warning so a neutral placeholder is never mistaken for a real
        # ticket-demand reading.
        print(f"  [!] Google Trends unavailable (trendspy not ready) — "
              f"using neutral ticket-demand default for '{artist}'")
        return result
    try:
        # Up to five terms per Google Trends request; four buying-intent phrases.
        terms = [f"{artist} tickets", f"{artist} tour",
                 f"{artist} concert",  f"{artist} presale"]
        # One 12-month pull (weekly resolution) — baseline and current reading
        # come from the same normalized series, so they are comparable. The retry
        # wrapper rides out an occasional Google block (429) or transient blip.
        df = _trends_interest_over_time(client, terms, "today 12-m", "US")
        present = [t for t in terms if df is not None and not df.empty and t in df.columns]
        if not present:
            print(f"  [!] Google Trends returned no ticket data for '{artist}' — "
                  f"using neutral ticket-demand default")
            return result   # nothing came back — use defaults

        # Blend the buying-intent phrases into one weekly series by averaging
        # them each week. We average (rather than add) so the result stays on the
        # same 0-100 scale as the inputs, and so one loud phrase — say "tour" —
        # doesn't single-handedly define the reading when the others are quiet.
        blended = []
        for _, row in df.iterrows():
            vals = [row[t] for t in present if row[t] is not None]
            if vals:
                blended.append(sum(vals) / len(vals))
        n = len(blended)
        if n == 0:
            return result

        # "Now" = the most recent ~4 weeks. We average a few weeks instead of
        # grabbing the single latest one because weekly Trends data is jumpy, and
        # one odd week shouldn't be mistaken for a real shift in demand.
        recent_w = blended[-min(4, n):]
        recent   = sum(recent_w) / len(recent_w)
        # Momentum: compare "now" against the 4 weeks before it. If we don't yet
        # have 8 weeks of history, we can't measure a swing, so we report no
        # change (prior = recent) rather than invent one.
        if n >= 8:
            prior_w = blended[-8:-4]
            prior   = sum(prior_w) / len(prior_w)
        else:
            prior = recent
        change_pct = (recent - prior) / max(prior, 1) * 100

        # Where the current reading sits inside the artist's own yearly range.
        # We count what share of the year's weeks were no busier than right now:
        # if 66% of weeks were quieter, "now" is the 66th percentile. 0 = at their
        # annual low, 100 = at their annual peak (e.g. an active on-sale).
        percentile  = 100.0 * sum(1 for v in blended if v <= recent) / n
        # Busiest single week all year — the yardstick the percentile is measured
        # against, kept so a reader can judge whether "now" is genuinely high.
        annual_peak = max(blended)

        out = {"intent_level": round(percentile, 1), "change_pct": round(change_pct, 1),
               "raw_level": round(recent, 1), "annual_peak": round(annual_peak, 1),
               "_source": "trendspy", "terms": present}
        _trends_cache_put("ticket", artist, out)   # remember today's real reading
        if verbose:
            print(f"  +- Ticket demand: {out['intent_level']}th pct-in-year "
                  f"(raw {out['raw_level']} / peak {out['annual_peak']}, "
                  f"{out['change_pct']:+.1f}%) across {len(present)} terms")
        return out
    except Exception as e:
        # Every retry failed — fall back to the neutral default, but say so loudly
        # so the run makes clear it's a placeholder, not a real Google reading.
        print(f"  [!] Google Trends failed for '{artist}' ticket demand after "
              f"retries ({e}) — using neutral ticket-demand default")
        return result


# ==============================================================================
# PRIVATE — Unified LLM call (social + metadata)
# ==============================================================================

def _get_llm_data(client, artist: str, venue: str, concert_date: date,
                  verbose: bool = False) -> dict:
    """Asks the AI, in one question, for the artist's genre, career stage, latest
    album year, social usernames, and rough follower counts. We lean on the AI
    here because these facts are hard to read reliably off websites, and one
    question keeps it fast and cheap.
    """
    # Sensible starting values in case the AI can't be reached.
    result = {
        "genre": "", "career_stage": "Established", "recent_album_year": None,
        # usernames, used later to look up each platform
        "_instagram_handle": None, "_youtube_handle": None, "_tiktok_handle": None,
        # the AI's follower estimates, used only if reading the real ones fails
        "_llm_instagram": None, "_llm_youtube": None,
        "_llm_tiktok":    None, "_llm_facebook": None,
    }
    if not client:
        return result   # no AI connection — use the defaults
    try:
        today_str = date.today().strftime("%B %d, %Y")
        # Fill the blanks in the question with the real artist, venue, and date.
        prompt    = _ARTIST_DATA_PROMPT.format(
            today        = today_str,
            artist       = artist,
            venue        = venue or "unknown venue",
            concert_date = concert_date.strftime("%B %d, %Y"),
        )
        # Send the question. temperature 0.0 asks the AI to stick to facts.
        resp = client.chat.completions.create(
            model    = GROQ_MODEL,
            messages = [{"role": "user", "content": prompt}],
            temperature = 0.0,
            max_tokens  = 300,   # keep the reply short
        )
        raw  = resp.choices[0].message.content.strip()   # the AI's reply
        # Tidy up the reply in case the AI wrapped it in code fences.
        raw  = re.sub(r"^```[a-z]*\n?", "", raw)
        raw  = re.sub(r"\n?```$",       "", raw)
        data = _json.loads(raw)   # read the answer into usable data

        # Genre is free-ish text, so we take whatever non-blank value comes back.
        gv = data.get("genre")
        if gv and str(gv).strip().lower() not in ("null", "none", ""):
            result["genre"] = str(gv).strip()

        # Career stage must be one of the five labels the demand score understands.
        # We reject anything off that list rather than let a made-up stage (a
        # hallucination) silently fall through to the lowest score.
        _STAGES = ("Coldstart", "Emerging", "Mid-Tier", "Established", "Top Sellers")
        cv = data.get("career_stage")
        if cv and str(cv).strip() in _STAGES:
            result["career_stage"] = str(cv).strip()

        # Take the album year, but only if it is a plausible real year. A
        # hallucinated future year (e.g. 2030) would otherwise be read as a
        # brand-new release and wrongly inflate demand, so we keep it only when
        # it falls between 1950 and this year.
        year = data.get("recent_album_year")
        if year:
            try:
                y = int(year)
                if 1950 <= y <= date.today().year:
                    result["recent_album_year"] = y
            except (ValueError, TypeError):
                pass

        # Take the social-media usernames, dropping any leading @.
        for src, dst in (("instagram_handle", "_instagram_handle"),
                         ("youtube_handle",   "_youtube_handle"),
                         ("tiktok_handle",    "_tiktok_handle")):
            v = data.get(src)
            if v and str(v).strip().lower() not in ("null", "none", ""):
                result[dst] = str(v).strip().lstrip("@")

        # Take the AI's follower estimates. These are only a backup for when the
        # real scrape fails. We drop non-positive values and anything above a
        # billion: no single-platform following is really that large (the most-
        # followed account on Earth is ~650M), so a bigger number is a
        # hallucination we would rather discard than trust.
        for src, dst in (("instagram_followers", "_llm_instagram"),
                         ("youtube_subscribers", "_llm_youtube"),
                         ("tiktok_followers",    "_llm_tiktok"),
                         ("facebook_likes",      "_llm_facebook")):
            v = data.get(src)
            if v is not None and str(v).strip().lower() not in ("null", "none", ""):
                try:
                    n = int(float(str(v).replace(",", "")))   # clean up into a whole number
                    if 0 < n <= 1_000_000_000:
                        result[dst] = n
                except (ValueError, TypeError):
                    pass

        if verbose:
            print(f"  +- LLM ({artist}): genre={result['genre']}  "
                  f"stage={result['career_stage']}  album={result['recent_album_year']}  "
                  f"handles: ig={result['_instagram_handle']} "
                  f"yt={result['_youtube_handle']} tt={result['_tiktok_handle']}")
    except Exception as e:
        # If anything goes wrong with the AI, we just keep the defaults.
        if verbose:
            print(f"  [!] LLM data call failed: {e}")
    return result


# ==============================================================================
# PRIVATE — direct social media scrapers
# ==============================================================================

def _scrape_instagram_followers(handle: str) -> Optional[int]:
    """Finds how many followers an Instagram account has, given its username.
    It tries two ways and uses whichever works, so we get the number even when
    one route is blocked.
    """
    # Way 1: ask Instagram's own service for the profile.
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "x-ig-app-id": "936619743392459",
            "Accept": "application/json",
        }
        resp = requests.get(
            f"https://www.instagram.com/api/v1/users/web_profile_info/?username={handle}",
            headers=headers, timeout=10, verify=False,
        )
        if resp.status_code == 200:   # the request worked
            # Pull the follower count out of the reply.
            count = (resp.json()
                     .get("data", {}).get("user", {})
                     .get("edge_followed_by", {}).get("count"))
            if count and int(count) > 0:
                return int(count)
    except Exception:
        pass   # way 1 didn't work — try way 2

    # Way 2: read the follower count from the profile page's shared-link blurb,
    # which Instagram fills with something like "12.3M Followers, ...".
    try:
        resp = safe_get(f"https://www.instagram.com/{handle}/")
        if resp:
            soup = BeautifulSoup(resp.text, "lxml")
            meta = soup.find("meta", property="og:description")
            if meta:
                # Find the number just before the word "Follower".
                m = re.search(
                    r"([\d,\.]+\s*[KMB]?)\s*Follower",
                    meta.get("content", ""), re.IGNORECASE,
                )
                if m:
                    n = parse_count(m.group(1).replace(",", "").strip())
                    if n > 0:
                        return n
    except Exception:
        pass
    return None   # neither way worked


# Base address of the mixerno.space live-counter service — the same real-time
# data source the public "live subscriber count" pages (e.g. livecounts.io) are
# built on. We switched to it because scraping youtube.com's own HTML proved
# unreliable: a channel page embeds the subscriber counts of several
# *recommended* channels before the channel's own, so simple pattern-matching
# kept grabbing the wrong number (it read a suggested channel's 30M instead of
# the real 507M, for example). mixerno hands back the artist's actual current
# count directly, keyed by channel.
_MIXERNO_BASE = "https://mixerno.space/api/youtube-channel-counter"


def _yt_norm(s: str) -> str:
    # Strip case, spaces, and punctuation so "The Weeknd" == "theweeknd" and
    # "Wisp Music" == "wispmusic". Used to compare channel names to artist names.
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _mixerno_channel_subs(channel_id: str) -> Optional[int]:
    """Fetches a channel's live subscriber count from mixerno by its ID. Returns
    an int, or None if the channel can't be read. Used both to size up candidate
    channels while choosing the right one and to report the final figure.
    """
    resp = safe_get(f"{_MIXERNO_BASE}/user/{channel_id}")
    if not resp:
        return None
    try:
        j = resp.json()
        counts = j.get("counts", []) if isinstance(j, dict) else []
    except Exception:
        return None
    # "subscribers" is mixerno's real-time estimate; "apisubscribers" is YouTube's
    # own (rounded) number, kept as a backup if the live figure is missing.
    live = api = None
    for row in counts:
        if not isinstance(row, dict):        # guard odd/malformed rows in the payload
            continue
        if row.get("value") == "subscribers":
            live = row.get("count")
        elif row.get("value") == "apisubscribers":
            api = row.get("count")
    subs = live if isinstance(live, int) and live > 0 else api
    return subs if isinstance(subs, int) and subs > 0 else None


def _mixerno_youtube_channel_id(artist: str, handle: Optional[str] = None) -> Optional[str]:
    """Finds an artist's YouTube channel ID via mixerno, choosing the RIGHT channel
    among look-alikes. Returns the ID, or None if nothing confidently matches.

    The tricky cases this handles:
      - Big artists have a main channel (exact name) that is bigger than their
        separate "...VEVO" channel — so we must NOT prefer VEVO; we take the
        exact-name channel with the most subscribers (Taylor Swift 63M, not
        TaylorSwiftVEVO 25M).
      - A common name can belong to someone else entirely — searching "Wisp"
        returns a 5.8M YouTuber, while the musician's channel is "Wisp Music"
        (177k). The LLM-supplied handle ("wispmusic") tells the two apart, so if a
        candidate's name matches the handle we trust that over the bare name.
      - An obscure artist with no matching channel returns None (no wrong guess),
        rather than the unrelated top hit.
    """
    target = _yt_norm(artist)
    if not target:
        return None

    # Gather candidate channels from several searches: the plain name, the spaced-out
    # name collapsed (mixerno sometimes only finds a channel this way, e.g.
    # "HotlineTNT" surfaces "Hotline TNT - Topic" that "Hotline TNT" doesn't), and
    # "<name>music"/"<name>official" (which surface a musician the bare name misses).
    nospace  = re.sub(r"\s+", "", artist)
    queries  = [artist, nospace, f"{nospace}music", f"{nospace}official"]
    cands    = {}   # channel_id -> normalised channel name
    seen_q   = set()
    for q in queries:
        nq = _yt_norm(q)
        if not nq or nq in seen_q:
            continue
        seen_q.add(nq)
        resp = safe_get(f"{_MIXERNO_BASE}/search/{quote(q)}")
        if not resp:
            continue
        try:
            hits = resp.json().get("list", [])   # each hit: [name, thumbnail, channel_id]
        except Exception:
            continue
        for hit in hits[:8]:
            try:
                cands[hit[2]] = _yt_norm(hit[0])
            except (IndexError, TypeError):
                continue
    if not cands:
        return None

    # 1) Handle match — the surest disambiguator for a shared name. If a candidate's
    #    channel name equals the artist's handle, that's their own channel.
    hnorm = _yt_norm(str(handle).lstrip("@")) if handle else ""
    if len(hnorm) >= 4:
        for cid, nname in cands.items():
            if nname == hnorm:
                return cid

    # 2) Exact-name channels — pick the biggest (an artist's main channel outranks
    #    their VEVO/topic channels, and this is the right pick for most big artists).
    exacts = [cid for cid, nname in cands.items() if nname == target]
    if exacts:
        return max(exacts, key=lambda c: _mixerno_channel_subs(c) or 0)

    # 3) A "<name>music / official / vevo" channel (a clearly music-branded channel).
    for suffix in ("music", "official", "vevo", "tv"):
        for cid, nname in cands.items():
            if nname == target + suffix:
                return cid

    # 4) Last resort: a channel whose name starts with the artist's (4+ char guard
    #    so a very short name can't latch onto an unrelated longer channel).
    if len(target) >= 4:
        for cid, nname in cands.items():
            if nname.startswith(target):
                return cid
    return None   # nothing confident — better no number than the wrong one


def _scrape_youtube_subscribers(artist: str, handle: Optional[str] = None,
                                verbose: bool = False) -> Optional[int]:
    """Finds an artist's current YouTube subscriber count via the mixerno.space
    live-counter service. `handle` is the artist's YouTube handle from the LLM
    (used to find the right channel when the name alone is ambiguous). Returns the
    count, or None if the lookup fails at any step so callers can fall back.
    """
    # Step 1: turn the artist name (+ handle) into the right YouTube channel ID.
    channel_id = _mixerno_youtube_channel_id(artist, handle=handle)
    if not channel_id:
        if verbose:
            print("  +- YouTube (mixerno): no confident channel match")
        return None
    # Step 2: read that channel's live subscriber count.
    subs = _mixerno_channel_subs(channel_id)
    # Only accept a believable channel size (no channel exceeds ~1 billion; the
    # lower bound rejects zero/garbage readings).
    if isinstance(subs, int) and 1_000 < subs < 1_000_000_000:
        if verbose:
            print(f"  +- YouTube (mixerno): {fmt_count(subs)}  [{channel_id}]")
        return subs
    return None


def _scrape_tiktok_followers(handle: str) -> Optional[int]:
    """Finds how many followers a TikTok account has, by reading its profile page.
    """
    try:
        resp = safe_get(f"https://www.tiktok.com/@{handle}")
        if not resp:
            return None
        # Look for the follower count in the page.
        m = re.search(r'"followerCount"\s*:\s*(\d+)', resp.text)
        if m:
            n = int(m.group(1))
            if n > 0:
                return n
        # Older pages call it "fans" — try that as a backup.
        m = re.search(r'"fans"\s*:\s*"(\d+)"', resp.text)
        if m:
            n = int(m.group(1))
            if n > 0:
                return n
    except Exception:
        pass
    return None


# Social Blade pages are big, so a much shorter page is probably an error or
# blocked page, not a real profile, and we ignore it.
_SB_MIN_PAGE_LEN = 55_000


def _sb_extract(soup: BeautifulSoup, stat_keywords: list) -> str:
    """Pulls a follower or subscriber number off a Social Blade page by finding
    the number sitting next to a word like "followers".
    """
    pt = soup.get_text(" ")   # the whole page as plain text
    for kw in stat_keywords:
        # Find a number right after the word (e.g. "followers 1.2M").
        m = re.search(rf'{kw}\s*([\d,\.]+[MKB]?)', pt, re.IGNORECASE)
        if m:
            val = m.group(1).strip()
            if parse_count(val) > 10_000:   # ignore tiny numbers that aren't the real count
                return val
    return "N/A"


def _scrape_socialblade(artist: str, handles: dict) -> dict:
    """Looks up follower counts on Social Blade, a stats-tracking website, for
    YouTube, Instagram, TikTok, and Facebook all at once. This is our first
    source for follower numbers.
    """
    # If we don't have a real username, guess one from the artist's name with
    # spaces removed (e.g. "Dua Lipa" -> "dualipa").
    fallback_slug = artist.lower().replace(" ", "")

    # Helper: use the known username, or the guessed one.
    def _slug(platform):
        return handles.get(platform) or fallback_slug

    result = {
        "youtube_subscribers": "N/A",
        "instagram_followers": "N/A",
        "tiktok_followers":    "N/A",
        "facebook_likes":      "N/A",
    }
    yt_slug = _slug("youtube")
    # For each platform: the page to visit, and which figure to read from it.
    targets = [
        ("youtube",   f"c/{yt_slug}",
         {"youtube_subscribers": ["subscribers"]}),
        ("instagram", f"user/{_slug('instagram')}",
         {"instagram_followers": ["followers"]}),
        ("tiktok",    f"user/{_slug('tiktok')}",
         {"tiktok_followers": ["followers"]}),
        ("facebook",  f"page/{_slug('facebook')}",
         {"facebook_likes": ["likes"]}),
    ]
    for platform, path, field_map in targets:
        resp = safe_get(f"https://socialblade.com/{platform}/{path}")
        if resp and len(resp.text) >= _SB_MIN_PAGE_LEN:   # got a real, full page
            soup = BeautifulSoup(resp.text, "lxml")
            for f, keywords in field_map.items():
                if result.get(f, "N/A") == "N/A":         # only fill in if still blank
                    val = _sb_extract(soup, keywords)
                    if val != "N/A":
                        result[f] = val
        elif platform == "youtube" and handles.get("youtube"):
            # YouTube has a second address style; try it before giving up.
            resp2 = safe_get(f"https://socialblade.com/youtube/user/{yt_slug}")
            if resp2 and len(resp2.text) >= _SB_MIN_PAGE_LEN:
                soup2 = BeautifulSoup(resp2.text, "lxml")
                for f, keywords in field_map.items():
                    if result.get(f, "N/A") == "N/A":
                        val = _sb_extract(soup2, keywords)
                        if val != "N/A":
                            result[f] = val
        time.sleep(REQUEST_DELAY)   # polite pause between platforms
    return result


def _fill_social(client, artist: str, llm: dict, verbose: bool = False,
                 youtube_handle: str = None) -> dict:
    """Gets the artist's follower counts, trying three sources in turn so the
    numbers are as complete as possible: first Social Blade, then the platforms
    themselves for anything still missing, and finally the AI's best guess.

    `youtube_handle` is an optional manual override from the input CSV. It wins
    over the AI's guess and is what lets a user pin the right channel for an
    artist whose name is shared with a bigger channel (e.g. Wisp → "wispmusic").
    """
    # The usernames the AI gave us earlier, used to look up each platform. A
    # user-supplied YouTube handle takes priority over the AI's guess.
    handles = {
        "instagram": llm.get("_instagram_handle"),
        "youtube":   (youtube_handle or "").strip() or llm.get("_youtube_handle"),
        "tiktok":    llm.get("_tiktok_handle"),
        "facebook":  None,
    }

    # ── Tier 1: Social Blade ─────────────────────────────────────────────────
    if verbose:
        print("  +- Social Blade ...", end=" ", flush=True)
    sb = _scrape_socialblade(artist, handles)
    if verbose:
        ig = sb.get("instagram_followers", "N/A")
        yt = sb.get("youtube_subscribers", "N/A")
        print(f"ig={ig}  yt={yt}")

    # Social Blade gives counts as text ("1.2M"); turn them into plain numbers.
    def _sb_to_int(val):
        if val and val != "N/A":
            n = parse_count(val)
            return n if n > 0 else None
        return None

    social = {
        "instagram_followers": _sb_to_int(sb.get("instagram_followers")),
        "youtube_subscribers": _sb_to_int(sb.get("youtube_subscribers")),
        "tiktok_followers":    _sb_to_int(sb.get("tiktok_followers")),
        "facebook_likes":      _sb_to_int(sb.get("facebook_likes")),
    }

    # ── YouTube: trusted live count from mixerno.space ───────────────────────
    # YouTube carries a lot of weight downstream (a quarter of the Audience
    # Strength score), so its accuracy matters most. mixerno returns the artist's
    # real, current subscriber count, so we treat it as the authoritative source
    # and let it override whatever Social Blade read — Social Blade's YouTube
    # figure can be stale or blocked. If mixerno can't be reached we simply keep
    # the Social Blade value (or fall back to the AI's estimate in Tier 3 below).
    if verbose:
        print(f"  +- YouTube (mixerno) for '{artist}' ...", end=" ", flush=True)
    # Pass the LLM-supplied handle so an ambiguous name (e.g. "Wisp") resolves to
    # the artist's own channel rather than a same-named bigger channel.
    yt_live = _scrape_youtube_subscribers(artist, handle=handles.get("youtube"), verbose=verbose)
    if yt_live:
        social["youtube_subscribers"] = yt_live
    elif verbose:
        print("failed — keeping Social Blade / AI value")

    # ── Tier 2: go straight to each platform for anything still missing ──────
    if social["instagram_followers"] is None and handles.get("instagram"):
        if verbose:
            print(f"  +- Instagram direct (@{handles['instagram']}) ...", end=" ", flush=True)
        n = _scrape_instagram_followers(handles["instagram"])
        if n:
            social["instagram_followers"] = n
            if verbose:
                print(fmt_count(n))
        elif verbose:
            print("failed")

    # (YouTube is handled above by mixerno, so there is no Tier-2 step for it.)

    if social["tiktok_followers"] is None and handles.get("tiktok"):
        if verbose:
            print(f"  +- TikTok direct (@{handles['tiktok']}) ...", end=" ", flush=True)
        n = _scrape_tiktok_followers(handles["tiktok"])
        if n:
            social["tiktok_followers"] = n
            if verbose:
                print(fmt_count(n))
        elif verbose:
            print("failed")

    # ── Tier 3: the AI's estimates for anything still missing ────────────────
    still_missing = [f for f, v in social.items() if v is None]   # which counts are still blank
    if still_missing:
        # First reuse the AI estimates we already have — no new question needed.
        llm_map = {
            "instagram_followers": "_llm_instagram",
            "youtube_subscribers": "_llm_youtube",
            "tiktok_followers":    "_llm_tiktok",
            "facebook_likes":      "_llm_facebook",
        }
        groq_filled = []
        for fld in still_missing:
            v = llm.get(llm_map[fld])
            if v:
                social[fld] = v
                groq_filled.append(fld.split("_")[0])
        if groq_filled and verbose:
            print(f"  +- LLM fallback filled: {', '.join(groq_filled)}")

        # If any counts are still blank, ask the AI one more question, just about
        # the platforms still missing.
        still_missing2 = [f for f in still_missing if social[f] is None]
        if still_missing2 and client:
            try:
                platform_names = ", ".join(still_missing2)
                # Fill the backup question with the artist and the missing platforms.
                prompt = _SOCIAL_FALLBACK_PROMPT.format(
                    artist=artist, platforms=platform_names
                )
                resp = client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0, max_tokens=200,
                )
                raw  = resp.choices[0].message.content.strip()
                raw  = re.sub(r"^```[a-z]*\n?", "", raw)   # tidy up the reply
                raw  = re.sub(r"\n?```$",        "", raw)
                data = _json.loads(raw)
                filled2 = []
                for fld in still_missing2:
                    v = data.get(fld)
                    if v is not None and str(v).strip().lower() not in ("null", "none", ""):
                        try:
                            n = int(float(str(v).replace(",", "")))
                            if n > 0:
                                social[fld] = n
                                filled2.append(fld.split("_")[0])
                        except (ValueError, TypeError):
                            pass
                if filled2 and verbose:
                    print(f"  +- LLM 2nd-call filled: {', '.join(filled2)}")
            except Exception as e:
                if verbose:
                    print(f"  [!] LLM social fallback failed: {e}")

    return social


# ==============================================================================
# PUBLIC — single entry point
# ==============================================================================

def get_artist_data(
    artist_name:  str,
    venue:        str,
    concert_date: date,
    client       = None,
    verbose:      bool = False,
    youtube_handle: str = None,
) -> dict:
    """THE MAIN DOOR. Give it an artist, venue, and date, and it gathers every
    fact about the artist in one go and hands it all back in one package. This
    is the only function the rest of the program needs to call.

    It works like a project manager: it doesn't do the digging itself, it calls
    each helper above in turn — Spotify numbers, past listener numbers, news,
    the AI, Wikipedia, and search trends — and collects what they find.
    """
    # 1. Kworb — how popular the artist is on Spotify right now.
    if verbose:
        print("  +- Kworb (Spotify) ...", end=" ", flush=True)
    spotify = _scrape_kworb(artist_name, verbose=False)
    if verbose:
        print(spotify.get("spotify_monthly_listeners", "N/A"))

    # 1b. Last.fm audience fallback — if Kworb had no Spotify listener figure for
    #     this artist (common for small/mid acts that aren't on Kworb's top-artists
    #     chart), look their audience size up on Last.fm so it isn't treated as 0.
    kworb_found = spotify.get("spotify_monthly_listeners", "N/A") not in (None, "N/A", "")
    lastfm = None
    if not kworb_found:
        if verbose:
            print("  +- Kworb had no figure — trying Last.fm ...", end=" ", flush=True)
        lastfm = _scrape_lastfm_artist(artist_name, verbose=verbose)
    # A plain label of where the audience-size number ended up coming from, shown
    # in the report so a Last.fm fallback (or a total miss) is never hidden.
    if kworb_found:
        audience_source = "Spotify (Kworb)"
    elif lastfm:
        audience_source = "Last.fm (fallback)"
    else:
        audience_source = "Not found"

    # 2. Wayback — what the listener numbers were 15/30/60 days ago.
    kworb_history = _scrape_wayback_history(artist_name, verbose=verbose)

    # 3. Google News — recent press coverage and headlines.
    if verbose:
        print("  +- Google News ...", end=" ", flush=True)
    news = _scrape_news(artist_name, verbose=False)
    if verbose:
        print(f"{news['press_30d']} articles/30d")

    # 4. AI — one call for usernames, genre, career stage, album year, and
    #    backup follower estimates.
    if verbose:
        print("  +- LLM (handles + metadata) ...", end=" ", flush=True)
    llm = _get_llm_data(client, artist_name, venue, concert_date, verbose=False)
    if verbose:
        print(f"genre={llm.get('genre','?')}  stage={llm.get('career_stage','?')}")

    # 4b. Social media followers, using the three sources described in _fill_social.
    social = _fill_social(client, artist_name, llm, verbose=verbose,
                          youtube_handle=youtube_handle)

    # 5. Album year, from most trusted source down. MusicBrainz reads an
    #    official structured discography, Wikipedia is scraped from a page, and
    #    the AI is a memory-based guess — so we trust them in that order. Between
    #    the two grounded sources (MusicBrainz and Wikipedia) we take the more
    #    recent year, because a newer real release means a newer album and both
    #    have already been checked to be believable (1950..this year). The AI's
    #    year is used only when neither grounded source found anything.
    mb_year   = _musicbrainz_album_year(artist_name)
    wiki_year = _scrape_wiki_album_year(artist_name)
    llm_year  = llm.get("recent_album_year")
    if verbose:
        print(f"  +- Album year: MusicBrainz={mb_year}  Wikipedia={wiki_year}  AI={llm_year}")
    grounded = [y for y in (mb_year, wiki_year) if y]
    if grounded:
        album_year      = max(grounded)
        album_from_wiki = True      # a grounded source (MusicBrainz/Wikipedia), not the AI's guess
    else:
        album_year      = llm_year  # last resort — the AI's best guess
        album_from_wiki = False

    # 6. Trends — are searches for the artist rising or falling?
    if verbose:
        print("  +- Google Trends ...", end=" ", flush=True)
    trends = _scrape_google_trends(artist_name, verbose=False)
    if verbose:
        print(f"change={trends.get('change_pct', 0):+.1f}%")

    # 6b. Ticket demand intent — a step beyond plain search interest. Where step 6
    #     asks "are people curious about this artist?", this asks "are people
    #     searching to actually buy seats?" (tickets, tour, presale). That buying
    #     signal is the closest thing we have to real concert demand.
    if verbose:
        print("  +- Ticket demand ...", end=" ", flush=True)
    ticket_demand = _scrape_ticket_demand(artist_name, verbose=False)
    if verbose:
        print(f"intent={ticket_demand.get('intent_level', 0)} "
              f"({ticket_demand.get('change_pct', 0):+.1f}%)")

    # Finally, hand back one package with everything found, grouped by topic.
    return {
        # ── Spotify ────────────────────────────────────────────────
        "spotify_monthly_listeners": spotify.get("spotify_monthly_listeners", "N/A"),
        "spotify_daily_change":      spotify.get("spotify_daily_change",      "N/A"),
        "spotify_listener_rank":     spotify.get("spotify_listener_rank"),
        "spotify_peak_listeners":    spotify.get("spotify_peak_listeners",    "N/A"),
        "spotify_total_streams_B":   spotify.get("spotify_total_streams_B",   "N/A"),
        "_spotify_artist_id":        spotify.get("_spotify_artist_id"),
        # ── Audience-size fallback (Last.fm, used only when Kworb had nothing) ──
        "lastfm_listeners":          lastfm.get("lastfm_listeners") if lastfm else None,
        "lastfm_playcount":          lastfm.get("lastfm_playcount") if lastfm else None,
        "audience_source":           audience_source,   # Spotify (Kworb) / Last.fm (fallback) / Not found
        # ── Social media (SocialBlade → direct scrape → LLM) ─────────
        "instagram_followers":       social.get("instagram_followers"),
        "youtube_subscribers":       social.get("youtube_subscribers"),
        "tiktok_followers":          social.get("tiktok_followers"),
        "facebook_likes":            social.get("facebook_likes"),
        # ── Artist metadata ────────────────────────────────────────
        # Genre: the AI's answer if it has one, otherwise the artist's top Last.fm
        # tag (helps niche acts the AI doesn't recognise, e.g. "shoegaze").
        "genre":                     (llm.get("genre", "") or "").strip()
                                     or (lastfm.get("lastfm_tag", "") if lastfm else ""),
        "career_stage":              llm.get("career_stage", "Established"),
        "recent_album_year":         album_year,
        "_album_year_from_wiki":     album_from_wiki,
        # ── News ───────────────────────────────────────────────────
        "press_30d":         news.get("press_30d",       0),
        "press_7d":          news.get("press_7d",        0),
        "viral_flag":        news.get("viral_flag",      False),
        "press_score":       news.get("press_score",     0),
        "headlines":         news.get("headlines",       []),
        "news_texts":        news.get("texts",           []),
        "published_dates":   news.get("published_dates", []),
        "news_sources":      news.get("sources",         []),
        "news_links":        news.get("links",           []),
        # ── Trends ─────────────────────────────────────────────────
        # Two search signals: plain name-lookups (early curiosity) and ticket-term
        # searches (buying intent) — the latter is the closest thing to real demand.
        "trends":            trends,          # general name-search interest
        "ticket_demand":     ticket_demand,   # ticket/tour/presale search intent
        # ── Historical listeners ────────────────────────────────────
        "kworb_history":     kworb_history,
    }
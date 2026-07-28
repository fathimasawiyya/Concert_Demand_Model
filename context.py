"""context.py — the "where and when" of a concert.

This file gathers background about where and when a show happens, because that
affects ticket sales as much as who's playing. Give it a place and a date and it
finds the venue on the map, gets the weather for that day, and looks up how the
local economy is doing (jobs, income, and so on).

The main function to call is get_weather_and_economic_context().
"""

# Bring in ready-made tools we need.

import math                         # distance maths for the regional-access facet
import time                         # short pauses between API calls (polite + retry back-off)
from datetime import date          # lets us do date math, like "how many days until the show?"
from typing import Optional         # a label for a value that might be empty

import requests                     # fetches information from the internet

# Our own companion file. It holds the passwords for the weather and economic
# services, plus handy lookup tables for cities and states.
from data import WEATHERAPI_KEY, FRED_API_KEY, METRO_DATA, STATE_UNEMPLOYMENT, STATE_PAYROLL


# ==============================================================================
# STATE NAME -> ABBREVIATION MAP
# ==============================================================================
# Turns a full state name like "California" into its short code "CA". We need
# this because the map service gives full names but the economic service wants
# the short code.

_STATE_NAME_TO_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT",
    "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY", "District of Columbia": "DC",
}


# ==============================================================================
# CANADA — PROVINCE MAP + STATISTICS CANADA / BANK OF CANADA LOOKUPS
# ==============================================================================
# The US path above leans on FRED. Canada's equivalent regional figures come from
# Statistics Canada (the true FRED analog — it publishes unemployment, income and
# CPI right down to the province level), with the Bank of Canada as a national
# fallback. These tables mirror _STATE_NAME_TO_ABBR / STATE_UNEMPLOYMENT so the
# Canadian branch reads exactly like the US one.

# Full province name (as Nominatim returns it) -> its two-letter code.
_PROVINCE_NAME_TO_ABBR = {
    "Alberta": "AB", "British Columbia": "BC", "Manitoba": "MB",
    "New Brunswick": "NB", "Newfoundland and Labrador": "NL",
    "Nova Scotia": "NS", "Ontario": "ON", "Prince Edward Island": "PE",
    "Quebec": "QC", "Québec": "QC", "Saskatchewan": "SK",
    "Northwest Territories": "NT", "Nunavut": "NU", "Yukon": "YT",
}

# Statistics Canada VECTOR IDs for the seasonally-adjusted unemployment rate of
# each province (Labour Force Survey, table 14-10-0287, 15+ both genders). The
# territories aren't in the LFS SA table, so they fall back to the national figure.
CA_PROVINCE_UNEMPLOYMENT = {
    "NL": 2063004, "PE": 2063193, "NS": 2063382, "NB": 2063571,
    "QC": 2063760, "ON": 2063949, "MB": 2064138, "SK": 2064327,
    "AB": 2064516, "BC": 2064705,
}
# National fallbacks: Canada unemployment rate, and the Canada all-items Consumer
# Price Index (monthly — so a month-over-month change can be read the same way
# the US CPIAUCSL series is).
CA_NATIONAL_UNEMPLOYMENT = 2062815      # Canada;Unemployment rate;SA
CA_NATIONAL_CPI          = 41690973     # Canada;All-items CPI (monthly)
# Bank of Canada Valet series used only as a last-resort national CPI fallback if
# the StatCan CPI call fails — it's the same "Total CPI" index, so it's on the
# same scale as the StatCan one and keeps the change calculation consistent.
BOC_CPI_SERIES = "V41690973"


# ==============================================================================
# GEOCODING
# ==============================================================================

def geocode_location(location: str) -> dict:
    """Finds a place on the map from its name or ZIP code. We need this because
    the weather and economic services don't understand place names — they need
    exact map coordinates, which this looks up for us.
    """
    # If the user typed exactly 5 digits, treat it as a ZIP code (US-only format;
    # Canadian postal codes are alphanumeric, so this branch stays US). Otherwise
    # search across BOTH the US and Canada — that's what lets Canadian venues
    # resolve, where the old US-only search would fail or grab the wrong place.
    # addressdetails=1 asks Nominatim for a structured address so we can read the
    # country and, for Canada, the province.
    if location.strip().isdigit() and len(location.strip()) == 5:
        url = (
            "https://nominatim.openstreetmap.org/search"
            f"?postalcode={location.strip()}&country=US&format=json&addressdetails=1&limit=1"
        )
    else:
        url = (
            "https://nominatim.openstreetmap.org/search"
            f"?q={requests.utils.quote(location)}&format=json&addressdetails=1&limit=1&countrycodes=us,ca"
        )
    # Ask the map service for this place.
    resp = requests.get(
        url, headers={"User-Agent": "ConcertDemandAnalyzer/2.0"}, timeout=10, verify=False
    )
    resp.raise_for_status()
    results = resp.json()
    if not results:                  # the place wasn't recognized
        raise ValueError(f"Could not geocode: '{location}'")
    r          = results[0]                          # the best match
    display    = r.get("display_name", location)     # the full place name
    address    = r.get("address", {}) or {}          # structured parts (country, state…)
    # Which country are we in? Nominatim returns a 2-letter code ("us" / "ca"). We
    # default to "us" so anything unexpected keeps the original US behaviour.
    country    = (address.get("country_code") or "us").lower()

    state_abbr    = None    # US state code (used by the FRED path)
    province_abbr = None    # Canadian province code (used by the StatCan path)
    if country == "ca":
        # For Canada, the province is Nominatim's "state" field — map its full name
        # to a two-letter code for the StatCan lookup.
        province_abbr = _PROVINCE_NAME_TO_ABBR.get((address.get("state") or "").strip())
    else:
        # Pick out the US state from the full place name. Scan from the END, because
        # the state sits near the end of a Nominatim display ("…, city, county,
        # STATE, zip, country"). Scanning from the front lets a CITY that shares a
        # state's name win first — e.g. a Washington DC venue reads "…, Washington,
        # District of Columbia, …", where "Washington" would wrongly match WA before
        # DC is ever reached.
        for part in reversed(display.split(",")):
            if part.strip() in _STATE_NAME_TO_ABBR:
                state_abbr = _STATE_NAME_TO_ABBR[part.strip()]
                break
    # If this is a US city we have detailed local economic data for, remember it. We
    # match against just the CITY part (the first comma-separated component), not the
    # whole address — matching the full string risked a key like "washington"
    # latching onto a county/street elsewhere in the display name and attaching the
    # wrong metro's economics. (METRO_DATA is US-only, so this stays None for Canada.)
    city_part = display.split(",")[0].strip().lower()
    city_key  = next((k for k in METRO_DATA if k in city_part), None)
    # Hand back everything we found.
    return {
        "lat":           float(r["lat"]),
        "lon":           float(r["lon"]),
        "display_name":  display,
        "country":       country,          # "us" or "ca" — steers the economic source
        "state_abbr":    state_abbr,       # US only (None for Canada)
        "province_abbr": province_abbr,    # Canada only (None for the US)
        "city_key":      city_key,
    }


# ==============================================================================
# WEATHER
# ==============================================================================

# Weather services report conditions as numbers. This turns each number into
# plain words (like "Clear sky") so people see readable weather.
_WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Icy fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Slight showers", 81: "Moderate showers", 82: "Violent showers",
    95: "Thunderstorm", 96: "Thunderstorm w/ hail", 99: "Thunderstorm w/ heavy hail",
}


def _get_historical_weather(lat: float, lon: float, concert_date: date) -> dict:
    """Looks up the real weather that happened on a past concert date. For shows
    that already took place we use the actual recorded weather instead of a guess.
    """
    # Weather records take a few days to be published, so very recent dates aren't
    # available yet.
    days_ago = (date.today() - concert_date).days
    if days_ago < 3:
        return {
            "skip": True,
            "historical": True,
            "note": f"Concert was {days_ago} day(s) ago — archive data not yet available (2-5 day lag).",
        }

    # Ask the archive for that day's temperatures, rain, wind, and conditions.
    url    = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":  lat, "longitude": lon,
        "start_date": concert_date.isoformat(),
        "end_date":   concert_date.isoformat(),
        "daily": [
            "temperature_2m_max", "temperature_2m_min",
            "precipitation_sum", "precipitation_hours",
            "windspeed_10m_max", "weathercode",
        ],
        "temperature_unit":  "fahrenheit",
        "windspeed_unit":    "mph",
        "precipitation_unit": "inch",
        "timezone": "auto",
    }
    try:
        resp = requests.get(url, params=params, timeout=15, verify=False)
        resp.raise_for_status()
        daily  = resp.json().get("daily", {})     # the day-by-day weather figures
        times  = daily.get("time", [])            # the dates covered
        target = concert_date.isoformat()         # our concert date as text
        # Find our concert date among the results. If it isn't there (empty archive
        # response, or a gap in the data), skip rather than silently returning some
        # other day's weather labelled as this concert's.
        if target not in times:
            return {"skip": True, "historical": True,
                    "note": "Archive had no record for that date."}
        idx    = times.index(target)
        code   = daily.get("weathercode", [None])[idx]
        precip_hrs = daily.get("precipitation_hours", [None])[idx]
        # The archive gives hours of rain, not a chance of rain, so we estimate
        # the chance from how much of the day it rained.
        precip_prob = min(100, round((precip_hrs or 0) / 24 * 100)) if precip_hrs is not None else None
        # Hand back the day's actual weather.
        return {
            "source":               "Open-Meteo Archive (actual)",
            "weather_data_type":    "Actual (historical)",
            "historical":           True,
            "condition":            _WMO_CODES.get(code, "Unknown" if code is None else f"Code {code}"),
            "temp_high_f":          daily.get("temperature_2m_max",  [None])[idx],
            "temp_low_f":           daily.get("temperature_2m_min",  [None])[idx],
            "precip_inches":        daily.get("precipitation_sum",   [None])[idx],
            "precip_probability_pct": precip_prob,
            "max_wind_mph":         daily.get("windspeed_10m_max",   [None])[idx],
        }
    # If anything goes wrong, skip weather rather than stopping everything.
    except Exception as e:
        return {"skip": True, "historical": True, "error": f"Archive API failed: {e}"}


def get_weather(lat: float, lon: float, concert_date: date) -> dict:
    """Gets the best available weather for the concert date. It picks the right
    source depending on the date, because no single source works for every case:
    past shows use real recorded weather, shows in the next couple of weeks use a
    normal forecast, shows further out use the typical weather for that time of
    year, and shows very far off are skipped. This lets callers just ask once
    without worrying about which source to use.
    """
    # How many days from today the concert is. A negative number means it's past.
    days_ahead = (concert_date - date.today()).days
    if days_ahead < 0:
        # Past date: use the real recorded weather.
        return _get_historical_weather(lat, lon, concert_date)
    if days_ahead > 300:
        # Too far ahead to say anything useful.
        return {"skip": True, "note": f"Concert is {days_ahead} days away — beyond 300-day forecast limit."}

    # Up to ~15 days out: use a normal forecast. Open-Meteo returns 16 daily rows
    # covering today..today+15, so day 16 isn't in that window — anything past 15
    # falls through to the climate-average service below.
    if days_ahead <= 15:
        url    = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat, "longitude": lon,
            "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum",
                      "precipitation_probability_max", "windspeed_10m_max", "weathercode"],
            "temperature_unit": "fahrenheit", "windspeed_unit": "mph",
            "precipitation_unit": "inch", "timezone": "auto",
            "forecast_days": min(days_ahead + 1, 16),
        }
        resp  = requests.get(url, params=params, timeout=10, verify=False)
        resp.raise_for_status()
        daily  = resp.json().get("daily", {})     # the day-by-day forecast figures
        times  = daily.get("time", [])            # the dates the forecast covers
        target = concert_date.isoformat()         # our concert date as text
        # Find our concert date in the forecast. If it isn't covered, skip rather
        # than silently grabbing the last day's forecast (the old "else -1" bug).
        if target not in times:
            return {"skip": True, "note": "Forecast did not cover the concert date."}
        idx    = times.index(target)
        code   = daily.get("weathercode", [None])[idx]
        # Hand back the forecast for our day.
        return {
            "source":               "Open-Meteo",
            "weather_data_type":    "Forecast",
            "condition":            _WMO_CODES.get(code, "Unknown" if code is None else f"Code {code}"),
            "temp_high_f":          daily.get("temperature_2m_max",          [None])[idx],
            "temp_low_f":           daily.get("temperature_2m_min",          [None])[idx],
            "precip_inches":        daily.get("precipitation_sum",           [None])[idx],
            "precip_probability_pct": daily.get("precipitation_probability_max", [None])[idx],
            "max_wind_mph":         daily.get("windspeed_10m_max",           [None])[idx],
        }

    # The date is too far off for a real forecast, so we ask a different service
    # for the typical weather at that place and time of year.
    url    = "http://api.weatherapi.com/v1/future.json"
    params = {"key": WEATHERAPI_KEY, "q": f"{lat},{lon}", "dt": concert_date.isoformat()}
    resp   = requests.get(url, params=params, timeout=10, verify=False)
    if resp.status_code != 200:      # anything but "OK" means trouble
        # Mark it "skip" like every other failure path, so the scorer treats a failed
        # lookup as "no weather data" (neutral) rather than reading the default
        # 72°F / 0% precip and handing out a bogus "pleasant weather" demand boost.
        return {"skip": True, "error": f"WeatherAPI {resp.status_code}"}
    # WeatherAPI can return HTTP 200 with an {"error": ...} body or an empty forecast
    # (e.g. date outside its allowed window, or quota hit), so dig out the day safely
    # and skip rather than crash if the expected shape isn't there.
    try:
        day = resp.json()["forecast"]["forecastday"][0]["day"]     # the day we asked about
    except (KeyError, IndexError, TypeError, ValueError):
        return {"skip": True, "note": "WeatherAPI returned no usable forecast for that date."}
    precip_in = day.get("totalprecip_in") or 0                     # expected rainfall in inches
    # Prefer the service's own chance-of-rain; only if it doesn't give one do we
    # estimate the chance from how much rain is expected.
    precip_prob = day.get("daily_chance_of_rain")
    if precip_prob is None:
        if   precip_in >= 1.0:  precip_prob = 80
        elif precip_in >= 0.3:  precip_prob = 50
        elif precip_in >= 0.1:  precip_prob = 30
        elif precip_in > 0:     precip_prob = 15
        else:                   precip_prob = 5
    # Hand back the typical weather, labeled as an average.
    return {
        "source":               "WeatherAPI.com",
        "weather_data_type":    "Climate Average",
        "condition":            day["condition"]["text"],
        "temp_high_f":          day["maxtemp_f"],
        "temp_low_f":           day["mintemp_f"],
        "precip_inches":        precip_in,
        "precip_probability_pct": precip_prob,
        "max_wind_mph":         day.get("maxwind_mph"),
    }


# ==============================================================================
# FRED ECONOMIC INDICATORS
# ==============================================================================
# FRED is the Federal Reserve's free public database of US economic figures. The
# functions below pull those numbers to gauge how healthy the local economy is
# around the concert.


def _fetch_fred(series_id: str, label: str, limit: int = 2) -> dict:
    """Gets the latest reading for one economic figure from FRED, plus the one
    before it so we can see whether it went up or down.
    """
    # Ask for the two most recent readings, newest first.
    url    = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id, "api_key": FRED_API_KEY,
        "file_type": "json", "sort_order": "desc", "limit": limit,
    }
    try:
        resp = requests.get(url, params=params, timeout=10, verify=False)
        resp.raise_for_status()
        obs = resp.json().get("observations", [])    # the readings returned
        # FRED marks a missing observation with the literal string "." — treat that
        # (and blanks) as no value so it never flows downstream as a fake reading.
        def _clean(v):
            return None if (v is None or str(v).strip() in (".", "")) else v
        if obs:
            # The newest reading, plus the previous one if we have it.
            return {
                "label":      label,
                "series_id":  series_id,
                "value":      _clean(obs[0].get("value")),
                "date":       obs[0].get("date"),
                "prev_value": _clean(obs[1].get("value")) if len(obs) > 1 else None,
            }
        return {"label": label, "series_id": series_id, "error": "No observations."}
    except Exception as e:
        # If the lookup fails, note the problem instead of crashing.
        return {"label": label, "series_id": series_id, "error": str(e)}


def _cascade_fred(options: list) -> dict:
    """Tries several sources in order and keeps the first that works: the local
    city figure first, then the state, then the national one. We need this
    because not every city reports every figure, so we fall back to a broader
    area rather than end up with nothing.
    """
    # Try each source, most local first.
    r = {"error": "no options given"}
    for series_id, label, level in options:
        r = _fetch_fred(series_id, label)
        if "error" not in r:         # first one that works wins
            r["level"] = level       # remember which area it came from
            return r
    # None worked. Return the last (broadest) attempt's result as-is — no point
    # re-fetching the series that just failed for the same reason. It carries an
    # "error" and no value, which downstream handles gracefully.
    if options:
        r["level"] = options[-1][2]
    return r


def get_economic_indicators(city_key: Optional[str], state_abbr: Optional[str]) -> dict:
    """Gathers a full set of local economic figures for the concert area —
    unemployment, income, jobs, cost of living, and how confident and free-
    spending people feel. Together these show how much spare money locals have,
    which affects how many tickets they'll buy.
    """
    # Detailed local data for this city, if we recognize it; otherwise we'll lean
    # on state and national figures.
    metro      = METRO_DATA.get(city_key) if city_key else None
    # A readable name for labels.
    city_title = city_key.title() if city_key else (state_abbr or "Unknown")
    results    = {}                  # collects each figure's result

    # --- UNEMPLOYMENT ---
    opts = []
    # List the city, state, and national sources so the most local one available
    # gets used.
    if metro and metro.get("unemployment"):
        opts.append((metro["unemployment"], f"Unemployment — {city_title} Metro", "metro"))
    if state_abbr and state_abbr in STATE_UNEMPLOYMENT:
        opts.append((STATE_UNEMPLOYMENT[state_abbr], f"Unemployment — {state_abbr} State", "state"))
    opts.append(("UNRATE", "Unemployment — National", "national"))
    results["unemployment"] = _cascade_fred(opts)

    # --- INCOME PER PERSON ---
    opts = []
    if metro and metro.get("income"):
        opts.append((metro["income"], f"Per Capita Income — {city_title}", "metro"))
    opts.append(("A792RC0A052NBEA", "Per Capita Income — National", "national"))
    results["income"] = _cascade_fred(opts)

    # --- NUMBER OF JOBS ---
    opts = []
    if metro and metro.get("payroll"):
        opts.append((metro["payroll"], f"Nonfarm Payroll — {city_title} (k)", "metro"))
    if state_abbr and state_abbr in STATE_PAYROLL:
        opts.append((STATE_PAYROLL[state_abbr], f"Nonfarm Payroll — {state_abbr} (k)", "state"))
    opts.append(("PAYEMS", "Nonfarm Payroll — National (k)", "national"))
    results["payroll"] = _cascade_fred(opts)

    # --- TYPICAL HOUSEHOLD INCOME ---
    opts = []
    if metro and metro.get("median_hhi"):
        # Tagged "county" (not "metro") because FRED's median-household-income
        # series are published at the county level, unlike the other metro figures.
        opts.append((metro["median_hhi"], f"Median HH Income — {city_title}", "county"))
    opts.append(("MEHOINUSA646N", "Median HH Income — National", "national"))
    results["median_hhi"] = _cascade_fred(opts)

    # --- COST OF LIVING ---
    opts = []
    if metro and metro.get("cpi"):
        opts.append((metro["cpi"], f"CPI — {city_title}", "metro"))
    opts.append(("CPIAUCSL", "CPI — National", "national"))
    results["cpi"] = _cascade_fred(opts)

    # These last two are only published nationally.
    # How optimistic people feel about the economy. Note: UMCSENT is the University
    # of Michigan Consumer *Sentiment* index (a close cousin of, but not the same as,
    # the Conference Board's Consumer Confidence) — labelled accurately here. The
    # result dict key stays "consumer_confidence" because the rest of the program
    # reads it under that name.
    results["consumer_confidence"] = _fetch_fred("UMCSENT", "Consumer Sentiment (UMich) — National")
    results["consumer_confidence"]["level"] = "national"
    # How much people are spending.
    results["pce"] = _fetch_fred("PCE", "PCE — National")
    results["pce"]["level"] = "national"

    # Hand back all the figures together.
    return results


# ==============================================================================
# STATISTICS CANADA + BANK OF CANADA  (the Canadian economic path)
# ==============================================================================
# Everything above is the US path (FRED). The functions below are its Canadian
# twin: same idea, same result shape, so the rest of the program can't tell which
# country a figure came from. Statistics Canada is the primary source (it has the
# regional unemployment/CPI the model needs); the Bank of Canada is a national
# fallback. StatCan is generous on rate limits (25 requests/sec per IP), so the
# concern here isn't being throttled — it's just being polite and resilient: we
# retry with a growing pause on a hiccup, and cache each figure for the run so
# every venue in the same province doesn't re-fetch the identical number.

_STATCAN_WDS   = "https://www150.statcan.gc.ca/t1/wds/rest"
_BOC_VALET     = "https://www.bankofcanada.ca/valet"
_STATCAN_DELAY = 0.4              # a small polite pause between StatCan calls (secs)
_CA_ECON_CACHE: dict = {}        # per-run cache of {vector_or_series -> result dict}


def _fetch_statcan(vector_id: int, label: str, attempts: int = 3) -> dict:
    """Gets the latest reading for one Statistics Canada vector, plus the previous
    one so we can see whether it rose or fell — the exact same (value, prev_value)
    shape _fetch_fred returns. Retries with a growing pause if StatCan is briefly
    slow or flaky, and caches the answer for the rest of the run.
    """
    cache_key = f"sc:{vector_id}"
    if cache_key in _CA_ECON_CACHE:
        return _CA_ECON_CACHE[cache_key]

    url   = f"{_STATCAN_WDS}/getDataFromVectorsAndLatestNPeriods"
    body  = [{"vectorId": vector_id, "latestN": 2}]   # newest two readings
    delay = 3.0                                        # wait after a failure; doubles
    result = {"label": label, "series_id": f"v{vector_id}", "error": "not fetched"}
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.post(url, json=body,
                                 headers={"Content-Type": "application/json"},
                                 timeout=20, verify=False)
            resp.raise_for_status()
            obj = resp.json()[0].get("object", {})
            # StatCan returns the readings oldest-first, so the LAST point is newest.
            pts = obj.get("vectorDataPoint", [])
            if pts:
                newest = pts[-1]
                prev   = pts[-2] if len(pts) > 1 else {}
                result = {
                    "label":      label,
                    "series_id":  f"v{vector_id}",
                    "value":      newest.get("value"),
                    "date":       newest.get("refPer"),
                    "prev_value": prev.get("value"),
                }
            else:
                result = {"label": label, "series_id": f"v{vector_id}",
                          "error": "No observations."}
            break
        except Exception as e:
            result = {"label": label, "series_id": f"v{vector_id}", "error": str(e)}
            if attempt < attempts:
                time.sleep(delay)
                delay *= 2       # back off further before trying again
    _CA_ECON_CACHE[cache_key] = result
    time.sleep(_STATCAN_DELAY)   # polite gap before whatever call comes next
    return result


def _fetch_boc(series: str, label: str, attempts: int = 2) -> dict:
    """Gets the latest reading (and the one before) for a Bank of Canada Valet
    series — the national fallback used when a StatCan call fails. Same result
    shape as the other fetchers so callers don't need to special-case it.
    """
    cache_key = f"boc:{series}"
    if cache_key in _CA_ECON_CACHE:
        return _CA_ECON_CACHE[cache_key]

    url    = f"{_BOC_VALET}/observations/{series}/json?recent=2"
    delay  = 3.0
    result = {"label": label, "series_id": series, "error": "not fetched"}
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(url, timeout=15, verify=False)
            resp.raise_for_status()
            obs = resp.json().get("observations", [])   # oldest-first
            if obs:
                newest = obs[-1].get(series, {})
                prev   = obs[-2].get(series, {}) if len(obs) > 1 else {}
                result = {
                    "label":      label,
                    "series_id":  series,
                    "value":      newest.get("v"),
                    "date":       obs[-1].get("d"),
                    "prev_value": prev.get("v"),
                }
            else:
                result = {"label": label, "series_id": series, "error": "No observations."}
            break
        except Exception as e:
            result = {"label": label, "series_id": series, "error": str(e)}
            if attempt < attempts:
                time.sleep(delay)
                delay *= 2
    _CA_ECON_CACHE[cache_key] = result
    return result


def _cascade_statcan(options: list) -> dict:
    """Tries several sources in order and keeps the first that works — the local
    (province) figure first, then the national one, then a Bank of Canada national
    fallback. Same idea as _cascade_fred, so the Canadian path falls back to a
    broader area rather than ending up with nothing. Each option is
    (kind, id, label, level) where kind is "sc" (StatCan vector) or "boc" (Valet).
    """
    r = {"error": "no options given"}
    for kind, ident, label, level in options:
        r = _fetch_statcan(ident, label) if kind == "sc" else _fetch_boc(ident, label)
        if "error" not in r:          # first one that works wins
            r["level"] = level        # remember which area/source it came from
            return r
    # None worked — return the last attempt (it carries an "error" and no value,
    # which downstream handles gracefully), tagged with its level for the report.
    if options:
        r["level"] = options[-1][3]
    return r


def get_economic_indicators_ca(province_abbr) -> dict:
    """The Canadian twin of get_economic_indicators. Returns the SAME dict shape
    (unemployment / cpi / consumer_confidence, each with value + prev_value +
    level) so metrics.py and the report treat it identically to the US figures.

    What the demand model actually reads is unemployment and CPI, so those are the
    two we source for real: unemployment at the province level (falling back to
    national), and CPI nationally (Canada's CPI change is close to uniform across
    provinces, and the model only uses the CHANGE, so the national monthly series
    is the right, current choice — with the Bank of Canada as a further fallback).
    Consumer confidence has no free Canadian equivalent, so it's left as a neutral
    placeholder (no value) — metrics.py then treats it as the neutral middle and
    applies no confidence-based nudge, rather than inventing a number.
    """
    results = {}
    pv = (province_abbr or "").upper()

    # --- UNEMPLOYMENT --- province first, then Canada-wide.
    opts = []
    if pv in CA_PROVINCE_UNEMPLOYMENT:
        opts.append(("sc", CA_PROVINCE_UNEMPLOYMENT[pv], f"Unemployment — {pv} (StatCan)", "province"))
    opts.append(("sc", CA_NATIONAL_UNEMPLOYMENT, "Unemployment — Canada (StatCan)", "national"))
    results["unemployment"] = _cascade_statcan(opts)

    # --- COST OF LIVING (CPI) --- national StatCan, then Bank of Canada fallback.
    results["cpi"] = _cascade_statcan([
        ("sc",  CA_NATIONAL_CPI, "CPI — Canada (StatCan)",     "national"),
        ("boc", BOC_CPI_SERIES,  "CPI — Canada (Bank of Canada)", "national"),
    ])

    # --- CONSUMER CONFIDENCE --- no free Canadian source; leave neutral (no value).
    results["consumer_confidence"] = {
        "label": "Consumer Confidence — Canada (no free source; neutral)",
        "value": None, "prev_value": None, "level": "national",
    }
    return results


# ==============================================================================
# TRAVEL & TOURISM  (three facets for the Tourism & Access index)
# ==============================================================================
# The economic figures above assume the audience lives locally. But a great venue
# in a small city near big metros — or in a destination like Vegas or Orlando —
# draws people who TRAVEL in. These helpers gather three facets that capture that:
#   1. Tourism orientation — how tourism-heavy the state economy is (FRED Leisure &
#      Hospitality employment share, anchored to the national average).
#   2. Regional access — how many major metros sit within driving range.
#   3. Lodging capacity — how many hotels are near the venue (Geoapify).
# Here we only fetch the RAW readings; the 0-1 norms, blended index and demand
# nudge are computed in metrics.py, so all the scoring lives in one place.

# Major US metros as (lat, lon, size-weight) for the regional-access facet. The
# weight is a rough population tier — tier-1 (>7M) = 1.0, tier-2 (~3-7M) = 0.7,
# tier-3 (~1-3M) = 0.45 — so being near several big markets counts for more than
# being near one mid-size one, even when the venue's own town is small.
_MAJOR_METROS = [
    (40.71, -74.01, 1.00), (34.05, -118.24, 1.00), (41.88, -87.63, 1.00),   # NYC, LA, Chicago
    (32.78,  -96.80, 0.70), (29.76, -95.37, 0.70), (38.90, -77.04, 0.70),   # Dallas, Houston, DC
    (25.76,  -80.19, 0.70), (39.95, -75.17, 0.70), (33.75, -84.39, 0.70),   # Miami, Philadelphia, Atlanta
    (42.36,  -71.06, 0.70), (33.45, -112.07, 0.70), (37.77, -122.42, 0.70), # Boston, Phoenix, SF
    (42.33,  -83.05, 0.70), (47.61, -122.33, 0.70), (44.98, -93.27, 0.70),  # Detroit, Seattle, Minneapolis
    (30.27,  -97.74, 0.45), (36.16, -86.78, 0.45), (39.29, -76.61, 0.45),   # Austin, Nashville, Baltimore
    (39.74, -104.99, 0.45), (45.52, -122.68, 0.45), (36.17, -115.14, 0.45), # Denver, Portland, Las Vegas
    (28.54,  -81.38, 0.45), (35.23, -80.84, 0.45), (38.58, -121.49, 0.45),  # Orlando, Charlotte, Sacramento
    (29.42,  -98.49, 0.45), (32.72, -117.16, 0.45), (27.95, -82.46, 0.45),  # San Antonio, San Diego, Tampa
    (39.10,  -84.51, 0.45), (40.44, -79.996, 0.45), (38.63, -90.20, 0.45),  # Cincinnati, Pittsburgh, St. Louis
    # Major Canadian metros, so Canadian venues get a real regional-access reading
    # too (without these, a show near Toronto or Montreal would wrongly score ~0).
    (43.65,  -79.38, 1.00), (45.50, -73.57, 0.70), (49.28, -123.12, 0.70),  # Toronto, Montreal, Vancouver
    (51.05, -114.07, 0.45), (53.55, -113.49, 0.45), (45.42,  -75.70, 0.45), # Calgary, Edmonton, Ottawa
    (49.90,  -97.14, 0.45), (46.81, -71.21, 0.45), (43.26,  -79.87, 0.45),  # Winnipeg, Quebec City, Hamilton
]
_ACCESS_RADIUS_KM = 160.0   # ~100 miles / a ~2-hour drive — the catchment we count

# The national Leisure & Hospitality employment share, used by metrics.py as the
# "average" (0.5) anchor for the orientation facet. Fetched once per run.
_NATIONAL_LH_SHARE = None
_LH_SHARE_FALLBACK = 0.1066            # ~ recent USLAH / PAYEMS, used if the fetch fails
_STATE_LH_CACHE: dict = {}             # per-run cache of state L&H share, by state abbr


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    # Great-circle distance between two lat/lon points, in kilometres.
    R = 6371.0
    p = math.pi / 180.0
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def _regional_access(lat: Optional[float], lon: Optional[float]) -> Optional[float]:
    # Distance- and size-weighted sum of the major metros within driving range:
    # each nearby metro adds (its size-weight) x (how close it is). A venue between
    # several big cities scores high; an isolated one scores ~0. None without coords.
    if lat is None or lon is None:
        return None
    raw = 0.0
    for mlat, mlon, w in _MAJOR_METROS:
        d = _haversine_km(lat, lon, mlat, mlon)
        if d <= _ACCESS_RADIUS_KM:
            raw += w * (1 - d / _ACCESS_RADIUS_KM)
    return round(raw, 3)


def _lh_share_from(lah: dict, tot: dict) -> Optional[float]:
    # Turn two FRED readings (Leisure & Hospitality employment, total nonfarm) into
    # a share, rejecting anything outside a sane 2-50% band as a bad/absent reading.
    try:
        s = float(lah["value"]) / float(tot["value"])
        return s if 0.02 < s < 0.5 else None
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _national_lh_share() -> float:
    # National L&H share, fetched once and cached; falls back to a constant if FRED
    # is unreachable so the orientation facet always has an anchor to compare to.
    global _NATIONAL_LH_SHARE
    if _NATIONAL_LH_SHARE is not None:
        return _NATIONAL_LH_SHARE
    share = _lh_share_from(_fetch_fred("USLAH", "L&H — National"),
                           _fetch_fred("PAYEMS", "Total Nonfarm — National"))
    _NATIONAL_LH_SHARE = share if share is not None else _LH_SHARE_FALLBACK
    return _NATIONAL_LH_SHARE


def _state_lh_share(state_abbr: Optional[str]) -> Optional[float]:
    # State L&H share (Leisure & Hospitality / total nonfarm), e.g. Nevada ~22% vs a
    # ~11% national norm. Cached per state per run. None when we can't get it.
    if not state_abbr:
        return None
    st = state_abbr.upper()
    if st in _STATE_LH_CACHE:
        return _STATE_LH_CACHE[st]
    share = _lh_share_from(_fetch_fred(f"{st}LEIH", f"L&H — {st}"),
                           _fetch_fred(f"{st}NA", f"Total Nonfarm — {st}"))
    _STATE_LH_CACHE[st] = share
    return share


def get_tourism_context(location_info: Optional[dict], verbose: bool = False) -> Optional[dict]:
    """Gathers the RAW readings for the three Tourism & Access facets — state L&H
    share (orientation), nearby-metro access, and hotel count (lodging) — for one
    venue. Returns None when there's no location to place, and leaves any single
    facet as None when its source fails, so metrics.py can fall back to a neutral
    placeholder for just that facet instead of penalising the whole score.
    """
    if not location_info:
        return None
    lat   = location_info.get("lat")
    lon   = location_info.get("lon")
    state = location_info.get("state_abbr")
    # Imported here (not at module top) to avoid a circular import with data.py.
    from data import _geoapify_hotel_count
    if verbose:
        print("  +- Tourism & access ...", end=" ", flush=True)
    share  = _state_lh_share(state)
    access = _regional_access(lat, lon)
    hotels = _geoapify_hotel_count(lat, lon)
    if verbose:
        print(f"L&H={f'{share*100:.1f}%' if share is not None else 'na'}  "
              f"access={access if access is not None else 'na'}  "
              f"hotels={hotels if hotels is not None else 'na'}")
    return {
        "orientation_share": share,
        "national_share":    _national_lh_share(),
        "access_raw":        access,
        "lodging_count":     hotels,
    }


# ==============================================================================
# PUBLIC WRAPPER
# ==============================================================================

def get_weather_and_economic_context(
    concert_loc:  Optional[str],
    concert_date: date,
    verbose:      bool = False,
) -> dict:
    """The main function to call. Give it a concert location and date and it does
    the three steps in order: find the venue on the map, get the weather for that
    day, and pull the local economic figures, then returns them all together. If
    no location is given, everything comes back empty since there's nothing to
    look up. Turn on "verbose" to print progress as it works.
    """
    # Start empty and fill in as each step succeeds.
    location_info = None
    weather       = None
    indicators    = None

    # No location means nothing to look up, so return early.
    if not concert_loc:
        return {"location_info": None, "weather": None, "indicators": None, "tourism": None}

    # STEP 1 of 3 — Find the venue on the map.
    if verbose:
        print(f"  +- Geocoding '{concert_loc}' ...", end=" ", flush=True)
    try:
        location_info = geocode_location(concert_loc)
        if verbose:
            print(location_info.get("display_name", "ok")[:60])
    except Exception as e:
        # Without a location we can't get weather or economics either, so stop.
        if verbose:
            print(f"failed — {e}")
        return {"location_info": None, "weather": None, "indicators": None, "tourism": None}

    # STEP 2 of 3 — Get the weather for the concert date (which source depends on
    # how far off the date is — forecast, climate average, or historical actuals).
    if verbose:
        print("  +- Weather ...", end=" ", flush=True)
    try:
        weather = get_weather(location_info["lat"], location_info["lon"], concert_date)
        if verbose:
            if weather.get("skip"):
                print(weather.get("note", "skipped"))
            else:
                print(weather.get("condition", "ok"))
    except Exception as e:
        # Weather is nice to have — if it fails, keep going without it.
        weather = {"skip": True, "note": str(e)}
        if verbose:
            print("failed")

    # STEP 3 of 3 — Pull the local economic figures. Which source we use depends on
    # the country the venue is in: FRED for the US, Statistics Canada (with a Bank of
    # Canada fallback) for Canada. Both return the same-shaped dict, so everything
    # downstream is country-blind.
    country  = (location_info.get("country") or "us").lower()
    src_name = "Statistics Canada" if country == "ca" else "FRED"
    if verbose:
        print(f"  +- {src_name} economic indicators ...", end=" ", flush=True)
    try:
        if country == "ca":
            indicators = get_economic_indicators_ca(location_info.get("province_abbr"))
        else:
            indicators = get_economic_indicators(
                location_info.get("city_key"),
                location_info.get("state_abbr"),
            )
        if verbose:
            unemp = indicators.get("unemployment", {}).get("value", "?")
            level = indicators.get("unemployment", {}).get("level", "?")
            print(f"done  (unemployment={unemp}% [{level}])")
    except Exception as e:
        # As with weather, a failure here isn't fatal — we just skip it.
        if verbose:
            print(f"failed — {e}")

    # STEP 4 of 4 — Travel & tourism facets (state tourism orientation, regional
    # access to big metros, and local lodging capacity). Best-effort: any facet
    # that fails comes back None and is treated as neutral downstream.
    tourism = get_tourism_context(location_info, verbose=verbose)

    # Return everything we gathered.
    return {
        "location_info": location_info,
        "weather":       weather,
        "indicators":    indicators,
        "tourism":       tourism,
    }
"""metrics.py — the scoring brain of the Concert Ticket Demand Analyzer.

This file takes the facts already collected about an artist and turns them
into easy-to-read scores: how popular they are, whether they're rising or
fading, how strong their fanbase is, and the headline number everyone cares
about — how likely this concert is to sell out.
"""

import math
from dataclasses import dataclass
from datetime import date
from typing import Optional

# A few shared helpers borrowed from data.py so both files behave the same way.
from data import parse_count, _safe_float, SentimentResult


# ==============================================================================
# REFERENCE CEILINGS
# ==============================================================================
# The biggest follower/listener numbers any artist on Earth could realistically
# have. We compare an artist against these, so only true global superstars come
# close to a perfect score.

SPOTIFY_LISTENER_CEILING = 100_000_000     # about the top of Spotify monthly listeners
# Last.fm's "listeners" run on a much smaller scale than Spotify monthly listeners
# (the biggest artists sit around 6-8M), so the audience-size fallback normalises
# against this separate ceiling rather than the Spotify one.
LASTFM_LISTENER_CEILING  = 8_000_000


# ==============================================================================
# SHARED HELPERS
# ==============================================================================

def _log_norm(value: float, ceiling: float) -> float:
    # Turns a big follower or listener count into a fair 0-to-1 score, so that
    # mid-size artists still stand apart instead of all looking tiny next to
    # the global superstars.
    if value <= 0:
        return 0.0
    return min(1.0, math.log10(value + 1) / math.log10(ceiling))


def _clamp(value: float, lo: float, hi: float, ndigits: Optional[int] = None) -> float:
    # Keeps a number inside [lo, hi] (and rounds it if asked). Replaces the
    # round(max(lo, min(hi, x)), n) pattern that appears all over the scoring.
    v = max(lo, min(hi, value))
    return round(v, ndigits) if ndigits is not None else v


def _band(value: float, thresholds: list, default):
    # Maps a number to the first label whose cutoff it clears, checked high to
    # low. `thresholds` is (cutoff, label) pairs in descending order; returns
    # `default` when the value clears none. Replaces the long if/elif ladders
    # that turn a score into a word or tier.
    for cutoff, label in thresholds:
        if value >= cutoff:
            return label
    return default


# ==============================================================================
# METRIC INPUTS — every number the momentum math needs, kept in one place
# ==============================================================================

@dataclass
class MetricInputs:
    # Only the figures the momentum maths actually reads. These feed the
    # listeners-per-day velocity that the Trajectory score uses; nothing else.
    monthly_listeners:      int   = 0        # Spotify (or Last.fm) listeners right now
    listeners_today:        int   = 0        # same figure, used as "today's" value
    daily_listener_change:  float = 0.0      # how much that number moved in the last day
    # The listener count ~30 days ago (only filled in when we have a past figure to
    # compare against), used to measure growth over that window.
    listeners_30d_ago:  Optional[int] = None


# ==============================================================================
# LOW-LEVEL HELPERS  (small reusable pieces)
# ==============================================================================

# Cutoff→label tables for _band(): a score gets the label of the first cutoff it
# clears, top down. Kept as named constants (rather than inline) so the thresholds
# live in one readable place and the two band functions below stay a single line.
_POPULARITY_BANDS = [(80, "Superstar"), (60, "Major"), (40, "Rising"), (20, "Developing")]
_SENTIMENT_CATS   = [(80, "Very Positive"), (60, "Positive"), (40, "Neutral"), (20, "Negative")]


def _popularity_band(score: float) -> str:
    # Turns a popularity number into a friendly word (e.g. "Superstar").
    return _band(score, _POPULARITY_BANDS, "Emerging")


def _net_sentiment_category(score: float) -> str:
    # Turns a sentiment number into a plain word for how the press feels.
    return _band(score, _SENTIMENT_CATS, "Very Negative")


def _compute_artist_metrics(inp: MetricInputs) -> dict:
    # Works out the artist's momentum: the average listeners gained (or lost) per
    # day over roughly the last 30 days. The rising/fading Trajectory score reads
    # this "30d" figure to smooth out a single noisy day. It's None when we have no
    # ~30-day-old count to compare against (e.g. an artist's first run), and in that
    # case Trajectory falls back to today's raw daily change.
    today   = inp.listeners_today or inp.monthly_listeners
    ago     = inp.listeners_30d_ago
    vel_30d = (today - ago) / 30 if (ago is not None and ago > 0) else None
    return {"velocity": {"30d": round(vel_30d) if vel_30d is not None else None}}


# ==============================================================================
# INDIVIDUAL SCORE FUNCTIONS  — each produces one piece of the final report
# ==============================================================================

def _spotify_stickiness(spotify: dict) -> float:
    # Turns an artist's Spotify rank (1 = most-listened on Earth) into a
    # "staying power" score. This matters because standing among all other
    # artists says more about lasting appeal than a raw listener count.
    rank = spotify.get("spotify_listener_rank")
    if rank and isinstance(rank, int) and rank > 0:
        s = max(0.15, 0.70 - (math.log(rank) / math.log(500)) * 0.55)
        return min(1.0, s / 0.6)

    # No Spotify rank (a Kworb-less small/mid artist). Rather than a blind 0.5
    # guess, derive staying power from Last.fm PLAYS-PER-LISTENER — how many times,
    # on average, each listener has played the artist. A high ratio means devoted,
    # repeat listening (real staying power); a low one means casual/one-off play.
    #
    # Normalisation: real ratios run from ~10 (casual/new act) to ~600+ (a
    # deep-catalogue superstar with a devoted base — e.g. Taylor Swift ≈ 620,
    # Hotline TNT ≈ 23). The relationship is heavy-tailed, so we map it on a LOG
    # scale between a floor of 5 (→ 0.0) and a ceiling of 500 plays/listener (→ 1.0),
    # which lands typical engaged acts around the middle, roughly comparable to the
    # ~0.25–1.0 range the rank-based branch above produces.
    lf_listeners = parse_count(spotify.get("lastfm_listeners", "0"))
    lf_plays     = parse_count(spotify.get("lastfm_playcount", "0"))
    if lf_listeners > 0 and lf_plays > 0:
        ratio = lf_plays / lf_listeners
        return _clamp((math.log10(ratio) - math.log10(5.0)) /
                      (math.log10(500.0) - math.log10(5.0)), 0.0, 1.0)

    return 0.5   # genuinely no data on this artist — neutral middle, last resort


def _score_popularity(spotify: dict, social: dict, news: dict,
                      trends: dict = None, ticket_demand: dict = None,
                      verbose: bool = False) -> dict:
    # Gives an overall 0-100 "how big and well-known is this artist" score.
    # It blends their streaming audience, social following, press coverage,
    # general search interest, and — the signal that matters most for a concert —
    # how much people are searching with real buying intent (tickets, tour,
    # presale). Raw streaming scale already stands in for staying power, so we no
    # longer lean on a separate Spotify-rank "stickiness" term here.
    # Audience size on a 0-1 scale. We prefer the Spotify figure; if it's missing
    # (a small/mid artist Kworb doesn't list), we fall back to the Last.fm listener
    # count, normalised against Last.fm's own smaller ceiling so the scales stay fair.
    sp_listeners = parse_count(spotify.get("spotify_monthly_listeners", "0"))
    lf_listeners = parse_count(spotify.get("lastfm_listeners", "0"))
    if sp_listeners > 0:
        listener_norm = _log_norm(sp_listeners, SPOTIFY_LISTENER_CEILING)
    elif lf_listeners > 0:
        listener_norm = _log_norm(lf_listeners, LASTFM_LISTENER_CEILING)
    else:
        listener_norm = 0.0

    platform_ceilings = {
        "instagram_followers": 650_000_000, "youtube_subscribers": 320_000_000,
        "tiktok_followers":    200_000_000, "facebook_likes":      200_000_000,
    }
    platform_weights = {
        "instagram_followers": 0.35, "youtube_subscribers": 0.30,
        "tiktok_followers":    0.25, "facebook_likes":      0.10,
    }

    # Per-platform 0-1 norm. A real follower count is log-normalised against the
    # platform's ceiling; a MISSING one (nothing scraped and no LLM estimate) falls
    # back to a neutral 0.5 — the "average" placeholder, exactly like the Google
    # Trends gap-fill above — so a data hole is scored as average rather than as a
    # hard zero that quietly penalises the artist. This fills the SCORE only: the
    # follower count shown in the report stays blank, so we never invent a number
    # on the page. (Demand Confidence still counts only the platforms we really
    # found, so a gap-filled artist is scored fairly yet still reads low-confidence.)
    def _platform_norm(field, ceiling):
        count = parse_count(social.get(field, "0"))
        return _log_norm(count, ceiling) if count > 0 else 0.5

    # Blend the four platforms into one number, leaning on the ones that matter
    # most for concert demand.
    social_norm = sum(platform_weights[f] * _platform_norm(f, ceiling)
                      for f, ceiling in platform_ceilings.items())

    # Press visibility — how much the news is talking about them, already turned
    # into a 0-100 score upstream, so here we just put it back on a 0-1 scale.
    press_norm = news.get("press_score", 0) / 100.0

    # General search interest — plain curiosity about the artist on Google Trends
    # (are people looking them up more this week than last?). We read the value
    # only when it came from real data; when the source is a neutral default we
    # fall back to the middle (0.5) rather than punish an artist for a data gap
    # we couldn't fill. The same neutral-middle rule is used for ticket intent.
    trends = trends or {}
    if trends.get("_source") and trends.get("_source") != "default":
        search_norm = _clamp(trends.get("this_week", 50.0) / 100.0, 0.0, 1.0)
    else:
        search_norm = 0.5

    # Ticket / concert demand intent — searches like "<artist> tickets / tour /
    # presale". This is the point of the tool: not who's famous, but who has
    # active concert-buying interest right now. The number is already a 0-100
    # "where does this week sit in the artist's own year" percentile (100 = at
    # their yearly peak, e.g. a live presale), so dividing by 100 gives our 0-1
    # share directly. Neutral middle (0.5 = a typical week) when data is missing.
    ticket_demand = ticket_demand or {}
    if ticket_demand.get("_source") and ticket_demand.get("_source") != "default":
        # Default 50.0 (→ 0.5) if a real payload somehow lacks the value, so a
        # malformed reading still reads as a neutral middle, not a punishing zero.
        ticket_norm = _clamp(ticket_demand.get("intent_level", 50.0) / 100.0, 0.0, 1.0)
    else:
        ticket_norm = 0.5

    # Blend the five ingredients. Streaming audience leads (35%) because it's the
    # steadiest measure of reach; ticket intent is next (20%) since buying signals
    # matter most for a concert; social (20%), then search interest (15%) and
    # press (10%) round it out. The weights sum to 1.0, so the result stays 0-100.
    raw_score  = (0.35 * listener_norm + 0.20 * social_norm + 0.10 * press_norm
                  + 0.15 * search_norm + 0.20 * ticket_norm)
    popularity = _clamp(raw_score * 100, 0.0, 100.0, 1)
    pop_band   = _popularity_band(popularity)

    # A record of how much each ingredient added, so a reader can see why the
    # score came out where it did.
    breakdown = {
        "listeners_pts":       round(0.35 * listener_norm * 100, 1),
        "social_pts":          round(0.20 * social_norm   * 100, 1),
        "press_pts":           round(0.10 * press_norm    * 100, 1),
        "search_interest_pts": round(0.15 * search_norm   * 100, 1),
        "ticket_intent_pts":   round(0.20 * ticket_norm   * 100, 1),
    }
    if verbose:
        print(f"  Popularity {popularity:.1f}/100  [{pop_band}]")
    return {"popularity_score": popularity, "popularity_band": pop_band, "_breakdown": breakdown}


def _score_net_sentiment(nlp_result: SentimentResult, verbose: bool = False) -> dict:
    # Gives a 0-100 score for how positive the news is about this artist, after
    # docking points for any scandal or controversy. It matters because a good
    # public mood helps ticket sales and bad press hurts them.
    penalty  = nlp_result.controversy_score * 2.0
    net_sent = _clamp(nlp_result.net_sentiment - penalty, 0.0, 100.0, 1)
    sent_cat = _net_sentiment_category(net_sent)
    if verbose:
        print(f"  Net Sentiment {net_sent:.1f}/100  [{sent_cat}]")
    return {
        "net_sentiment_score":    net_sent,
        "net_sentiment_category": sent_cat,
        "positive_pct":           nlp_result.positive_pct,
        "negative_pct":           nlp_result.negative_pct,
        "neutral_pct":            nlp_result.neutral_pct,
        "controversy_score":      nlp_result.controversy_score,
        "sentiment_category":     nlp_result.sentiment_category,
        "sentiment_summary":      nlp_result.summary_text,
    }


def _score_trajectory(spotify: dict, news: dict, trends: dict = None,
                      smoothed_daily_change: Optional[float] = None,
                      verbose: bool = False) -> dict:
    # Gives a score from -10 (fading fast) to +10 (surging) for whether the
    # artist's momentum is rising or falling right now. It looks at whether their
    # listeners are growing, whether news coverage is picking up, whether they
    # went viral, and whether online search interest is climbing.
    #
    # Audience size for the "% change" denominator: Spotify listeners if we have
    # them, otherwise the Last.fm count (so a small artist's percentage move is
    # measured against their real audience, not treated as 1).
    _sp = parse_count(spotify.get("spotify_monthly_listeners", "0"))
    _lf = parse_count(spotify.get("lastfm_listeners", "0"))
    listeners = max(_sp if _sp > 0 else _lf, 1)

    # Prefer a multi-day average when we have it; a single day is too noisy.
    raw_daily = _safe_float(
        str(spotify.get("spotify_daily_change", "0")).replace(",", "").replace("+", "").strip(),
        0.0,
    )
    daily_signal = smoothed_daily_change if smoothed_daily_change is not None else raw_daily

    # We measure listener change as a share of the artist's size, not a raw
    # number, so a big star isn't wrongly called "fading" over a normal daily dip.
    pct_change = daily_signal / listeners

    # The listener trend is just one additive clue among four — no separate "cap"
    # step overrides the others (so the clues below always add up to the score
    # shown, and the report never displays a number its own maths can't explain).
    # To keep a real decline from being masked by a press/viral spike, the DOWN
    # side is allowed to pull harder than the UP side (a genuine slide should be
    # able to dominate). But that extra downward pull is only unlocked when we can
    # TRUST the drop: we need a smoothed multi-day trend (not one noisy day) on a
    # big-enough audience. For a tiny artist, or when all we have is a single day,
    # a 1% wobble is often just jitter — so there we keep the gentler ±4.5 floor
    # and never slam them to the bottom on noise.
    have_reliable_trend = (smoothed_daily_change is not None) and (listeners >= 250_000)
    decline_floor = -9.0 if have_reliable_trend else -4.5
    # Each clue is rounded to 1 dp up front, to the SAME precision as the final
    # score below — so the four numbers shown in the breakdown always add up exactly
    # to the score shown (no "clues sum to -2.18 but score reads -2.2" drift).
    spotify_clue  = round(_clamp(pct_change * 900.0, decline_floor, 4.5), 1)

    # Is news coverage picking up this week compared with the month's usual pace?
    p30        = max(news.get("press_30d", 0), 1)
    p7         = news.get("press_7d", 0)
    ratio      = (p7 / p30) * (30 / 7)
    press_clue = round(_clamp((ratio - 1.0) * 2.0, -2.0, 2.0), 1)
    viral_clue = 2.0 if news.get("viral_flag") else 0.0

    # Only count online search interest when we actually have real data for it.
    trends_clue = 0.0
    if trends and trends.get("_source") != "default":
        trends_clue = round(_clamp(trends.get("change_pct", 0.0) / 25.0, -2.0, 2.0), 1)

    # The score is simply the four (already-rounded) clues added up and kept within
    # -10..+10. Because there's no override, the label always matches the number it
    # bands to, and the breakdown always reconciles to the score.
    trajectory = _clamp(spotify_clue + press_clue + viral_clue + trends_clue, -10.0, 10.0, 1)
    label = _band(trajectory, [(3, "Surging"), (0.5, "Rising"),
                               (-0.5, "Stable"), (-3, "Declining")], "Fading")

    if verbose:
        print(f"  Trajectory {trajectory:+.1f}/10  [{label}]")
    return {
        "trajectory_score": trajectory,
        "trajectory_label": label,
        "_breakdown": {
            # Clues are already rounded to 1 dp above, so they add up to the score.
            "spotify_clue":  spotify_clue,
            "press_clue":    press_clue,
            "viral_clue":    viral_clue,
            "trends_clue":   trends_clue,
            "press_ratio":   round(ratio,      2),
            "pct_change":    round(pct_change, 5),
            "decline_floor": decline_floor,      # -9 when the drop is trusted, else -4.5
        },
    }


def _score_audience_strength(social: dict, spotify: dict,
                             verbose: bool = False) -> dict:
    # Gives a 0-100 score for how strong and committed an artist's audience is —
    # not raw size (that's Popularity), but staying power plus devoted following
    # and breadth of presence. This one score replaces the old, overlapping
    # Engagement and Fanbase Strength scores, which both leaned on the same
    # Spotify staying-power figure. It blends three distinct things:
    #   - staying power (Spotify rank), the strongest single loyalty signal;
    #   - committed following on YouTube and TikTok, where a follow means more
    #     than a passing like;
    #   - breadth, i.e. how many platforms they show up on at all.
    # Press and viral activity are deliberately left out here because they are
    # already captured by Popularity and Trajectory respectively.
    stickiness = _spotify_stickiness(spotify)

    # YouTube / TikTok committed-following norms. As in Popularity, a platform with
    # no real count is treated as a neutral 0.5 rather than 0, so a scraping gap
    # doesn't masquerade as "no following". Score-only — the shown count stays blank.
    def _platform_norm(field, ceiling):
        count = parse_count(social.get(field, "0"))
        return _log_norm(count, ceiling) if count > 0 else 0.5

    youtube_norm = _platform_norm("youtube_subscribers", 320_000_000)
    tiktok_norm  = _platform_norm("tiktok_followers",    200_000_000)

    platform_counts = [
        parse_count(social.get("instagram_followers", "0")),
        parse_count(social.get("youtube_subscribers",  "0")),
        parse_count(social.get("tiktok_followers",     "0")),
        parse_count(social.get("facebook_likes",       "0")),
    ]
    active_platforms = sum(1 for c in platform_counts if c > 0)
    # Breadth = how many platforms they're visibly on. A real count of ≥1 is genuine
    # signal, so we use it as-is; but when we found NONE at all, a hard 0 would
    # re-introduce the very data-gap penalty we just removed from the two norms
    # above, so a total blackout falls back to the neutral 0.5. (A partial profile
    # keeps its true, smaller breadth — real evidence of a narrow presence counts.)
    breadth = (active_platforms / 4.0) if active_platforms > 0 else 0.5
    raw      = (0.40 * stickiness + 0.25 * youtube_norm
                + 0.20 * tiktok_norm + 0.15 * breadth)
    strength = _clamp(raw * 100, 0.0, 100.0, 1)
    if verbose:
        print(f"  Audience Strength {strength:.1f}/100")
    return {"audience_strength_score": strength,
            "_breakdown": {
                "staying_power":   round(0.40 * stickiness   * 100, 1),
                "youtube_pts":     round(0.25 * youtube_norm * 100, 1),
                "tiktok_pts":      round(0.20 * tiktok_norm  * 100, 1),
                "breadth_pts":     round(0.15 * breadth      * 100, 1),
                "active_platforms": active_platforms,
            }}


# ==============================================================================
# MARKET COMPETITION  (genre-aware, cross-artist demand nudge)
# ==============================================================================
# When several concerts in the same city fall in the same few days, they compete
# for the same night-out spend — and two shows in the SAME genre compete hardest,
# because they chase the very same fans. These helpers turn that into a small
# negative nudge on the demand score. The counting (which show rivals which) is
# done by the caller once every artist's city and genre are known; here we only
# provide the genre-family test and the penalty formula.

# Raw LLM genre strings grouped into the families that draw the same live crowd.
_GENRE_FAMILIES = {
    "pop": "pop", "dance-pop": "pop", "electropop": "pop", "synth-pop": "pop",
    "art pop": "pop",
    "hip-hop": "hip-hop", "hip hop": "hip-hop", "rap": "hip-hop", "trap": "hip-hop",
    "drill": "hip-hop",
    "r&b": "r&b", "rnb": "r&b", "soul": "r&b", "neo-soul": "r&b",
    "rock": "rock", "alt-rock": "rock", "alternative": "rock", "punk": "rock",
    "metal": "rock", "hard rock": "rock", "indie rock": "rock", "grunge": "rock",
    "country": "country", "americana": "country", "folk": "country",
    "bluegrass": "country",
    "latin": "latin", "reggaeton": "latin", "regional mexican": "latin",
    "bachata": "latin",
    "edm": "electronic", "electronic": "electronic", "house": "electronic",
    "techno": "electronic", "dance": "electronic", "dubstep": "electronic",
    "trance": "electronic",
    "indie": "indie", "indie pop": "indie", "bedroom pop": "indie",
}


def _genre_family(genre: str) -> Optional[str]:
    # Map a raw genre string to its family. Unknown/blank → None, so an unknown
    # genre is never counted as a same-genre rival (no match we can't justify);
    # an unrecognised-but-present genre falls back to its own normalised name, so
    # two identically-named niche genres still match each other.
    g = (genre or "").strip().lower()
    if not g:
        return None
    return _GENRE_FAMILIES.get(g, g)


def same_genre_family(genre_a: str, genre_b: str) -> bool:
    # True only when both genres are known AND land in the same family.
    fa, fb = _genre_family(genre_a), _genre_family(genre_b)
    return fa is not None and fb is not None and fa == fb


def competition_adjustment(different_genre_count: int,
                           similar_genre_count: int) -> float:
    # Turn a count of competing shows (same city, same few-day window, in this
    # batch) into a small negative demand nudge. A different-genre rival costs
    # -0.10; a same-genre rival costs -0.20, because it fights for the very same
    # audience. The total is capped at -0.3 when only different-genre rivals exist,
    # and the cap rises to -0.5 as soon as ANY same-genre rival is present. The
    # result is never positive — competition can only dampen demand.
    penalty = -(0.10 * max(0, different_genre_count)
                + 0.20 * max(0, similar_genre_count))
    cap = -0.5 if similar_genre_count > 0 else -0.3
    return round(_clamp(penalty, cap, 0.0), 2)


def _demand_outlook(score: float) -> str:
    # The plain-English verdict banded from the 1-10 demand score. Pulled out so
    # the competition post-adjustment relabels a revised score exactly the way the
    # original scoring did — one definition, no drift.
    if score < 5:       return "LOW DEMAND RISK"
    elif score <= 6.5:  return "MODERATE"
    else:               return "LIKELY SELL OUT"


def _score_overall_demand(llm: dict, spotify: dict, social: dict, news: dict,
                          nlp_result: SentimentResult,
                          trajectory_score: float = 0.0,
                          net_sentiment_score: float = 50.0,
                          indicators: dict = None, weather: dict = None,
                          competition_adjustment: float = 0.0,
                          tourism_adjustment: float = 0.0,
                          verbose: bool = False) -> dict:
    # The headline 1-to-10 score and the whole point of the tool: how likely this
    # concert is to sell well. It starts from five basics — audience size, how
    # recent their last album is, how much press they're getting, their career
    # stage and genre, and how scandal-free they are — then nudges the result up
    # or down for momentum, public mood, the local economy, and concert-day
    # weather. If there's barely any data to go on, the score is pulled down so
    # we don't sound sure about a sell-out we can hardly see.

    # Audience size — the first demand ingredient, because a bigger streaming
    # audience means more people who might buy a ticket. We prefer Spotify monthly
    # listeners; when that's missing we fall back to the Last.fm listener count,
    # scored against Last.fm-scale thresholds (roughly a tenth of Spotify's) so a
    # small/mid artist gets a fair band instead of the bottom score by default.
    sp_listeners = parse_count(spotify.get("spotify_monthly_listeners", "0"))
    lf_listeners = parse_count(spotify.get("lastfm_listeners", "0"))
    if sp_listeners > 0:
        d_social = _band(sp_listeners, [(50_000_000, 9), (15_000_000, 7),
                                        (3_000_000, 5), (500_000, 3)], 1)
    elif lf_listeners > 0:
        d_social = _band(lf_listeners, [(4_000_000, 9), (1_000_000, 7),
                                        (250_000, 5), (50_000, 3)], 1)
    else:
        d_social = 1

    # How recent their last album is (a fresh release drives ticket demand).
    _raw_album = llm.get("recent_album_year")
    album_year_known = False
    try:
        album_year = int(_raw_album) if _raw_album is not None else None
        if album_year is not None and album_year > 1950:
            album_year_known = True
    except (ValueError, TypeError):
        album_year = None
    current_year = date.today().year
    if not album_year_known:
        d_album = 5                     # unknown, so a neutral middle score
    else:
        years_ago = current_year - album_year
        if years_ago <= 1:   d_album = 9
        elif years_ago <= 2: d_album = 7
        elif years_ago <= 3: d_album = 5
        elif years_ago <= 5: d_album = 3
        else:                d_album = 1

    # How much press coverage they're getting (articles in the last 30 days) —
    # a demand ingredient because heavy coverage keeps a tour top-of-mind and
    # nudges people to buy.
    p30 = news.get("press_30d", 0)
    d_mkt = _band(p30, [(80, 9), (40, 7), (15, 5), (5, 3)], 1)

    # Career stage plus whether they're in a genre that draws big live crowds.
    career_stage    = llm.get("career_stage", "Emerging")
    genre           = (llm.get("genre", "") or "").lower()
    dominant_genres = ["pop", "hip-hop", "hip hop", "rap", "latin", "r&b", "rnb", "dance"]
    is_dominant     = any(g in genre for g in dominant_genres)   # genres that pull big live crowds
    # Ordered by seniority so the score rises with career stage. Each stage is
    # handled explicitly so both columns (dominant / non-dominant genre) stay
    # monotonic: Coldstart < Emerging < Mid-Tier < Established < Top Sellers.
    # The else catches "Coldstart" and any unknown stage at the lowest floor.
    if career_stage == "Top Sellers" and is_dominant:    d_genre = 9
    elif career_stage == "Top Sellers":                  d_genre = 8
    elif career_stage == "Established" and is_dominant:  d_genre = 7
    elif career_stage == "Established":                  d_genre = 6
    elif career_stage == "Mid-Tier" and is_dominant:     d_genre = 6
    elif career_stage == "Mid-Tier":                     d_genre = 4
    elif career_stage == "Emerging" and is_dominant:     d_genre = 5
    elif career_stage == "Emerging":                     d_genre = 3
    elif career_stage == "Coldstart" and is_dominant:    d_genre = 3
    else:                                                d_genre = 2

    # How scandal-free they are (heavy scandal coverage lowers demand). Important:
    # a clean "scandal-free" score is only earned when we ACTUALLY had coverage to
    # read. If we found no articles at all, we have nothing to judge — so instead of
    # rewarding the artist the top "squeaky clean" 8 (which would let a no-data
    # artist look better than they've earned), we give a neutral 6. Absence of
    # scandal-news isn't evidence of good behaviour when we never saw any news.
    c_score = nlp_result.controversy_score
    if nlp_result.article_count == 0:
        d_contro = 6                       # no coverage to judge — stay neutral
    elif c_score <= 2: d_contro = 8
    elif c_score <= 5: d_contro = 6
    else:              d_contro = 3

    # Average the five basics into the starting demand, before real-world nudges.
    base_demand = (d_social + d_album + d_mkt + d_genre + d_contro) / 5.0

    # A rising, well-liked artist gets a small lift; a fading, disliked one a dip.
    trajectory_adjustment = _clamp(trajectory_score / 20.0, -0.5, 0.5, 2)
    sentiment_adjustment  = _clamp((net_sentiment_score - 50) / 100.0, -0.5, 0.5, 2)

    # A healthier local economy means more spare money for tickets.
    economic_adjustment = 0.0
    if indicators:
        # `or {}` (not just a .get default) because a failed upstream fetch can set
        # the key present-but-None — ".get('value')" on None would crash.
        cc       = indicators.get("consumer_confidence") or {}
        conf_val = _safe_float(cc.get("value", 70), 70)
        if conf_val >= 80:   economic_adjustment += 0.3
        elif conf_val <= 50: economic_adjustment -= 0.3

        unemp_val = _safe_float((indicators.get("unemployment") or {}).get("value", 4), 4)
        if unemp_val <= 4.0:   economic_adjustment += 0.2   # more people working means more spending
        elif unemp_val >= 6.0: economic_adjustment -= 0.2

        cpi = indicators.get("cpi") or {}
        try:
            cpi_change = _safe_float(cpi.get("value", 0)) - _safe_float(cpi.get("prev_value", 0))
            if cpi_change > 1.0:  economic_adjustment -= 0.2   # rising prices squeeze budgets
            elif cpi_change < 0:  economic_adjustment += 0.1
        except Exception:
            pass

    # Nice concert-day weather helps turnout; storms or extreme heat hurt it.
    weather_adjustment = 0.0
    # Require no "skip"/"error": a failed lookup must score neutral, never fall through
    # to a default and earn the pleasant-weather bonus. Also treat an individually
    # missing reading (a non-skip forecast/archive row whose temp or precip came back
    # null) as absent (None) instead of defaulting it into the "nice day" band — so a
    # null temperature can't win the +0.2 bonus on data we never actually had.
    if weather and not weather.get("skip") and not weather.get("error"):
        high_f      = _safe_float(weather.get("temp_high_f"),           None)
        precip_prob = _safe_float(weather.get("precip_probability_pct"), None)
        if precip_prob is not None:
            if precip_prob >= 60:   weather_adjustment -= 0.3     # likely rain
            elif precip_prob >= 30: weather_adjustment -= 0.1
        if high_f is not None and high_f >= 95:
            weather_adjustment -= 0.2                              # dangerously hot
        elif high_f is not None and high_f <= 25:
            weather_adjustment -= 0.2                              # freezing
        elif (high_f is not None and precip_prob is not None
              and 65 <= high_f <= 85 and precip_prob < 30):
            weather_adjustment += 0.2                              # pleasant weather, slight boost

    # If we found almost no data, pull the score down so we don't overstate it.
    evidence_penalty = -0.5 if (p30 == 0 and nlp_result.article_count < 5) else 0.0

    # Add everything up and keep it within 1 to 10. `competition_adjustment` is
    # 0.0 in the normal scoring pass; the real cross-artist value is folded in
    # later by set_competition (once every show's city and genre are known).
    # `tourism_adjustment` is the travel-&-tourism nudge, already computed for this
    # venue. Including both in the sum here keeps a single demand formula.
    overall_demand = round(
        max(1.0, min(10.0,
            base_demand + trajectory_adjustment + sentiment_adjustment
            + economic_adjustment + weather_adjustment + evidence_penalty
            + competition_adjustment + tourism_adjustment)), 2
    )

    outlook = _demand_outlook(overall_demand)

    if verbose:
        print(f"  Overall Demand {overall_demand:.2f}/10  [{outlook}]")
        print(f"    social={d_social}  album={d_album}  marketing={d_mkt}  "
              f"genre={d_genre}  controversy={d_contro}  base={base_demand:.2f}")
        extra = []
        if trajectory_adjustment != 0: extra.append(f"traj={trajectory_adjustment:+.2f}")
        if sentiment_adjustment  != 0: extra.append(f"sent={sentiment_adjustment:+.2f}")
        if economic_adjustment   != 0: extra.append(f"econ={economic_adjustment:+.2f}")
        if weather_adjustment    != 0: extra.append(f"weather={weather_adjustment:+.2f}")
        if competition_adjustment != 0: extra.append(f"comp={competition_adjustment:+.2f}")
        if tourism_adjustment    != 0: extra.append(f"tourism={tourism_adjustment:+.2f}")
        if evidence_penalty      != 0: extra.append(f"evidence={evidence_penalty:+.2f}")
        if extra:
            print("    " + "  ".join(extra))

    return {
        "overall_demand_score":   overall_demand,
        "demand_outlook":         outlook,
        "album_year_known":       album_year_known,
        "demand_score_breakdown": {
            "social_media":       d_social,
            "album_release":      d_album,
            "marketing":          d_mkt,
            "genre_legacy":       d_genre,
            "controversy_demand": d_contro,
        },
        "adjustments": {
            "trajectory_adjustment": round(trajectory_adjustment, 2),
            "sentiment_adjustment":  round(sentiment_adjustment,  2),
            "economic_adjustment":   round(economic_adjustment,   2),
            "weather_adjustment":    round(weather_adjustment,    2),
            "competition_adjustment": round(competition_adjustment, 2),
            "tourism_adjustment":    round(tourism_adjustment,    2),
            "evidence_penalty":      round(evidence_penalty,      2),
            "base_demand":           round(base_demand,           2),
        },
    }


def set_competition(scores: dict, competition_adjustment: float) -> None:
    # Fold a market-competition nudge into an already-computed demand result, in
    # place. Called from main() after scoring, once every artist's city and genre
    # are known and same-city/same-week rivals can be counted across the batch.
    #
    # Overall demand is just base_demand plus every adjustment term, and all of
    # those terms live in scores["adjustments"] — so we re-sum that dict rather than
    # re-hardcode the formula here. That keeps this in step with
    # _score_overall_demand (any future adjustment is picked up automatically) and
    # matches the Internal Calculations "Points Check". We only ever call this with
    # a non-zero nudge, so an uncontested artist keeps the exact score the original
    # formula produced.
    adj = scores.get("adjustments")
    if not adj:
        return
    adj["competition_adjustment"] = round(competition_adjustment, 2)
    total = sum(v for v in adj.values() if isinstance(v, (int, float)))
    overall = round(_clamp(total, 1.0, 10.0), 2)
    scores["overall_demand_score"] = overall
    scores["demand_outlook"] = _demand_outlook(overall)


def _build_metric_inputs(spotify: dict, history=None,
                         artist: str = "", kworb_history: dict = None) -> MetricInputs:
    # Gathers the few figures the momentum math needs into one place: today's
    # listener count and daily change, plus, when we have them, past listener
    # counts so we can measure how the artist has grown over time.
    #
    # Audience basis: Spotify monthly listeners when we have them. For a small/mid
    # artist Kworb doesn't list, we instead track their Last.fm listener count over
    # time — so they still get a real momentum reading (from Last.fm growth) instead
    # of a permanently flat trajectory. The two are never mixed: in Last.fm mode we
    # read only the Last.fm history, and we ignore Kworb's Spotify back-history.
    sp_listeners = parse_count(spotify.get("spotify_monthly_listeners", "0"))
    lf_listeners = parse_count(spotify.get("lastfm_listeners", "0"))
    use_lastfm   = sp_listeners <= 0 and lf_listeners > 0

    listeners = lf_listeners if use_lastfm else sp_listeners
    # Last.fm gives no daily figure, so in Last.fm mode "today's move" comes purely
    # from the day-over-day history below; in Spotify mode we seed it with Kworb's
    # daily change.
    daily = 0.0 if use_lastfm else _safe_float(spotify.get("spotify_daily_change", "0"), 0.0)

    inp = MetricInputs(
        monthly_listeners     = listeners,
        listeners_today       = listeners,
        daily_listener_change = daily,
    )

    # If we've saved a ~30-day-old figure for this artist, look it up — from the
    # matching series (Last.fm history in Last.fm mode, else Spotify).
    if history is not None and artist:
        if use_lastfm:
            inp.listeners_30d_ago = history.lastfm_listeners_days_ago(artist, 30)
        else:
            inp.listeners_30d_ago = history.listeners_days_ago(artist, 30)

    # On an early Spotify-mode run (before we've built our own history), fall back
    # to Kworb's Wayback snapshot for ~30 days ago. Skipped in Last.fm mode — those
    # figures are Spotify-scale and meaningless against a Last.fm baseline.
    if kworb_history and not use_lastfm and inp.listeners_30d_ago is None:
        inp.listeners_30d_ago = kworb_history.get(30)

    return inp


def _score_demand_confidence(spotify: dict, social: dict, news: dict,
                             nlp_result: SentimentResult,
                             album_year_known: bool,
                             trends: dict = None,
                             ticket_demand: dict = None) -> dict:
    # Rates how much REAL data backed the demand score (High / Medium / Low). This
    # is a statement about OUR certainty, not about the artist: a demand number built
    # mostly on neutral gap-fills (missing socials, no live Google Trends) deserves
    # low confidence even when it looks strong, and a well-covered artist deserves
    # high confidence even when their demand is modest.
    #
    # The old version counted five all-or-nothing facts and called 4/5 "High" — which
    # let a heavily gap-filled artist read High, and never even looked at the two
    # Google Trends factors (35% of Popularity, incl. the ticket-intent signal the
    # tool exists for) that most often fall back to a placeholder. This version fixes
    # both: it weights each input by roughly how much it drives the scores, grades the
    # ones that can be partial instead of counting them whole, and caps the result at
    # Medium unless the two demand-DEFINING inputs — a real audience figure and live
    # ticket-buying intent — are both present. Total weight is 10.
    sp = parse_count(spotify.get("spotify_monthly_listeners", "0"))
    lf = parse_count(spotify.get("lastfm_listeners", "0"))

    # 1. Audience size (weight 2). A real Spotify figure is the full signal; a
    #    Last.fm-only fallback is genuine data too, but a weaker, smaller-scale proxy,
    #    so it earns half. Nothing found -> 0.
    audience_real = sp > 0 or lf > 0
    audience_pts  = 2.0 if sp > 0 else (1.0 if lf > 0 else 0.0)

    # 2. Social reach (weight 2), pro-rated by how many of the four platforms we
    #    actually found — so two real + two gap-filled counts as half, not full (the
    #    old ">= 2 platforms" test gave full credit to a half-empty profile).
    social_found = sum(1 for f in ("instagram_followers", "youtube_subscribers",
                                    "tiktok_followers", "facebook_likes")
                       if parse_count(social.get(f, "0")) > 0)
    social_pts = 2.0 * (social_found / 4.0)

    # 3. Ticket-buying intent (weight 2) — 20% of Popularity and the signal the tool
    #    exists to read. Full credit only when it came from live Google Trends; 0 when
    #    it fell back to the neutral placeholder.
    ticket_real = bool(ticket_demand) and ticket_demand.get("_source") not in (None, "default")
    ticket_pts  = 2.0 if ticket_real else 0.0

    # 4. General search interest (weight 1) — live Trends only, same rule as above.
    search_real = bool(trends) and trends.get("_source") not in (None, "default")
    search_pts  = 1.0 if search_real else 0.0

    # 5. Press volume (weight 1) — any coverage in the last 30 days.
    press_pts = 1.0 if news.get("press_30d", 0) > 0 else 0.0

    # 6. Sentiment sample (weight 1) — a full read needs >= 5 relevant articles; a
    #    thin 1-4 sample is worth half; none at all is 0.
    n_art = nlp_result.article_count
    sentiment_pts = 1.0 if n_art >= 5 else (0.5 if n_art >= 1 else 0.0)

    # 7. Album recency (weight 1).
    album_pts = 1.0 if album_year_known else 0.0

    score = round(audience_pts + social_pts + ticket_pts + search_pts
                  + press_pts + sentiment_pts + album_pts, 1)   # 0..10

    # Band the completeness score, then apply the cap: without BOTH a real audience
    # figure and live ticket intent we can't honestly claim "High", however many of
    # the lighter signals happened to land.
    raw_level = _band(score, [(7.0, "High"), (4.5, "Medium")], "Low")
    capped    = (raw_level == "High") and not (audience_real and ticket_real)
    level     = "Medium" if capped else raw_level

    pct = round(score * 10)
    return {
        "demand_confidence":         level,
        # Human-readable weighted tally, shown on Raw Metrics / Internal Calculations
        # (replaces the old "n/5" count) with the completeness percentage alongside.
        "demand_confidence_signals": f"{score:.1f}/10 ({pct}%)",
        # Numeric score + cap flag, kept so the Internal Calculations "Match" check can
        # re-derive the level from the same maths. Not surfaced as report columns.
        "demand_confidence_score":   score,
        "_confidence_capped":        capped,
    }


# ==============================================================================
# TRAVEL & TOURISM  (three facets -> one index -> a small bidirectional nudge)
# ==============================================================================
# The economic adjustment above reads LOCAL residents' spending power. This one
# corrects for the fact that a great venue near big metros, or in a destination
# city, draws people who travel in. context.py gathers three raw facets; here we
# turn each into a 0-1 norm (0.5 = "average"), blend them, and map the blend to a
# small demand nudge. A missing facet uses the neutral 0.5 (the same gap rule as
# Google Trends / social), so an unavailable reading neither helps nor hurts.
_TOURISM_WEIGHTS      = (0.40, 0.35, 0.25)   # orientation, access, lodging
_TOURISM_ACCESS_CEIL  = 1.6                  # raw access that maps to 1.0 (matches context metros)
_TOURISM_LODGING_CEIL = 400.0                # hotel count that reads as "maximal" lodging
_TOURISM_MAX_NUDGE    = 0.25                 # cap on the demand nudge, each direction
_TOURISM_DEADBAND     = (0.40, 0.60)         # index range that maps to exactly 0.0


def _score_tourism(tourism: dict) -> dict:
    # Blend the three travel-&-tourism facets into a 0-100 index and a small,
    # bidirectional demand nudge. Destination / well-connected / well-hoteled areas
    # land above the neutral middle and earn a small lift; isolated, non-touristy
    # areas land below and take a small dip; a dead-band keeps a typical city at 0.0.
    t   = tourism or {}
    nat = t.get("national_share") or 0.1066

    # Orientation: state L&H share vs the national average (national == 0.5, a
    # doubly-touristy state == 1.0). Missing -> neutral 0.5.
    share = t.get("orientation_share")
    orient_norm = _clamp(0.5 * share / nat, 0.0, 1.0) if (share is not None and nat) else 0.5

    # Access: nearby-metro weight, normalised to its ceiling. A real 0 (isolated) is
    # a genuine low, not "unknown", so only a None falls back to neutral.
    access_raw  = t.get("access_raw")
    access_norm = _clamp(access_raw / _TOURISM_ACCESS_CEIL, 0.0, 1.0) if access_raw is not None else 0.5

    # Lodging: hotel count, normalised to its ceiling. Again, 0 hotels is a real low.
    hotels       = t.get("lodging_count")
    lodging_norm = _clamp(hotels / _TOURISM_LODGING_CEIL, 0.0, 1.0) if hotels is not None else 0.5

    wo, wa, wl = _TOURISM_WEIGHTS
    index = wo * orient_norm + wa * access_norm + wl * lodging_norm

    lo, hi = _TOURISM_DEADBAND
    if index > hi:                       # touristy / accessible -> small lift
        adj = _TOURISM_MAX_NUDGE * (index - hi) / (1.0 - hi)
    elif index < lo:                     # isolated / non-touristy -> small dip
        adj = -_TOURISM_MAX_NUDGE * (lo - index) / lo
    else:                                # typical -> no nudge
        adj = 0.0
    adj = _clamp(round(adj, 2), -_TOURISM_MAX_NUDGE, _TOURISM_MAX_NUDGE)

    # A plain-English data-quality flag, like the Trends/social status fields.
    live = sum(x is not None for x in (share, access_raw, hotels))
    if live == 3:
        status = "Live (orientation + access + lodging)"
    elif live == 0:
        status = "Unavailable — neutral default used"
    else:
        status = f"Partial — {3 - live} facet(s) used a neutral average default"

    return {
        "tourism_adjustment":            adj,
        "tourism_access_index":          round(index * 100, 1),
        "tourism_orientation_share_pct": round(share * 100, 1) if share is not None else None,
        "tourism_access_norm":           round(access_norm, 3),
        "tourism_lodging_hotels":        hotels,
        "tourism_data_status":           status,
    }


# ==============================================================================
# PUBLIC — single entry point that runs every score above and returns them all
# ==============================================================================

def compute_metrics(
    artist_data:     dict,
    nlp_result:      SentimentResult,
    weather:         dict = None,
    indicators:      dict = None,
    tourism:         dict = None,
    history               = None,
    artist_name:     str  = "",
    verbose:         bool = False,
) -> dict:
    # The main function other files call. Give it all the collected facts about
    # one artist and it hands back every score, which then goes into the report.
    # It also takes the weather, local economic figures, and any saved history
    # so the scores can reflect real-world conditions and momentum over time.

    # Sort the big bundle of facts into small groups so each score only sees the
    # pieces it needs.
    spotify = {
        "spotify_monthly_listeners": artist_data.get("spotify_monthly_listeners", "N/A"),
        "spotify_daily_change":      artist_data.get("spotify_daily_change",      "0"),
        "spotify_listener_rank":     artist_data.get("spotify_listener_rank"),
        "spotify_peak_listeners":    artist_data.get("spotify_peak_listeners",    "N/A"),
        # Last.fm audience-size fallback, used by the scores only when the Spotify
        # figure above is missing (see _score_popularity / _score_overall_demand).
        # playcount comes along too, for the plays-per-listener staying-power signal.
        "lastfm_listeners":          artist_data.get("lastfm_listeners"),
        "lastfm_playcount":          artist_data.get("lastfm_playcount"),
    }
    social = {
        "instagram_followers": artist_data.get("instagram_followers", "N/A"),
        "youtube_subscribers": artist_data.get("youtube_subscribers", "N/A"),
        "tiktok_followers":    artist_data.get("tiktok_followers",    "N/A"),
        "facebook_likes":      artist_data.get("facebook_likes",      "N/A"),
    }
    news = {
        "press_30d":   artist_data.get("press_30d",   0),
        "press_7d":    artist_data.get("press_7d",    0),
        "press_score": artist_data.get("press_score", 0),
        "viral_flag":  artist_data.get("viral_flag",  False),
    }
    llm = {
        "genre":             artist_data.get("genre",             ""),
        "career_stage":      artist_data.get("career_stage",      "Established"),
        "recent_album_year": artist_data.get("recent_album_year"),
    }
    trends        = artist_data.get("trends", {})
    ticket_demand = artist_data.get("ticket_demand", {})
    kworb_history = artist_data.get("kworb_history", {})

    # Work out momentum first, so the rising/fading score can use a steadier
    # multi-day trend instead of one noisy day.
    inp = _build_metric_inputs(spotify, history, artist_name, kworb_history)
    mx  = _compute_artist_metrics(inp)
    smoothed_daily = mx["velocity"].get("30d")   # listeners a day, averaged over 30 days

    # Run every individual score.
    pop  = _score_popularity(spotify, social, news, trends, ticket_demand,
                             verbose=verbose)
    sent = _score_net_sentiment(nlp_result, verbose=verbose)
    traj = _score_trajectory(spotify, news, trends,
                             smoothed_daily_change=smoothed_daily, verbose=verbose)
    aud  = _score_audience_strength(social, spotify, verbose=verbose)
    # Travel-&-tourism facets for this venue -> one index + a small demand nudge.
    tour = _score_tourism(tourism)
    # Overall demand also takes momentum, public mood, and the tourism nudge into
    # account. (Competition, which needs the whole batch, is folded in later.)
    demand = _score_overall_demand(llm, spotify, social, news, nlp_result,
                                   trajectory_score=traj["trajectory_score"],
                                   net_sentiment_score=sent["net_sentiment_score"],
                                   indicators=indicators, weather=weather,
                                   tourism_adjustment=tour["tourism_adjustment"],
                                   verbose=verbose)
    # How trustworthy that demand number is, based on how much data we found.
    conf = _score_demand_confidence(spotify, social, news, nlp_result,
                                    demand["album_year_known"],
                                    trends=trends, ticket_demand=ticket_demand)

    # Combine every score into one result. The six reported scores are Overall
    # Demand, Popularity, Net Sentiment, Trajectory, Audience Strength, and
    # Demand Confidence.
    result = {}
    for d in [pop, sent, traj, aud, demand, conf]:
        result.update(d)

    # Travel-&-tourism report fields (index, facet readings, status). The nudge
    # itself already lives inside demand's "adjustments" dict, so it's excluded here
    # to avoid a confusing duplicate top-level copy.
    for k, v in tour.items():
        if k != "tourism_adjustment":
            result[k] = v

    # Each score returns its own "_breakdown", but the result.update() loop above
    # lets later ones overwrite earlier ones, so we keep explicit copies of the
    # three we want to show step-by-step in the report's Calculation Detail tab.
    result["popularity_breakdown"] = pop.get("_breakdown", {})
    result["trajectory_breakdown"] = traj.get("_breakdown", {})
    result["audience_breakdown"]   = aud.get("_breakdown", {})
    # We only surface the raw trends/ticket readings when they came from real data
    # (not the neutral default), so the report shows a blank rather than a made-up
    # number when Google Trends had nothing for us.
    _has_trends = bool(trends) and trends.get("_source") not in (None, "default")
    _has_ticket = bool(ticket_demand) and ticket_demand.get("_source") not in (None, "default")
    # How much people were searching the artist's name this week (0-100).
    result["search_interest_level"]   = trends.get("this_week") if _has_trends else None
    # ticket_demand_intent is a 0-100 percentile of the current reading within the
    # artist's own trailing year (100 = at their annual peak / active on-sale).
    # The raw level and annual peak come along so the percentile is readable —
    # "60th percentile" means a lot more next to the numbers it was measured from.
    result["ticket_demand_intent"]      = ticket_demand.get("intent_level") if _has_ticket else None
    result["ticket_demand_change_pct"]  = ticket_demand.get("change_pct") if _has_ticket else None
    result["ticket_demand_raw_level"]   = ticket_demand.get("raw_level") if _has_ticket else None
    result["ticket_demand_annual_peak"] = ticket_demand.get("annual_peak") if _has_ticket else None
    # Plain-English status flags so a reader of the report can tell a real Google
    # Trends reading from the neutral placeholder. When these say "Unavailable...",
    # the matching popularity points (search 7.5 / ticket 10.0) are defaults, NOT
    # a live Google reading — this is what keeps a fallback visible in the saved
    # report instead of looking like genuine data.
    result["search_interest_status"] = (
        "Google Trends (live)" if _has_trends
        else "Unavailable — neutral default used")
    result["ticket_demand_status"] = (
        "Google Trends (live)" if _has_ticket
        else "Unavailable — neutral default used")

    # Plain-English flag for whether the social figures are real or gap-filled.
    # Mirrors the two status fields above: any platform we couldn't find a count
    # for was scored as a neutral 0.5 ("average") instead of zero, so a reader can
    # tell a gap-filled Popularity / Audience Strength score from one backed by
    # real follower data. Demand Confidence (computed separately) still counts only
    # the REAL platforms, so a gap-filled artist is scored fairly but still reads
    # "Low" confidence — the score isn't penalised, yet we never claim data we lack.
    _social_fields = ("instagram_followers", "youtube_subscribers",
                      "tiktok_followers", "facebook_likes")
    _social_found  = sum(1 for f in _social_fields
                         if parse_count(social.get(f, "0")) > 0)
    if _social_found == len(_social_fields):
        result["social_data_status"] = "Complete — all platforms found"
    elif _social_found > 0:
        result["social_data_status"] = (
            f"Partial — {len(_social_fields) - _social_found} platform(s) "
            "used a neutral average default")
    else:
        result["social_data_status"] = "Unavailable — neutral average default used"

    # A few extra sentiment fields passed straight through for the report.
    result["positive_sentiment_score"] = nlp_result.positive_pct
    result["negative_sentiment_score"] = nlp_result.negative_pct
    result["neutral_sentiment_score"]  = nlp_result.neutral_pct
    result["nlp_article_count"]        = nlp_result.article_count
    result["nlp_confidence"]           = nlp_result.confidence

    # (Note: there used to be a second "cap the label at Stable if listeners are
    # falling" step here. It's been removed — under Option B the listener decline
    # is already an additive clue inside _score_trajectory (with its own down-weight
    # and small-artist guard), so a separate override here would just reintroduce
    # the "clues don't add up to the score" mismatch we set out to fix.)

    return result

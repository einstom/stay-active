"""Feature engineering: calendar, Thai lunar calendar, astronomy, weather and the
(draw_date x candidate_num) pairing dataset.

Leak policy
-----------
* Calendar / lunar / astronomy features are deterministic functions of the draw date
  (ephemeris evaluated at 15:00 local, before the ~15:30 draw).
* Weather is the observation at 14:00 local on the draw day (before the draw).
* All number statistics for a draw use winning numbers of strictly earlier draws.
"""
from __future__ import annotations

import logging
import math
import time
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import ephem
import numpy as np
import pandas as pd
import requests

from . import ai_number_analyzer as ana

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
WEATHER_CACHE = ROOT / "data" / "weather_cache.csv"

LAT, LON = 13.878, 100.511          # Nonthaburi (GLO head office)
OBS_UTC_HOUR = 8                    # 15:00 Asia/Bangkok
WEATHER_LOCAL_HOUR = 14             # strictly before the draw
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = ["temperature_2m", "precipitation", "surface_pressure"]

ZODIAC_NAMES = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio",
                "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
CHINESE_ZODIAC_NAMES = ["Rat", "Ox", "Tiger", "Rabbit", "Dragon", "Snake", "Horse", "Goat",
                        "Monkey", "Rooster", "Dog", "Pig"]

CAT_FEATURES = ["day_of_week", "zodiac_sign", "chinese_zodiac", "number_cluster_id",
                "cand_tens", "cand_units"]
NUM_FEATURES = [
    "day_of_month", "month", "is_weekend", "month_sin", "month_cos",
    "is_waxing", "lunar_day", "is_wan_phra", "moon_illumination",
    "temperature_2m", "precipitation", "surface_pressure",
    "prev_tens", "prev_units",
    "draws_since_last_seen", "rolling_freq_10", "rolling_freq_30", "hist_freq", "dow_affinity",
    "markov_tens_prob", "markov_units_prob", "markov_prob",
    "is_same_as_prev", "is_reverse_of_prev", "num_match_day", "num_match_zodiac",
]
FEATURES = NUM_FEATURES + CAT_FEATURES
MIN_HISTORY = ana.CLUSTER_WARMUP    # rows with fewer past draws are excluded from training


# --------------------------------------------------------------------------- Thai lunar calendar
def _lunar_from_ephem(d: date) -> tuple[int, int, int, str]:
    """Astronomical fallback: derive waxing/waning + lunar day from the true moon age."""
    when = ephem.Date(datetime(d.year, d.month, d.day, OBS_UTC_HOUR))
    prev_new = ephem.previous_new_moon(when)
    next_new = ephem.next_new_moon(when)
    full = ephem.next_full_moon(prev_new)
    if when < full:                                   # waxing: day 1..15
        frac = (when - prev_new) / (full - prev_new)
        is_waxing, lunar_day = 1, min(15, int(frac * 15) + 1)
    else:
        frac = (when - full) / (next_new - full)
        is_waxing, lunar_day = 0, min(15, int(frac * 15) + 1)
    last_waning = (not is_waxing) and (next_new - when) < 1.0
    wan_phra = int(lunar_day in (8, 15) or last_waning)
    return is_waxing, lunar_day, wan_phra, "ephem"


def _lunar_from_lunarcalendar(d: date) -> tuple[int, int, int, str]:
    """Fallback via the Chinese lunisolar calendar (lunar day 1-30 tracks the same moon)."""
    from lunarcalendar import Converter, Solar
    ld = Converter.Solar2Lunar(Solar(d.year, d.month, d.day)).day
    is_waxing = int(ld <= 15)
    lunar_day = ld if ld <= 15 else ld - 15
    nxt = d + timedelta(days=1)
    next_ld = Converter.Solar2Lunar(Solar(nxt.year, nxt.month, nxt.day)).day
    wan_phra = int(lunar_day in (8, 15) or (not is_waxing and next_ld == 1))
    return is_waxing, lunar_day, wan_phra, "lunarcalendar"


def _lunar_from_pythaidate(d: date) -> tuple[int, int, int, str]:
    """Thai (Chulasakarat) lunar date: day 1-15 = ขึ้น, 16-30 = แรม."""
    from pythaidate import CsDate, to_julianday
    jd = to_julianday(d.year, d.month, d.day)
    cs_day = int(CsDate.fromjulianday(jd).day)
    if not 1 <= cs_day <= 30:
        raise ValueError(f"unexpected Thai lunar day {cs_day}")
    is_waxing = int(cs_day <= 15)
    lunar_day = cs_day if cs_day <= 15 else cs_day - 15
    # Wan Phra: ขึ้น/แรม 8 ค่ำ, ขึ้น 15 ค่ำ, and the last waning day (แรม 14 or 15 ค่ำ)
    next_day = int(CsDate.fromjulianday(jd + 1).day)
    wan_phra = int(lunar_day == 8 or cs_day == 15 or (not is_waxing and next_day == 1))
    return is_waxing, lunar_day, wan_phra, "pythaidate"


def thai_lunar(d: date) -> tuple[int, int, int, str]:
    """(is_waxing, lunar_day 1-15, is_wan_phra, source) with layered fallbacks."""
    for fn in (_lunar_from_pythaidate, _lunar_from_lunarcalendar, _lunar_from_ephem):
        try:
            return fn(d)
        except Exception as exc:  # noqa: BLE001 - any library failure triggers the next fallback
            log.debug("%s failed for %s: %s", fn.__name__, d, exc)
    raise RuntimeError(f"all lunar calendar methods failed for {d}")


# --------------------------------------------------------------------------- astronomy
def astronomy(d: date) -> tuple[float, int, int]:
    """(moon illumination %, tropical zodiac index 0-11, Chinese zodiac index 0-11)."""
    obs = ephem.Observer()
    obs.lat, obs.lon = str(LAT), str(LON)
    obs.date = ephem.Date(datetime(d.year, d.month, d.day, OBS_UTC_HOUR))
    moon = ephem.Moon(obs)
    sun = ephem.Sun(obs)
    sun_lon = math.degrees(ephem.Ecliptic(sun).lon) % 360.0
    zodiac = int(sun_lon // 30) % 12
    try:
        from lunarcalendar import Converter, Solar
        cn_year = Converter.Solar2Lunar(Solar(d.year, d.month, d.day)).year
    except Exception:  # noqa: BLE001 - fall back to the solar term rule (year turns ~Feb 4)
        cn_year = d.year - 1 if (d.month, d.day) < (2, 4) else d.year
    return float(moon.phase), zodiac, (cn_year - 4) % 12


@lru_cache(maxsize=4096)
def _date_feature_row(iso: str) -> tuple:
    d = date.fromisoformat(iso)
    is_waxing, lunar_day, wan_phra, _src = thai_lunar(d)
    illum, zodiac, cn = astronomy(d)
    return (
        d.weekday(), d.day, d.month, int(d.weekday() >= 5),
        math.sin(2 * math.pi * d.month / 12), math.cos(2 * math.pi * d.month / 12),
        is_waxing, lunar_day, wan_phra, illum, zodiac, cn,
    )


DATE_COLS = ["day_of_week", "day_of_month", "month", "is_weekend", "month_sin", "month_cos",
             "is_waxing", "lunar_day", "is_wan_phra", "moon_illumination", "zodiac_sign", "chinese_zodiac"]


def date_features(dates) -> pd.DataFrame:
    """Calendar + lunar + astronomy features, one row per ISO date string."""
    isos = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in dates]
    df = pd.DataFrame([_date_feature_row(i) for i in isos], columns=DATE_COLS)
    df.insert(0, "draw_date", isos)
    return df


# --------------------------------------------------------------------------- weather
def _load_weather_cache() -> pd.DataFrame:
    if WEATHER_CACHE.exists():
        try:
            df = pd.read_csv(WEATHER_CACHE, dtype={"draw_date": str})
            if {"draw_date", *WEATHER_VARS}.issubset(df.columns):
                return df[["draw_date", *WEATHER_VARS]].drop_duplicates("draw_date")
            log.warning("weather cache has unexpected columns; ignoring it")
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            log.warning("weather cache unreadable (%s); ignoring it", exc)
    return pd.DataFrame(columns=["draw_date", *WEATHER_VARS])


def _fetch_weather_range(start: str, end: str, timeout: int = 60) -> pd.DataFrame:
    """Hourly archive for [start, end] -> rows at 14:00 local with all variables present."""
    params = {
        "latitude": LAT, "longitude": LON, "start_date": start, "end_date": end,
        "hourly": ",".join(WEATHER_VARS), "timezone": "Asia/Bangkok",
    }
    for attempt in range(5):
        try:
            resp = requests.get(WEATHER_URL, params=params, timeout=timeout)
            payload = resp.json()
            if resp.status_code == 200 and not payload.get("error"):
                break
            reason = payload.get("reason", f"HTTP {resp.status_code}")
            transient = "concurrent" in reason.lower() or resp.status_code == 429
        except requests.ConnectionError as exc:
            reason, transient = str(exc), True
        if not transient or attempt == 4:
            raise RuntimeError(reason)
        time.sleep(3 * (attempt + 1))               # transient throttling / reset: back off, retry
    hourly = pd.DataFrame(payload["hourly"])
    hourly = hourly[hourly["time"].str.endswith(f"T{WEATHER_LOCAL_HOUR:02d}:00")]
    hourly = hourly.assign(draw_date=hourly["time"].str[:10]).dropna(subset=WEATHER_VARS)
    return hourly[["draw_date", *WEATHER_VARS]]


def get_weather(dates, fetch: bool = True) -> tuple[pd.DataFrame, dict]:
    """Weather at 14:00 local for each date. Only dates missing from the cache are queried.

    Dates the archive cannot serve (future dates, API outage / rate limit) stay NaN - the
    models handle missing weather natively. Returns (frame, status dict).
    """
    isos = sorted({pd.Timestamp(x).strftime("%Y-%m-%d") for x in dates})
    cache = _load_weather_cache()
    missing = [d for d in isos if d not in set(cache["draw_date"])]
    # the archive lags real time by a few days; never ask for the future
    horizon = (datetime.utcnow() + timedelta(hours=7)).date().isoformat()
    queryable = [d for d in missing if d <= horizon]
    status = {"requested": len(isos), "fetched": 0, "error": None}

    if fetch and queryable:
        new_parts = []
        by_year: dict[str, list[str]] = {}
        for d in queryable:
            by_year.setdefault(d[:4], []).append(d)
        for year, ds in sorted(by_year.items()):
            try:
                part = _fetch_weather_range(min(ds), max(ds))
                new_parts.append(part[part["draw_date"].isin(ds)])
                time.sleep(0.25)                        # be polite to the free API
            except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
                status["error"] = f"{year}: {exc}"
                log.warning("weather fetch failed for %s: %s", year, exc)
                break                                   # rate limit / outage: stop, keep what we have
        if new_parts:
            fetched = pd.concat(new_parts, ignore_index=True)
            status["fetched"] = len(fetched)
            cache = (pd.concat([cache, fetched], ignore_index=True)
                     .drop_duplicates("draw_date", keep="last").sort_values("draw_date"))
            WEATHER_CACHE.parent.mkdir(parents=True, exist_ok=True)
            cache.to_csv(WEATHER_CACHE, index=False)

    out = pd.DataFrame({"draw_date": isos}).merge(cache, on="draw_date", how="left")
    for c in WEATHER_VARS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    status["available"] = int(out[WEATHER_VARS[0]].notna().sum())
    status["coverage_pct"] = round(100 * status["available"] / max(len(isos), 1), 1)
    return out, status


# --------------------------------------------------------------------------- pairing dataset
def build_pair_dataset(history: pd.DataFrame, target_date=None, fetch_weather: bool = True
                       ) -> tuple[pd.DataFrame, dict]:
    """Cross-join every draw with candidates 00-99 and attach all features.

    If ``target_date`` is given, only draws strictly before it are used as history and one
    extra block of 100 rows (``target`` = NaN) is appended for that date.
    Returns (pair frame, info dict with weather status).
    """
    hist = history[["draw_date", "winning_2d"]].sort_values("draw_date").reset_index(drop=True)
    if target_date is not None:
        tgt = pd.Timestamp(target_date).strftime("%Y-%m-%d")
        hist = hist[hist["draw_date"] < tgt]
        hist = pd.concat([hist, pd.DataFrame([{"draw_date": tgt, "winning_2d": np.nan}])], ignore_index=True)
    if hist.empty:
        raise ValueError("no draws available to build features")

    draws = date_features(hist["draw_date"])
    draws["winning_2d"] = hist["winning_2d"].to_numpy(dtype=float)
    weather, wstatus = get_weather(draws["draw_date"], fetch=fetch_weather)
    draws = draws.merge(weather, on="draw_date", how="left")
    draws["prev_winning_2d"] = draws["winning_2d"].shift(1)
    draws["n_past_draws"] = np.arange(len(draws))

    wins = draws["winning_2d"].to_numpy()
    stats = ana.compute_causal_number_features(wins, draws["day_of_week"].to_numpy())
    stats.update(ana.compute_causal_markov_features(wins))

    n = len(draws)
    cand = np.tile(np.arange(100), n)
    pair = draws.loc[draws.index.repeat(100)].reset_index(drop=True)
    pair["candidate_num"] = cand
    pair["cand_tens"] = cand // 10
    pair["cand_units"] = cand % 10
    for name, arr in stats.items():
        pair[name] = arr.reshape(-1)

    prev = pair["prev_winning_2d"]
    pair["prev_tens"] = prev // 10
    pair["prev_units"] = prev % 10
    pair["is_same_as_prev"] = (prev == cand).astype(int)
    pair["is_reverse_of_prev"] = ((prev % 10) * 10 + prev // 10 == cand).astype(int)
    pair["num_match_day"] = (pair["day_of_month"] == cand).astype(int)
    pair["num_match_zodiac"] = (cand % 12 == pair["zodiac_sign"]).astype(int)   # zodiac index 0-11
    pair["target"] = np.where(pair["winning_2d"].isna(), np.nan, (pair["winning_2d"] == cand).astype(float))

    for c in CAT_FEATURES:
        pair[c] = pair[c].astype(int)
    cols = ["draw_date", "candidate_num", "winning_2d", "prev_winning_2d", "n_past_draws", "target"] + FEATURES
    return pair[cols], {"weather": wstatus, "n_draw_rows": n}


def split_xy(pair: pd.DataFrame):
    """Training matrix: labelled rows with enough history behind them."""
    m = pair["target"].notna() & (pair["n_past_draws"] >= MIN_HISTORY)
    return pair.loc[m, FEATURES], pair.loc[m, "target"].astype(int)

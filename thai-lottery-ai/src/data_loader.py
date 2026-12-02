"""Data ingestion, cleaning and local persistence of Thai lottery 2-digit results.

Master file: ``data/lotto_history.csv`` with columns ``draw_date`` (YYYY-MM-DD,
Gregorian) and ``winning_2d`` (int 0-99), sorted chronologically, one row per date.
"""
from __future__ import annotations

import io
import logging
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
HISTORY_PATH = DATA_DIR / "lotto_history.csv"

# Hugging Face dataset "ANTDPU/ThaiGovernmentLotteryResults" (2-digit prize, 2000 - Apr 2024, MIT).
HF_URLS = [
    "https://huggingface.co/datasets/ANTDPU/ThaiGovernmentLotteryResults/raw/main/lotto.csv",
    "https://huggingface.co/datasets/ANTDPU/ThaiGovernmentLotteryResults/resolve/main/lotto.csv",
]

# GitHub "heart/Data-Set-Thai-Lotto": full prize table per draw, 2006-12-30 onward. Where both
# sources cover a period this one is used: checking the overlap showed the Hugging Face file has
# three mis-dated draws (2014-07-16, 2021-02-16, 2023-07-31) and lists the postponed 2020-04-01
# draw under its original date instead of the actual draw day 2020-05-16.
GITHUB_URL = "https://raw.githubusercontent.com/heart/Data-Set-Thai-Lotto/master/lotto.csv"
SOURCE_REPORT_PATH = DATA_DIR / "source_report.json"
KAGGLE_DATASET = "huayreview/thai-lottery-results-2010-2026"
KAGGLE_FILE = "thai-lottery-results.csv"
# Draws listed under their nominal issue date but actually held later. The 1 April 2020 draw was
# postponed (COVID-19) and drawn on 16 May 2020; date-based features must use the real draw day.
DATE_CORRECTIONS = {"2020-04-01": "2020-05-16"}

THAI_MONTHS = {
    "มกราคม": 1, "กุมภาพันธ์": 2, "มีนาคม": 3, "เมษายน": 4, "พฤษภาคม": 5, "มิถุนายน": 6,
    "กรกฎาคม": 7, "สิงหาคม": 8, "กันยายน": 9, "ตุลาคม": 10, "พฤศจิกายน": 11, "ธันวาคม": 12,
    "ม.ค.": 1, "ก.พ.": 2, "มี.ค.": 3, "เม.ย.": 4, "พ.ค.": 5, "มิ.ย.": 6,
    "ก.ค.": 7, "ส.ค.": 8, "ก.ย.": 9, "ต.ค.": 10, "พ.ย.": 11, "ธ.ค.": 12,
}
EN_MONTHS = {m.lower(): i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}


class DataError(RuntimeError):
    """Raised when lottery data cannot be fetched, parsed or validated."""


# --------------------------------------------------------------------------- parsing
def _be_to_ce(year: int) -> int:
    """Convert a Buddhist Era year (พ.ศ.) to Common Era (ค.ศ.) when it looks like BE."""
    return year - 543 if year > 2500 else year


def _parse_month(value) -> int:
    if isinstance(value, (int, float)) and not pd.isna(value):
        return int(value)
    s = str(value).strip()
    if s.isdigit():
        return int(s)
    if s in THAI_MONTHS:
        return THAI_MONTHS[s]
    key = s.lower()
    if key in EN_MONTHS:
        return EN_MONTHS[key]
    for name, idx in EN_MONTHS.items():
        if key and name.startswith(key[:3]):
            return idx
    raise ValueError(f"unknown month: {value!r}")


def _parse_date_string(value) -> date:
    """Parse a single date cell (ISO, d/m/Y, BE or CE year)."""
    s = str(value).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            d = datetime.strptime(s[:10], fmt).date()
            return date(_be_to_ce(d.year), d.month, d.day)
        except ValueError:
            continue
    parts = s.replace(",", " ").split()
    if len(parts) == 3:  # e.g. "16 เมษายน 2567"
        return date(_be_to_ce(int(parts[2])), _parse_month(parts[1]), int(parts[0]))
    raise ValueError(f"unparseable date: {value!r}")


def _two_digit(value) -> int:
    """Extract the 2-digit number (last two digits) from a cell as int 0-99."""
    if pd.isna(value):
        raise ValueError("missing number")
    digits = "".join(ch for ch in str(value).split(".")[0] if ch.isdigit())
    if not digits:
        raise ValueError(f"no digits in {value!r}")
    return int(digits[-2:])


def standardize(raw: pd.DataFrame) -> pd.DataFrame:
    """Inspect columns dynamically and return a clean ``draw_date`` / ``winning_2d`` frame."""
    cols = {str(c).strip().lower(): c for c in raw.columns}

    def find(*keys, exclude=()):
        for k in keys:                       # keys are in priority order
            for low, orig in cols.items():
                if orig not in exclude and k in low:
                    return orig
        return None

    year_c = find("year", "ปี")
    month_c = find("month", "เดือน")
    day_c = find("day", "วัน") or (find("date") if year_c is not None and month_c is not None else None)
    num_c = find("2digit", "2d", "two", "2 ตัว", "เลขท้าย", "last2", "num", "digit", "result", "winning",
                 exclude=(year_c, month_c, day_c))
    if num_c is None:
        raise DataError(f"cannot locate the 2-digit number column in {list(raw.columns)}")

    records, bad = [], 0
    if year_c is not None and month_c is not None and day_c is not None:
        date_iter = (
            (lambda r: date(_be_to_ce(int(r[year_c])), _parse_month(r[month_c]), int(r[day_c])))
        )
    else:
        single = find("date", "วันที่", "draw")
        if single is None:
            raise DataError(f"cannot locate date column(s) in {list(raw.columns)}")
        date_iter = lambda r: _parse_date_string(r[single])  # noqa: E731

    for _, row in raw.iterrows():
        try:
            records.append((date_iter(row).isoformat(), _two_digit(row[num_c])))
        except (ValueError, TypeError):
            bad += 1
    if bad:
        log.warning("skipped %d unparseable rows out of %d", bad, len(raw))
    if not records:
        raise DataError("no valid rows after parsing the source file")
    return _clean(pd.DataFrame(records, columns=["draw_date", "winning_2d"]))


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["draw_date"] = pd.to_datetime(df["draw_date"]).dt.strftime("%Y-%m-%d")
    df["winning_2d"] = df["winning_2d"].astype(int)
    if not df["winning_2d"].between(0, 99).all():
        raise DataError("winning_2d outside 0-99")
    df = df.drop_duplicates(subset="draw_date", keep="last").sort_values("draw_date")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- persistence
def fetch_remote(timeout: int = 30) -> pd.DataFrame:
    """Download the raw historical CSV from Hugging Face and standardize it."""
    errors = []
    for url in HF_URLS:
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            raw = pd.read_csv(io.StringIO(resp.content.decode("utf-8-sig")))
            log.info("fetched %d raw rows from %s (columns=%s)", len(raw), url, list(raw.columns))
            return standardize(raw)
        except (requests.RequestException, pd.errors.ParserError, UnicodeDecodeError, DataError) as exc:
            errors.append(f"{url}: {exc}")
    raise DataError("could not fetch lottery history:\n  " + "\n  ".join(errors))


def fetch_github(timeout: int = 30) -> pd.DataFrame:
    """Download the GitHub prize table. A postponed draw appears twice with identical prizes
    (original and actual date); only the later, actual draw date is kept."""
    resp = requests.get(GITHUB_URL, timeout=timeout)
    resp.raise_for_status()
    raw = pd.read_csv(io.StringIO(resp.content.decode("utf-8-sig")), dtype=str).dropna(subset=["date"])
    if "prize_1st" in raw.columns:
        raw = raw.sort_values("date").drop_duplicates(subset="prize_1st", keep="last")
    log.info("fetched %d raw rows from %s", len(raw), GITHUB_URL)
    return standardize(raw)


def fetch_kaggle() -> pd.DataFrame:
    """Kaggle "huayreview/thai-lottery-results-2010-2026" (CC BY 4.0, links to official GLO result
    sheets). Downloaded anonymously through ``kagglehub``."""
    import kagglehub
    path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    raw = pd.read_csv(path / KAGGLE_FILE, dtype=str)
    log.info("fetched %d raw rows from kaggle:%s", len(raw), KAGGLE_DATASET)
    return standardize(raw[["draw_date", "last_two_digits"]])


def merge_sources(low: pd.DataFrame, high: pd.DataFrame, low_name: str, high_name: str
                  ) -> tuple[pd.DataFrame, dict]:
    """Union of two sources; on the same date ``high`` wins. A ``low``-only date is treated as a
    mis-dated copy (and dropped) when ``high`` has the same number on a date ``low`` lacks within
    60 days; otherwise it is a draw ``high`` is missing and is kept."""
    high_only = high[~high["draw_date"].isin(low["draw_date"])]
    high_only_ts = pd.to_datetime(high_only["draw_date"])
    misdated = []
    for r in low[~low["draw_date"].isin(high["draw_date"])].itertuples():
        near = (high_only_ts - pd.Timestamp(r.draw_date)).abs().dt.days <= 60
        if (near & (high_only["winning_2d"] == r.winning_2d)).any():
            misdated.append(r.draw_date)
    merged = _clean(pd.concat([low[~low["draw_date"].isin(misdated)], high], ignore_index=True))
    both = low.merge(high, on="draw_date", suffixes=("_low", "_high"))
    diff = both[both["winning_2d_low"] != both["winning_2d_high"]]
    report = {
        "merge": f"{low_name} <- {high_name} (wins on conflict)",
        "rows": {low_name: int(len(low)), high_name: int(len(high)), "merged": int(len(merged))},
        "range_of_" + high_name: [high["draw_date"].min(), high["draw_date"].max()],
        "number_conflicts": [{"draw_date": r.draw_date, low_name: int(r.winning_2d_low),
                              high_name: int(r.winning_2d_high)} for r in diff.itertuples()],
        "misdated_dropped_from_" + low_name: misdated,
        "dates_added_by_" + high_name: sorted(set(high["draw_date"]) - set(low["draw_date"])),
    }
    return merged, report


def fetch_all_sources() -> tuple[pd.DataFrame, dict]:
    """Best available history. Sources are merged in rising order of trust:
    Hugging Face < GitHub < Kaggle; any unreachable source is skipped and reported."""
    fetchers = [("huggingface", fetch_remote), ("github", fetch_github), ("kaggle", fetch_kaggle)]
    merged, name, steps, errors = None, None, [], {}
    for src, fn in fetchers:
        try:
            df = fn()
        except Exception as exc:  # noqa: BLE001 - network, auth, parse: skip this source, keep going
            errors[src] = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("source %s unavailable: %s", src, errors[src])
            continue
        if merged is None:
            merged, name = df, src
        else:
            merged, rep = merge_sources(merged, df, name, src)
            steps.append(rep)
            name = f"{name}+{src}"
    if merged is None:
        raise DataError(f"no lottery source reachable: {errors}")
    moved = []
    for nominal, actual in DATE_CORRECTIONS.items():
        hit = merged["draw_date"] == nominal
        if hit.any():
            merged = merged[~(merged["draw_date"] == actual)]
            merged.loc[merged["draw_date"] == nominal, "draw_date"] = actual
            moved.append({"from": nominal, "to": actual})
    merged = _clean(merged)
    return merged, {"sources_used": name, "merged_rows": int(len(merged)), "steps": steps,
                    "date_corrections": moved, "source_errors": errors}


def sync_remote() -> tuple[pd.DataFrame, dict]:
    """(Re)build the master file from the remote sources, keeping locally entered draws that
    are newer than anything the sources contain."""
    import json
    remote, report = fetch_all_sources()
    kept = 0
    if HISTORY_PATH.exists():
        local = load_history()
        newer = local[local["draw_date"] > remote["draw_date"].max()]
        kept = len(newer)
        remote = pd.concat([remote, newer], ignore_index=True)
    report["local_draws_kept"] = int(kept)
    out = save_history(remote)
    SOURCE_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return out, report


def save_history(df: pd.DataFrame) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = _clean(df)
    tmp = HISTORY_PATH.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(HISTORY_PATH)  # atomic: never leave a half-written master file
    return df


def load_history(force_download: bool = False) -> pd.DataFrame:
    """Load the master dataset, downloading it on first run."""
    if force_download or not HISTORY_PATH.exists():
        return sync_remote()[0]
    df = pd.read_csv(HISTORY_PATH, dtype={"draw_date": str})
    if not {"draw_date", "winning_2d"}.issubset(df.columns):
        raise DataError(f"{HISTORY_PATH} is missing required columns")
    return _clean(df[["draw_date", "winning_2d"]])


def _norm_date(draw_date) -> str:
    if isinstance(draw_date, (date, datetime, pd.Timestamp)):
        d = pd.Timestamp(draw_date).date()
        return date(_be_to_ce(d.year), d.month, d.day).isoformat()
    return _parse_date_string(draw_date).isoformat()


def append_new_draw(draw_date, winning_2d, overwrite: bool = False) -> pd.DataFrame:
    """Add one official result. Refuses duplicate dates unless ``overwrite`` is set."""
    d = _norm_date(draw_date)
    n = int(winning_2d)
    if not 0 <= n <= 99:
        raise ValueError("winning_2d must be between 0 and 99")
    df = load_history()
    exists = df["draw_date"] == d
    if exists.any():
        if not overwrite:
            raise ValueError(f"a draw for {d} already exists ({int(df.loc[exists, 'winning_2d'].iloc[0]):02d})")
        df = df[~exists]
    df = pd.concat([df, pd.DataFrame([{"draw_date": d, "winning_2d": n}])], ignore_index=True)
    return save_history(df)


def delete_draw(draw_date) -> pd.DataFrame:
    """Remove the draw on ``draw_date``; raises if it does not exist."""
    d = _norm_date(draw_date)
    df = load_history()
    mask = df["draw_date"] == d
    if not mask.any():
        raise ValueError(f"no draw found for {d}")
    return save_history(df[~mask])


def import_draws(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Bulk-merge a user supplied table (same flexible column detection). Returns (history, n_added)."""
    new = standardize(raw)
    cur = load_history()
    merged = save_history(pd.concat([cur, new], ignore_index=True))
    return merged, len(merged) - len(cur)

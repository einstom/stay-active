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
        for low, orig in cols.items():
            if orig in exclude:
                continue
            if any(k in low for k in keys):
                return orig
        return None

    year_c = find("year", "ปี")
    month_c = find("month", "เดือน")
    day_c = find("day", "วัน") or (find("date") if year_c is not None and month_c is not None else None)
    num_c = find("2d", "two", "2 ตัว", "เลขท้าย", "num", "last2", "digit", "result", "winning",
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
        return save_history(fetch_remote())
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

"""Download, load and persist Tardis.dev `quotes` CSV datasets.

Tardis.dev serves the *first day of each month* without an API key
(https://docs.tardis.dev/downloadable-csv-files). Raw files are stored under
``data/`` which is git-ignored: they are never redistributed by this project.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import time
from pathlib import Path

import pandas as pd

DATASETS_URL = "https://datasets.tardis.dev/v1/{exchange}/{data_type}/{y:04d}/{m:02d}/{d:02d}/{symbol}.csv.gz"

# Expected schema of the normalized `quotes` data type (top of book).
QUOTES_COLUMNS = [
    "exchange",
    "symbol",
    "timestamp",  # exchange timestamp, microseconds since epoch (UTC)
    "local_timestamp",  # Tardis capture (arrival) timestamp, microseconds since epoch (UTC)
    "ask_amount",
    "ask_price",
    "bid_price",
    "bid_amount",
]
QUOTES_DTYPES = {
    "exchange": "category",
    "symbol": "category",
    "timestamp": "int64",
    "local_timestamp": "int64",
    "ask_amount": "float64",
    "ask_price": "float64",
    "bid_price": "float64",
    "bid_amount": "float64",
}


def dataset_url(exchange: str, data_type: str, date: dt.date, symbol: str) -> str:
    return DATASETS_URL.format(
        exchange=exchange, data_type=data_type, y=date.year, m=date.month, d=date.day, symbol=symbol
    )


def is_free_date(date: dt.date) -> bool:
    """Only the first day of a month is downloadable without an API key."""
    return date.day == 1


def raw_path(root: Path, exchange: str, data_type: str, date: dt.date, symbol: str) -> Path:
    return Path(root) / "raw" / "tardis" / exchange / data_type / f"{symbol}_{date.isoformat()}.csv.gz"


def download(
    exchange: str,
    data_type: str,
    date: dt.date,
    symbol: str,
    dest: Path,
    max_retries: int = 8,
    backoff_s: float = 15.0,
) -> Path:
    """Download one dataset file, retrying on HTTP 429 (anonymous rate limit)."""
    import requests

    if not is_free_date(date):
        raise ValueError(f"{date} is not the first day of a month; an API key would be required.")
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = dataset_url(exchange, data_type, date, symbol)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(max_retries):
        with requests.get(url, stream=True, timeout=120, allow_redirects=True) as r:
            if r.status_code == 429:
                time.sleep(backoff_s * (attempt + 1))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"GET {url} -> HTTP {r.status_code}: {r.text[:300]}")
            with open(tmp, "wb") as f:
                f.writelines(r.iter_content(1 << 20))
        tmp.rename(dest)
        return dest
    raise RuntimeError(f"GET {url} still rate-limited after {max_retries} attempts")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_quotes_csv(path: Path) -> pd.DataFrame:
    """Load a quotes CSV, enforcing the expected schema. Row (capture) order is preserved."""
    df = pd.read_csv(path, dtype=QUOTES_DTYPES)
    missing = set(QUOTES_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"quotes file missing columns: {sorted(missing)}")
    df = df[QUOTES_COLUMNS].copy()
    df["seq"] = range(len(df))  # capture-order tie breaker (see Tardis event-ordering FAQ)
    return df


def write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", compression="zstd", index=False)
    return path


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path, engine="pyarrow")

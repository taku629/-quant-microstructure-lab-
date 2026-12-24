"""Binance public data archive (https://data.binance.vision): download and load.

Files are daily zips, each with a ``.CHECKSUM`` companion holding its SHA-256.
Downloads are verified against it. Raw files are stored under ``data/`` (git-ignored).

Schemas (observed in the files used by this project):

* spot ``trades`` (no header): id, price, qty, quote_qty, time, is_buyer_maker,
  is_best_match. ``time`` is the exchange trade time; Binance spot archives use
  microseconds from 2025-01-01 and milliseconds before, so the unit is inferred
  from the magnitude and normalised to microseconds.
* USD-M futures ``bookTicker`` (with header): update_id, best_bid_price,
  best_bid_qty, best_ask_price, best_ask_qty, transaction_time, event_time
  (milliseconds). Tick-by-tick best bid/offer, no capture timestamp.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from .data import sha256

BASE_URL = "https://data.binance.vision/data"

SPOT_TRADE_COLUMNS = [
    "trade_id", "price", "qty", "quote_qty", "time", "is_buyer_maker", "is_best_match",
]
BOOKTICKER_COLUMNS = [
    "update_id", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty",
    "transaction_time", "event_time",
]


def archive_path(market: str, data_type: str, symbol: str, date: dt.date) -> str:
    """market: 'spot' or 'futures/um'."""
    return f"{market}/daily/{data_type}/{symbol}/{symbol}-{data_type}-{date.isoformat()}.zip"


def archive_url(market: str, data_type: str, symbol: str, date: dt.date) -> str:
    return f"{BASE_URL}/{archive_path(market, data_type, symbol, date)}"


def local_path(root: Path, market: str, data_type: str, symbol: str, date: dt.date) -> Path:
    return Path(root) / "raw" / "binance_vision" / archive_path(market, data_type, symbol, date)


def parse_checksum(text: str) -> str:
    """CHECKSUM files look like '<sha256>  <filename>'."""
    digest = text.strip().split()[0].lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"not a sha256 checksum: {text[:80]!r}")
    return digest


def download(market: str, data_type: str, symbol: str, date: dt.date, root: Path) -> Path:
    """Download a daily archive and verify it against the published SHA-256."""
    import requests

    dest = local_path(root, market, data_type, symbol, date)
    url = archive_url(market, data_type, symbol, date)
    r = requests.get(url + ".CHECKSUM", timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"GET {url}.CHECKSUM -> HTTP {r.status_code}")
    expected = parse_checksum(r.text)
    if not (dest.exists() and sha256(dest) == expected):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with requests.get(url, stream=True, timeout=300) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"GET {url} -> HTTP {resp.status_code}")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(1 << 20):
                    f.write(chunk)
        tmp.rename(dest)
    got = sha256(dest)
    if got != expected:
        raise RuntimeError(f"checksum mismatch for {dest}: {got} != {expected}")
    return dest


def to_microseconds(t: np.ndarray) -> np.ndarray:
    """Normalise epoch timestamps in s / ms / µs / ns to µs, by magnitude."""
    t = np.asarray(t, dtype=np.int64)
    if len(t) == 0:
        return t
    m = np.median(t)
    if m > 1e17:
        return t // 1000
    if m > 1e14:
        return t
    if m > 1e11:
        return t * 1000
    return t * 1_000_000


def load_spot_trades(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, header=None, names=SPOT_TRADE_COLUMNS,
        dtype={"trade_id": "int64", "price": "float64", "qty": "float64", "quote_qty": "float64",
               "time": "int64"},
    )
    for c in ("is_buyer_maker", "is_best_match"):
        df[c] = df[c].astype(str).str.lower().map({"true": True, "false": False})
    df["time_us"] = to_microseconds(df["time"].to_numpy())
    return df.drop(columns="time")


def load_futures_bookticker(path: Path) -> pd.DataFrame:
    """Load a bookTicker file without intermediate copies (files reach ~4 GB unzipped)."""
    dtypes = {"update_id": "int64", "best_bid_price": "float64", "best_bid_qty": "float64",
              "best_ask_price": "float64", "best_ask_qty": "float64",
              "transaction_time": "int64", "event_time": "int64"}
    df = pd.read_csv(path, usecols=BOOKTICKER_COLUMNS, dtype=dtypes)
    df.columns = ["update_id", "bid_price", "bid_amount", "ask_price", "ask_amount",
                  "transaction_time_us", "event_time_us"]
    for c in ("transaction_time_us", "event_time_us"):
        df[c] = to_microseconds(df[c].to_numpy())
    return df


FUTURES_TRADE_COLUMNS = ["id", "price", "qty", "quote_qty", "time", "is_buyer_maker"]


def load_futures_trades(path: Path) -> pd.DataFrame:
    """USD-M futures ``trades`` (header row; ``time`` in ms). Output uses the same
    column names as :func:`load_spot_trades` so that ``qml.trades`` applies."""
    df = pd.read_csv(path, dtype={"id": "int64", "price": "float64", "qty": "float64",
                                  "quote_qty": "float64", "time": "int64"})
    missing = set(FUTURES_TRADE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"futures trades file missing columns: {sorted(missing)}")
    out = pd.DataFrame({
        "trade_id": df["id"], "price": df["price"], "qty": df["qty"], "quote_qty": df["quote_qty"],
        "is_buyer_maker": df["is_buyer_maker"].astype(str).str.lower().map({"true": True, "false": False}),
        "time_us": to_microseconds(df["time"].to_numpy()),
    })
    return out


FUTURES_AGGTRADE_COLUMNS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
                            "transact_time", "is_buyer_maker"]


def load_futures_aggtrades(path: Path) -> pd.DataFrame:
    """USD-M futures ``aggTrades`` (header row; ``transact_time`` in ms).

    One row aggregates the fills of one taker order at one price, covering the
    trade ids ``first_trade_id … last_trade_id``. ``trade_id`` is set to the
    aggregate id so that ``qml.trades.validate_trades`` applies.
    """
    df = pd.read_csv(path, dtype={"agg_trade_id": "int64", "price": "float64", "quantity": "float64",
                                  "first_trade_id": "int64", "last_trade_id": "int64", "transact_time": "int64"})
    missing = set(FUTURES_AGGTRADE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"futures aggTrades file missing columns: {sorted(missing)}")
    return pd.DataFrame({
        "trade_id": df["agg_trade_id"], "price": df["price"], "qty": df["quantity"],
        "first_trade_id": df["first_trade_id"], "last_trade_id": df["last_trade_id"],
        "is_buyer_maker": df["is_buyer_maker"].astype(str).str.lower().map({"true": True, "false": False}),
        "time_us": to_microseconds(df["transact_time"].to_numpy()),
    })

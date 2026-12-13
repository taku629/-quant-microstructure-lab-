"""Per-day panel from Binance USD-M futures bookTicker (tick-by-tick L1) + trades.

Clocks (docs/phase3-plan.md):
* exchange clock: bookTicker ``transaction_time`` and trade ``time`` (column ``timestamp``
  in the book frame, ``time_us`` in the trades frame);
* observation clock: bookTicker ``event_time`` (column ``local_timestamp``, so the
  Phase 1 feature code applies unchanged); trades become observable at
  ``time + δ_pub`` with δ_pub = median(event_time − transaction_time) of the day.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import binance_archive, features, labels, ticks, trades
from .clean import validate_and_clean

HORIZONS_MS = (100, 500, 1000, 5000)
CONTEXT_MS = 5000  # longest look-back window used as an extra feature
GRID_MS = 100
TICK = 0.1


@dataclass
class Day:
    date: dt.date
    book: pd.DataFrame  # cleaned events with features, sorted by observation clock
    trades: pd.DataFrame  # validated, signed, with avail_us
    grid: pd.DataFrame  # point-in-time features and labels
    summary: dict
    tick: float = TICK


def off_tick(price: np.ndarray, tick: float) -> np.ndarray:
    """True where a price is not a multiple of the tick (e.g. 34417.43 with tick 0.1)."""
    x = np.asarray(price) / tick
    return np.abs(x - np.rint(x)) > 1e-6


def load_day(date: dt.date, root: Path, symbol: str = "BTCUSDT",
             tick: float | None = TICK) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load, filter and clean one symbol-day. ``tick=None`` infers the tick from the
    quoted prices (``qml.ticks``); the inferred value is then returned in the info dict."""
    bpath = binance_archive.download("futures/um", "bookTicker", symbol, date, root)
    tpath = binance_archive.download("futures/um", "trades", symbol, date, root)
    df = binance_archive.load_futures_bookticker(bpath)
    df.columns = ["timestamp" if c == "transaction_time_us" else "local_timestamp" if c == "event_time_us" else c
                  for c in df.columns]
    df["seq"] = df["update_id"].rank(method="first").astype(np.int64)
    inferred = {}
    if tick is None:
        tick, share = ticks.infer_tick(np.concatenate([df["bid_price"].to_numpy(), df["ask_price"].to_numpy()]))
        inferred = {"tick": tick, "tick_on_grid_share": share}
    off = off_tick(df["bid_price"].to_numpy(), tick) | off_tick(df["ask_price"].to_numpy(), tick)
    df = df[~off]
    book, brep = validate_and_clean(df)
    del df
    tr, trep = trades.validate_trades(binance_archive.load_futures_trades(tpath))
    return book, tr, inferred | {"n_off_tick_quotes_dropped": int(off.sum()),
                      "book_cleaning": brep.to_dict(), "trade_validation": trep.to_dict(),
                      "bookticker_sha256": binance_archive.sha256(bpath), "trades_sha256": binance_archive.sha256(tpath)}


def build_day(date: dt.date, root: Path, symbol: str = "BTCUSDT", tick: float | None = TICK) -> Day:
    book, tr, info = load_day(date, root, symbol, tick)
    tick = info.get("tick", tick)
    book = features.build_event_features(book, ofi_windows_ms=(), inplace=True)
    pub = (book["local_timestamp"] - book["timestamp"]).to_numpy()
    delta_pub_us = int(np.median(pub))
    tr = trades.sign_trades(tr, delta_pub_us)
    ts = book["local_timestamp"].to_numpy()
    # grid starts once both streams are running and a CONTEXT_MS history exists
    start = max(int(ts[0]), int(tr["avail_us"].iloc[0])) + CONTEXT_MS * 1000
    end = int(ts[-1])
    grid_t = labels.make_grid(ts, GRID_MS, start_us=start, end_us=end)
    g = labels.sample_on_grid(book, grid_t, ["mid", "spread", "obi", "wmid_dev_bps"])
    t = g["t_us"].to_numpy()
    g["spread_ticks"] = np.rint(g["spread"].to_numpy() / tick)
    for w in sorted(set(HORIZONS_MS) | {CONTEXT_MS}):
        g[f"ofi_{w}ms"] = features.ofi_over_window(book, t, w)
        g = pd.concat([g, trades.trade_flow_features(tr, t, w)], axis=1)
    g = pd.concat([g, labels.forward_returns(book, t, HORIZONS_MS, end)], axis=1)
    mid = book["mid"].to_numpy()
    lr = np.diff(np.log(g["mid"].to_numpy()[:: int(60_000 / GRID_MS)]))
    info.update({
        "date": date.isoformat(), "n_book_updates": len(book), "n_trades": len(tr),
        "delta_pub_ms_median": delta_pub_us / 1000,
        "delta_pub_ms_p99": float(np.quantile(pub, 0.99) / 1000),
        "first_book_utc": str(pd.to_datetime(ts[0], unit="us", utc=True)),
        "first_trade_utc": str(pd.to_datetime(tr["time_us"].iloc[0], unit="us", utc=True)),
        "last_book_utc": str(pd.to_datetime(end, unit="us", utc=True)),
        "max_book_gap_s": float(np.diff(ts).max() / 1e6),
        "mean_mid": float(mid.mean()), "spread_1tick_share": float(np.mean(np.rint(book["spread"].to_numpy() / tick) == 1)),
        "n_mid_changes": int(np.sum(np.diff(mid) != 0)),
        "realised_vol_1min_bps_annualised_pct": float(np.std(lr) * np.sqrt(525_600) * 100),
        "n_grid": len(g),
    })
    return Day(date, book, tr, g, info, tick)


def feature_sets(h: int) -> dict[str, list[str]]:
    """Feature lists per horizon; duplicates (h == CONTEXT_MS) are removed."""
    sets = {
        "OBI+OFI": ["obi", f"ofi_{h}ms"],
        "OBI+OFI+TFI": ["obi", f"ofi_{h}ms", f"tfi_{h}ms"],
        "full": ["obi", "spread_ticks", f"ofi_{h}ms", f"tfi_{h}ms", f"ntfi_{h}ms", f"ntrades_{h}ms",
                 f"ofi_{CONTEXT_MS}ms", f"tfi_{CONTEXT_MS}ms"],
    }
    return {k: list(dict.fromkeys(v)) for k, v in sets.items()}

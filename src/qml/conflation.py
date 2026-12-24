"""Conflate a tick-by-tick top-of-book stream to fixed-period snapshots.

Emulates a feed that publishes, at every period boundary, the book state as of
that boundary, and only when it changed since the last published snapshot
(as observed for the Tardis.dev Binance spot `quotes` in Phase 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STATE_COLS = ["bid_price", "bid_amount", "ask_price", "ask_amount"]


def conflate(events: pd.DataFrame, ts_col: str, period_us: int, phase_us: int = 0) -> pd.DataFrame:
    ts = events[ts_col].to_numpy()
    first = ((ts[0] - phase_us) // period_us + 1) * period_us + phase_us
    grid = np.arange(first, ts[-1] + period_us, period_us, dtype=np.int64)
    idx = np.searchsorted(ts, grid, side="right") - 1
    ok = idx >= 0
    grid, idx = grid[ok], idx[ok]
    snap = events.iloc[idx][STATE_COLS].reset_index(drop=True)
    changed = np.ones(len(snap), dtype=bool)
    changed[1:] = (snap.to_numpy()[1:] != snap.to_numpy()[:-1]).any(axis=1)
    out = snap[changed].reset_index(drop=True)
    out.insert(0, ts_col, grid[changed])
    out["src_index"] = idx[changed]
    return out

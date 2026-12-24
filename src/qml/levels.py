"""Touch-level events from top-of-book updates (docs/phase5-plan.md).

A **new level** appears when the best bid rises or the best ask falls: no order
can rest at a price better than the previous touch, so everything displayed at
the new touch was placed after the move. A **revealed level** appears when the
best bid falls or the best ask rises: the new touch is an older level whose
queue was built earlier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NEW, REVEALED = "new level", "revealed level"


def touch_events(book: pd.DataFrame, tick: float) -> pd.DataFrame:
    """Events from consecutive bookTicker rows (sorted by the observation clock).

    ``book`` columns: local_timestamp, bid_price, ask_price, bid_amount, ask_amount,
    and optionally obi. Returns one row per side that moved: t_obs_us, side (+1 bid
    / -1 ask), price, kind, size_at_event (displayed size at the new touch), obi.
    """
    t = book["local_timestamp"].to_numpy(np.int64)
    bt = np.rint(book["bid_price"].to_numpy(float) / tick).astype(np.int64)
    at = np.rint(book["ask_price"].to_numpy(float) / tick).astype(np.int64)
    obi = book["obi"].to_numpy(float) if "obi" in book.columns else np.full(len(book), np.nan)
    parts = []
    for side, ticks, px, qty, new_dir in ((1, bt, "bid_price", "bid_amount", 1), (-1, at, "ask_price", "ask_amount", -1)):
        d = np.diff(ticks)
        for kind, mask in ((NEW, d * new_dir > 0), (REVEALED, d * new_dir < 0)):
            i = np.flatnonzero(mask) + 1
            parts.append(pd.DataFrame({
                "t_obs_us": t[i], "side": np.full(len(i), side, np.int8),
                "price": book[px].to_numpy(float)[i], "kind": kind,
                "size_at_event": book[qty].to_numpy(float)[i], "obi": obi[i], "row": i,
            }))
    ev = pd.concat(parts, ignore_index=True)
    ev["_bid_first"] = -ev["side"]
    ev = ev.sort_values(["row", "_bid_first"], kind="mergesort")  # within an update: bid, then ask
    return ev.drop(columns=["row", "_bid_first"]).reset_index(drop=True)

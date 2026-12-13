"""Tick-size inference from quoted prices.

The data.binance.vision archives carry no instrument metadata, so the tick size is
inferred per symbol-day: the largest c in {1, 2, 5} x 10^k such that at least
``min_share`` of the prices are multiples of c (docs/phase4-plan.md).
"""

from __future__ import annotations

import numpy as np


def on_grid_share(prices: np.ndarray, tick: float) -> float:
    x = np.asarray(prices, dtype=float) / tick
    r = np.rint(x)
    return float(np.mean((np.abs(x - r) <= 1e-6) & (r >= 1)))  # a price must be at least one tick


def candidates(kmax: int = 5, kmin: int = -10) -> list[float]:
    """Descending candidate ticks, written as decimal literals (5e-05, 2e-05, 1e-05, ...)."""
    return [float(f"{m}e{k}") for k in range(kmax, kmin - 1, -1) for m in (5, 2, 1)]


def infer_tick(prices: np.ndarray, min_share: float = 0.999, max_check: int = 1_000_000) -> tuple[float, float]:
    """Return (tick, share of prices on that tick grid).

    Candidates are screened on an evenly spaced subsample of at most ``max_check``
    prices; the first candidate that passes is confirmed on all prices.
    """
    p = np.asarray(prices, dtype=float)
    p = p[np.isfinite(p) & (p > 0)]
    if len(p) == 0:
        raise ValueError("no valid prices")
    sub = p[:: max(1, len(p) // max_check)]
    for c in candidates():
        if on_grid_share(sub, c) >= min_share:
            share = on_grid_share(p, c)
            if share >= min_share:
                return c, share
    raise ValueError("no candidate tick fits the prices")

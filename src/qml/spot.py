"""Spot-market features for forecasting the perpetual (docs/phase6-plan.md, part B).

Spot trades carry only the spot engine's trade time. A spot trade is treated as
observable at ``avail_us = time_us + delay_us`` (``delay_us`` = δ_s, an explicit
assumption: the archive has no publish time). Every feature at decision time
``t`` uses only spot trades with ``avail_us <= t``.

All outputs are finite: where no spot trade is available yet, returns and the
basis deviation are 0 and flows are 0, so that models with and without spot
features are evaluated on exactly the same rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import trades as trades_mod


def available(spot: pd.DataFrame, delay_us: int) -> pd.DataFrame:
    """Signed spot trades with ``avail_us`` (``spot`` needs time_us, price, qty, is_buyer_maker)."""
    return trades_mod.sign_trades(spot, delay_us)


def last_price(avail_us: np.ndarray, price: np.ndarray, t_us: np.ndarray) -> np.ndarray:
    """Price of the last trade with avail_us <= t (NaN if none)."""
    i = np.searchsorted(avail_us, t_us, side="right") - 1
    out = np.asarray(price, dtype=float)[np.maximum(i, 0)]
    out[i < 0] = np.nan
    return out


def flow_features(sp: pd.DataFrame, t_us: np.ndarray, window_ms: int) -> pd.DataFrame:
    """s_tfi (signed base volume), s_ntfi (signed / total) and s_ret (bps) over (t - w, t]."""
    f = trades_mod.trade_flow_features(sp, t_us, window_ms)
    w = int(window_ms)
    a, p = sp["avail_us"].to_numpy(), sp["price"].to_numpy()
    p1 = last_price(a, p, t_us)
    p0 = last_price(a, p, t_us - w * 1000)
    with np.errstate(invalid="ignore"):
        ret = np.log(p1 / p0) * 1e4
    return pd.DataFrame({
        f"s_tfi_{w}ms": f[f"tfi_{w}ms"].to_numpy(),
        f"s_ntfi_{w}ms": f[f"ntfi_{w}ms"].to_numpy(),
        f"s_ret_{w}ms": np.nan_to_num(ret, nan=0.0),
    })


def basis_deviation(sp: pd.DataFrame, t_us: np.ndarray, mid: np.ndarray, grid_ms: int,
                    window_ms: int = 60_000) -> np.ndarray:
    """10^4 log(last spot price / perpetual mid) at t, minus its mean over the grid
    points in (t - window, t]. ``t_us`` must be a regular grid with step ``grid_ms``."""
    sp_last = last_price(sp["avail_us"].to_numpy(), sp["price"].to_numpy(), t_us)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.log(sp_last / np.asarray(mid, dtype=float)) * 1e4
    ok = np.isfinite(b)
    k = int(window_ms // grid_ms)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, b, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    hi = np.arange(1, len(b) + 1)
    lo = np.maximum(hi - k, 0)
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (cs[hi] - cs[lo]) / n
    return np.where(ok & (n > 0), b - mean, 0.0)


def spot_feature_frame(sp: pd.DataFrame, grid: pd.DataFrame, windows_ms, grid_ms: int) -> pd.DataFrame:
    """All spot features on a perpetual grid (columns ``t_us`` and ``mid``)."""
    t = grid["t_us"].to_numpy()
    parts = [flow_features(sp, t, w) for w in sorted(set(windows_ms))]
    out = pd.concat(parts, axis=1)
    out["basis_dev"] = basis_deviation(sp, t, grid["mid"].to_numpy(), grid_ms)
    return out


def spot_columns(h: int, context_ms: int = 5000) -> list[str]:
    """Spot features added to the Phase 4 ``full`` set for horizon ``h`` (deduplicated)."""
    return list(dict.fromkeys([f"s_tfi_{h}ms", f"s_ntfi_{h}ms", f"s_ret_{h}ms", "basis_dev",
                               f"s_tfi_{context_ms}ms"]))

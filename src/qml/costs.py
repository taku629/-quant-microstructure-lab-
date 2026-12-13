"""Executable returns and an illustrative taker rule.

This is a break-even analysis, NOT a backtest: fills are assumed at the quoted
best price at the decision time plus a reaction delay, for an infinitesimal
size, with no queue, no market impact and no adverse selection beyond what the
quotes show. Fees are a parameter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .labels import asof_index


def executable_returns(
    events: pd.DataFrame, t_us: np.ndarray, horizon_ms: float, delay_ms: float, data_end_us: int
) -> pd.DataFrame:
    """Round-trip returns in bps for a taker entering at t+d and exiting at t+d+h.

    long  = log(bid_exit / ask_entry), short = log(bid_entry / ask_exit);
    mid   = log(mid_exit / mid_entry) for reference.
    """
    ts = events["local_timestamp"].to_numpy()
    bid, ask = events["bid_price"].to_numpy(), events["ask_price"].to_numpy()
    d = int(round(delay_ms * 1000))
    h = int(round(horizon_ms * 1000))
    i0 = asof_index(ts, t_us + d)
    i1 = asof_index(ts, t_us + d + h)
    bad = (i0 < 0) | (t_us + d + h > data_end_us)
    i0 = np.maximum(i0, 0)
    mid0, mid1 = 0.5 * (bid[i0] + ask[i0]), 0.5 * (bid[i1] + ask[i1])
    out = pd.DataFrame({
        "long_bps": np.log(bid[i1] / ask[i0]) * 1e4,
        "short_bps": np.log(bid[i0] / ask[i1]) * 1e4,
        "mid_bps": np.log(mid1 / mid0) * 1e4,
    })
    out[bad] = np.nan
    return out


def taker_rule(
    pred_bps: np.ndarray, exe: pd.DataFrame, threshold_bps: float, fee_bps_per_side: float
) -> dict:
    """Trade in the direction of the prediction when |pred| > threshold."""
    pred = np.asarray(pred_bps)
    m = np.isfinite(pred) & (np.abs(pred) > threshold_bps) & exe["mid_bps"].notna().to_numpy()
    long = pred[m] > 0
    mid_pnl = np.where(long, 1, -1) * exe["mid_bps"].to_numpy()[m]
    exe_pnl = np.where(long, exe["long_bps"].to_numpy()[m], exe["short_bps"].to_numpy()[m])
    net = exe_pnl - 2 * fee_bps_per_side
    n = int(m.sum())

    def mean(x):
        return float(np.mean(x)) if n else float("nan")

    return {
        "threshold_bps": threshold_bps, "fee_bps_per_side": fee_bps_per_side, "n_trades": n,
        "mean_mid_pnl_bps": mean(mid_pnl), "mean_exec_pnl_bps": mean(exe_pnl),
        "mean_net_pnl_bps": mean(net), "hit_rate_mid": mean(mid_pnl > 0),
        "share_net_positive": mean(net > 0),
    }

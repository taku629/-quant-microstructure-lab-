"""Forward-looking labels and point-in-time sampling.

Clock: all decisions are on the *local* (arrival) clock, because that is when a
trading system could have observed the information. A label for decision time t
and horizon h is the log mid return from the last quote observed at or before t
to the last quote observed at or before t + h.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS_MS = (100, 500, 1000, 5000)


def asof_index(ts_us: np.ndarray, query_us: np.ndarray) -> np.ndarray:
    """Index of the last event with ts <= query (-1 if none)."""
    return np.searchsorted(ts_us, query_us, side="right") - 1


def make_grid(ts_us: np.ndarray, step_ms: int, start_us: int | None = None, end_us: int | None = None):
    start = int(ts_us[0]) if start_us is None else int(start_us)
    end = int(ts_us[-1]) if end_us is None else int(end_us)
    step = step_ms * 1000
    first = -(-start // step) * step  # ceil to grid
    return np.arange(first, end + 1, step, dtype=np.int64)


def sample_on_grid(events: pd.DataFrame, grid_us: np.ndarray, cols: list[str]) -> pd.DataFrame:
    """Point-in-time (as-of) snapshot of ``cols`` at each grid time."""
    ts = events["local_timestamp"].to_numpy()
    idx = asof_index(ts, grid_us)
    ok = idx >= 0
    out = pd.DataFrame({"t_us": grid_us[ok]})
    for c in cols:
        out[c] = events[c].to_numpy()[idx[ok]]
    out["age_us"] = out["t_us"].to_numpy() - ts[idx[ok]]  # staleness of last quote
    return out


def forward_returns(
    events: pd.DataFrame,
    decision_us: np.ndarray,
    horizons_ms=HORIZONS_MS,
    data_end_us: int | None = None,
    delay_ms: float = 0.0,
) -> pd.DataFrame:
    """Forward log mid returns in bps; NaN when the window exceeds the end of data.

    With ``delay_ms > 0`` the return is measured from t + delay to t + delay + h,
    i.e. it is the move still available to a system that needs ``delay`` to react.
    """
    ts = events["local_timestamp"].to_numpy()
    mid = events["mid"].to_numpy()
    end = int(ts[-1]) if data_end_us is None else int(data_end_us)
    d = int(round(delay_ms * 1000))
    i0 = asof_index(ts, decision_us + d)
    out = {}
    for h in horizons_ms:
        tq = decision_us + d + h * 1000
        i1 = asof_index(ts, tq)
        r = np.log(mid[i1] / mid[np.maximum(i0, 0)]) * 1e4
        r = np.where((i0 < 0) | (tq > end), np.nan, r)
        out[f"ret_{h}ms"] = r
    return pd.DataFrame(out)


def backward_returns(events: pd.DataFrame, decision_us: np.ndarray, horizons_ms=HORIZONS_MS):
    """Past log mid returns over (t-h, t] in bps: used for contemporaneous analysis."""
    ts = events["local_timestamp"].to_numpy()
    mid = events["mid"].to_numpy()
    i1 = asof_index(ts, decision_us)
    out = {}
    for h in horizons_ms:
        i0 = asof_index(ts, decision_us - h * 1000)
        r = np.log(mid[np.maximum(i1, 0)] / mid[np.maximum(i0, 0)]) * 1e4
        out[f"pastret_{h}ms"] = np.where((i0 < 0) | (i1 < 0), np.nan, r)
    return pd.DataFrame(out)


def direction_label(ret_bps: np.ndarray, eps_bps: float = 0.0) -> np.ndarray:
    """-1 / 0 / +1 with a dead zone |r| <= eps (NaN preserved)."""
    lab = np.sign(ret_bps) * (np.abs(ret_bps) > eps_bps)
    return np.where(np.isnan(ret_bps), np.nan, lab)

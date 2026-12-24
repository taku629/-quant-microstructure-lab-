"""Statistics separating contemporaneous explanatory power from predictive power.

* Contemporaneous: feature measured over (t-h, t] vs mid return over (t-h, t].
  This describes price formation and is NOT a forecast.
* Predictive: feature observable at t vs mid return over (t, t+h].

To limit the effect of overlapping label windows on dependence estimates, all
statistics are computed on a sub-sample with stride >= h (non-overlapping labels).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def nonoverlap_mask(t_us: np.ndarray, horizon_ms: int, grid_step_ms: int) -> np.ndarray:
    stride = max(1, int(np.ceil(horizon_ms / grid_step_ms)))
    return (np.arange(len(t_us)) % stride) == 0


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return pearson(pd.Series(x[m]).rank().to_numpy(), pd.Series(y[m]).rank().to_numpy())


def ols_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    X = np.column_stack([np.ones(m.sum()), x[m]])
    beta, *_ = np.linalg.lstsq(X, y[m], rcond=None)
    return float(beta[0]), float(beta[1])


def oos_r2(y: np.ndarray, yhat: np.ndarray) -> float:
    """Out-of-sample R^2 against a zero-return benchmark (Campbell & Thompson 2008 style)."""
    m = np.isfinite(y) & np.isfinite(yhat)
    if m.sum() == 0:
        return float("nan")
    return float(1 - np.sum((y[m] - yhat[m]) ** 2) / np.sum(y[m] ** 2))


def hit_rate(signal: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Sign agreement among samples where both signal and return are non-zero."""
    m = np.isfinite(signal) & np.isfinite(y) & (signal != 0) & (y != 0)
    n = int(m.sum())
    return (float(np.mean(np.sign(signal[m]) == np.sign(y[m]))) if n else float("nan")), n


def quantile_table(x: np.ndarray, y: np.ndarray, q: int = 10) -> pd.DataFrame:
    m = np.isfinite(x) & np.isfinite(y)
    d = pd.DataFrame({"x": x[m], "y": y[m]})
    d["bin"] = pd.qcut(d["x"].rank(method="first"), q, labels=False)
    g = d.groupby("bin")
    t = g.agg(x_mean=("x", "mean"), y_mean=("y", "mean"), y_std=("y", "std"), n=("y", "size"))
    t["y_se"] = t["y_std"] / np.sqrt(t["n"])
    return t.reset_index()

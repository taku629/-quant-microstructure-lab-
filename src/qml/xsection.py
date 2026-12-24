"""Cross-sectional statistics for Phase 4 (docs/phase4-plan.md)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def mean_se(x) -> tuple[float, float, int]:
    x = pd.Series(x).dropna()
    n = len(x)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"), n


def _ranks(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank().to_numpy()


def spearman_exact(x: np.ndarray, y: np.ndarray, alternative: str = "greater") -> tuple[float, float]:
    """Spearman's rho and its exact one-sided permutation p-value (all n! orderings).

    p = share of orderings of y whose rho is >= (greater) or <= (less) the observed rho,
    the observed ordering included. Intended for small n (n = 9: 362,880 orderings).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) != len(y) or len(x) > 10 or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("need equal-length finite inputs with n <= 10")
    rx, ry = _ranks(x), _ranks(y)
    rx_c = rx - rx.mean()
    den = np.sqrt(np.sum(rx_c ** 2) * np.sum((ry - ry.mean()) ** 2))
    obs = float(np.sum(rx_c * (ry - ry.mean())) / den)
    perms = np.array(list(itertools.permutations(ry)), dtype=float)
    rho = (perms - ry.mean()) @ rx_c / den
    tol = 1e-12
    if alternative == "greater":
        p = float(np.mean(rho >= obs - tol))
    elif alternative == "less":
        p = float(np.mean(rho <= obs + tol))
    else:
        raise ValueError(alternative)
    return obs, p


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Plain OLS coefficients; rows with any non-finite value are dropped."""
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    beta, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
    return beta


def markout_regression(fills: pd.DataFrame, median_trade_qty: float, y: str = "markout_1000ms",
                       min_fills: int = 50) -> dict | None:
    """Regress a fill's markout on side*OBI, log(Q0 / median trade size), side and a constant."""
    f = fills[np.isfinite(fills[y].to_numpy())]
    if len(f) < min_fills:
        return None
    side = f["side"].to_numpy(float)
    X = np.column_stack([np.ones(len(f)), side * f["obi"].to_numpy(float),
                         np.log(f["q0"].to_numpy(float) / median_trade_qty), side])
    b = ols(f[y].to_numpy(float), X)
    return {"const": b[0], "side_obi": b[1], "log_queue": b[2], "side": b[3], "n_fills": len(f)}

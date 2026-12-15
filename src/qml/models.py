"""Linear models with leakage-safe preprocessing (all statistics from train only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    alpha: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + ((X - self.mean) / self.scale) @ self.coef


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float, w: np.ndarray | None = None) -> Ridge:
    """Ridge on standardised features; intercept unpenalised. Rows with NaN dropped.

    ``w``: non-negative row weights. The same estimator is then computed on the weighted
    empirical distribution: weighted feature means and scales, weighted least squares, and
    the penalty ``alpha`` times the sum of the weights (``alpha * n`` when every weight is 1).
    Without ``w`` the computation is exactly the unweighted one."""
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if w is not None:
        return _fit_ridge_weighted(X[m], y[m], alpha, np.asarray(w, dtype=float)[m])
    X, y = X[m], y[m]
    mean = X.mean(0)
    scale = X.std(0)
    scale = np.where(scale > 0, scale, 1.0)
    Z = (X - mean) / scale
    yc = y - y.mean()
    p = Z.shape[1]
    coef = np.linalg.solve(Z.T @ Z + alpha * len(y) * np.eye(p), Z.T @ yc)
    return Ridge(mean=mean, scale=scale, coef=coef, intercept=float(y.mean()), alpha=alpha)


def _fit_ridge_weighted(X: np.ndarray, y: np.ndarray, alpha: float, w: np.ndarray) -> Ridge:
    if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    sw = w.sum()
    mean = w @ X / sw
    scale = np.sqrt(w @ (X - mean) ** 2 / sw)
    scale = np.where(scale > 0, scale, 1.0)
    Z = (X - mean) / scale
    ybar = float(w @ y / sw)
    Zw = Z * w[:, None]
    coef = np.linalg.solve(Zw.T @ Z + alpha * sw * np.eye(Z.shape[1]), Zw.T @ (y - ybar))
    return Ridge(mean=mean, scale=scale, coef=coef, intercept=ybar, alpha=alpha)


def select_alpha(X_tr, y_tr, X_va, y_va, alphas, score, w_tr=None) -> tuple[float, dict]:
    """Choose alpha maximising ``score(y_va, yhat_va)``; train never sees validation.
    ``w_tr``: training row weights (see :func:`fit_ridge`); validation is unweighted."""
    scores = {}
    for a in alphas:
        mdl = fit_ridge(X_tr, y_tr, a) if w_tr is None else fit_ridge(X_tr, y_tr, a, w_tr)
        scores[a] = score(y_va, mdl.predict(X_va))
    best = max(scores, key=lambda a: (np.nan_to_num(scores[a], nan=-np.inf), -a))
    return best, scores

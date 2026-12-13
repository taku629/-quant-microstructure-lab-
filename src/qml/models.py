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


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> Ridge:
    """Ridge on standardised features; intercept unpenalised. Rows with NaN dropped."""
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[m], y[m]
    mean = X.mean(0)
    scale = X.std(0)
    scale = np.where(scale > 0, scale, 1.0)
    Z = (X - mean) / scale
    yc = y - y.mean()
    p = Z.shape[1]
    coef = np.linalg.solve(Z.T @ Z + alpha * len(y) * np.eye(p), Z.T @ yc)
    return Ridge(mean=mean, scale=scale, coef=coef, intercept=float(y.mean()), alpha=alpha)


def select_alpha(X_tr, y_tr, X_va, y_va, alphas, score) -> tuple[float, dict]:
    """Choose alpha maximising ``score(y_va, yhat_va)``; train never sees validation."""
    scores = {}
    for a in alphas:
        mdl = fit_ridge(X_tr, y_tr, a)
        scores[a] = score(y_va, mdl.predict(X_va))
    best = max(scores, key=lambda a: (np.nan_to_num(scores[a], nan=-np.inf), -a))
    return best, scores

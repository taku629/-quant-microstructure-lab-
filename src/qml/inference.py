"""Moving-block bootstrap for dependent samples (Künsch 1989; Lahiri 2003)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def block_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    block_len = max(1, min(block_len, n))
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel()
    return idx[:n]


def block_bootstrap(
    stat: Callable[..., float],
    arrays: tuple[np.ndarray, ...],
    block_len: int = 50,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Percentile CI of ``stat(*arrays)``; rows of all arrays are resampled jointly."""
    arrays = tuple(np.asarray(a) for a in arrays)
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    point = float(stat(*arrays))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = block_indices(n, block_len, rng)
        draws[b] = stat(*(a[idx] for a in arrays))
    lo, hi = np.nanquantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"point": point, "lo": float(lo), "hi": float(hi), "se": float(np.nanstd(draws)),
            "block_len": block_len, "n_boot": n_boot, "n": n}

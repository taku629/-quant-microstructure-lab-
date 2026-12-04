"""Chronological train / validation / test splits with purging.

A sample at decision time t with label horizon h uses information up to t+h.
It is kept in segment [start, end) only if t >= start and t + h_max < end, so no
label window straddles a split boundary (purging, cf. Lopez de Prado 2018).
"""

from __future__ import annotations

import numpy as np

DEFAULT_FRACTIONS = (0.6, 0.2, 0.2)


def chronological_bounds(start_us: int, end_us: int, fractions=DEFAULT_FRACTIONS) -> list[tuple[int, int]]:
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    edges = [start_us]
    acc = 0.0
    for f in fractions[:-1]:
        acc += f
        edges.append(int(start_us + acc * (end_us - start_us)))
    edges.append(end_us + 1)
    return list(zip(edges[:-1], edges[1:]))


def assign_split(t_us: np.ndarray, bounds, max_horizon_us: int, names=("train", "val", "test")):
    out = np.full(len(t_us), None, dtype=object)
    for name, (lo, hi) in zip(names, bounds):
        m = (t_us >= lo) & (t_us + max_horizon_us < hi)
        out[m] = name
    return out

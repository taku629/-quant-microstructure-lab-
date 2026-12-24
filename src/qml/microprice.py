"""Micro-price of Stoikov (2018), "The micro-price: a high-frequency estimator of
future prices", Quantitative Finance 18(12).

State x = (spread in ticks s, imbalance bin i) with imbalance I = q_b / (q_b + q_a).
The paper restricts mid changes to K = {±0.5, ±1} ticks (large-tick assets); on
conflated data larger jumps are common, so the restriction is a parameter here.
Observations are consecutive samples (x_t, x_{t+1}, ΔM) taken at a fixed step.
With symmetrisation (each observation is mirrored: I -> 1 - I, ΔM -> -ΔM):

* Q[x, y]: P(next state y and mid unchanged | x)
* R[x, k]: P(mid changes by K_k | x)
* T[x, y]: P(next state y and mid changed | x)

G1 = (I - Q)^{-1} R K is the expected next mid change, B = (I - Q)^{-1} T the
state distribution right after a mid change, and the micro-price adjustment is
g* = sum_{n>=0} B^n G1, truncated at ``n_iter`` terms (the paper uses 6).
The micro-price is mid + g*(x).

All estimation uses the samples passed to ``fit`` only (training period).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MicropriceModel:
    tick: float
    n_imb: int
    n_spread: int
    max_jump_ticks: float | None  # admissible |mid change| (None: all)
    g: np.ndarray  # adjustment per state, price units (NaN for unvisited states)
    counts: np.ndarray  # number of (symmetrised) observations per state
    G1: np.ndarray
    converged_change: float  # max |g_n - g_{n-1}| at the last iteration
    n_changes: int  # mid changes in the (unsymmetrised) sample
    n_discarded: int  # of which discarded as too large

    def state(self, imb: np.ndarray, spread_ticks: np.ndarray) -> np.ndarray:
        return state_index(imb, spread_ticks, self.n_imb, self.n_spread)

    def adjustment(self, imb: np.ndarray, spread_ticks: np.ndarray, first_term_only: bool = False) -> np.ndarray:
        """g*(x) in price units; with ``first_term_only`` the one-step term G1(x),
        i.e. the expected size of the next mid change (NaN outside the state space)."""
        x = self.state(imb, spread_ticks)
        out = np.full(len(x), np.nan)
        ok = x >= 0
        src = np.where(self.counts > 0, self.G1, np.nan) if first_term_only else self.g
        out[ok] = src[x[ok]]
        return out


def imbalance_bin(imb: np.ndarray, n_imb: int) -> np.ndarray:
    return np.clip((np.asarray(imb) * n_imb).astype(int), 0, n_imb - 1)


def state_index(imb, spread_ticks, n_imb: int, n_spread: int) -> np.ndarray:
    """-1 for spreads outside 1..n_spread ticks."""
    s = np.rint(np.asarray(spread_ticks)).astype(int)
    i = imbalance_bin(imb, n_imb)
    x = (s - 1) * n_imb + i
    return np.where((s >= 1) & (s <= n_spread), x, -1)


def fit(
    imb: np.ndarray,
    spread_ticks: np.ndarray,
    mid: np.ndarray,
    tick: float,
    n_imb: int = 10,
    n_spread: int = 1,
    max_jump_ticks: float | None = 1.0,
    n_iter: int = 6,
    valid_pair: np.ndarray | None = None,
) -> MicropriceModel:
    """Estimate from consecutive samples.

    ``max_jump_ticks=1.0`` reproduces the paper's admissible set
    K = {±0.5, ±1} ticks (larger mid jumps are discarded). ``None`` keeps every
    observed jump: R K is then the empirical mean signed jump per state, which
    is the same estimator without the small-jump restriction.
    ``valid_pair[t]`` (optional) marks whether the pair (t, t+1) may be used,
    e.g. False across split boundaries or gaps.
    """
    N = n_imb * n_spread
    x = state_index(imb, spread_ticks, n_imb, n_spread)
    i = imbalance_bin(imb, n_imb)
    xm = np.where(x >= 0, x - i + (n_imb - 1 - i), -1)  # mirrored state: I -> 1 - I
    dm = np.diff(np.asarray(mid)) / tick
    x0, x1, xm0, xm1 = x[:-1], x[1:], xm[:-1], xm[1:]
    ok = (x0 >= 0) & (x1 >= 0)
    if valid_pair is not None:
        ok &= np.asarray(valid_pair[: len(dm)], dtype=bool)
    same = np.isclose(dm, 0.0)
    kept = ~same if max_jump_ticks is None else (~same & (np.abs(dm) <= max_jump_ticks + 1e-9))
    n_changes = int((ok & ~same).sum())
    n_discarded = int((ok & ~same & ~kept).sum())
    Qc = np.zeros((N, N))
    Tc = np.zeros((N, N))
    rk = np.zeros(N)  # sum of signed jumps (ticks) per state
    nk = np.zeros(N)  # number of kept jumps per state
    for a0, a1, sgn in ((x0, x1, 1.0), (xm0, xm1, -1.0)):
        m0 = ok & same
        np.add.at(Qc, (a0[m0], a1[m0]), 1)
        m1 = ok & kept
        np.add.at(rk, a0[m1], sgn * dm[m1])
        np.add.at(nk, a0[m1], 1)
        np.add.at(Tc, (a0[m1], a1[m1]), 1)
    tot = Qc.sum(1) + nk
    with np.errstate(invalid="ignore", divide="ignore"):
        inv_tot = np.where(tot > 0, 1.0 / tot, 0.0)
    Q, T = Qc * inv_tot[:, None], Tc * inv_tot[:, None]
    RK = rk * inv_tot
    A = np.linalg.pinv(np.eye(N) - Q)
    G1 = A @ RK
    B = A @ T
    g = G1.copy()
    term = G1.copy()
    change = np.inf
    for _ in range(n_iter - 1):
        term = B @ term
        g_new = g + term
        change = float(np.max(np.abs(g_new - g)))
        g = g_new
    g = np.where(tot > 0, g, np.nan) * tick
    return MicropriceModel(tick=tick, n_imb=n_imb, n_spread=n_spread, max_jump_ticks=max_jump_ticks,
                           g=g, counts=tot, G1=G1 * tick, converged_change=change * tick,
                           n_changes=n_changes, n_discarded=n_discarded)


def next_mid_change(ts_us: np.ndarray, mid: np.ndarray, t_us: np.ndarray, end_us: int | None = None):
    """For each decision time t: the first mid different from mid(asof(t)) among
    events after asof(t), and its time. NaN if no change before ``end_us``."""
    ts_us, mid = np.asarray(ts_us), np.asarray(mid)
    n = len(mid)
    # index of the next event whose mid differs from the current one
    change = np.flatnonzero(np.diff(mid) != 0) + 1  # positions where mid changes
    i0 = np.searchsorted(ts_us, t_us, side="right") - 1
    pos = np.searchsorted(change, np.maximum(i0, 0), side="right")
    has = pos < len(change)
    j = np.where(has, change[np.minimum(pos, len(change) - 1)], n - 1)
    t_next = np.where(has, ts_us[j], np.iinfo(np.int64).max)
    out_mid = np.where(has & (i0 >= 0), mid[j], np.nan)
    if end_us is not None:
        out_mid = np.where(t_next <= end_us, out_mid, np.nan)
    return out_mid, np.where(has, t_next, -1)

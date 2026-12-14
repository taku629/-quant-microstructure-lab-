"""Lead-lag between two trade streams on fixed time bins (docs/phase6-plan.md, part A).

Each stream is reduced to the last trade price at the end of every bin
(previous-tick sampling) and to log returns per bin. The cross-correlation
C(l) = corr(a_k, b_{k+l}) is computed for lags l = -L .. L bins; l > 0 means a
move in ``a`` precedes the move in ``b``. The lead-lag ratio
sum_{l>0} C(l)^2 / sum_{l<0} C(l)^2 is above 1 when ``a`` leads
(Huth & Abergel 2014 use the same ratio with the Hayashi-Yoshida estimator).

Bins are half-open on the left: bin k covers (start + k*w, start + (k+1)*w].
"""

from __future__ import annotations

import numpy as np


def common_window(times_a: np.ndarray, times_b: np.ndarray, bin_us: int) -> tuple[int, int]:
    """(start, n_bins) covering the span where both streams have traded.

    ``start`` is the first bin edge at or after both first trades, so that both
    last-trade prices exist at every bin end; the window ends at the earlier of
    the two last trades.
    """
    first = max(int(times_a[0]), int(times_b[0]))
    last = min(int(times_a[-1]), int(times_b[-1]))
    start = -(-first // bin_us) * bin_us  # ceil to a bin edge
    n = (last - start) // bin_us
    if n < 2:
        raise ValueError("streams do not overlap by two bins")
    return start, int(n)


def last_price_at_bin_ends(time_us: np.ndarray, price: np.ndarray, start: int, n_bins: int,
                           bin_us: int) -> np.ndarray:
    """Last trade price with time <= each bin end; NaN before the first trade.

    Trades with equal times keep their input (trade-id) order; the last one wins.
    """
    ends = start + bin_us * np.arange(1, n_bins + 1, dtype=np.int64)
    i = np.searchsorted(time_us, ends, side="right") - 1
    out = np.asarray(price, dtype=float)[np.maximum(i, 0)]
    out[i < 0] = np.nan
    return out


def bin_returns(time_us: np.ndarray, price: np.ndarray, start: int, n_bins: int, bin_us: int) -> np.ndarray:
    """Log return of the previous-tick price over each bin, in bps (first bin from ``start``)."""
    p_end = last_price_at_bin_ends(time_us, price, start - bin_us, n_bins + 1, bin_us)
    return np.diff(np.log(p_end)) * 1e4


def bin_sums(time_us: np.ndarray, x: np.ndarray, start: int, n_bins: int, bin_us: int) -> np.ndarray:
    """Sum of ``x`` over the trades in each bin."""
    t = np.asarray(time_us, dtype=np.int64)
    k = (t - start - 1) // bin_us  # (edge, edge + w] -> k
    m = (k >= 0) & (k < n_bins)
    return np.bincount(k[m], weights=np.asarray(x, dtype=float)[m], minlength=n_bins)


def cross_correlation(a: np.ndarray, b: np.ndarray, max_lag: int) -> np.ndarray:
    """C(l) = corr(a_k, b_{k+l}) for l = -max_lag .. max_lag (index l + max_lag).

    Both series are standardised once over the full sample; each lag averages the
    products over its overlapping part. NaNs are not allowed.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("a and b must be finite and of equal length")
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.full(2 * max_lag + 1, np.nan)
    za, zb = (a - a.mean()) / sa, (b - b.mean()) / sb
    n = len(a)
    out = np.empty(2 * max_lag + 1)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            out[lag + max_lag] = np.dot(za[: n - lag], zb[lag:]) / (n - lag)
        else:
            out[lag + max_lag] = np.dot(za[-lag:], zb[: n + lag]) / (n + lag)
    return out


def lead_lag_ratio(ccf: np.ndarray, min_lag: int = 1, max_lag: int | None = None) -> float:
    """sum_{l=min..max} C(l)^2 / sum_{l=min..max} C(-l)^2 for a ccf from :func:`cross_correlation`."""
    L = (len(ccf) - 1) // 2
    hi = L if max_lag is None else max_lag
    pos = np.sum(ccf[L + min_lag: L + hi + 1] ** 2)
    neg = np.sum(ccf[L - hi: L - min_lag + 1] ** 2)
    return float(pos / neg) if neg > 0 else float("nan")


def sparse_bins(time_us: np.ndarray, x: np.ndarray, start: int, n_bins: int, bin_us: int) -> tuple[np.ndarray, np.ndarray]:
    """Bin index and summed value of the non-empty bins (same bins as :func:`bin_sums`)."""
    t = np.asarray(time_us, dtype=np.int64)
    k = (t - start - 1) // bin_us
    m = (k >= 0) & (k < n_bins)
    idx, inv = np.unique(k[m], return_inverse=True)
    return idx, np.bincount(inv, weights=np.asarray(x, dtype=float)[m], minlength=len(idx))


def sparse_returns(time_us: np.ndarray, price: np.ndarray, start: int, n_bins: int,
                   bin_us: int) -> tuple[np.ndarray, np.ndarray]:
    """Non-zero bins of :func:`bin_returns`: (bin index, return in bps)."""
    t = np.asarray(time_us, dtype=np.int64)
    p = np.asarray(price, dtype=float)
    k = (t - start - 1) // bin_us
    first = np.searchsorted(k, 0)  # trades at or before ``start`` give the opening price
    if first == 0:
        raise ValueError("no trade at or before the window start")
    last_in_bin = np.r_[k[1:] != k[:-1], True]  # last trade of each bin (k is non-decreasing)
    sel = last_in_bin & (k >= 0) & (k < n_bins)
    kb, pb = k[sel], p[sel]
    prev = np.r_[p[first - 1], pb[:-1]]
    r = np.log(pb / prev) * 1e4
    nz = r != 0
    return kb[nz], r[nz]


def sparse_cross_correlation(ia: np.ndarray, va: np.ndarray, ib: np.ndarray, vb: np.ndarray, n: int,
                             max_lag: int) -> np.ndarray:
    """:func:`cross_correlation` for series given by their non-zero bins.

    Exact for the same definition (full-sample standardisation, average over the
    overlapping part), but costs O(pairs within ``max_lag``) instead of O(n · lags),
    so it can run on 1 ms bins (86.4 M per day).
    """
    ia, ib = np.asarray(ia, dtype=np.int64), np.asarray(ib, dtype=np.int64)
    va, vb = np.asarray(va, dtype=float), np.asarray(vb, dtype=float)
    ma, mb = va.sum() / n, vb.sum() / n
    sa = np.sqrt(np.sum(va ** 2) / n - ma ** 2)
    sb = np.sqrt(np.sum(vb ** 2) / n - mb ** 2)
    if sa == 0 or sb == 0:
        return np.full(2 * max_lag + 1, np.nan)
    lo = np.searchsorted(ib, ia - max_lag, side="left")
    hi = np.searchsorted(ib, ia + max_lag, side="right")
    cnt = hi - lo
    ii = np.repeat(np.arange(len(ia)), cnt)
    jj = np.repeat(lo - np.cumsum(np.r_[0, cnt[:-1]]), cnt) + np.arange(cnt.sum())
    lag = ib[jj] - ia[ii]
    sab = np.bincount(lag + max_lag, weights=va[ii] * vb[jj], minlength=2 * max_lag + 1)
    ca = np.r_[0.0, np.cumsum(va)]
    cb = np.r_[0.0, np.cumsum(vb)]

    def sum_a(k0, k1):  # sum of a over bins [k0, k1)
        return ca[np.searchsorted(ia, k1)] - ca[np.searchsorted(ia, k0)]

    def sum_b(k0, k1):
        return cb[np.searchsorted(ib, k1)] - cb[np.searchsorted(ib, k0)]

    out = np.empty(2 * max_lag + 1)
    for lg in range(-max_lag, max_lag + 1):
        if lg >= 0:  # pairs (a_k, b_{k+lg}), k in [0, n - lg)
            m_ = n - lg
            s_a, s_b = sum_a(0, n - lg), sum_b(lg, n)
        else:  # k in [-lg, n)
            m_ = n + lg
            s_a, s_b = sum_a(-lg, n), sum_b(0, n + lg)
        cov = sab[lg + max_lag] - mb * s_a - ma * s_b + m_ * ma * mb
        out[lg + max_lag] = cov / (m_ * sa * sb)
    return out

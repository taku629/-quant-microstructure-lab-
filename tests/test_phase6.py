"""Phase 6: lead-lag estimator and spot features (no look-ahead)."""

import numpy as np
import pandas as pd
import pytest

from qml import leadlag, spot


def _stream(times_ms, prices):
    return np.asarray(times_ms, dtype=np.int64) * 1000, np.asarray(prices, dtype=float)


def test_bin_edges_are_left_open():
    t, p = _stream([0, 10, 10, 25], [100.0, 101.0, 102.0, 103.0])
    # bins of 10 ms from 0: (0,10], (10,20], (20,30]
    last = leadlag.last_price_at_bin_ends(t, p, 0, 3, 10_000)
    assert last.tolist() == [102.0, 102.0, 103.0]  # equal times: last trade wins
    r = leadlag.bin_returns(t, p, 0, 3, 10_000)
    assert r[0] == pytest.approx(np.log(102 / 100) * 1e4)
    assert r[1] == 0.0
    s = leadlag.bin_sums(t, np.array([1.0, 2.0, 3.0, 4.0]), 0, 3, 10_000)
    assert s.tolist() == [5.0, 0.0, 4.0]  # the trade at exactly 0 is outside (0, 10]


def test_common_window_starts_after_both_first_trades():
    a = np.array([5_000, 50_000], dtype=np.int64)
    b = np.array([12_000, 40_000], dtype=np.int64)
    start, n = leadlag.common_window(a, b, 10_000)
    assert start == 20_000 and n == 2


def test_lead_lag_detects_known_lag():
    rng = np.random.default_rng(0)
    n, lag = 200_000, 3
    x = rng.standard_normal(n + lag)
    a = x[lag:]  # a_k = x_{k+lag}
    b = 0.5 * x[:n] + rng.standard_normal(n)  # b_{k+lag} = 0.5 a_k + noise: a leads b by `lag`
    c = leadlag.cross_correlation(a, b, 10)
    assert int(np.argmax(np.abs(c))) - 10 == lag
    assert leadlag.lead_lag_ratio(c) > 10
    assert leadlag.lead_lag_ratio(leadlag.cross_correlation(b, a, 10)) < 0.1


def test_cross_correlation_matches_numpy():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(5000), rng.standard_normal(5000)
    c = leadlag.cross_correlation(a, b, 2)
    za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    assert c[2] == pytest.approx(np.mean(za * zb))
    assert c[3] == pytest.approx(np.mean(za[:-1] * zb[1:]))
    assert c[1] == pytest.approx(np.mean(za[1:] * zb[:-1]))


def _spot(times_ms, prices, qty, buyer_maker):
    return pd.DataFrame({"time_us": np.asarray(times_ms, dtype=np.int64) * 1000, "price": prices,
                         "qty": qty, "is_buyer_maker": buyer_maker})


def test_spot_features_respect_availability_delay():
    sp = spot.available(_spot([100, 195, 260], [10.0, 11.0, 12.0], [1.0, 2.0, 4.0],
                              [False, True, False]), delay_us=10_000)
    t = np.array([200_000, 205_000, 270_000], dtype=np.int64)
    f = spot.flow_features(sp, t, 100)
    # available at 110, 205, 270 ms. At 200 ms only the first counts (195 + 10 > 200);
    # at 270 ms the window (170, 270] holds the second (-2) and third (+4)
    assert f["s_tfi_100ms"].tolist() == [1.0, -1.0, 2.0]
    # s_ret: last available price at t vs at t - 100 ms (none before 110 ms -> 0)
    assert f["s_ret_100ms"].iloc[0] == 0.0
    assert f["s_ret_100ms"].iloc[2] == pytest.approx(np.log(12 / 10) * 1e4)


def test_spot_features_ignore_future_trades():
    base = _spot([100, 195], [10.0, 11.0], [1.0, 2.0], [False, True])
    fut = pd.concat([base, _spot([300, 301], [50.0, 60.0], [9.0, 9.0], [False, False])], ignore_index=True)
    t = np.arange(150_000, 290_000, 10_000, dtype=np.int64)
    grid = pd.DataFrame({"t_us": t, "mid": np.full(len(t), 10.5)})
    a = spot.spot_feature_frame(spot.available(base, 10_000), grid, (100, 5000), 10)
    b = spot.spot_feature_frame(spot.available(fut, 10_000), grid, (100, 5000), 10)
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a.to_numpy()).all()


def test_basis_deviation_is_causal_mean_removed():
    sp = spot.available(_spot([0, 35], [100.0, 101.0], [1.0, 1.0], [False, False]), 0)
    t = np.arange(10_000, 70_000, 10_000, dtype=np.int64)  # 10 ms grid
    mid = np.full(len(t), 100.0)
    d = spot.basis_deviation(sp, t, mid, grid_ms=10, window_ms=30)
    b = np.log(np.array([100, 100, 100, 101, 101, 101]) / 100) * 1e4
    expect = [b[i] - b[max(0, i - 2): i + 1].mean() for i in range(len(b))]
    np.testing.assert_allclose(d, expect)


def test_sparse_cross_correlation_matches_dense():
    rng = np.random.default_rng(2)
    n = 3000
    a = np.where(rng.random(n) < 0.05, rng.standard_normal(n), 0.0)
    b = np.where(rng.random(n) < 0.05, rng.standard_normal(n), 0.0)
    b[5:] += 0.8 * a[:-5]
    ia, ib = np.flatnonzero(a), np.flatnonzero(b)
    dense = leadlag.cross_correlation(a, b, 12)
    sparse = leadlag.sparse_cross_correlation(ia, a[ia], ib, b[ib], n, 12)
    np.testing.assert_allclose(sparse, dense, atol=1e-12)


def test_sparse_bins_and_returns_match_dense():
    t, p = _stream([0, 3, 3, 7, 12, 12, 19], [100.0, 100.0, 101.0, 101.0, 99.0, 100.0, 102.0])
    start, n, b = 0, 3, 5_000  # bins (0,5], (5,10], (10,15]
    i, v = leadlag.sparse_returns(t, p, start, n, b)
    dense = leadlag.bin_returns(t, p, start, n, b)
    full = np.zeros(n)
    full[i] = v
    np.testing.assert_allclose(full, dense)
    q = np.arange(1.0, 8.0)
    i, v = leadlag.sparse_bins(t, q, start, n, b)
    full = np.zeros(n)
    full[i] = v
    np.testing.assert_allclose(full, leadlag.bin_sums(t, q, start, n, b))

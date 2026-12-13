import numpy as np
import pandas as pd
import pytest

from qml import conflation, costs, inference, microprice, models


def _chain(n=4000, seed=0):
    """Imbalance high => mid tends to tick up next step, low => down."""
    rng = np.random.default_rng(seed)
    imb = rng.uniform(size=n)
    mid = np.empty(n)
    mid[0] = 100.0
    for t in range(1, n):
        p_up = 0.3 * imb[t - 1]
        p_dn = 0.3 * (1 - imb[t - 1])
        u = rng.uniform()
        step = 0.005 if u < p_up else (-0.005 if u < p_up + p_dn else 0.0)
        mid[t] = mid[t - 1] + step
    return imb, np.ones(n), mid


def test_microprice_sign_and_symmetry():
    imb, spr, mid = _chain()
    m = microprice.fit(imb, spr, mid, tick=0.01, n_imb=6)
    g = m.g / m.tick
    np.testing.assert_allclose(g, -g[::-1], atol=1e-12)  # symmetrised
    assert g[-1] > 0 > g[0]
    assert np.all(np.diff(g) > 0)  # monotone in imbalance for this chain


def test_microprice_jump_filter_counts():
    imb = np.array([0.9, 0.9, 0.9, 0.9])
    mid = np.array([100.0, 100.005, 100.5, 100.5])  # +0.5 tick, then +49.5 ticks
    m = microprice.fit(imb, np.ones(4), mid, tick=0.01, n_imb=2, max_jump_ticks=1.0)
    assert m.n_changes == 2 and m.n_discarded == 1
    m_all = microprice.fit(imb, np.ones(4), mid, tick=0.01, n_imb=2, max_jump_ticks=None)
    assert m_all.n_discarded == 0


def test_microprice_respects_valid_pair():
    imb, spr, mid = _chain()
    vp = np.zeros(len(mid) - 1, dtype=bool)
    vp[:100] = True
    m = microprice.fit(imb, spr, mid, 0.01, n_imb=4, valid_pair=vp)
    assert m.counts.sum() == 2 * 100  # each valid pair counted twice (symmetrisation)


def test_next_mid_change():
    ts = np.array([0, 10, 20, 30, 40])
    mid = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
    out, tn = microprice.next_mid_change(ts, mid, np.array([0, 15, 25, 45]), end_us=40)
    np.testing.assert_allclose(out[:3], [2.0, 2.0, 3.0])
    assert np.isnan(out[3])  # no change after the last event
    assert tn.tolist()[:3] == [20, 20, 40]
    out2, _ = microprice.next_mid_change(ts, mid, np.array([25]), end_us=35)
    assert np.isnan(out2[0])  # change happens after end_us


def test_block_bootstrap_basic():
    rng = np.random.default_rng(1)
    idx = inference.block_indices(103, 10, rng)
    assert len(idx) == 103 and idx.min() >= 0 and idx.max() <= 102
    x = np.arange(500, dtype=float)
    r1 = inference.block_bootstrap(np.mean, (x,), block_len=25, n_boot=200, seed=3)
    r2 = inference.block_bootstrap(np.mean, (x,), block_len=25, n_boot=200, seed=3)
    assert r1 == r2  # reproducible
    assert r1["lo"] < r1["point"] < r1["hi"]
    c = inference.block_bootstrap(np.mean, (np.ones(50),), 5, 50, 0)
    assert c["lo"] == c["hi"] == 1.0


def test_ridge_alpha0_is_ols_and_uses_train_stats():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 2))
    y = 1.0 + X @ np.array([2.0, -1.0]) + rng.normal(scale=0.1, size=500)
    m = models.fit_ridge(X, y, 0.0)
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(500), X]), y, rcond=None)
    Xn = rng.normal(size=(5, 2)) + 10  # shifted test data: must use train mean/scale
    np.testing.assert_allclose(m.predict(Xn), beta[0] + Xn @ beta[1:], rtol=1e-8)
    m_big = models.fit_ridge(X, y, 1e6)
    assert np.all(np.abs(m_big.coef) < 1e-3)  # shrinks to zero


def test_select_alpha_uses_validation():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(300, 1))
    y = X[:, 0] + rng.normal(size=300)
    best, scores = models.select_alpha(X[:200], y[:200], X[200:], y[200:], [0.0, 100.0],
                                       lambda a, b: -np.mean((a - b) ** 2))
    assert best == 0.0 and scores[0.0] > scores[100.0]


def test_executable_returns_and_taker_rule():
    ev = pd.DataFrame({"local_timestamp": [0, 1000, 2000],
                       "bid_price": [100.0, 101.0, 102.0], "ask_price": [100.1, 101.1, 102.1]})
    exe = costs.executable_returns(ev, np.array([0, 1500]), horizon_ms=1, delay_ms=0, data_end_us=2000)
    assert exe["long_bps"].iloc[0] == pytest.approx(np.log(101.0 / 100.1) * 1e4)
    assert exe["short_bps"].iloc[0] == pytest.approx(np.log(100.0 / 101.1) * 1e4)
    assert np.isnan(exe["mid_bps"].iloc[1])  # 1500 + 1000 > end
    r = costs.taker_rule(np.array([5.0, 5.0]), exe, threshold_bps=1.0, fee_bps_per_side=2.0)
    assert r["n_trades"] == 1
    assert r["mean_net_pnl_bps"] == pytest.approx(r["mean_exec_pnl_bps"] - 4.0)


def test_conflate():
    ev = pd.DataFrame({"t": [5, 20, 30, 150, 260],
                       "bid_price": [1.0, 1.0, 1.1, 1.1, 1.2], "bid_amount": [1, 2, 2, 2, 2],
                       "ask_price": [2.0] * 5, "ask_amount": [1] * 5})
    c = conflation.conflate(ev, "t", period_us=100)
    # boundaries 100, 200, 300: state as of 100 is row 2; 200 is row 3 (same state -> dropped); 300 row 4
    assert c["t"].tolist() == [100, 300]
    assert c["src_index"].tolist() == [2, 4]
    assert c["bid_price"].tolist() == [1.1, 1.2]

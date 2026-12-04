import numpy as np
import pandas as pd
import pytest

from qml import features as F


def test_mid_spread_obi_wmid():
    b, a = np.array([100.0]), np.array([100.02])
    qb, qa = np.array([3.0]), np.array([1.0])
    assert F.mid_price(b, a)[0] == pytest.approx(100.01)
    assert F.spread(b, a)[0] == pytest.approx(0.02)
    assert F.spread_bps(b, a)[0] == pytest.approx(0.02 / 100.01 * 1e4)
    assert F.order_book_imbalance(qb, qa)[0] == pytest.approx(0.5)
    # heavy bid -> weighted mid tilts towards the ask
    assert F.weighted_mid(b, a, qb, qa)[0] == pytest.approx((100 * 1 + 100.02 * 3) / 4)


def test_obi_bounds():
    rng = np.random.default_rng(0)
    qb, qa = rng.exponential(size=1000), rng.exponential(size=1000)
    o = F.order_book_imbalance(qb, qa)
    assert np.all(o > -1) and np.all(o < 1)


@pytest.mark.parametrize(
    "prev,cur,expected",
    [
        # (pb, qb, pa, qa)
        ((100, 5, 101, 5), (100, 7, 101, 5), 2.0),  # bid size up at same price
        ((100, 5, 101, 5), (100, 5, 101, 8), -3.0),  # ask size up at same price
        ((100, 5, 101, 5), (100.5, 2, 101, 5), 2.0),  # bid improves: +new bid size
        ((100, 5, 101, 5), (99.5, 4, 101, 5), -5.0),  # bid drops: -old bid size
        ((100, 5, 101, 5), (100, 5, 100.5, 1), -1.0),  # ask improves: -new ask size
        ((100, 5, 101, 5), (100, 5, 101.5, 9), 5.0),  # ask retreats: +old ask size
    ],
)
def test_ofi_cases(prev, cur, expected):
    arr = np.array([prev, cur], dtype=float)
    e = F.order_flow_imbalance(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])
    assert e[0] == 0
    assert e[1] == pytest.approx(expected)


def test_trailing_sum_is_backward_looking():
    ts = np.array([0, 100, 200, 1000, 1100])
    x = np.array([1.0, 2, 3, 4, 5])
    out = F.trailing_sum_by_time(ts, x, window_us=150)
    # window (t-150, t]
    np.testing.assert_allclose(out, [1, 3, 5, 4, 9])


def test_ofi_over_window_matches_and_no_future():
    ev = pd.DataFrame({"local_timestamp": [0, 100, 200, 300], "ofi": [1.0, 2.0, 4.0, 8.0]})
    q = np.array([150, 250])
    np.testing.assert_allclose(F.ofi_over_window(ev, q, window_ms=0.1), [2.0, 4.0])
    # changing future events must not change past features
    ev2 = ev.copy()
    ev2.loc[3, "ofi"] = 1e9
    np.testing.assert_allclose(F.ofi_over_window(ev2, q, 0.1), F.ofi_over_window(ev, q, 0.1))


def test_event_features_causal_prefix_invariance():
    rng = np.random.default_rng(1)
    n = 300
    bid = 100 + np.cumsum(rng.choice([-0.01, 0, 0.01], n))
    df = pd.DataFrame({
        "local_timestamp": np.arange(n) * 1000, "timestamp": np.arange(n) * 1000 - 500,
        "bid_price": bid, "ask_price": bid + 0.01,
        "bid_amount": rng.exponential(size=n) + 0.1, "ask_amount": rng.exponential(size=n) + 0.1,
    })
    full = F.build_event_features(df)
    prefix = F.build_event_features(df.iloc[:150])
    cols = ["mid", "obi", "wmid", "ofi", "ofi_100ms", "ofi_1000ms", "ofi_5000ms"]
    pd.testing.assert_frame_equal(full.iloc[:150][cols], prefix[cols])

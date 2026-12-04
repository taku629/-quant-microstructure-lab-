import numpy as np
import pandas as pd

from qml import labels as L
from qml import splits as S


def _events():
    # mid: 100 at t=0, 101 at t=1000us, 102 at t=3000us
    return pd.DataFrame({"local_timestamp": [0, 1000, 3000], "mid": [100.0, 101.0, 102.0]})


def test_asof_index():
    ts = np.array([0, 10, 20])
    np.testing.assert_array_equal(L.asof_index(ts, np.array([-1, 0, 5, 10, 25])), [-1, 0, 0, 1, 2])


def test_forward_returns_values_and_boundary():
    ev = _events()
    t = np.array([0, 500, 2500])
    r = L.forward_returns(ev, t, horizons_ms=(1,), data_end_us=3000)["ret_1ms"].to_numpy()
    assert np.isclose(r[0], np.log(101 / 100) * 1e4)  # 0 -> 1000
    assert np.isclose(r[1], np.log(101 / 100) * 1e4)  # asof(500)=100 -> asof(1500)=101
    assert np.isnan(r[2])  # 2500 + 1000 > data end


def test_forward_returns_t500():
    ev = _events()
    r = L.forward_returns(ev, np.array([500]), horizons_ms=(1,), data_end_us=3000)["ret_1ms"]
    assert np.isclose(r.iloc[0], np.log(101 / 100) * 1e4)


def test_forward_returns_with_delay():
    ev = _events()
    r = L.forward_returns(ev, np.array([0]), horizons_ms=(1,), data_end_us=3000, delay_ms=1.5)
    # from asof(1500)=101 to asof(2500)=101
    assert r["ret_1ms"].iloc[0] == 0.0


def test_label_does_not_depend_on_past_only_future():
    ev = _events()
    t = np.array([0])
    base = L.forward_returns(ev, t, (1,), 3000)["ret_1ms"].iloc[0]
    ev2 = ev.copy()
    ev2.loc[2, "mid"] = 500.0  # change beyond t+h
    assert L.forward_returns(ev2, t, (1,), 3000)["ret_1ms"].iloc[0] == base


def test_backward_returns():
    ev = _events()
    r = L.backward_returns(ev, np.array([1500]), (1,))["pastret_1ms"].iloc[0]
    assert np.isclose(r, np.log(101 / 100) * 1e4)


def test_sample_on_grid_point_in_time():
    ev = pd.DataFrame({"local_timestamp": [5, 15], "x": [1.0, 2.0]})
    g = L.sample_on_grid(ev, np.array([0, 10, 15, 20]), ["x"])
    np.testing.assert_array_equal(g["t_us"], [10, 15, 20])  # t=0 has no observation yet
    np.testing.assert_array_equal(g["x"], [1.0, 2.0, 2.0])
    np.testing.assert_array_equal(g["age_us"], [5, 0, 5])


def test_direction_label():
    out = L.direction_label(np.array([-1.0, 0.0, 0.2, np.nan]), eps_bps=0.1)
    np.testing.assert_array_equal(out[:3], [-1, 0, 1])
    assert np.isnan(out[3])


def test_splits_purged_and_ordered():
    t = np.arange(0, 1000)
    b = S.chronological_bounds(0, 999, (0.6, 0.2, 0.2))
    sp = S.assign_split(t, b, max_horizon_us=10)
    # no label window crosses a boundary
    for name, (lo, hi) in zip(("train", "val", "test"), b):
        m = sp == name
        assert np.all(t[m] + 10 < hi) and np.all(t[m] >= lo)
    # chronological: every train time < every val time < every test time
    assert t[sp == "train"].max() < t[sp == "val"].min() < t[sp == "test"].min()
    assert pd.isna(sp).sum() > 0  # purged samples exist

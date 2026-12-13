import itertools
import zipfile

import numpy as np
import pandas as pd
import pytest

from qml import binance_archive as ba
from qml import ticks, trades, xsection


@pytest.mark.parametrize("tick,price", [(0.1, 34000.0), (0.01, 2000.0), (0.0001, 0.29), (1e-05, 0.08),
                                        (0.001, 15.0), (0.05, 7.0)])
def test_infer_tick(tick, price):
    rng = np.random.default_rng(0)
    p = np.round((price + np.cumsum(rng.integers(-3, 4, 5000)) * tick) / tick) * tick
    p[:3] += tick * 0.37  # a few off-tick prints must not change the answer
    got, share = ticks.infer_tick(p)
    assert got == pytest.approx(tick) and share >= 0.999


def test_infer_tick_does_not_pick_a_coarser_grid():
    p = np.arange(10_000) * 0.1 + 30000.0  # every multiple of 0.1 occurs
    assert ticks.infer_tick(p)[0] == pytest.approx(0.1)


def test_load_futures_aggtrades(tmp_path):
    p = tmp_path / "a.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("a.csv", "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
                            "1900987669,34651.4,0.258,4244484021,4244484028,1698796805027,false\n")
    df = ba.load_futures_aggtrades(p)
    assert df.loc[0, "trade_id"] == 1900987669 and df.loc[0, "time_us"] == 1698796805027000
    assert df.loc[0, "first_trade_id"] == 4244484021 and not df.loc[0, "is_buyer_maker"]


def test_id_gap_coverage():
    tr = pd.DataFrame({"trade_id": [1, 2, 3, 6, 7, 10, 11], "qty": [1.0] * 7})
    # aggs: [1-3], [4-5] (missing from trades, qty 2), [6-7], [10-11]; ids 8-9 in no aggregate
    agg = pd.DataFrame({"first_trade_id": [1, 4, 6, 10], "last_trade_id": [3, 5, 7, 11],
                        "qty": [3.0, 2.0, 2.0, 2.0]})
    r = trades.id_gap_coverage(tr, agg)
    assert r["n_trade_ids_missing"] == 4
    assert r["n_missing_covered_by_aggtrades"] == 2
    assert r["n_ids_not_covered_by_aggtrades"] == 2
    assert r["agg_qty_minus_trades_qty"] == pytest.approx(2.0)
    assert r["n_agg_with_qty_mismatch"] == 1


def test_spearman_exact_matches_brute_force():
    x = np.array([0.3, 1.2, 0.1, 2.5, 0.7])
    y = np.array([0.2, 0.9, 0.4, 1.5, 0.3])
    rho, p = xsection.spearman_exact(x, y)
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    obs = np.corrcoef(rx, ry)[0, 1]
    allr = [np.corrcoef(rx, perm)[0, 1] for perm in itertools.permutations(ry)]
    assert rho == pytest.approx(obs)
    assert p == pytest.approx(np.mean(np.array(allr) >= obs - 1e-12))
    assert xsection.spearman_exact(x, -y, "less")[1] == pytest.approx(p)


def test_markout_regression_recovers_coefficients():
    rng = np.random.default_rng(1)
    n = 5000
    f = pd.DataFrame({"side": rng.choice([-1, 1], n), "obi": rng.uniform(-1, 1, n),
                      "q0": np.exp(rng.normal(0, 1, n))})
    f["markout_1000ms"] = (0.1 - 0.3 * f["side"] * f["obi"] - 0.2 * np.log(f["q0"] / 2.0)
                           + rng.normal(0, 0.01, n))
    r = xsection.markout_regression(f, median_trade_qty=2.0)
    assert r["side_obi"] == pytest.approx(-0.3, abs=0.01)
    assert r["log_queue"] == pytest.approx(-0.2, abs=0.01)
    assert xsection.markout_regression(f.head(10), 2.0) is None

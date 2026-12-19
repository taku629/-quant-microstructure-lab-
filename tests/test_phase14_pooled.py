"""Phase 14: the pooled statistic and the seed component of its interval. Synthetic data only."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from qml import analysis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
p14 = importlib.import_module("run_phase14")


def fake_preds(rng, n=5000, missing=7):
    y = rng.normal(0, 1e-4, n)
    y[:missing] = np.nan
    preds = {}
    for h in p14.HORIZONS:
        preds[f"y {h}ms"] = y
        for s in p14.SEEDS:
            preds[f"CNN seed {s} {h}ms"] = 0.3 * np.nan_to_num(y) + rng.normal(0, 1e-4, n)
    return preds


def test_sufficient_statistics_give_the_ensemble_r2():
    preds = fake_preds(np.random.default_rng(0))
    suff = p14.sufficient_stats(preds)
    for h in p14.HORIZONS:
        ens = np.mean([preds[f"CNN seed {s} {h}ms"] for s in p14.SEEDS], axis=0)
        direct = analysis.oos_r2(preds[f"y {h}ms"], ens)
        assert p14.r2_from_stats(suff, h, np.full(9, 1 / 9))[0] == pytest.approx(direct, abs=1e-10)
        one = analysis.oos_r2(preds[f"y {h}ms"], preds[f"CNN seed 4 {h}ms"])
        assert p14.r2_from_stats(suff, h, np.eye(9)[4])[0] == pytest.approx(one, abs=1e-10)
        assert int(suff[f"n {h}ms"]) == 5000 - 7


def test_pooled_without_seed_component_is_a_t_interval_on_day_means():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.03, 0.01, (8, 9)), rng.normal(0.02, 0.01, (8, 9))
    v = p14.pooled(a, b)
    d = (a - b).mean(axis=1)
    se = d.std(ddof=1) / np.sqrt(8)
    t = stats.t.ppf(0.975, 7)
    assert v["mean"] == pytest.approx(d.mean())
    assert v["lo"] == pytest.approx(d.mean() - t * se) and v["hi"] == pytest.approx(d.mean() + t * se)
    assert v["se_seed"] == 0


def test_seed_component_widens_the_interval():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0.03, 0.01, (8, 9)), rng.normal(0.02, 0.01, (8, 9))
    boot = rng.normal(0.01, 0.002, 2000)
    v0, v1 = p14.pooled(a, b), p14.pooled(a, b, boot)
    assert v1["mean"] == v0["mean"]
    assert v1["se"] == pytest.approx(np.hypot(v0["se_day"], np.std(boot, ddof=1)))
    assert v1["hi"] - v1["lo"] > v0["hi"] - v0["lo"]


def test_seed_resamples_are_fixed_and_valid():
    w1, w2 = p14.seed_weights(), p14.seed_weights()
    assert np.array_equal(w1, w2) and w1.shape == (p14.N_BOOT, 9)
    assert np.allclose(w1.sum(axis=1), 1) and np.all(np.isclose(w1 * 9, np.round(w1 * 9)))


def test_new_days_are_disjoint_from_every_earlier_panel():
    p9 = importlib.import_module("run_phase9")
    old = set(p14.phase8.DAYS) | set(p9.BLOCK)
    assert not old & set(p14.DAYS)
    assert p14.TEST_DAYS == p14.DAYS[2:] and len(p14.TEST_DAYS) == 8

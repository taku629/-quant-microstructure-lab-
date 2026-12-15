"""Phase 10: training blocks that end before the validation day (run_phase8.fit_models with
``val_day``). Synthetic grids only."""

import datetime as dt
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
phase8 = importlib.import_module("run_phase8")

DAY_US = 86_400_000_000


def grid(day: int, n: int = 2500, seed: int = 0) -> pd.DataFrame:
    """A synthetic 100 ms grid for day ``day`` with every column fit_models reads and a
    planted signal: returns load on order-flow imbalance."""
    rng = np.random.default_rng(seed + 1000 * day)
    t = day * DAY_US + np.arange(n) * 100_000
    g = {"t_us": t, "mid": 100 + np.cumsum(rng.normal(size=n)) * 0.01,
         "obi": rng.uniform(-1, 1, n), "spread_ticks": rng.choice([1.0, 2.0], n, p=[0.9, 0.1]),
         "wmid_dev_bps": rng.normal(size=n)}
    for h in (100, 500, 1000, 5000):
        g[f"ofi_{h}ms"] = rng.normal(size=n)
        g[f"tfi_{h}ms"] = rng.normal(size=n)
        g[f"ntfi_{h}ms"] = rng.normal(size=n)
        g[f"ntrades_{h}ms"] = rng.poisson(3, n).astype(float)
    for h in (100, 500, 1000, 5000):
        g[f"ret_{h}ms"] = 0.3 * g["ofi_100ms"] + 0.2 * g["obi"] + rng.normal(size=n)
    return pd.DataFrame(g)


def fit(train, gt, **kw):
    rows, meta, _ = phase8.fit_models("TEST", dt.date(2024, 1, 1), train, gt, nets=(), wide=False, phase4_refit=False,
                                      signal=False, **kw)
    return pd.DataFrame(rows), meta


def test_val_day_equal_to_last_training_day_changes_nothing():
    train, gt = [grid(0), grid(1), grid(2)], grid(3)
    r0, m0 = fit(train, gt)
    r1, m1 = fit(train, gt, val_day=grid(2))  # a copy of the last training day
    assert m0["pred_sha256"] == m1["pred_sha256"]
    assert m0["settings"] == m1["settings"]
    np.testing.assert_array_equal(r0["oos_r2"].to_numpy(), r1["oos_r2"].to_numpy())


def test_rows_outside_training_and_validation_are_not_used():
    train, gv, gt = [grid(0), grid(1)], grid(5), grid(6)
    _, m0 = fit(train, gt, val_day=gv)
    # the last training day after its cut (its would-be validation slice) is never used
    t = train[1]["t_us"].to_numpy()
    cut = t[0] + (1 - phase8.VAL_FRACTION) * (t[-1] - t[0])
    late = [train[0], train[1].copy()]
    late[1].loc[t >= cut, [c for c in late[1].columns if c != "t_us"]] = 7.0
    # the validation day's targets before its validation slice are never used
    tv = gv["t_us"].to_numpy()
    v0 = tv[0] + (1 - phase8.VAL_FRACTION) * (tv[-1] - tv[0])
    gv2 = gv.copy()
    gv2.loc[tv < v0, [c for c in gv.columns if c.startswith("ret_")]] = 9.0
    _, m1 = fit(late, gt, val_day=gv2)
    assert m0["pred_sha256"] == m1["pred_sha256"]
    assert m0["settings"] == m1["settings"]
    # but the validation slice itself is used
    gv3 = gv.copy()
    gv3.loc[tv >= v0, "ret_100ms"] = np.random.default_rng(1).normal(size=int((tv >= v0).sum()))
    _, m2 = fit(train, gt, val_day=gv3)
    assert m2["settings"] != m0["settings"] or m2["pred_sha256"] != m0["pred_sha256"]


def test_val_day_before_training_is_refused():
    with pytest.raises(ValueError):
        fit([grid(3), grid(4)], grid(6), val_day=grid(2))

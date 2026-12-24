"""Phase 11: training-row weights (recency weighting of training days). Weighted ridge and
window ridge equal their unweighted fits on duplicated rows; equal weights reproduce the
unweighted models; a day with weight zero does not move the ridge; the networks' weighted
loss with unit weights is the unweighted loss. Synthetic data only."""

import datetime as dt
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qml import deep, models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
phase8 = importlib.import_module("run_phase8")
aged = importlib.import_module("test_phase10_aged")


def xy(n=500, p=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) * [1, 2, 0.5, 3][:p] + [0, 1, -1, 2][:p]
    y = X @ np.array([0.3, -0.2, 0.1, 0.05][:p]) + rng.normal(size=n)
    return X, y


@pytest.mark.parametrize("alpha", [0.0, 1e-2, 1.0])
def test_weighted_ridge_equals_ridge_on_duplicated_rows(alpha):
    X, y = xy()
    w = np.random.default_rng(1).integers(1, 4, len(y))
    a = models.fit_ridge(X, y, alpha, w=w)
    b = models.fit_ridge(np.repeat(X, w, axis=0), np.repeat(y, w), alpha)
    np.testing.assert_allclose(a.predict(X), b.predict(X), rtol=1e-9, atol=1e-12)


def test_weighted_ridge_drops_rows_with_missing_values_with_their_weights():
    X, y = xy()
    w = np.linspace(0.1, 2.0, len(y))
    Xn, yn = X.copy(), y.copy()
    Xn[3, 1] = np.nan
    yn[10] = np.nan
    keep = np.ones(len(y), bool)
    keep[[3, 10]] = False
    a = models.fit_ridge(Xn, yn, 0.1, w=w)
    b = models.fit_ridge(X[keep], y[keep], 0.1, w=w[keep])
    np.testing.assert_allclose(a.predict(X), b.predict(X), rtol=1e-12)


def test_unit_weights_reproduce_the_unweighted_ridge_and_bad_weights_raise():
    X, y = xy()
    a = models.fit_ridge(X, y, 0.1, w=np.ones(len(y)))
    b = models.fit_ridge(X, y, 0.1)
    np.testing.assert_allclose(a.predict(X), b.predict(X), rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError):
        models.fit_ridge(X, y, 0.1, w=-np.ones(len(y)))
    with pytest.raises(ValueError):
        models.fit_ridge(X, y, 0.1, w=np.zeros(len(y)))


def test_weighted_window_ridge_equals_duplicated_rows():
    pytest.importorskip("jax")
    rng = np.random.default_rng(2)
    steps = [rng.normal(size=(400, 3)), rng.normal(size=(300, 3))]
    ctxs = [rng.normal(size=(400, 2)), rng.normal(size=(300, 2))]
    d = deep.stack_days(steps, ctxs, deep.Scaler.fit(np.concatenate(steps)), deep.Scaler.fit(np.concatenate(ctxs)),
                        w=4)
    rows = np.concatenate([d.rows(0, np.arange(400)), d.rows(1, np.arange(300))])
    X = deep.flat_inputs(d, rows).astype(np.float64)
    y = X[:, 5] * 0.3 - X[:, -1] * 0.2 + rng.normal(size=len(rows))
    Y = np.column_stack([y, -y])
    w = rng.integers(1, 4, len(rows))
    for alpha in (0.0, 1e-2):
        a = deep.ridge_window_path(d, rows, Y, [alpha], w=w)[alpha]
        b = deep.ridge_window_path(d, np.repeat(rows, w), np.repeat(Y, w, axis=0), [alpha])[alpha]
        np.testing.assert_allclose(a.predict(d, rows), b.predict(d, rows), rtol=1e-8, atol=1e-10)
        # and it matches the weighted fit_ridge on the flattened inputs
        ref = models.fit_ridge(X, y, alpha, w=w)
        np.testing.assert_allclose(a.predict(d, rows)[:, 0], ref.predict(X), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("kind", ["mlp", "cnn"])
def test_net_with_unit_weights_is_the_unweighted_net(kind):
    pytest.importorskip("jax")
    d, rows, Y, _ = importlib.import_module("test_phase8_deep").planted(n=3000)
    cut = 2400
    cfg = deep.NetConfig(kind, batch=128, max_epochs=3, patience=3)
    a = deep.fit_net(cfg, d, rows[:cut], Y[:cut], rows[cut:], Y[cut:], seed=0)
    b = deep.fit_net(cfg, d, rows[:cut], Y[:cut], rows[cut:], Y[cut:], seed=0, w_tr=np.full(cut, 2.5))
    np.testing.assert_allclose(deep.predict_net(a, d, rows[cut:]), deep.predict_net(b, d, rows[cut:]),
                               rtol=1e-5, atol=1e-6)
    assert a.best_epoch == b.best_epoch


def test_net_weights_change_the_fit():
    pytest.importorskip("jax")
    d, rows, Y, _ = importlib.import_module("test_phase8_deep").planted(n=3000)
    cut = 2400
    cfg = deep.NetConfig("mlp", batch=128, max_epochs=2, patience=2)
    w = np.where(np.arange(cut) < cut // 2, 0.1, 1.0)
    a = deep.fit_net(cfg, d, rows[:cut], Y[:cut], rows[cut:], Y[cut:], seed=0)
    b = deep.fit_net(cfg, d, rows[:cut], Y[:cut], rows[cut:], Y[cut:], seed=0, w_tr=w)
    assert not np.array_equal(deep.predict_net(a, d, rows[cut:]), deep.predict_net(b, d, rows[cut:]))


def fit(train, gt, **kw):
    rows, meta, _ = phase8.fit_models("TEST", dt.date(2024, 1, 1), train, gt, nets=(), wide=False, phase4_refit=False,
                                      signal=False, **kw)
    return pd.DataFrame(rows), meta


def test_equal_day_weights_reproduce_the_unweighted_linear_models():
    train, gt = [aged.grid(0), aged.grid(1), aged.grid(2)], aged.grid(3)
    r0, m0 = fit(train, gt)
    r1, m1 = fit(train, gt, day_weights=[3.0, 3.0, 3.0])
    for model in ("ridge full", "ridge window"):
        a, b = r0[r0.model == model], r1[r1.model == model]
        np.testing.assert_allclose(a["oos_r2"].to_numpy(), b["oos_r2"].to_numpy(), rtol=1e-7, atol=1e-10)
    assert {k: v for k, v in m0["settings"].items() if "alpha" in k} == \
        {k: v for k, v in m1["settings"].items() if "alpha" in k}
    g0, g1 = r0[r0.model == "GBM full"], r1[r1.model == "GBM full"]
    np.testing.assert_allclose(g0["oos_r2"].to_numpy(), g1["oos_r2"].to_numpy(), atol=1e-6)


def test_a_day_with_weight_zero_does_not_move_ridge_full():
    # 2500 rows per day: the stride of 5 restarts at the same phase on the second day
    train, gt = [aged.grid(0), aged.grid(1)], aged.grid(2)
    r_w, _ = fit(train, gt, day_weights=[0.0, 1.0])
    changed = [train[0].copy(), train[1]]
    cols = [c for c in changed[0].columns if c != "t_us"]
    changed[0][cols] = changed[0][cols] * 3.0 + 1.0
    r_c, _ = fit(changed, gt, day_weights=[0.0, 1.0])
    a, b = r_w[r_w.model == "ridge full"], r_c[r_c.model == "ridge full"]
    np.testing.assert_allclose(a["oos_r2"].to_numpy(), b["oos_r2"].to_numpy(), rtol=1e-9, atol=1e-12)
    # but it does move the unweighted fit
    r_u, _ = fit(changed, gt)
    assert not np.allclose(r_u[r_u.model == "ridge full"]["oos_r2"].to_numpy(), a["oos_r2"].to_numpy())


def test_day_weights_are_checked_and_validation_scores_recorded():
    train, gt = [aged.grid(0), aged.grid(1)], aged.grid(2)
    with pytest.raises(ValueError):
        fit(train, gt, day_weights=[1.0])
    with pytest.raises(ValueError):
        fit(train, gt, day_weights=[-1.0, 1.0])
    with pytest.raises(ValueError):
        phase8.fit_models("TEST", dt.date(2024, 1, 1), train, gt, nets=(), wide=False, phase4_refit=True,
                          signal=False, day_weights=[1.0, 1.0])
    r, m = fit(train, gt, day_weights=[0.5, 1.0], val_scores=True)
    assert set(m["val_r2"]) == {f"{mdl} {h}ms" for mdl in ("ridge full", "GBM full", "ridge window")
                                for h in phase8.HORIZONS}
    assert all(np.isfinite(v) for v in m["val_r2"].values())
    _, m0 = fit(train, gt)
    assert "val_r2" not in m0

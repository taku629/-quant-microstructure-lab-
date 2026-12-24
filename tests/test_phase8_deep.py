"""Phase 8 neural forecasters (qml.deep): window causality and day boundaries, training-only
scaling, the chunked ridge on the window, determinism, receptive field, and that training
learns a planted signal."""

import numpy as np
import pytest

from qml import deep, models

pytest.importorskip("jax")


def two_days(n=(400, 300), f=3, c=2, seed=0):
    rng = np.random.default_rng(seed)
    steps = [rng.normal(size=(k, f)) for k in n]
    ctxs = [rng.normal(size=(k, c)) for k in n]
    return steps, ctxs


def stacked(steps, ctxs, w=8):
    sc_s = deep.Scaler.fit(np.concatenate(steps))
    sc_c = deep.Scaler.fit(np.concatenate(ctxs))
    return deep.stack_days(steps, ctxs, sc_s, sc_c, w=w)


def test_windows_do_not_cross_days_and_pad_with_zeros():
    steps, ctxs = two_days()
    d = stacked(steps, ctxs, w=8)
    win = deep.gather_windows(d, d.rows(1, np.array([0, 3, 7])))
    # first row of day 2: seven zero rows, then the row itself
    assert np.all(win[0, :7] == 0)
    assert not np.all(win[0, 7] == 0)
    assert np.all(win[1, :4] == 0) and np.all(win[2, 0] != 0)
    # the windows equal the standardised rows of day 2 only
    z = d.step[d.offsets[1]:d.offsets[1] + 8]
    np.testing.assert_array_equal(win[2], z)


def test_window_ignores_future_rows():
    steps, ctxs = two_days()
    sc_s, sc_c = deep.Scaler.fit(np.concatenate(steps)), deep.Scaler.fit(np.concatenate(ctxs))
    a = deep.stack_days(steps, ctxs, sc_s, sc_c, w=8)
    changed = [s.copy() for s in steps]
    changed[0][101:] += 5.0  # everything after row 100 of day 1, and all of day 2 kept
    b = deep.stack_days(changed, ctxs, sc_s, sc_c, w=8)
    r = a.rows(0, np.arange(0, 101))
    np.testing.assert_array_equal(deep.flat_inputs(a, r), deep.flat_inputs(b, r))


def test_scaler_uses_given_rows_and_clips():
    x = np.array([[0.0], [1.0], [2.0], [np.nan]])
    s = deep.Scaler.fit(x[:3], clip=1.0)
    z = s.transform(np.array([[1.0], [100.0], [np.nan]]))
    np.testing.assert_allclose(z[:, 0], [0.0, 1.0, 0.0])
    assert z.dtype == np.float32


def test_ridge_window_matches_fit_ridge():
    steps, ctxs = two_days()
    d = stacked(steps, ctxs, w=4)
    rng = np.random.default_rng(1)
    rows = np.concatenate([d.rows(0, np.arange(400)), d.rows(1, np.arange(300))])
    X = deep.flat_inputs(d, rows).astype(np.float64)
    y = X[:, 5] * 0.3 - X[:, -1] * 0.2 + rng.normal(size=len(rows))
    Y = np.column_stack([y, -y])
    for alpha in (0.0, 1e-2):
        rw = deep.fit_ridge_window(d, rows, Y, alpha)
        ref = models.fit_ridge(X, y, alpha)
        np.testing.assert_allclose(rw.predict(d, rows)[:, 0], ref.predict(X), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(rw.predict(d, rows)[:, 1], -ref.predict(X), rtol=1e-7, atol=1e-9)


def planted(n=6000, f=3, w=deep.W_DEFAULT, seed=0):
    """y_t = sum of feature 0 over the last 3 steps + noise; one day."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(n, f))
    c = rng.normal(size=(n, 1))
    d = deep.stack_days([s], [c], deep.Scaler.fit(s), deep.Scaler.fit(c), w=w)
    z = d.step[d.offsets[0]:, 0]
    sig = z + np.concatenate([[0], z[:-1]]) + np.concatenate([[0, 0], z[:-2]])
    y = sig + rng.normal(scale=1.0, size=n)
    Y = np.column_stack([y, 0.5 * y])
    rows = d.rows(0, np.arange(n))
    return d, rows, Y, sig


@pytest.mark.parametrize("kind", ["mlp", "cnn"])
def test_net_learns_planted_signal_and_is_deterministic(kind):
    d, rows, Y, sig = planted()
    cut = 4500
    cfg = deep.NetConfig(kind, lr=3e-3, batch=128, max_epochs=25, patience=25)
    a = deep.fit_net(cfg, d, rows[:cut], Y[:cut], rows[cut:], Y[cut:], seed=0)
    b = deep.fit_net(cfg, d, rows[:cut], Y[:cut], rows[cut:], Y[cut:], seed=0)
    pa = deep.predict_net(a, d, rows[cut:])
    pb = deep.predict_net(b, d, rows[cut:])
    np.testing.assert_array_equal(pa, pb)
    y = Y[cut:, 0]
    r2 = 1 - np.sum((y - pa[:, 0]) ** 2) / np.sum((y - y.mean()) ** 2)
    assert r2 > 0.5  # the planted signal explains 75% of the variance
    c = deep.fit_net(cfg, d, rows[:cut], Y[:cut], rows[cut:], Y[cut:], seed=1)
    assert not np.array_equal(deep.predict_net(c, d, rows[cut:]), pa)


def test_cnn_needs_a_long_enough_window():
    jax = pytest.importorskip("jax")
    with pytest.raises(ValueError):
        deep.init_params("cnn", jax.random.PRNGKey(0), 30, 3, 1, 2)


def test_cnn_receptive_field_is_31_steps_and_causal():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    w, f, c = deep.W_DEFAULT, 4, 2
    p = deep.init_params("cnn", jax.random.PRNGKey(0), w, f, c, 3)
    rng = np.random.default_rng(0)
    win = rng.normal(size=(2, w, f)).astype(np.float32)
    ctx = rng.normal(size=(2, c)).astype(np.float32)
    base = np.asarray(deep.apply("cnn", p, jnp.asarray(win), jnp.asarray(ctx)))
    oldest = win.copy()
    oldest[:, 0] += 10.0  # 31 steps before t: outside the receptive field
    np.testing.assert_array_equal(np.asarray(deep.apply("cnn", p, jnp.asarray(oldest), jnp.asarray(ctx))), base)
    second = win.copy()
    second[:, 1] += 10.0  # 30 steps before t: inside
    assert not np.allclose(np.asarray(deep.apply("cnn", p, jnp.asarray(second), jnp.asarray(ctx))), base)


def test_rows_with_missing_targets_are_dropped():
    d, rows, Y, _ = planted(n=3000)
    Y = Y.copy()
    Y[::7, 1] = np.nan
    fit = deep.fit_net(deep.NetConfig("mlp", batch=256, max_epochs=2), d, rows[:2000], Y[:2000],
                       rows[2000:], Y[2000:], seed=0)
    assert np.all(np.isfinite(deep.predict_net(fit, d, rows[2000:])))

"""Small neural forecasters on the 100 ms grid (Phase 8), in JAX on CPU.

Inputs are a window of the last ``W`` grid steps of per-step features (plus a few
context features at the decision time). Windows never reach into another day: each
day's step matrix is preceded by ``W - 1`` rows of zeros (the training mean after
standardisation), so the first rows of a day see zeros where there is no history.

Everything that is estimated (feature scaling, target scaling, weights, the number of
epochs) uses training rows only; validation rows only choose when to stop.

Models
------
* ``mlp``: flattened window + context -> 64 -> 64 -> one output per horizon (ReLU).
* ``cnn``: four causal dilated 1-d convolutions (kernel 3, dilations 1, 2, 4, 8,
  32 channels, receptive field 31 steps) over the window; the last step's channels
  plus the context -> 32 -> one output per horizon.
* ``ridge_window``: ridge regression on the same flattened window + context (a linear
  model with the same information), fitted from chunked normal equations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

W_DEFAULT = 32


# ----------------------------------------------------------------------------- data layout
@dataclass
class WindowData:
    """Per-step features of several days stacked with ``W - 1`` zero rows before each day.

    ``row[d][i]`` is the stacked row of grid point ``i`` of day ``d``; the window of that
    point is ``step[row - W + 1 : row + 1]``."""

    step: np.ndarray  # (N, F) float32, standardised and clipped
    context: np.ndarray  # (N, C) float32, standardised and clipped (zero on padding rows)
    offsets: list[int]  # stacked row of grid point 0 of each day
    w: int

    def rows(self, day: int, idx: np.ndarray) -> np.ndarray:
        return self.offsets[day] + np.asarray(idx, np.int64)


@dataclass
class Scaler:
    mean: np.ndarray
    sd: np.ndarray
    clip: float = 10.0

    @classmethod
    def fit(cls, X: np.ndarray, clip: float = 10.0) -> Scaler:
        mean = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        return cls(mean=mean, sd=np.where(sd > 0, sd, 1.0), clip=clip)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.sd
        Z = np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -self.clip, self.clip)
        return Z.astype(np.float32)


def stack_days(step_days: list[np.ndarray], ctx_days: list[np.ndarray], step_scaler: Scaler,
               ctx_scaler: Scaler, w: int = W_DEFAULT) -> WindowData:
    """Standardise each day with the (training) scalers and stack with zero padding."""
    steps, ctxs, offsets, pos = [], [], [], 0
    for s, c in zip(step_days, ctx_days, strict=True):
        pad_s = np.zeros((w - 1, s.shape[1]), np.float32)
        pad_c = np.zeros((w - 1, c.shape[1]), np.float32)
        steps += [pad_s, step_scaler.transform(s)]
        ctxs += [pad_c, ctx_scaler.transform(c)]
        offsets.append(pos + w - 1)
        pos += w - 1 + len(s)
    return WindowData(np.concatenate(steps), np.concatenate(ctxs), offsets, w)


def gather_windows(data: WindowData, rows: np.ndarray) -> np.ndarray:
    """(n, W, F) windows ending at ``rows`` (numpy; for tests and the ridge model)."""
    k = np.arange(-data.w + 1, 1)
    return data.step[np.asarray(rows)[:, None] + k[None, :]]


def flat_inputs(data: WindowData, rows: np.ndarray) -> np.ndarray:
    win = gather_windows(data, rows)
    return np.concatenate([win.reshape(len(rows), -1), data.context[rows]], axis=1)


# ----------------------------------------------------------------------------- ridge on the window
@dataclass
class RidgeWindow:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray  # (p, H)
    intercept: np.ndarray  # (H,)

    def predict(self, data: WindowData, rows: np.ndarray, chunk: int = 50_000) -> np.ndarray:
        out = []
        for i in range(0, len(rows), chunk):
            X = flat_inputs(data, rows[i:i + chunk]).astype(np.float64)
            out.append(self.intercept + ((X - self.mean) / self.scale) @ self.coef)
        return np.concatenate(out) if out else np.empty((0, len(self.intercept)))


@dataclass
class _Moments:
    n: int = 0
    s1: np.ndarray | None = None
    s2: np.ndarray | None = None
    sy: np.ndarray | None = None
    sxy: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


def _moments(data: WindowData, rows: np.ndarray, Y: np.ndarray, chunk: int = 50_000,
             w: np.ndarray | None = None) -> _Moments:
    """Sums for the ridge solve. ``w``: row weights; ``n`` is then the sum of the weights and
    every moment is weighted, so the solve is the weighted estimator (see qml.models)."""
    if w is not None:
        w = np.asarray(w, dtype=np.float64)
        if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
            raise ValueError("weights must be finite, non-negative and not all zero")
    m = _Moments()
    for i in range(0, len(rows), chunk):
        X = flat_inputs(data, rows[i:i + chunk]).astype(np.float64)
        y = Y[i:i + chunk].astype(np.float64)
        if m.s1 is None:
            p, h = X.shape[1], y.shape[1]
            m.s1, m.s2, m.sy, m.sxy = np.zeros(p), np.zeros((p, p)), np.zeros(h), np.zeros((p, h))
        if w is None:
            m.n += len(X)
            m.s1 += X.sum(0)
            m.s2 += X.T @ X
            m.sy += y.sum(0)
            m.sxy += X.T @ y
        else:
            wc = w[i:i + chunk]
            Xw = X * wc[:, None]
            m.n += wc.sum()
            m.s1 += Xw.sum(0)
            m.s2 += Xw.T @ X
            m.sy += wc @ y
            m.sxy += Xw.T @ y
    return m


def _solve(m: _Moments, alpha: float) -> RidgeWindow:
    """Ridge on standardised inputs, intercept unpenalised, penalty ``alpha * n`` (as
    :func:`qml.models.fit_ridge`)."""
    n = m.n
    mean = m.s1 / n
    cov = m.s2 / n - np.outer(mean, mean)
    scale = np.sqrt(np.clip(np.diag(cov), 0, None))
    scale = np.where(scale > 1e-12, scale, 1.0)
    ztz = n * cov / np.outer(scale, scale)
    ybar = m.sy / n
    zty = (m.sxy - n * np.outer(mean, ybar)) / scale[:, None]
    coef = np.linalg.solve(ztz + alpha * n * np.eye(len(mean)), zty)
    return RidgeWindow(mean=mean, scale=scale, coef=coef, intercept=ybar)


def fit_ridge_window(data: WindowData, rows: np.ndarray, Y: np.ndarray, alpha: float) -> RidgeWindow:
    return _solve(_moments(data, rows, Y), alpha)


def ridge_window_path(data: WindowData, rows: np.ndarray, Y: np.ndarray,
                      alphas: list[float], w: np.ndarray | None = None) -> dict[float, RidgeWindow]:
    m = _moments(data, rows, Y) if w is None else _moments(data, rows, Y, w=w)
    return {a: _solve(m, a) for a in alphas}


# ----------------------------------------------------------------------------- neural networks
def _jax():
    import jax
    import jax.numpy as jnp
    import optax
    return jax, jnp, optax


def _dense_init(key, n_in, n_out):
    jax, jnp, _ = _jax()
    w = jax.random.normal(key, (n_in, n_out), jnp.float32) * jnp.sqrt(2.0 / n_in)
    return {"w": w, "b": jnp.zeros((n_out,), jnp.float32)}


CNN_DILATIONS = (1, 2, 4, 8)
CNN_CHANNELS = 16
CNN_KERNEL = 3
MLP_HIDDEN = (64, 64)
CNN_HEAD = 32
CNN_RECEPTIVE_FIELD = 1 + (CNN_KERNEL - 1) * sum(CNN_DILATIONS)  # 31 steps


def init_params(kind: str, key, w: int, f: int, c: int, h: int) -> dict:
    jax, jnp, _ = _jax()
    if kind == "mlp":
        keys = jax.random.split(key, len(MLP_HIDDEN) + 1)
        sizes = [w * f + c, *MLP_HIDDEN, h]
        return {"layers": [_dense_init(k, a, b) for k, a, b in zip(keys, sizes[:-1], sizes[1:], strict=True)]}
    if kind == "cnn":
        if w < CNN_RECEPTIVE_FIELD:
            raise ValueError(f"the CNN needs a window of at least {CNN_RECEPTIVE_FIELD} steps, got {w}")
        keys = jax.random.split(key, len(CNN_DILATIONS) + 2)
        convs, ch = [], f
        for k in keys[:len(CNN_DILATIONS)]:
            wk = jax.random.normal(k, (CNN_CHANNELS, ch, CNN_KERNEL), jnp.float32) * jnp.sqrt(2.0 / (ch * CNN_KERNEL))
            convs.append({"w": wk, "b": jnp.zeros((CNN_CHANNELS,), jnp.float32)})
            ch = CNN_CHANNELS
        return {"convs": convs, "head": _dense_init(keys[-2], CNN_CHANNELS + c, CNN_HEAD),
                "out": _dense_init(keys[-1], CNN_HEAD, h)}
    raise ValueError(kind)


def apply(kind: str, params: dict, win, ctx):
    """win: (B, W, F), ctx: (B, C) -> (B, H)."""
    jax, jnp, _ = _jax()
    if kind == "mlp":
        x = jnp.concatenate([win.reshape(win.shape[0], -1), ctx], axis=1)
        for layer in params["layers"][:-1]:
            x = jax.nn.relu(x @ layer["w"] + layer["b"])
        last = params["layers"][-1]
        return x @ last["w"] + last["b"]
    x = jnp.transpose(win, (0, 2, 1))  # (B, F, W)
    for conv, d in zip(params["convs"], CNN_DILATIONS, strict=True):
        x = jax.lax.conv_general_dilated(x, conv["w"], window_strides=(1,), padding="VALID",
                                         rhs_dilation=(d,), dimension_numbers=("NCH", "OIH", "NCH"))
        x = jax.nn.relu(x + conv["b"][None, :, None])
    z = jnp.concatenate([x[:, :, -1], ctx], axis=1)
    z = jax.nn.relu(z @ params["head"]["w"] + params["head"]["b"])
    return z @ params["out"]["w"] + params["out"]["b"]


@dataclass
class NetConfig:
    kind: str
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 1024
    max_epochs: int = 30
    patience: int = 3


@dataclass
class NetFit:
    kind: str
    params: dict
    y_sd: np.ndarray
    best_epoch: int
    val_loss: list[float]


def _gather_jax(step, ctx, rows, w):
    jax, jnp, _ = _jax()
    k = jnp.arange(-w + 1, 1)
    return step[rows[:, None] + k[None, :]], ctx[rows]


def fit_net(cfg: NetConfig, data: WindowData, tr_rows: np.ndarray, Y_tr: np.ndarray, va_rows: np.ndarray,
            Y_va: np.ndarray, seed: int, w_tr: np.ndarray | None = None) -> NetFit:
    """Adam(W) on MSE of standardised targets (mean over horizons). Each epoch is one pass
    over the training rows in a seeded random order; the parameters of the epoch with the
    lowest validation loss are kept (patience ``cfg.patience``). Rows with a non-finite
    target are dropped.

    ``w_tr``: training row weights. The training loss of a batch is then the mean of the
    weighted squared errors, with the weights rescaled to mean 1 over the training rows that
    are kept. The order of the rows, the target scale and the validation loss are unchanged
    (unweighted). Without ``w_tr`` the computation is exactly the unweighted one."""
    jax, jnp, optax = _jax()
    ok_tr = np.all(np.isfinite(Y_tr), axis=1)
    ok_va = np.all(np.isfinite(Y_va), axis=1)
    if w_tr is not None:
        w_tr = np.asarray(w_tr, dtype=np.float64)[ok_tr]
        if np.any(w_tr < 0) or not np.all(np.isfinite(w_tr)) or w_tr.sum() <= 0:
            raise ValueError("weights must be finite, non-negative and not all zero")
        wtr = jnp.asarray((w_tr / w_tr.mean()).astype(np.float32))
    tr_rows, Y_tr = tr_rows[ok_tr], Y_tr[ok_tr]
    va_rows, Y_va = va_rows[ok_va], Y_va[ok_va]
    y_sd = Y_tr.std(0)
    y_sd = np.where(y_sd > 0, y_sd, 1.0)
    step = jnp.asarray(data.step)
    ctx = jnp.asarray(data.context)
    ytr = jnp.asarray((Y_tr / y_sd).astype(np.float32))
    yva = jnp.asarray((Y_va / y_sd).astype(np.float32))
    rtr = jnp.asarray(tr_rows)
    rva = jnp.asarray(va_rows)
    key = jax.random.PRNGKey(seed)
    params = init_params(cfg.kind, key, data.w, data.step.shape[1], data.context.shape[1], Y_tr.shape[1])
    opt = optax.adamw(cfg.lr, weight_decay=cfg.weight_decay)
    state = opt.init(params)

    def loss_fn(p, rows, y):
        win, c = _gather_jax(step, ctx, rows, data.w)
        return jnp.mean((apply(cfg.kind, p, win, c) - y) ** 2)

    @jax.jit
    def train_step(p, s, rows, y):
        loss, g = jax.value_and_grad(loss_fn)(p, rows, y)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, loss

    def loss_fn_w(p, rows, y, wb):
        win, c = _gather_jax(step, ctx, rows, data.w)
        return jnp.mean(wb[:, None] * (apply(cfg.kind, p, win, c) - y) ** 2)

    @jax.jit
    def train_step_w(p, s, rows, y, wb):
        loss, g = jax.value_and_grad(loss_fn_w)(p, rows, y, wb)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, loss

    @jax.jit
    def batch_sse(p, rows, y):
        win, c = _gather_jax(step, ctx, rows, data.w)
        return jnp.sum((apply(cfg.kind, p, win, c) - y) ** 2)

    def val_loss(p):
        tot = 0.0
        for i in range(0, len(va_rows), 8192):
            tot += float(batch_sse(p, rva[i:i + 8192], yva[i:i + 8192]))
        return tot / (len(va_rows) * Y_va.shape[1])

    rng = np.random.default_rng(seed)
    n = len(tr_rows)
    nb = n // cfg.batch  # the last partial batch is dropped (one compiled shape)
    best, best_ep, hist, bad = np.inf, -1, [], 0
    best_params = params
    for ep in range(cfg.max_epochs):
        perm = jnp.asarray(rng.permutation(n)[:nb * cfg.batch].reshape(nb, cfg.batch))
        for b in range(nb):
            idx = perm[b]
            if w_tr is None:
                params, state, _ = train_step(params, state, rtr[idx], ytr[idx])
            else:
                params, state, _ = train_step_w(params, state, rtr[idx], ytr[idx], wtr[idx])
        v = val_loss(params)
        hist.append(v)
        if v < best:
            best, best_ep, best_params, bad = v, ep, params, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    return NetFit(cfg.kind, best_params, y_sd, best_ep, hist)


def predict_net(fit: NetFit, data: WindowData, rows: np.ndarray, chunk: int = 16384) -> np.ndarray:
    jax, jnp, _ = _jax()
    step = jnp.asarray(data.step)
    ctx = jnp.asarray(data.context)

    @jax.jit
    def f(p, r):
        win, c = _gather_jax(step, ctx, r, data.w)
        return apply(fit.kind, p, win, c)

    out = []
    for i in range(0, len(rows), chunk):
        r = rows[i:i + chunk]
        pad = chunk - len(r)  # pad to one compiled shape
        rr = np.concatenate([r, np.full(pad, r[-1] if len(r) else 0, np.int64)])
        out.append(np.asarray(f(fit.params, jnp.asarray(rr)))[:len(r)])
    pred = np.concatenate(out) if out else np.empty((0, len(fit.y_sd)), np.float32)
    return pred.astype(np.float64) * fit.y_sd

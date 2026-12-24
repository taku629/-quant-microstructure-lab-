#!/usr/bin/env python3
"""Phase 8 pipeline (see docs/phase8-plan.md): neural forecasters vs ridge and trees.

Panel: the Phase 4 symbols and days and their 100 ms grid cache; no new download.

Stages:
  0  the Phase 4 per-day cache is built if missing
  1  fit: per symbol and test day, ridge full (plus the Phase 4 refit as a check),
     ridge window, GBM full, MLP and CNN (seeds 0, 1, 2) on the same training rows;
     test-day R² per model and horizon; 100 ms withdrawal flags for stage 2
  check  ridge full with the Phase 4 refit vs Phase 4 (also run first in the report)
  repro  refit two symbol-days and compare with the cache bit for bit (run on its own)
  2  econ: per symbol and test day, the Phase 7 quoter (S0, and S1 / S1-keep with the
     ridge, GBM and CNN forecasts), L = 5 ms, N = 5, both queue models
  3  report: tables, hypothesis checks, figures

Every process pins BLAS, OpenMP and numba to one thread (see THREAD_ENV); use --jobs for
parallel symbol-days. XLA (JAX) still uses one thread per core the process may use, so the
networks' results are bit-identical only with the same number of cores (Phase 8 used 4).

Usage:
    python scripts/run_phase8.py --jobs 4                 # all stages, caches reused
    python scripts/run_phase8.py --stage fit --symbols BTCUSDT ETHUSDT
    python scripts/run_phase8.py --rebuild                # rebuild the Phase 8 caches
"""

from __future__ import annotations

import os

# One thread per process for BLAS, OpenMP and numba, set before numpy, numba or scikit-learn
# load. The XLA flags do not limit JAX's CPU thread pool, which follows the cores the process
# may use (run_phase9 pins its fit processes to one core). Parallel runs use separate processes
# (--jobs), one symbol-day each.
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "NUMBA_NUM_THREADS": "1",
              "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
os.environ.update(THREAD_ENV)

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import functools  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from qml import (  # noqa: E402
    __version__,
    analysis,
    data,
    deep,
    lobsim,
    mm,
    models,
    panel,
    plots,
    xsection,
)

phase4 = importlib.import_module("run_phase4")

SYMBOLS = phase4.SYMBOLS
DAYS = phase4.DAYS
TEST_DAYS = DAYS[2:]
GRID_MS = panel.GRID_MS
HORIZONS = tuple(phase4.HORIZONS)
QUEUE_MODELS = phase4.QUEUE_MODELS
TRAIN_STRIDE, ALPHAS, VAL_FRACTION = phase4.TRAIN_STRIDE, phase4.ALPHAS, phase4.VAL_FRACTION
PURGE_US = max(HORIZONS) * 1000
STEP_COLS = ["ofi_100ms", "tfi_100ms", "ntfi_100ms", "ntrades_100ms", "obi", "spread_ticks", "wmid_dev_bps"]
CTX_COLS = ["ofi_5000ms", "tfi_5000ms"]
Y_COLS = [f"ret_{h}ms" for h in HORIZONS]
SEEDS = (0, 1, 2)
# Exploratory (added after the smoke test on BTCUSDT 2023-08-01, where both ridge models chose the
# largest pre-registered alpha): the same ridge models with a wider grid. Not used by any hypothesis.
WIDE_ALPHAS = ALPHAS + [10.0, 100.0, 1000.0]
WIDE = " (wide alpha grid, exploratory)"
NETS = ("mlp", "cnn")
GBM_PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 500, "l2_regularization": 1.0,
              "max_iter": 300, "early_stopping": False, "random_state": 0}
MODEL_NAMES = {"ridge": "ridge full", "ridge_window": "ridge window", "gbm": "GBM full", "mlp": "MLP", "cnn": "CNN"}
SIGNAL_MODELS = ("ridge", "gbm", "mlp", "cnn")  # 100 ms withdrawal flags kept for these
ECON_MODELS = ("ridge", "gbm", "cnn")
Q = 0.2  # withdrawal thresholds: 20th / 80th percentile of the previous day's predictions
LAT_MS, LIMIT, MIN_FILLS = 5, 5, 20
CACHE = "phase8"  # data/processed/<CACHE>/; "phase8_one_core" with --one-core (Phase 10)


def cache_dir(root: Path, symbol: str) -> Path:
    return root / "processed" / CACHE / symbol


def pin_one_core(core: int | None = None) -> None:
    """Restrict this process to one CPU core, before JAX loads (XLA then runs one thread)."""
    if "jax" in sys.modules:
        raise RuntimeError("pin_one_core must run before JAX is imported")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0)) if core is None else core})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase8"))
    p.add_argument("--symbols", nargs="*", default=SYMBOLS)
    p.add_argument("--stage", choices=["all", "fit", "check", "econ", "report", "repro"], default="all")
    p.add_argument("--test-days", nargs="*", default=None, help="ISO dates; default: all test days")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes for the fit and econ stages")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--one-core", action="store_true",
                   help="Phase 10: pin every fit process to one core (XLA then runs one thread) and use the "
                        "separate cache data/processed/phase8_one_core/")
    return p.parse_args()


def run_parallel(stage: str, a, symbols: list[str], days: list) -> None:
    """Run one subprocess per symbol-day, at most ``a.jobs`` at a time; with ``--one-core``,
    each on its own core."""
    todo = [(s, d) for s in symbols for d in days]
    running = []
    cores = sorted(os.sched_getaffinity(0))
    while todo or running:
        while todo and len(running) < a.jobs:
            s, d = todo.pop(0)
            cmd = [sys.executable, __file__, "--stage", stage, "--symbols", s, "--test-days", d.isoformat(),
                   "--data-root", a.data_root, "--out", a.out] + (["--rebuild"] if a.rebuild else [])
            pin = None
            if a.one_core:
                cmd.append("--one-core")
                busy = {c for _, _, c in running}
                core = next((c for c in cores if c not in busy), cores[len(running) % len(cores)])
                pin = functools.partial(os.sched_setaffinity, 0, {core})
            else:
                core = None
            running.append(((s, d), subprocess.Popen(cmd, preexec_fn=pin), core))
        time.sleep(2)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                if item[1].returncode != 0:
                    for _, p, _ in running:
                        p.terminate()
                    raise RuntimeError(f"{stage} failed for {item[0]}")


# ----------------------------------------------------------------------------- stage 1: fit
def load_grid(root: Path, symbol: str, day) -> pd.DataFrame:
    cols = sorted({"t_us", "mid", *STEP_COLS, *CTX_COLS, *Y_COLS}
                  | {c for h in HORIZONS for c in panel.feature_sets(h)["full"]})
    return pd.read_parquet(root / "processed" / "phase4" / symbol / f"grid_{day}.parquet", columns=cols)


def step_matrix(g: pd.DataFrame) -> np.ndarray:
    """Per-step window features; the last column is the log mid return over the previous
    100 ms (bps), zero at the first grid point of the day."""
    lm = np.log(g["mid"].to_numpy()) * 1e4
    past = np.concatenate([[0.0], np.diff(lm)])
    return np.column_stack([g[STEP_COLS].to_numpy(), past])


def r2_row(symbol, day, h, model, y, p, **extra) -> dict:
    return {"symbol": symbol, "test_date": day.isoformat(), "horizon_ms": h, "model": model,
            "oos_r2": analysis.oos_r2(y, p), "n_test": int(np.isfinite(y).sum())} | extra


def digest(a: np.ndarray) -> str:
    """SHA-256 of a prediction array (float64 bytes): the bit-for-bit reproducibility check."""
    return hashlib.sha256(np.ascontiguousarray(a, np.float64).tobytes()).hexdigest()


def best_alpha(scores: dict, alphas: list[float]) -> float:
    """Highest validation score; ties to the larger alpha (as models.select_alpha)."""
    return max(alphas, key=lambda a: (np.nan_to_num(scores[a], nan=-np.inf), -a))


def thresholds(pred_prev: np.ndarray) -> tuple[float, float]:
    p = pred_prev[np.isfinite(pred_prev)]
    return float(np.quantile(p, Q)), float(np.quantile(p, 1 - Q))


def fit_day(symbol: str, k: int, grids: dict) -> tuple[list[dict], dict, pd.DataFrame]:
    """All Phase 8 models for test day DAYS[k], trained on days k-2 and k-1. Returns R² rows,
    metadata (thresholds, chosen settings) and the test day's 100 ms withdrawal flags."""
    return fit_models(symbol, DAYS[k], [grids[DAYS[k - 2]], grids[DAYS[k - 1]]], grids[DAYS[k]])


def strided(idx: np.ndarray, offset: int, stride: int = TRAIN_STRIDE) -> np.ndarray:
    """Rows of ``idx`` kept by ``concat(pieces)[::stride]`` when this piece starts at global
    position ``offset`` of the concatenation."""
    return idx[(-offset) % stride::stride]


def fit_models(symbol: str, day, train: list, gt: pd.DataFrame, *, nets=NETS, wide: bool = True,
               phase4_refit: bool = True, signal: bool = True, extra: dict | None = None,
               val_day: pd.DataFrame | None = None, day_weights: list[float] | None = None,
               val_scores: bool = False, seeds: tuple = SEEDS, nets_only: bool = False,
               keep_preds: dict | None = None) -> tuple[list[dict], dict, pd.DataFrame | None]:
    """Fit every model on the training days ``train`` (oldest first; each a grid or a function
    returning one, so that a long history is held one day at a time) and evaluate on ``gt``.

    Training rows: all of every day but the last, plus the last day up to ``PURGE_US`` before
    its validation slice (its last ``VAL_FRACTION``); every ``TRAIN_STRIDE``-th row of their
    concatenation. Validation rows choose the ridge penalty, the boosting iterations and the
    networks' stopping epoch. With two training days this is exactly Phase 8's protocol.
    ``wide``: also the exploratory wide alpha grid. ``phase4_refit``: also ridge refitted on
    both days (the Phase 4 check). ``signal``: 100 ms withdrawal flags for the quoter.
    ``val_day``: take the validation slice (and the previous-day predictions) from this day
    instead of the last training day, whose training rows are cut as above; for training
    blocks that end before the day before the test day (Phase 10).
    ``day_weights``: one weight per training day, oldest first (Phase 11). Every training row of
    a day gets its day's weight, rescaled so that the training rows' weights average 1, and
    every model is fitted with these row weights (ridge: weighted estimator; trees:
    ``sample_weight``; networks: weighted loss). Validation and test are unweighted, and the
    input and target scaling of the networks is unchanged. Without it nothing is weighted.
    ``val_scores``: record each model's validation R² at its chosen setting (``meta["val_r2"]``).
    ``seeds``: the networks' seeds; the ensemble is their mean (Phase 12). ``nets_only``: fit
    only the networks, not ridge, window ridge or the trees (needs ``signal`` and
    ``phase4_refit`` off). ``keep_preds``: a dict that receives the test labels and every
    network seed's test predictions on the non-overlapping test samples of each horizon
    (keys ``y {h}ms`` and ``{net} seed {s} {h}ms``). The defaults compute exactly what they
    did before."""
    extra = extra or {}
    if nets_only and (signal or phase4_refit):
        raise ValueError("nets_only needs signal=False and phase4_refit=False")
    n = len(train)
    if day_weights is not None and (len(day_weights) != n or phase4_refit):
        raise ValueError("day_weights needs one weight per training day and phase4_refit=False")
    get = [(t if isinstance(t, pd.DataFrame) else None, t) for t in train]
    g2 = train[-1] if isinstance(train[-1], pd.DataFrame) else train[-1]()
    t2 = g2["t_us"].to_numpy()
    tt = gt["t_us"].to_numpy()
    v0 = t2[0] + (1 - VAL_FRACTION) * (t2[-1] - t2[0])
    i2 = np.flatnonzero(t2 + PURGE_US < v0)
    gv = g2 if val_day is None else val_day  # the validation day
    tv = gv["t_us"].to_numpy()
    v0v = tv[0] + (1 - VAL_FRACTION) * (tv[-1] - tv[0])
    iv = np.flatnonzero(tv >= v0v)
    if val_day is not None and not (tv[0] > t2[-1] or np.array_equal(tv, t2)):
        raise ValueError("the validation day must be the last training day or come after it")
    jv = n - 1 if val_day is None else n  # position of the validation day and of the test day
    jt = jv + 1                           # in the stacked window data

    # ---- one pass over the training days: strided rows and window features. The window
    # features of all training days go into one array; the scaler's rows (all of every day,
    # then the last day's prefix i2) are then a view of it, not a copy.
    part, full, sel, bounds = [], [], [], []
    cap = n * (86_400_000 // GRID_MS + 1)  # at most one grid point per 100 ms per day
    S_all = np.empty((cap, len(STEP_COLS) + 1))
    C_all = np.empty((cap, len(CTX_COLS)))
    off_part = off_full = 0
    for j, (g, src) in enumerate(get):
        g = g2 if j == n - 1 else (g if g is not None else src())
        idx = i2 if j == n - 1 else np.arange(len(g))
        sj = strided(idx, off_part)
        part.append(g.iloc[sj])
        if phase4_refit:
            full.append(g.iloc[strided(np.arange(len(g)), off_full)])
        S_all[off_full:off_full + len(g)] = step_matrix(g)
        C_all[off_full:off_full + len(g)] = g[CTX_COLS].to_numpy()
        bounds.append((off_full, off_full + len(g)))
        off_part += len(idx)
        off_full += len(g)
        sel.append((sj, g[Y_COLS].to_numpy()[sj]))
        del g
    if not np.array_equal(i2, np.arange(len(i2))):
        raise RuntimeError("training rows of the last day are not a prefix")
    w_rows = None  # training row weights, in the order of tr_part, tr_rows and Y_tr
    if day_weights is not None:
        w_rows = np.concatenate([np.full(len(sj), float(day_weights[j])) for j, (sj, _) in enumerate(sel)])
        if np.any(w_rows < 0) or not np.all(np.isfinite(w_rows)) or w_rows.sum() <= 0:
            raise ValueError("day weights must be finite, non-negative and not all zero")
        w_rows = w_rows / w_rows.mean()
    n_scal = bounds[-1][0] + len(i2)
    steps = [S_all[a:b] for a, b in bounds]
    ctxs = [C_all[a:b] for a, b in bounds]
    tr_part = pd.concat(part)
    full = pd.concat(full) if phase4_refit else None
    del part
    gc.collect()

    val_pos = {h: np.flatnonzero((tv >= v0v) & analysis.nonoverlap_mask(tv, h, GRID_MS)) for h in HORIZONS}
    te_pos = {h: np.flatnonzero(analysis.nonoverlap_mask(tt, h, GRID_MS)) for h in HORIZONS}
    yt = {h: gt[f"ret_{h}ms"].to_numpy() for h in HORIZONS}
    rows, meta = [], {"symbol": symbol, "test_date": day.isoformat(), "settings": {}, "thresholds": {},
                      "pred_sha256": {}} | extra
    if val_scores:
        meta["val_r2"] = {}
    hashes = meta["pred_sha256"]
    sig100 = {}  # model -> (test-day 100 ms prediction at every grid point, previous-day prediction)
    alphas = WIDE_ALPHAS if wide else ALPHAS

    # ---- ridge full (no refit) and the Phase 4 refit check
    for h in (() if nets_only else HORIZONS):
        y = f"ret_{h}ms"
        fc = panel.feature_sets(h)["full"]
        val = gv.iloc[val_pos[h]]
        _, scores = models.select_alpha(tr_part[fc].to_numpy(), tr_part[y].to_numpy(), val[fc].to_numpy(),
                                        val[y].to_numpy(), alphas, analysis.oos_r2, w_tr=w_rows)
        alpha = best_alpha(scores, ALPHAS)
        if val_scores:
            meta["val_r2"][f"ridge full {h}ms"] = float(scores[alpha])
        wkw = {} if w_rows is None else {"w": w_rows}
        if wide:
            alpha_w = best_alpha(scores, WIDE_ALPHAS)
            mw = models.fit_ridge(tr_part[fc].to_numpy(), tr_part[y].to_numpy(), alpha_w, **wkw)
            rows.append(r2_row(symbol, day, h, "ridge full" + WIDE, yt[h][te_pos[h]],
                               mw.predict(gt[fc].to_numpy())[te_pos[h]], alpha=alpha_w, **extra))
            meta["settings"][f"ridge full{WIDE} alpha {h}ms"] = alpha_w
        m = models.fit_ridge(tr_part[fc].to_numpy(), tr_part[y].to_numpy(), alpha, **wkw)
        p_all = m.predict(gt[fc].to_numpy())
        rows.append(r2_row(symbol, day, h, "ridge full", yt[h][te_pos[h]], p_all[te_pos[h]], alpha=alpha, **extra))
        if phase4_refit:
            m4 = models.fit_ridge(full[fc].to_numpy(), full[y].to_numpy(), alpha)
            rows.append(r2_row(symbol, day, h, "ridge full (Phase 4 refit)", yt[h][te_pos[h]],
                               m4.predict(gt[fc].to_numpy())[te_pos[h]], alpha=alpha, **extra))
        meta["settings"][f"ridge full alpha {h}ms"] = alpha
        hashes[f"ridge full {h}ms"] = digest(p_all)
        if h == 100 and signal:
            sig100["ridge"] = (p_all, m.predict(gv[fc].to_numpy()))
    del full

    # ---- GBM full: iterations chosen on validation R² (staged predictions, no refit)
    from sklearn.ensemble import HistGradientBoostingRegressor

    for h in (() if nets_only else HORIZONS):
        y = f"ret_{h}ms"
        fc = panel.feature_sets(h)["full"]
        X, yy = tr_part[fc].to_numpy(), tr_part[y].to_numpy()
        ok = np.isfinite(yy)
        if w_rows is None:
            gbm = HistGradientBoostingRegressor(**GBM_PARAMS).fit(X[ok], yy[ok])
        else:
            gbm = HistGradientBoostingRegressor(**GBM_PARAMS).fit(X[ok], yy[ok], sample_weight=w_rows[ok])
        val = gv.iloc[val_pos[h]]
        yv = val[y].to_numpy()
        scores = [analysis.oos_r2(yv, p) for p in gbm.staged_predict(val[fc].to_numpy())]
        n_best = int(np.argmax(np.nan_to_num(scores, nan=-np.inf))) + 1  # first maximum: fewest iterations
        if val_scores:
            meta["val_r2"][f"GBM full {h}ms"] = float(scores[n_best - 1])

        def at_stage(Xp, n=n_best, model=gbm):
            for i, p in enumerate(model.staged_predict(Xp), start=1):
                if i == n:
                    return p
            raise RuntimeError("stage not reached")

        p_all = at_stage(gt[fc].to_numpy())
        rows.append(r2_row(symbol, day, h, "GBM full", yt[h][te_pos[h]], p_all[te_pos[h]], **extra))
        meta["settings"][f"GBM iterations {h}ms"] = n_best
        hashes[f"GBM full {h}ms"] = digest(p_all)
        if h == 100 and signal:
            sig100["gbm"] = (p_all, at_stage(gv[fc].to_numpy()))
        del gbm, X, yy
        gc.collect()
    del tr_part
    gc.collect()

    # ---- window data (scalers from training rows only)
    st, ct = step_matrix(gt), gt[CTX_COLS].to_numpy()
    sc_s = deep.Scaler.fit(S_all[:n_scal])
    sc_c = deep.Scaler.fit(C_all[:n_scal])
    if val_day is not None:
        steps, ctxs = steps + [step_matrix(gv)], ctxs + [gv[CTX_COLS].to_numpy()]
    wd = deep.stack_days(steps + [st], ctxs + [ct], sc_s, sc_c)
    del steps, ctxs, S_all, C_all
    gc.collect()
    tr_rows = np.concatenate([wd.rows(j, sj) for j, (sj, _) in enumerate(sel)])
    Y_tr = np.concatenate([yj for _, yj in sel])
    del sel
    te_rows = wd.rows(jt, np.arange(len(gt)))
    prev_rows = wd.rows(jv, np.arange(len(gv)))

    # ---- ridge on the window: one alpha path, alpha chosen per horizon on validation R²
    pos_in_iv = {h: np.searchsorted(iv, val_pos[h]) for h in HORIZONS}
    if not nets_only:
        ok = np.all(np.isfinite(Y_tr), axis=1)
        if w_rows is None:
            path = deep.ridge_window_path(wd, tr_rows[ok], Y_tr[ok], alphas)
        else:
            path = deep.ridge_window_path(wd, tr_rows[ok], Y_tr[ok], alphas, w=w_rows[ok])
        val_pred = {a: path[a].predict(wd, wd.rows(jv, iv)) for a in alphas}
        chosen, chosen_w = {}, {}
        for j, h in enumerate(HORIZONS):
            yv = gv[f"ret_{h}ms"].to_numpy()[val_pos[h]]
            sc = {a: analysis.oos_r2(yv, val_pred[a][pos_in_iv[h], j]) for a in alphas}
            chosen[h] = best_alpha(sc, ALPHAS)
            meta["settings"][f"ridge window alpha {h}ms"] = chosen[h]
            if val_scores:
                meta["val_r2"][f"ridge window {h}ms"] = float(sc[chosen[h]])
            if wide:
                chosen_w[h] = best_alpha(sc, WIDE_ALPHAS)
                meta["settings"][f"ridge window{WIDE} alpha {h}ms"] = chosen_w[h]
        test_pred = {a: path[a].predict(wd, te_rows) for a in sorted(set(chosen.values()) | set(chosen_w.values()))}
        for j, h in enumerate(HORIZONS):
            p_all = test_pred[chosen[h]][:, j]
            rows.append(r2_row(symbol, day, h, "ridge window", yt[h][te_pos[h]], p_all[te_pos[h]], alpha=chosen[h],
                               **extra))
            hashes[f"ridge window {h}ms"] = digest(p_all)
            if wide:
                rows.append(r2_row(symbol, day, h, "ridge window" + WIDE, yt[h][te_pos[h]],
                                   test_pred[chosen_w[h]][te_pos[h], j], alpha=chosen_w[h], **extra))
        del path, val_pred, test_pred
        gc.collect()

    # ---- neural networks, three seeds each; the ensemble is the mean prediction
    va_rows = wd.rows(jv, iv)
    Y_va = gv[Y_COLS].to_numpy()[iv]
    for kind in nets:
        preds, prevs, vals = [], [], []
        for seed in seeds:
            if w_rows is None:
                fit = deep.fit_net(deep.NetConfig(kind), wd, tr_rows, Y_tr, va_rows, Y_va, seed=seed)
            else:
                fit = deep.fit_net(deep.NetConfig(kind), wd, tr_rows, Y_tr, va_rows, Y_va, seed=seed, w_tr=w_rows)
            p = deep.predict_net(fit, wd, te_rows)
            preds.append(p)
            if val_scores:
                vals.append(deep.predict_net(fit, wd, va_rows))
            if signal:
                prevs.append(deep.predict_net(fit, wd, prev_rows)[:, 0])
            meta["settings"][f"{MODEL_NAMES[kind]} seed {seed} best epoch"] = fit.best_epoch + 1
            meta["settings"][f"{MODEL_NAMES[kind]} seed {seed} epochs run"] = len(fit.val_loss)
            hashes[f"{MODEL_NAMES[kind]} seed {seed}"] = digest(p)
            if keep_preds is not None:
                for j, h in enumerate(HORIZONS):
                    keep_preds[f"y {h}ms"] = yt[h][te_pos[h]]
                    keep_preds[f"{MODEL_NAMES[kind]} seed {seed} {h}ms"] = p[te_pos[h], j]
            for j, h in enumerate(HORIZONS):
                rows.append(r2_row(symbol, day, h, f"{MODEL_NAMES[kind]} seed {seed}", yt[h][te_pos[h]],
                                   p[te_pos[h], j], **extra))
            gc.collect()
        ens = np.mean(preds, axis=0)
        for j, h in enumerate(HORIZONS):
            rows.append(r2_row(symbol, day, h, MODEL_NAMES[kind], yt[h][te_pos[h]], ens[te_pos[h], j], **extra))
        if val_scores:
            ev = np.mean(vals, axis=0)
            for j, h in enumerate(HORIZONS):
                meta["val_r2"][f"{MODEL_NAMES[kind]} {h}ms"] = float(analysis.oos_r2(
                    gv[f"ret_{h}ms"].to_numpy()[val_pos[h]], ev[pos_in_iv[h], j]))
        if signal:
            sig100[kind] = (ens[:, 0], np.mean(prevs, axis=0))
        hashes[MODEL_NAMES[kind]] = digest(ens)
    if not signal:
        return rows, meta, None

    # ---- 100 ms withdrawal flags (thresholds from the same model's previous-day predictions)
    sig = pd.DataFrame({"t_us": tt})
    for name in SIGNAL_MODELS:
        p_test, p_prev = sig100[name]
        lo, hi = thresholds(p_prev)
        meta["thresholds"][name] = {"theta_lo": lo, "theta_hi": hi}
        sig[f"wb_{name}"] = p_test < lo
        sig[f"wa_{name}"] = p_test > hi
    return rows, meta, sig


def stage_fit(root: Path, symbols: list[str], days: list, rebuild: bool) -> None:
    for symbol in symbols:
        cache = cache_dir(root, symbol)
        cache.mkdir(parents=True, exist_ok=True)
        grids = {}
        for k in range(2, len(DAYS)):
            day = DAYS[k]
            if day not in days:
                continue
            f_r2, f_meta, f_sig = cache / f"r2_{day}.parquet", cache / f"fit_{day}.json", cache / f"signal_{day}.parquet"
            if f_r2.exists() and f_meta.exists() and f_sig.exists() and not rebuild:
                continue
            for d in DAYS[k - 2:k + 1]:
                if d not in grids:
                    grids[d] = load_grid(root, symbol, d)
            for d in [d for d in grids if d < DAYS[k - 2]]:
                del grids[d]
            print(f"[{symbol} {day}] fitting", flush=True)
            rows, meta, sig = fit_day(symbol, k, grids)
            if CACHE != "phase8":  # one-core run (Phase 10): record what the process ran on
                meta["cpu_cores"] = len(os.sched_getaffinity(0))
                meta["xla_threads"] = sum((t / "comm").read_text().startswith("tf_XLAEigen")
                                          for t in Path("/proc/self/task").iterdir())
            data.write_parquet(pd.DataFrame(rows), f_r2)
            data.write_parquet(sig, f_sig)
            f_meta.write_text(json.dumps(meta, indent=1))
            gc.collect()


REPRO_CASES = [("BTCUSDT", 2), ("DOGEUSDT", len(DAYS) - 1)]  # first and last test day


def stage_repro(root: Path, out: Path) -> None:
    """Refit two cached symbol-days from scratch and compare prediction digests, R² and
    thresholds with the cache (bit for bit)."""
    res = []
    for symbol, k in REPRO_CASES:
        day = DAYS[k]
        cache = cache_dir(root, symbol)
        old_meta = json.loads((cache / f"fit_{day}.json").read_text())
        old_r2 = pd.read_parquet(cache / f"r2_{day}.parquet")
        old_sig = pd.read_parquet(cache / f"signal_{day}.parquet")
        print(f"[repro] {symbol} {day}", flush=True)
        rows, meta, sig = fit_day(symbol, k, {d: load_grid(root, symbol, d) for d in DAYS[k - 2:k + 1]})
        new_r2 = pd.DataFrame(rows)
        for key, v in old_meta["pred_sha256"].items():
            res.append({"symbol": symbol, "test_date": day.isoformat(), "item": f"predictions {key}",
                        "identical": meta["pred_sha256"].get(key) == v})
        same_r2 = (len(new_r2) == len(old_r2)) and bool((new_r2["oos_r2"].to_numpy() == old_r2["oos_r2"].to_numpy()).all())
        res.append({"symbol": symbol, "test_date": day.isoformat(), "item": "all R² values", "identical": same_r2})
        res.append({"symbol": symbol, "test_date": day.isoformat(), "item": "thresholds and settings",
                    "identical": meta["thresholds"] == old_meta["thresholds"]
                    and meta["settings"] == old_meta["settings"]})
        res.append({"symbol": symbol, "test_date": day.isoformat(), "item": "withdrawal flags",
                    "identical": sig.equals(old_sig)})
        if not same_r2 and len(new_r2) == len(old_r2):
            d = (new_r2["oos_r2"] - old_r2["oos_r2"]).abs()
            res[-3]["max_abs_r2_diff"] = float(d.max())
        gc.collect()
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(res)
    res.to_csv(out / "reproducibility.csv", index=False)
    print(res.to_string(), flush=True)


# ----------------------------------------------------------------------------- stage 2: econ
def econ_day(symbol: str, day, root: Path) -> list[dict]:
    book, tr, info = panel.load_day(day, root, symbol, tick=None)
    tick = info["tick"]
    mkt = lobsim.Market.from_frames(book, tr)
    grid_t = pd.read_parquet(root / "processed" / "phase4" / symbol / f"grid_{day}.parquet",
                             columns=["t_us"])["t_us"].to_numpy()
    g0, g1 = int(grid_t[0]), int(grid_t[-1])
    obs = book["local_timestamp"].to_numpy()
    sel = (obs >= g0) & (obs <= g1)
    dec_t, dec_bid, dec_ask = obs[sel], book["bid_price"].to_numpy()[sel], book["ask_price"].to_numpy()[sel]
    mid = (mkt.bid + mkt.ask) / 2
    p0 = float(mid[np.searchsorted(mkt.book_t, g0, side="right") - 1])
    del book, tr
    gc.collect()
    sig = pd.read_parquet(cache_dir(root, symbol) / f"signal_{day}.parquet")
    sig_t = sig["t_us"].to_numpy()
    runs = [("S0", None, {})]
    for name in ECON_MODELS:
        w = dict(sig_t=sig_t, withdraw_bid=sig[f"wb_{name}"].to_numpy(), withdraw_ask=sig[f"wa_{name}"].to_numpy())
        runs += [("S1", name, w), ("S1-keep", name, w | {"keep_on_withdraw": True})]
    rows = []
    for mname, model in QUEUE_MODELS.items():
        for strategy, fmodel, kw in runs:
            r = mm.simulate_quotes(mkt, dec_t, dec_bid, dec_ask, LAT_MS * 1000, LIMIT, model, tick, t_end=g1, **kw)
            f = r.fills
            d = mm.decompose(mkt.book_t, mid, f["fill_t_us"].to_numpy(), f["side"].to_numpy(), f["price"].to_numpy(),
                             p0, g1)
            rows.append({"symbol": symbol, "date": day.isoformat(), "strategy": strategy, "forecast": fmodel or "",
                         "queue_model": mname, "n_fills": len(f), "pnl_day": d["pnl"].sum(),
                         "spread_day": d["spread"].sum(), "adverse_day": d["adverse"].sum(),
                         "holding_day": d["holding"].sum(), "n_stale_fills": int(f["stale"].sum()),
                         "n_orders": len(r.orders)})
    return rows


def stage_econ(root: Path, symbols: list[str], days: list, rebuild: bool) -> None:
    for symbol in symbols:
        cache = cache_dir(root, symbol)
        for day in days:
            f = cache / f"econ_{day}.parquet"
            f_sig = cache / f"signal_{day}.parquet"
            if f.exists() and not rebuild and f.stat().st_mtime >= f_sig.stat().st_mtime:
                continue
            print(f"[{symbol} {day}] quoting runs", flush=True)
            data.write_parquet(pd.DataFrame(econ_day(symbol, day, root)), f)
            gc.collect()


# ----------------------------------------------------------------------------- check
def check_phase4(root: Path, out: Path, symbols: list[str], r2: pd.DataFrame) -> None:
    """ridge full with the Phase 4 refit must reproduce Phase 4. The published
    walkforward_r2.csv keeps 6 significant digits, so Phase 4's own walk-forward code is
    rerun at full precision: Phase 8 must match the rerun to 1e-9 (and the same alpha), and
    the rerun must match the published file at its printed precision."""
    f = out / "check_phase4_reproduction.csv"
    k = ["symbol", "test_date", "horizon_ms"]
    pub = pd.read_csv(ROOT / "reports" / "phase4" / "walkforward_r2.csv")
    pub = pub[(pub.model == "ridge full") & pub.symbol.isin(symbols)][k + ["oos_r2", "alpha"]]
    rerun = pd.concat([phase4.walk_forward(root, s) for s in symbols], ignore_index=True)
    rerun = rerun[rerun.model == "ridge full"][k + ["oos_r2", "alpha"]]
    mine = r2[r2.model == "ridge full (Phase 4 refit)"][k + ["oos_r2", "alpha"]]
    chk = mine.merge(rerun, on=k, how="outer", suffixes=("", "_phase4_rerun")).merge(
        pub.rename(columns={"oos_r2": "oos_r2_phase4_published", "alpha": "alpha_phase4_published"}), on=k,
        how="outer")
    chk["abs_diff_rerun"] = (chk["oos_r2"] - chk["oos_r2_phase4_rerun"]).abs()
    chk["same_alpha"] = (chk["alpha"] == chk["alpha_phase4_rerun"]) & (chk["alpha"] == chk["alpha_phase4_published"])
    chk["rerun_matches_published_6sig"] = [f"{a:.6g}" == f"{b:.6g}" for a, b in
                                           zip(chk["oos_r2_phase4_rerun"], chk["oos_r2_phase4_published"],
                                               strict=True)]
    chk["ok"] = (chk["abs_diff_rerun"] <= 1e-9) & chk["same_alpha"] & chk["rerun_matches_published_6sig"]
    out.mkdir(parents=True, exist_ok=True)
    chk.to_csv(f, index=False, float_format="%.17g")
    bad = chk[~chk["ok"]]
    if len(bad):
        raise RuntimeError(f"ridge full does not reproduce Phase 4 on {len(bad)} rows:\n{bad.head().to_string()}")
    print(f"[check] Phase 4 reproduced on {len(chk)} symbol-day-horizons; max |diff| vs rerun "
          f"{chk.abs_diff_rerun.max():.2e}", flush=True)


# ----------------------------------------------------------------------------- stage 3: report
def summarise(df: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=False, observed=True):
        m, se, n = xsection.mean_se(g[value])
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
                    | {"value": value, "mean": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n": n})
    return pd.DataFrame(rows)


def paired_r2(r2: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    k = ["symbol", "test_date", "horizon_ms"]
    m = r2[r2.model == a][k + ["oos_r2"]].merge(r2[r2.model == b][k + ["oos_r2"]], on=k, suffixes=("_a", "_b"))
    m["diff"] = m["oos_r2_a"] - m["oos_r2_b"]
    out = summarise(m, ["symbol", "horizon_ms"], "diff")
    out.insert(0, "comparison", f"{a} - {b}")
    return out


def load_r2(root: Path, symbols: list[str]) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(cache_dir(root, s) / f"r2_{d}.parquet") for s in symbols
                      for d in TEST_DAYS], ignore_index=True)


def report(root: Path, out: Path, symbols: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    note = (f"Data: data.binance.vision USD-M futures, {len(symbols)} symbols, walk-forward test days "
            f"{TEST_DAYS[0]:%Y-%m} … {TEST_DAYS[-1]:%Y-%m}.")
    rel = pd.read_csv(ROOT / "reports" / "phase4" / "symbol_summary.csv").set_index("symbol")["rel_tick_bps"]
    order = rel.reindex(symbols).sort_values().index.tolist()
    cache = {s: cache_dir(root, s) for s in symbols}
    r2 = load_r2(root, symbols)
    check_phase4(root, out, symbols, r2)  # nothing else is written unless this passes
    r2.to_csv(out / "r2_daily.csv", index=False, float_format="%.6g")
    metas = [json.loads((cache[s] / f"fit_{d}.json").read_text()) for s in symbols for d in TEST_DAYS]

    main_models = ["ridge full", "ridge window", "GBM full", "MLP", "CNN", "ridge full" + WIDE,
                   "ridge window" + WIDE]
    summ = summarise(r2[r2.model.isin(main_models)], ["model", "symbol", "horizon_ms"], "oos_r2")
    summ.to_csv(out / "r2_summary.csv", index=False, float_format="%.6g")
    comps = [("GBM full", "ridge full"), ("CNN", "ridge full"), ("MLP", "ridge full"), ("ridge window", "ridge full"),
             ("CNN", "GBM full"), ("MLP", "GBM full"), ("CNN", "MLP"), ("CNN", "ridge window"),
             ("MLP", "ridge window"),
             # exploratory: both ridge models with the wide alpha grid
             ("ridge window" + WIDE, "ridge full" + WIDE), ("GBM full", "ridge full" + WIDE),
             ("CNN", "ridge full" + WIDE), ("ridge full" + WIDE, "ridge full"),
             ("ridge window" + WIDE, "ridge window")]
    pr = pd.concat([paired_r2(r2, a, b) for a, b in comps], ignore_index=True)
    pr.to_csv(out / "paired_r2.csv", index=False, float_format="%.6g")

    # seeds: single-seed R² and its spread
    seed_rows = r2[r2.model.str.contains(" seed ")].copy()
    seed_rows["net"] = seed_rows.model.str.split(" seed ").str[0]
    sp = seed_rows.groupby(["net", "symbol", "test_date", "horizon_ms"]).oos_r2.agg(["min", "max", "mean"])
    sp = sp.reset_index().rename(columns={"mean": "seed_mean"})
    ens = r2[r2.model.isin(["MLP", "CNN"])].rename(columns={"model": "net", "oos_r2": "ensemble"})
    sp = sp.merge(ens[["net", "symbol", "test_date", "horizon_ms", "ensemble"]], on=["net", "symbol", "test_date",
                                                                                      "horizon_ms"])
    sp["range"] = sp["max"] - sp["min"]
    sp["ensemble_minus_seed_mean"] = sp["ensemble"] - sp["seed_mean"]
    seeds = pd.concat([summarise(sp, ["net", "symbol", "horizon_ms"], v) for v in ("range", "ensemble_minus_seed_mean")],
                      ignore_index=True)
    seeds.to_csv(out / "seeds.csv", index=False, float_format="%.6g")

    settings = pd.DataFrame([{"symbol": m["symbol"], "test_date": m["test_date"]} | m["settings"] for m in metas])
    settings.to_csv(out / "chosen_settings.csv", index=False)

    # ---- hypotheses
    def at(comp, h=100):
        return pr[(pr.comparison == comp) & (pr.horizon_ms == h)]

    hyp = []

    def add(name, crit, n, k, ok):
        hyp.append({"hypothesis": name, "criterion": crit, "count": int(n), "of": int(k), "supported": bool(ok)})

    d = at("GBM full - ridge full")
    add("H35", "GBM full - ridge full, 100 ms: CI > 0 on >= 7 of 9", (d.lo > 0).sum(), len(d), (d.lo > 0).sum() >= 7)
    d = at("CNN - ridge full")
    add("H36", "CNN - ridge full, 100 ms: CI > 0 on >= 7 of 9", (d.lo > 0).sum(), len(d), (d.lo > 0).sum() >= 7)
    d = at("CNN - GBM full")
    add("H37", "CNN - GBM full, 100 ms: CI > 0 on at most 2 of 9", (d.lo > 0).sum(), len(d), (d.lo > 0).sum() <= 2)
    d = at("ridge window - ridge full")
    add("H38", "ridge window - ridge full, 100 ms: CI > 0 on >= 7 of 9", (d.lo > 0).sum(), len(d),
        (d.lo > 0).sum() >= 7)
    for comp in ("GBM full - ridge full", "CNN - ridge full"):
        a, b = at(comp, 100).set_index("symbol")["mean"], at(comp, 5000).set_index("symbol")["mean"]
        n = int((b < a).sum())
        add("H39", f"{comp}: gain at 5 s < gain at 100 ms (point estimates) on >= 7 of 9", n, len(a), n >= 7)

    # ---- economic link
    econ = pd.concat([pd.read_parquet(cache[s] / f"econ_{d}.parquet") for s in symbols for d in TEST_DAYS],
                     ignore_index=True)
    ok = econ["n_fills"] >= MIN_FILLS
    for c in ("pnl", "spread", "adverse", "holding"):
        econ[f"{c}_pf"] = np.where(ok, econ[f"{c}_day"] / econ["n_fills"].clip(lower=1), np.nan)
    econ["fast_pf"] = econ["spread_pf"] + econ["adverse_pf"]
    econ["stale_share"] = econ["n_stale_fills"] / econ["n_fills"].clip(lower=1)
    econ["run"] = np.where(econ.forecast == "", econ.strategy, econ.strategy + " (" + econ.forecast + ")")
    econ.to_csv(out / "econ_daily.csv", index=False, float_format="%.6g")
    pd.DataFrame({"n_days_dropped": [int((~ok).sum())]}).to_csv(out / "econ_days_dropped_few_fills.csv", index=False)
    econ = econ[ok]
    k3 = ["symbol", "date", "queue_model"]
    by = {r: g for r, g in econ.groupby("run")}
    ec = []
    for r in by:
        for v in ("pnl_pf", "fast_pf", "n_fills", "stale_share"):
            t = summarise(by[r], ["symbol", "queue_model"], v)
            t.insert(0, "comparison", r)
            ec.append(t)
    pairs = [(f"{s} ({m})", "S0") for s in ("S1", "S1-keep") for m in ECON_MODELS]
    pairs += [(f"{s} ({m1})", f"{s} ({m0})") for s in ("S1", "S1-keep")
              for m1, m0 in (("gbm", "ridge"), ("cnn", "ridge"), ("cnn", "gbm"))]
    for a, b in pairs:
        for v in ("pnl_pf", "fast_pf"):
            m = by[a][k3 + [v]].merge(by[b][k3 + [v]], on=k3, suffixes=("_a", "_b"))
            m["diff"] = m[f"{v}_a"] - m[f"{v}_b"]
            t = summarise(m, ["symbol", "queue_model"], "diff")
            t["value"] = v
            t.insert(0, "comparison", f"{a} - {b}")
            ec.append(t)
    ec = pd.concat(ec, ignore_index=True)
    ec.to_csv(out / "econ_summary.csv", index=False, float_format="%.6g")
    for qm in QUEUE_MODELS:
        d = ec[(ec.comparison == "S1 (cnn) - S0") & (ec.value == "pnl_pf") & (ec.queue_model == qm)]
        n = int((d.lo > 0).sum())
        add("H40", f"S1 (CNN forecast) - S0 PnL per fill, {qm}: CI > 0 on at most 2 of 9", n, len(d), n <= 2)
    hyp = pd.DataFrame(hyp)
    hyp.to_csv(out / "hypotheses.csv", index=False)
    print(hyp.to_string(), flush=True)

    # ---- figures (one colour per model in every figure)
    col = {"ridge window": plots.SERIES[0], "GBM full": plots.SERIES[1], "MLP": plots.SERIES[2],
           "CNN": plots.SERIES[3], "ridge full": plots.SERIES[5], "S1-keep": plots.SERIES[6]}
    nets = ["ridge window", "GBM full", "MLP", "CNN"]
    vs = [f"{m} - ridge full" for m in nets]
    g100 = pr[(pr.horizon_ms == 100) & pr.comparison.isin(vs)]
    plots.plot_dot_groups(g100.rename(columns={"comparison": "group"}).assign(queue_model="100 ms horizon"), order,
                          list(zip(vs, nets, strict=True)), out / "fig1_r2_gain_100ms.png", "OOS R² minus ridge full",
                          note, panel_title="{}", colors=[col[m] for m in nets])
    plots.plot_latency_lines(pr[pr.comparison.isin(vs)].rename(columns={"comparison": "group", "horizon_ms": "latency_ms"}),
                             order, [(v, f"{m} − ridge full") for v, m in zip(vs, nets, strict=True)],
                             out / "fig2_r2_gain_by_horizon.png", "OOS R² gain", note, xlabel="horizon (ms), log",
                             colors=[col[m] for m in nets])
    lv = summ[summ.horizon_ms == 100].rename(columns={"model": "group"}).assign(queue_model="100 ms horizon")
    lv_models = ["ridge full"] + nets
    plots.plot_dot_groups(lv, order, [(m, m) for m in lv_models], out / "fig3_r2_levels_100ms.png", "OOS R²", note,
                          panel_title="{}", colors=[col[m] for m in lv_models])
    # order chosen so that neighbouring series pass the palette validator's colour-vision checks
    fig4 = [("S1 (gbm) - S0", "S1, GBM full forecast", col["GBM full"]),
            ("S1-keep (cnn) - S0", "S1-keep, CNN forecast", col["S1-keep"]),
            ("S1 (cnn) - S0", "S1, CNN forecast", col["CNN"]),
            ("S1 (ridge) - S0", "S1, ridge full forecast", col["ridge full"])]
    e = ec[(ec.value == "pnl_pf") & ec.comparison.isin([g for g, _, _ in fig4])]
    plots.plot_dot_groups(e.rename(columns={"comparison": "group"}), order, [(g, lab) for g, lab, _ in fig4],
                          out / "fig4_filter_by_forecast.png", "difference in PnL per fill vs S0 (bps)",
                          note + " Simulated quoting, L1, unit size, L = 5 ms; no fees.", colors=[c for _, _, c in fig4])

    import jax
    import jaxlib
    import optax
    import sklearn

    meta_out = {"version": __version__, "thread_env": THREAD_ENV, "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "jax": jax.__version__,
                "jaxlib": jaxlib.__version__, "optax": optax.__version__, "symbols": symbols,
                "days": [d.isoformat() for d in DAYS],
                "config": {"horizons_ms": HORIZONS, "train_stride": TRAIN_STRIDE, "val_fraction": VAL_FRACTION,
                           "alphas": ALPHAS, "window_steps": deep.W_DEFAULT, "step_features": STEP_COLS + ["past_ret_100ms"],
                           "context_features": CTX_COLS, "seeds": SEEDS, "gbm": GBM_PARAMS,
                           "net": {"lr": deep.NetConfig("mlp").lr, "weight_decay": deep.NetConfig("mlp").weight_decay,
                                   "batch": deep.NetConfig("mlp").batch, "max_epochs": deep.NetConfig("mlp").max_epochs,
                                   "patience": deep.NetConfig("mlp").patience, "mlp_hidden": deep.MLP_HIDDEN,
                                   "cnn_channels": deep.CNN_CHANNELS, "cnn_dilations": deep.CNN_DILATIONS,
                                   "cnn_kernel": deep.CNN_KERNEL, "cnn_head": deep.CNN_HEAD},
                           "econ": {"latency_ms": LAT_MS, "limit": LIMIT, "quantile": Q, "min_fills": MIN_FILLS}}}
    (out / "run_metadata.json").write_text(json.dumps(meta_out, indent=1))


def main():
    global CACHE
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    if a.one_core:
        CACHE = "phase8_one_core"
        if Path(a.out) == ROOT / "reports" / "phase8":  # never overwrite the published Phase 8 tables
            a.out = str(ROOT / "reports" / "phase10" / "phase8_one_core")
            out = Path(a.out)
        if a.jobs == 1:
            pin_one_core()
    days = TEST_DAYS if a.test_days is None else [dt.date.fromisoformat(d) for d in a.test_days]
    if a.stage in ("all", "fit"):
        phase4.stage1(root, a.symbols, False)
        if a.jobs > 1:
            run_parallel("fit", a, a.symbols, days)
        else:
            stage_fit(root, a.symbols, days, a.rebuild)
    if a.stage == "repro":
        stage_repro(root, out)
    if a.stage == "check":
        check_phase4(root, out, a.symbols, load_r2(root, a.symbols))
    if a.stage in ("all", "econ"):
        if a.jobs > 1:
            run_parallel("econ", a, a.symbols, days)
        else:
            stage_econ(root, a.symbols, days, a.rebuild)
    if a.stage in ("all", "report"):
        report(root, out, a.symbols)


if __name__ == "__main__":
    main()

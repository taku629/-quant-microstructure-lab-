#!/usr/bin/env python3
"""Phase 14 pipeline (see docs/phase14-plan.md): a one-shot confirmation on untouched days.

The Phase 8 job (ridge full, GBM full, the CNN with nine seeds as in Phase 13), frozen, is run on
ten days that no earlier phase downloaded or used: the 4th of each month, 2023-06-04 … 2024-03-04.
As in Phase 8, each test day (2023-08-04 … 2024-03-04, 8 days) trains on the two previous panel
days, with validation on the last 20% of the later one. Every fit process runs on one core.

Each job stores R² rows, chosen settings, prediction digests and, for the CNN, the sufficient
statistics of its nine seeds' test predictions on the non-overlapping test samples (y'y, P'y, P'P
on the rows where all are finite). The R² of any weighted ensemble of the seeds follows from them,
which gives the seed component of the interval without storing the predictions.

Pre-registered statistic (H58-H60): per test day, the difference in R² averaged over the nine
contracts; mean over the 8 test days; interval mean ± t(7, 0.975) · se, where se² is the squared
standard error across days plus, for comparisons with the CNN, the variance of the mean difference
over 2,000 resamples of the nine seeds with replacement (fixed random seed).

Stages:
  check   the frozen job on Phase 8's BTCUSDT 2023-08-01 (old data) against Phase 10's one-core
          job (ridge full, GBM full, CNN seeds 0-2) and Phase 13's job (CNN seeds 0-8)
  data    download (checksum-verified) and build the 100 ms grid for the new days
  fit     per symbol and test day: the frozen job
  report  hypotheses, secondary tables, figure (run once; see the plan)
  repro   refit one job and compare with the cache bit for bit

Usage:
    python scripts/run_phase14.py --stage check
    python scripts/run_phase14.py --stage data --jobs 2
    python scripts/run_phase14.py --stage fit --jobs 4 --mem-gb 13.5
    python scripts/run_phase14.py --stage report
    python scripts/run_phase14.py --stage repro
"""

from __future__ import annotations

import os

# One thread per process (as Phases 8-13), set before numpy, numba, scikit-learn or JAX load.
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "NUMBA_NUM_THREADS": "1",
              "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
os.environ.update(THREAD_ENV)

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import gc  # noqa: E402
import importlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from qml import __version__, binance_archive, data, panel, plots  # noqa: E402

phase8 = importlib.import_module("run_phase8")
phase9 = importlib.import_module("run_phase9")

SYMBOLS, HORIZONS = phase8.SYMBOLS, phase8.HORIZONS
DAYS = [dt.date(2023, m, 4) for m in range(6, 13)] + [dt.date(2024, m, 4) for m in (1, 2, 3)]
TEST_DAYS = DAYS[2:]
SEEDS = tuple(range(9))
MODELS = ("ridge full", "GBM full", "CNN")
COMPARISONS = {"GBM full - ridge full": ("GBM full", "ridge full"),
               "CNN - ridge full": ("CNN", "ridge full"),
               "GBM full - CNN": ("GBM full", "CNN")}
# Direction: pooled lower end > 0 AND Phase 8's count rule (H35, H36, H37 unchanged). Size: the new
# pooled mean is at least half the old one (point estimates). See docs/phase14-plan.md.
HYPOTHESES = {"H58": "GBM full - ridge full", "H59": "CNN - ridge full", "H60": "GBM full - CNN"}
SIZE_HYPOTHESES = {"H61": "GBM full - ridge full", "H62": "CNN - ridge full", "H63": "GBM full - CNN"}
N_COUNT = 7  # H35/H36: CI > 0 on >= 7 of 9; H37: CNN - GBM full CI > 0 on at most 2 of 9
N_H37 = 2
N_BOOT, BOOT_SEED = 2000, 14
CACHE = "phase14"
CHECK_CASE = ("BTCUSDT", phase8.TEST_DAYS[0])  # old data: Phase 8's first job
REPRO_CASE = ("DOGEUSDT", TEST_DAYS[-1])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase14"))
    p.add_argument("--symbols", nargs="*", default=SYMBOLS)
    p.add_argument("--stage", choices=["check", "data", "fit", "report", "repro"], default="check")
    p.add_argument("--days", nargs="*", default=None, help="ISO dates; default: all days of the stage")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes, one job each, one core each")
    p.add_argument("--mem-gb", type=float, default=13.5, help="memory budget for parallel jobs")
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def job_gb(job: tuple) -> float:
    """Planning estimate of a job's peak memory (GB)."""
    return 3.0


# ----------------------------------------------------------------------------- stage: data
def grid_files(root: Path, symbol: str, day) -> tuple[Path, Path]:
    cache = root / "processed" / CACHE / symbol
    return cache / f"grid_{day}.parquet", cache / f"info_{day}.json"


def build_grid(symbol: str, day: dt.date, root: Path, rebuild: bool) -> None:
    """Phase 4's grid for one new symbol-day (the code of Phases 4 and 9; no model is fitted)."""
    f_grid, f_info = grid_files(root, symbol, day)
    if f_grid.exists() and f_info.exists() and not rebuild:
        return
    print(f"[{symbol} {day}] building", flush=True)
    f_grid.parent.mkdir(parents=True, exist_ok=True)
    d = panel.build_day(day, root, symbol, tick=None)
    files = {t: binance_archive.local_path(root, "futures/um", t, symbol, day) for t in ("bookTicker", "trades")}
    info = {"symbol": symbol, "date": day.isoformat(), "tick": d.tick, "n_grid": len(d.grid),
            "sha256": {t: binance_archive.sha256(p) for t, p in files.items()}} | {
        k: d.summary.get(k) for k in ("n_book_updates", "n_trades", "delta_pub_ms_median", "max_book_gap_s",
                                      "first_book_utc", "last_book_utc", "n_off_tick_quotes_dropped")}
    data.write_parquet(d.grid, f_grid)
    f_info.write_text(json.dumps(info, indent=1, default=str))  # written last: marks a complete day
    del d
    gc.collect()


def load_grid(root: Path, symbol: str, day) -> pd.DataFrame:
    cols = sorted({"t_us", "mid", *phase8.STEP_COLS, *phase8.CTX_COLS, *phase8.Y_COLS}
                  | {c for h in HORIZONS for c in panel.feature_sets(h)["full"]})
    return pd.read_parquet(grid_files(root, symbol, day)[0], columns=cols)


# ----------------------------------------------------------------------------- stage: fit
def sufficient_stats(preds: dict) -> dict:
    """y'y, P'y, P'P and n per horizon, on the test rows where the label and every seed are finite."""
    out = {}
    for h in HORIZONS:
        y = preds[f"y {h}ms"]
        p = np.stack([preds[f"CNN seed {s} {h}ms"] for s in SEEDS], axis=1)
        m = np.isfinite(y) & np.isfinite(p).all(axis=1)
        y, p = y[m].astype(np.float64), p[m].astype(np.float64)
        out |= {f"yy {h}ms": np.array(y @ y), f"Py {h}ms": p.T @ y, f"PP {h}ms": p.T @ p, f"n {h}ms": np.array(m.sum())}
    return out


def fit_job(root: Path, symbol: str, day: dt.date, *, days: list = DAYS, loader=load_grid,
            seeds=SEEDS) -> tuple[list[dict], dict, dict]:
    """The frozen Phase 8 job: ridge full, ridge window, GBM full and the CNN with ``seeds``, trained
    on the two panel days before the test day. Returns R² rows, metadata and test predictions."""
    k = days.index(day)
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("fit jobs must run on one core (pin_one_core)")
    train = [loader(root, symbol, d) for d in days[k - 2:k]]
    preds: dict = {}
    t0 = time.perf_counter()
    rows, meta, _ = phase8.fit_models(symbol, day, train, loader(root, symbol, day), nets=("cnn",), wide=False,
                                      phase4_refit=False, signal=False, seeds=tuple(seeds), keep_preds=preds)
    meta["seeds"] = list(seeds)
    meta["fit_seconds"] = time.perf_counter() - t0
    meta["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KiB on Linux
    meta["cpu_cores"] = len(os.sched_getaffinity(0))
    meta["xla_threads"] = phase9.xla_threads()
    return rows, meta, preds


def job_files(root: Path, symbol: str, day) -> tuple[Path, Path, Path]:
    cache = root / "processed" / CACHE / symbol
    return cache / f"r2_{day}.parquet", cache / f"suff_{day}.npz", cache / f"fit_{day}.json"


def stage_fit(root: Path, symbols: list[str], days: list, rebuild: bool) -> None:
    for symbol in symbols:
        for day in days:
            f_r2, f_suff, f_meta = job_files(root, symbol, day)
            if all(f.exists() for f in (f_r2, f_suff, f_meta)) and not rebuild:
                continue
            print(f"[{symbol} {day}] fitting", flush=True)
            rows, meta, preds = fit_job(root, symbol, day)
            f_r2.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(f_r2, index=False)
            np.savez(f_suff, **sufficient_stats(preds))
            f_meta.write_text(json.dumps(meta, indent=1))  # written last: marks a complete job
            gc.collect()


# ----------------------------------------------------------------------------- stages: check, repro
def r2_from_stats(z, h: int, w: np.ndarray) -> np.ndarray:
    """R² against a zero forecast of the seed ensembles with weights ``w`` (rows sum to 1)."""
    yy, py, pp = float(z[f"yy {h}ms"]), z[f"Py {h}ms"], z[f"PP {h}ms"]
    w = np.atleast_2d(w)
    return 1 - (yy - 2 * w @ py + np.einsum("bi,ij,bj->b", w, pp, w)) / yy


def stage_check(root: Path, out: Path) -> None:
    """The frozen job on old data (Phase 8's first job) against the one-core caches."""
    symbol, day = CHECK_CASE
    print(f"[check] {symbol} {day} (old data), full Phase 14 job", flush=True)
    rows, meta, preds = fit_job(root, symbol, day, days=phase8.DAYS, loader=phase8.load_grid)
    new = pd.DataFrame(rows)
    key = {"symbol": symbol, "test_date": day.isoformat()}
    res = []
    for ref in ("phase8_one_core", "phase13"):
        cache = root / "processed" / ref / symbol
        old_r2 = pd.read_parquet(cache / f"r2_{day}.parquet")
        old_meta = json.loads((cache / f"fit_{day}.json").read_text())
        names = ([f"{m} {h}ms" for m in ("ridge full", "GBM full") for h in HORIZONS]
                 + [f"CNN seed {s}" for s in (0, 1, 2)]) if ref == "phase8_one_core" else \
            [f"CNN seed {s}" for s in SEEDS] + ["CNN"]
        for n in names:
            res.append(key | {"reference": ref, "item": f"digest {n}",
                              "identical": meta["pred_sha256"].get(n) == old_meta["pred_sha256"][n]})
        models = ["ridge full", "GBM full", *[f"CNN seed {s}" for s in (0, 1, 2)]] if ref == "phase8_one_core" \
            else [*[f"CNN seed {s}" for s in SEEDS], "CNN"]
        for m in models:
            a = new[new.model == m].sort_values("horizon_ms").oos_r2.to_numpy()
            b = old_r2[old_r2.model == m].drop_duplicates("horizon_ms").sort_values("horizon_ms").oos_r2.to_numpy()
            res.append(key | {"reference": ref, "item": f"R² {m}", "identical": len(a) == len(b) and bool((a == b).all())})
    suff = sufficient_stats(preds)
    ens = new[new.model == "CNN"].set_index("horizon_ms").oos_r2
    gap = max(abs(float(r2_from_stats(suff, h, np.full(9, 1 / 9))[0]) - ens[h]) for h in HORIZONS)
    res.append(key | {"reference": "this job", "item": "nine-seed R² from sufficient statistics (|diff| < 1e-6)",
                      "identical": bool(gap < 1e-6), "max_abs_diff": gap})
    res = pd.DataFrame(res)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "path_check.csv", index=False)
    pd.DataFrame([{"fit_seconds": meta["fit_seconds"], "max_rss_gb": meta["max_rss_gb"],
                   "cpu_cores": meta["cpu_cores"], "xla_threads": meta["xla_threads"]}]).to_csv(
        out / "path_check_cost.csv", index=False, float_format="%.4g")
    print(res.to_string(), flush=True)
    print(f"fit {meta['fit_seconds']:.0f} s, {meta['max_rss_gb']:.2f} GB", flush=True)


def stage_repro(root: Path, out: Path) -> None:
    symbol, day = REPRO_CASE
    f_r2, f_suff, f_meta = job_files(root, symbol, day)
    print(f"[repro] {symbol} {day}", flush=True)
    rows, meta, preds = fit_job(root, symbol, day)
    old_meta, old_r2 = json.loads(f_meta.read_text()), pd.read_parquet(f_r2)
    key = {"symbol": symbol, "test_date": day.isoformat()}
    res = [key | {"item": f"predictions {k}", "identical": meta["pred_sha256"].get(k) == v}
           for k, v in old_meta["pred_sha256"].items()]
    res.append(key | {"item": "all R² values", "identical": len(rows) == len(old_r2) and bool(
        (pd.DataFrame(rows)["oos_r2"].to_numpy() == old_r2["oos_r2"].to_numpy()).all())})
    res.append(key | {"item": "chosen settings", "identical": meta["settings"] == old_meta["settings"]})
    old, suff = np.load(f_suff), sufficient_stats(preds)
    res.append(key | {"item": "sufficient statistics", "identical": set(old.files) == set(suff) and all(
        np.array_equal(old[k], suff[k]) for k in suff)})
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(res)
    res.to_csv(out / "reproducibility.csv", index=False)
    print(res.to_string(), flush=True)


# ----------------------------------------------------------------------------- stage: report
def seed_weights() -> np.ndarray:
    """N_BOOT resamples of the nine seeds with replacement, as ensemble weights (fixed seed)."""
    rng = np.random.default_rng(BOOT_SEED)
    return np.stack([np.bincount(rng.integers(0, 9, 9), minlength=9) / 9 for _ in range(N_BOOT)])


def panel_r2(r: pd.DataFrame, suff: dict, days: list, symbols: list[str], h: int, weights: np.ndarray) -> dict:
    """R² arrays (days × symbols) of the three models at horizon ``h``, and the CNN's R² for every
    seed resample (resamples × days × symbols)."""
    x = r[r.horizon_ms == h].set_index(["test_date", "symbol", "model"]).oos_r2
    out = {m: np.array([[x[d.isoformat(), s, m] for s in symbols] for d in days]) for m in MODELS}
    out["CNN boot"] = np.stack([np.stack([r2_from_stats(suff[s, d], h, weights) for s in symbols], axis=1)
                                for d in days], axis=1)
    return out


def pooled(a: np.ndarray, b: np.ndarray, boot: np.ndarray | None = None) -> dict:
    """Mean over test days of the per-day mean over contracts of a - b, with its interval:
    ± t(n-1, 0.975) · sqrt(se_day² + var_seed). ``boot``: the pooled mean for every seed resample."""
    d = (a - b).mean(axis=1)
    n = len(d)
    se_day = float(d.std(ddof=1) / np.sqrt(n))
    var_seed = float(np.var(boot, ddof=1)) if boot is not None else 0.0
    se = float(np.sqrt(se_day ** 2 + var_seed))
    t = float(stats.t.ppf(0.975, n - 1))
    m = float(d.mean())
    return {"mean": m, "se_day": se_day, "se_seed": float(np.sqrt(var_seed)), "se": se, "t_crit": t,
            "lo": m - t * se, "hi": m + t * se, "n_days": n, "n_symbols": a.shape[1]}


def compare_all(arr: dict, cnn: np.ndarray | None = None, cnn_boot: np.ndarray | None = None) -> dict:
    """The three pooled comparisons; ``cnn`` replaces the nine-seed CNN (e.g. a single seed)."""
    c = arr["CNN"] if cnn is None else cnn
    cb = arr["CNN boot"] if cnn_boot is None else cnn_boot
    vals = {"ridge full": arr["ridge full"], "GBM full": arr["GBM full"], "CNN": c}
    res = {}
    for name, (a, b) in COMPARISONS.items():
        boot = None
        if "CNN" in (a, b):
            sign = 1 if a == "CNN" else -1
            other = vals[b if a == "CNN" else a]
            boot = sign * (cb - other[None]).mean(axis=(1, 2))
        res[name] = pooled(vals[a], vals[b], boot)
    return res


def load_panel(root: Path, cache: str, days: list, symbols: list[str], phase13_old: bool = False):
    """R² rows of ridge full, GBM full and the CNN (seeds and ensemble), and the CNN's sufficient
    statistics, for a panel. ``phase13_old``: the old Phase 8 days (baselines from the one-core
    cache, CNN from Phase 13's stored predictions), for the descriptive comparison of old and new."""
    rows, suff = [], {}
    for s in symbols:
        for d in days:
            if phase13_old:
                base = pd.read_parquet(root / "processed" / "phase8_one_core" / s / f"r2_{d}.parquet")
                base = base[base.model.isin(["ridge full", "GBM full"])].drop_duplicates(["horizon_ms", "model"])
                cnn = pd.read_parquet(root / "processed" / "phase13" / s / f"r2_{d}.parquet")
                rows.append(pd.concat([base, cnn])[["symbol", "test_date", "horizon_ms", "model", "oos_r2"]])
                z = np.load(root / "processed" / "phase13" / s / f"preds_{d}.npz")
                suff[s, d] = sufficient_stats({k: z[k] for k in z.files})
            else:
                f_r2, f_suff, _ = job_files(root, s, d)
                rows.append(pd.read_parquet(f_r2)[["symbol", "test_date", "horizon_ms", "model", "oos_r2"]])
                suff[s, d] = dict(np.load(f_suff))
    return pd.concat(rows, ignore_index=True), suff


def report(root: Path, out: Path, symbols: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    note = (f"Data: data.binance.vision USD-M futures, {len(symbols)} symbols, untouched test days "
            f"{TEST_DAYS[0]} … {TEST_DAYS[-1]} (4th of each month); Phase 8 job frozen, CNN with 9 seeds, one core.")
    metas = [json.loads(job_files(root, s, d)[2].read_text()) for s in symbols for d in TEST_DAYS]
    settings = pd.DataFrame([{"symbol": m["symbol"], "test_date": m["test_date"], "fit_seconds": m["fit_seconds"],
                              "max_rss_gb": m["max_rss_gb"], "cpu_cores": m["cpu_cores"],
                              "xla_threads": m["xla_threads"]} | m["settings"] for m in metas])
    if not ((settings.cpu_cores == 1) & (settings.xla_threads == 1)).all():
        raise RuntimeError("a fit job ran on more than one core or XLA thread")
    settings.to_csv(out / "chosen_settings.csv", index=False, float_format="%.6g")
    info = pd.DataFrame([json.loads(grid_files(root, s, d)[1].read_text()) | {"sha256": None}
                         for s in symbols for d in DAYS]).drop(columns="sha256")
    info.to_csv(out / "data_summary.csv", index=False, float_format="%.6g")

    r, suff = load_panel(root, CACHE, TEST_DAYS, symbols)
    r.to_csv(out / "r2_daily.csv", index=False, float_format="%.6g")
    w = seed_weights()
    one = np.eye(9)

    # ---- pooled comparisons (pre-registered at 100 ms; other horizons secondary)
    pool, single = [], []
    for h in HORIZONS:
        arr = panel_r2(r, suff, TEST_DAYS, symbols, h, w)
        for name, v in compare_all(arr).items():
            pool.append({"horizon_ms": h, "comparison": name, "cnn": "seeds 0-8"} | v)
        # single seeds and the 84 three-seed ensembles, CNN - ridge full (descriptive; day s.e. only)
        for k in SEEDS:
            c = np.stack([np.stack([r2_from_stats(suff[s, d], h, one[k])[0] for s in symbols]) for d in TEST_DAYS])
            single.append({"horizon_ms": h, "cnn": f"seed {k}"} | pooled(c, arr["ridge full"]))
        tri = []
        for t in itertools.combinations(SEEDS, 3):
            wt = np.zeros(9)
            wt[list(t)] = 1 / 3
            c = np.stack([np.stack([r2_from_stats(suff[s, d], h, wt)[0] for s in symbols]) for d in TEST_DAYS])
            tri.append(pooled(c, arr["ridge full"])["mean"])
        single.append({"horizon_ms": h, "cnn": "84 three-seed ensembles (mean of pooled means)",
                       "mean": float(np.mean(tri)), "lo": float(np.min(tri)), "hi": float(np.max(tri)),
                       "n_days": len(TEST_DAYS), "n_symbols": len(symbols)})
    pool = pd.DataFrame(pool)
    pool.to_csv(out / "pooled.csv", index=False, float_format="%.6g")
    pd.DataFrame(single).to_csv(out / "cnn_minus_ridge_by_seed_count.csv", index=False, float_format="%.6g")

    # ---- per contract, Phase 8 style (mean ± 1.96 s.e. over days), with Phase 8's count rules
    wide = r[r.model.isin(MODELS)].pivot_table(index=["symbol", "test_date", "horizon_ms"], columns="model",
                                               values="oos_r2").reset_index()
    per = []
    for name, (a, b) in COMPARISONS.items():
        x = wide.assign(diff=wide[a] - wide[b])
        per.append(phase8.summarise(x, ["symbol", "horizon_ms"], "diff").assign(comparison=name))
    per = pd.concat(per, ignore_index=True)
    per.to_csv(out / "per_contract.csv", index=False, float_format="%.6g")
    cnt = per.groupby(["comparison", "horizon_ms"]).apply(
        lambda g: pd.Series({"ci_above_0": int((g.lo > 0).sum()), "ci_below_0": int((g.hi < 0).sum()),
                             "of": len(g)}), include_groups=False).reset_index()
    cnt.to_csv(out / "per_contract_counts.csv", index=False)

    # ---- leave one test day out (pooled, 100 ms)
    arr = panel_r2(r, suff, TEST_DAYS, symbols, 100, w)
    loo = []
    for i, d in enumerate(TEST_DAYS):
        keep = [j for j in range(len(TEST_DAYS)) if j != i]
        sub = {k: (v[keep] if k != "CNN boot" else v[:, keep]) for k, v in arr.items()}
        for name, v in compare_all(sub).items():
            loo.append({"left_out": d.isoformat(), "comparison": name} | v)
    pd.DataFrame(loo).to_csv(out / "leave_one_day_out.csv", index=False, float_format="%.6g")

    # ---- the same statistic on the old Phase 8 days (descriptive comparison of old and new)
    ro, so = load_panel(root, "phase13", phase8.TEST_DAYS, symbols, phase13_old=True)
    ro["test_date"] = ro["test_date"].astype(str)
    old = []
    for h in HORIZONS:
        new_v = pool[pool.horizon_ms == h].set_index("comparison")
        for name, v in compare_all(panel_r2(ro, so, phase8.TEST_DAYS, symbols, h, w)).items():
            n = new_v.loc[name]
            diff, se = n["mean"] - v["mean"], float(np.hypot(n["se"], v["se"]))
            old.append({"horizon_ms": h, "comparison": name, "old_mean": v["mean"], "old_lo": v["lo"],
                        "old_hi": v["hi"], "new_mean": n["mean"], "new_lo": n["lo"], "new_hi": n["hi"],
                        "new_minus_old": diff, "new_minus_old_lo": diff - 1.96 * se,
                        "new_minus_old_hi": diff + 1.96 * se})
    pd.DataFrame(old).to_csv(out / "old_vs_new_days.csv", index=False, float_format="%.6g")

    # ---- hypotheses (100 ms)
    old = pd.DataFrame(old)
    c100 = cnt[cnt.horizon_ms == 100].set_index("comparison")
    hyp = []
    for hname, comp in HYPOTHESES.items():
        v = pool[(pool.horizon_ms == 100) & (pool.comparison == comp)].iloc[0]
        if comp == "GBM full - CNN":  # Phase 8 H37: CNN - GBM full has CI > 0 on at most 2 of 9
            k, count_ok = int(c100.loc[comp, "ci_below_0"]), int(c100.loc[comp, "ci_below_0"]) <= N_H37
            rule = f"CNN - GBM full CI > 0 on at most {N_H37} of {len(symbols)}"
        else:
            k, count_ok = int(c100.loc[comp, "ci_above_0"]), int(c100.loc[comp, "ci_above_0"]) >= N_COUNT
            rule = f"CI > 0 on >= {N_COUNT} of {len(symbols)}"
        hyp.append({"hypothesis": hname, "comparison": comp,
                    "criterion": f"(a) pooled lower end > 0 and (b) {rule}", "mean": v["mean"], "lo": v["lo"],
                    "hi": v["hi"], "pooled_holds": bool(v["lo"] > 0), "count": k, "count_holds": bool(count_ok),
                    "holds": bool(v["lo"] > 0 and count_ok)})
    for hname, comp in SIZE_HYPOTHESES.items():
        o = old[(old.horizon_ms == 100) & (old.comparison == comp)].iloc[0]
        hyp.append({"hypothesis": hname, "comparison": comp,
                    "criterion": "new pooled mean >= 0.5 x old pooled mean (point estimates)",
                    "mean": o["new_mean"], "old_mean": o["old_mean"], "threshold": 0.5 * o["old_mean"],
                    "lo": o["new_minus_old_lo"], "hi": o["new_minus_old_hi"],
                    "holds": bool(o["new_mean"] >= 0.5 * o["old_mean"])})
    hyp = pd.DataFrame(hyp)
    hyp.to_csv(out / "hypotheses.csv", index=False, float_format="%.6g")
    print(hyp.to_string(), flush=True)

    # ---- figure: per contract at 100 ms, the three comparisons
    fig = per[per.horizon_ms == 100].rename(columns={"comparison": "label"})
    plots.plot_intervals(fig, [s for s in SYMBOLS if s in symbols], list(COMPARISONS),
                         out / "fig1_comparisons_by_contract_100ms.png", "difference in R², 100 ms", note,
                         color=plots.SERIES[0], ncol=3)

    import jax
    import jaxlib
    import optax
    import sklearn

    meta_out = {"version": __version__, "thread_env": THREAD_ENV, "fit_jobs_pinned_to_one_core": True,
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__, "jax": jax.__version__, "jaxlib": jaxlib.__version__,
                "optax": optax.__version__, "symbols": symbols, "days": [d.isoformat() for d in DAYS],
                "test_days": [d.isoformat() for d in TEST_DAYS], "seeds": list(SEEDS),
                "n_seed_resamples": N_BOOT, "resample_seed": BOOT_SEED,
                "models": "Phase 8 job frozen: ridge full, ridge window, GBM full, CNN (9 seeds)"}
    (out / "run_metadata.json").write_text(json.dumps(meta_out, indent=1))


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    given = None if a.days is None else [dt.date.fromisoformat(d) for d in a.days]
    if a.stage == "check":
        phase9.pin_one_core()
        stage_check(root, out)
    if a.stage == "data":
        days = given or DAYS
        if a.jobs > 1:
            phase9.run_parallel("data", a, [(s, d) for s in a.symbols for d in days], script=__file__)
        else:
            for s in a.symbols:
                for d in days:
                    build_grid(s, d, root, a.rebuild)
    if a.stage == "fit":
        days = given or TEST_DAYS
        if a.jobs > 1:
            jobs = [(s, d) for d in days for s in a.symbols]
            jobs = [j for j in jobs if a.rebuild or not all(f.exists() for f in job_files(root, *j))]
            phase9.run_parallel("fit", a, jobs, script=__file__, gb=job_gb)
        else:
            phase9.pin_one_core()
            stage_fit(root, a.symbols, days, a.rebuild)
    if a.stage == "report":
        report(root, out, a.symbols)
    if a.stage == "repro":
        phase9.pin_one_core()
        stage_repro(root, out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase 15 pipeline (see docs/phase15-plan.md): the longer, recency-weighted training of
Phases 9-12, tested once on untouched days.

Four Binance USD-M perpetuals (Phase 9's BTCUSDT, SOLUSDT, LTCUSDT, ADAUSDT), two blocks of 20
consecutive days: 2023-07-04 … 2023-07-23 and 2024-02-04 … 2024-02-23. The last 4 days of each
block are test days (8 in all); none was downloaded or used by an earlier phase. For each test day
three training configurations are fitted, each with ridge full, ridge window, GBM full and the CNN
with seeds 0-8, every process on one core:

  n2   the 2 days before the test day, unweighted (Phase 9's n = 2 job)
  eq   the 16 days before it, equal weights through the weighted code path (Phase 11's baseline)
  h4   the 16 days before it, day weights 2^(-age/4) (Phase 11's H = 4)

Validation is the last 20% of the day before the test day in every configuration. Each job stores
R² rows, settings, prediction digests and the sufficient statistics of the nine CNN seeds' test
predictions (as Phase 14), from which the R² of any ensemble of the seeds follows.

Pre-registered statistic (as Phase 14): per test day, a difference in R² averaged over the four
contracts; mean over the 8 test days; interval mean ± t(7, 0.975) · sqrt(se_day² + var_seed),
var_seed from 2,000 resamples of the nine seeds (the same resample in every configuration).

Stages:
  oldref  the n2 job with nine seeds on Phase 9's old test days (2023-11-23 … 30), for the old-day
          reference values; checks ridge, GBM and CNN seeds 0-2 against Phase 9's n = 2 jobs
  check   the eq and h4 jobs on BTCUSDT 2023-11-23 (old data) against Phases 11 and 12
  data    download (checksum-verified) and build the 100 ms grid for the new days
  fit     per symbol, test day and configuration
  report  hypotheses, secondary tables, figure (run once; see the plan)
  repro   refit one job and compare with the cache bit for bit

Usage:
    python scripts/run_phase15.py --stage oldref --jobs 4
    python scripts/run_phase15.py --stage check --configs eq   # and h4, in parallel
    python scripts/run_phase15.py --stage data --jobs 3
    python scripts/run_phase15.py --stage fit --jobs 3 --mem-gb 13.5
    python scripts/run_phase15.py --stage report
    python scripts/run_phase15.py --stage repro
"""

from __future__ import annotations

import os

# One thread per process (as Phases 8-14), set before numpy, numba, scikit-learn or JAX load.
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "NUMBA_NUM_THREADS": "1",
              "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
os.environ.update(THREAD_ENV)

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import functools  # noqa: E402
import gc  # noqa: E402
import importlib  # noqa: E402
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

from qml import __version__, binance_archive, data, panel, plots  # noqa: E402

phase8 = importlib.import_module("run_phase8")
phase9 = importlib.import_module("run_phase9")
phase11 = importlib.import_module("run_phase11")
phase14 = importlib.import_module("run_phase14")

SYMBOLS, HORIZONS = phase9.SYMBOLS, phase9.HORIZONS
BLOCKS = {"A": [dt.date(2023, 7, 4) + dt.timedelta(days=i) for i in range(20)],
          "B": [dt.date(2024, 2, 4) + dt.timedelta(days=i) for i in range(20)]}
N_TEST = 4
TEST_DAYS = [d for b in BLOCKS.values() for d in b[-N_TEST:]]
DAYS = [d for b in BLOCKS.values() for d in b]
OLD_TEST_DAYS = phase9.TEST_DAYS
CONFIGS = ("n2", "eq", "h4")
HALF_LIFE = {"eq": phase11.EQUAL, "h4": 4}
TRAIN_DAYS = phase11.TRAIN_DAYS
SEEDS = phase14.SEEDS
MODELS = ("ridge full", "GBM full", "CNN")
N_BOOT, BOOT_SEED = phase14.N_BOOT, 15
CACHE, OLD_CACHE = "phase15", "phase15_old"
CHECK_CASE = ("BTCUSDT", OLD_TEST_DAYS[0])
REPRO_CASE = ("LTCUSDT", TEST_DAYS[-1], "h4")

# Comparisons: linear combinations of (model, configuration) arms.
COMPARISONS = {
    "GBM: 16d H=4 - 2d": {("GBM full", "h4"): 1, ("GBM full", "n2"): -1},
    "CNN: 16d H=4 - 2d": {("CNN", "h4"): 1, ("CNN", "n2"): -1},
    "CNN gain - GBM gain (16d H=4 vs 2d)": {("CNN", "h4"): 1, ("CNN", "n2"): -1,
                                            ("GBM full", "h4"): -1, ("GBM full", "n2"): 1},
    "GBM: H=4 - equal": {("GBM full", "h4"): 1, ("GBM full", "eq"): -1},
    "CNN: H=4 - equal": {("CNN", "h4"): 1, ("CNN", "eq"): -1},
    "CNN - GBM, 16d H=4": {("CNN", "h4"): 1, ("GBM full", "h4"): -1},
    # secondary
    "CNN - GBM, 2d": {("CNN", "n2"): 1, ("GBM full", "n2"): -1},
    "CNN - GBM, 16d equal": {("CNN", "eq"): 1, ("GBM full", "eq"): -1},
    "GBM: equal - 2d": {("GBM full", "eq"): 1, ("GBM full", "n2"): -1},
    "CNN: equal - 2d": {("CNN", "eq"): 1, ("CNN", "n2"): -1},
    "ridge: 16d H=4 - 2d": {("ridge full", "h4"): 1, ("ridge full", "n2"): -1},
    "ridge: H=4 - equal": {("ridge full", "h4"): 1, ("ridge full", "eq"): -1},
    "GBM - ridge, 16d H=4": {("GBM full", "h4"): 1, ("ridge full", "h4"): -1},
    "CNN - ridge, 16d H=4": {("CNN", "h4"): 1, ("ridge full", "h4"): -1},
}
# Direction: pooled lower end > 0 at the given horizon. Size: new pooled mean >= half the old one.
HYPOTHESES = {"H64": ("GBM: 16d H=4 - 2d", 100), "H65": ("CNN: 16d H=4 - 2d", 100),
              "H66": ("CNN gain - GBM gain (16d H=4 vs 2d)", 100), "H67": ("GBM: H=4 - equal", 100),
              "H68": ("CNN: H=4 - equal", 100), "H69": ("CNN - GBM, 16d H=4", 500)}
SIZE_HYPOTHESES = {"H70": ("GBM: 16d H=4 - 2d", 100), "H71": ("CNN: 16d H=4 - 2d", 100),
                   "H72": ("CNN - GBM, 16d H=4", 500)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase15"))
    p.add_argument("--symbols", nargs="*", default=SYMBOLS)
    p.add_argument("--stage", choices=["oldref", "check", "data", "fit", "report", "repro"], default="check")
    p.add_argument("--days", nargs="*", default=None, help="ISO dates; default: all days of the stage")
    p.add_argument("--configs", nargs="*", default=list(CONFIGS), help="training configurations (fit, check)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes, one job each, one core each")
    p.add_argument("--mem-gb", type=float, default=13.5, help="memory budget for parallel jobs")
    p.add_argument("--keep-raw", action="store_true", help="data stage: keep the raw zips after gridding")
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def job_gb(job: tuple) -> float:
    """Planning estimate of a job's peak memory (GB): 16-day jobs peaked at 3.78 in Phase 11."""
    return 3.0 if len(job) < 3 or job[2] == "n2" else 3.95


# ----------------------------------------------------------------------------- stage: data
def grid_files(root: Path, symbol: str, day) -> tuple[Path, Path]:
    cache = root / "processed" / CACHE / symbol
    return cache / f"grid_{day}.parquet", cache / f"info_{day}.json"


def build_grid(symbol: str, day: dt.date, root: Path, rebuild: bool, keep_raw: bool) -> None:
    """Phase 4's grid for one new symbol-day (the code of Phases 4, 9 and 14; no model is fitted).
    Unless ``keep_raw``, the two raw zips are deleted once the grid and their SHA-256 are written
    (disk; they can be downloaded again and verified against the recorded checksums)."""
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
    if not keep_raw:
        for p in files.values():
            p.unlink(missing_ok=True)


def load_grid(root: Path, symbol: str, day) -> pd.DataFrame:
    cols = sorted({"t_us", "mid", *phase8.STEP_COLS, *phase8.CTX_COLS, *phase8.Y_COLS}
                  | {c for h in HORIZONS for c in panel.feature_sets(h)["full"]})
    return pd.read_parquet(grid_files(root, symbol, day)[0], columns=cols)


def block_of(day: dt.date) -> list:
    for b in BLOCKS.values():
        if day in b:
            return b
    raise ValueError(f"{day} is in no block")


# ----------------------------------------------------------------------------- stage: fit
def fit_job(root: Path, symbol: str, day: dt.date, config: str, *, block: list | None = None, loader=load_grid,
            seeds=SEEDS) -> tuple[list[dict], dict, dict]:
    """One configuration for one test day: ridge full, ridge window, GBM full and the CNN with
    ``seeds``. n2 is Phase 9's n = 2 job; eq and h4 are Phase 11's weighted 16-day jobs."""
    block = block or block_of(day)
    k = block.index(day)
    n = 2 if config == "n2" else TRAIN_DAYS
    if k - n < 0:
        raise ValueError(f"{day}: fewer than {n} days before it in the block")
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("fit jobs must run on one core (pin_one_core)")
    train = [functools.partial(loader, root, symbol, d) for d in block[k - n:k]]
    preds: dict = {}
    kw = dict(nets=("cnn",), wide=False, phase4_refit=False, signal=False, seeds=tuple(seeds), keep_preds=preds)
    if config != "n2":
        h = HALF_LIFE[config]
        kw |= dict(extra={"half_life_days": h}, day_weights=phase11.day_weights(h), val_scores=True)
    else:
        kw |= dict(extra={"train_days": n})
    t0 = time.perf_counter()
    rows, meta, _ = phase8.fit_models(symbol, day, train, loader(root, symbol, day), **kw)
    meta["config"] = config
    meta["seeds"] = list(seeds)
    meta["fit_seconds"] = time.perf_counter() - t0
    meta["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KiB on Linux
    meta["cpu_cores"] = len(os.sched_getaffinity(0))
    meta["xla_threads"] = phase9.xla_threads()
    return rows, meta, preds


def job_files(root: Path, symbol: str, day, config: str, cache: str = CACHE) -> tuple[Path, Path, Path]:
    c = root / "processed" / cache / symbol
    return c / f"r2_{day}_{config}.parquet", c / f"suff_{day}_{config}.npz", c / f"fit_{day}_{config}.json"


def run_and_store(root: Path, symbol: str, day, config: str, cache: str, rebuild: bool, **kw) -> None:
    f_r2, f_suff, f_meta = job_files(root, symbol, day, config, cache)
    if all(f.exists() for f in (f_r2, f_suff, f_meta)) and not rebuild:
        return
    print(f"[{symbol} {day} {config}] fitting", flush=True)
    rows, meta, preds = fit_job(root, symbol, day, config, **kw)
    f_r2.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(f_r2, index=False)
    np.savez(f_suff, **phase14.sufficient_stats(preds))
    f_meta.write_text(json.dumps(meta, indent=1))  # written last: marks a complete job
    gc.collect()


# ----------------------------------------------------------------------------- stages: oldref, check, repro
def compare_items(key: dict, ref: str, meta: dict, rows: list[dict], old_meta: dict, old_r2: pd.DataFrame,
                  names: list[str], models: list[str]) -> list[dict]:
    new = pd.DataFrame(rows)
    res = [key | {"reference": ref, "item": f"digest {n}",
                  "identical": meta["pred_sha256"].get(n) == old_meta["pred_sha256"][n]} for n in names]
    for m in models:
        a = new[new.model == m].sort_values("horizon_ms").oos_r2.to_numpy()
        b = old_r2[old_r2.model == m].sort_values("horizon_ms").oos_r2.to_numpy()
        res.append(key | {"reference": ref, "item": f"R² {m}", "identical": len(a) == len(b) and bool((a == b).all())})
    return res


BASE_DIGESTS = [f"{m} {h}ms" for m in ("ridge full", "GBM full", "ridge window") for h in HORIZONS]


def stage_oldref(root: Path, out: Path, symbols: list[str], days: list, rebuild: bool) -> None:
    """The n2 job with nine seeds on Phase 9's old test days, and its check against Phase 9."""
    for s in symbols:
        for d in days:
            run_and_store(root, s, d, "n2", OLD_CACHE, rebuild, block=phase9.BLOCK, loader=phase9.load_grid)


def oldref_check(root: Path, symbols: list[str]) -> pd.DataFrame:
    """Every old n2 job against Phase 9's n = 2 job: ridge, window ridge, GBM and CNN seeds 0-2."""
    res = []
    for s in symbols:
        for d in OLD_TEST_DAYS:
            f_r2, _, f_meta = job_files(root, s, d, "n2", OLD_CACHE)
            p9 = root / "processed" / "phase9" / s
            res += compare_items({"symbol": s, "test_date": d.isoformat()}, "phase9 n=2",
                                 json.loads(f_meta.read_text()), pd.read_parquet(f_r2).to_dict("records"),
                                 json.loads((p9 / f"fit_{d}_n2.json").read_text()),
                                 pd.read_parquet(p9 / f"r2_{d}_n2.parquet"),
                                 BASE_DIGESTS + [f"CNN seed {k}" for k in (0, 1, 2)],
                                 ["ridge full", "GBM full", "ridge window", *[f"CNN seed {k}" for k in (0, 1, 2)]])
    return pd.DataFrame(res)


def stage_check(root: Path, out: Path, configs: list[str]) -> None:
    """The eq and h4 jobs on old data against Phase 11 (ridge, window ridge, GBM; for h4 also CNN
    seeds 0-2) and Phase 12 (CNN seeds 0-8 and the ensemble)."""
    symbol, day = CHECK_CASE
    for config in configs:
        h = HALF_LIFE[config]
        print(f"[check] {symbol} {day} {config} (old data)", flush=True)
        rows, meta, preds = fit_job(root, symbol, day, config, block=phase9.BLOCK, loader=phase9.load_grid)
        key = {"symbol": symbol, "test_date": day.isoformat(), "config": config}
        p11, p12 = root / "processed" / "phase11" / symbol, root / "processed" / "phase12" / symbol
        nets11 = [f"CNN seed {k}" for k in (0, 1, 2)] if h != phase11.EQUAL else []
        res = compare_items(key, f"phase11 H={h}", meta, rows, json.loads((p11 / f"fit_{day}_h{h}.json").read_text()),
                            pd.read_parquet(p11 / f"r2_{day}_h{h}.parquet"), BASE_DIGESTS + nets11,
                            ["ridge full", "GBM full", "ridge window", *nets11])
        cnn = [f"CNN seed {k}" for k in SEEDS] + ["CNN"]
        res += compare_items(key, f"phase12 H={h}", meta, rows, json.loads((p12 / f"fit_{day}_h{h}.json").read_text()),
                             pd.read_parquet(p12 / f"r2_{day}_h{h}.parquet"), cnn, cnn)
        suff = phase14.sufficient_stats(preds)
        ens = pd.DataFrame(rows).query("model == 'CNN'").set_index("horizon_ms").oos_r2
        gap = max(abs(float(phase14.r2_from_stats(suff, hz, np.full(9, 1 / 9))[0]) - ens[hz]) for hz in HORIZONS)
        res.append(key | {"reference": "this job", "item": "nine-seed R² from sufficient statistics (|diff| < 1e-6)",
                          "identical": bool(gap < 1e-6)})
        res = pd.DataFrame(res)
        out.mkdir(parents=True, exist_ok=True)
        res.to_csv(out / f"path_check_{config}.csv", index=False)
        pd.DataFrame([{"config": config, "fit_seconds": meta["fit_seconds"], "max_rss_gb": meta["max_rss_gb"],
                       "cpu_cores": meta["cpu_cores"], "xla_threads": meta["xla_threads"]}]).to_csv(
            out / f"path_check_cost_{config}.csv", index=False, float_format="%.4g")
        print(res.to_string(), flush=True)
        print(f"fit {meta['fit_seconds']:.0f} s, {meta['max_rss_gb']:.2f} GB", flush=True)


def stage_repro(root: Path, out: Path) -> None:
    symbol, day, config = REPRO_CASE
    f_r2, f_suff, f_meta = job_files(root, symbol, day, config)
    print(f"[repro] {symbol} {day} {config}", flush=True)
    rows, meta, preds = fit_job(root, symbol, day, config)
    old_meta, old_r2 = json.loads(f_meta.read_text()), pd.read_parquet(f_r2)
    key = {"symbol": symbol, "test_date": day.isoformat(), "config": config}
    res = [key | {"item": f"predictions {k}", "identical": meta["pred_sha256"].get(k) == v}
           for k, v in old_meta["pred_sha256"].items()]
    res.append(key | {"item": "all R² values", "identical": len(rows) == len(old_r2) and bool(
        (pd.DataFrame(rows)["oos_r2"].to_numpy() == old_r2["oos_r2"].to_numpy()).all())})
    res.append(key | {"item": "chosen settings", "identical": meta["settings"] == old_meta["settings"]})
    old, suff = np.load(f_suff), phase14.sufficient_stats(preds)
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


def unique_r2(r: pd.DataFrame, model: str, h: int) -> float:
    x = r[(r.model == model) & (r.horizon_ms == h)].oos_r2
    if len(x) != 1:
        raise ValueError(f"{model} {h} ms: {len(x)} rows")
    return float(x.iloc[0])


def load_new(root: Path, symbols: list[str], days: list) -> tuple[dict, dict]:
    """R² rows (ridge full, GBM full) and CNN sufficient statistics per (symbol, day, configuration)."""
    r2, suff = {}, {}
    for s in symbols:
        for d in days:
            for c in CONFIGS:
                f_r2, f_suff, _ = job_files(root, s, d, c)
                r2[s, d, c] = pd.read_parquet(f_r2)
                suff[s, d, c] = dict(np.load(f_suff))
    return r2, suff


def load_old(root: Path, symbols: list[str], days: list) -> tuple[dict, dict]:
    """The same for the old Phase 9 test days: ridge and GBM from Phase 9 (n = 2) and Phase 11
    (H = 0, H = 4); the CNN from this phase's old n2 jobs and Phase 12's stored predictions."""
    r2, suff = {}, {}
    p = root / "processed"
    for s in symbols:
        for d in days:
            r2[s, d, "n2"] = pd.read_parquet(p / "phase9" / s / f"r2_{d}_n2.parquet")
            suff[s, d, "n2"] = dict(np.load(job_files(root, s, d, "n2", OLD_CACHE)[1]))
            for c, h in HALF_LIFE.items():
                r2[s, d, c] = pd.read_parquet(p / "phase11" / s / f"r2_{d}_h{h}.parquet")
                z = np.load(p / "phase12" / s / f"preds_{d}_h{h}.npz")
                suff[s, d, c] = phase14.sufficient_stats({k: z[k] for k in z.files})
    return r2, suff


def arms(r2: dict, suff: dict, symbols: list[str], days: list, h: int, weights: np.ndarray) -> dict:
    """R² arrays (days × symbols) per (model, configuration); the CNN also per seed resample
    (resamples × days × symbols) under key (\"CNN boot\", configuration)."""
    out = {}
    eq = np.full(9, 1 / 9)
    for c in CONFIGS:
        for m in ("ridge full", "GBM full"):
            out[m, c] = np.array([[unique_r2(r2[s, d, c], m, h) for s in symbols] for d in days])
        out["CNN", c] = np.array([[phase14.r2_from_stats(suff[s, d, c], h, eq)[0] for s in symbols] for d in days])
        out["CNN boot", c] = np.stack([np.stack([phase14.r2_from_stats(suff[s, d, c], h, weights) for s in symbols],
                                                axis=1) for d in days], axis=1)
    return out


def combine(arr: dict, coefs: dict, keep: list[int] | None = None) -> dict:
    """Pooled statistic of a linear combination of arms; the seed component uses the same seed
    resample in every configuration."""
    sl = slice(None) if keep is None else keep
    point = sum(c * arr[k][sl] for k, c in coefs.items())
    has_cnn = any(m == "CNN" for m, _ in coefs)
    boot = None
    if has_cnn:
        b = sum(c * (arr["CNN boot", cfg][:, sl] if m == "CNN" else arr[m, cfg][sl][None])
                for (m, cfg), c in coefs.items())
        boot = b.mean(axis=(1, 2))
    return phase14.pooled(point, np.zeros_like(point), boot)


def report(root: Path, out: Path, symbols: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    note = (f"Data: data.binance.vision USD-M futures, {len(symbols)} symbols, untouched test days "
            f"{', '.join(f'{b[-N_TEST]} … {b[-1]}' for b in BLOCKS.values())}; CNN with 9 seeds, one core.")
    metas = [json.loads(job_files(root, s, d, c)[2].read_text()) for s in symbols for d in TEST_DAYS for c in CONFIGS]
    settings = pd.DataFrame([{"symbol": m["symbol"], "test_date": m["test_date"], "config": m["config"],
                              "fit_seconds": m["fit_seconds"], "max_rss_gb": m["max_rss_gb"],
                              "cpu_cores": m["cpu_cores"], "xla_threads": m["xla_threads"]} | m["settings"]
                             for m in metas])
    if not ((settings.cpu_cores == 1) & (settings.xla_threads == 1)).all():
        raise RuntimeError("a fit job ran on more than one core or XLA thread")
    settings.to_csv(out / "chosen_settings.csv", index=False, float_format="%.6g")
    info = pd.DataFrame([json.loads(grid_files(root, s, d)[1].read_text()) | {"sha256": None}
                         for s in symbols for d in DAYS]).drop(columns="sha256")
    info.to_csv(out / "data_summary.csv", index=False, float_format="%.6g")

    w = seed_weights()
    r2n, sn = load_new(root, symbols, TEST_DAYS)
    r2o, so = load_old(root, symbols, OLD_TEST_DAYS)
    daily = []
    new_arr, old_arr = {}, {}
    for h in HORIZONS:
        new_arr[h] = arms(r2n, sn, symbols, TEST_DAYS, h, w)
        old_arr[h] = arms(r2o, so, symbols, OLD_TEST_DAYS, h, w)
        for (m, c), v in new_arr[h].items():
            if m == "CNN boot":
                continue
            for i, d in enumerate(TEST_DAYS):
                for j, s in enumerate(symbols):
                    daily.append({"symbol": s, "test_date": d.isoformat(), "horizon_ms": h, "model": m, "config": c,
                                  "oos_r2": v[i, j]})
    daily = pd.DataFrame(daily)
    daily.to_csv(out / "r2_daily.csv", index=False, float_format="%.6g")

    # ---- pooled comparisons, new and old days, every horizon
    pool, old = [], []
    for h in HORIZONS:
        for name, coefs in COMPARISONS.items():
            v, o = combine(new_arr[h], coefs), combine(old_arr[h], coefs)
            pool.append({"horizon_ms": h, "comparison": name} | v)
            diff, se = v["mean"] - o["mean"], float(np.hypot(v["se"], o["se"]))
            old.append({"horizon_ms": h, "comparison": name, "old_mean": o["mean"], "old_lo": o["lo"],
                        "old_hi": o["hi"], "new_mean": v["mean"], "new_lo": v["lo"], "new_hi": v["hi"],
                        "new_minus_old": diff, "new_minus_old_lo": diff - 1.96 * se,
                        "new_minus_old_hi": diff + 1.96 * se})
    pool, old = pd.DataFrame(pool), pd.DataFrame(old)
    pool.to_csv(out / "pooled.csv", index=False, float_format="%.6g")
    old.to_csv(out / "old_vs_new_days.csv", index=False, float_format="%.6g")

    # ---- by block (4 test days each; secondary)
    blk = []
    for bname, b in BLOCKS.items():
        keep = [i for i, d in enumerate(TEST_DAYS) if d in b[-N_TEST:]]
        for h in HORIZONS:
            for name, coefs in COMPARISONS.items():
                blk.append({"block": bname, "test_days": f"{b[-N_TEST]} … {b[-1]}", "horizon_ms": h,
                            "comparison": name} | combine(new_arr[h], coefs, keep))
    blk = pd.DataFrame(blk)
    blk.to_csv(out / "pooled_by_block.csv", index=False, float_format="%.6g")

    # ---- leave one test day out (100 ms; 500 ms for H69)
    loo = []
    for i, d in enumerate(TEST_DAYS):
        keep = [j for j in range(len(TEST_DAYS)) if j != i]
        for name, h in HYPOTHESES.values():
            loo.append({"left_out": d.isoformat(), "comparison": name, "horizon_ms": h}
                       | combine(new_arr[h], COMPARISONS[name], keep))
    pd.DataFrame(loo).to_csv(out / "leave_one_day_out.csv", index=False, float_format="%.6g")

    # ---- per contract (mean ± 1.96 s.e. over the 8 days; descriptive)
    per = []
    for h in HORIZONS:
        for name, coefs in COMPARISONS.items():
            x = sum(c * new_arr[h][k] for k, c in coefs.items())
            for j, s in enumerate(symbols):
                m, se = float(x[:, j].mean()), float(x[:, j].std(ddof=1) / np.sqrt(len(x)))
                per.append({"symbol": s, "horizon_ms": h, "comparison": name, "label": name, "mean": m, "se": se,
                            "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n": len(x)})
    per = pd.DataFrame(per)
    per.to_csv(out / "per_contract.csv", index=False, float_format="%.6g")

    # ---- mean R² by model and configuration
    daily.groupby(["horizon_ms", "model", "config"]).oos_r2.mean().unstack("config")[list(CONFIGS)].to_csv(
        out / "mean_r2.csv", float_format="%.6g")

    # ---- hypotheses
    hyp = []
    for hname, (comp, h) in HYPOTHESES.items():
        v = pool[(pool.horizon_ms == h) & (pool.comparison == comp)].iloc[0]
        bm = blk[(blk.horizon_ms == h) & (blk.comparison == comp)].set_index("block")["mean"]
        hyp.append({"hypothesis": hname, "comparison": comp, "horizon_ms": h,
                    "criterion": "(a) pooled lower end > 0 and (b) mean > 0 in each block", "mean": v["mean"],
                    "lo": v["lo"], "hi": v["hi"], "pooled_holds": bool(v["lo"] > 0),
                    **{f"block {k} mean": float(bm[k]) for k in BLOCKS},
                    "blocks_hold": bool((bm > 0).all()), "holds": bool(v["lo"] > 0 and (bm > 0).all())})
    for hname, (comp, h) in SIZE_HYPOTHESES.items():
        o = old[(old.horizon_ms == h) & (old.comparison == comp)].iloc[0]
        hyp.append({"hypothesis": hname, "comparison": comp, "horizon_ms": h,
                    "criterion": "new pooled mean >= 0.5 x old pooled mean (point estimates)",
                    "mean": o["new_mean"], "old_mean": o["old_mean"], "threshold": 0.5 * o["old_mean"],
                    "new_minus_old_lo": o["new_minus_old_lo"], "new_minus_old_hi": o["new_minus_old_hi"],
                    "holds": bool(o["new_mean"] >= 0.5 * o["old_mean"])})
    hyp = pd.DataFrame(hyp)
    hyp.to_csv(out / "hypotheses.csv", index=False, float_format="%.6g")
    print(hyp.to_string(), flush=True)

    # ---- figure: per contract, the six direction hypotheses' comparisons at 100 ms
    names = [c for c, _ in HYPOTHESES.values()]
    fig = per[(per.horizon_ms == 100) & per.comparison.isin(names)]
    plots.plot_intervals(fig, [s for s in SYMBOLS if s in symbols], names, out / "fig1_comparisons_by_contract_100ms.png",
                         "difference in R², 100 ms", note, color=plots.SERIES[0], ncol=2)

    import jax
    import jaxlib
    import optax
    import sklearn

    meta_out = {"version": __version__, "thread_env": THREAD_ENV, "fit_jobs_pinned_to_one_core": True,
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__, "jax": jax.__version__, "jaxlib": jaxlib.__version__,
                "optax": optax.__version__, "symbols": symbols,
                "blocks": {k: [b[0].isoformat(), b[-1].isoformat()] for k, b in BLOCKS.items()},
                "test_days": [d.isoformat() for d in TEST_DAYS], "old_test_days": [d.isoformat() for d in OLD_TEST_DAYS],
                "configs": {"n2": "2 days, unweighted", "eq": "16 days, equal weights", "h4": "16 days, half-life 4 days"},
                "seeds": list(SEEDS), "n_seed_resamples": N_BOOT, "resample_seed": BOOT_SEED}
    (out / "run_metadata.json").write_text(json.dumps(meta_out, indent=1))


def old_reference(root: Path, out: Path, symbols: list[str]) -> pd.DataFrame:
    """Old-day pooled values of every comparison (the reference for the plan's thresholds)."""
    w = seed_weights()
    r2o, so = load_old(root, symbols, OLD_TEST_DAYS)
    rows = []
    for h in HORIZONS:
        arr = arms(r2o, so, symbols, OLD_TEST_DAYS, h, w)
        for name, coefs in COMPARISONS.items():
            rows.append({"horizon_ms": h, "comparison": name} | combine(arr, coefs))
    res = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "old_reference.csv", index=False, float_format="%.6g")
    chk = oldref_check(root, symbols)
    chk.to_csv(out / "oldref_check.csv", index=False)
    print(f"oldref check: {int(chk.identical.sum())} of {len(chk)} identical", flush=True)
    return res


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    given = None if a.days is None else [dt.date.fromisoformat(d) for d in a.days]
    if a.stage == "oldref":
        days = given or OLD_TEST_DAYS
        if a.jobs > 1:
            jobs = [(s, d) for d in days for s in a.symbols]
            jobs = [j for j in jobs if a.rebuild or not all(f.exists() for f in job_files(root, *j, "n2", OLD_CACHE))]
            phase9.run_parallel("oldref", a, jobs, script=__file__, gb=job_gb)
            print(old_reference(root, out, a.symbols).query("horizon_ms in (100, 500)").to_string(), flush=True)
        else:
            phase9.pin_one_core()
            stage_oldref(root, out, a.symbols, days, a.rebuild)
    if a.stage == "check":
        phase9.pin_one_core()
        stage_check(root, out, a.configs)
    if a.stage == "data":
        days = given or DAYS
        if a.jobs > 1:
            phase9.run_parallel("data", a, [(s, d) for s in a.symbols for d in days], script=__file__)
        else:
            for s in a.symbols:
                for d in days:
                    build_grid(s, d, root, a.rebuild, a.keep_raw)
    if a.stage == "fit":
        days = given or TEST_DAYS
        if a.jobs > 1:
            jobs = [(s, d, c) for c in ("h4", "eq", "n2") if c in a.configs for d in days for s in a.symbols]
            jobs = [j for j in jobs if a.rebuild or not all(f.exists() for f in job_files(root, *j))]
            phase9.run_parallel("fit", a, jobs, script=__file__, flag="--configs", label="config", gb=job_gb)
        else:
            phase9.pin_one_core()
            for s in a.symbols:
                for d in days:
                    for c in a.configs:
                        run_and_store(root, s, d, c, CACHE, a.rebuild)
    if a.stage == "report":
        report(root, out, a.symbols)
    if a.stage == "repro":
        phase9.pin_one_core()
        stage_repro(root, out)


if __name__ == "__main__":
    main()

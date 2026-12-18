#!/usr/bin/env python3
"""Phase 13 pipeline (see docs/phase13-plan.md): earlier CNN verdicts with nine seeds.

Part A. Phase 8's CNN (nine contracts, 8 walk-forward test days, two training days) is refitted
with nine seeds, 0 … 8, instead of three, every process on one core. Everything else is the
Phase 8 job as rerun on one core in Phase 10 (cache ``data/processed/phase8_one_core``): data,
training, validation and test rows, settings. Seeds 0, 1 and 2 must reproduce that run's networks
bit for bit. Each job stores every seed's test predictions on the non-overlapping test samples.
ridge full and GBM full are taken from the one-core cache (bit-identical to the published Phase 8
run, Phase 10).

Part B (no new fit). Phase 11's comparison of the CNN with the trees, with the nine-seed CNN of
Phase 12 (stored predictions) against Phase 11's GBM full, with H = 4 and with equal weights.

Ensembles: "seeds 0-2" (published), "seeds 3-5", "seeds 6-8" (replications), "seeds 0-8", and the
84 three-seed ensembles (descriptive).

Stages:
  check   BTCUSDT 2023-08-01, seeds 0-2 through the networks-only path against the one-core cache
  fit     per symbol and test day: the CNN with seeds 0-8
  report  ensembles, paired comparisons, hypotheses, figures, Part B
  repro   refit one job and compare with the cache bit for bit

Every fit process runs on one CPU core (see run_phase9). Use --jobs for parallel jobs.

Usage:
    python scripts/run_phase13.py --stage check
    python scripts/run_phase13.py --stage fit --jobs 4 --mem-gb 13.5
    python scripts/run_phase13.py --stage report
    python scripts/run_phase13.py --stage repro
"""

from __future__ import annotations

import os

# One thread per process (as Phases 8-12), set before numpy, numba, scikit-learn or JAX load.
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

from qml import __version__, analysis, plots  # noqa: E402

phase8 = importlib.import_module("run_phase8")
phase9 = importlib.import_module("run_phase9")
phase12 = importlib.import_module("run_phase12")

SYMBOLS, DAYS, TEST_DAYS, HORIZONS = phase8.SYMBOLS, phase8.DAYS, phase8.TEST_DAYS, phase8.HORIZONS
SEEDS = tuple(range(9))
PUBLISHED = (0, 1, 2)
ENSEMBLES = phase12.ENSEMBLES
REPLICATIONS = phase12.REPLICATIONS
ONE_CORE = "phase8_one_core"  # Phase 10's one-core rerun of Phase 8: the reference
BASELINES = ("ridge full", "GBM full")
CHECK_CASE = ("BTCUSDT", TEST_DAYS[0])
REPRO_CASE = ("DOGEUSDT", TEST_DAYS[-1])
N_RIDGE, N_GBM = 7, 2  # H55/H56: CI > 0 on >= 7 of 9; H57: CI > 0 on at most 2 of 9


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase13"))
    p.add_argument("--symbols", nargs="*", default=SYMBOLS)
    p.add_argument("--stage", choices=["check", "fit", "report", "repro"], default="fit")
    p.add_argument("--days", nargs="*", default=None, help="ISO test dates; default: all test days")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes, one job each, one core each")
    p.add_argument("--mem-gb", type=float, default=13.5, help="fit stage: memory budget for parallel jobs")
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def job_gb(job: tuple) -> float:
    """Planning estimate of a job's peak memory (GB), measured in the check stage."""
    return 2.5


# ----------------------------------------------------------------------------- stage: fit
def fit_job(root: Path, symbol: str, day: dt.date, seeds=SEEDS) -> tuple[list[dict], dict, dict]:
    """The CNN alone, with ``seeds``, trained as Phase 8's job (the two days before the test day).
    Returns the R² rows, the metadata and the test labels and predictions."""
    k = DAYS.index(day)
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("fit jobs must run on one core (pin_one_core)")
    train = [phase8.load_grid(root, symbol, d) for d in DAYS[k - 2:k]]
    preds: dict = {}
    t0 = time.perf_counter()
    rows, meta, _ = phase8.fit_models(symbol, day, train, phase8.load_grid(root, symbol, day), nets=("cnn",),
                                      wide=False, phase4_refit=False, signal=False, seeds=tuple(seeds),
                                      nets_only=True, keep_preds=preds)
    meta["seeds"] = list(seeds)
    meta["fit_seconds"] = time.perf_counter() - t0
    meta["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KiB on Linux
    meta["cpu_cores"] = len(os.sched_getaffinity(0))
    meta["xla_threads"] = phase9.xla_threads()
    return rows, meta, preds


def job_files(root: Path, symbol: str, day) -> tuple[Path, Path, Path]:
    cache = root / "processed" / "phase13" / symbol
    return cache / f"r2_{day}.parquet", cache / f"preds_{day}.npz", cache / f"fit_{day}.json"


def stage_fit(root: Path, symbols: list[str], days: list, rebuild: bool) -> None:
    for symbol in symbols:
        for day in days:
            f_r2, f_pred, f_meta = job_files(root, symbol, day)
            if all(f.exists() for f in (f_r2, f_pred, f_meta)) and not rebuild:
                continue
            print(f"[{symbol} {day}] fitting", flush=True)
            rows, meta, preds = fit_job(root, symbol, day)
            f_r2.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(f_r2, index=False)
            np.savez(f_pred, **preds)
            f_meta.write_text(json.dumps(meta, indent=1))  # written last: marks a complete job
            gc.collect()


# ----------------------------------------------------------------------------- stages: check, repro
def published(root: Path, symbol: str, day) -> tuple[pd.DataFrame, dict]:
    """Phase 10's one-core job for this symbol and test day (seeds 0-2)."""
    cache = root / "processed" / ONE_CORE / symbol
    return pd.read_parquet(cache / f"r2_{day}.parquet"), json.loads((cache / f"fit_{day}.json").read_text())


def ensemble_check(key: dict, preds: dict, old_r2: pd.DataFrame) -> list[dict]:
    """The published ensemble's R² (seeds 0-2), recomputed from the stored predictions."""
    res = []
    for hz in HORIZONS:
        ens = np.mean([preds[f"CNN seed {s} {hz}ms"] for s in PUBLISHED], axis=0)
        r2 = analysis.oos_r2(preds[f"y {hz}ms"], ens)
        pub = old_r2[(old_r2.model == "CNN") & (old_r2.horizon_ms == hz)].oos_r2.iloc[0]
        res.append(key | {"item": f"R² CNN ensemble (seeds 0-2) {hz}ms from stored predictions",
                          "identical": bool(r2 == pub)})
    return res


def stage_check(root: Path, out: Path) -> None:
    symbol, day = CHECK_CASE
    print(f"[check] {symbol} {day}, seeds 0-2, networks only", flush=True)
    rows, meta, preds = fit_job(root, symbol, day, seeds=PUBLISHED)
    old_r2, old_meta = published(root, symbol, day)
    key = {"symbol": symbol, "test_date": day.isoformat()}
    res = pd.DataFrame(phase12.compare_published(key, meta, rows, old_r2, old_meta)
                       + ensemble_check(key, preds, old_r2))
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "path_check.csv", index=False)
    pd.DataFrame([{"fit_seconds": meta["fit_seconds"], "max_rss_gb": meta["max_rss_gb"], "seeds": 3,
                   "cpu_cores": meta["cpu_cores"], "xla_threads": meta["xla_threads"]}]).to_csv(
        out / "path_check_cost.csv", index=False, float_format="%.4g")
    print(res.to_string(), flush=True)
    print(f"fit {meta['fit_seconds']:.0f} s, {meta['max_rss_gb']:.2f} GB", flush=True)


def stage_repro(root: Path, out: Path) -> None:
    symbol, day = REPRO_CASE
    f_r2, f_pred, f_meta = job_files(root, symbol, day)
    print(f"[repro] {symbol} {day}", flush=True)
    rows, meta, preds = fit_job(root, symbol, day)
    old_meta, old_r2 = json.loads(f_meta.read_text()), pd.read_parquet(f_r2)
    key = {"symbol": symbol, "test_date": day.isoformat()}
    res = [key | {"item": f"predictions {k}", "identical": meta["pred_sha256"].get(k) == v}
           for k, v in old_meta["pred_sha256"].items()]
    res.append(key | {"item": "all R² values", "identical": len(rows) == len(old_r2) and bool(
        (pd.DataFrame(rows)["oos_r2"].to_numpy() == old_r2["oos_r2"].to_numpy()).all())})
    res.append(key | {"item": "chosen settings", "identical": meta["settings"] == old_meta["settings"]})
    old = np.load(f_pred)
    res.append(key | {"item": "stored test predictions", "identical": set(old.files) == set(preds) and all(
        np.array_equal(old[k], preds[k], equal_nan=True) for k in preds)})
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(res)
    res.to_csv(out / "reproducibility.csv", index=False)
    print(res.to_string(), flush=True)


# ----------------------------------------------------------------------------- stage: report
def cnn_r2(z, key: dict, triples: bool = True) -> list[dict]:
    """R² of every seed, (every three-seed ensemble) and the named ensembles from stored predictions."""
    rows = []
    for hz in HORIZONS:
        y = z[f"y {hz}ms"]
        p = {k: z[f"CNN seed {k} {hz}ms"] for k in SEEDS}
        for k in SEEDS:
            rows.append(key | {"horizon_ms": hz, "ensemble": f"seed {k}", "kind": "single seed",
                               "oos_r2": analysis.oos_r2(y, p[k])})
        for t in itertools.combinations(SEEDS, 3) if triples else ():
            rows.append(key | {"horizon_ms": hz, "ensemble": "seeds " + ",".join(map(str, t)), "kind": "three seeds",
                               "oos_r2": analysis.oos_r2(y, np.mean([p[k] for k in t], axis=0))})
        for name, t in ENSEMBLES.items():
            rows.append(key | {"horizon_ms": hz, "ensemble": name, "kind": "named",
                               "oos_r2": analysis.oos_r2(y, np.mean([p[k] for k in t], axis=0))})
    return rows


def paired(r: pd.DataFrame, base: pd.DataFrame, ens: str, by: list[str], drop_day: str | None = None) -> pd.DataFrame:
    """CNN (ensemble ``ens``) minus the baseline, paired within ``by`` + test day and horizon; mean
    ± 1.96 s.e. over the test days (one left out if ``drop_day``)."""
    k = [*by, "test_date", "horizon_ms"]
    x = r[r.ensemble == ens][k + ["oos_r2"]].merge(base[k + ["oos_r2"]], on=k, suffixes=("", "_base"),
                                                     validate="one_to_one")
    if drop_day is not None:
        x = x[x.test_date != drop_day]
    x["diff"] = x["oos_r2"] - x["oos_r2_base"]
    return phase8.summarise(x, [*by, "horizon_ms"], "diff")


def counts(s: pd.DataFrame, h: int = 100) -> tuple[int, int]:
    s = s[s.horizon_ms == h]
    return int((s.lo > 0).sum()), int((s.hi < 0).sum())


def report_part_a(root: Path, out: Path, symbols: list[str]) -> pd.DataFrame:
    note = (f"Data: data.binance.vision USD-M futures, {len(symbols)} symbols, walk-forward test days "
            f"{TEST_DAYS[0]} … {TEST_DAYS[-1]}; CNN with 9 seeds, Phase 8 setup on one core.")
    rows, metas, base = [], [], []
    for s in symbols:
        for d in TEST_DAYS:
            _, f_pred, f_meta = job_files(root, s, d)
            metas.append(json.loads(f_meta.read_text()))
            rows += cnn_r2(np.load(f_pred), {"symbol": s, "test_date": d.isoformat()})
            old_r2, _ = published(root, s, d)
            base.append(old_r2[old_r2.model.isin(BASELINES)][["symbol", "test_date", "horizon_ms", "model",
                                                              "oos_r2"]])
    r, base = pd.DataFrame(rows), pd.concat(base, ignore_index=True)
    settings = pd.DataFrame([{"symbol": m["symbol"], "test_date": m["test_date"], "fit_seconds": m["fit_seconds"],
                              "max_rss_gb": m["max_rss_gb"], "cpu_cores": m["cpu_cores"],
                              "xla_threads": m["xla_threads"]} | m["settings"] for m in metas])
    if not ((settings.cpu_cores == 1) & (settings.xla_threads == 1)).all():
        raise RuntimeError("a fit job ran on more than one core or XLA thread")
    settings.to_csv(out / "chosen_settings.csv", index=False, float_format="%.6g")

    # ---- seeds 0-2 against Phase 10's one-core jobs, bit for bit
    chk = []
    for m in metas:
        d = dt.date.fromisoformat(m["test_date"])
        old_r2, old_meta = published(root, m["symbol"], d)
        f_r2, f_pred, _ = job_files(root, m["symbol"], d)
        key = {"symbol": m["symbol"], "test_date": m["test_date"]}
        chk += phase12.compare_published(key, m, pd.read_parquet(f_r2).to_dict("records"), old_r2, old_meta)
        chk += ensemble_check(key, np.load(f_pred), old_r2)
    chk = pd.DataFrame(chk)
    chk.to_csv(out / "published_check.csv", index=False)
    if not chk.identical.all():
        raise RuntimeError("seeds 0-2 do not reproduce the one-core Phase 8 networks")

    r.to_csv(out / "r2_daily.csv", index=False, float_format="%.6g")
    named = r[r.kind != "three seeds"]
    phase8.summarise(named, ["ensemble", "symbol", "horizon_ms"], "oos_r2").to_csv(
        out / "r2_by_ensemble.csv", index=False, float_format="%.6g")

    # ---- CNN minus ridge full and minus GBM full, per named ensemble and single seed
    labels = [*ENSEMBLES, *[f"seed {k}" for k in SEEDS]]
    pr = pd.concat([paired(r, base[base.model == b], ens, ["symbol"]).assign(ensemble=ens, baseline=b)
                    for b in BASELINES for ens in labels], ignore_index=True)
    pr.to_csv(out / "paired.csv", index=False, float_format="%.6g")

    # ---- leave one test day out
    lo = []
    for b in BASELINES:
        for ens in ENSEMBLES:
            for d in TEST_DAYS:
                s = paired(r, base[base.model == b], ens, ["symbol"], d.isoformat())
                for hz in HORIZONS:
                    pos, neg = counts(s, hz)
                    lo.append({"baseline": b, "ensemble": ens, "left_out": d.isoformat(), "horizon_ms": hz,
                               "ci_above_0": pos, "ci_below_0": neg})
    lo = pd.DataFrame(lo)
    lo.to_csv(out / "leave_one_day_out.csv", index=False)

    # ---- all 84 three-seed ensembles: counts of contracts with CI > 0 and CI < 0
    tri = []
    for ens in sorted(r[r.kind == "three seeds"].ensemble.unique()):
        for b in BASELINES:
            s = paired(r, base[base.model == b], ens, ["symbol"])
            for hz in HORIZONS:
                pos, neg = counts(s, hz)
                tri.append({"baseline": b, "ensemble": ens, "horizon_ms": hz, "ci_above_0": pos, "ci_below_0": neg,
                            "published": ens == "seeds 0,1,2",
                            "disjoint_from_published": not set(map(int, ens[6:].split(","))) & set(PUBLISHED)})
    tri = pd.DataFrame(tri)
    tri.to_csv(out / "three_seed_ensembles.csv", index=False)
    for col in ("ci_above_0", "ci_below_0"):
        tri.groupby(["baseline", "horizon_ms", col]).size().unstack(fill_value=0).to_csv(
            out / f"three_seed_distribution_{col}.csv")

    # ---- seed spread
    sp = []
    for (s, hz), g in r.groupby(["symbol", "horizon_ms"]):
        for kind in ("single seed", "three seeds"):
            sel = g[g.kind == kind]
            sp.append({"symbol": s, "horizon_ms": hz, "kind": kind,
                       "mean_sd_across_draws": float(sel.groupby("test_date").oos_r2.std(ddof=1).mean()),
                       "mean_r2": float(sel.oos_r2.mean())})
        sp.append({"symbol": s, "horizon_ms": hz, "kind": "nine seeds", "mean_sd_across_draws": np.nan,
                   "mean_r2": float(g[g.ensemble == "seeds 0-8"].oos_r2.mean())})
    pd.DataFrame(sp).to_csv(out / "seed_spread.csv", index=False, float_format="%.6g")

    # ---- hypotheses (100 ms, nine-seed CNN)
    nine = pr[pr.ensemble == "seeds 0-8"]
    pos_r, neg_r = counts(nine[nine.baseline == "ridge full"])
    worst = int(lo[(lo.baseline == "ridge full") & (lo.ensemble == "seeds 0-8") & (lo.horizon_ms == 100)]
                .ci_above_0.min())
    pos_g, neg_g = counts(nine[nine.baseline == "GBM full"])
    n = len(symbols)
    hyp = pd.DataFrame([
        {"hypothesis": "H55", "criterion": f"seeds 0-8, CNN - ridge full: CI > 0 on >= {N_RIDGE} of {n}",
         "ci_above_0": pos_r, "ci_below_0": neg_r, "of": n, "holds": pos_r >= N_RIDGE},
        {"hypothesis": "H56", "criterion": "the same with any one test day left out (worst of 8)",
         "ci_above_0": worst, "ci_below_0": np.nan, "of": n, "holds": worst >= N_RIDGE},
        {"hypothesis": "H57", "criterion": f"seeds 0-8, CNN - GBM full: CI > 0 on at most {N_GBM} of {n}",
         "ci_above_0": pos_g, "ci_below_0": neg_g, "of": n, "holds": pos_g <= N_GBM}])
    hyp.to_csv(out / "hypotheses.csv", index=False)
    print(hyp.to_string(), flush=True)

    # ---- figure: CNN - ridge full at 100 ms per symbol, for each named ensemble and single seed
    fig = pr[(pr.horizon_ms == 100) & (pr.baseline == "ridge full")].rename(columns={"ensemble": "label"})
    plots.plot_intervals(fig, [s for s in SYMBOLS if s in symbols], labels,
                         out / "fig1_cnn_minus_ridge_by_seeds_100ms.png", "CNN − ridge full R², 100 ms", note,
                         color=plots.SERIES[3], highlight={e: plots.SERIES[1] for e in ENSEMBLES}, ncol=3)
    return settings


def report_part_b(root: Path, out: Path) -> None:
    """Phase 11's CNN against its trees, with the Phase 12 nine-seed CNN (no new fit)."""
    rows, base = [], []
    for s in phase12.SYMBOLS:
        for d in phase12.TEST_DAYS:
            for h in phase12.WEIGHTINGS:
                _, f_pred, _ = phase12.job_files(root, s, d, h)
                key = {"symbol": s, "test_date": d.isoformat(), "training": phase12.tr(h)}
                rows += cnn_r2(np.load(f_pred), key, triples=False)
                f_r2, _ = phase12.phase11.job_files(root, s, d, h)
                g = pd.read_parquet(f_r2)
                g = g[g.model == "GBM full"][["symbol", "test_date", "horizon_ms", "oos_r2"]].copy()
                base.append(g.assign(training=phase12.tr(h)))
    r, base = pd.DataFrame(rows), pd.concat(base, ignore_index=True)
    labels = [*ENSEMBLES, *[f"seed {k}" for k in SEEDS]]
    pr = pd.concat([paired(r, base, ens, ["training", "symbol"]).assign(ensemble=ens) for ens in labels],
                   ignore_index=True)
    pr.to_csv(out / "phase11_cnn_minus_gbm.csv", index=False, float_format="%.6g")


def report(root: Path, out: Path, symbols: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    report_part_a(root, out, symbols)
    report_part_b(root, out)

    import jax
    import jaxlib
    import optax

    meta_out = {"version": __version__, "thread_env": THREAD_ENV, "fit_jobs_pinned_to_one_core": True,
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "jax": jax.__version__, "jaxlib": jaxlib.__version__, "optax": optax.__version__,
                "symbols": symbols, "test_days": [d.isoformat() for d in TEST_DAYS], "seeds": list(SEEDS),
                "ensembles": ENSEMBLES, "reference": f"data/processed/{ONE_CORE} (Phase 10)",
                "models": "Phase 8's CNN job (run_phase8 settings), networks only"}
    (out / "run_metadata.json").write_text(json.dumps(meta_out, indent=1))


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    days = TEST_DAYS if a.days is None else [dt.date.fromisoformat(d) for d in a.days]
    if a.stage == "check":
        phase9.pin_one_core()
        stage_check(root, out)
    if a.stage == "fit":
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

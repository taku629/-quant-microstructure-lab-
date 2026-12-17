#!/usr/bin/env python3
"""Phase 12 pipeline (see docs/phase12-plan.md): how much of the CNN's verdicts is the seed draw?

Phase 11's CNN (16 training days, day weights with a half-life of 4 days, and equal weights) is
refitted with nine seeds, 0 … 8, instead of three. Everything else is Phase 11's job: data,
training, validation and test rows, settings, one core per job. Seeds 0, 1 and 2 must reproduce
the published networks bit for bit. Each job stores every seed's test predictions on the
non-overlapping test samples, so that any ensemble of seeds can be evaluated afterwards:

* "seeds 0-2": the published ensemble;
* "seeds 3-5" and "seeds 6-8": two new, independent three-seed ensembles (replications);
* "seeds 0-8": the nine-seed ensemble;
* every one of the 84 three-seed ensembles (descriptive).

Stages:
  check   BTCUSDT 2023-11-23, H = 4, seeds 0-2 through the networks-only path against Phase 11's
          cached job (prediction digests, R², settings)
  fit     per symbol, test day and H in 4, 0 (equal weights): the CNN with seeds 0-8
  report  ensembles, paired comparisons, hypotheses, figures
  repro   refit one job and compare with the cache bit for bit

Every fit process runs on one CPU core (see run_phase9). Use --jobs for parallel jobs.

Usage:
    python scripts/run_phase12.py --stage check
    python scripts/run_phase12.py --stage fit --jobs 4 --mem-gb 13.5
    python scripts/run_phase12.py --stage report
    python scripts/run_phase12.py --stage repro
"""

from __future__ import annotations

import os

# One thread per process (as Phases 8-11), set before numpy, numba, scikit-learn or JAX load.
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "NUMBA_NUM_THREADS": "1",
              "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
os.environ.update(THREAD_ENV)

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import functools  # noqa: E402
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
phase11 = importlib.import_module("run_phase11")

SYMBOLS, BLOCK, TEST_DAYS, HORIZONS = phase9.SYMBOLS, phase9.BLOCK, phase9.TEST_DAYS, phase9.HORIZONS
TRAIN_DAYS = phase11.TRAIN_DAYS
EQUAL, PRIMARY = phase11.EQUAL, phase11.PRIMARY
WEIGHTINGS = (PRIMARY, EQUAL)  # fit order
SEEDS = tuple(range(9))
PUBLISHED = (0, 1, 2)
ENSEMBLES = {"seeds 0-2": (0, 1, 2), "seeds 3-5": (3, 4, 5), "seeds 6-8": (6, 7, 8), "seeds 0-8": SEEDS}
REPLICATIONS = ("seeds 3-5", "seeds 6-8")
CHECK_CASE = ("BTCUSDT", TEST_DAYS[0], PRIMARY)
REPRO_CASE = ("ADAUSDT", TEST_DAYS[4], EQUAL)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase12"))
    p.add_argument("--symbols", nargs="*", default=SYMBOLS)
    p.add_argument("--stage", choices=["check", "fit", "report", "repro"], default="fit")
    p.add_argument("--days", nargs="*", default=None, help="ISO test dates; default: all test days")
    p.add_argument("--half-lives", nargs="*", type=int, default=list(WEIGHTINGS),
                   help="H in days, 0 for equal weights (fit stage)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes, one job each, one core each")
    p.add_argument("--mem-gb", type=float, default=13.5, help="fit stage: memory budget for parallel jobs")
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def job_gb(job: tuple) -> float:
    """Planning estimate of a job's peak memory (GB), measured in the check stage."""
    return 3.9


def tr(h: int) -> str:
    return "equal" if h == EQUAL else f"H={h}"


# ----------------------------------------------------------------------------- stage: fit
def fit_job(root: Path, symbol: str, day: dt.date, h: int, seeds=SEEDS) -> tuple[list[dict], dict, dict]:
    """The CNN alone, with ``seeds``, trained as Phase 11's job (16 days, day weights of
    half-life ``h``; 0: equal weights through the weighted code path). Returns the R² rows, the
    metadata and the test labels and predictions (see run_phase8.fit_models ``keep_preds``)."""
    k = BLOCK.index(day)
    train = [functools.partial(phase9.load_grid, root, symbol, d) for d in BLOCK[k - TRAIN_DAYS:k]]
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("fit jobs must run on one core (pin_one_core)")
    preds: dict = {}
    t0 = time.perf_counter()
    rows, meta, _ = phase8.fit_models(symbol, day, train, phase9.load_grid(root, symbol, day), nets=("cnn",),
                                      wide=False, phase4_refit=False, signal=False, extra={"half_life_days": h},
                                      day_weights=phase11.day_weights(h), seeds=tuple(seeds), nets_only=True,
                                      keep_preds=preds)
    meta["seeds"] = list(seeds)
    meta["fit_seconds"] = time.perf_counter() - t0
    meta["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KiB on Linux
    meta["cpu_cores"] = len(os.sched_getaffinity(0))
    meta["xla_threads"] = phase9.xla_threads()
    return rows, meta, preds


def job_files(root: Path, symbol: str, day, h: int) -> tuple[Path, Path, Path]:
    cache = root / "processed" / "phase12" / symbol
    return (cache / f"r2_{day}_h{h}.parquet", cache / f"preds_{day}_h{h}.npz", cache / f"fit_{day}_h{h}.json")


def stage_fit(root: Path, symbols: list[str], days: list, half_lives: list[int], rebuild: bool) -> None:
    for symbol in symbols:
        for day in days:
            for h in half_lives:
                f_r2, f_pred, f_meta = job_files(root, symbol, day, h)
                if all(f.exists() for f in (f_r2, f_pred, f_meta)) and not rebuild:
                    continue
                print(f"[{symbol} {day} H={h}] fitting", flush=True)
                rows, meta, preds = fit_job(root, symbol, day, h)
                f_r2.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_parquet(f_r2, index=False)
                np.savez(f_pred, **preds)
                f_meta.write_text(json.dumps(meta, indent=1))  # written last: marks a complete job
                gc.collect()


# ----------------------------------------------------------------------------- stages: check, repro
def published(root: Path, symbol: str, day, h: int) -> tuple[pd.DataFrame, dict]:
    """The published job with seeds 0-2: Phase 11's H = 4 job, or Phase 9's n = 16 job for equal
    weights (bit-identical to the weighted path with equal weights, Phase 11's check)."""
    f_r2, f_meta = (phase11.job_files(root, symbol, day, h) if h != EQUAL
                    else phase9.job_files(root, symbol, day, TRAIN_DAYS))
    return pd.read_parquet(f_r2), json.loads(f_meta.read_text())


def compare_published(key: dict, meta: dict, rows: list[dict], old_r2: pd.DataFrame, old_meta: dict,
                      seeds=PUBLISHED) -> list[dict]:
    """Seeds 0-2 of a Phase 12 job against the published job: digests, R², epochs."""
    res = []
    for s in seeds:
        name = f"CNN seed {s}"
        res.append(key | {"item": f"predictions {name}",
                          "identical": meta["pred_sha256"][name] == old_meta["pred_sha256"][name]})
        for what in ("best epoch", "epochs run"):
            res.append(key | {"item": f"{name} {what}",
                              "identical": meta["settings"][f"{name} {what}"] == old_meta["settings"][f"{name} {what}"]})
        new = pd.DataFrame(rows)
        a = new[new.model == name].sort_values("horizon_ms").oos_r2.to_numpy()
        b = old_r2[old_r2.model == name].sort_values("horizon_ms").oos_r2.to_numpy()
        res.append(key | {"item": f"R² {name}", "identical": len(a) == len(b) and bool((a == b).all())})
    return res


def stage_check(root: Path, out: Path) -> None:
    symbol, day, h = CHECK_CASE
    print(f"[check] {symbol} {day} H={h}, seeds 0-2, networks only", flush=True)
    rows, meta, preds = fit_job(root, symbol, day, h, seeds=PUBLISHED)
    old_r2, old_meta = published(root, symbol, day, h)
    res = compare_published({"symbol": symbol, "test_date": day.isoformat(), "half_life_days": h}, meta, rows,
                            old_r2, old_meta)
    ens = np.mean([preds[f"CNN seed {s} 100ms"] for s in PUBLISHED], axis=0)
    r2 = analysis.oos_r2(preds["y 100ms"], ens)
    pub = old_r2[(old_r2.model == "CNN") & (old_r2.horizon_ms == 100)].oos_r2.iloc[0]
    res.append({"symbol": symbol, "test_date": day.isoformat(), "half_life_days": h,
                "item": "R² CNN ensemble 100ms from stored predictions", "identical": bool(r2 == pub)})
    res = pd.DataFrame(res)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "path_check.csv", index=False)
    pd.DataFrame([{"fit_seconds": meta["fit_seconds"], "max_rss_gb": meta["max_rss_gb"], "seeds": 3,
                   "cpu_cores": meta["cpu_cores"], "xla_threads": meta["xla_threads"]}]).to_csv(
        out / "path_check_cost.csv", index=False, float_format="%.4g")
    print(res.to_string(), flush=True)
    print(f"fit {meta['fit_seconds']:.0f} s, {meta['max_rss_gb']:.2f} GB", flush=True)


def stage_repro(root: Path, out: Path) -> None:
    symbol, day, h = REPRO_CASE
    f_r2, f_pred, f_meta = job_files(root, symbol, day, h)
    print(f"[repro] {symbol} {day} H={h}", flush=True)
    rows, meta, preds = fit_job(root, symbol, day, h)
    old_meta, old_r2 = json.loads(f_meta.read_text()), pd.read_parquet(f_r2)
    key = {"symbol": symbol, "test_date": day.isoformat(), "half_life_days": h}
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
def ensemble_r2(root: Path, symbols: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    """R² of every seed, every three-seed ensemble and the named ensembles, per symbol, test day,
    weighting and horizon, from the stored test predictions."""
    rows, metas = [], []
    triples = list(itertools.combinations(SEEDS, 3))
    for s in symbols:
        for d in TEST_DAYS:
            for h in WEIGHTINGS:
                _, f_pred, f_meta = job_files(root, s, d, h)
                metas.append(json.loads(f_meta.read_text()))
                z = np.load(f_pred)
                key = {"symbol": s, "test_date": d.isoformat(), "training": tr(h)}
                for hz in HORIZONS:
                    y = z[f"y {hz}ms"]
                    p = {k: z[f"CNN seed {k} {hz}ms"] for k in SEEDS}
                    for k in SEEDS:
                        rows.append(key | {"horizon_ms": hz, "ensemble": f"seed {k}", "kind": "single seed",
                                           "oos_r2": analysis.oos_r2(y, p[k])})
                    for t in triples:
                        rows.append(key | {"horizon_ms": hz, "ensemble": "seeds " + ",".join(map(str, t)),
                                           "kind": "three seeds",
                                           "oos_r2": analysis.oos_r2(y, np.mean([p[k] for k in t], axis=0))})
                    for name, t in ENSEMBLES.items():
                        rows.append(key | {"horizon_ms": hz, "ensemble": name, "kind": "named",
                                           "oos_r2": analysis.oos_r2(y, np.mean([p[k] for k in t], axis=0))})
    return pd.DataFrame(rows), metas


def paired_h4(r: pd.DataFrame, ens: str, drop_day: str | None = None) -> pd.DataFrame:
    """CNN (ensemble ``ens``) with H = 4 minus equal weights, paired within symbol, test day and
    horizon; mean ± 1.96 s.e. over the test days (one left out if ``drop_day``)."""
    x = r[r.ensemble == ens]
    if drop_day is not None:
        x = x[x.test_date != drop_day]
    piv = x.pivot_table(index=["symbol", "test_date", "horizon_ms"], columns="training", values="oos_r2")
    d = (piv[tr(PRIMARY)] - piv[tr(EQUAL)]).rename("diff").reset_index()
    return phase8.summarise(d, ["symbol", "horizon_ms"], "diff")


def counts(s: pd.DataFrame, h: int = 100) -> tuple[int, int]:
    s = s[s.horizon_ms == h]
    return int((s.lo > 0).sum()), int((s.hi < 0).sum())


def report(root: Path, out: Path, symbols: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    note = (f"Data: data.binance.vision USD-M futures, {len(symbols)} symbols, test days "
            f"{TEST_DAYS[0]} … {TEST_DAYS[-1]}; CNN, 16 training days, 9 seeds.")
    r, metas = ensemble_r2(root, symbols)
    settings = pd.DataFrame([{"symbol": m["symbol"], "test_date": m["test_date"],
                              "half_life_days": m["half_life_days"], "fit_seconds": m["fit_seconds"],
                              "max_rss_gb": m["max_rss_gb"], "cpu_cores": m["cpu_cores"],
                              "xla_threads": m["xla_threads"]} | m["settings"] for m in metas])
    if not ((settings.cpu_cores == 1) & (settings.xla_threads == 1)).all():
        raise RuntimeError("a fit job ran on more than one core or XLA thread")
    settings.to_csv(out / "chosen_settings.csv", index=False, float_format="%.6g")

    # ---- seeds 0-2 against the published jobs, bit for bit
    chk = []
    for m in metas:
        d = dt.date.fromisoformat(m["test_date"])
        old_r2, old_meta = published(root, m["symbol"], d, m["half_life_days"])
        f_r2, _, _ = job_files(root, m["symbol"], d, m["half_life_days"])
        key = {"symbol": m["symbol"], "test_date": m["test_date"], "half_life_days": m["half_life_days"]}
        chk += compare_published(key, m, pd.read_parquet(f_r2).to_dict("records"), old_r2, old_meta)
        mine = r[(r.symbol == m["symbol"]) & (r.test_date == m["test_date"]) & (r.ensemble == "seeds 0-2")
                 & (r.training == tr(m["half_life_days"]))].sort_values("horizon_ms").oos_r2.to_numpy()
        pub = old_r2[old_r2.model == "CNN"].sort_values("horizon_ms").oos_r2.to_numpy()
        chk.append(key | {"item": "R² CNN ensemble (seeds 0-2) from stored predictions",
                          "identical": bool((mine == pub).all())})
    chk = pd.DataFrame(chk)
    chk.to_csv(out / "published_check.csv", index=False)
    if not chk.identical.all():
        raise RuntimeError("seeds 0-2 do not reproduce the published networks")

    r.to_csv(out / "r2_daily.csv", index=False, float_format="%.6g")
    named = r[r.kind != "three seeds"]
    phase8.summarise(named, ["ensemble", "symbol", "horizon_ms", "training"], "oos_r2").to_csv(
        out / "r2_by_ensemble.csv", index=False, float_format="%.6g")

    # ---- paired H = 4 - equal per named ensemble and single seed
    pr = []
    for ens in [*ENSEMBLES, *[f"seed {k}" for k in SEEDS]]:
        pr.append(paired_h4(r, ens).assign(ensemble=ens))
    pr = pd.concat(pr, ignore_index=True)
    pr.to_csv(out / "paired.csv", index=False, float_format="%.6g")

    # ---- leave one test day out
    lo = []
    for ens in ENSEMBLES:
        for d in TEST_DAYS:
            for hz in HORIZONS:
                pos, neg = counts(paired_h4(r, ens, d.isoformat()), hz)
                lo.append({"ensemble": ens, "left_out": d.isoformat(), "horizon_ms": hz, "ci_above_0": pos,
                           "ci_below_0": neg})
    lo = pd.DataFrame(lo)
    lo.to_csv(out / "leave_one_day_out.csv", index=False)

    # ---- all 84 three-seed ensembles: the count of contracts with CI > 0
    tri = []
    for ens in sorted(r[r.kind == "three seeds"].ensemble.unique()):
        s = paired_h4(r, ens)
        for hz in HORIZONS:
            pos, neg = counts(s, hz)
            tri.append({"ensemble": ens, "horizon_ms": hz, "ci_above_0": pos, "ci_below_0": neg,
                        "published": ens == "seeds 0,1,2",
                        "disjoint_from_published": not set(map(int, ens[6:].split(","))) & set(PUBLISHED)})
    tri = pd.DataFrame(tri)
    tri.to_csv(out / "three_seed_ensembles.csv", index=False)
    dist = tri.groupby(["horizon_ms", "ci_above_0"]).size().unstack(fill_value=0)
    dist.to_csv(out / "three_seed_count_distribution.csv")

    # ---- exploratory (added after the results above were seen): which contracts carry the counts
    # over the 84 three-seed ensembles, and each ensemble's worst leave-one-day-out count at 100 ms
    exp = []
    for ens in sorted(r[r.kind == "three seeds"].ensemble.unique()):
        s = paired_h4(r, ens)
        worst = min(counts(paired_h4(r, ens, d.isoformat()))[0] for d in TEST_DAYS)
        for row in s.itertuples():
            exp.append({"ensemble": ens, "symbol": row.symbol, "horizon_ms": row.horizon_ms,
                        "ci_above_0": bool(row.lo > 0), "ci_below_0": bool(row.hi < 0),
                        "worst_leave_one_day_out_100ms": worst})
    exp = pd.DataFrame(exp)
    by_sym = exp.groupby(["horizon_ms", "symbol"])[["ci_above_0", "ci_below_0"]].sum().reset_index()
    lodo = (exp.drop_duplicates("ensemble").groupby("worst_leave_one_day_out_100ms").size()
            .rename("ensembles").reset_index())
    by_sym.to_csv(out / "three_seed_by_symbol_exploratory.csv", index=False)
    lodo.to_csv(out / "three_seed_leave_one_day_out_exploratory.csv", index=False)

    # ---- seed spread: single seeds, three-seed and nine-seed ensembles
    sp = []
    for (s, hz, t), g in r.groupby(["symbol", "horizon_ms", "training"]):
        for kind, sel in (("single seed", g.kind == "single seed"), ("three seeds", g.kind == "three seeds")):
            per_day = g[sel].groupby("test_date").oos_r2
            sp.append({"symbol": s, "horizon_ms": hz, "training": t, "kind": kind,
                       "mean_sd_across_draws": float(per_day.std(ddof=1).mean()),
                       "mean_r2": float(g[sel].oos_r2.mean())})
        sp.append({"symbol": s, "horizon_ms": hz, "training": t, "kind": "nine seeds", "mean_sd_across_draws": np.nan,
                   "mean_r2": float(g[g.ensemble == "seeds 0-8"].oos_r2.mean())})
    pd.DataFrame(sp).to_csv(out / "seed_spread.csv", index=False, float_format="%.6g")

    # ---- hypotheses (100 ms, H = 4 against equal weights)
    hyp = []
    for ens in REPLICATIONS:
        pos, neg = counts(pr[pr.ensemble == ens])
        hyp.append({"hypothesis": "H53", "criterion": f"{ens}: CI > 0 on >= 3 of 4", "ensemble": ens,
                    "ci_above_0": pos, "ci_below_0": neg, "of": len(symbols), "holds": pos >= 3})
    pos, neg = counts(pr[pr.ensemble == "seeds 0-8"])
    worst = int(lo[(lo.ensemble == "seeds 0-8") & (lo.horizon_ms == 100)].ci_above_0.min())
    hyp.append({"hypothesis": "H54", "criterion": "seeds 0-8: CI > 0 on >= 3 of 4", "ensemble": "seeds 0-8",
                "ci_above_0": pos, "ci_below_0": neg, "of": len(symbols), "holds": pos >= 3})
    hyp.append({"hypothesis": "H54", "criterion": "seeds 0-8: CI > 0 on >= 3 of 4 with any one test day left out",
                "ensemble": "seeds 0-8", "ci_above_0": worst, "ci_below_0": np.nan, "of": len(symbols),
                "holds": worst >= 3})
    hyp = pd.DataFrame(hyp)
    verdict = pd.DataFrame([
        {"hypothesis": "H53", "supported": bool(hyp[hyp.hypothesis == "H53"].holds.all())},
        {"hypothesis": "H54", "supported": bool(hyp[hyp.hypothesis == "H54"].holds.all())}])
    hyp.to_csv(out / "hypotheses.csv", index=False)
    verdict.to_csv(out / "verdicts.csv", index=False)
    print(hyp.to_string(), flush=True)
    print(verdict.to_string(), flush=True)

    # ---- figure: H = 4 - equal at 100 ms per symbol, for each named ensemble and single seed
    fig = pr[pr.horizon_ms == 100].rename(columns={"ensemble": "label"})
    labels = [*ENSEMBLES, *[f"seed {k}" for k in SEEDS]]
    plots.plot_intervals(fig, [s for s in SYMBOLS if s in symbols], labels,
                         out / "fig1_h4_minus_equal_by_seeds_100ms.png", "CNN R², H = 4 minus equal, 100 ms", note,
                         color=plots.SERIES[3], highlight={e: plots.SERIES[1] for e in ENSEMBLES})

    import jax
    import jaxlib
    import optax

    meta_out = {"version": __version__, "thread_env": THREAD_ENV, "fit_jobs_pinned_to_one_core": True,
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "jax": jax.__version__, "jaxlib": jaxlib.__version__, "optax": optax.__version__,
                "symbols": symbols, "test_days": [d.isoformat() for d in TEST_DAYS], "train_days": TRAIN_DAYS,
                "weightings": [tr(h) for h in WEIGHTINGS], "seeds": list(SEEDS), "ensembles": ENSEMBLES,
                "models": "Phase 11's CNN job (run_phase8 settings), networks only"}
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
            jobs = [(s, d, h) for h in a.half_lives for d in days for s in a.symbols]
            jobs = [j for j in jobs if a.rebuild or not all(f.exists() for f in job_files(root, *j))]
            phase9.run_parallel("fit", a, jobs, script=__file__, flag="--half-lives", label="H", gb=job_gb)
        else:
            phase9.pin_one_core()
            stage_fit(root, a.symbols, days, a.half_lives, a.rebuild)
    if a.stage == "report":
        report(root, out, a.symbols)
    if a.stage == "repro":
        phase9.pin_one_core()
        stage_repro(root, out)


if __name__ == "__main__":
    main()

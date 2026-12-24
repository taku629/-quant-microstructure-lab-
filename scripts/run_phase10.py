#!/usr/bin/env python3
"""Phase 10 pipeline (see docs/phase10-plan.md): is older training data worse data?

Part A. Ridge, gradient-boosted trees and the Phase 8 CNN trained on a fixed amount of data,
four consecutive days, of different ages: the block ends g = 0, 4, 8 or 12 days before the day
before the test day. Validation (the last 20% of the day before the test day) and test rows
are the same for every g. g = 0 is Phase 9's n = 4 job, read from the Phase 9 cache. Same
panel as Phase 9 (four Binance USD-M perpetuals, 2023-11-07 … 2023-11-30, the last 8 days are
test days), same models and settings.

Part B. Phase 8 refitted with every process on one core (scripts/run_phase8.py --one-core),
compared here with the published Phase 8 run, in which XLA used 4 threads.

Stages:
  check   the aged-block code path, with the validation day equal to the last training day,
          reproduces Phase 9's n = 4 job bit for bit (BTCUSDT 2023-11-23)
  fit     per symbol, test day and g in 4, 8, 12 (Phase 9 code and settings, one core per job)
  report  paired comparisons, hypotheses, figures; Part B comparison if its run exists
  repro   refit two jobs and compare with the cache bit for bit

Every fit process runs on one CPU core (see run_phase9). Use --jobs for parallel jobs.

Usage:
    python scripts/run_phase9.py --stage fit --windows 4 --jobs 4       # g = 0, if not cached
    python scripts/run_phase10.py --stage check
    python scripts/run_phase10.py --stage fit --jobs 4
    python scripts/run_phase8.py --one-core --stage fit --jobs 4        # Part B
    python scripts/run_phase8.py --one-core --stage econ
    python scripts/run_phase8.py --one-core --stage report
    python scripts/run_phase10.py --stage report
    python scripts/run_phase10.py --stage repro
"""

from __future__ import annotations

import os

# One thread per process (as Phases 8 and 9), set before numpy, numba, scikit-learn or JAX load.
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

from qml import __version__, data, plots  # noqa: E402

phase8 = importlib.import_module("run_phase8")
phase9 = importlib.import_module("run_phase9")

SYMBOLS, BLOCK, TEST_DAYS, HORIZONS = phase9.SYMBOLS, phase9.BLOCK, phase9.TEST_DAYS, phase9.HORIZONS
MODELS = phase9.MODELS
BLOCK_DAYS = 4                 # training days per block, as Phase 9's n = 4
AGES = (0, 4, 8, 12)           # g: days between the block's last day and the day before the test day
FIT_AGES = (4, 8, 12)          # g = 0 is Phase 9's n = 4 job
REPRO_CASES = [("BTCUSDT", TEST_DAYS[0], 12), ("ADAUSDT", TEST_DAYS[-1], 4)]
CHECK_CASE = ("BTCUSDT", TEST_DAYS[0])
PHASE8_ONE_CORE_OUT = ROOT / "reports" / "phase10" / "phase8_one_core"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase10"))
    p.add_argument("--symbols", nargs="*", default=SYMBOLS)
    p.add_argument("--stage", choices=["check", "fit", "report", "repro"], default="fit")
    p.add_argument("--days", nargs="*", default=None, help="ISO test dates; default: all test days")
    p.add_argument("--ages", nargs="*", type=int, default=list(FIT_AGES), help="block ages g (fit stage)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes, one job each, one core each")
    p.add_argument("--mem-gb", type=float, default=13.5, help="fit stage: memory budget for parallel jobs")
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def job_gb(job: tuple) -> float:
    """Planning estimate of a job's peak memory (GB): four training days plus the validation day."""
    return 2.6


# ----------------------------------------------------------------------------- stage: fit
def block_days(day: dt.date, g: int) -> list[dt.date]:
    """The four training days of block age g for test day ``day``."""
    k = BLOCK.index(day)
    lo = k - g - BLOCK_DAYS
    if lo < 0:
        raise ValueError(f"{day}: block age {g} starts before the data")
    return BLOCK[lo:k - g]


def fit_job(root: Path, symbol: str, day: dt.date, g: int, val_copy: bool = False) -> tuple[list[dict], dict]:
    """All models for one test day, trained on the block of age g. The validation slice is the
    last 20% of the day before the test day; for g > 0 that day is passed as ``val_day``.
    ``val_copy``: pass it for g = 0 as well (the code-path check)."""
    k = BLOCK.index(day)
    train = [functools.partial(phase9.load_grid, root, symbol, d) for d in block_days(day, g)]
    val = phase9.load_grid(root, symbol, BLOCK[k - 1]) if (g > 0 or val_copy) else None
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("fit jobs must run on one core (pin_one_core)")
    t0 = time.perf_counter()
    rows, meta, _ = phase8.fit_models(symbol, day, train, phase9.load_grid(root, symbol, day), nets=("cnn",),
                                      wide=False, phase4_refit=False, signal=False, extra={"age_days": g},
                                      val_day=val)
    meta["fit_seconds"] = time.perf_counter() - t0
    meta["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KiB on Linux
    meta["cpu_cores"] = len(os.sched_getaffinity(0))
    meta["xla_threads"] = phase9.xla_threads()
    return rows, meta


def job_files(root: Path, symbol: str, day, g: int) -> tuple[Path, Path]:
    if g == 0:
        return phase9.job_files(root, symbol, day, BLOCK_DAYS)
    cache = root / "processed" / "phase10" / symbol
    return cache / f"r2_{day}_g{g}.parquet", cache / f"fit_{day}_g{g}.json"


def stage_fit(root: Path, symbols: list[str], days: list, ages: list[int], rebuild: bool) -> None:
    for symbol in symbols:
        for day in days:
            for g in ages:
                if g == 0:
                    raise ValueError("g = 0 is Phase 9's n = 4 job: run_phase9.py --stage fit --windows 4")
                f_r2, f_meta = job_files(root, symbol, day, g)
                if f_r2.exists() and f_meta.exists() and not rebuild:
                    continue
                print(f"[{symbol} {day} g={g}] fitting", flush=True)
                rows, meta = fit_job(root, symbol, day, g)
                data.write_parquet(pd.DataFrame(rows), f_r2)
                f_meta.write_text(json.dumps(meta, indent=1))  # written last: marks a complete job
                gc.collect()


# ----------------------------------------------------------------------------- stages: check, repro
def compare(key: dict, meta: dict, rows: list[dict], old_meta: dict, old_r2: pd.DataFrame) -> list[dict]:
    new_r2 = pd.DataFrame(rows)
    res = [key | {"item": f"predictions {item}", "identical": meta["pred_sha256"].get(item) == v}
           for item, v in old_meta["pred_sha256"].items()]
    res.append(key | {"item": "all R² values", "identical": len(new_r2) == len(old_r2)
                      and bool((new_r2["oos_r2"].to_numpy() == old_r2["oos_r2"].to_numpy()).all())})
    res.append(key | {"item": "chosen settings", "identical": meta["settings"] == old_meta["settings"]})
    return res


def stage_check(root: Path, out: Path) -> None:
    """The val_day code path with g = 0 (validation day = a separately loaded copy of the last
    training day) against Phase 9's cached n = 4 job."""
    symbol, day = CHECK_CASE
    f_r2, f_meta = job_files(root, symbol, day, 0)
    print(f"[check] {symbol} {day} g=0 through the val_day path", flush=True)
    rows, meta = fit_job(root, symbol, day, 0, val_copy=True)
    res = pd.DataFrame(compare({"symbol": symbol, "test_date": day.isoformat(), "age_days": 0}, meta, rows,
                               json.loads(f_meta.read_text()), pd.read_parquet(f_r2)))
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "path_check.csv", index=False)
    print(res.to_string(), flush=True)


def stage_repro(root: Path, out: Path) -> None:
    res = []
    for symbol, day, g in REPRO_CASES:
        f_r2, f_meta = job_files(root, symbol, day, g)
        print(f"[repro] {symbol} {day} g={g}", flush=True)
        rows, meta = fit_job(root, symbol, day, g)
        res += compare({"symbol": symbol, "test_date": day.isoformat(), "age_days": g}, meta, rows,
                       json.loads(f_meta.read_text()), pd.read_parquet(f_r2))
        gc.collect()
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(res)
    res.to_csv(out / "reproducibility.csv", index=False)
    print(res.to_string(), flush=True)


# ----------------------------------------------------------------------------- stage: report
def paired(r2: pd.DataFrame, a: tuple[str, int], b: tuple[str, int], label: str) -> pd.DataFrame:
    """(model, g) a minus b, paired within symbol, test day and horizon; mean ± 1.96 s.e."""
    k = ["symbol", "test_date", "horizon_ms"]
    sa = r2[(r2.model == a[0]) & (r2.age_days == a[1])][k + ["oos_r2"]]
    sb = r2[(r2.model == b[0]) & (r2.age_days == b[1])][k + ["oos_r2"]]
    m = sa.merge(sb, on=k, suffixes=("_a", "_b"), validate="one_to_one")
    m["diff"] = m["oos_r2_a"] - m["oos_r2_b"]
    out = phase8.summarise(m, ["symbol", "horizon_ms"], "diff")
    out.insert(0, "comparison", label)
    return out


def gap_change(r2: pd.DataFrame, g_hi: int, g_lo: int) -> pd.DataFrame:
    """[CNN(g_hi) - GBM(g_hi)] - [CNN(g_lo) - GBM(g_lo)], paired within symbol, test day, horizon."""
    k = ["symbol", "test_date", "horizon_ms"]
    piv = r2[r2.model.isin(["CNN", "GBM full"])].pivot_table(index=k, columns=["model", "age_days"],
                                                              values="oos_r2")
    d = (piv[("CNN", g_hi)] - piv[("GBM full", g_hi)]) - (piv[("CNN", g_lo)] - piv[("GBM full", g_lo)])
    out = phase8.summarise(d.rename("diff").reset_index(), ["symbol", "horizon_ms"], "diff")
    out.insert(0, "comparison", f"[CNN - GBM full] g={g_hi} minus g={g_lo}")
    return out


def report_part_a(root: Path, out: Path, symbols: list[str]) -> None:
    note = (f"Data: data.binance.vision USD-M futures, {len(symbols)} symbols, test days "
            f"{TEST_DAYS[0]} … {TEST_DAYS[-1]}; four training days ending g days before the day before the "
            "test day.")
    jobs = [(s, d, g) for s in symbols for d in TEST_DAYS for g in AGES]
    parts, metas = [], []
    for s, d, g in jobs:
        f_r2, f_meta = job_files(root, s, d, g)
        r = pd.read_parquet(f_r2)
        if g == 0:  # Phase 9's n = 4 job
            r = r.drop(columns="train_days").assign(age_days=0)
        parts.append(r)
        metas.append(json.loads(f_meta.read_text()) | {"age_days": g})
    r2 = pd.concat(parts, ignore_index=True)
    r2.to_csv(out / "r2_daily.csv", index=False, float_format="%.6g")

    curve = phase8.summarise(r2[r2.model.isin(MODELS)], ["model", "symbol", "horizon_ms", "age_days"], "oos_r2")
    curve.to_csv(out / "r2_by_age.csv", index=False, float_format="%.6g")
    pr = [paired(r2, (m, g), (m, 0), f"{m} g={g} - g=0") for m in MODELS for g in FIT_AGES]
    pr += [paired(r2, (m, 12), (m, 4), f"{m} g=12 - g=4") for m in MODELS]
    pr += [paired(r2, ("CNN", g), ("GBM full", g), f"CNN - GBM full, g={g}") for g in AGES]
    pr += [paired(r2, ("GBM full", g), ("ridge full", g), f"GBM full - ridge full, g={g}") for g in AGES]
    pr += [gap_change(r2, g, 0) for g in FIT_AGES]
    pr = pd.concat(pr, ignore_index=True)
    pr.to_csv(out / "paired.csv", index=False, float_format="%.6g")

    settings = pd.DataFrame([{"symbol": m["symbol"], "test_date": m["test_date"], "age_days": m["age_days"],
                              "fit_seconds": m["fit_seconds"], "max_rss_gb": m["max_rss_gb"],
                              "cpu_cores": m["cpu_cores"], "xla_threads": m["xla_threads"]} | m["settings"]
                             for m in metas])
    if not ((settings.cpu_cores == 1) & (settings.xla_threads == 1)).all():
        raise RuntimeError("a fit job ran on more than one core or XLA thread")
    settings.to_csv(out / "chosen_settings.csv", index=False, float_format="%.6g")
    seeds = r2[r2.model.str.startswith("CNN seed ")]
    k = ["symbol", "test_date", "horizon_ms", "age_days"]
    sp = seeds.groupby(k).oos_r2.agg(["min", "max", "mean"]).reset_index()
    sp = sp.merge(r2[r2.model == "CNN"][k + ["oos_r2"]], on=k)
    sp["range"] = sp["max"] - sp["min"]
    sp["ensemble_minus_seed_mean"] = sp["oos_r2"] - sp["mean"]
    pd.concat([phase8.summarise(sp, ["symbol", "horizon_ms", "age_days"], v)
               for v in ("range", "ensemble_minus_seed_mean")]).to_csv(out / "seeds.csv", index=False,
                                                                       float_format="%.6g")

    # ---- hypotheses (100 ms)
    def at(comp, h=100):
        return pr[(pr.comparison == comp) & (pr.horizon_ms == h)]

    hyp = []

    def add(name, crit, d, count, cond):
        n_pos, n_neg = int((d.lo > 0).sum()), int((d.hi < 0).sum())
        hyp.append({"hypothesis": name, "criterion": crit, "ci_above_0": n_pos, "ci_below_0": n_neg, "of": len(d),
                    "supported": bool(cond(n_neg if count == "neg" else n_pos))})

    add("H46", "GBM full g=12 - g=0, 100 ms: CI < 0 on >= 3 of 4", at("GBM full g=12 - g=0"), "neg",
        lambda c: c >= 3)
    add("H47", "CNN g=12 - g=0, 100 ms: CI < 0 on >= 3 of 4", at("CNN g=12 - g=0"), "neg", lambda c: c >= 3)
    add("H48", "ridge full g=12 - g=0, 100 ms: CI < 0 on at most 1 of 4", at("ridge full g=12 - g=0"), "neg",
        lambda c: c <= 1)
    hyp = pd.DataFrame(hyp)
    assert (hyp["of"] == len(symbols)).all()
    hyp.to_csv(out / "hypotheses.csv", index=False)
    print(hyp.to_string(), flush=True)

    # ---- figures: R² by the age of the block's newest day (days before the test day, g + 1)
    col = {"ridge window": plots.SERIES[0], "GBM full": plots.SERIES[1], "CNN": plots.SERIES[3],
           "ridge full": plots.SERIES[5]}
    order = [s for s in SYMBOLS if s in symbols]
    lv = ["ridge full", "GBM full", "CNN"]
    for h, name in ((100, "fig1_r2_by_age_100ms.png"), (5000, "fig2_r2_by_age_5s.png")):
        c = curve[(curve.horizon_ms == h) & curve.model.isin(lv)].copy()
        c["latency_ms"] = c["age_days"] + 1
        plots.plot_latency_lines(c.rename(columns={"model": "group"}), order, [(m, m) for m in lv], out / name,
                                 f"OOS R², {h} ms", note, zero_line=False,
                                 xlabel="newest training day: days before the test day, log",
                                 colors=[col[m] for m in lv], ncol=2, dodge=0.025)


def report_part_b(root: Path, out: Path) -> None:
    """Phase 8 with every fit on one core (cache phase8_one_core) against the published run."""
    p8, p1 = ROOT / "reports" / "phase8", PHASE8_ONE_CORE_OUT
    h8, h1 = pd.read_csv(p8 / "hypotheses.csv"), pd.read_csv(p1 / "hypotheses.csv")
    v = h8.merge(h1, on=["hypothesis", "criterion", "of"], suffixes=("_4_threads", "_1_core"), validate="one_to_one")
    v["same_verdict"] = v["supported_4_threads"] == v["supported_1_core"]
    v.to_csv(out / "phase8_verdicts.csv", index=False)
    print(v.to_string(), flush=True)
    a, b = pd.read_csv(p8 / "paired_r2.csv"), pd.read_csv(p1 / "paired_r2.csv")
    k = ["comparison", "symbol", "horizon_ms", "value"]
    m = a.merge(b, on=k, suffixes=("_4_threads", "_1_core"), validate="one_to_one")
    m.to_csv(out / "phase8_paired_r2_both.csv", index=False, float_format="%.6g")
    a, b = pd.read_csv(p8 / "econ_summary.csv"), pd.read_csv(p1 / "econ_summary.csv")
    k = ["comparison", "symbol", "queue_model", "value"]
    a.merge(b, on=k, suffixes=("_4_threads", "_1_core"), validate="one_to_one").to_csv(
        out / "phase8_econ_summary_both.csv", index=False, float_format="%.6g")
    # prediction digests, symbol-day by symbol-day; every one-core job ran on one core and one XLA thread
    rows = []
    for s in phase8.SYMBOLS:
        for d in phase8.TEST_DAYS:
            m4 = json.loads((root / "processed" / "phase8" / s / f"fit_{d}.json").read_text())
            m1 = json.loads((root / "processed" / "phase8_one_core" / s / f"fit_{d}.json").read_text())
            if m1.get("cpu_cores") != 1 or m1.get("xla_threads") != 1:
                raise RuntimeError(f"{s} {d}: the one-core run did not run on one core and one XLA thread")
            for item, h in m4["pred_sha256"].items():
                rows.append({"symbol": s, "test_date": d.isoformat(), "item": item,
                             "identical": m1["pred_sha256"].get(item) == h})
            rows.append({"symbol": s, "test_date": d.isoformat(), "item": "settings",
                         "identical": m1["settings"] == m4["settings"]})
    dg = pd.DataFrame(rows)
    dg["model"] = dg["item"].str.replace(r" (\d+ms|seed \d)$", "", regex=True)
    dg.groupby("model").identical.agg(["sum", "count"]).rename(columns={"sum": "identical", "count": "of"}).to_csv(
        out / "phase8_digests.csv")
    print(dg.groupby("model").identical.agg(["sum", "count"]).to_string(), flush=True)


def report(root: Path, out: Path, symbols: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    report_part_a(root, out, symbols)
    if (PHASE8_ONE_CORE_OUT / "hypotheses.csv").exists():
        report_part_b(root, out)
    else:
        print("[report] Part B skipped: run run_phase8.py --one-core first", flush=True)

    import jax
    import jaxlib
    import optax
    import sklearn

    meta_out = {"version": __version__, "thread_env": THREAD_ENV, "fit_jobs_pinned_to_one_core": True,
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__, "jax": jax.__version__, "jaxlib": jaxlib.__version__,
                "optax": optax.__version__, "symbols": symbols, "block": [d.isoformat() for d in BLOCK],
                "test_days": [d.isoformat() for d in TEST_DAYS], "block_days": BLOCK_DAYS, "ages": AGES,
                "models": "as Phase 9 (run_phase9.MODELS, run_phase8 settings)"}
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
            jobs = [(s, d, g) for g in sorted(a.ages, reverse=True) for d in days for s in a.symbols]
            jobs = [j for j in jobs if a.rebuild or not all(f.exists() for f in job_files(root, *j))]
            phase9.run_parallel("fit", a, jobs, script=__file__, flag="--ages", label="g", gb=job_gb)
        else:
            phase9.pin_one_core()
            stage_fit(root, a.symbols, days, a.ages, a.rebuild)
    if a.stage == "report":
        report(root, out, a.symbols)
    if a.stage == "repro":
        phase9.pin_one_core()
        stage_repro(root, out)


if __name__ == "__main__":
    main()

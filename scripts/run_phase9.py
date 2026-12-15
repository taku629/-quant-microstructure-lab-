#!/usr/bin/env python3
"""Phase 9 pipeline (see docs/phase9-plan.md): how much training history do the
forecasters need? Ridge, gradient-boosted trees and the Phase 8 CNN trained on
1, 2, 4, 8 and 16 days before each test day.

Panel: four Binance USD-M perpetuals spanning the relative tick sizes of the
Phase 4 panel, 24 consecutive days 2023-11-07 … 2023-11-30 (the last 8 are test
days). Downloaded from data.binance.vision (no API key), checksum-verified.

Stages:
  data    download and build the 100 ms grid per symbol-day (Phase 4 code)
  fit     per symbol, test day and training length n: ridge full, ridge window, GBM full and
          the CNN (seeds 0, 1, 2), Phase 8's code and settings (run_phase8.fit_models)
  report  learning curves, paired comparisons, hypothesis checks, figures
  repro   refit two jobs and compare with the cache bit for bit (run on its own)
  phase8-one-core
          exploratory: refit Phase 8's two reproducibility symbol-days on one core and compare
          with Phase 8's cache (computed with 4 XLA threads)

Every fit process runs on one CPU core: THREAD_ENV pins BLAS, OpenMP and numba to
one thread, and the process is pinned to one core (pin_one_core), because XLA sizes
its CPU thread pool to the cores the process may use, and the networks' floating-point
results depend on that pool. Use --jobs for parallel jobs, each on its own core.

Usage:
    python scripts/run_phase9.py --stage data --jobs 2
    python scripts/run_phase9.py --stage fit --jobs 4 --mem-gb 13.5
    python scripts/run_phase9.py --stage report
    python scripts/run_phase9.py --stage repro
    python scripts/run_phase9.py --stage phase8-one-core
"""

from __future__ import annotations

import os

# One thread per process (as Phase 8), set before numpy, numba, scikit-learn or JAX load.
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
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qml import __version__, binance_archive, data, deep, panel, plots  # noqa: E402

phase8 = importlib.import_module("run_phase8")

SYMBOLS = ["BTCUSDT", "SOLUSDT", "LTCUSDT", "ADAUSDT"]
BLOCK = [dt.date(2023, 11, 7) + dt.timedelta(days=i) for i in range(24)]
N_TEST = 8
TEST_DAYS = BLOCK[-N_TEST:]
WINDOWS = (1, 2, 4, 8, 16)  # training days before the test day
HORIZONS = phase8.HORIZONS
MODELS = ["ridge full", "ridge window", "GBM full", "CNN"]
REPRO_CASES = [("BTCUSDT", TEST_DAYS[0], 4), ("ADAUSDT", TEST_DAYS[-1], 8)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase9"))
    p.add_argument("--symbols", nargs="*", default=SYMBOLS)
    p.add_argument("--stage", choices=["data", "fit", "report", "repro", "phase8-one-core"], default="data")
    p.add_argument("--days", nargs="*", default=None, help="ISO dates; default: every day the stage needs")
    p.add_argument("--windows", nargs="*", type=int, default=list(WINDOWS), help="training days (fit stage)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes, one symbol-day each")
    p.add_argument("--mem-gb", type=float, default=13.5,
                   help="fit stage: memory budget for parallel jobs (estimated per job from n)")
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def pin_one_core(core: int | None = None) -> None:
    """Restrict this process to one CPU core, before JAX loads (XLA then runs one thread)."""
    if "jax" in sys.modules:
        raise RuntimeError("pin_one_core must run before JAX is imported")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0)) if core is None else core})


def xla_threads() -> int | None:
    """Number of XLA CPU worker threads in this process (Linux), for the record."""
    try:
        tasks = Path("/proc/self/task").iterdir()
        return sum((t / "comm").read_text().startswith("tf_XLAEigen") for t in tasks)
    except OSError:
        return None


def job_gb(job: tuple) -> float:
    """Planning estimate of a job's peak memory (GB): a fit job grows with its training days."""
    return 1.5 + 0.15 * job[2] if len(job) > 2 else 2.0  # measured: 3.55 GB at n = 15


def run_parallel(stage: str, a, jobs: list[tuple], script: str = __file__, flag: str = "--windows",
                 label: str = "n", gb=None) -> None:
    """Run one subprocess per (symbol, day[, training days]), at most ``a.jobs`` at a time and,
    for the fit stage, within the memory budget ``a.mem_gb``: the first pending job that fits
    starts (one job always runs). Each job runs on its own core while there are enough cores.
    Results do not depend on the schedule. ``script``, ``flag``, ``label`` and ``gb`` (the
    memory estimate) let Phase 10 run its own jobs (third element: block age) the same way."""
    gb = gb or job_gb
    todo = list(jobs)
    running = []
    cores = sorted(os.sched_getaffinity(0))
    while todo or running:
        while todo and len(running) < a.jobs:
            used = sum(gb(j) for j, _, _ in running)
            fits = [j for j in todo if not running or used + gb(j) <= a.mem_gb]
            if not fits:
                break
            job = fits[0]
            todo.remove(job)
            cmd = [sys.executable, script, "--stage", stage, "--symbols", job[0], "--days", job[1].isoformat(),
                   "--data-root", a.data_root, "--out", a.out] + (["--rebuild"] if a.rebuild else [])
            print(f"[{stage}] start {job[0]} {job[1]}" + (f" {label}={job[2]}" if len(job) > 2 else "")
                  + f" ({len(todo)} pending)", flush=True)
            if len(job) > 2:
                cmd += [flag, str(job[2])]
            busy = {c for _, _, c in running}
            core = next((c for c in cores if c not in busy), cores[len(running) % len(cores)])
            running.append((job, subprocess.Popen(cmd, preexec_fn=functools.partial(os.sched_setaffinity, 0, {core})),
                            core))
        time.sleep(2)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                if item[1].returncode != 0:
                    for _, p, _ in running:
                        p.terminate()
                    raise RuntimeError(f"{stage} failed for {item[0]}")


# ----------------------------------------------------------------------------- stage: data
def build_grid(symbol: str, day: dt.date, root: Path, rebuild: bool) -> None:
    cache = root / "processed" / "phase9" / symbol
    f_grid, f_info = cache / f"grid_{day}.parquet", cache / f"info_{day}.json"
    if f_grid.exists() and f_info.exists() and not rebuild:
        return
    print(f"[{symbol} {day}] building", flush=True)
    d = panel.build_day(day, root, symbol, tick=None)
    files = {t: binance_archive.local_path(root, "futures/um", t, symbol, day) for t in ("bookTicker", "trades")}
    info = {"symbol": symbol, "date": day.isoformat(), "tick": d.tick, "n_grid": len(d.grid),
            "n_book_updates": d.summary.get("n_book_updates"), "n_trades": d.summary.get("n_trades"),
            "sha256": {t: binance_archive.sha256(p) for t, p in files.items()}}
    data.write_parquet(d.grid, f_grid)
    f_info.write_text(json.dumps(info, indent=1, default=str))  # written last: marks a complete day
    del d
    gc.collect()


# ----------------------------------------------------------------------------- stage: fit
def load_grid(root: Path, symbol: str, day) -> pd.DataFrame:
    cols = sorted({"t_us", "mid", *phase8.STEP_COLS, *phase8.CTX_COLS, *phase8.Y_COLS}
                  | {c for h in HORIZONS for c in panel.feature_sets(h)["full"]})
    return pd.read_parquet(root / "processed" / "phase9" / symbol / f"grid_{day}.parquet", columns=cols)


def fit_job(root: Path, symbol: str, day: dt.date, n: int) -> tuple[list[dict], dict]:
    """All models for one test day, trained on the ``n`` days before it (loaded one at a time)."""
    k = BLOCK.index(day)
    if k - n < 0:
        raise ValueError(f"{day}: fewer than {n} days before it in the block")
    train = [functools.partial(load_grid, root, symbol, d) for d in BLOCK[k - n:k]]
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("fit jobs must run on one core (pin_one_core)")
    t0 = time.perf_counter()
    rows, meta, _ = phase8.fit_models(symbol, day, train, load_grid(root, symbol, day), nets=("cnn",), wide=False,
                                      phase4_refit=False, signal=False, extra={"train_days": n})
    meta["fit_seconds"] = time.perf_counter() - t0
    meta["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KiB on Linux
    meta["cpu_cores"] = len(os.sched_getaffinity(0))
    meta["xla_threads"] = xla_threads()
    return rows, meta


def job_files(root: Path, symbol: str, day, n: int) -> tuple[Path, Path]:
    cache = root / "processed" / "phase9" / symbol
    return cache / f"r2_{day}_n{n}.parquet", cache / f"fit_{day}_n{n}.json"


def stage_fit(root: Path, symbols: list[str], days: list, windows: list[int], rebuild: bool) -> None:
    for symbol in symbols:
        for day in days:
            for n in windows:
                f_r2, f_meta = job_files(root, symbol, day, n)
                if f_r2.exists() and f_meta.exists() and not rebuild:
                    continue
                print(f"[{symbol} {day} n={n}] fitting", flush=True)
                rows, meta = fit_job(root, symbol, day, n)
                data.write_parquet(pd.DataFrame(rows), f_r2)
                f_meta.write_text(json.dumps(meta, indent=1))  # written last: marks a complete job
                gc.collect()


def stage_repro(root: Path, out: Path, cases=REPRO_CASES, name: str = "reproducibility.csv") -> None:
    """Refit cached jobs from scratch; compare prediction digests, R² and settings bit for bit."""
    res = []
    for symbol, day, n in cases:
        f_r2, f_meta = job_files(root, symbol, day, n)
        old_meta, old_r2 = json.loads(f_meta.read_text()), pd.read_parquet(f_r2)
        print(f"[repro] {symbol} {day} n={n}", flush=True)
        rows, meta = fit_job(root, symbol, day, n)
        new_r2 = pd.DataFrame(rows)
        key = {"symbol": symbol, "test_date": day.isoformat(), "train_days": n}
        for item, v in old_meta["pred_sha256"].items():
            res.append(key | {"item": f"predictions {item}", "identical": meta["pred_sha256"].get(item) == v})
        res.append(key | {"item": "all R² values", "identical": len(new_r2) == len(old_r2)
                          and bool((new_r2["oos_r2"].to_numpy() == old_r2["oos_r2"].to_numpy()).all())})
        res.append(key | {"item": "chosen settings", "identical": meta["settings"] == old_meta["settings"]})
        gc.collect()
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(res)
    res.to_csv(out / name, index=False)
    print(res.to_string(), flush=True)


def stage_phase8_one_core(root: Path, out: Path) -> None:
    """Exploratory (not in the Phase 9 plan): refit Phase 8's two reproducibility symbol-days on
    one core and compare with Phase 8's cached results, which XLA computed with 4 threads.
    Measures how much the MLP and CNN results depend on XLA's thread count."""
    r2_rows, set_rows = [], []
    for symbol, k in phase8.REPRO_CASES:
        day = phase8.DAYS[k]
        cache = root / "processed" / "phase8" / symbol
        old = pd.read_parquet(cache / f"r2_{day}.parquet")
        old_meta = json.loads((cache / f"fit_{day}.json").read_text())
        print(f"[phase8 one core] {symbol} {day}", flush=True)
        rows, meta, _ = phase8.fit_day(symbol, k, {d: phase8.load_grid(root, symbol, d)
                                                   for d in phase8.DAYS[k - 2:k + 1]})
        m = old.merge(pd.DataFrame(rows), on=["symbol", "test_date", "horizon_ms", "model"],
                      suffixes=("_4_threads", "_1_core"), validate="one_to_one")
        if len(m) != len(old) or len(m) != len(rows):
            raise RuntimeError("Phase 8 refit rows do not match the cache")
        m["diff"] = m["oos_r2_1_core"] - m["oos_r2_4_threads"]
        r2_rows.append(m[["symbol", "test_date", "horizon_ms", "model", "oos_r2_4_threads", "oos_r2_1_core", "diff"]])
        for key, v in old_meta["settings"].items():
            set_rows.append({"symbol": symbol, "test_date": day.isoformat(), "setting": key,
                             "value_4_threads": v, "value_1_core": meta["settings"].get(key)})
        for key, v in old_meta["pred_sha256"].items():
            set_rows.append({"symbol": symbol, "test_date": day.isoformat(), "setting": f"predictions {key}",
                             "value_4_threads": v[:12], "value_1_core": meta["pred_sha256"].get(key, "")[:12]})
        gc.collect()
    out.mkdir(parents=True, exist_ok=True)
    r2 = pd.concat(r2_rows, ignore_index=True)
    r2.to_csv(out / "phase8_one_core_r2.csv", index=False, float_format="%.6g")
    st = pd.DataFrame(set_rows)
    st["identical"] = st["value_4_threads"] == st["value_1_core"]
    st.to_csv(out / "phase8_one_core_settings.csv", index=False)
    print(r2.to_string(), flush=True)
    print(st[~st.identical].to_string(), flush=True)


# ----------------------------------------------------------------------------- stage: report
def paired(r2: pd.DataFrame, a: tuple[str, int], b: tuple[str, int], label: str) -> pd.DataFrame:
    """(model, n) a minus b, paired within symbol, test day and horizon; mean ± 1.96 s.e."""
    k = ["symbol", "test_date", "horizon_ms"]
    sa = r2[(r2.model == a[0]) & (r2.train_days == a[1])][k + ["oos_r2"]]
    sb = r2[(r2.model == b[0]) & (r2.train_days == b[1])][k + ["oos_r2"]]
    m = sa.merge(sb, on=k, suffixes=("_a", "_b"))
    m["diff"] = m["oos_r2_a"] - m["oos_r2_b"]
    out = phase8.summarise(m, ["symbol", "horizon_ms"], "diff")
    out.insert(0, "comparison", label)
    return out


def gap_change(r2: pd.DataFrame, n_hi: int, n_lo: int) -> pd.DataFrame:
    """[CNN(n_hi) - GBM(n_hi)] - [CNN(n_lo) - GBM(n_lo)], paired within symbol, test day, horizon."""
    k = ["symbol", "test_date", "horizon_ms"]
    piv = r2[r2.model.isin(["CNN", "GBM full"])].pivot_table(index=k, columns=["model", "train_days"],
                                                              values="oos_r2")
    d = ((piv[("CNN", n_hi)] - piv[("GBM full", n_hi)]) - (piv[("CNN", n_lo)] - piv[("GBM full", n_lo)]))
    m = d.rename("diff").reset_index()
    out = phase8.summarise(m, ["symbol", "horizon_ms"], "diff")
    out.insert(0, "comparison", f"[CNN - GBM full] n={n_hi} minus n={n_lo}")
    return out


def report(root: Path, out: Path, symbols: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    note = (f"Data: data.binance.vision USD-M futures, {len(symbols)} symbols, test days "
            f"{TEST_DAYS[0]} … {TEST_DAYS[-1]}; training on the n days before each test day.")
    jobs = [(s, d, n) for s in symbols for d in TEST_DAYS for n in WINDOWS]
    r2 = pd.concat([pd.read_parquet(job_files(root, *j)[0]) for j in jobs], ignore_index=True)
    metas = [json.loads(job_files(root, *j)[1].read_text()) for j in jobs]
    r2.to_csv(out / "r2_daily.csv", index=False, float_format="%.6g")
    infos = [json.loads((root / "processed" / "phase9" / s / f"info_{d}.json").read_text())
             for s in symbols for d in BLOCK]
    pd.DataFrame([{k: v for k, v in i.items() if k != "sha256"} | {f"sha256_{t}": h for t, h in i["sha256"].items()}
                  for i in infos]).to_csv(out / "symbol_day_inputs.csv", index=False)

    curve = phase8.summarise(r2[r2.model.isin(MODELS)], ["model", "symbol", "horizon_ms", "train_days"], "oos_r2")
    curve.to_csv(out / "learning_curve.csv", index=False, float_format="%.6g")
    pr = [paired(r2, (m, n), (m, 2), f"{m} n={n} - n=2") for m in MODELS for n in WINDOWS if n != 2]
    pr += [paired(r2, ("CNN", n), ("GBM full", n), f"CNN - GBM full, n={n}") for n in WINDOWS]
    pr += [paired(r2, ("GBM full", n), ("ridge full", n), f"GBM full - ridge full, n={n}") for n in WINDOWS]
    pr += [paired(r2, ("CNN", n), ("ridge full", n), f"CNN - ridge full, n={n}") for n in WINDOWS]
    pr += [gap_change(r2, n, 2) for n in WINDOWS if n != 2]
    # exploratory (not in the plan): does history beyond 8 days help?
    pr += [paired(r2, (m, 16), (m, 8), f"{m} n=16 - n=8 (exploratory)") for m in MODELS]
    pr = pd.concat(pr, ignore_index=True)
    pr.to_csv(out / "paired.csv", index=False, float_format="%.6g")

    settings = pd.DataFrame([{"symbol": m["symbol"], "test_date": m["test_date"], "train_days": m["train_days"],
                              "fit_seconds": m["fit_seconds"], "max_rss_gb": m["max_rss_gb"],
                              "cpu_cores": m["cpu_cores"], "xla_threads": m["xla_threads"]} | m["settings"]
                             for m in metas])
    if not ((settings.cpu_cores == 1) & (settings.xla_threads.isin([1]))).all():
        raise RuntimeError("a fit job ran on more than one core or XLA thread")
    settings.to_csv(out / "chosen_settings.csv", index=False, float_format="%.6g")
    seeds = r2[r2.model.str.startswith("CNN seed ")]
    sp = seeds.groupby(["symbol", "test_date", "horizon_ms", "train_days"]).oos_r2.agg(["min", "max", "mean"])
    sp = sp.reset_index().merge(r2[r2.model == "CNN"][["symbol", "test_date", "horizon_ms", "train_days", "oos_r2"]],
                                on=["symbol", "test_date", "horizon_ms", "train_days"])
    sp["range"] = sp["max"] - sp["min"]
    sp["ensemble_minus_seed_mean"] = sp["oos_r2"] - sp["mean"]
    pd.concat([phase8.summarise(sp, ["symbol", "horizon_ms", "train_days"], v)
               for v in ("range", "ensemble_minus_seed_mean")]).to_csv(out / "seeds.csv", index=False,
                                                                       float_format="%.6g")

    # ---- hypotheses (100 ms)
    def at(comp, h=100):
        return pr[(pr.comparison == comp) & (pr.horizon_ms == h)]

    hyp = []

    def add(name, crit, d, cond):
        n_pos, n_neg = int((d.lo > 0).sum()), int((d.hi < 0).sum())
        hyp.append({"hypothesis": name, "criterion": crit, "ci_above_0": n_pos, "ci_below_0": n_neg, "of": len(d),
                    "supported": bool(cond(n_pos))})

    k = len(symbols)
    add("H41", "GBM full n=16 - n=2, 100 ms: CI > 0 on >= 3 of 4", at("GBM full n=16 - n=2"), lambda c: c >= 3)
    add("H42", "CNN n=16 - n=2, 100 ms: CI > 0 on >= 3 of 4", at("CNN n=16 - n=2"), lambda c: c >= 3)
    add("H43", "[CNN - GBM full] n=16 minus n=2, 100 ms: CI > 0 on >= 3 of 4",
        at("[CNN - GBM full] n=16 minus n=2"), lambda c: c >= 3)
    add("H44", "CNN - GBM full at n=16, 100 ms: CI > 0 on 0 of 4", at("CNN - GBM full, n=16"), lambda c: c == 0)
    add("H45", "ridge full n=16 - n=2, 100 ms: CI > 0 on at most 1 of 4", at("ridge full n=16 - n=2"),
        lambda c: c <= 1)
    hyp = pd.DataFrame(hyp)
    assert (hyp["of"] == k).all()
    hyp.to_csv(out / "hypotheses.csv", index=False)
    print(hyp.to_string(), flush=True)

    # ---- figures (Phase 8 colours per model)
    col = {"ridge window": plots.SERIES[0], "GBM full": plots.SERIES[1], "CNN": plots.SERIES[3],
           "ridge full": plots.SERIES[5]}
    order = [s for s in SYMBOLS if s in symbols]  # ordered by relative tick size
    lv = ["ridge full", "GBM full", "CNN"]
    for h, name in ((100, "fig1_learning_curve_100ms.png"), (5000, "fig3_learning_curve_5s.png")):
        c = curve[(curve.horizon_ms == h) & curve.model.isin(lv)]
        plots.plot_latency_lines(c.rename(columns={"model": "group", "train_days": "latency_ms"}), order,
                                 [(m, m) for m in lv], out / name, f"OOS R², {h} ms", note,
                                 zero_line=False, xlabel="training days, log", colors=[col[m] for m in lv], ncol=2,
                                 dodge=0.025)
    g = pr[pr.comparison.str.startswith("CNN - GBM full, n=")].copy()
    g["latency_ms"] = g.comparison.str.extract(r"n=(\d+)")[0].astype(int)
    g["group"] = g.horizon_ms.map(lambda x: f"{x} ms")
    hz = [f"{x} ms" for x in HORIZONS]
    plots.plot_latency_lines(g, order, [(x, x) for x in hz], out / "fig2_cnn_minus_gbm_by_training_days.png",
                             "OOS R²: CNN − GBM full", note, xlabel="training days, log", ncol=2, dodge=0.025)

    import jax
    import jaxlib
    import optax
    import sklearn

    cfg = deep.NetConfig("cnn")
    meta_out = {"version": __version__, "thread_env": THREAD_ENV, "fit_jobs_pinned_to_one_core": True, "python": platform.python_version(),
                "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                "jax": jax.__version__, "jaxlib": jaxlib.__version__, "optax": optax.__version__,
                "symbols": symbols, "block": [d.isoformat() for d in BLOCK],
                "test_days": [d.isoformat() for d in TEST_DAYS], "windows": WINDOWS,
                "config": {"horizons_ms": HORIZONS, "train_stride": phase8.TRAIN_STRIDE,
                           "val_fraction": phase8.VAL_FRACTION, "alphas": phase8.ALPHAS,
                           "gbm": phase8.GBM_PARAMS, "seeds": phase8.SEEDS, "window_steps": deep.W_DEFAULT,
                           "net": {"lr": cfg.lr, "weight_decay": cfg.weight_decay, "batch": cfg.batch,
                                   "max_epochs": cfg.max_epochs, "patience": cfg.patience,
                                   "cnn_channels": deep.CNN_CHANNELS, "cnn_dilations": deep.CNN_DILATIONS,
                                   "cnn_kernel": deep.CNN_KERNEL, "cnn_head": deep.CNN_HEAD}}}
    (out / "run_metadata.json").write_text(json.dumps(meta_out, indent=1))


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    given = None if a.days is None else [dt.date.fromisoformat(d) for d in a.days]
    if a.stage == "data":
        days = given or BLOCK
        if a.jobs > 1:
            run_parallel("data", a, [(s, d) for s in a.symbols for d in days])
        else:
            for s in a.symbols:
                for d in days:
                    build_grid(s, d, root, a.rebuild)
    if a.stage == "fit":
        days = given or TEST_DAYS
        if a.jobs == 1:
            pin_one_core()
        if a.jobs > 1:  # longest jobs first
            jobs = [(s, d, n) for n in sorted(a.windows, reverse=True) for d in days for s in a.symbols]
            jobs = [j for j in jobs if a.rebuild or not all(f.exists() for f in job_files(root, *j))]
            run_parallel("fit", a, jobs)
        else:
            stage_fit(root, a.symbols, days, a.windows, a.rebuild)
    if a.stage == "report":
        report(root, out, a.symbols)
    if a.stage == "repro":
        pin_one_core()
        if given is None:
            stage_repro(root, out)
        else:  # other cached jobs, e.g. to check a restarted run: --symbols, --days and --windows
            stage_repro(root, out, [(s, d, n) for s in a.symbols for d in given for n in a.windows],
                        "reproducibility_extra.csv")
    if a.stage == "phase8-one-core":
        pin_one_core()
        stage_phase8_one_core(root, out)


if __name__ == "__main__":
    main()

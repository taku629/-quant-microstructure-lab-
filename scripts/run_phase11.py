#!/usr/bin/env python3
"""Phase 11 pipeline (see docs/phase11-plan.md): recency-weighted training days.

Ridge, window ridge, gradient-boosted trees and the Phase 8 CNN trained on the 16 days before
each test day, as Phase 9's n = 16 job, but with every training row of a day weighted by
2^(-a / H): a is the day's age (0 for the day before the test day, 15 for the oldest), H the
half-life in days (2, 4 or 8). Validation (the last 20% of the day before the test day) and
test rows are unweighted and the same as in Phase 9. The baseline is equal weights through the
same weighted code path ("H = 0" jobs, without the CNN: scikit-learn's trees take a different
path once weights are passed, even unit weights). The CNN with equal weights is bit-identical
to Phase 9's n = 16 job (the check stage), which is read from the Phase 9 cache, as are the
uniform n = 4 and n = 8 jobs. Same panel (four Binance USD-M perpetuals, 2023-11-07 …
2023-11-30, the last 8 days are test days), same models and settings.

Stages:
  check   equal day weights through the weighted code path against Phase 9's cached n = 16 job
          (BTCUSDT 2023-11-23)
  fit     per symbol, test day and H in 0 (equal weights, no CNN), 4, 8, 2 (one core per job)
  report  paired comparisons, hypotheses, figures
  repro   refit two jobs and compare with the cache bit for bit

Every fit process runs on one CPU core (see run_phase9). Use --jobs for parallel jobs.

Usage:
    python scripts/run_phase9.py --stage fit --windows 4 8 16 --jobs 3   # uniform jobs, if not cached
    python scripts/run_phase11.py --stage check
    python scripts/run_phase11.py --stage fit --jobs 4 --mem-gb 13.5
    python scripts/run_phase11.py --stage report
    python scripts/run_phase11.py --stage repro
"""

from __future__ import annotations

import os

# One thread per process (as Phases 8-10), set before numpy, numba, scikit-learn or JAX load.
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
TRAIN_DAYS = 16             # as Phase 9's longest window
HALF_LIVES = (2, 4, 8)      # days; H = 4 is the primary comparison
EQUAL = 0                   # "H = 0": equal weights through the weighted code path (baseline)
FIT_ORDER = (EQUAL, 4, 8, 2)  # the order in which the fit stage runs them
UNIFORM = (4, 8, 16)        # Phase 9's uniform jobs used as baselines
PRIMARY = 4
REPRO_CASES = [("SOLUSDT", TEST_DAYS[2], 4), ("LTCUSDT", TEST_DAYS[5], 2)]
CHECK_CASE = ("BTCUSDT", TEST_DAYS[0])
VAL_CHOSEN = "H chosen on validation"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase11"))
    p.add_argument("--symbols", nargs="*", default=SYMBOLS)
    p.add_argument("--stage", choices=["check", "fit", "report", "repro"], default="fit")
    p.add_argument("--days", nargs="*", default=None, help="ISO test dates; default: all test days")
    p.add_argument("--half-lives", nargs="*", type=int, default=list(FIT_ORDER),
                   help="H in days, 0 for equal weights (fit stage)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes, one job each, one core each")
    p.add_argument("--mem-gb", type=float, default=13.5, help="fit stage: memory budget for parallel jobs")
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


def job_gb(job: tuple) -> float:
    """Planning estimate of a job's peak memory (GB): Phase 9's n = 16 jobs peaked at 3.65-3.85."""
    return 3.9


def day_weights(h: float | None) -> list[float]:
    """Weights of the 16 training days, oldest first: 2^(-a/H), a = 15 … 0; equal if H is None or 0."""
    if h is None or h == EQUAL:
        return [1.0] * TRAIN_DAYS
    return [float(2.0 ** (-(TRAIN_DAYS - 1 - j) / h)) for j in range(TRAIN_DAYS)]


def weight_table() -> pd.DataFrame:
    """Per H: the weight of each day age, the effective number of days (Kish, days of equal size)
    and the share of the weight on the newest 4 days."""
    rows = []
    for h in (*HALF_LIVES, None):
        w = np.array(day_weights(h))
        rows.append({"half_life_days": "none" if h is None else h,
                     "effective_days": w.sum() ** 2 / (w ** 2).sum(),
                     "share_newest_4_days": w[-4:].sum() / w.sum()}
                    | {f"weight_age_{TRAIN_DAYS - 1 - j}": w[j] / w[-1] for j in range(TRAIN_DAYS)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage: fit
def fit_job(root: Path, symbol: str, day: dt.date, h: int | None, nets=("cnn",)) -> tuple[list[dict], dict]:
    """The models for one test day, trained on the 16 days before it with day weights of
    half-life ``h`` (None or 0: equal weights through the weighted code path)."""
    k = BLOCK.index(day)
    if k - TRAIN_DAYS < 0:
        raise ValueError(f"{day}: fewer than {TRAIN_DAYS} days before it in the block")
    train = [functools.partial(phase9.load_grid, root, symbol, d) for d in BLOCK[k - TRAIN_DAYS:k]]
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("fit jobs must run on one core (pin_one_core)")
    t0 = time.perf_counter()
    rows, meta, _ = phase8.fit_models(symbol, day, train, phase9.load_grid(root, symbol, day), nets=nets,
                                      wide=False, phase4_refit=False, signal=False, extra={"half_life_days": h},
                                      day_weights=day_weights(h), val_scores=True)
    meta["day_weights"] = day_weights(h)
    meta["fit_seconds"] = time.perf_counter() - t0
    meta["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KiB on Linux
    meta["cpu_cores"] = len(os.sched_getaffinity(0))
    meta["xla_threads"] = phase9.xla_threads()
    return rows, meta


def job_files(root: Path, symbol: str, day, h: int) -> tuple[Path, Path]:
    cache = root / "processed" / "phase11" / symbol
    return cache / f"r2_{day}_h{h}.parquet", cache / f"fit_{day}_h{h}.json"


def stage_fit(root: Path, symbols: list[str], days: list, half_lives: list[int], rebuild: bool) -> None:
    for symbol in symbols:
        for day in days:
            for h in half_lives:
                f_r2, f_meta = job_files(root, symbol, day, h)
                if f_r2.exists() and f_meta.exists() and not rebuild:
                    continue
                print(f"[{symbol} {day} H={h}] fitting", flush=True)
                rows, meta = fit_job(root, symbol, day, h, nets=() if h == EQUAL else ("cnn",))
                f_r2.parent.mkdir(parents=True, exist_ok=True)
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
    res.append(key | {"item": "validation R²", "identical": meta["val_r2"] == old_meta["val_r2"]})
    return res


def stage_check(root: Path, out: Path) -> None:
    """Equal day weights through the weighted code path against Phase 9's cached n = 16 job:
    per model and horizon, the largest R² difference and whether the predictions are identical."""
    symbol, day = CHECK_CASE
    f_r2, f_meta = phase9.job_files(root, symbol, day, TRAIN_DAYS)
    print(f"[check] {symbol} {day}, 16 days, equal weights through the weighted path", flush=True)
    rows, meta = fit_job(root, symbol, day, None)
    old, old_meta = pd.read_parquet(f_r2), json.loads(f_meta.read_text())
    new = pd.DataFrame(rows)
    m = new.merge(old, on=["symbol", "test_date", "horizon_ms", "model"], suffixes=("_weighted", "_phase9"),
                  validate="one_to_one")
    m["abs_diff_r2"] = (m["oos_r2_weighted"] - m["oos_r2_phase9"]).abs()
    item = m["model"] + np.where(m["model"].str.startswith("CNN"), "", " " + m["horizon_ms"].astype(str) + "ms")
    m["predictions_identical"] = [meta["pred_sha256"].get(i) == old_meta["pred_sha256"].get(i) for i in item]
    res = m[["symbol", "test_date", "horizon_ms", "model", "oos_r2_weighted", "oos_r2_phase9", "abs_diff_r2",
             "predictions_identical"]]
    st = pd.DataFrame([{"setting": k, "phase9": v, "weighted": meta["settings"].get(k),
                        "identical": meta["settings"].get(k) == v} for k, v in old_meta["settings"].items()])
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "path_check.csv", index=False, float_format="%.9g")
    st.to_csv(out / "path_check_settings.csv", index=False)
    print(res.to_string(), flush=True)
    print(st[~st.identical].to_string(), flush=True)


def stage_repro(root: Path, out: Path) -> None:
    res = []
    for symbol, day, h in REPRO_CASES:
        f_r2, f_meta = job_files(root, symbol, day, h)
        print(f"[repro] {symbol} {day} H={h}", flush=True)
        rows, meta = fit_job(root, symbol, day, h)
        res += compare({"symbol": symbol, "test_date": day.isoformat(), "half_life_days": h}, meta, rows,
                       json.loads(f_meta.read_text()), pd.read_parquet(f_r2))
        gc.collect()
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(res)
    res.to_csv(out / "reproducibility.csv", index=False)
    print(res.to_string(), flush=True)


# ----------------------------------------------------------------------------- stage: report
def paired(r2: pd.DataFrame, a: tuple[str, str], b: tuple[str, str], label: str) -> pd.DataFrame:
    """(model, training) a minus b, paired within symbol, test day and horizon; mean ± 1.96 s.e."""
    k = ["symbol", "test_date", "horizon_ms"]
    sa = r2[(r2.model == a[0]) & (r2.training == a[1])][k + ["oos_r2"]]
    sb = r2[(r2.model == b[0]) & (r2.training == b[1])][k + ["oos_r2"]]
    m = sa.merge(sb, on=k, suffixes=("_a", "_b"), validate="one_to_one")
    m["diff"] = m["oos_r2_a"] - m["oos_r2_b"]
    out = phase8.summarise(m, ["symbol", "horizon_ms"], "diff")
    out.insert(0, "comparison", label)
    return out


def gap_change(r2: pd.DataFrame, t_hi: str, t_lo: str) -> pd.DataFrame:
    """[CNN - GBM full](t_hi) - [CNN - GBM full](t_lo), paired within symbol, test day, horizon."""
    k = ["symbol", "test_date", "horizon_ms"]
    piv = r2[r2.model.isin(["CNN", "GBM full"])].pivot_table(index=k, columns=["model", "training"],
                                                              values="oos_r2")
    d = (piv[("CNN", t_hi)] - piv[("GBM full", t_hi)]) - (piv[("CNN", t_lo)] - piv[("GBM full", t_lo)])
    out = phase8.summarise(d.rename("diff").reset_index(), ["symbol", "horizon_ms"], "diff")
    out.insert(0, "comparison", f"[CNN - GBM full] {t_hi} minus {t_lo}")
    return out


def tr(h: int) -> str:
    return "equal" if h == EQUAL else f"H={h}"


def validation_choice(r2: pd.DataFrame, metas: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exploratory: per symbol, test day, model and horizon, the H in HALF_LIVES with the highest
    validation R² (ties: the longer half-life), and that fit's test rows."""
    vr = pd.DataFrame([{"symbol": m["symbol"], "test_date": m["test_date"], "half_life_days": m["half_life_days"],
                        "model": key.rsplit(" ", 1)[0], "horizon_ms": int(key.rsplit(" ", 1)[1][:-2]), "val_r2": v}
                       for m in metas for key, v in m["val_r2"].items()])
    vr = vr.sort_values(["symbol", "test_date", "model", "horizon_ms", "val_r2", "half_life_days"],
                        ascending=[True, True, True, True, False, False], kind="mergesort")
    best = vr.groupby(["symbol", "test_date", "model", "horizon_ms"], sort=False).head(1)
    best = best.assign(training=best.half_life_days.map(tr))
    rows = r2.merge(best[["symbol", "test_date", "model", "horizon_ms", "training"]],
                    on=["symbol", "test_date", "model", "horizon_ms", "training"], validate="one_to_one")
    return vr, rows.assign(training=VAL_CHOSEN)


def report(root: Path, out: Path, symbols: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    note = (f"Data: data.binance.vision USD-M futures, {len(symbols)} symbols, test days "
            f"{TEST_DAYS[0]} … {TEST_DAYS[-1]}; 16 training days weighted 2^(-age/H).")
    parts, metas = [], []
    for s in symbols:
        for d in TEST_DAYS:
            for h in (EQUAL, *HALF_LIVES):
                f_r2, f_meta = job_files(root, s, d, h)
                parts.append(pd.read_parquet(f_r2).drop(columns="half_life_days").assign(training=tr(h)))
                metas.append(json.loads(f_meta.read_text()))
            for n in UNIFORM:
                f_r2, _ = phase9.job_files(root, s, d, n)
                r = pd.read_parquet(f_r2).drop(columns="train_days")
                parts.append(r.assign(training=f"uniform {n}"))
                if n == TRAIN_DAYS:  # the CNN with equal weights: bit-identical to Phase 9's (check stage)
                    parts.append(r[r.model.str.startswith("CNN")].assign(training=tr(EQUAL)))
    r2 = pd.concat(parts, ignore_index=True)
    vr, chosen = validation_choice(r2, [m for m in metas if m["half_life_days"] in HALF_LIVES])
    r2 = pd.concat([r2, chosen], ignore_index=True)
    r2.to_csv(out / "r2_daily.csv", index=False, float_format="%.6g")
    vr.to_csv(out / "validation_r2.csv", index=False, float_format="%.6g")
    weight_table().to_csv(out / "day_weights.csv", index=False, float_format="%.6g")

    curve = phase8.summarise(r2[r2.model.isin(MODELS)], ["model", "symbol", "horizon_ms", "training"], "oos_r2")
    curve.to_csv(out / "r2_by_weighting.csv", index=False, float_format="%.6g")
    eq = tr(EQUAL)
    pr = [paired(r2, (m, tr(h)), (m, eq), f"{m} {tr(h)} - {eq}") for m in MODELS for h in HALF_LIVES]
    pr += [paired(r2, (m, tr(h)), (m, f"uniform {n}"), f"{m} {tr(h)} - uniform {n}") for m in MODELS
           for h in HALF_LIVES for n in (4, 8)]
    pr += [paired(r2, (m, VAL_CHOSEN), (m, eq), f"{m} {VAL_CHOSEN} - {eq} (exploratory)") for m in MODELS]
    pr += [paired(r2, (m, eq), (m, "uniform 16"), f"{m} {eq} - uniform 16 (code path)") for m in MODELS
           if m != "CNN"]
    trainings = [tr(h) for h in (*HALF_LIVES, EQUAL)] + [f"uniform {n}" for n in UNIFORM]
    pr += [paired(r2, ("CNN", t), ("GBM full", t), f"CNN - GBM full, {t}") for t in trainings]
    pr += [paired(r2, ("GBM full", t), ("ridge full", t), f"GBM full - ridge full, {t}") for t in trainings]
    pr += [gap_change(r2, tr(h), eq) for h in HALF_LIVES]
    pr = pd.concat(pr, ignore_index=True)
    pr.to_csv(out / "paired.csv", index=False, float_format="%.6g")

    settings = pd.DataFrame([{"symbol": m["symbol"], "test_date": m["test_date"],
                              "half_life_days": m["half_life_days"], "fit_seconds": m["fit_seconds"],
                              "max_rss_gb": m["max_rss_gb"], "cpu_cores": m["cpu_cores"],
                              "xla_threads": m["xla_threads"]} | m["settings"] for m in metas])
    # equal-weight jobs fit no network, so XLA starts no thread there (0)
    xla_ok = np.where(settings.half_life_days == EQUAL, settings.xla_threads.isin([0, 1]), settings.xla_threads == 1)
    if not ((settings.cpu_cores == 1) & xla_ok).all():
        raise RuntimeError("a fit job ran on more than one core or XLA thread")
    settings.to_csv(out / "chosen_settings.csv", index=False, float_format="%.6g")
    cnt = vr.groupby(["symbol", "test_date", "model", "horizon_ms"], sort=False).head(1)
    cnt.groupby(["model", "horizon_ms"]).half_life_days.value_counts().unstack(fill_value=0).to_csv(
        out / "validation_choice_counts.csv")
    seeds = r2[r2.model.str.startswith("CNN seed ")]
    k = ["symbol", "test_date", "horizon_ms", "training"]
    sp = seeds.groupby(k).oos_r2.agg(["min", "max", "mean"]).reset_index()
    sp = sp.merge(r2[r2.model == "CNN"][k + ["oos_r2"]], on=k)
    sp["range"] = sp["max"] - sp["min"]
    sp["ensemble_minus_seed_mean"] = sp["oos_r2"] - sp["mean"]
    pd.concat([phase8.summarise(sp, ["symbol", "horizon_ms", "training"], v)
               for v in ("range", "ensemble_minus_seed_mean")]).to_csv(out / "seeds.csv", index=False,
                                                                       float_format="%.6g")

    # ---- hypotheses (100 ms, H = 4 against equal weights through the same code path)
    def at(comp, h=100):
        return pr[(pr.comparison == comp) & (pr.horizon_ms == h)]

    hyp = []

    def add(name, crit, d, cond):
        n_pos, n_neg = int((d.lo > 0).sum()), int((d.hi < 0).sum())
        hyp.append({"hypothesis": name, "criterion": crit, "ci_above_0": n_pos, "ci_below_0": n_neg, "of": len(d),
                    "supported": bool(cond(n_pos))})

    p = tr(PRIMARY)
    add("H50", f"GBM full {p} - {eq}, 100 ms: CI > 0 on >= 3 of 4", at(f"GBM full {p} - {eq}"), lambda c: c >= 3)
    add("H51", f"CNN {p} - {eq}, 100 ms: CI > 0 on >= 3 of 4", at(f"CNN {p} - {eq}"), lambda c: c >= 3)
    add("H52", f"ridge full {p} - {eq}, 100 ms: CI > 0 on at most 1 of 4", at(f"ridge full {p} - {eq}"),
        lambda c: c <= 1)
    hyp = pd.DataFrame(hyp)
    assert (hyp["of"] == len(symbols)).all()
    hyp.to_csv(out / "hypotheses.csv", index=False)
    print(hyp.to_string(), flush=True)

    # ---- exploratory (not pre-registered): the hypotheses' counts with one test day left out, and for
    # each CNN seed on its own (100 ms, H = 4 against equal weights)
    rob = []
    for m in ("GBM full", "CNN", "ridge full"):
        for day in sorted(r2.test_date.unique()):
            d = paired(r2[r2.test_date != day], (m, p), (m, eq), "")
            d = d[d.horizon_ms == 100]
            rob.append({"check": "drop one test day", "model": m, "left_out": day,
                        "ci_above_0": int((d.lo > 0).sum()), "ci_below_0": int((d.hi < 0).sum()), "of": len(d)})
    for m in sorted(r2.model[r2.model.str.startswith("CNN seed ")].unique()):
        d = paired(r2, (m, p), (m, eq), "")
        d = d[d.horizon_ms == 100]
        rob.append({"check": "single seed", "model": m, "left_out": "",
                    "ci_above_0": int((d.lo > 0).sum()), "ci_below_0": int((d.hi < 0).sum()), "of": len(d)})
    pd.DataFrame(rob).to_csv(out / "robustness_exploratory.csv", index=False)

    # ---- figures: R² by half-life; equal weights drawn at 32 and labelled "none"
    col = {"GBM full": plots.SERIES[1], "CNN": plots.SERIES[3], "ridge full": plots.SERIES[5]}
    order = [s for s in SYMBOLS if s in symbols]
    lv = ["ridge full", "GBM full", "CNN"]
    xpos = {tr(h): h for h in HALF_LIVES} | {eq: 32}
    for h, name in ((100, "fig1_r2_by_half_life_100ms.png"), (5000, "fig2_r2_by_half_life_5s.png")):
        c = curve[(curve.horizon_ms == h) & curve.model.isin(lv) & curve.training.isin(list(xpos))].copy()
        c["latency_ms"] = c["training"].map(xpos)
        plots.plot_latency_lines(c.rename(columns={"model": "group"}), order, [(m, m) for m in lv], out / name,
                                 f"OOS R², {h} ms", note, zero_line=False,
                                 xlabel="half-life of the day weights (days), log; none = equal weights",
                                 colors=[col[m] for m in lv], ncol=2, dodge=0.025, ticklabels={32: "none"})

    import jax
    import jaxlib
    import optax
    import sklearn

    meta_out = {"version": __version__, "thread_env": THREAD_ENV, "fit_jobs_pinned_to_one_core": True,
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__, "jax": jax.__version__, "jaxlib": jaxlib.__version__,
                "optax": optax.__version__, "symbols": symbols, "block": [d.isoformat() for d in BLOCK],
                "test_days": [d.isoformat() for d in TEST_DAYS], "train_days": TRAIN_DAYS,
                "half_lives_days": HALF_LIVES, "primary_half_life_days": PRIMARY,
                "models": "as Phase 9 (run_phase9.MODELS, run_phase8 settings), fitted with day weights"}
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

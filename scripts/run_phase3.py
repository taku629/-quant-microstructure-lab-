#!/usr/bin/env python3
"""Phase 3 pipeline (see docs/phase3-plan.md).

Data: Binance USD-M futures bookTicker (tick-by-tick L1) + trades, BTCUSDT,
first day of each month 2023-06 ... 2024-03 (data.binance.vision, no key).

Stages:
  1  per day: build panel (features, labels), univariate statistics, passive-order
     simulation for every latency x queue model; cached under data/processed/phase3
  2  walk-forward across days: ridge vs gradient-boosted trees      (H11, H12)
  3  aggregate statistics and figures                               (H10, H13-H16)

Usage:
    python scripts/run_phase3.py            # uses the cache when present
    python scripts/run_phase3.py --rebuild  # rebuild per-day caches
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qml import __version__, analysis, data, labels, lobsim, models, panel, plots  # noqa: E402

DAYS = [dt.date(2023, m, 1) for m in range(6, 13)] + [dt.date(2024, m, 1) for m in (1, 2, 3)]
HORIZONS = panel.HORIZONS_MS
LATENCIES_MS = (1, 5, 20, 50)
DEFAULT_LATENCY_MS = 5
QUEUE_MODELS = {"pessimistic": lobsim.PESSIMISTIC, "proportional": lobsim.PROPORTIONAL}
DECISION_EVERY_MS = 1000
REST_MS = 1000
MARKOUT_MS = (0, 100, 1000, 5000, 30000)
OBI_THRESHOLDS = (0.0, 0.5, 0.8)
TRAIN_STRIDE = 5  # train on every 5th 100 ms grid row (500 ms) to bound fitting time
ALPHAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
GBM_GRID = [{"max_iter": it, "max_leaf_nodes": leaves} for it in (100, 300) for leaves in (15, 63)]
GBM_FIXED = {"learning_rate": 0.05, "min_samples_leaf": 500, "l2_regularization": 1.0,
             "early_stopping": False, "random_state": 0}
VAL_FRACTION = 0.2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase3"))
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


# ----------------------------------------------------------------------------- stage 1
def simulate_day(d: panel.Day) -> pd.DataFrame:
    book = d.book
    obs_t = book["local_timestamp"].to_numpy()
    ex_t = book["timestamp"].to_numpy()
    grid_t = d.grid["t_us"].to_numpy()
    dec_t = grid_t[(grid_t % (DECISION_EVERY_MS * 1000)) == 0]
    i = labels.asof_index(obs_t, dec_t)
    dec_t, i = dec_t[i >= 0], i[i >= 0]
    base = pd.DataFrame({
        "t_us": np.repeat(dec_t, 2), "side": np.tile([1, -1], len(dec_t)),
        "obi": np.repeat(book["obi"].to_numpy()[i], 2),
        "spread_ticks": np.repeat(np.rint(book["spread"].to_numpy()[i] / panel.TICK), 2),
    })
    base["price"] = np.where(base["side"] > 0, np.repeat(book["bid_price"].to_numpy()[i], 2),
                             np.repeat(book["ask_price"].to_numpy()[i], 2))
    mkt = lobsim.Market.from_frames(book, d.trades)
    end = int(ex_t[-1])
    out = []
    for lat in LATENCIES_MS:
        arrive = base["t_us"].to_numpy() + lat * 1000
        for mname, model in QUEUE_MODELS.items():
            r = lobsim.simulate(mkt, arrive, arrive + REST_MS * 1000, base["side"].to_numpy(),
                                base["price"].to_numpy(), model=model, tick=panel.TICK)
            mk = lobsim.markouts(ex_t, book["mid"].to_numpy(), r["fill_t_us"].to_numpy(),
                                 base["side"].to_numpy(), base["price"].to_numpy(), MARKOUT_MS, end)
            df = pd.concat([base, r, mk], axis=1)
            df["latency_ms"] = lat
            df["queue_model"] = mname
            out.append(df)
    res = pd.concat(out, ignore_index=True)
    res["date"] = d.date.isoformat()
    return res


def daily_correlations(d: panel.Day) -> list[dict]:
    rows = []
    g = d.grid
    for h in HORIZONS:
        s = g[analysis.nonoverlap_mask(g["t_us"].to_numpy(), h, panel.GRID_MS)]
        y = s[f"ret_{h}ms"].to_numpy()
        for name, col in (("OBI", "obi"), ("OFI", f"ofi_{h}ms"), ("TFI", f"tfi_{h}ms")):
            x = s[col].to_numpy()
            hr, n = analysis.hit_rate(x, y)
            rows.append({"date": d.date.isoformat(), "feature": name, "horizon_ms": h,
                         "pred_corr": analysis.pearson(x, y), "hit_rate": hr, "n_hit": n, "n": int(np.isfinite(y).sum())})
    return rows


def stage1(root: Path, rebuild: bool) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    cache = root / "processed" / "phase3"
    cache.mkdir(parents=True, exist_ok=True)
    corr_rows, sims, summaries = [], [], []
    for day in DAYS:
        f_grid, f_sim, f_meta = (cache / f"grid_{day}.parquet", cache / f"sim_{day}.parquet",
                                 cache / f"summary_{day}.json")
        if rebuild or not (f_grid.exists() and f_sim.exists() and f_meta.exists()):
            print(f"[{day}] building", flush=True)
            d = panel.build_day(day, root)
            data.write_parquet(d.grid, f_grid)
            data.write_parquet(simulate_day(d), f_sim)
            meta = d.summary | {"correlations": daily_correlations(d)}
            f_meta.write_text(json.dumps(meta, indent=1, default=str))
            del d
            gc.collect()
    for day in DAYS:  # load only after every day is built, to keep the build peak low
        meta = json.loads((cache / f"summary_{day}.json").read_text())
        corr_rows += meta.pop("correlations")
        summaries.append(meta)
        sims.append(pd.read_parquet(cache / f"sim_{day}.parquet"))
    return pd.DataFrame(corr_rows), pd.concat(sims, ignore_index=True), summaries


# ----------------------------------------------------------------------------- stage 2
def fit_gbm(X, y, params):
    from sklearn.ensemble import HistGradientBoostingRegressor

    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    return HistGradientBoostingRegressor(**GBM_FIXED, **params).fit(X[m], y[m])


def stage2(root: Path) -> pd.DataFrame:
    cache = root / "processed" / "phase3"
    grids = {day: pd.read_parquet(cache / f"grid_{day}.parquet") for day in DAYS}
    rows = []
    for k in range(2, len(DAYS)):
        d_prev2, d_prev1, d_test = DAYS[k - 2], DAYS[k - 1], DAYS[k]
        g1, g2, gt = grids[d_prev2], grids[d_prev1], grids[d_test]
        t2 = g2["t_us"].to_numpy()
        v0 = t2[0] + (1 - VAL_FRACTION) * (t2[-1] - t2[0])
        for h in HORIZONS:
            y = f"ret_{h}ms"
            purge = max(HORIZONS) * 1000
            tr_part = pd.concat([g1, g2[t2 + purge < v0]])[::TRAIN_STRIDE]
            val = g2[(t2 >= v0) & analysis.nonoverlap_mask(t2, h, panel.GRID_MS)]
            full = pd.concat([g1, g2])[::TRAIN_STRIDE]
            te = gt[analysis.nonoverlap_mask(gt["t_us"].to_numpy(), h, panel.GRID_MS)]
            preds = {}
            for name, cols in panel.feature_sets(h).items():
                alpha, _ = models.select_alpha(tr_part[cols].to_numpy(), tr_part[y].to_numpy(),
                                               val[cols].to_numpy(), val[y].to_numpy(), ALPHAS, analysis.oos_r2)
                mdl = models.fit_ridge(full[cols].to_numpy(), full[y].to_numpy(), alpha)
                preds[f"ridge {name}"] = (mdl.predict(te[cols].to_numpy()), json.dumps({"alpha": alpha}))
            cols = panel.feature_sets(h)["full"]
            scores = {}
            for i, params in enumerate(GBM_GRID):
                m = fit_gbm(tr_part[cols].to_numpy(), tr_part[y].to_numpy(), params)
                scores[i] = analysis.oos_r2(val[y].to_numpy(), m.predict(val[cols].to_numpy()))
            best = max(scores, key=lambda i: np.nan_to_num(scores[i], nan=-np.inf))
            m = fit_gbm(full[cols].to_numpy(), full[y].to_numpy(), GBM_GRID[best])
            preds["GBM full"] = (m.predict(te[cols].to_numpy()), json.dumps(GBM_GRID[best]))
            yt = te[y].to_numpy()
            for name, (p, hp) in preds.items():
                rows.append({"test_date": d_test.isoformat(), "horizon_ms": h, "model": name,
                             "oos_r2": analysis.oos_r2(yt, p), "corr": analysis.pearson(p, yt),
                             "n_test": int(np.isfinite(yt).sum()), "hyperparams": hp})
            print(f"[walk-forward] test {d_test} h={h}ms done", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage 3
def mean_se(x: pd.Series) -> tuple[float, float, int]:
    x = x.dropna()
    n = len(x)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"), n


def across_days(df: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    """Daily means first, then mean and s.e. across days."""
    daily = df.groupby(by + ["date"])[value].mean().reset_index()
    rows = []
    for key, grp in daily.groupby(by):
        m, se, n = mean_se(grp[value])
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,))) |
                    {"mean": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n_days": n})
    return pd.DataFrame(rows)


def sim_tables(sim: pd.DataFrame) -> dict[str, pd.DataFrame]:
    placed = sim[sim["status"] != lobsim.MISSED].copy()
    placed["filled"] = (placed["status"] == lobsim.FILLED).astype(float)
    fills = placed[placed["status"] == lobsim.FILLED].copy()
    t = {}
    # fill and miss rates by latency x queue model
    sim = sim.assign(missed=(sim["status"] == lobsim.MISSED).astype(float))
    fr = across_days(placed, ["latency_ms", "queue_model"], "filled").rename(columns={"mean": "fill_rate"})
    mr = across_days(sim, ["latency_ms", "queue_model"], "missed")[["latency_ms", "queue_model", "mean"]]
    t["fill_rates"] = fr.merge(mr.rename(columns={"mean": "miss_rate"}), on=["latency_ms", "queue_model"])
    # markouts (all fills) by latency x model x horizon
    mk_cols = [f"markout_{h}ms" for h in MARKOUT_MS]
    long = fills.melt(id_vars=["date", "latency_ms", "queue_model", "side", "obi", "q0", "fill_reason"], value_vars=mk_cols,
                      var_name="tau", value_name="markout_bps")
    long["tau_ms"] = long["tau"].str.extract(r"(\d+)").astype(int)
    t["markouts"] = across_days(long, ["latency_ms", "queue_model", "tau_ms"], "markout_bps")
    # OBI filter at default latency
    base = long[long["latency_ms"] == DEFAULT_LATENCY_MS].copy()
    base_pl = placed[placed["latency_ms"] == DEFAULT_LATENCY_MS].copy()
    rows, frs = [], []
    for th in OBI_THRESHOLDS:
        for label, cond in (("favourable", lambda d, th=th: d["side"] * d["obi"] > th),
                            ("unfavourable", lambda d, th=th: d["side"] * d["obi"] < -th)):
            sub = base[cond(base)]
            a = across_days(sub, ["queue_model", "tau_ms"], "markout_bps")
            a["filter"] = f"{label}, |OBI| > {th}" if th > 0 else f"{label} (sign only)"
            rows.append(a)
            f = across_days(base_pl[cond(base_pl)], ["queue_model"], "filled")
            f["filter"] = a["filter"].iloc[0]
            frs.append(f)
    a = across_days(base, ["queue_model", "tau_ms"], "markout_bps")
    a["filter"] = "none"
    rows.append(a)
    f = across_days(base_pl, ["queue_model"], "filled")
    f["filter"] = "none"
    frs.append(f)
    t["obi_filter_markouts"] = pd.concat(rows, ignore_index=True)
    t["obi_filter_fill_rates"] = pd.concat(frs, ignore_index=True).rename(columns={"mean": "fill_rate"})
    # queue position at join: within-day terciles of q0
    base = base.copy()
    base["q0_tercile"] = base.groupby(["date", "queue_model", "tau_ms"])["q0"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["short", "medium", "long"]))
    t["queue_position_markouts"] = across_days(base, ["queue_model", "q0_tercile", "tau_ms"], "markout_bps")
    # exploratory (not pre-registered): OBI side within queue-length terciles, to check whether the
    # H15 result is explained by queue length
    base["obi_side"] = np.where(base["side"] * base["obi"] > 0, "favourable", "unfavourable")
    t["obi_side_by_queue_tercile_markouts"] = across_days(
        base, ["queue_model", "q0_tercile", "obi_side", "tau_ms"], "markout_bps")
    t["obi_side_by_queue_tercile_q0_median"] = (base[base["tau_ms"] == 0].groupby(
        ["queue_model", "q0_tercile", "obi_side"], observed=True)["q0"].agg(["median", "size"]).reset_index()
        .rename(columns={"median": "q0_median", "size": "n_fills"}))
    # by fill mechanism (default latency)
    rs = long[long["latency_ms"] == DEFAULT_LATENCY_MS].copy()
    rs["fill_reason"] = rs["fill_reason"].map(lobsim.REASON_NAMES)
    t["fill_reason_markouts"] = across_days(rs, ["queue_model", "fill_reason", "tau_ms"], "markout_bps")
    share = fills[fills["latency_ms"] == DEFAULT_LATENCY_MS].assign(
        reason=lambda d: d["fill_reason"].map(lobsim.REASON_NAMES))
    t["fill_reason_shares"] = (share.groupby(["queue_model", "reason"]).size()
                               / share.groupby("queue_model").size()).rename("share").reset_index()
    # latency: within-day paired differences vs the lowest latency (removes day-level variation)
    lat0 = min(LATENCIES_MS)
    daily_fr = placed.groupby(["queue_model", "latency_ms", "date"])["filled"].mean().rename("value").reset_index()
    daily_fr["metric"] = "fill_rate"
    daily_mk = (long[long["tau_ms"].isin([1000, 5000])]
                .groupby(["queue_model", "tau_ms", "latency_ms", "date"])["markout_bps"].mean()
                .rename("value").reset_index())
    daily_mk["metric"] = "markout_" + daily_mk["tau_ms"].astype(str) + "ms_bps"
    daily = pd.concat([daily_fr, daily_mk.drop(columns="tau_ms")], ignore_index=True)
    ref = daily[daily["latency_ms"] == lat0].drop(columns="latency_ms").rename(columns={"value": "ref"})
    dd = daily[daily["latency_ms"] != lat0].merge(ref, on=["queue_model", "metric", "date"])
    dd["diff"] = dd["value"] - dd["ref"]
    lp = across_days(dd, ["queue_model", "metric", "latency_ms"], "diff")
    lp["n_days_negative"] = dd.groupby(["queue_model", "metric", "latency_ms"])["diff"].apply(
        lambda x: int((x < 0).sum())).values
    lp["comparison"] = f"latency L minus {lat0} ms (within day)"
    t["latency_paired_diffs"] = lp
    q0_bounds = base[base["tau_ms"] == 0].groupby(["queue_model", "q0_tercile"], observed=True)["q0"].median()
    t["queue_position_q0_median"] = q0_bounds.reset_index()
    return t


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    corr, sim, summaries = stage1(root, a.rebuild)
    corr.to_csv(out / "daily_correlations.csv", index=False, float_format="%.6g")
    summ = pd.DataFrame(summaries)
    summ["n_book_exact_duplicates_dropped"] = [b["n_duplicates"] for b in summ["book_cleaning"]]
    summ["n_trade_id_gaps"] = [v["n_id_gaps"] for v in summ["trade_validation"]]
    summ["n_trade_ids_missing"] = [v["n_missing_ids"] for v in summ["trade_validation"]]
    summ.drop(columns=["book_cleaning", "trade_validation"]).to_csv(
        out / "daily_summary.csv", index=False, float_format="%.6g")
    tabs = sim_tables(sim)
    for name, tab in tabs.items():
        tab.to_csv(out / f"sim_{name}.csv", index=False, float_format="%.6g")
    wf = stage2(root)
    wf.to_csv(out / "walkforward_r2.csv", index=False, float_format="%.6g")
    agg = across_days(wf.rename(columns={"test_date": "date"}).assign(dummy=0), ["horizon_ms", "model"], "oos_r2")
    pairs = []
    piv = wf.pivot_table(index=["test_date", "horizon_ms"], columns="model", values="oos_r2").reset_index()
    for lab, m1, m0 in (("ΔR² TFI: ridge OBI+OFI+TFI − ridge OBI+OFI", "ridge OBI+OFI+TFI", "ridge OBI+OFI"),
                        ("ΔR² GBM − ridge (full features)", "GBM full", "ridge full")):
        diff = piv.assign(diff=piv[m1] - piv[m0], date=piv["test_date"])
        dd = across_days(diff, ["horizon_ms"], "diff")
        dd["comparison"] = lab
        dd["n_days_positive"] = diff.groupby("horizon_ms")["diff"].apply(lambda x: int((x > 0).sum())).values
        pairs.append(dd)
    deltas = pd.concat(pairs, ignore_index=True)
    agg.to_csv(out / "walkforward_r2_summary.csv", index=False, float_format="%.6g")
    deltas.to_csv(out / "walkforward_deltas.csv", index=False, float_format="%.6g")

    note = (f"Data: data.binance.vision USD-M futures bookTicker + trades, BTCUSDT, first day of each month "
            f"{DAYS[0]:%Y-%m} … {DAYS[-1]:%Y-%m} ({len(DAYS)} days).")
    plots.plot_daily_lines(corr, out / "fig1_daily_correlations.png", note)
    plots.plot_markout_curves(tabs["markouts"], tabs["obi_filter_markouts"], out / "fig3_markouts.png", note
                              + f" Latency {DEFAULT_LATENCY_MS} ms for the right panel; orders rest {REST_MS} ms; "
                              "mean of daily means ± 1.96 s.e. across days.")
    plots.plot_ci_bars(tabs["queue_position_markouts"].query("tau_ms in (1000, 5000)").assign(
                           grp=lambda d: d["queue_model"] + ", τ=" + (d["tau_ms"] // 1000).astype(str) + " s").rename(
                           columns={"mean": "point", "q0_tercile": "queue ahead at join (within-day tercile)"}),
                       "queue ahead at join (within-day tercile)", "grp", out / "fig4_queue_position.png",
                       "Mean markout of fills (bps)\n± 1.96 s.e. across days",
                       "Markout of passive fills by queue position at join", note + f" Latency {DEFAULT_LATENCY_MS} ms.",
                       legend_kw={"loc": "lower left", "ncol": 2})
    plots.plot_ci_bars(agg.rename(columns={"mean": "point", "horizon_ms": "horizon (ms)"}), "horizon (ms)", "model",
                       out / "fig2_walkforward_r2.png", "OOS R² vs zero forecast\n(mean over test days ± 1.96 s.e.)",
                       "Walk-forward across days: train on 2 previous days, tune on the last 20% of the previous day",
                       note + " 8 test days.", legend_kw={"loc": "upper right"})
    plots.plot_latency_panel(tabs["fill_rates"], tabs["latency_paired_diffs"], out / "fig5_latency.png", note)

    meta = {"version": __version__, "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": __import__("sklearn").__version__,
            "numba": __import__("numba").__version__, "days": [str(d) for d in DAYS],
            "config": {"horizons_ms": HORIZONS, "latencies_ms": LATENCIES_MS, "default_latency_ms": DEFAULT_LATENCY_MS,
                       "decision_every_ms": DECISION_EVERY_MS, "rest_ms": REST_MS, "markout_ms": MARKOUT_MS,
                       "obi_thresholds": OBI_THRESHOLDS, "train_stride": TRAIN_STRIDE, "alphas": ALPHAS,
                       "gbm_grid": GBM_GRID, "gbm_fixed": GBM_FIXED, "val_fraction": VAL_FRACTION},
            "daily": summaries}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 30):
        print(pd.DataFrame(summaries).drop(columns=["book_cleaning", "trade_validation"]).to_string())
        print(corr.pivot_table(index=["feature", "horizon_ms"], columns="date", values="pred_corr").round(3).to_string())
        print(agg.round(4).to_string())
        print(deltas.round(4).to_string())
        for name, tab in tabs.items():
            print(name)
            print(tab.round(4).to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Phase 4 pipeline (see docs/phase4-plan.md).

Cross-section of nine Binance USD-M perpetuals by relative tick size, on the ten
Phase 3 days (first day of each month 2023-06 ... 2024-03, data.binance.vision, no key).

Stages:
  1  per symbol-day: panel (tick inferred), univariate statistics, passive-order
     simulation (L = 5 ms, both queue models), trades-vs-aggTrades id coverage;
     BTCUSDT also simulated with aggTrades. Cached under data/processed/phase4/<symbol>/
  2  walk-forward ridge per symbol (Phase 3 protocol)                    (H17)
  3  per symbol-day statistics, cross-sectional tests, figures         (H17-H21)

Usage:
    python scripts/run_phase4.py            # uses the cache when present
    python scripts/run_phase4.py --rebuild  # rebuild per-day caches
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

from qml import (  # noqa: E402
    __version__,
    analysis,
    binance_archive,
    data,
    labels,
    lobsim,
    models,
    panel,
    plots,
    trades,
    xsection,
)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT"]
DAYS = [dt.date(2023, m, 1) for m in range(6, 13)] + [dt.date(2024, m, 1) for m in (1, 2, 3)]
HORIZONS = panel.HORIZONS_MS
LATENCY_MS = 5
QUEUE_MODELS = {"pessimistic": lobsim.PESSIMISTIC, "proportional": lobsim.PROPORTIONAL}
DECISION_EVERY_MS = 1000
REST_MS = 1000
MARKOUT_MS = (0, 100, 1000, 5000, 30000)
TRAIN_STRIDE = 5
ALPHAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
VAL_FRACTION = 0.2
RIDGE_SETS = ("OBI+OFI", "full")
AGG_ROBUSTNESS_SYMBOL = "BTCUSDT"
LARGE_TICK_BPS = 2.0  # H18: markout must be positive for symbols with mean relative tick >= this


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase4"))
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--symbols", nargs="*", default=SYMBOLS, help="subset, for debugging only")
    return p.parse_args()


# ----------------------------------------------------------------------------- stage 1
def simulate_day(d: panel.Day, tr: pd.DataFrame) -> pd.DataFrame:
    """Phase 3 simulator at one latency; ``tr`` is the trade stream used for matching."""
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
        "spread_ticks": np.repeat(np.rint(book["spread"].to_numpy()[i] / d.tick), 2),
    })
    base["price"] = np.where(base["side"] > 0, np.repeat(book["bid_price"].to_numpy()[i], 2),
                             np.repeat(book["ask_price"].to_numpy()[i], 2))
    mkt = lobsim.Market.from_frames(book, tr)
    end = int(ex_t[-1])
    arrive = base["t_us"].to_numpy() + LATENCY_MS * 1000
    out = []
    for mname, model in QUEUE_MODELS.items():
        r = lobsim.simulate(mkt, arrive, arrive + REST_MS * 1000, base["side"].to_numpy(),
                            base["price"].to_numpy(), model=model, tick=d.tick)
        mk = lobsim.markouts(ex_t, book["mid"].to_numpy(), r["fill_t_us"].to_numpy(),
                             base["side"].to_numpy(), base["price"].to_numpy(), MARKOUT_MS, end)
        df = pd.concat([base, r, mk], axis=1)
        df["queue_model"] = mname
        out.append(df)
    return pd.concat(out, ignore_index=True)


def daily_correlations(g: pd.DataFrame) -> list[dict]:
    rows = []
    for h in HORIZONS:
        s = g[analysis.nonoverlap_mask(g["t_us"].to_numpy(), h, panel.GRID_MS)]
        y = s[f"ret_{h}ms"].to_numpy()
        for name, col in (("OBI", "obi"), ("OFI", f"ofi_{h}ms"), ("TFI", f"tfi_{h}ms")):
            x = s[col].to_numpy()
            hr, n = analysis.hit_rate(x, y)
            rows.append({"feature": name, "horizon_ms": h, "pred_corr": analysis.pearson(x, y),
                         "hit_rate": hr, "n_hit": n, "n": int(np.isfinite(y).sum())})
    return rows


def build_symbol_day(symbol: str, day: dt.date, root: Path, cache: Path) -> None:
    d = panel.build_day(day, root, symbol, tick=None)
    data.write_parquet(d.grid, cache / f"grid_{day}.parquet")
    data.write_parquet(simulate_day(d, d.trades), cache / f"sim_{day}.parquet")
    apath = binance_archive.download("futures/um", "aggTrades", symbol, day, root)
    agg, arep = trades.validate_trades(binance_archive.load_futures_aggtrades(apath))
    cov = trades.id_gap_coverage(d.trades, agg)
    if symbol == AGG_ROBUSTNESS_SYMBOL:
        data.write_parquet(simulate_day(d, agg), cache / f"sim_agg_{day}.parquet")
    g = d.grid
    summary = d.summary | {
        "symbol": symbol, "tick": d.tick,
        "rel_tick_bps": d.tick / d.summary["mean_mid"] * 1e4,
        "half_spread_bps_mean": float(np.nanmean(g["spread"].to_numpy() / 2 / g["mid"].to_numpy() * 1e4)),
        "median_trade_qty": float(d.trades["qty"].median()),
        "aggtrades_sha256": binance_archive.sha256(apath),
        "aggtrades_validation": arep.to_dict(), "id_coverage": cov,
        "correlations": daily_correlations(g),
    }
    (cache / f"summary_{day}.json").write_text(json.dumps(summary, indent=1, default=str))


def stage1(root: Path, symbols: list[str], rebuild: bool) -> None:
    for symbol in symbols:
        cache = root / "processed" / "phase4" / symbol
        cache.mkdir(parents=True, exist_ok=True)
        for day in DAYS:
            need = [cache / f"grid_{day}.parquet", cache / f"sim_{day}.parquet", cache / f"summary_{day}.json"]
            if symbol == AGG_ROBUSTNESS_SYMBOL:
                need.append(cache / f"sim_agg_{day}.parquet")
            if rebuild or not all(p.exists() for p in need):
                print(f"[{symbol} {day}] building", flush=True)
                build_symbol_day(symbol, day, root, cache)
                gc.collect()


# ----------------------------------------------------------------------------- stage 2
def walk_forward(root: Path, symbol: str) -> pd.DataFrame:
    cache = root / "processed" / "phase4" / symbol
    cols = sorted({"t_us"} | {c for h in HORIZONS for s in RIDGE_SETS for c in panel.feature_sets(h)[s]}
                  | {f"ret_{h}ms" for h in HORIZONS})
    grids = {day: pd.read_parquet(cache / f"grid_{day}.parquet", columns=cols) for day in DAYS}
    rows = []
    for k in range(2, len(DAYS)):
        g1, g2, gt = grids[DAYS[k - 2]], grids[DAYS[k - 1]], grids[DAYS[k]]
        t2 = g2["t_us"].to_numpy()
        v0 = t2[0] + (1 - VAL_FRACTION) * (t2[-1] - t2[0])
        purge = max(HORIZONS) * 1000
        tr_part = pd.concat([g1, g2[t2 + purge < v0]])[::TRAIN_STRIDE]
        full = pd.concat([g1, g2])[::TRAIN_STRIDE]
        for h in HORIZONS:
            y = f"ret_{h}ms"
            val = g2[(t2 >= v0) & analysis.nonoverlap_mask(t2, h, panel.GRID_MS)]
            te = gt[analysis.nonoverlap_mask(gt["t_us"].to_numpy(), h, panel.GRID_MS)]
            yt = te[y].to_numpy()
            for name in RIDGE_SETS:
                fc = panel.feature_sets(h)[name]
                alpha, _ = models.select_alpha(tr_part[fc].to_numpy(), tr_part[y].to_numpy(),
                                               val[fc].to_numpy(), val[y].to_numpy(), ALPHAS, analysis.oos_r2)
                p = models.fit_ridge(full[fc].to_numpy(), full[y].to_numpy(), alpha).predict(te[fc].to_numpy())
                rows.append({"symbol": symbol, "test_date": DAYS[k].isoformat(), "horizon_ms": h,
                             "model": f"ridge {name}", "oos_r2": analysis.oos_r2(yt, p),
                             "n_test": int(np.isfinite(yt).sum()), "alpha": alpha})
    print(f"[walk-forward] {symbol} done", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage 3
MK = [f"markout_{t}ms" for t in MARKOUT_MS]


def sim_day_stats(sim: pd.DataFrame, median_trade_qty: float) -> tuple[list[dict], list[dict]]:
    """Per queue model: fill/miss rates, mean markouts of fills, queue sizes, regression."""
    stats, regs = [], []
    for qm, s in sim.groupby("queue_model", sort=False):
        placed = s[s["status"] != lobsim.MISSED]
        fills = placed[placed["status"] == lobsim.FILLED]
        row = {"queue_model": qm, "n_decisions": len(s), "miss_rate": float((s["status"] == lobsim.MISSED).mean()),
               "fill_rate": float((placed["status"] == lobsim.FILLED).mean()), "n_fills": len(fills),
               "q0_median": float(placed["q0"].median()),
               "queue_to_trade": float(placed["q0"].median() / median_trade_qty)}
        row |= {c: float(fills[c].mean()) for c in MK}
        # exploratory: 1 s markout of fills in the shortest / longest within-day tercile of queue at join
        if len(fills) >= 30:
            terc = pd.qcut(fills["q0"].rank(method="first"), 3, labels=["short", "medium", "long"])
            m = fills.groupby(terc, observed=True)["markout_1000ms"].mean()
            row |= {"markout_1000ms_short_queue": float(m["short"]), "markout_1000ms_long_queue": float(m["long"])}
        stats.append(row)
        r = xsection.markout_regression(fills, median_trade_qty)
        if r is not None:
            regs.append({"queue_model": qm} | r)
    return stats, regs


def across_days(df: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=False):
        m, se, n = xsection.mean_se(g[value])
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)))
                    | {"value": value, "mean": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n_days": n})
    return pd.DataFrame(rows)


def load_stats(root: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Read the per symbol-day caches one file at a time and reduce them to daily statistics."""
    out = {k: [] for k in ("meta", "sim", "corr", "reg", "cov", "agg")}
    for symbol in symbols:
        cache = root / "processed" / "phase4" / symbol
        for day in DAYS:
            meta = json.loads((cache / f"summary_{day}.json").read_text())
            key = {"symbol": symbol, "date": day.isoformat()}
            out["corr"] += [key | c for c in meta.pop("correlations")]
            out["cov"].append(key | meta.pop("id_coverage") | {"n_trades": meta["n_trades"]})
            bc, tv, av = meta.pop("book_cleaning"), meta.pop("trade_validation"), meta.pop("aggtrades_validation")
            meta |= {f"book_{k}": v for k, v in bc.items() if isinstance(v, (int, float))}
            meta |= {f"trades_{k}": v for k, v in tv.items()} | {f"aggtrades_{k}": v for k, v in av.items()}
            meta.pop("date")
            meta.pop("symbol")
            out["meta"].append(key | meta)
            st, rg = sim_day_stats(pd.read_parquet(cache / f"sim_{day}.parquet"), meta["median_trade_qty"])
            out["sim"] += [key | {"rel_tick_bps": meta["rel_tick_bps"]} | s for s in st]
            out["reg"] += [key | r for r in rg]
            agg_path = cache / f"sim_agg_{day}.parquet"
            if agg_path.exists():
                st_a, _ = sim_day_stats(pd.read_parquet(agg_path), meta["median_trade_qty"])
                for x, y in zip(st, st_a):
                    out["agg"].append(key | {"queue_model": x["queue_model"], "fill_rate_trades": x["fill_rate"],
                                             "fill_rate_aggtrades": y["fill_rate"]}
                                      | {f"{c}_trades": x[c] for c in MK} | {f"{c}_aggtrades": y[c] for c in MK})
    return {k: pd.DataFrame(v) for k, v in out.items()}


def xs_test(sym: pd.DataFrame, daily: pd.DataFrame, value: str, alternative: str, label: str, hyp: str) -> dict:
    """Primary: exact Spearman across symbol means. Secondary: per-day Spearman across symbols."""
    rho, p = xsection.spearman_exact(sym["rel_tick_bps"].to_numpy(), sym[value].to_numpy(), alternative)
    per_day = [analysis.spearman(g["rel_tick_bps"].to_numpy(), g[value].to_numpy())
               for _, g in daily.groupby("date")]
    m, se, n = xsection.mean_se(per_day)
    sign = 1 if alternative == "greater" else -1
    return {"hypothesis": hyp, "test": label, "alternative": alternative, "n_symbols": len(sym),
            "spearman_symbol_means": rho, "p_exact_one_sided": p, "supported_at_0.05": bool(p < 0.05),
            "per_day_spearman_mean": m, "per_day_spearman_lo": m - 1.96 * se, "per_day_spearman_hi": m + 1.96 * se,
            "n_days": n, "n_days_in_predicted_direction": int(np.sum(sign * np.array(per_day) > 0))}


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stage1(root, a.symbols, a.rebuild)
    wf = pd.concat([walk_forward(root, s) for s in a.symbols], ignore_index=True)
    st = load_stats(root, a.symbols)
    meta_daily, sim_daily, corr, regs, cov, aggrob = (st[k] for k in ("meta", "sim", "corr", "reg", "cov", "agg"))

    # ---- per symbol-day table (one row per symbol-day; markouts for both queue models)
    wide = sim_daily.pivot_table(index=["symbol", "date"], columns="queue_model",
                                 values=["fill_rate", "miss_rate", "n_fills", "markout_1000ms", "markout_5000ms",
                                         "markout_1000ms_short_queue", "markout_1000ms_long_queue"])
    wide.columns = [f"{v}_{qm}" for v, qm in wide.columns]
    qtt = sim_daily[sim_daily.queue_model == "pessimistic"][["symbol", "date", "q0_median", "queue_to_trade"]]
    obi = corr[corr.feature == "OBI"].pivot_table(index=["symbol", "date"], columns="horizon_ms", values="pred_corr")
    obi.columns = [f"obi_corr_{h}ms" for h in obi.columns]
    # exploratory: OBI sign hit rate among non-zero moves, and the share of 100 ms windows with a move
    c100 = corr[(corr.feature == "OBI") & (corr.horizon_ms == 100)].assign(
        move_share_100ms=lambda d: d["n_hit"] / d["n"])[["symbol", "date", "hit_rate", "move_share_100ms"]]
    sd = (meta_daily.merge(wide.reset_index(), on=["symbol", "date"]).merge(qtt, on=["symbol", "date"])
          .merge(obi.reset_index(), on=["symbol", "date"])
          .merge(c100.rename(columns={"hit_rate": "obi_hit_rate_100ms"}), on=["symbol", "date"])
          .merge(cov[["symbol", "date", "agg_qty_total"]], on=["symbol", "date"]))
    # exploratory: queue at the touch in seconds of one-sided traded volume
    sd["queue_seconds"] = sd["q0_median"] / (sd["agg_qty_total"] / 86_400 / 2)
    wf_day = wf[(wf.model == "ridge OBI+OFI") & (wf.horizon_ms == 100)][["symbol", "test_date", "oos_r2"]]
    sd = sd.merge(wf_day.rename(columns={"test_date": "date", "oos_r2": "wf_r2_obi_ofi_100ms"}),
                  on=["symbol", "date"], how="left")
    sd.to_csv(out / "symbol_day_summary.csv", index=False, float_format="%.6g")

    # ---- per symbol: means across days
    stat_cols = ["rel_tick_bps", "tick", "mean_mid", "half_spread_bps_mean", "spread_1tick_share",
                 "obi_corr_100ms", "obi_corr_500ms", "obi_corr_1000ms", "obi_corr_5000ms", "wf_r2_obi_ofi_100ms",
                 "fill_rate_pessimistic", "fill_rate_proportional", "markout_1000ms_pessimistic",
                 "markout_1000ms_proportional", "markout_5000ms_pessimistic", "markout_5000ms_proportional",
                 "queue_to_trade", "n_book_updates", "n_trades",
                 "obi_hit_rate_100ms", "move_share_100ms", "queue_seconds",
                 "markout_1000ms_short_queue_proportional", "markout_1000ms_long_queue_proportional"]
    rows = []
    for symbol, g in sd.groupby("symbol", sort=False):
        r = {"symbol": symbol}
        for c in stat_cols:
            m, se, n = xsection.mean_se(g[c])
            r |= {c: m, f"{c}_se": se}
        rows.append(r)
    sym = pd.DataFrame(rows).sort_values("rel_tick_bps").reset_index(drop=True)
    sym.to_csv(out / "symbol_summary.csv", index=False, float_format="%.6g")

    # ---- walk-forward
    wf.to_csv(out / "walkforward_r2.csv", index=False, float_format="%.6g")
    wfs = across_days(wf.rename(columns={"test_date": "date"}), ["symbol", "model", "horizon_ms"], "oos_r2")
    wfs.to_csv(out / "walkforward_r2_summary.csv", index=False, float_format="%.6g")

    # ---- markouts by symbol, all horizons (for the figure)
    mk = pd.concat([across_days(sim_daily, ["symbol", "queue_model"], c).assign(tau_ms=t)
                    for c, t in zip(MK, MARKOUT_MS)], ignore_index=True)
    mk.to_csv(out / "markouts_by_symbol.csv", index=False, float_format="%.6g")

    # ---- cross-sectional tests (pre-registered)
    tests = [
        xs_test(sym, sd, "obi_corr_100ms", "greater", "rel tick vs OBI predictive corr, 100 ms", "H17"),
        xs_test(sym, sd, "obi_corr_1000ms", "greater", "rel tick vs OBI predictive corr, 1 s", "H17"),
        xs_test(sym, sd.dropna(subset=["wf_r2_obi_ofi_100ms"]), "wf_r2_obi_ofi_100ms", "greater",
                "rel tick vs walk-forward OOS R² ridge OBI+OFI, 100 ms", "H17"),
        xs_test(sym, sd, "markout_1000ms_pessimistic", "greater", "rel tick vs markout τ=1 s, pessimistic", "H18"),
        xs_test(sym, sd, "markout_1000ms_proportional", "greater", "rel tick vs markout τ=1 s, proportional", "H18"),
        xs_test(sym, sd, "queue_to_trade", "greater", "rel tick vs queue-to-trade ratio", "H19"),
        xs_test(sym, sd, "fill_rate_pessimistic", "less", "rel tick vs fill rate, pessimistic", "H19"),
    ]
    pd.DataFrame(tests).to_csv(out / "xsection_tests.csv", index=False, float_format="%.6g")
    explo = [  # added after seeing the H17/H19 results; not pre-registered
        xs_test(sym, sd, "obi_hit_rate_100ms", "greater", "rel tick vs OBI hit rate on non-zero moves, 100 ms",
                "exploratory"),
        xs_test(sym, sd, "queue_seconds", "greater", "rel tick vs queue at touch in seconds of traded volume",
                "exploratory"),
        xs_test(sym, sd, "markout_1000ms_short_queue_proportional", "greater",
                "rel tick vs markout τ=1 s of short-queue fills, proportional", "exploratory"),
    ]
    pd.DataFrame(explo).to_csv(out / "xsection_exploratory.csv", index=False, float_format="%.6g")
    large = sym[sym["rel_tick_bps"] >= LARGE_TICK_BPS]
    pos = [{"symbol": r.symbol, "rel_tick_bps": r.rel_tick_bps, "mean": r.markout_1000ms_proportional,
            "lo": r.markout_1000ms_proportional - 1.96 * r.markout_1000ms_proportional_se,
            "hi": r.markout_1000ms_proportional + 1.96 * r.markout_1000ms_proportional_se}
           for r in large.itertuples()]
    pd.DataFrame(pos, columns=["symbol", "rel_tick_bps", "mean", "lo", "hi"]).to_csv(
        out / "h18_large_tick_markouts.csv", index=False, float_format="%.6g")

    # ---- markout regressions (H20)
    regs.to_csv(out / "markout_regression_daily.csv", index=False, float_format="%.6g")
    rs = pd.concat([across_days(regs, ["symbol", "queue_model"], c) for c in ("side_obi", "log_queue", "side")],
                   ignore_index=True)
    rs.to_csv(out / "markout_regression_summary.csv", index=False, float_format="%.6g")

    # ---- trade-id coverage and aggTrades robustness (H21)
    cov.to_csv(out / "trade_id_coverage_daily.csv", index=False, float_format="%.6g")
    cs = cov.groupby("symbol", sort=False)[["n_trade_ids_missing", "n_missing_covered_by_aggtrades",
                                            "n_ids_not_covered_by_aggtrades", "agg_qty_minus_trades_qty",
                                            "agg_qty_total", "n_trades"]].sum().reset_index()
    tot = cs.drop(columns="symbol").sum()
    cs = pd.concat([cs, pd.DataFrame([{"symbol": "ALL"} | tot.to_dict()])], ignore_index=True)
    cs["share_missing_covered"] = cs["n_missing_covered_by_aggtrades"] / cs["n_trade_ids_missing"].replace(0, np.nan)
    cs["agg_excess_qty_share"] = cs["agg_qty_minus_trades_qty"] / cs["agg_qty_total"]
    cs.to_csv(out / "trade_id_coverage_summary.csv", index=False, float_format="%.6g")
    if len(aggrob):
        aggrob.to_csv(out / "aggtrades_robustness_daily.csv", index=False, float_format="%.6g")
        rows = []
        for c in ["fill_rate"] + MK:
            d = aggrob.assign(diff=aggrob[f"{c}_aggtrades"] - aggrob[f"{c}_trades"])
            rows.append(across_days(d, ["symbol", "queue_model"], "diff").assign(metric=c))
        pd.concat(rows, ignore_index=True).to_csv(out / "aggtrades_robustness_summary.csv", index=False,
                                                  float_format="%.6g")

    # ---- figures
    note = (f"Data: data.binance.vision USD-M futures bookTicker + trades, {len(a.symbols)} symbols, first day of "
            f"each month {DAYS[0]:%Y-%m} … {DAYS[-1]:%Y-%m}. Points: symbol means over 10 days ± 1.96 s.e.")
    plots.plot_symbol_scatter(sym, [("obi_corr_100ms", "OBI predictive corr, 100 ms"),
                                    ("obi_corr_1000ms", "OBI predictive corr, 1 s"),
                                    ("wf_r2_obi_ofi_100ms", "Walk-forward OOS R², ridge OBI+OFI, 100 ms")],
                              out / "fig1_tick_vs_predictability.png", note)
    plots.plot_symbol_scatter(sym, [("markout_1000ms_pessimistic", "Markout τ = 1 s, pessimistic (bps)"),
                                    ("markout_1000ms_proportional", "Markout τ = 1 s, proportional (bps)"),
                                    ("half_spread_bps_mean", "Mean half spread (bps)")],
                              out / "fig2_tick_vs_markouts.png", note + " Latency 5 ms.", zero_line=True)
    plots.plot_symbol_scatter(sym, [("fill_rate_pessimistic", "Fill rate within 1 s, pessimistic"),
                                    ("queue_to_trade", "Queue at touch / median trade size"),
                                    ("queue_seconds", "Queue at touch, seconds of volume (exploratory)")],
                              out / "fig3_tick_vs_queues.png", note, logy=[False, True, True])
    plots.plot_markouts_by_symbol(mk[mk.queue_model == "proportional"], sym, out / "fig4_markout_curves.png",
                                  note.split(" Points:")[0]
                                  + "\nLines: symbol means over 10 days. Proportional queue model, latency 5 ms.")
    plots.plot_regression_coefs(rs, sym["symbol"].tolist(), out / "fig5_markout_regression.png",
                                note.replace("Points: symbol means over 10 days", "Mean of daily OLS coefficients")
                                + " Fills at latency 5 ms; y = markout τ = 1 s (bps).")

    meta = {"version": __version__, "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "numba": __import__("numba").__version__,
            "symbols": a.symbols, "days": [str(d) for d in DAYS],
            "config": {"horizons_ms": HORIZONS, "latency_ms": LATENCY_MS, "decision_every_ms": DECISION_EVERY_MS,
                       "rest_ms": REST_MS, "markout_ms": MARKOUT_MS, "train_stride": TRAIN_STRIDE,
                       "alphas": ALPHAS, "val_fraction": VAL_FRACTION, "ridge_sets": RIDGE_SETS,
                       "large_tick_bps": LARGE_TICK_BPS}}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1))
    print(pd.DataFrame(tests).to_string())


if __name__ == "__main__":
    main()

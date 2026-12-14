#!/usr/bin/env python3
"""Phase 7 pipeline (see docs/phase7-plan.md): two-sided quoting on L1.

Panel: the Phase 4 symbols and days; no new download.

Stages:
  0  the Phase 4 per-day cache (grid + simulated random orders) is built if missing
  1  per symbol: walk-forward 100 ms ridge forecasts (Phase 4 ``full``) on the test
     days, with withdrawal thresholds from the previous day's predictions
  2  per symbol-day: schedule-mode check against the Phase 4 simulation, then the
     quoting runs (S0, S1, oracle × latency × queue model × inventory limit)
  3  tables, hypothesis checks, figures

Usage:
    python scripts/run_phase7.py            # uses the caches when present
    python scripts/run_phase7.py --rebuild  # rebuild the Phase 7 caches
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from qml import (  # noqa: E402
    __version__,
    analysis,
    data,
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
QUEUE_MODELS = phase4.QUEUE_MODELS
TRAIN_STRIDE, ALPHAS, VAL_FRACTION = phase4.TRAIN_STRIDE, phase4.ALPHAS, phase4.VAL_FRACTION
H_MS = 100
LATENCIES_MS = (1, 5, 20, 50)
PRIMARY_L = 5
LIMIT = 5
LIMITS_SECONDARY = (1, 20)
Q_PRIMARY = 0.2
Q_SECONDARY = (0.1, 0.3)
MIN_FILLS = 20
CHECK_REST_US = phase4.REST_MS * 1000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase7"))
    p.add_argument("--symbols", nargs="*", default=SYMBOLS)
    p.add_argument("--rebuild", action="store_true")
    return p.parse_args()


# ----------------------------------------------------------------------------- stage 1
def forecasts(root: Path, symbol: str, rebuild: bool) -> list[dict]:
    """Walk-forward ridge (Phase 4 ``full``, h = 100 ms) predictions on every grid point of each
    test day, plus the previous day's prediction quantiles used as withdrawal thresholds."""
    cache = root / "processed" / "phase7" / symbol
    cache.mkdir(parents=True, exist_ok=True)
    f_meta = cache / "forecasts.json"
    if f_meta.exists() and not rebuild and all((cache / f"signal_{d}.parquet").exists() for d in TEST_DAYS):
        return json.loads(f_meta.read_text())
    # the forecasts are (re)built: per-day runs that used earlier forecasts are no longer valid
    for d in TEST_DAYS:
        for f in (cache / f"runs_{d}.parquet", cache / f"meta_{d}.json", cache / f"explore_{d}.parquet"):
            f.unlink(missing_ok=True)
    y = f"ret_{H_MS}ms"
    fc = panel.feature_sets(H_MS)["full"]
    cache4 = root / "processed" / "phase4" / symbol
    grids = {day: pd.read_parquet(cache4 / f"grid_{day}.parquet", columns=sorted({"t_us", y} | set(fc)))
             for day in DAYS}
    rows = []
    for k in range(2, len(DAYS)):
        g1, g2, gt = grids[DAYS[k - 2]], grids[DAYS[k - 1]], grids[DAYS[k]]
        t2 = g2["t_us"].to_numpy()
        v0 = t2[0] + (1 - VAL_FRACTION) * (t2[-1] - t2[0])
        purge = max(panel.HORIZONS_MS) * 1000
        tr_part = pd.concat([g1, g2[t2 + purge < v0]])[::TRAIN_STRIDE]
        full = pd.concat([g1, g2])[::TRAIN_STRIDE]
        val = g2[(t2 >= v0) & analysis.nonoverlap_mask(t2, H_MS, GRID_MS)]
        alpha, _ = models.select_alpha(tr_part[fc].to_numpy(), tr_part[y].to_numpy(), val[fc].to_numpy(),
                                       val[y].to_numpy(), ALPHAS, analysis.oos_r2)
        mdl = models.fit_ridge(full[fc].to_numpy(), full[y].to_numpy(), alpha)
        p_prev = mdl.predict(g2[fc].to_numpy())
        p_test = mdl.predict(gt[fc].to_numpy())
        tt = gt["t_us"].to_numpy()
        m = analysis.nonoverlap_mask(tt, H_MS, GRID_MS)
        row = {"symbol": symbol, "test_date": DAYS[k].isoformat(), "alpha": alpha,
               "oos_r2_100ms": analysis.oos_r2(gt[y].to_numpy()[m], p_test[m]),
               "share_pred_finite": float(np.isfinite(p_test).mean())}
        for q in (Q_PRIMARY, *Q_SECONDARY):
            row[f"theta_lo_q{q:g}"] = float(np.nanquantile(p_prev, q))
            row[f"theta_hi_q{q:g}"] = float(np.nanquantile(p_prev, 1 - q))
        rows.append(row)
        data.write_parquet(pd.DataFrame({"t_us": tt, "pred": p_test, "ret": gt[y].to_numpy()}),
                           cache / f"signal_{DAYS[k]}.parquet")
    f_meta.write_text(json.dumps(rows, indent=1))
    del grids
    gc.collect()
    print(f"[forecasts] {symbol} done", flush=True)
    return rows


# ----------------------------------------------------------------------------- stage 2
def schedule_check(mkt: lobsim.Market, sim4: pd.DataFrame, tick: float) -> list[dict]:
    """Engine in schedule mode vs the Phase 4 random-order simulation (same decisions)."""
    rows = []
    for mname, model in QUEUE_MODELS.items():
        s = sim4[sim4.queue_model == mname].reset_index(drop=True)
        if not (np.array_equal(s["side"].to_numpy()[0::2], np.ones(len(s) // 2))
                and np.array_equal(s["side"].to_numpy()[1::2], -np.ones(len(s) // 2))):
            raise RuntimeError("Phase 4 simulation rows are not bid/ask pairs")
        dec = s["t_us"].to_numpy()[0::2]
        r = mm.simulate_quotes(mkt, dec, s["price"].to_numpy()[0::2], s["price"].to_numpy()[1::2],
                               phase4.LATENCY_MS * 1000, limit=10**9, model=model, tick=tick,
                               always_replace=True, rest_us=CHECK_REST_US,
                               t_end=int(max(dec[-1] + phase4.LATENCY_MS * 1000 + CHECK_REST_US, mkt.book_t[-1],
                                             mkt.trade_t[-1])))
        o = r.orders
        st = np.select([o.status == mm.FILLED, o.status == mm.MISSED], [lobsim.FILLED, lobsim.MISSED],
                       lobsim.UNFILLED)
        ref = s["status"].to_numpy()
        f = (st == lobsim.FILLED) & (ref == lobsim.FILLED)
        rows.append({"queue_model": mname, "n_orders": len(s), "n_orders_engine": len(o),
                     "status_mismatches": int((st != ref).sum()),
                     "fill_time_mismatches": int((o["fill_t_us"].to_numpy()[f] != s["fill_t_us"].to_numpy()[f]).sum()),
                     "n_filled": int(f.sum())})
    return rows


def run_day(symbol: str, day, root: Path, fc_row: dict | None) -> tuple[list[dict], dict]:
    book, tr, info = panel.load_day(day, root, symbol, tick=None)
    tick = info["tick"]
    mkt = lobsim.Market.from_frames(book, tr)
    cache4 = root / "processed" / "phase4" / symbol
    sim4 = pd.read_parquet(cache4 / f"sim_{day}.parquet", columns=["t_us", "side", "price", "status",
                                                                     "fill_t_us", "queue_model"])
    check = schedule_check(mkt, sim4, tick)
    del sim4
    grid_t = pd.read_parquet(cache4 / f"grid_{day}.parquet", columns=["t_us"])["t_us"].to_numpy()
    g0, g1 = int(grid_t[0]), int(grid_t[-1])
    obs = book["local_timestamp"].to_numpy()
    sel = (obs >= g0) & (obs <= g1)
    dec_t = obs[sel]
    dec_bid = book["bid_price"].to_numpy()[sel]
    dec_ask = book["ask_price"].to_numpy()[sel]
    book_t = mkt.book_t
    mid = (mkt.bid + mkt.ask) / 2
    p0 = float(mid[np.searchsorted(book_t, g0, side="right") - 1])
    del book, tr
    gc.collect()

    sig = None
    if fc_row is not None:
        sig = pd.read_parquet(root / "processed" / "phase7" / symbol / f"signal_{day}.parquet")

    def one(strategy: str, lat: int, mname: str, limit: int, q: float | None) -> dict:
        kw = {}
        if strategy == "S1":
            pred = sig["pred"].to_numpy()
            kw = dict(sig_t=sig["t_us"].to_numpy(), withdraw_bid=pred < fc_row[f"theta_lo_q{q:g}"],
                      withdraw_ask=pred > fc_row[f"theta_hi_q{q:g}"])
        elif strategy == "oracle":
            ret = sig["ret"].to_numpy()
            kw = dict(sig_t=sig["t_us"].to_numpy(), withdraw_bid=ret < 0, withdraw_ask=ret > 0)
        r = mm.simulate_quotes(mkt, dec_t, dec_bid, dec_ask, lat * 1000, limit, QUEUE_MODELS[mname], tick,
                               t_end=g1, **kw)
        f = r.fills
        d = mm.decompose(book_t, mid, f["fill_t_us"].to_numpy(), f["side"].to_numpy(), f["price"].to_numpy(),
                         p0, g1)
        stale = f["stale"].to_numpy()
        reason = f["fill_reason"].to_numpy()
        row = {"symbol": symbol, "date": day.isoformat(), "strategy": strategy, "latency_ms": lat,
               "queue_model": mname, "limit": limit, "quantile": q if q is not None else np.nan,
               "n_fills": len(f), "n_bid_fills": int((f["side"] > 0).sum()),
               "pnl_day": d["pnl"].sum(), "spread_day": d["spread"].sum(), "adverse_day": d["adverse"].sum(),
               "holding_day": d["holding"].sum(), "pnl_stale_day": d["pnl"].to_numpy()[stale].sum(),
               "n_fill_queue": int((reason == lobsim.REASON_QUEUE).sum()),
               "n_fill_through": int((reason == lobsim.REASON_TRADE_THROUGH).sum()),
               "n_fill_opposite": int((reason == lobsim.REASON_OPPOSITE_TOUCH).sum())}
        return row | r.stats

    rows = []
    for mname in QUEUE_MODELS:
        for lat in LATENCIES_MS:
            rows.append(one("S0", lat, mname, LIMIT, None))
        for lim in LIMITS_SECONDARY:
            rows.append(one("S0", PRIMARY_L, mname, lim, None))
        if sig is not None:
            for lat in LATENCIES_MS:
                rows.append(one("S1", lat, mname, LIMIT, Q_PRIMARY))
            for lim in LIMITS_SECONDARY:
                rows.append(one("S1", PRIMARY_L, mname, lim, Q_PRIMARY))
            for q in Q_SECONDARY:
                rows.append(one("S1", PRIMARY_L, mname, LIMIT, q))
            rows.append(one("oracle", PRIMARY_L, mname, LIMIT, None))
    meta = {"symbol": symbol, "date": day.isoformat(), "tick": tick, "p0": p0, "window_start_us": g0,
            "window_end_us": g1, "n_decisions": int(len(dec_t)), "schedule_check": check,
            "bookticker_sha256": info["bookticker_sha256"], "trades_sha256": info["trades_sha256"]}
    return rows, meta


def mean_log(q: np.ndarray, scale: float) -> float:
    """Mean of log(q / scale) over positive, finite q; NaN if there are none."""
    q = q[np.isfinite(q) & (q > 0)]
    return float(np.log(q / scale).mean()) if len(q) else float("nan")


def explore_day(symbol: str, day, root: Path, fc_row: dict) -> list[dict]:
    """Exploratory (not pre-registered): why does the forecast filter not improve PnL per fill?
    S0, S1 and S1-keep (a withdrawal only stops new orders; a resting order is kept), L = 5 ms,
    with the queue ahead at join of filled and placed orders."""
    book, tr, info = panel.load_day(day, root, symbol, tick=None)
    tick = info["tick"]
    med_qty = float(tr["qty"].median())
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
    sig = pd.read_parquet(root / "processed" / "phase7" / symbol / f"signal_{day}.parquet")
    pred = sig["pred"].to_numpy()
    wkw = dict(sig_t=sig["t_us"].to_numpy(), withdraw_bid=pred < fc_row[f"theta_lo_q{Q_PRIMARY:g}"],
               withdraw_ask=pred > fc_row[f"theta_hi_q{Q_PRIMARY:g}"])
    rows = []
    for mname, model in QUEUE_MODELS.items():
        for strategy, kw in (("S0", {}), ("S1", wkw), ("S1-keep", wkw | {"keep_on_withdraw": True})):
            r = mm.simulate_quotes(mkt, dec_t, dec_bid, dec_ask, PRIMARY_L * 1000, LIMIT, model, tick, t_end=g1,
                                   **kw)
            o = r.orders
            f = r.fills
            d = mm.decompose(mkt.book_t, mid, f["fill_t_us"].to_numpy(), f["side"].to_numpy(),
                             f["price"].to_numpy(), p0, g1)
            placed = o[o["status"].isin([mm.LIVE, mm.FILLED, mm.CANCELLED, mm.EXPIRED])]
            stale = f["stale"].to_numpy()
            fast = (d["spread"] + d["adverse"]).to_numpy()
            rows.append({"symbol": symbol, "date": day.isoformat(), "strategy": strategy, "queue_model": mname,
                         "n_fills": len(f), "pnl_day": d["pnl"].sum(), "spread_day": d["spread"].sum(),
                         "adverse_day": d["adverse"].sum(), "holding_day": d["holding"].sum(),
                         "n_stale_fills": int(stale.sum()), "pnl_stale_day": d["pnl"].to_numpy()[stale].sum(),
                         "fast_day": fast.sum(), "fast_stale_day": fast[stale].sum(),
                         "mean_log_q0_fills": mean_log(f["q0"].to_numpy(), med_qty),
                         "mean_log_q0_placed": mean_log(placed["q0"].to_numpy(), med_qty),
                         "n_orders": len(o), "n_placed": len(placed)})
    return rows


def stage2b(root: Path, symbols: list[str], fc: dict, rebuild: bool) -> None:
    for symbol in symbols:
        cache = root / "processed" / "phase7" / symbol
        by_day = {r["test_date"]: r for r in fc[symbol]}
        for day in TEST_DAYS:
            f = cache / f"explore_{day}.parquet"
            if f.exists() and not rebuild:
                continue
            print(f"[{symbol} {day}] exploratory runs", flush=True)
            data.write_parquet(pd.DataFrame(explore_day(symbol, day, root, by_day[day.isoformat()])), f)
            gc.collect()


def stage2(root: Path, symbols: list[str], fc: dict, rebuild: bool) -> None:
    for symbol in symbols:
        cache = root / "processed" / "phase7" / symbol
        by_day = {r["test_date"]: r for r in fc[symbol]}
        for day in DAYS:
            f_runs, f_meta = cache / f"runs_{day}.parquet", cache / f"meta_{day}.json"
            if f_runs.exists() and f_meta.exists() and not rebuild:
                continue
            print(f"[{symbol} {day}] quoting runs", flush=True)
            rows, meta = run_day(symbol, day, root, by_day.get(day.isoformat()))
            bad = [c for c in meta["schedule_check"] if c["status_mismatches"] or c["fill_time_mismatches"]]
            if bad:
                raise RuntimeError(f"schedule-mode check failed for {symbol} {day}: {bad}")
            data.write_parquet(pd.DataFrame(rows), f_runs)
            f_meta.write_text(json.dumps(meta, indent=1))
            gc.collect()


# ----------------------------------------------------------------------------- stage 3
def summarise(df: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=False, observed=True):
        m, se, n = xsection.mean_se(g[value])
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)))
                    | {"value": value, "mean": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n": n})
    return pd.DataFrame(rows)


def cell(df: pd.DataFrame, strategy: str, lat: int = PRIMARY_L, limit: int = LIMIT, q=None) -> pd.DataFrame:
    m = (df.strategy == strategy) & (df.latency_ms == lat) & (df.limit == limit)
    if q is not None:
        m &= np.isclose(df["quantile"], q)
    return df[m]


def paired(a: pd.DataFrame, b: pd.DataFrame, value: str = "pnl_pf", label: str = "") -> pd.DataFrame:
    """Mean across days of the within-day difference a − b."""
    k = ["symbol", "date", "queue_model"]
    m = a[k + [value]].merge(b[k + [value]], on=k, suffixes=("_a", "_b"))
    m["diff"] = m[f"{value}_a"] - m[f"{value}_b"]
    out = summarise(m, ["symbol", "queue_model"], "diff")
    out["comparison"] = label
    out["value"] = value
    return out


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    note = (f"Data: data.binance.vision USD-M futures, {len(a.symbols)} symbols, first day of each month "
            f"{DAYS[0]:%Y-%m} … {DAYS[-1]:%Y-%m}. Simulated quoting, L1, unit size; no fees.")

    phase4.stage1(root, a.symbols, False)
    fc = {s: forecasts(root, s, a.rebuild) for s in a.symbols}
    stage2(root, a.symbols, fc, a.rebuild)
    stage2b(root, a.symbols, fc, a.rebuild)

    # ---- load
    runs, metas, checks = [], [], []
    for s in a.symbols:
        for day in DAYS:
            c = root / "processed" / "phase7" / s
            runs.append(pd.read_parquet(c / f"runs_{day}.parquet"))
            mt = json.loads((c / f"meta_{day}.json").read_text())
            checks += [{"symbol": s, "date": mt["date"]} | r for r in mt.pop("schedule_check")]
            metas.append(mt)
    df = pd.concat(runs, ignore_index=True)
    meta = pd.DataFrame(metas)
    meta.to_csv(out / "symbol_day_inputs.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "check_schedule_vs_phase4.csv", index=False)
    fcr = pd.DataFrame([r for s in a.symbols for r in fc[s]])
    p4 = pd.read_csv(ROOT / "reports" / "phase4" / "walkforward_r2.csv")
    p4 = p4[(p4.model == "ridge full") & (p4.horizon_ms == H_MS)][["symbol", "test_date", "oos_r2"]]
    fcr = fcr.merge(p4.rename(columns={"oos_r2": "oos_r2_phase4"}), on=["symbol", "test_date"], how="left")
    fcr["abs_diff_vs_phase4"] = (fcr["oos_r2_100ms"] - fcr["oos_r2_phase4"]).abs()
    fcr.to_csv(out / "forecasts_and_thresholds.csv", index=False, float_format="%.6g")

    rel = pd.read_csv(ROOT / "reports" / "phase4" / "symbol_summary.csv").set_index("symbol")["rel_tick_bps"]
    order = rel.reindex(a.symbols).sort_values().index.tolist()

    # ---- per-fill values; days with too few fills are dropped from per-fill statistics
    ok = df["n_fills"] >= MIN_FILLS
    for c in ("pnl", "spread", "adverse", "holding"):
        df[f"{c}_pf"] = np.where(ok, df[f"{c}_day"] / df["n_fills"].clip(lower=1), np.nan)
    df["fast_pf"] = df["spread_pf"] + df["adverse_pf"]
    df["stale_share"] = np.where(ok, df["n_stale_fills"] / df["n_fills"].clip(lower=1), np.nan)
    df["missed_share"] = df["n_missed"] / df["n_orders"].clip(lower=1)
    df["presence_bid"] = df["presence_bid_us"] / df["window_us"]
    df["presence_ask"] = df["presence_ask_us"] / df["window_us"]
    df.to_csv(out / "runs_daily.csv", index=False, float_format="%.6g")
    dropped = df[~ok].groupby(["strategy", "latency_ms", "queue_model", "limit", "quantile"], dropna=False).size()
    dropped.rename("n_days_dropped").reset_index().to_csv(out / "days_dropped_few_fills.csv", index=False)
    df = df[ok]  # days with too few fills leave all of that run's statistics (plan, "Statistics")

    keys = ["symbol", "queue_model"]
    vals = ["pnl_pf", "spread_pf", "adverse_pf", "holding_pf", "fast_pf", "n_fills", "pnl_day", "stale_share",
            "missed_share", "presence_bid", "presence_ask", "max_abs_inventory", "mean_abs_inventory",
            "final_inventory", "n_orders"]
    s0 = cell(df, "S0")
    s0_test = s0[s0.date.isin([d.isoformat() for d in TEST_DAYS])]
    s1 = cell(df, "S1", q=Q_PRIMARY)
    orc = cell(df, "oracle")
    tabs = []
    for name, d in (("S0 (10 days)", s0), ("S0 (test days)", s0_test), ("S1", s1), ("oracle", orc)):
        t = pd.concat([summarise(d, keys, v) for v in vals], ignore_index=True)
        t.insert(0, "run", name)
        tabs.append(t)
    main_tab = pd.concat(tabs, ignore_index=True)
    main_tab.to_csv(out / "summary_primary.csv", index=False, float_format="%.6g")

    # latency
    lat_rows = []
    for strat, d in (("S0", df[(df.strategy == "S0") & (df.limit == LIMIT)]),
                     ("S1", df[(df.strategy == "S1") & (df.limit == LIMIT) & np.isclose(df["quantile"], Q_PRIMARY)])):
        for v in ("pnl_pf", "stale_share", "fast_pf", "n_fills", "max_abs_inventory", "missed_share"):
            t = summarise(d, keys + ["latency_ms"], v)
            t.insert(0, "strategy", strat)
            lat_rows.append(t)
    lat_tab = pd.concat(lat_rows, ignore_index=True)
    lat_tab.to_csv(out / "by_latency.csv", index=False, float_format="%.6g")

    # secondary: limits and quantiles (L = 5 ms)
    sec = []
    for strat in ("S0", "S1"):
        for lim in (1, LIMIT, 20):
            d = cell(df, strat, limit=lim, q=Q_PRIMARY if strat == "S1" else None)
            for v in ("pnl_pf", "n_fills", "pnl_day", "max_abs_inventory", "mean_abs_inventory"):
                t = summarise(d, keys, v)
                t.insert(0, "limit", lim)
                t.insert(0, "strategy", strat)
                sec.append(t)
    pd.concat(sec, ignore_index=True).to_csv(out / "secondary_inventory_limit.csv", index=False, float_format="%.6g")
    qs = []
    for q in (0.1, Q_PRIMARY, 0.3):
        d = cell(df, "S1", q=q)
        for v in ("pnl_pf", "n_fills", "pnl_day"):
            t = summarise(d, keys, v)
            t.insert(0, "quantile", q)
            qs.append(t)
        qs.append(paired(d, s0_test, "pnl_pf", f"S1(q={q:g}) - S0").assign(quantile=q))
    pd.concat(qs, ignore_index=True).to_csv(out / "secondary_filter_quantile.csv", index=False, float_format="%.6g")

    # ---- hypotheses
    h31 = paired(s1, s0_test, "pnl_pf", "S1 - S0")
    h31_day = paired(s1, s0_test, "pnl_day", "S1 - S0")
    h31_fills = paired(s1, s0_test, "n_fills", "S1 - S0")
    orc_d = paired(orc, s0_test, "pnl_pf", "oracle - S0")
    h33 = paired(cell(df, "S0", lat=50), cell(df, "S0", lat=1), "pnl_pf", "S0: L=50 - L=1")
    h33_s1 = paired(cell(df, "S1", lat=50, q=Q_PRIMARY), cell(df, "S1", lat=1, q=Q_PRIMARY), "pnl_pf",
                    "S1: L=50 - L=1")
    comps = pd.concat([h31, h31_day, h31_fills, orc_d, h33, h33_s1], ignore_index=True)
    comps.to_csv(out / "paired_comparisons.csv", index=False, float_format="%.6g")

    # descriptive: S1 - S0 daily PnL = (n1 - n0)·pf0 [fewer fills] + n1·(pf1 - pf0) [different PnL per fill]
    k3 = ["symbol", "date", "queue_model"]
    g = s1[k3 + ["n_fills", "pnl_pf", "pnl_day"]].merge(s0_test[k3 + ["n_fills", "pnl_pf", "pnl_day"]], on=k3,
                                                         suffixes=("_1", "_0"))
    g["total"] = g["pnl_day_1"] - g["pnl_day_0"]
    g["fewer_fills"] = (g["n_fills_1"] - g["n_fills_0"]) * g["pnl_pf_0"]
    g["per_fill_change"] = g["n_fills_1"] * (g["pnl_pf_1"] - g["pnl_pf_0"])
    pd.concat([summarise(g, keys, v) for v in ("total", "fewer_fills", "per_fill_change")],
              ignore_index=True).to_csv(out / "filter_gain_split.csv", index=False, float_format="%.6g")

    pm = main_tab[(main_tab.value == "pnl_pf")]
    h30 = pm[pm.run == "S0 (10 days)"]
    h32 = pm[pm.run == "S1"]
    fast = main_tab[(main_tab.run == "S0 (10 days)") & (main_tab.value == "fast_pf")].set_index(keys)
    tot = h30.set_index(keys)
    share = (fast["mean"] / tot["mean"]).where((fast["mean"] < 0) & (tot["mean"] < 0)).rename(
        "fast_share_of_total")  # defined for losses only; NaN fails the H34b criterion
    h34 = pd.concat([fast[["mean", "lo", "hi"]].add_prefix("fast_"), tot[["mean"]].add_prefix("total_"), share],
                    axis=1).reset_index()
    h34.to_csv(out / "h34_fast_component.csv", index=False, float_format="%.6g")

    def count(d, cond):
        return int(cond(d).sum()), len(d)

    hyp = []
    n, k = count(h30, lambda d: d.hi < 0)
    hyp.append({"hypothesis": "H30", "criterion": "S0 PnL per fill CI < 0, every symbol, both models",
                "count": n, "of": k, "supported": n == k})
    for qm in QUEUE_MODELS:
        n, k = count(h31[h31.queue_model == qm], lambda d: d.lo > 0)
        hyp.append({"hypothesis": "H31", "queue_model": qm, "criterion": "S1 - S0 PnL per fill CI > 0 on >= 7 of 9",
                    "count": n, "of": k, "supported": n >= 7})
    n, k = count(h32, lambda d: d.hi < 0)
    hyp.append({"hypothesis": "H32", "criterion": "S1 PnL per fill CI < 0, every symbol, both models",
                "count": n, "of": k, "supported": n == k})
    for qm in QUEUE_MODELS:
        n, k = count(h33[h33.queue_model == qm], lambda d: d.hi < 0)
        hyp.append({"hypothesis": "H33", "queue_model": qm, "criterion": "S0 L=50 - L=1 PnL per fill CI < 0 on >= 7 of 9",
                    "count": n, "of": k, "supported": n >= 7})
    n1, k1 = count(h34, lambda d: d.fast_hi < 0)
    hyp.append({"hypothesis": "H34a", "criterion": "S0 spread + adverse(1 s) CI < 0, every symbol, both models",
                "count": n1, "of": k1, "supported": n1 == k1})
    for qm in QUEUE_MODELS:
        n, k = count(h34[h34.queue_model == qm], lambda d: d.fast_share_of_total >= 0.5)
        hyp.append({"hypothesis": "H34b", "queue_model": qm,
                    "criterion": "fast component >= half of total loss per fill on >= 7 of 9",
                    "count": n, "of": k, "supported": n >= 7})
    hyp = pd.DataFrame(hyp)
    hyp.to_csv(out / "hypotheses.csv", index=False)
    print(hyp.to_string(), flush=True)

    # ---- exploratory: why the filter does not help (not pre-registered)
    ex = pd.concat([pd.read_parquet(root / "processed" / "phase7" / s / f"explore_{d}.parquet")
                    for s in a.symbols for d in TEST_DAYS], ignore_index=True)
    eok = ex["n_fills"] >= MIN_FILLS
    for c in ("pnl", "spread", "adverse", "holding"):
        ex[f"{c}_pf"] = np.where(eok, ex[f"{c}_day"] / ex["n_fills"].clip(lower=1), np.nan)
    ex["stale_share"] = ex["n_stale_fills"] / ex["n_fills"].clip(lower=1)
    # spread + adverse(1 s) per fill, split into fills with and without a cancel in flight. The holding
    # component is left out here: it runs to the end of the day and is too noisy for a subset of fills.
    ex["fast_pf"] = np.where(eok, ex["fast_day"] / ex["n_fills"].clip(lower=1), np.nan)
    ex["fast_fresh_pf"] = np.where(eok, (ex["fast_day"] - ex["fast_stale_day"])
                                   / (ex["n_fills"] - ex["n_stale_fills"]).clip(lower=1), np.nan)
    ex["fast_stale_pf"] = np.where(ex["n_stale_fills"] >= MIN_FILLS,
                                   ex["fast_stale_day"] / ex["n_stale_fills"].clip(lower=1), np.nan)
    ex.to_csv(out / "keep_variant_daily_exploratory.csv", index=False, float_format="%.6g")
    ex = ex[eok]
    ex_tabs = []
    for v in ("pnl_pf", "adverse_pf", "fast_pf", "fast_fresh_pf", "fast_stale_pf", "stale_share",
              "mean_log_q0_fills", "mean_log_q0_placed",
              "n_fills", "pnl_day"):
        t = summarise(ex, ["strategy"] + keys, v)
        ex_tabs.append(t)
    by = {k: g for k, g in ex.groupby("strategy")}
    for x, y in (("S1", "S0"), ("S1-keep", "S0"), ("S1-keep", "S1")):
        for v in ("pnl_pf", "fast_pf", "fast_fresh_pf", "stale_share", "mean_log_q0_fills", "pnl_day", "n_fills"):
            t = paired(by[x], by[y], v, f"{x} - {y}")
            t.insert(0, "strategy", f"{x} - {y}")
            ex_tabs.append(t)
    pd.concat(ex_tabs, ignore_index=True).to_csv(out / "keep_variant_summary_exploratory.csv", index=False,
                                                 float_format="%.6g")

    # exploratory: how fills happen (queue depletion, trade-through, opposite touch), test days, L = 5 ms
    fc_rows = []
    for name, d in (("S0", s0_test), ("S1", s1), ("oracle", orc)):
        d = d.copy()
        for c in ("queue", "through", "opposite"):
            d[f"share_{c}"] = d[f"n_fill_{c}"] / d["n_fills"].clip(lower=1)
            t = summarise(d, keys, f"share_{c}")
            t.insert(0, "strategy", name)
            fc_rows.append(t)
    for c in ("queue", "through", "opposite"):
        v = f"share_{c}"
        x1 = s1.assign(**{v: s1[f"n_fill_{c}"] / s1["n_fills"].clip(lower=1)})
        x0 = s0_test.assign(**{v: s0_test[f"n_fill_{c}"] / s0_test["n_fills"].clip(lower=1)})
        t = paired(x1, x0, v, "S1 - S0")
        t.insert(0, "strategy", "S1 - S0")
        fc_rows.append(t)
    pd.concat(fc_rows, ignore_index=True).to_csv(out / "fill_causes_exploratory.csv", index=False,
                                                 float_format="%.6g")

    # ---- figures
    comp = main_tab[(main_tab.run == "S0 (10 days)") & main_tab.value.isin(["spread_pf", "adverse_pf", "holding_pf",
                                                                             "pnl_pf"])]
    plots.plot_dot_groups(comp.rename(columns={"value": "group"}), order,
                          [("spread_pf", "spread captured"), ("adverse_pf", "adverse selection, 1 s"),
                           ("holding_pf", "holding, 1 s to end of day"), ("pnl_pf", "total")],
                          out / "fig1_s0_pnl_decomposition.png", "bps per fill (S0, L = 5 ms)", note)
    sl = lat_tab[(lat_tab.value == "pnl_pf") & (lat_tab.queue_model == "proportional")]
    plots.plot_latency_lines(sl.rename(columns={"strategy": "group"}), order, [("S0", "S0 symmetric (10 days)"),
                             ("S1", "S1 forecast filter (8 test days)")], out / "fig2_pnl_vs_latency.png",
                             "PnL per fill (bps)", note + " Proportional queue model.")
    keep_d = paired(by["S1-keep"], by["S0"], "pnl_pf", "S1-keep - S0")
    cmp_fig = pd.concat([h31.assign(group="S1 - S0"), keep_d.assign(group="S1-keep - S0"),
                         orc_d.assign(group="oracle - S0")])
    plots.plot_dot_groups(cmp_fig, order, [("S1 - S0", "S1 forecast filter − S0"),
                                           ("S1-keep - S0", "S1-keep − S0 (exploratory)"),
                                           ("oracle - S0", "oracle filter − S0 (not tradable)")],
                          out / "fig3_filter_gain.png", "difference in PnL per fill (bps)", note + " Test days, L = 5 ms.")
    st = lat_tab[(lat_tab.value == "stale_share") & (lat_tab.queue_model == "proportional")]
    plots.plot_latency_lines(st.rename(columns={"strategy": "group"}), order, [("S0", "S0 symmetric (10 days)"),
                             ("S1", "S1 forecast filter (8 test days)")], out / "fig4_stale_fills_vs_latency.png",
                             "share of fills with a cancel in flight", note + " Proportional queue model.",
                             zero_line=False)

    meta_out = {"version": __version__, "python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "symbols": a.symbols, "days": [d.isoformat() for d in DAYS],
                "config": {"latencies_ms": LATENCIES_MS, "primary_latency_ms": PRIMARY_L, "limit": LIMIT,
                           "limits_secondary": LIMITS_SECONDARY, "quantile": Q_PRIMARY,
                           "quantiles_secondary": Q_SECONDARY, "forecast_horizon_ms": H_MS, "min_fills": MIN_FILLS,
                           "train_stride": TRAIN_STRIDE, "alphas": ALPHAS, "val_fraction": VAL_FRACTION,
                           "check_rest_ms": phase4.REST_MS, "check_latency_ms": phase4.LATENCY_MS}}
    (out / "run_metadata.json").write_text(json.dumps(meta_out, indent=1))


if __name__ == "__main__":
    main()

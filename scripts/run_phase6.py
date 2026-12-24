#!/usr/bin/env python3
"""Phase 6 pipeline (see docs/phase6-plan.md): spot-perpetual price discovery.

Panel: the Phase 4 symbols and days. New input: Binance spot ``trades`` for the
same USDT pairs (and BTCFDUSD from 2023-09, BTC secondary analysis), from
data.binance.vision (no key, SHA-256 verified).

Stages:
  0  the Phase 4 per-day cache (grid + simulated random orders) is built if missing
  1  per symbol-day: spot trades (validated, cached), lead-lag on exchange clocks
  2  walk-forward: Phase 4 ``full`` ridge vs ``full + spot`` for several spot delays
  3  Phase 4 random passive orders split by the previous second's spot flow
  4  tables, hypothesis checks, figures

Usage:
    python scripts/run_phase6.py            # uses the caches when present
    python scripts/run_phase6.py --rebuild  # rebuild the Phase 6 per-day cache
"""

from __future__ import annotations

import argparse
import datetime as dt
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
    binance_archive,
    data,
    leadlag,
    lobsim,
    models,
    panel,
    plots,
    spot,
    ticks,
    trades,
    xsection,
)

phase4 = importlib.import_module("run_phase4")

SYMBOLS = phase4.SYMBOLS
DAYS = phase4.DAYS
HORIZONS = panel.HORIZONS_MS
GRID_MS = panel.GRID_MS
CONTEXT_MS = panel.CONTEXT_MS
BIN_MS = 10
MAX_LAG_BINS = 100  # ±1 s
DELTAS_MS = (0, 5, 10, 20, 50, 100)
DEFAULT_DELTA_MS = 10
MAKER_WINDOW_MS = 1000
FDUSD = "BTCFDUSD"
FDUSD_FROM = dt.date(2023, 9, 1)
TRAIN_STRIDE, ALPHAS, VAL_FRACTION = phase4.TRAIN_STRIDE, phase4.ALPHAS, phase4.VAL_FRACTION
SPOT_COLS = ["time_us", "price", "qty", "quote_qty", "is_buyer_maker"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase6"))
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--symbols", nargs="*", default=SYMBOLS, help="subset, for debugging only")
    return p.parse_args()


def spot_symbol(symbol: str) -> str:
    return symbol  # the spot USDT pair has the perpetual's name


# ----------------------------------------------------------------------------- stage 1
def load_spot(symbol: str, day: dt.date, root: Path) -> tuple[pd.DataFrame, dict]:
    path = binance_archive.download("spot", "trades", symbol, day, root)
    tr, rep = trades.validate_trades(binance_archive.load_spot_trades(path))
    return tr[SPOT_COLS].reset_index(drop=True), {"sha256": binance_archive.sha256(path), "validation": rep.to_dict()}


def lead_lag_day(perp: pd.DataFrame, sp: pd.DataFrame) -> dict:
    """Cross-correlations of 10 ms returns and signed quote volume, perpetual vs spot."""
    b = BIN_MS * 1000
    tp, ts = perp["time_us"].to_numpy(), sp["time_us"].to_numpy()
    start, n = leadlag.common_window(tp, ts, b)
    rp = leadlag.bin_returns(tp, perp["price"].to_numpy(), start, n, b)
    rs = leadlag.bin_returns(ts, sp["price"].to_numpy(), start, n, b)
    sgn = lambda df: np.where(df["is_buyer_maker"].to_numpy(), -1.0, 1.0) * df["quote_qty"].to_numpy()  # noqa: E731
    fp = leadlag.bin_sums(tp, sgn(perp), start, n, b)
    fs = leadlag.bin_sums(ts, sgn(sp), start, n, b)
    out = {"start_us": start, "n_bins": n,
           "ccf_ret": leadlag.cross_correlation(rp, rs, MAX_LAG_BINS).tolist(),
           "ccf_flow": leadlag.cross_correlation(fp, fs, MAX_LAG_BINS).tolist(),
           "share_bins_perp_trade": float(np.mean(leadlag.bin_sums(tp, np.ones(len(tp)), start, n, b) > 0)),
           "share_bins_spot_trade": float(np.mean(leadlag.bin_sums(ts, np.ones(len(ts)), start, n, b) > 0)),
           "share_bins_perp_move": float(np.mean(rp != 0)), "share_bins_spot_move": float(np.mean(rs != 0))}
    return out


def build_symbol_day(symbol: str, day: dt.date, root: Path, cache: Path) -> None:
    sp, sinfo = load_spot(spot_symbol(symbol), day, root)
    data.write_parquet(sp, cache / f"spot_{day}.parquet")
    ppath = binance_archive.download("futures/um", "trades", symbol, day, root)
    perp, _ = trades.validate_trades(binance_archive.load_futures_trades(ppath))
    stick, sshare = ticks.infer_tick(sp["price"].to_numpy())
    meta = {"symbol": symbol, "date": day.isoformat(), "spot_sha256": sinfo["sha256"],
            "spot_validation": sinfo["validation"], "perp_trades_sha256": binance_archive.sha256(ppath),
            "spot_tick": stick, "spot_tick_on_grid_share": sshare,
            "spot_mean_price": float(sp["price"].mean()),
            "n_spot_trades": len(sp), "n_perp_trades": len(perp),
            "spot_quote_volume": float(sp["quote_qty"].sum()), "perp_quote_volume": float(perp["quote_qty"].sum())}
    meta |= lead_lag_day(perp, sp)
    if symbol == "BTCUSDT" and day >= FDUSD_FROM:
        fd, finfo = load_spot(FDUSD, day, root)
        data.write_parquet(fd, cache / f"spot_fdusd_{day}.parquet")
        meta |= {"fdusd_sha256": finfo["sha256"], "fdusd_validation": finfo["validation"],
                 "n_fdusd_trades": len(fd), "fdusd_quote_volume": float(fd["quote_qty"].sum())}
    (cache / f"summary_{day}.json").write_text(json.dumps(meta, indent=1))


def stage1(root: Path, symbols: list[str], rebuild: bool) -> None:
    for symbol in symbols:
        cache = root / "processed" / "phase6" / symbol
        cache.mkdir(parents=True, exist_ok=True)
        for day in DAYS:
            need = [cache / f"spot_{day}.parquet", cache / f"summary_{day}.json"]
            if symbol == "BTCUSDT" and day >= FDUSD_FROM:
                need.append(cache / f"spot_fdusd_{day}.parquet")
            if rebuild or not all(p.exists() for p in need):
                print(f"[{symbol} {day}] building", flush=True)
                build_symbol_day(symbol, day, root, cache)
                gc.collect()


# exploratory (not pre-registered): 1 ms cross-correlations, to locate the peak lag precisely.
CCF1_MAX_LAG_MS = 30
PERIOD_SPLIT = dt.date(2023, 12, 1)  # chosen after seeing the 10 ms peak lags shift on most symbols


def period_of(day: dt.date) -> str:
    return f"before {PERIOD_SPLIT:%Y-%m}" if day < PERIOD_SPLIT else f"from {PERIOD_SPLIT:%Y-%m}"


def ccf_1ms_day(symbol: str, day: dt.date, root: Path, rebuild: bool) -> dict:
    cache = root / "processed" / "phase6" / symbol
    f = cache / f"ccf1ms_{day}.json"
    if f.exists() and not rebuild:
        return json.loads(f.read_text())
    ppath = binance_archive.download("futures/um", "trades", symbol, day, root)
    perp, _ = trades.validate_trades(binance_archive.load_futures_trades(ppath))
    sp = pd.read_parquet(cache / f"spot_{day}.parquet")
    b = 1000
    tp, ts = perp["time_us"].to_numpy(), sp["time_us"].to_numpy()
    start, n = leadlag.common_window(tp, ts, b)
    sgn = lambda df: np.where(df["is_buyer_maker"].to_numpy(), -1.0, 1.0) * df["quote_qty"].to_numpy()  # noqa: E731
    out = {"start_us": start, "n_bins": n}
    for name, (fa, fb) in {"return": (leadlag.sparse_returns(tp, perp["price"].to_numpy(), start, n, b),
                                      leadlag.sparse_returns(ts, sp["price"].to_numpy(), start, n, b)),
                           "signed volume": (leadlag.sparse_bins(tp, sgn(perp), start, n, b),
                                             leadlag.sparse_bins(ts, sgn(sp), start, n, b))}.items():
        out[name] = leadlag.sparse_cross_correlation(*fa, *fb, n, CCF1_MAX_LAG_MS).tolist()
    f.write_text(json.dumps(out))
    return out


# ----------------------------------------------------------------------------- stage 2
WINDOWS = sorted(set(HORIZONS) | {CONTEXT_MS})


def spot_frames(root: Path, symbol: str, pooled_fdusd: bool = False) -> dict:
    cache = root / "processed" / "phase6" / symbol
    out = {}
    for day in DAYS:
        sp = pd.read_parquet(cache / f"spot_{day}.parquet")
        pool = None
        if pooled_fdusd:
            f = cache / f"spot_fdusd_{day}.parquet"
            pool = sp if not f.exists() else pd.concat([sp, pd.read_parquet(f)], ignore_index=True).sort_values(
                "time_us", kind="mergesort").reset_index(drop=True)
        out[day] = (sp, pool)
    return out


def features_for(sp: pd.DataFrame, pool: pd.DataFrame | None, grid: pd.DataFrame, delta_ms: int) -> pd.DataFrame:
    f = spot.spot_feature_frame(spot.available(sp, delta_ms * 1000), grid, WINDOWS, GRID_MS)
    if pool is not None:  # flow from the pooled trades, prices from the USDT pair
        pa = spot.available(pool, delta_ms * 1000)
        for w in WINDOWS:
            pf = spot.flow_features(pa, grid["t_us"].to_numpy(), w)
            f[f"s_tfi_{w}ms"] = pf[f"s_tfi_{w}ms"].to_numpy()
            f[f"s_ntfi_{w}ms"] = pf[f"s_ntfi_{w}ms"].to_numpy()
    return f


def walk_forward(root: Path, symbol: str, deltas, pooled_fdusd: bool = False, with_full: bool = True) -> pd.DataFrame:
    cache4 = root / "processed" / "phase4" / symbol
    cols = sorted({"t_us", "mid"} | {c for h in HORIZONS for c in panel.feature_sets(h)["full"]}
                  | {f"ret_{h}ms" for h in HORIZONS})
    grids = {day: pd.read_parquet(cache4 / f"grid_{day}.parquet", columns=cols) for day in DAYS}
    frames = spot_frames(root, symbol, pooled_fdusd)
    rows = []
    for j, delta in enumerate(deltas):
        G = {day: pd.concat([grids[day], features_for(*frames[day], grids[day], delta)], axis=1) for day in DAYS}
        for k in range(2, len(DAYS)):
            g1, g2, gt = G[DAYS[k - 2]], G[DAYS[k - 1]], G[DAYS[k]]
            t2 = g2["t_us"].to_numpy()
            v0 = t2[0] + (1 - VAL_FRACTION) * (t2[-1] - t2[0])
            purge = max(HORIZONS) * 1000
            tr_part = pd.concat([g1, g2[t2 + purge < v0]])[::TRAIN_STRIDE]
            full = pd.concat([g1, g2])[::TRAIN_STRIDE]
            for h in HORIZONS:
                y = f"ret_{h}ms"
                val = g2[(t2 >= v0) & analysis.nonoverlap_mask(t2, h, GRID_MS)]
                te = gt[analysis.nonoverlap_mask(gt["t_us"].to_numpy(), h, GRID_MS)]
                yt = te[y].to_numpy()
                base = panel.feature_sets(h)["full"]
                specs = [("full+spot", base + spot.spot_columns(h, CONTEXT_MS))]
                if with_full and j == 0:
                    specs.insert(0, ("full", base))
                for name, fc in specs:
                    alpha, _ = models.select_alpha(tr_part[fc].to_numpy(), tr_part[y].to_numpy(),
                                                   val[fc].to_numpy(), val[y].to_numpy(), ALPHAS, analysis.oos_r2)
                    p = models.fit_ridge(full[fc].to_numpy(), full[y].to_numpy(), alpha).predict(te[fc].to_numpy())
                    rows.append({"symbol": symbol, "test_date": DAYS[k].isoformat(), "horizon_ms": h,
                                 "model": name, "delta_s_ms": np.nan if name == "full" else delta,
                                 "oos_r2": analysis.oos_r2(yt, p), "n_test": int(np.isfinite(yt).sum()),
                                 "alpha": alpha})
        del G
        gc.collect()
    print(f"[walk-forward] {symbol}{' (pooled FDUSD)' if pooled_fdusd else ''} done", flush=True)
    return pd.DataFrame(rows)


def contemp_vs_pred(root: Path, symbol: str, delta_ms: int) -> list[dict]:
    """Same-window vs next-window correlation of spot and perpetual flow with the perpetual mid return."""
    cache4 = root / "processed" / "phase4" / symbol
    frames = spot_frames(root, symbol)
    rows = []
    for day in DAYS:
        g = pd.read_parquet(cache4 / f"grid_{day}.parquet",
                            columns=["t_us", "mid", "ntfi_100ms", "ntfi_1000ms", "ret_100ms", "ret_1000ms"])
        t = g["t_us"].to_numpy()
        assert np.all(np.diff(t) == GRID_MS * 1000), "grid must be regular"
        sp = spot.available(frames[day][0], delta_ms * 1000)
        lm = np.log(g["mid"].to_numpy())
        for w in (100, 1000):
            s = w // GRID_MS
            back = np.full(len(t), np.nan)
            back[s:] = (lm[s:] - lm[:-s]) * 1e4
            sn = spot.flow_features(sp, t, w)[f"s_ntfi_{w}ms"].to_numpy()
            m = analysis.nonoverlap_mask(t, w, GRID_MS)
            fwd = g[f"ret_{w}ms"].to_numpy()
            for src, x in (("spot", sn), ("perpetual", g[f"ntfi_{w}ms"].to_numpy())):
                rows.append({"symbol": symbol, "date": day.isoformat(), "window_ms": w, "flow": src,
                             "contemporaneous_corr": analysis.pearson(x[m], back[m]),
                             "predictive_corr": analysis.pearson(x[m], fwd[m])})
    return rows


# ----------------------------------------------------------------------------- stage 3
def maker_day(root: Path, symbol: str, day: dt.date, delta_ms: int) -> tuple[pd.DataFrame, list[dict]]:
    sim = pd.read_parquet(root / "processed" / "phase4" / symbol / f"sim_{day}.parquet",
                          columns=["t_us", "side", "obi", "q0", "status", "markout_1000ms", "queue_model"])
    mtq = json.loads((root / "processed" / "phase4" / symbol / f"summary_{day}.json").read_text())["median_trade_qty"]
    sp = spot.available(pd.read_parquet(root / "processed" / "phase6" / symbol / f"spot_{day}.parquet"),
                        delta_ms * 1000)
    ut, inv = np.unique(sim["t_us"].to_numpy(), return_inverse=True)
    s_tfi = spot.flow_features(sp, ut, MAKER_WINDOW_MS)[f"s_tfi_{MAKER_WINDOW_MS}ms"].to_numpy()[inv]
    al = np.sign(sim["side"].to_numpy() * s_tfi)
    sim["group"] = np.select([al > 0, al < 0], ["with", "against"], "none")
    rows = []
    for (qm, grp), s in sim.groupby(["queue_model", "group"], sort=True):
        placed = s[s["status"] != lobsim.MISSED]
        fills = placed[placed["status"] == lobsim.FILLED]
        rows.append({"symbol": symbol, "date": day.isoformat(), "queue_model": qm, "group": grp,
                     "n_orders": len(s), "fill_rate": float(len(fills) / len(placed)) if len(placed) else np.nan,
                     "n_fills": len(fills), "markout_1000ms": float(fills["markout_1000ms"].mean())})
    # exploratory: does the spot-flow effect survive holding queue length and OBI fixed? (Phase 4 regression + 1 term)
    regs = []
    sim["side_spot"] = al
    for qm, s in sim.groupby("queue_model", sort=True):
        f = s[(s["status"] == lobsim.FILLED) & np.isfinite(s["markout_1000ms"].to_numpy())]
        side = f["side"].to_numpy(float)
        X = np.column_stack([np.ones(len(f)), f["side_spot"].to_numpy(float), side * f["obi"].to_numpy(float),
                             np.log(f["q0"].to_numpy(float) / mtq), side])
        b = xsection.ols(f["markout_1000ms"].to_numpy(float), X)
        regs.append({"symbol": symbol, "date": day.isoformat(), "queue_model": qm, "side_spot_sign": b[1],
                     "side_obi": b[2], "log_queue": b[3], "side": b[4], "n_fills": len(f)})
    return pd.DataFrame(rows), regs


# ----------------------------------------------------------------------------- stage 4
def summarise(df: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=False, observed=True):
        m, se, n = xsection.mean_se(g[value])
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)))
                    | {"value": value, "mean": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n": n})
    return pd.DataFrame(rows)


def gains(wf: pd.DataFrame) -> pd.DataFrame:
    """Per test day: OOS R²(full + spot, δ) − OOS R²(full)."""
    base = wf[wf.model == "full"][["symbol", "test_date", "horizon_ms", "oos_r2"]].rename(columns={"oos_r2": "r2_full"})
    sp = wf[wf.model == "full+spot"].merge(base, on=["symbol", "test_date", "horizon_ms"])
    sp["gain"] = sp["oos_r2"] - sp["r2_full"]
    return sp


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    note = (f"Data: data.binance.vision USD-M futures + spot trades, {len(a.symbols)} symbols, first day of each "
            f"month {DAYS[0]:%Y-%m} … {DAYS[-1]:%Y-%m}.")

    phase4.stage1(root, a.symbols, False)  # stage 0: Phase 4 grids and simulated orders
    stage1(root, a.symbols, a.rebuild)

    # ---- inputs and lead-lag (A)
    metas, ccf_rows, ll_rows = [], [], []
    lags_ms = (np.arange(-MAX_LAG_BINS, MAX_LAG_BINS + 1) * BIN_MS).tolist()
    for symbol in a.symbols:
        for day in DAYS:
            m = json.loads((root / "processed" / "phase6" / symbol / f"summary_{day}.json").read_text())
            cr, cf = np.array(m.pop("ccf_ret")), np.array(m.pop("ccf_flow"))
            metas.append({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in m.items()})
            for series, c in (("return", cr), ("signed volume", cf)):
                ccf_rows += [{"symbol": symbol, "date": day.isoformat(), "series": series, "lag_ms": lg, "ccf": v}
                             for lg, v in zip(lags_ms, c)]
                peak = int(np.nanargmax(np.abs(c)))
                ll_rows.append({"symbol": symbol, "date": day.isoformat(), "series": series,
                                "log_llr_10ms_1s": np.log(leadlag.lead_lag_ratio(c, 1)),
                                "log_llr_20ms_1s": np.log(leadlag.lead_lag_ratio(c, 2)),
                                "ccf_lag0": float(c[MAX_LAG_BINS]), "peak_lag_ms": lags_ms[peak],
                                "peak_ccf": float(c[peak])})
    meta = pd.DataFrame(metas)
    meta["spot_rel_tick_bps"] = meta["spot_tick"] / meta["spot_mean_price"] * 1e4
    meta["spot_share_quote_volume"] = meta["spot_quote_volume"] / (meta["spot_quote_volume"] + meta["perp_quote_volume"])
    meta.to_csv(out / "symbol_day_inputs.csv", index=False, float_format="%.6g")
    ccf = pd.DataFrame(ccf_rows)
    ccf_mean = ccf.groupby(["symbol", "series", "lag_ms"], sort=False)["ccf"].mean().reset_index()
    ccf_mean.to_csv(out / "ccf_mean.csv", index=False, float_format="%.6g")
    ll = pd.DataFrame(ll_rows)
    ll.to_csv(out / "leadlag_daily.csv", index=False, float_format="%.6g")
    llr = pd.concat([summarise(ll, ["symbol", "series"], v) for v in ("log_llr_10ms_1s", "log_llr_20ms_1s",
                                                                    "ccf_lag0")], ignore_index=True)
    llr.to_csv(out / "leadlag_summary.csv", index=False, float_format="%.6g")
    llp = ll.assign(period=ll["date"].map(lambda x: period_of(dt.date.fromisoformat(x))))
    pd.concat([summarise(llp, ["symbol", "series", "period"], v) for v in ("log_llr_10ms_1s", "log_llr_20ms_1s")],
              ignore_index=True).to_csv(out / "leadlag_by_period_exploratory.csv", index=False, float_format="%.6g")
    sym_info = meta.groupby("symbol", sort=False)[["spot_rel_tick_bps", "spot_share_quote_volume",
                                                    "n_spot_trades", "n_perp_trades", "share_bins_spot_move",
                                                    "share_bins_perp_move"]].mean()
    rel = pd.read_csv(ROOT / "reports" / "phase4" / "symbol_summary.csv").set_index("symbol")["rel_tick_bps"]
    order = rel.reindex(a.symbols).sort_values().index.tolist()
    sym_info.insert(0, "perp_rel_tick_bps", rel.reindex(sym_info.index))
    sym_info.reindex(order).to_csv(out / "symbol_summary.csv", float_format="%.6g")

    # ---- exploratory: 1 ms cross-correlations and the peak lag per day
    rows1, ccf1 = [], []
    lags1 = list(range(-CCF1_MAX_LAG_MS, CCF1_MAX_LAG_MS + 1))
    for symbol in a.symbols:
        for day in DAYS:
            r = ccf_1ms_day(symbol, day, root, a.rebuild)
            for series in ("return", "signed volume"):
                c = np.array(r[series])
                k = int(np.nanargmax(c))
                rows1.append({"symbol": symbol, "date": day.isoformat(), "period": period_of(day), "series": series,
                              "peak_lag_ms": lags1[k], "peak_ccf": float(c[k]), "ccf_lag0": float(c[CCF1_MAX_LAG_MS]),
                              "share_sq_perp_first": float(np.sum(c[CCF1_MAX_LAG_MS + 1:] ** 2) / np.sum(c ** 2)),
                              "share_sq_spot_first": float(np.sum(c[:CCF1_MAX_LAG_MS] ** 2) / np.sum(c ** 2))})
                ccf1 += [{"symbol": symbol, "date": day.isoformat(), "period": period_of(day), "series": series,
                          "lag_ms": lg, "ccf": v} for lg, v in zip(lags1, c)]
    pk = pd.DataFrame(rows1)
    pk.to_csv(out / "leadlag_1ms_daily_exploratory.csv", index=False, float_format="%.6g")
    ccf1 = pd.DataFrame(ccf1).groupby(["symbol", "series", "period", "lag_ms"], sort=False)["ccf"].mean().reset_index()
    ccf1.to_csv(out / "ccf_1ms_by_period_exploratory.csv", index=False, float_format="%.6g")

    # ---- walk-forward (B)
    wf = pd.concat([walk_forward(root, s, DELTAS_MS) for s in a.symbols], ignore_index=True)
    wf.to_csv(out / "walkforward_r2.csv", index=False, float_format="%.6g")
    p4 = pd.read_csv(ROOT / "reports" / "phase4" / "walkforward_r2.csv")
    p4 = p4[p4.model == "ridge full"].rename(columns={"oos_r2": "r2_p4", "alpha": "alpha_p4"})
    chk = wf[wf.model == "full"].merge(p4[["symbol", "test_date", "horizon_ms", "r2_p4", "alpha_p4"]],
                                       on=["symbol", "test_date", "horizon_ms"])
    pd.DataFrame([{"n_compared": len(chk), "max_abs_diff_r2": float((chk.oos_r2 - chk.r2_p4).abs().max()),
                   "max_rel_diff_r2": float(((chk.oos_r2 - chk.r2_p4).abs() / chk.r2_p4.abs()).max()),
                   "n_alpha_differs": int((chk.alpha != chk.alpha_p4).sum())}]).to_csv(
        out / "check_full_vs_phase4.csv", index=False, float_format="%.6g")
    gn = gains(wf)
    gsum = summarise(gn, ["symbol", "horizon_ms", "delta_s_ms"], "gain")
    gsum = gsum.merge(summarise(gn, ["symbol", "horizon_ms", "delta_s_ms"], "r2_full")[
        ["symbol", "horizon_ms", "delta_s_ms", "mean"]].rename(columns={"mean": "r2_full_mean"}),
        on=["symbol", "horizon_ms", "delta_s_ms"])
    gsum.to_csv(out / "gain_by_delta.csv", index=False, float_format="%.6g")
    cvp = pd.DataFrame([r for s in a.symbols for r in contemp_vs_pred(root, s, DEFAULT_DELTA_MS)])
    cvp.to_csv(out / "contemp_vs_pred_daily.csv", index=False, float_format="%.6g")
    cvps = pd.concat([summarise(cvp, ["symbol", "window_ms", "flow"], v)
                      for v in ("contemporaneous_corr", "predictive_corr")], ignore_index=True)
    cvps.to_csv(out / "contemp_vs_pred_summary.csv", index=False, float_format="%.6g")
    sec = pd.DataFrame()
    if "BTCUSDT" in a.symbols:
        wfp = walk_forward(root, "BTCUSDT", [DEFAULT_DELTA_MS], pooled_fdusd=True, with_full=False)
        wfp = pd.concat([wf[(wf.symbol == "BTCUSDT") & (wf.model == "full")], wfp], ignore_index=True)
        sec = summarise(gains(wfp), ["symbol", "horizon_ms", "delta_s_ms"], "gain").assign(
            spot_flow="BTCUSDT + BTCFDUSD")
        sec = pd.concat([sec, gsum[(gsum.symbol == "BTCUSDT") & (gsum.delta_s_ms == DEFAULT_DELTA_MS)].drop(
            columns="r2_full_mean").assign(spot_flow="BTCUSDT")], ignore_index=True)
        sec.to_csv(out / "secondary_btc_fdusd.csv", index=False, float_format="%.6g")

    # exploratory: gains by period of the test day
    gp = gn[gn.delta_s_ms.isin([0, DEFAULT_DELTA_MS])].assign(
        period=lambda d: d["test_date"].map(lambda x: period_of(dt.date.fromisoformat(x))))
    summarise(gp, ["symbol", "horizon_ms", "delta_s_ms", "period"], "gain").to_csv(
        out / "gain_by_period_exploratory.csv", index=False, float_format="%.6g")

    # ---- maker (C)
    res = [maker_day(root, s, d, DEFAULT_DELTA_MS) for s in a.symbols for d in DAYS]
    mk = pd.concat([r[0] for r in res], ignore_index=True)
    mk.to_csv(out / "maker_daily.csv", index=False, float_format="%.6g")
    mreg = pd.DataFrame([row for r in res for row in r[1]])
    mreg.to_csv(out / "maker_regression_daily_exploratory.csv", index=False, float_format="%.6g")
    pd.concat([summarise(mreg, ["symbol", "queue_model"], c) for c in ("side_spot_sign", "side_obi", "log_queue")],
              ignore_index=True).to_csv(out / "maker_regression_summary_exploratory.csv", index=False,
                                        float_format="%.6g")
    mks = pd.concat([summarise(mk, ["symbol", "queue_model", "group"], v) for v in ("markout_1000ms", "fill_rate")]
                    + [summarise(mk.assign(share=mk.n_orders / mk.groupby(["symbol", "date", "queue_model"])
                                           ["n_orders"].transform("sum")), ["symbol", "queue_model", "group"],
                                 "share")], ignore_index=True)
    mks.to_csv(out / "maker_summary.csv", index=False, float_format="%.6g")
    wide = mk.pivot_table(index=["symbol", "date", "queue_model"], columns="group",
                          values=["markout_1000ms", "fill_rate"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    wide["mk_diff"] = wide["markout_1000ms_against"] - wide["markout_1000ms_with"]
    wide["fill_diff"] = wide["fill_rate_against"] - wide["fill_rate_with"]
    h29 = pd.concat([summarise(wide, ["symbol", "queue_model"], v) for v in ("mk_diff", "fill_diff")],
                    ignore_index=True)
    h29.to_csv(out / "h29_against_minus_with.csv", index=False, float_format="%.6g")

    # ---- hypotheses
    L0 = DEFAULT_DELTA_MS
    h26 = gsum[(gsum.horizon_ms == 100) & (gsum.delta_s_ms == L0)]
    g100 = gn[gn.horizon_ms == 100].pivot_table(index=["symbol", "test_date"], columns="delta_s_ms", values="gain")
    h27 = summarise((g100[max(DELTAS_MS)] - g100[min(DELTAS_MS)]).rename("d").reset_index(), ["symbol"], "d")
    h27.to_csv(out / "h27_gain_delta100_minus_delta0.csv", index=False, float_format="%.6g")
    h28 = llr[(llr.series == "return") & (llr.value == "log_llr_10ms_1s")]
    h29m = h29[h29.value == "mk_diff"]
    n = len(a.symbols)
    hyp = [
        {"hypothesis": "H26", "criterion": f"gain at 100 ms, δ_s = {L0} ms, CI > 0 on every symbol",
         "n_symbols_meeting": int((h26["lo"] > 0).sum()), "n_required": n, "supported": bool((h26["lo"] > 0).all())},
        {"hypothesis": "H27", "criterion": "gain(δ_s = 100) − gain(δ_s = 0) at 100 ms, CI < 0 on >= 7 symbols",
         "n_symbols_meeting": int((h27["hi"] < 0).sum()), "n_required": 7, "supported": bool((h27["hi"] < 0).sum() >= 7)},
        {"hypothesis": "H28", "criterion": "mean log LLR (returns, 10 ms–1 s) CI > 0 on every symbol",
         "n_symbols_meeting": int((h28["lo"] > 0).sum()), "n_required": n, "supported": bool((h28["lo"] > 0).all())},
        {"hypothesis": "H29", "criterion": "against − with 1 s markout CI < 0 on every symbol, both models",
         "n_symbols_meeting": int((h29m["hi"] < 0).sum()), "n_required": 2 * n,
         "supported": bool((h29m["hi"] < 0).all() and len(h29m) == 2 * n)},
    ]
    pd.DataFrame(hyp).to_csv(out / "hypotheses.csv", index=False)

    # ---- figures
    plots.plot_ccf_small_multiples(ccf_mean, order, out / "fig1_ccf_returns.png",
                                   note + f" 10 ms bins, exchange clocks. Mean over {len(DAYS)} days.")
    plots.plot_llr_dots(llr, order, out / "fig2_lead_lag_ratio.png",
                        note + " Mean log LLR over days ± 1.96 s.e.; > 0: the perpetual leads.")
    plots.plot_gain_vs_delta(gsum, order, out / "fig3_r2_gain_vs_spot_delay.png",
                             note + " Walk-forward, 8 test days, mean ± 1.96 s.e.")
    plots.plot_maker_groups(mks, order, out / "fig4_maker_by_spot_flow.png",
                            note + f" Phase 4 random orders, L = 5 ms, rest 1 s; spot flow over the previous "
                            f"second, δ_s = {L0} ms. Mean over days ± 1.96 s.e.")

    plots.plot_ccf_1ms_by_period(ccf1, order, out / "fig5_ccf_1ms_signed_volume.png",
                                 note + " Exploratory: 1 ms bins, exchange clocks, signed quote volume; mean over "
                                 "the days of each period.")

    run = {"version": __version__, "python": platform.python_version(), "numpy": np.__version__,
           "pandas": pd.__version__, "symbols": a.symbols, "days": [str(d) for d in DAYS],
           "config": {"bin_ms": BIN_MS, "max_lag_bins": MAX_LAG_BINS, "deltas_ms": DELTAS_MS,
                      "default_delta_ms": L0, "maker_window_ms": MAKER_WINDOW_MS,
                      "ccf_1ms_max_lag_ms": CCF1_MAX_LAG_MS, "exploratory_period_split": str(PERIOD_SPLIT), "train_stride": TRAIN_STRIDE,
                      "alphas": ALPHAS, "val_fraction": VAL_FRACTION, "fdusd_from": str(FDUSD_FROM)}}
    (out / "run_metadata.json").write_text(json.dumps(run, indent=1))
    print(pd.DataFrame(hyp).to_string())


if __name__ == "__main__":
    main()

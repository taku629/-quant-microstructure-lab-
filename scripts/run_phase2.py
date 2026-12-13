#!/usr/bin/env python3
"""Phase 2 pipeline (see docs/phase2-plan.md).

Inputs (all free, no API key; downloaded to data/, never committed):
  * Tardis.dev  binance quotes  BTCUSDT 2025-11-01            (Phase 1 day)
  * Binance     spot trades     BTCUSDT 2025-11-01            (data.binance.vision)
  * Binance     USD-M futures bookTicker BTCUSDT 2023-11-01   (tick-by-tick L1)

Sections:
  B  trades validation and trade/quote alignment         (H5)
  C  trade-flow features: contemporaneous vs predictive   (H6)
  D  ridge models with validation-only tuning + bootstrap (H6)
  E  Stoikov micro-price                                  (H7)
  F  cost / break-even analysis                           (H8)
  G  tick-by-tick vs conflated top of book                (H9)

Usage:
    python scripts/run_phase2.py
"""

from __future__ import annotations

import argparse
import datetime as dt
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
    conflation,
    costs,
    data,
    features,
    inference,
    labels,
    microprice,
    models,
    pipeline,
    plots,
    trades,
)
from qml.clean import validate_and_clean  # noqa: E402

HORIZONS = labels.HORIZONS_MS
GRID_MS = pipeline.GRID_MS
TICK_SPOT = 0.01
TICK_FUT = 0.1
TRADE_DELAY_MS = 5.0
TRADE_DELAY_SENS_MS = 50.0
BOOT = {"n_boot": 1000, "seed": 20261213}
BLOCK_SECONDS = 60.0
ALPHAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
CONFLATION_DELAYS_MS = [0, 1, 2, 5, 10, 20, 50, 100, 250]
FEES_BPS = [0.0, 10.0]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", default="2025-11-01", help="quotes + spot trades day")
    p.add_argument("--tick-date", default="2023-11-01", help="futures bookTicker day")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase2"))
    p.add_argument("--skip-conflation", action="store_true", help="skip section G (large file)")
    return p.parse_args()


def block_len(stride_ms: float) -> int:
    return max(1, int(round(BLOCK_SECONDS * 1000 / stride_ms)))


def r2_zero(y, yhat):
    return analysis.oos_r2(y, yhat)


def main():
    a = parse_args()
    date = dt.date.fromisoformat(a.date)
    tick_date = dt.date.fromisoformat(a.tick_date)
    root = Path(a.data_root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"version": __version__, "python": platform.python_version(), "numpy": np.__version__,
                  "pandas": pd.__version__, "bootstrap": BOOT | {"block_seconds": BLOCK_SECONDS},
                  "trade_delay_ms": TRADE_DELAY_MS, "inputs": {}}

    # A. Quotes (Phase 1 day) ---------------------------------------------------
    qraw = data.raw_path(root, "binance", "quotes", date, a.symbol)
    if not qraw.exists():
        data.download("binance", "quotes", date, a.symbol, qraw)
    meta["inputs"]["tardis_quotes"] = {"url": data.dataset_url("binance", "quotes", date, a.symbol),
                                       "sha256": data.sha256(qraw)}
    ev, _ = pipeline.build_quote_events(qraw)
    g, bounds, day_end = pipeline.build_grid(ev, HORIZONS, GRID_MS)
    t_grid = g["t_us"].to_numpy()

    # B. Trades: validation and alignment -------------------------------------
    traw = binance_archive.download("spot", "trades", a.symbol, date, root)
    meta["inputs"]["binance_spot_trades"] = {"url": binance_archive.archive_url("spot", "trades", a.symbol, date),
                                             "sha256": data.sha256(traw)}
    tr, trep = trades.validate_trades(binance_archive.load_spot_trades(traw))
    tr = trades.sign_trades(tr, int(TRADE_DELAY_MS * 1000))
    meta["trades_validation"] = trep.to_dict()
    q_ex = ev.sort_values(["timestamp", "seq"], kind="mergesort").reset_index(drop=True)
    al = trades.align_with_quotes(tr, q_ex, TICK_SPOT)
    first = np.r_[True, (np.diff(tr["time_us"].to_numpy()) != 0) | (np.diff(tr["sign"].to_numpy()) != 0)]
    loc = pd.DataFrame({
        "all trades": al["location"].value_counts(normalize=True),
        "first fill of each taker group": al.loc[first, "location"].value_counts(normalize=True),
    }).fillna(0.0)
    loc.to_csv(out / "trade_locations.csv", float_format="%.6g")
    shift_rows = []
    for s in (-100, -50, -20, 0, 20, 50, 100):
        qs = q_ex.assign(timestamp=q_ex["timestamp"] + s * 1000)
        als = trades.align_with_quotes(tr, qs, TICK_SPOT)
        shift_rows.append({"quote_clock_shift_ms": s, "share_outside_bbo": float((als["dist_ticks"] > 0).mean())})
    pd.DataFrame(shift_rows).to_csv(out / "trade_location_clock_shift.csv", index=False, float_format="%.6g")
    meta["trade_alignment"] = {
        "n_trades": len(tr), "n_taker_groups": int(first.sum()),
        "share_outside_bbo_all": float((al["dist_ticks"] > 0).mean()),
        "share_outside_bbo_first_fill": float((al.loc[first, "dist_ticks"] > 0).mean()),
        "median_dist_ticks_outside_first_fill": float(al.loc[first & (al["dist_ticks"] > 0), "dist_ticks"].median()),
        "aggressor_consistent_share_at_touch": float(
            ((al["sign"] == 1) & (al["location"] == "at_ask")).sum() + ((al["sign"] == -1) & (al["location"] == "at_bid")).sum()
        ) / max(1, int(al["location"].isin(["at_ask", "at_bid"]).sum())),
    }
    note_q = (f"Data: Tardis.dev binance quotes + data.binance.vision spot trades, {a.symbol} {date} (UTC). "
              f"Test period; non-overlapping samples; {BOOT['n_boot']} moving-block bootstrap draws, {BLOCK_SECONDS:.0f} s blocks.")
    plots.plot_trade_locations(loc, out / "fig1_trade_locations.png",
                               f"Data: Tardis.dev binance quotes + data.binance.vision spot trades, {a.symbol} {date}. "
                               f"n={len(tr):,} trades, {int(first.sum()):,} taker groups (same µs, same side).")

    # C. Trade-flow features ------------------------------------------------------
    for h in HORIZONS:
        g = pd.concat([g, trades.trade_flow_features(tr, t_grid, h)], axis=1)
    i_q = labels.asof_index(ev["local_timestamp"].to_numpy(), t_grid)
    quote_ex_at_t = ev["timestamp"].to_numpy()[np.maximum(i_q, 0)]
    for h in HORIZONS:
        fresh, stale = trades.split_flow_by_quote_time(tr, t_grid, h, quote_ex_at_t)
        g[f"tfifresh_{h}ms"], g[f"tfistale_{h}ms"] = fresh, stale
    tr_sens = trades.sign_trades(tr, int(TRADE_DELAY_SENS_MS * 1000))
    for h in HORIZONS:
        g[f"tfi50_{h}ms"] = trades.window_sum(tr_sens["avail_us"].to_numpy(), tr_sens["signed_qty"].to_numpy(), t_grid, h)

    stat_rows, qtables = [], {}
    for h in HORIZONS:
        nov = analysis.nonoverlap_mask(t_grid, h, GRID_MS)
        bl = block_len(max(h, GRID_MS))
        te = g[nov & (g["split"] == "test")]
        y, ypast = te[f"ret_{h}ms"].to_numpy(), te[f"pastret_{h}ms"].to_numpy()
        for name, col in (("OBI", "obi"), ("OFI", f"ofi_{h}ms"), ("TFI", f"tfi_{h}ms"),
                          ("TFI (δ=50 ms)", f"tfi50_{h}ms"), ("normalised TFI", f"ntfi_{h}ms"),
                          ("TFI: trades after observed quote", f"tfifresh_{h}ms"),
                          ("TFI: trades already in quote", f"tfistale_{h}ms")):
            x = te[col].to_numpy()
            ci = inference.block_bootstrap(analysis.pearson, (x, y), bl, **BOOT)
            hr, nhr = analysis.hit_rate(x, y)
            stat_rows.append({"feature": name, "horizon_ms": h, "n": ci["n"], "share_nonzero": float(np.mean(x != 0)),
                              "pred_corr": ci["point"],
                              "pred_corr_lo": ci["lo"], "pred_corr_hi": ci["hi"],
                              "contemp_corr": analysis.pearson(x, ypast), "hit_rate": hr, "n_hit": nhr})
        for f in ("tfi",):
            for split in ("train", "test"):
                s = g[nov & (g["split"] == split)]
                qtables[(h, split)] = analysis.quantile_table(s[f"{f}_{h}ms"].to_numpy(), s[f"ret_{h}ms"].to_numpy())
    corr_stats = pd.DataFrame(stat_rows)
    corr_stats.to_csv(out / "correlations_with_ci.csv", index=False, float_format="%.6g")
    plots.plot_quantile_panels(qtables, "TFI(t-h, t]", out / "fig4_tfi_deciles.png", note_q, HORIZONS)

    # D. Ridge models -----------------------------------------------------------
    model_sets = {
        "OBI": ["obi"],
        "OBI+OFI": ["obi", "ofi_{h}ms"],
        "OBI+OFI+TFI": ["obi", "ofi_{h}ms", "tfi_{h}ms", "ntfi_{h}ms", "ntrades_{h}ms"],
        "OBI+OFI+stale TFI": ["obi", "ofi_{h}ms", "tfistale_{h}ms"],
    }
    ridge_rows, preds = [], {}
    for h in HORIZONS:
        nov = analysis.nonoverlap_mask(t_grid, h, GRID_MS)
        y_col = f"ret_{h}ms"
        trn = g[g["split"] == "train"]  # all train rows: overlapping labels do not bias OLS point estimates
        val = g[nov & (g["split"] == "val")]
        tst = g[nov & (g["split"] == "test")]
        bl = block_len(max(h, GRID_MS))
        for mname, cols in model_sets.items():
            cols = [c.format(h=h) for c in cols]
            alpha, val_scores = models.select_alpha(
                trn[cols].to_numpy(), trn[y_col].to_numpy(), val[cols].to_numpy(), val[y_col].to_numpy(),
                ALPHAS, r2_zero)
            mdl = models.fit_ridge(trn[cols].to_numpy(), trn[y_col].to_numpy(), alpha)
            p_te = mdl.predict(tst[cols].to_numpy())
            preds[(h, mname)] = (mdl, cols)
            ci = inference.block_bootstrap(r2_zero, (tst[y_col].to_numpy(), p_te), bl, **BOOT)
            ridge_rows.append({"horizon_ms": h, "model": mname, "alpha": alpha, "val_r2": val_scores[alpha],
                               "point": ci["point"], "lo": ci["lo"], "hi": ci["hi"], "n_test": ci["n"],
                               "coef_std": json.dumps(dict(zip(cols, np.round(mdl.coef, 6).tolist())))})
        # incremental value of trade flow on identical bootstrap resamples
        m_all, c_all = preds[(h, "OBI+OFI+TFI")]
        m_base, c_base = preds[(h, "OBI+OFI")]
        pa, pb = m_all.predict(tst[c_all].to_numpy()), m_base.predict(tst[c_base].to_numpy())
        ci = inference.block_bootstrap(lambda y, p1, p2: r2_zero(y, p1) - r2_zero(y, p2),
                                       (tst[y_col].to_numpy(), pa, pb), bl, **BOOT)
        ridge_rows.append({"horizon_ms": h, "model": "Δ(TFI) = all − OBI+OFI", "alpha": np.nan, "val_r2": np.nan,
                           "point": ci["point"], "lo": ci["lo"], "hi": ci["hi"], "n_test": ci["n"], "coef_std": ""})
        m_st, c_st = preds[(h, "OBI+OFI+stale TFI")]
        ps = m_st.predict(tst[c_st].to_numpy())
        ci = inference.block_bootstrap(lambda y, p1, p2: r2_zero(y, p1) - r2_zero(y, p2),
                                       (tst[y_col].to_numpy(), ps, pb), bl, **BOOT)
        ridge_rows.append({"horizon_ms": h, "model": "Δ(stale TFI) = stale − OBI+OFI", "alpha": np.nan, "val_r2": np.nan,
                           "point": ci["point"], "lo": ci["lo"], "hi": ci["hi"], "n_test": ci["n"], "coef_std": ""})
    ridge = pd.DataFrame(ridge_rows)
    ridge.to_csv(out / "ridge_oos_r2.csv", index=False, float_format="%.6g")
    plots.plot_ci_bars(ridge[~ridge["model"].str.startswith("Δ")].rename(columns={"horizon_ms": "horizon (ms)"}),
                       "horizon (ms)", "model", out / "fig2_ridge_oos_r2.png",
                       "Test OOS R² vs zero forecast\n(95% block-bootstrap CI)",
                       "Ridge models fitted on train, α chosen on validation", note_q)

    # E. Stoikov micro-price ----------------------------------------------------------
    imb = (g["obi"].to_numpy() + 1) / 2
    spr = g["spread"].to_numpy() / TICK_SPOT
    is_tr = (g["split"] == "train").to_numpy()
    valid_pair = is_tr[:-1] & is_tr[1:] & (np.diff(t_grid) == GRID_MS * 1000)
    mps = {
        "Stoikov micro-price (|ΔM| ≤ 1 tick)": microprice.fit(imb, spr, g["mid"].to_numpy(), TICK_SPOT, n_imb=10,
                                                             n_spread=1, max_jump_ticks=1.0, valid_pair=valid_pair),
        "Stoikov micro-price (all jumps)": microprice.fit(imb, spr, g["mid"].to_numpy(), TICK_SPOT, n_imb=10,
                                                         n_spread=1, max_jump_ticks=None, valid_pair=valid_pair),
    }
    centres = (np.arange(10) + 0.5) / 10
    adj = pd.DataFrame({"imb_bin": np.arange(10), "imb_mid": centres,
                        "weighted mid − mid": centres - 0.5})  # (P_w - mid)/tick = I - 1/2 for a 1-tick spread
    for name, m in mps.items():
        adj[name.replace("Stoikov micro-price", "micro-price") + " − mid"] = m.g[:10] / TICK_SPOT
    adj["one-step G1 (all jumps), ticks"] = mps["Stoikov micro-price (all jumps)"].G1[:10] / TICK_SPOT
    adj["count_symmetrised"] = mps["Stoikov micro-price (all jumps)"].counts[:10]
    adj.to_csv(out / "microprice_adjustment.csv", index=False, float_format="%.6g")
    mp0 = mps["Stoikov micro-price (|ΔM| ≤ 1 tick)"]
    plots.plot_microprice(adj, out / "fig3_microprice_adjustment.png",
                          f"Data: Tardis.dev binance quotes {a.symbol} {date}, train, 100 ms samples, 10 bins, symmetrised, 6 iter.\n"
                          f"{mp0.n_discarded:,} of {mp0.n_changes:,} train mid changes exceed 1 tick and are discarded by this estimator.")
    stride = analysis.nonoverlap_mask(t_grid, 1000, GRID_MS)
    te = g[stride & (g["split"] == "test")].reset_index(drop=True)
    mid_te = te["mid"].to_numpy()
    fc = {
        "mid": mid_te,
        "weighted mid": mid_te * (1 + te["wmid_dev_bps"].to_numpy() / 1e4),
    }
    for name, m in mps.items():
        fc[name] = mid_te + np.nan_to_num(
            m.adjustment((te["obi"].to_numpy() + 1) / 2, te["spread"].to_numpy() / TICK_SPOT), nan=0.0)
    fc["one-step G1 (all jumps)"] = mid_te + np.nan_to_num(mps["Stoikov micro-price (all jumps)"].adjustment(
        (te["obi"].to_numpy() + 1) / 2, te["spread"].to_numpy() / TICK_SPOT, first_term_only=True), nan=0.0)
    targets = {"next mid change": microprice.next_mid_change(
        ev["local_timestamp"].to_numpy(), ev["mid"].to_numpy(), te["t_us"].to_numpy(), day_end)[0]}
    for h in (1000, 5000):
        targets[f"mid at t+{h // 1000} s"] = mid_te * np.exp(te[f"ret_{h}ms"].to_numpy() / 1e4)
    mp_rows = []

    def mse_ratio(tgt, f1, f0):
        m = np.isfinite(tgt)
        return float(np.mean((tgt[m] - f1[m]) ** 2) / np.mean((tgt[m] - f0[m]) ** 2))

    for tname, tgt in targets.items():
        for fname in ["weighted mid", *mps, "one-step G1 (all jumps)"]:
            for base in ("mid", "weighted mid"):
                if fname == base:
                    continue
                ci = inference.block_bootstrap(mse_ratio, (tgt, fc[fname], fc[base]), block_len(1000), **BOOT)
                mp_rows.append({"target": tname, "forecast": fname, "baseline": base, "mse_ratio": ci["point"],
                                "lo": ci["lo"], "hi": ci["hi"], "n": int(np.isfinite(tgt).sum())})
    mp_tab = pd.DataFrame(mp_rows)
    mp_tab.to_csv(out / "microprice_mse.csv", index=False, float_format="%.6g")
    meta["microprice"] = {"n_imb": 10, "n_spread": 1, "iterations": 6,
                          "variants": {k: {"last_iteration_change_ticks": m.converged_change / TICK_SPOT,
                                           "n_train_mid_changes": m.n_changes, "n_discarded": m.n_discarded}
                                       for k, m in mps.items()},
                          "share_test_samples_outside_state_space": float(np.mean(np.rint(te["spread"].to_numpy() / TICK_SPOT) != 1))}

    # F. Costs ---------------------------------------------------------------------
    cost_rows = []
    for h, mname in [(h, m) for h in (1000, 5000) for m in ("OBI+OFI", "OBI+OFI+TFI")]:
        mdl, cols = preds[(h, mname)]
        trn = g[g["split"] == "train"]
        qs = np.nanquantile(np.abs(mdl.predict(trn[cols].to_numpy())), [0.9, 0.99, 0.999])
        tst = g[analysis.nonoverlap_mask(t_grid, h, GRID_MS) & (g["split"] == "test")]
        pred = mdl.predict(tst[cols].to_numpy())
        exe = costs.executable_returns(ev, tst["t_us"].to_numpy(), h, TRADE_DELAY_MS, day_end)
        for qlev, thr in zip(("p90", "p99", "p99.9"), qs):
            for fee in FEES_BPS:
                r = costs.taker_rule(pred, exe, float(thr), fee)
                cost_rows.append({"horizon_ms": h, "model": mname, "threshold": f"train |pred| {qlev}"} | r)
    cost_tab = pd.DataFrame(cost_rows)
    cost_tab.to_csv(out / "cost_breakeven.csv", index=False, float_format="%.6g")
    meta["mean_spread_bps_test"] = float(g.loc[g["split"] == "test", "spread_bps"].mean())

    # G. Tick-by-tick vs conflated ------------------------------------------------------------
    if not a.skip_conflation:
        braw = binance_archive.download("futures/um", "bookTicker", a.symbol, tick_date, root)
        meta["inputs"]["binance_futures_bookticker"] = {
            "url": binance_archive.archive_url("futures/um", "bookTicker", a.symbol, tick_date),
            "sha256": data.sha256(braw)}
        meta["conflation"] = conflation_study(braw, out, a.symbol, tick_date)

    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    with pd.option_context("display.width", 220, "display.max_rows", 300, "display.max_colwidth", 60):
        print(json.dumps(meta, indent=2, default=str))
        print(loc.round(4))
        print(corr_stats.round(4).to_string())
        print(ridge.drop(columns="coef_std").round(5).to_string())
        print(mp_tab.round(4).to_string())
        print(adj.round(4).to_string())
        print(cost_tab.round(4).to_string())


def conflation_study(braw: Path, out: Path, symbol: str, day: dt.date) -> dict:
    """Section G: same signal from the tick-by-tick feed vs the feed conflated to 100 ms.

    Futures bookTicker has no capture timestamp; the decision clock is the
    exchange ``event_time`` (stored in the ``local_timestamp`` column so that
    the Phase 1 code can be reused) plus the reaction delay d.
    """
    raw = binance_archive.load_futures_bookticker(braw)
    df = raw.rename(columns={"transaction_time_us": "timestamp", "event_time_us": "local_timestamp"})
    df["seq"] = df["update_id"].rank(method="first").astype(np.int64)
    clean, rep = validate_and_clean(df)
    E = features.build_event_features(clean, ofi_windows_ms=())
    C = conflation.conflate(E, "local_timestamp", 100_000)
    C["timestamp"] = C["local_timestamp"]
    C["seq"] = np.arange(len(C))
    C = features.build_event_features(C, ofi_windows_ms=())
    ts = E["local_timestamp"].to_numpy()
    end = int(ts[-1])
    step_ms = 10
    grid = labels.make_grid(ts, step_ms)
    rows = []
    for h in (100, 1000):
        stride = analysis.nonoverlap_mask(grid, h, step_ms)
        t = grid[stride]
        t = t[t >= ts[0] + 5_000_000]
        feats = {}
        for feed, X in (("tick-by-tick", E), ("conflated 100 ms", C)):
            xt = X["local_timestamp"].to_numpy()
            idx = labels.asof_index(xt, t)
            feats[(feed, "obi")] = np.where(idx >= 0, X["obi"].to_numpy()[np.maximum(idx, 0)], np.nan)
            feats[(feed, "ofi")] = features.ofi_over_window(X, t, h)
        for d in CONFLATION_DELAYS_MS:
            y = labels.forward_returns(E, t, (h,), end, delay_ms=d)[f"ret_{h}ms"].to_numpy()
            for (feed, f), x in feats.items():
                hr, n = analysis.hit_rate(x, y)
                rows.append({"feed": feed, "feature": f, "horizon_ms": h, "delay_ms": d, "hit_rate": hr,
                             "n_nonzero": n, "corr": analysis.pearson(x, y), "n": int(np.isfinite(y).sum())})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "conflation_latency.csv", index=False, float_format="%.6g")
    plots.plot_conflation(tab, out / "fig5_conflation_latency.png",
                          f"Data: data.binance.vision USD-M futures bookTicker {symbol} {day} (UTC), n={len(E):,} updates; "
                          f"decisions every {step_ms} ms on the exchange event clock; non-overlapping per horizon; whole day, nothing fitted.")
    dE = np.diff(ts) / 1000
    midE, midC = E["mid"].to_numpy(), C["mid"].to_numpy()
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(tab.round(4).to_string())
    return {
        "cleaning": rep.to_dict(),
        "n_tick_updates": len(E), "n_conflated_updates": len(C),
        "tick_interarrival_ms": dict(zip(["p10", "p50", "p90", "p99"], np.quantile(dE, [0.1, 0.5, 0.9, 0.99]).tolist())),
        "share_updates_same_ms_as_previous": float(np.mean(dE == 0)),
        "n_mid_changes_tick": int(np.sum(np.diff(midE) != 0)),
        "n_mid_changes_conflated": int(np.sum(np.diff(midC) != 0)),
        "event_minus_transaction_ms": dict(zip(["p50", "p99", "max"], np.quantile(
            (E["local_timestamp"] - E["timestamp"]).to_numpy() / 1000, [0.5, 0.99, 1.0]).tolist())),
        "spread_1tick_share": float(np.mean(np.rint(E["spread"].to_numpy() / TICK_FUT) == 1)),
    }


if __name__ == "__main__":
    main()

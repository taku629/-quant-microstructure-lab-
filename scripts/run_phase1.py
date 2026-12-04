#!/usr/bin/env python3
"""Phase 1 end-to-end pipeline: download -> validate/clean -> Parquet -> features ->
labels -> chronological splits -> statistics -> figures.

Usage:
    python scripts/run_phase1.py --date 2025-11-01 --symbol BTCUSDT

All outputs that derive from third-party data and could reconstruct it
(raw CSV, cleaned Parquet) go to data/ (git-ignored). Only aggregate statistics
and figures are written to reports/.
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

from qml import __version__, analysis, data, features, labels, plots, splits  # noqa: E402
from qml.clean import validate_and_clean  # noqa: E402

GRID_MS = 100
HORIZONS = labels.HORIZONS_MS
DELAYS_MS = (0, 0.5, 1, 2, 5, 10, 50, 100, 250)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exchange", default="binance")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--date", default="2025-11-01", help="first day of a month (free tier)")
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase1"))
    p.add_argument("--raw-file", default=None, help="use an already downloaded CSV.gz")
    return p.parse_args()


def main():
    a = parse_args()
    date = dt.date.fromisoformat(a.date)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(a.data_root)

    # 1. Acquire --------------------------------------------------------------
    raw = Path(a.raw_file) if a.raw_file else data.raw_path(data_root, a.exchange, "quotes", date, a.symbol)
    if not raw.exists():
        print(f"downloading {data.dataset_url(a.exchange, 'quotes', date, a.symbol)}")
        data.download(a.exchange, "quotes", date, a.symbol, raw)
    raw_sha = data.sha256(raw)
    print(f"raw file {raw} sha256={raw_sha}")

    # 2. Load, validate, clean, persist ---------------------------------------
    df = data.load_quotes_csv(raw)

    clean, rep = validate_and_clean(df)
    print("cleaning:", rep.to_dict())
    ev = features.build_event_features(clean)
    proc = data_root / "processed" / a.exchange / f"{a.symbol}_quotes_{date}.parquet"
    data.write_parquet(ev, proc)

    # The day is [00:00, 24:00) UTC; data end = last observed event.
    day_start = int(pd.Timestamp(date, tz="UTC").value // 1000)
    day_end = int(ev["local_timestamp"].iloc[-1])

    # 3. Point-in-time grid, features, labels, splits ------------------------
    grid_t = labels.make_grid(ev["local_timestamp"].to_numpy(), GRID_MS)
    g = labels.sample_on_grid(ev, grid_t, ["mid", "spread", "spread_bps", "obi", "wmid_dev_bps"])
    for w in HORIZONS:
        g[f"ofi_{w}ms"] = features.ofi_over_window(ev, g["t_us"].to_numpy(), w)
    g = pd.concat(
        [g, labels.forward_returns(ev, g["t_us"].to_numpy(), HORIZONS, day_end),
         labels.backward_returns(ev, g["t_us"].to_numpy(), HORIZONS)],
        axis=1,
    )
    bounds = splits.chronological_bounds(int(g["t_us"].iloc[0]), day_end)
    g["split"] = splits.assign_split(g["t_us"].to_numpy(), bounds, max(HORIZONS) * 1000)
    data.write_parquet(g, data_root / "processed" / a.exchange / f"{a.symbol}_grid{GRID_MS}ms_{date}.parquet")

    # 4. Statistics -----------------------------------------------------------
    rows, qtables = [], {}
    pred_feats = {"obi": "obi", "wmid_dev_bps": "wmid_dev_bps"}
    for h in HORIZONS:
        pred_feats_h = dict(pred_feats, **{f"ofi_{h}ms": f"ofi_{h}ms"})
        nov = analysis.nonoverlap_mask(g["t_us"].to_numpy(), h, GRID_MS)
        y_name, ypast = f"ret_{h}ms", f"pastret_{h}ms"
        tr = g[nov & (g["split"] == "train")]
        for fname in pred_feats_h:
            b0, b1 = analysis.ols_fit(tr[fname].to_numpy(), tr[y_name].to_numpy())
            for split in ("train", "val", "test"):
                s = g[nov & (g["split"] == split)]
                x, y = s[fname].to_numpy(), s[y_name].to_numpy()
                hr, nhr = analysis.hit_rate(x, y)
                rows.append(dict(
                    feature=fname.replace(f"_{h}ms", "_h") if fname.startswith("ofi") else fname,
                    horizon_ms=h, split=split, kind="predictive", n=int(np.isfinite(y).sum()),
                    corr=analysis.pearson(x, y), spearman=analysis.spearman(x, y),
                    r2_oos=analysis.oos_r2(y, b0 + b1 * x) if split != "train" else np.nan,
                    beta_train=b1, hit_rate=hr, n_hit=nhr,
                    frac_zero_ret=float(np.mean(y[np.isfinite(y)] == 0)),
                ))
                xc = s[fname].to_numpy()
                yc = s[ypast].to_numpy()
                rows.append(dict(
                    feature=rows[-1]["feature"], horizon_ms=h, split=split, kind="contemporaneous",
                    n=int(np.isfinite(yc).sum()), corr=analysis.pearson(xc, yc),
                    spearman=analysis.spearman(xc, yc),
                ))
                if fname in ("obi", f"ofi_{h}ms") and split in ("train", "test"):
                    qtables[(fname.split("_")[0], h, split)] = analysis.quantile_table(x, y)
    stats = pd.DataFrame(rows)

    # Latency sensitivity: same signal at t, return measured from t+d (reaction delay).
    lat_rows = []
    test = g[g["split"] == "test"].reset_index(drop=True)
    for h in (100, 1000):
        nov = analysis.nonoverlap_mask(test["t_us"].to_numpy(), h, GRID_MS)
        tt = test[nov]
        for d in DELAYS_MS:
            y = labels.forward_returns(ev, tt["t_us"].to_numpy(), (h,), day_end, delay_ms=d)[f"ret_{h}ms"].to_numpy()
            for fname in ("obi", f"ofi_{h}ms"):
                x = tt[fname].to_numpy()
                hr, nhr = analysis.hit_rate(x, y)
                lat_rows.append(dict(feature=fname.split("_")[0], horizon_ms=h, delay_ms=d,
                                     corr=analysis.pearson(x, y), hit_rate=hr, n_nonzero=nhr,
                                     mean_abs_ret_bps=float(np.nanmean(np.abs(y)))))
    latsens = pd.DataFrame(lat_rows)
    latsens.to_csv(out / "latency_sensitivity.csv", index=False, float_format="%.6g")
    plots.plot_latency_sensitivity(latsens, out / "fig5_latency_sensitivity.png",
                                   f"Data: Tardis.dev {a.exchange} quotes {a.symbol} {date}, test period only.")
    stats.to_csv(out / "feature_stats.csv", index=False, float_format="%.6g")

    # 5. Figures ---------------------------------------------------------------
    note = (f"Data: Tardis.dev {a.exchange} quotes {a.symbol} {date} (UTC), n={len(ev):,} cleaned updates. "
            f"Splits: chronological 60/20/20 with {max(HORIZONS)} ms purge.")
    sec = labels.sample_on_grid(ev, labels.make_grid(ev["local_timestamp"].to_numpy(), 1000), ["mid", "spread_bps"])
    cnt = np.diff(np.searchsorted(ev["local_timestamp"].to_numpy(), np.append(sec["t_us"].to_numpy() - 1_000_000, sec["t_us"].iloc[-1]), side="right"))
    sec["quote_rate"] = cnt
    sec.attrs["split_edges"] = list(zip(["val", "test"], [b[0] for b in bounds[1:]]))
    plots.plot_overview(sec, out / "fig1_overview.png", note)
    plots.plot_distributions(ev, out / "fig2_distributions.png", note)
    for f, lab in (("obi", "OBI"), ("ofi", "OFI(t-h, t]")):
        plots.plot_quantile_panels({(h, s): qtables[(f, h, s)] for (ff, h, s) in qtables if ff == f},
                                   lab, out / f"fig3_{f}_deciles.png", note, HORIZONS)
    plots.plot_contemp_vs_pred(stats[(stats.split == "test")], out / "fig4_contemporaneous_vs_predictive.png", note)

    # 6. Metadata -------------------------------------------------------------
    lat = ev["latency_us"].to_numpy()
    meta = dict(
        version=__version__, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        source=data.dataset_url(a.exchange, "quotes", date, a.symbol), raw_sha256=raw_sha,
        cleaning=rep.to_dict(), grid_ms=GRID_MS, horizons_ms=list(HORIZONS),
        split_bounds_utc=[[str(pd.to_datetime(lo, unit="us", utc=True)), str(pd.to_datetime(hi, unit="us", utc=True))] for lo, hi in bounds],
        split_counts=g["split"].value_counts(dropna=False).astype(int).to_dict() | {"purged_or_none": int(g["split"].isna().sum())},
        day_start_utc=str(pd.to_datetime(day_start, unit="us", utc=True)),
        first_event_utc=str(pd.to_datetime(ev["local_timestamp"].iloc[0], unit="us", utc=True)),
        last_event_utc=str(pd.to_datetime(day_end, unit="us", utc=True)),
        latency_ms=dict(zip(["p1", "p50", "p90", "p99", "p99.9", "max"],
                            [float(v) / 1000 for v in np.quantile(lat, [0.01, 0.5, 0.9, 0.99, 0.999, 1.0])])),
        spread_ticks_share={str(k): float(v) for k, v in (pd.Series(np.round(ev["spread"] / 0.01).astype(int)).value_counts(normalize=True).head(5)).items()},
        max_gap_between_updates_s=float(np.diff(ev["local_timestamp"].to_numpy()).max() / 1e6),
        grid_age_ms_p99=float(np.quantile(g["age_us"], 0.99) / 1000),
    )
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta, indent=2, default=str))
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(stats[stats.split == "test"].round(4).to_string())
        print(latsens.round(4).to_string())


if __name__ == "__main__":
    main()

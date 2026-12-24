#!/usr/bin/env python3
"""Phase 5 pipeline (see docs/phase5-plan.md): queue priority at new touch levels.

Panel: the Phase 4 symbols and days (Binance USD-M bookTicker + trades,
data.binance.vision, no key). Strategies: random (every 1 s), new level, revealed
level; latencies 1/5/20/50 ms; pessimistic and proportional queue models.

Stages:
  1  per symbol-day: panel, touch events, simulations; cached under data/processed/phase5/<symbol>/
  2  per symbol-day statistics, paired comparisons, hypothesis tables, figures

Usage:
    python scripts/run_phase5.py            # uses the cache when present
    python scripts/run_phase5.py --rebuild  # rebuild per-day caches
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

from qml import __version__, data, labels, levels, lobsim, panel, plots, xsection  # noqa: E402

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT"]
DAYS = [dt.date(2023, m, 1) for m in range(6, 13)] + [dt.date(2024, m, 1) for m in (1, 2, 3)]
LATENCIES_MS = (1, 5, 20, 50)
DEFAULT_LATENCY_MS = 5
QUEUE_MODELS = {"pessimistic": lobsim.PESSIMISTIC, "proportional": lobsim.PROPORTIONAL}
DECISION_EVERY_MS = 1000
REST_MS = 1000
LONG_REST_MS = 10_000  # secondary, at the default latency, random and new-level only
MARKOUT_MS = (0, 100, 1000, 5000, 30000)
MK = [f"markout_{t}ms" for t in MARKOUT_MS]
RANDOM = "random"
STRATEGIES = (RANDOM, levels.NEW, levels.REVEALED)
LARGE_TICK_BPS = 1.0  # H23
FILL_REASONS = (lobsim.REASON_QUEUE, lobsim.REASON_TRADE_THROUGH, lobsim.REASON_OPPOSITE_TOUCH)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "reports" / "phase5"))
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--symbols", nargs="*", default=SYMBOLS, help="subset, for debugging only")
    return p.parse_args()


# ----------------------------------------------------------------------------- stage 1
def decisions(d: panel.Day) -> pd.DataFrame:
    """All orders to simulate: t_obs_us, side, price, strategy, size_at_event, obi."""
    book = d.book
    obs_t = book["local_timestamp"].to_numpy()
    grid_t = d.grid["t_us"].to_numpy()
    # random: identical to the Phase 3/4 rule (1 s multiples on the grid, both sides)
    dec_t = grid_t[(grid_t % (DECISION_EVERY_MS * 1000)) == 0]
    i = labels.asof_index(obs_t, dec_t)
    dec_t, i = dec_t[i >= 0], i[i >= 0]
    side = np.tile([1, -1], len(dec_t))
    ii = np.repeat(i, 2)
    rnd = pd.DataFrame({
        "t_obs_us": np.repeat(dec_t, 2), "side": side.astype(np.int8),
        "price": np.where(side > 0, book["bid_price"].to_numpy()[ii], book["ask_price"].to_numpy()[ii]),
        "strategy": RANDOM, "size_at_event": np.nan, "obi": book["obi"].to_numpy()[ii],
    })
    ev = levels.touch_events(book, d.tick).rename(columns={"kind": "strategy"})
    ev = ev[(ev["t_obs_us"] >= grid_t[0]) & (ev["t_obs_us"] <= grid_t[-1])]
    return pd.concat([rnd, ev], ignore_index=True)


def simulate_all(d: panel.Day, dec: pd.DataFrame) -> pd.DataFrame:
    book = d.book
    ex_t = book["timestamp"].to_numpy()
    mid = book["mid"].to_numpy()
    end = int(ex_t[-1])
    mkt = lobsim.Market.from_frames(book, d.trades)
    runs = [(lat, REST_MS, list(STRATEGIES)) for lat in LATENCIES_MS]
    runs.append((DEFAULT_LATENCY_MS, LONG_REST_MS, [RANDOM, levels.NEW]))
    out = []
    for lat, rest, strategies in runs:
        sub = dec[dec["strategy"].isin(strategies)].reset_index(drop=True)
        arrive = sub["t_obs_us"].to_numpy(np.int64) + lat * 1000
        for mname, model in QUEUE_MODELS.items():
            r = lobsim.simulate(mkt, arrive, arrive + rest * 1000, sub["side"].to_numpy(), sub["price"].to_numpy(),
                                model=model, tick=d.tick)
            mk = lobsim.markouts(ex_t, mid, r["fill_t_us"].to_numpy(), sub["side"].to_numpy(),
                                 sub["price"].to_numpy(), MARKOUT_MS, end)
            df = pd.DataFrame({
                "strategy": sub["strategy"].astype("category"), "latency_ms": np.int16(lat),
                "rest_ms": np.int32(rest), "queue_model": mname, "side": sub["side"].astype(np.int8),
                "obi": sub["obi"].astype(np.float32), "size_at_event": sub["size_at_event"].astype(np.float32),
                "status": r["status"].to_numpy(np.int8), "fill_reason": r["fill_reason"].to_numpy(np.int8),
                "q0": r["q0"].astype(np.float32),
            })
            for c in MK:
                df[c] = mk[c].astype(np.float32)
            out.append(df)
    res = pd.concat(out, ignore_index=True)
    res["queue_model"] = res["queue_model"].astype("category")
    res["strategy"] = res["strategy"].astype(str).astype("category")
    return res


def stage1(root: Path, symbols: list[str], rebuild: bool) -> None:
    for symbol in symbols:
        cache = root / "processed" / "phase5" / symbol
        cache.mkdir(parents=True, exist_ok=True)
        for day in DAYS:
            f_sim, f_meta = cache / f"sim_{day}.parquet", cache / f"summary_{day}.json"
            if not rebuild and f_sim.exists() and f_meta.exists():
                continue
            print(f"[{symbol} {day}] building", flush=True)
            d = panel.build_day(day, root, symbol, tick=None)
            dec = decisions(d)
            data.write_parquet(simulate_all(d, dec), f_sim)
            n = dec["strategy"].value_counts().to_dict()
            meta = {"symbol": symbol, "date": day.isoformat(), "tick": d.tick,
                    "rel_tick_bps": d.tick / d.summary["mean_mid"] * 1e4,
                    "bookticker_sha256": d.summary["bookticker_sha256"], "trades_sha256": d.summary["trades_sha256"],
                    "n_decisions": {k: int(v) for k, v in n.items()}}
            f_meta.write_text(json.dumps(meta, indent=1))
            del d, dec
            gc.collect()


# ----------------------------------------------------------------------------- stage 2
KEYS = ["strategy", "latency_ms", "rest_ms", "queue_model"]


def day_stats(sim: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, s in sim.groupby(KEYS, observed=True, sort=False):
        placed = s[s["status"] != lobsim.MISSED]
        fills = placed[placed["status"] == lobsim.FILLED]
        row = dict(zip(KEYS, key)) | {
            "n_decisions": len(s), "miss_rate": float((s["status"] == lobsim.MISSED).mean()),
            "fill_rate": float((placed["status"] == lobsim.FILLED).mean()) if len(placed) else np.nan,
            "n_fills": len(fills), "q0_median": float(placed["q0"].median()),
            "race_ratio_median": float((placed["q0"] / placed["size_at_event"]).median())
            if placed["size_at_event"].notna().any() else np.nan,
        }
        row |= {c: float(fills[c].mean()) for c in MK}
        # exploratory (not pre-registered): fills by simulator fill reason
        for r in FILL_REASONS:
            f = fills[fills["fill_reason"] == r]
            row |= {f"share_reason{r}": len(f) / len(fills) if len(fills) else np.nan,
                    f"markout_0ms_reason{r}": float(f["markout_0ms"].mean()) if len(f) else np.nan,
                    f"markout_1000ms_reason{r}": float(f["markout_1000ms"].mean()) if len(f) else np.nan}
        rows.append(row)
    return pd.DataFrame(rows)


def load_stats(root: Path, symbols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats, metas = [], []
    for symbol in symbols:
        cache = root / "processed" / "phase5" / symbol
        for day in DAYS:
            meta = json.loads((cache / f"summary_{day}.json").read_text())
            metas.append({k: v for k, v in meta.items() if k != "n_decisions"}
                         | {f"n_{k.replace(' ', '_')}": v for k, v in meta["n_decisions"].items()})
            st = day_stats(pd.read_parquet(cache / f"sim_{day}.parquet"))
            st.insert(0, "date", day.isoformat())
            st.insert(0, "symbol", symbol)
            stats.append(st)
    return pd.concat(stats, ignore_index=True), pd.DataFrame(metas)


def summarise(df: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=False, observed=True):
        m, se, n = xsection.mean_se(g[value])
        rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)))
                    | {"value": value, "mean": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n_days": n})
    return pd.DataFrame(rows)


def pick(st: pd.DataFrame, strategy: str, lat: int, model: str, rest: int = REST_MS) -> pd.DataFrame:
    s = st[(st.strategy == strategy) & (st.latency_ms == lat) & (st.queue_model == model) & (st.rest_ms == rest)]
    return s.set_index(["symbol", "date"])


def paired(st: pd.DataFrame, a: tuple, b: tuple, value: str = "markout_1000ms") -> pd.DataFrame:
    """Within symbol-day difference a − b; a, b = (strategy, latency, model)."""
    d = (pick(st, *a)[value] - pick(st, *b)[value]).rename("diff").reset_index()
    return summarise(d, ["symbol"], "diff")


def main():
    a = parse_args()
    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stage1(root, a.symbols, a.rebuild)
    st, meta = load_stats(root, a.symbols)
    st.to_csv(out / "daily_stats.csv", index=False, float_format="%.6g")
    meta.to_csv(out / "symbol_day_inputs.csv", index=False, float_format="%.6g")
    rel = meta.groupby("symbol", sort=False)["rel_tick_bps"].mean()
    order = rel.sort_values().index.tolist()

    # ---- levels: means across days for every cell
    cells = pd.concat([summarise(st, ["symbol"] + KEYS, v)
                       for v in ["fill_rate", "miss_rate", "q0_median", "race_ratio_median"] + MK], ignore_index=True)
    cells["rel_tick_bps"] = cells["symbol"].map(rel)
    cells.to_csv(out / "summary_by_cell.csv", index=False, float_format="%.6g")

    L, P, Q = DEFAULT_LATENCY_MS, "proportional", "pessimistic"
    hyp = []
    # H22: new level vs random, L = 5 ms, both models
    h22 = []
    for model in (Q, P):
        t = paired(st, (levels.NEW, L, model), (RANDOM, L, model)).assign(queue_model=model)
        h22.append(t)
    h22 = pd.concat(h22, ignore_index=True)
    h22.to_csv(out / "h22_new_minus_random.csv", index=False, float_format="%.6g")
    hyp.append({"hypothesis": "H22", "criterion": "new − random 1 s markout CI > 0 on every symbol, both models",
                "n_symbols_meeting": int((h22["lo"] > 0).sum()), "n_required": 2 * len(a.symbols),
                "supported": bool((h22["lo"] > 0).all())})
    # H23: new level positive for large-tick symbols, proportional
    new_p = cells[(cells.strategy == levels.NEW) & (cells.latency_ms == L) & (cells.queue_model == P)
                  & (cells.rest_ms == REST_MS) & (cells.value == "markout_1000ms")]
    h23 = new_p[new_p["rel_tick_bps"] >= LARGE_TICK_BPS][["symbol", "rel_tick_bps", "mean", "lo", "hi", "n_days"]]
    h23.to_csv(out / "h23_new_level_large_tick.csv", index=False, float_format="%.6g")
    hyp.append({"hypothesis": "H23", "criterion": f"new-level 1 s markout CI > 0 for rel tick >= {LARGE_TICK_BPS} bp",
                "n_symbols_meeting": int((h23["lo"] > 0).sum()), "n_required": len(h23),
                "supported": bool(len(h23) and (h23["lo"] > 0).all())})
    # H24: latency decline 1 -> 50 ms, new vs random (difference in differences)
    lo_l, hi_l = min(LATENCIES_MS), max(LATENCIES_MS)
    h24 = []
    for model in (P, Q):
        dn = pick(st, levels.NEW, hi_l, model)["markout_1000ms"] - pick(st, levels.NEW, lo_l, model)["markout_1000ms"]
        dr = pick(st, RANDOM, hi_l, model)["markout_1000ms"] - pick(st, RANDOM, lo_l, model)["markout_1000ms"]
        for name, x in (("decline new level", dn), ("decline random", dr), ("difference in differences", dn - dr)):
            h24.append(summarise(x.rename("diff").reset_index(), ["symbol"], "diff").assign(
                comparison=name, queue_model=model))
    h24 = pd.concat(h24, ignore_index=True)
    h24.to_csv(out / "h24_latency.csv", index=False, float_format="%.6g")
    p24 = h24[h24.queue_model == P]
    n_decl = int((p24[p24.comparison == "decline new level"]["hi"] < 0).sum())
    n_did = int((p24[p24.comparison == "difference in differences"]["hi"] < 0).sum())
    hyp.append({"hypothesis": "H24", "criterion": "new-level decline CI < 0 on all symbols and DiD CI < 0 on >= 7",
                "n_symbols_meeting": f"{n_decl} (decline), {n_did} (DiD)", "n_required": f"{len(a.symbols)}, 7",
                "supported": bool(n_decl == len(a.symbols) and n_did >= 7)})
    # H25: revealed vs random, proportional
    h25 = paired(st, (levels.REVEALED, L, P), (RANDOM, L, P)).assign(queue_model=P)
    h25 = pd.concat([h25, paired(st, (levels.REVEALED, L, Q), (RANDOM, L, Q)).assign(queue_model=Q)],
                    ignore_index=True)
    h25.to_csv(out / "h25_revealed_minus_random.csv", index=False, float_format="%.6g")
    hp = h25[h25.queue_model == P]
    hyp.append({"hypothesis": "H25", "criterion": "revealed − random 1 s markout CI < 0 on every symbol, proportional",
                "n_symbols_meeting": int((hp["hi"] < 0).sum()), "n_required": len(a.symbols),
                "supported": bool((hp["hi"] < 0).all())})
    pd.DataFrame(hyp).to_csv(out / "hypotheses.csv", index=False)

    # ---- break-even maker fee (= mean 1 s markout of fills; < 0 means a rebate is needed), L = 5 ms, rest 1 s
    be = cells[(cells.latency_ms == L) & (cells.rest_ms == REST_MS) & (cells.value == "markout_1000ms")]
    be = be.rename(columns={"mean": "break_even_fee_bps"})[
        ["symbol", "strategy", "queue_model", "break_even_fee_bps", "lo", "hi", "n_days", "rel_tick_bps"]]
    be.to_csv(out / "break_even_fee.csv", index=False, float_format="%.6g")

    # ---- secondary (descriptive): 10 s rest at L = 5 ms, new level vs random
    sec = cells[(cells.rest_ms == LONG_REST_MS) & cells.value.isin(["fill_rate", "markout_0ms", "markout_1000ms",
                                                                     "markout_30000ms"])]
    sec = pd.concat([sec] + [paired(st, (levels.NEW, L, m, LONG_REST_MS), (RANDOM, L, m, LONG_REST_MS))
                             .assign(strategy="new level − random", queue_model=m, latency_ms=L, rest_ms=LONG_REST_MS)
                             for m in (Q, P)], ignore_index=True)
    sec.to_csv(out / "secondary_rest_10s.csv", index=False, float_format="%.6g")

    # ---- exploratory (not pre-registered): fills by fill reason, L = 5 ms, rest 1 s
    rs = st[(st.latency_ms == L) & (st.rest_ms == REST_MS)]
    rcols = [c for c in st.columns if "_reason" in c]
    fr = pd.concat([summarise(rs, ["symbol", "strategy", "queue_model"], c) for c in rcols], ignore_index=True)
    fr.to_csv(out / "fill_reasons_exploratory.csv", index=False, float_format="%.6g")
    # exploratory: new − revealed. Both follow a touch move; they differ in queue position, not in timing.
    nr = pd.concat([paired(st, (levels.NEW, lat, m), (levels.REVEALED, lat, m), v)
                    .assign(queue_model=m, latency_ms=lat, value=v)
                    for m in (Q, P) for lat in LATENCIES_MS for v in ("markout_0ms", "markout_1000ms")],
                   ignore_index=True)
    nr.to_csv(out / "new_minus_revealed_exploratory.csv", index=False, float_format="%.6g")

    # ---- check: random at L = 5 ms must reproduce Phase 4
    p4 = ROOT / "reports" / "phase4" / "symbol_day_summary.csv"
    if p4.exists():
        ph4 = pd.read_csv(p4)
        chk = []
        for model in (Q, P):
            r = pick(st, RANDOM, L, model).reset_index()
            m = r.merge(ph4[["symbol", "date", f"fill_rate_{model}", f"markout_1000ms_{model}"]], on=["symbol", "date"])
            chk.append({"queue_model": model, "n_symbol_days": len(m),
                        "max_abs_diff_fill_rate": float((m["fill_rate"] - m[f"fill_rate_{model}"]).abs().max()),
                        "max_abs_diff_markout_1s": float((m["markout_1000ms"] - m[f"markout_1000ms_{model}"]).abs().max())})
        pd.DataFrame(chk).to_csv(out / "check_random_vs_phase4.csv", index=False, float_format="%.6g")

    # ---- figures
    note = (f"Data: data.binance.vision USD-M futures bookTicker + trades, {len(a.symbols)} symbols, first day of each "
            f"month {DAYS[0]:%Y-%m} … {DAYS[-1]:%Y-%m}. Mean over 10 days ± 1.96 s.e.; orders rest 1 s.")
    plots.plot_strategy_dots(cells, order, "markout_1000ms", out / "fig1_markout_by_strategy.png",
                             "Markout τ = 1 s of fills (bps)", note + f" Latency {L} ms.")
    plots.plot_strategy_dots(cells, order, "fill_rate", out / "fig2_fill_rate_by_strategy.png",
                             "Fill rate of placed orders", note + f" Latency {L} ms.", zero_line=False)
    plots.plot_latency_small_multiples(cells, order, out / "fig3_latency.png", note + " Proportional queue model.")
    plots.plot_markout_curves_by_strategy(cells, order, out / "fig4_markout_curves.png",
                                          note + f" Latency {L} ms, proportional queue model.")

    run = {"version": __version__, "python": platform.python_version(), "numpy": np.__version__,
           "pandas": pd.__version__, "numba": __import__("numba").__version__, "symbols": a.symbols,
           "days": [str(d) for d in DAYS],
           "config": {"latencies_ms": LATENCIES_MS, "default_latency_ms": L, "rest_ms": REST_MS,
                      "long_rest_ms": LONG_REST_MS, "decision_every_ms": DECISION_EVERY_MS, "markout_ms": MARKOUT_MS,
                      "large_tick_bps": LARGE_TICK_BPS}}
    (out / "run_metadata.json").write_text(json.dumps(run, indent=1))
    print(pd.DataFrame(hyp).to_string())


if __name__ == "__main__":
    main()

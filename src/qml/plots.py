"""Matplotlib figures. Palette: fixed categorical order, validated CVD-safe default."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2,
    }
)


def _save(fig, path: Path, source_note: str, top: float = 1.0):
    fig.text(0.01, 0.005, source_note, fontsize=6.5, color=TEXT2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 * (1 + source_note.count("\n")), 1, top))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_overview(grid: pd.DataFrame, path: Path, note: str):
    t = pd.to_datetime(grid["t_us"], unit="us", utc=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t, grid["mid"], color=SERIES[0], lw=1)
    axes[0].set_ylabel("Mid price (USDT)")
    axes[0].set_title("BTCUSDT top of book over the day (1-second as-of samples)")
    axes[1].plot(t, grid["spread_bps"], color=SERIES[0], lw=0.6)
    axes[1].set_ylabel("Spread (bps)")
    axes[2].plot(t, grid["quote_rate"].rolling(60, min_periods=1).mean(), color=SERIES[0], lw=0.8)
    axes[2].set_ylabel("Quote updates / s\n(trailing 1-min mean)")
    axes[2].set_xlabel("Time (UTC)")
    for name, ts in grid.attrs.get("split_edges", []):
        for ax in axes:
            ax.axvline(pd.to_datetime(ts, unit="us", utc=True), color=TEXT2, lw=0.8, ls="--")
        axes[0].annotate(name, (pd.to_datetime(ts, unit="us", utc=True), axes[0].get_ylim()[1]),
                         fontsize=7, color=TEXT2, va="top", ha="left")
    _save(fig, path, note)


def plot_distributions(events: pd.DataFrame, path: Path, note: str):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    ax = axes[0, 0]
    ticks = np.round(events["spread"].to_numpy() / 0.01).astype(int)
    vc = pd.Series(ticks).value_counts().sort_index()
    vc = vc[vc.index <= 20]
    ax.bar(vc.index, vc.values / len(ticks) * 100, color=SERIES[0], width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Spread (ticks of 0.01 USDT)")
    ax.set_ylabel("% of quote updates (log)")
    ax.set_title("Quoted spread")
    ax = axes[0, 1]
    ax.hist(events["obi"], bins=100, color=SERIES[0])
    ax.set_xlabel("Level-1 order book imbalance")
    ax.set_ylabel("Quote updates")
    ax.set_title("Order book imbalance")
    ax = axes[1, 0]
    lat = events["latency_us"].to_numpy() / 1000
    hi = np.quantile(lat, 0.999)
    ax.hist(lat[lat <= hi], bins=150, color=SERIES[0])
    ax.set_yscale("log")
    ax.set_xlabel("local_timestamp - timestamp (ms), clipped at 99.9th pct")
    ax.set_ylabel("Quote updates (log)")
    ax.set_title("Exchange-to-capture delay")
    ax = axes[1, 1]
    ofi = events["ofi_1000ms"].to_numpy()
    lo, hi = np.quantile(ofi, [0.005, 0.995])
    ax.hist(ofi[(ofi >= lo) & (ofi <= hi)], bins=150, color=SERIES[0])
    ax.set_yscale("log")
    ax.set_xlabel("OFI over trailing 1 s (BTC), 0.5–99.5th pct")
    ax.set_ylabel("Quote updates (log)")
    ax.set_title("Order flow imbalance")
    _save(fig, path, note)


def plot_quantile_panels(tables: dict, feature_label: str, path: Path, note: str, horizons):
    fig, axes = plt.subplots(1, len(horizons), figsize=(12, 3.4), sharey=False)
    for ax, h in zip(np.atleast_1d(axes), horizons):
        for k, (split, color) in enumerate([("train", SERIES[0]), ("test", SERIES[1])]):
            t = tables.get((h, split))
            if t is None:
                continue
            ax.errorbar(t["bin"] + 1 + (k - 0.5) * 0.2, t["y_mean"], yerr=1.96 * t["y_se"],
                        fmt="o", ms=4, color=color, lw=1.2, capsize=0, label=split)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_title(f"+{h} ms")
        ax.set_xlabel(f"{feature_label} decile")
    np.atleast_1d(axes)[0].set_ylabel("Mean forward mid return (bps)\n±1.96 s.e.")
    np.atleast_1d(axes)[0].legend(loc="upper left")
    fig.suptitle(f"Forward mid return by {feature_label} decile at decision time", fontsize=11)
    _save(fig, path, note)


def plot_contemp_vs_pred(df: pd.DataFrame, path: Path, note: str):
    """df columns: feature, horizon_ms, kind (contemporaneous/predictive), corr."""
    feats = list(dict.fromkeys(df["feature"]))
    fig, axes = plt.subplots(1, len(feats), figsize=(4 * len(feats), 3.4), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), feats):
        d = df[df["feature"] == f]
        hs = sorted(d["horizon_ms"].unique())
        x = np.arange(len(hs))
        for k, (kind, color) in enumerate([("contemporaneous", SERIES[0]), ("predictive", SERIES[1])]):
            v = [d[(d.horizon_ms == h) & (d.kind == kind)]["corr"].mean() for h in hs]
            ax.bar(x + (k - 0.5) * 0.38, v, width=0.36, color=color, label=kind)
        ax.set_xticks(x, [f"{h} ms" for h in hs])
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_title(f)
    np.atleast_1d(axes)[0].set_ylabel("Pearson correlation with mid return\n(test period)")
    np.atleast_1d(axes)[0].legend(loc="upper right")
    _save(fig, path, note)


def plot_latency_sensitivity(df: pd.DataFrame, path: Path, note: str):
    """Hit rate vs reaction delay; x on symlog because delays span 0..250 ms."""
    hs = sorted(df["horizon_ms"].unique())
    fig, axes = plt.subplots(1, len(hs), figsize=(10, 3.6), sharey=True)
    for ax, h in zip(np.atleast_1d(axes), hs):
        for k, f in enumerate(sorted(df["feature"].unique())):
            d = df[(df.horizon_ms == h) & (df.feature == f)].sort_values("delay_ms")
            ax.plot(d["delay_ms"], d["hit_rate"], marker="o", ms=5, color=SERIES[k], label=f.upper())
        ax.axhline(0.5, color=TEXT2, lw=0.8, ls="--")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, df["delay_ms"].max() * 1.15)
        ax.set_xlabel("Reaction delay d (ms), symlog")
        ax.set_title(f"Sign hit rate of return over (t+d, t+d+{h} ms]")
    np.atleast_1d(axes)[0].set_ylabel("Hit rate (non-zero signal & return)")
    np.atleast_1d(axes)[0].legend(loc="lower left")
    _save(fig, path, note)


def plot_trade_locations(tab: pd.DataFrame, path: Path, note: str):
    """tab: index = location, columns = series (e.g. all trades / first fills), values = share."""
    order = ["below_bid", "at_bid", "inside", "at_ask", "above_ask"]
    tab = tab.reindex(order)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(order))
    for k, col in enumerate(tab.columns):
        ax.barh(y + (k - 0.5) * 0.38, tab[col] * 100, height=0.36, color=SERIES[k], label=col)
        for yi, v in zip(y, tab[col]):
            ax.text(v * 100 + 0.6, yi + (k - 0.5) * 0.38, f"{v * 100:.1f}%", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(y, [o.replace("_", " ") for o in order])
    ax.set_xlabel("Share of trades (%)")
    ax.set_title("Trade price relative to the conflated BBO prevailing at trade time (exchange clock)")
    ax.legend(loc="lower right")
    _save(fig, path, note)


def plot_ci_bars(df: pd.DataFrame, x: str, group: str, path: Path, ylabel: str, title: str, note: str,
                 ref: float | None = 0.0, legend_kw: dict | None = None):
    """Grouped bars of df['point'] with [lo, hi] error bars."""
    xs = list(dict.fromkeys(df[x]))
    gs = list(dict.fromkeys(df[group]))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.8 / len(gs)
    for k, gname in enumerate(gs):
        d = df[df[group] == gname].set_index(x).reindex(xs)
        pos = np.arange(len(xs)) + (k - (len(gs) - 1) / 2) * w
        ax.bar(pos, d["point"], width=w * 0.92, color=SERIES[k], label=gname)
        ax.errorbar(pos, d["point"], yerr=[d["point"] - d["lo"], d["hi"] - d["point"]], fmt="none",
                    ecolor=TEXT, elinewidth=1, capsize=0)
    if ref is not None:
        ax.axhline(ref, color=TEXT2, lw=0.8)
    ax.set_xticks(np.arange(len(xs)), [str(v) for v in xs])
    ax.set_xlabel(x.replace("_", " "))
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(**(legend_kw or {"loc": "upper left"}))
    _save(fig, path, note)


def plot_microprice(adj: pd.DataFrame, path: Path, note: str):
    """adj: imb_mid plus one column per adjustment series ending in ' − mid' (ticks)."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    # the all-jumps variant (hundreds of ticks, see microprice_mse.csv) would flatten the others
    cols = [c for c in adj.columns if c.endswith(" − mid") and "all jumps" not in c]
    for k, c in enumerate(cols):
        ax.plot(adj["imb_mid"], adj[c], color=SERIES[k], marker="o", ms=5, label=c)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("Imbalance I = q_bid / (q_bid + q_ask), bin centre")
    ax.set_ylabel("Adjustment to mid (ticks)")
    ax.set_title("Micro-price adjustment by imbalance (1-tick spread, train)")
    ax.legend(loc="upper left")
    _save(fig, path, note)


def plot_conflation(df: pd.DataFrame, path: Path, note: str):
    """df columns: feed, feature, horizon_ms, delay_ms, hit_rate."""
    hs = sorted(df["horizon_ms"].unique())
    feats = list(dict.fromkeys(df["feature"]))
    fig, axes = plt.subplots(len(feats), len(hs), figsize=(10, 3.2 * len(feats)), squeeze=False)
    for r, f in enumerate(feats):
        for c, h in enumerate(hs):
            ax = axes[r, c]
            for k, feed in enumerate(dict.fromkeys(df["feed"])):
                d = df[(df.feature == f) & (df.horizon_ms == h) & (df.feed == feed)].sort_values("delay_ms")
                ax.plot(d["delay_ms"], d["hit_rate"], marker="o", ms=5, color=SERIES[k], label=feed)
            ax.axhline(0.5, color=TEXT2, lw=0.8, ls="--")
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(0, df["delay_ms"].max() * 1.15)
            ax.set_title(f"{f.upper()}, return over (t+d, t+d+{h} ms]")
            ax.set_xlabel("Reaction delay d (ms), symlog")
            if c == 0:
                ax.set_ylabel("Sign hit rate")
    axes[0, 0].legend(loc="lower left")
    _save(fig, path, note)


def plot_daily_lines(corr: pd.DataFrame, path: Path, note: str):
    """Per-day predictive correlation; one panel per feature, one line per horizon."""
    feats = list(dict.fromkeys(corr["feature"]))
    hs = sorted(corr["horizon_ms"].unique())
    fig, axes = plt.subplots(1, len(feats), figsize=(12, 3.6), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), feats):
        for k, h in enumerate(hs):
            d = corr[(corr.feature == f) & (corr.horizon_ms == h)].sort_values("date")
            x = pd.to_datetime(d["date"])
            ax.plot(x, d["pred_corr"], marker="o", ms=4, color=SERIES[k], label=f"{h} ms")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_title(f)
        ax.tick_params(axis="x", rotation=45)
    np.atleast_1d(axes)[0].set_ylabel("Predictive Pearson correlation\n(non-overlapping, per day)")
    # below the middle panel, so no data are hidden
    mid_ax = np.atleast_1d(axes)[len(feats) // 2]
    mid_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=len(hs), title="horizon")
    _save(fig, path, note)


def plot_markout_curves(mk: pd.DataFrame, filt: pd.DataFrame, path: Path, note: str, latency_ms: int = 5):
    """Left: all fills by queue model at ``latency_ms``. Right: OBI-filtered fills (pessimistic model)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    ax = axes[0]
    for k, qm in enumerate(dict.fromkeys(mk["queue_model"])):
        d = mk[(mk.queue_model == qm) & (mk.latency_ms == latency_ms)].sort_values("tau_ms")
        ax.errorbar(d["tau_ms"], d["mean"], yerr=1.96 * d["se"], marker="o", ms=5, color=SERIES[k], label=qm, capsize=0)
    ax.set_title(f"All passive fills, latency {latency_ms} ms")
    ax = axes[1]
    keep = ["none", "favourable (sign only)", "favourable, |OBI| > 0.8", "unfavourable, |OBI| > 0.8"]
    for k, fl in enumerate(keep):
        d = filt[(filt["filter"] == fl) & (filt.queue_model == "pessimistic")].sort_values("tau_ms")
        ax.errorbar(d["tau_ms"], d["mean"], yerr=1.96 * d["se"], marker="o", ms=5, color=SERIES[k], label=fl, capsize=0)
    ax.set_title("By OBI at decision (pessimistic queue model)")
    for ax in axes:
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xscale("symlog", linthresh=100)
        ax.set_xlim(0, 40000)
        ax.set_xlabel("Markout horizon τ after fill (ms), symlog")
        ax.legend(loc="lower left")
    axes[0].set_ylabel("Mean markout (bps)\n± 1.96 s.e. across days")
    _save(fig, path, note)


def plot_latency_panel(fr: pd.DataFrame, lp: pd.DataFrame, path: Path, note: str):
    """Left: fill-rate levels (CI = day-to-day spread). Middle/right: within-day paired differences vs the
    lowest latency, which is the quantity the latency hypothesis is about."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    lat0 = int(fr["latency_ms"].min())
    for k, qm in enumerate(dict.fromkeys(fr["queue_model"])):
        d = fr[fr.queue_model == qm].sort_values("latency_ms")
        axes[0].errorbar(d["latency_ms"], d["fill_rate"] * 100, yerr=1.96 * d["se"] * 100, marker="o", ms=5,
                         color=SERIES[k], label=qm, capsize=0)
        for ax, metric, scale in ((axes[1], "fill_rate", 100), (axes[2], "markout_1000ms_bps", 1)):
            m = lp[(lp.queue_model == qm) & (lp.metric == metric)].sort_values("latency_ms")
            ax.errorbar(m["latency_ms"], m["mean"] * scale, yerr=1.96 * m["se"] * scale, marker="o", ms=5,
                        color=SERIES[k], label=qm, capsize=0)
    axes[0].set_ylabel("Fill rate of placed orders (%)\n± 1.96 s.e. across days")
    axes[0].set_title("Fill rate (level)")
    axes[1].set_ylabel(f"Δ fill rate vs {lat0} ms (pp)\nwithin-day, ± 1.96 s.e.")
    axes[1].set_title(f"Fill rate: paired difference vs {lat0} ms")
    axes[2].set_ylabel(f"Δ markout at τ = 1 s vs {lat0} ms (bps)\nwithin-day, ± 1.96 s.e.")
    axes[2].set_title(f"Markout: paired difference vs {lat0} ms")
    lats = sorted(fr["latency_ms"].unique())
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(lats, [str(int(v)) for v in lats])
        ax.minorticks_off()
        ax.set_xlabel("Latency L from feed publication to order arrival (ms), log")
    for ax in axes[1:]:
        ax.axhline(0, color=TEXT2, lw=0.8)
    axes[0].legend(loc="lower left")
    _save(fig, path, note)


def _short(symbol: str) -> str:
    return symbol.removesuffix("USDT")


def plot_symbol_scatter(sym: pd.DataFrame, panels: list[tuple[str, str]], path: Path, note: str,
                        zero_line: bool = False, logy: list[bool] | None = None):
    """One panel per statistic: symbol mean (± 1.96 s.e. across days) vs mean relative tick size."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.8), squeeze=False)
    x = sym["rel_tick_bps"].to_numpy()
    for k, (ax, (col, title)) in enumerate(zip(axes[0], panels)):
        y, e = sym[col].to_numpy(), 1.96 * sym[f"{col}_se"].to_numpy()
        ax.errorbar(x, y, yerr=e, fmt="o", ms=5, color=SERIES[0], ecolor=SERIES[0], elinewidth=1, capsize=0)
        for xi, yi, s in zip(x, y, sym["symbol"]):
            ax.annotate(_short(s), (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7, color=TEXT2)
        ax.set_xscale("log")
        if logy and logy[k]:
            ax.set_yscale("log")
        if zero_line:
            ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xlabel("Relative tick size (bps of price), log")
        ax.set_title(title, fontsize=9.5)
    _save(fig, path, note)


def plot_markouts_by_symbol(mk: pd.DataFrame, sym: pd.DataFrame, path: Path, note: str):
    """Markout curves per symbol, coloured by relative tick size (sequential, light = small tick)."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    order = sym.sort_values("rel_tick_bps")
    cmap = matplotlib.colormaps["Blues"]
    n = len(order)
    ends = []
    for i, r in enumerate(order.itertuples()):
        d = mk[mk.symbol == r.symbol].sort_values("tau_ms")
        c = cmap(0.35 + 0.65 * i / max(n - 1, 1))
        ax.plot(d["tau_ms"], d["mean"], marker="o", ms=3.5, color=c, lw=1.6)
        ends.append([d["mean"].iloc[-1], f"{_short(r.symbol)} ({r.rel_tick_bps:.2g} bps)", d["tau_ms"].iloc[-1]])
    # end labels, pushed apart vertically so that they do not overlap
    ends.sort(key=lambda e: e[0])
    gap = 0.035 * (mk["mean"].max() - mk["mean"].min())
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
    for y, label, x in ends:
        ax.annotate(label, (x, y), xytext=(6, 0), textcoords="offset points", fontsize=7, color=TEXT2,
                    va="center")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlim(0, mk["tau_ms"].max() * 4)
    ax.set_xlabel("Markout horizon τ after fill (ms), symlog")
    ax.set_ylabel("Mean markout of passive fills (bps)")
    ax.set_title("Passive-fill markouts by symbol (label: relative tick size)")
    _save(fig, path, note)


def plot_regression_coefs(rs: pd.DataFrame, symbols: list[str], path: Path, note: str):
    """Mean daily OLS coefficients (± 1.96 s.e.) per symbol, both queue models."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    titles = {"side_obi": "Coefficient on side × OBI", "log_queue": "Coefficient on log(queue / median trade)"}
    xs = np.arange(len(symbols))
    for ax, (val, title) in zip(axes, titles.items()):
        for k, qm in enumerate(dict.fromkeys(rs["queue_model"])):
            d = rs[(rs.value == val) & (rs.queue_model == qm)].set_index("symbol").reindex(symbols)
            ax.errorbar(xs + (k - 0.5) * 0.2, d["mean"], yerr=[d["mean"] - d["lo"], d["hi"] - d["mean"]], fmt="o",
                        ms=5, color=SERIES[k], elinewidth=1, capsize=0, label=qm)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(xs, [_short(s) for s in symbols], rotation=0)
        ax.set_xlabel("symbol (ordered by relative tick size)")
        ax.set_ylabel("bps per unit")
        ax.set_title(title)
    axes[0].legend(loc="lower right")
    _save(fig, path, note)


STRATEGY_COLORS = {"random": SERIES[0], "new level": SERIES[1], "revealed level": SERIES[2]}


def _cell(cells: pd.DataFrame, **kw) -> pd.DataFrame:
    m = np.ones(len(cells), bool)
    for k, v in kw.items():
        m &= (cells[k] == v).to_numpy()
    return cells[m]


def plot_strategy_dots(cells: pd.DataFrame, order: list[str], value: str, path: Path, ylabel: str, note: str,
                       latency_ms: int = 5, rest_ms: int = 1000, zero_line: bool = True):
    """Per symbol (x, ordered by relative tick) and strategy: mean ± 1.96 s.e. across days; one panel per queue model."""
    models = list(dict.fromkeys(cells["queue_model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 3.8), sharey=True)
    xs = np.arange(len(order))
    for ax, qm in zip(np.atleast_1d(axes), models):
        for k, (strat, col) in enumerate(STRATEGY_COLORS.items()):
            d = _cell(cells, strategy=strat, queue_model=qm, latency_ms=latency_ms, rest_ms=rest_ms,
                      value=value).set_index("symbol").reindex(order)
            ax.errorbar(xs + (k - 1) * 0.22, d["mean"], yerr=[d["mean"] - d["lo"], d["hi"] - d["mean"]], fmt="o",
                        ms=4.5, color=col, elinewidth=1, capsize=0, label=strat)
        if zero_line:
            ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(xs, [_short(s) for s in order])
        ax.set_xlabel("symbol (ordered by relative tick size)")
        ax.set_title(f"{qm} queue model")
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    np.atleast_1d(axes)[0].legend(loc="best")
    _save(fig, path, note)


def _figure_legend(fig, ax):
    """One legend above all panels, so it never covers data in a small-multiples grid."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0), fontsize=8.5)


def plot_latency_small_multiples(cells: pd.DataFrame, order: list[str], path: Path, note: str,
                                 model: str = "proportional", value: str = "markout_1000ms"):
    """One panel per symbol: mean 1 s markout vs latency, per strategy."""
    n = len(order)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.6 * nrow), squeeze=False)
    for ax, sym in zip(axes.ravel(), order):
        for strat, col in STRATEGY_COLORS.items():
            d = _cell(cells, symbol=sym, strategy=strat, queue_model=model, rest_ms=1000,
                      value=value).sort_values("latency_ms")
            ax.errorbar(d["latency_ms"], d["mean"], yerr=1.96 * d["se"], marker="o", ms=3.5, color=col, lw=1.5,
                        elinewidth=1, capsize=0, label=strat)
        ax.set_xscale("log")
        lats = sorted(cells["latency_ms"].unique())
        ax.set_xticks(lats, [str(int(v)) for v in lats])
        ax.minorticks_off()
        ax.set_title(_short(sym), fontsize=9.5)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("latency L (ms), log")
    for ax in axes[:, 0]:
        ax.set_ylabel("markout τ = 1 s (bps)")
    _figure_legend(fig, axes[0, 0])
    _save(fig, path, note, top=0.965)


def plot_markout_curves_by_strategy(cells: pd.DataFrame, order: list[str], path: Path, note: str,
                                    model: str = "proportional", latency_ms: int = 5):
    """One panel per symbol: mean markout vs horizon τ, per strategy."""
    n = len(order)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.6 * nrow), squeeze=False)
    for ax, sym in zip(axes.ravel(), order):
        for strat, col in STRATEGY_COLORS.items():
            d = _cell(cells, symbol=sym, strategy=strat, queue_model=model, rest_ms=1000, latency_ms=latency_ms)
            d = d[d["value"].str.startswith("markout_")].assign(
                tau=lambda x: x["value"].str.extract(r"(\d+)")[0].astype(int)).sort_values("tau")
            ax.plot(d["tau"], d["mean"], marker="o", ms=3, color=col, lw=1.5, label=strat)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xscale("symlog", linthresh=100)
        ax.set_xlim(0, 40000)
        ax.set_title(_short(sym), fontsize=9.5)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("τ after fill (ms), symlog")
    for ax in axes[:, 0]:
        ax.set_ylabel("markout (bps)")
    _figure_legend(fig, axes[0, 0])
    _save(fig, path, note, top=0.965)


# ----------------------------------------------------------------------------- Phase 6
def _grid3(n: int, height: float = 2.6, ncol: int = 3):
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, height * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes


def plot_ccf_small_multiples(ccf: pd.DataFrame, order: list[str], path: Path, note: str, xlim_ms: int = 300):
    """Mean cross-correlation perpetual vs spot by lag; lag > 0: the perpetual moves first."""
    fig, axes = _grid3(len(order))
    colors = {"return": SERIES[0], "signed volume": SERIES[1]}
    for ax, sym in zip(axes.ravel(), order):
        for series, col in colors.items():
            d = ccf[(ccf.symbol == sym) & (ccf.series == series)].sort_values("lag_ms")
            ax.plot(d["lag_ms"], d["ccf"], color=col, lw=1.5, marker="o", ms=2.5, label=f"10 ms {series}s")
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xlim(-xlim_ms, xlim_ms)
        ax.set_title(_short(sym), fontsize=9.5)
    for ax in axes[-1]:
        ax.set_xlabel("lag ℓ (ms); ℓ > 0: perpetual first")
    for ax in axes[:, 0]:
        ax.set_ylabel("corr(perp_k, spot_k+ℓ)")
    _figure_legend(fig, axes[0, 0])
    _save(fig, path, note, top=0.965)


def plot_llr_dots(llr: pd.DataFrame, order: list[str], path: Path, note: str):
    """Mean log lead-lag ratio per symbol ± 1.96 s.e.; > 0: the perpetual leads."""
    specs = [("return", "log_llr_10ms_1s", "returns, lags 10 ms – 1 s (primary)"),
             ("return", "log_llr_20ms_1s", "returns, lags 20 ms – 1 s"),
             ("signed volume", "log_llr_10ms_1s", "signed volume, lags 10 ms – 1 s")]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    xs = np.arange(len(order))
    for k, (series, value, label) in enumerate(specs):
        d = llr[(llr.series == series) & (llr.value == value)].set_index("symbol").reindex(order)
        ax.errorbar(xs + (k - 1) * 0.22, d["mean"], yerr=[d["mean"] - d["lo"], d["hi"] - d["mean"]], fmt="o",
                    ms=4.5, color=SERIES[k], elinewidth=1, capsize=0, label=label)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(xs, [_short(s) for s in order])
    ax.set_xlabel("symbol (ordered by the perpetual's relative tick size)")
    ax.set_ylabel("log lead-lag ratio\n(> 0: perpetual leads spot)")
    ax.legend(loc="lower left")
    _save(fig, path, note)


def plot_gain_vs_delta(gsum: pd.DataFrame, order: list[str], path: Path, note: str, horizons=(100, 1000)):
    """Walk-forward OOS R² gain from spot features vs the assumed spot availability delay."""
    fig, axes = _grid3(len(order))
    deltas = sorted(gsum["delta_s_ms"].unique())
    pos = np.arange(len(deltas))
    for ax, sym in zip(axes.ravel(), order):
        for k, h in enumerate(horizons):
            d = gsum[(gsum.symbol == sym) & (gsum.horizon_ms == h)].set_index("delta_s_ms").reindex(deltas)
            ax.errorbar(pos + (k - 0.5) * 0.15, d["mean"] * 1e3, yerr=1.96 * d["se"] * 1e3, marker="o", ms=3.5,
                        color=SERIES[k], lw=1.5, elinewidth=1, capsize=0, label=f"horizon {h} ms")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(pos, [str(int(v)) for v in deltas])
        ax.set_title(_short(sym), fontsize=9.5)
    for ax in axes[-1]:
        ax.set_xlabel("assumed spot delay δ_s (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("R² gain (× 10⁻³)")
    _figure_legend(fig, axes[0, 0])
    _save(fig, path, note, top=0.965)


def plot_maker_groups(mks: pd.DataFrame, order: list[str], path: Path, note: str):
    """1 s markout of simulated passive fills, split by the previous second's spot flow."""
    models = list(dict.fromkeys(mks["queue_model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 3.8), sharey=True)
    xs = np.arange(len(order))
    groups = [("with", "with spot flow"), ("against", "against spot flow"), ("none", "no spot flow")]
    for ax, qm in zip(np.atleast_1d(axes), models):
        for k, (g, label) in enumerate(groups):
            d = mks[(mks.queue_model == qm) & (mks.group == g) & (mks.value == "markout_1000ms")]
            d = d.set_index("symbol").reindex(order)
            ax.errorbar(xs + (k - 1) * 0.22, d["mean"], yerr=[d["mean"] - d["lo"], d["hi"] - d["mean"]], fmt="o",
                        ms=4.5, color=SERIES[k], elinewidth=1, capsize=0, label=label)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(xs, [_short(s) for s in order])
        ax.set_xlabel("symbol (ordered by relative tick size)")
        ax.set_title(f"{qm} queue model")
    np.atleast_1d(axes)[0].set_ylabel("Markout τ = 1 s of fills (bps)")
    np.atleast_1d(axes)[0].legend(loc="best")
    _save(fig, path, note)


def plot_ccf_1ms_by_period(ccf: pd.DataFrame, order: list[str], path: Path, note: str,
                           series: str = "signed volume"):
    """1 ms cross-correlation perpetual vs spot, one line per period."""
    fig, axes = _grid3(len(order))
    periods = list(dict.fromkeys(ccf["period"]))
    for ax, sym in zip(axes.ravel(), order):
        for k, per in enumerate(periods):
            d = ccf[(ccf.symbol == sym) & (ccf.series == series) & (ccf.period == per)].sort_values("lag_ms")
            ax.plot(d["lag_ms"], d["ccf"], color=SERIES[k], lw=1.5, marker="o", ms=2.5, label=per)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_title(_short(sym), fontsize=9.5)
    for ax in axes[-1]:
        ax.set_xlabel("lag ℓ (ms); ℓ > 0: perpetual first")
    for ax in axes[:, 0]:
        ax.set_ylabel("corr(perp_k, spot_k+ℓ)")
    _figure_legend(fig, axes[0, 0])
    _save(fig, path, note, top=0.965)


def plot_dot_groups(cells: pd.DataFrame, order: list[str], groups: list[tuple[str, str]], path: Path, ylabel: str,
                    note: str, panel_title: str = "{} queue model", colors: list[str] | None = None):
    """Per symbol (x, ordered by relative tick) and group: mean ± 1.96 s.e.; one panel per queue model.
    ``cells``: symbol, queue_model, group, mean, lo, hi. ``colors``: one per group (default: series order)."""
    colors = colors or SERIES
    qms = list(dict.fromkeys(cells["queue_model"]))
    fig, axes = plt.subplots(1, len(qms), figsize=(6 * len(qms), 3.9), sharey=True)
    xs = np.arange(len(order))
    w = 0.8 / len(groups)
    for ax, qm in zip(np.atleast_1d(axes), qms):
        for k, (g, label) in enumerate(groups):
            d = cells[(cells.queue_model == qm) & (cells.group == g)].set_index("symbol").reindex(order)
            ax.errorbar(xs + (k - (len(groups) - 1) / 2) * w, d["mean"], yerr=[d["mean"] - d["lo"], d["hi"] - d["mean"]],
                        fmt="o", ms=4.5, color=colors[k], elinewidth=1, capsize=0, label=label)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(xs, [_short(s) for s in order])
        ax.set_xlabel("symbol (ordered by relative tick size)")
        ax.set_title(panel_title.format(qm))
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    _figure_legend(fig, np.atleast_1d(axes)[0])
    _save(fig, path, note, top=0.88)


def plot_latency_lines(cells: pd.DataFrame, order: list[str], groups: list[tuple[str, str]], path: Path, ylabel: str,
                       note: str, zero_line: bool = True, xlabel: str = "latency L (ms), log",
                       colors: list[str] | None = None, ncol: int = 3, dodge: float = 0.0,
                       ticklabels: dict | None = None):
    """One panel per symbol: mean ± 1.96 s.e. vs latency (log), one line per group.
    ``cells``: symbol, group, latency_ms, mean, se. ``colors``: one per group (default: series order).
    ``dodge``: horizontal offset between groups, in log10 units, so that intervals do not overlap.
    ``ticklabels``: x value -> tick label, for ticks that are not shown as their value."""
    colors = colors or SERIES
    fig, axes = _grid3(len(order), ncol=ncol)
    lats = sorted(cells["latency_ms"].unique())
    for ax, sym in zip(axes.ravel(), order):
        for k, (g, label) in enumerate(groups):
            d = cells[(cells.symbol == sym) & (cells.group == g)].sort_values("latency_ms")
            shift = 10 ** (dodge * (k - (len(groups) - 1) / 2))
            ax.errorbar(d["latency_ms"] * shift, d["mean"], yerr=1.96 * d["se"], marker="o", ms=3.5, color=colors[k], lw=1.5,
                        elinewidth=1, capsize=0, label=label)
        if zero_line:
            ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks(lats, [(ticklabels or {}).get(v, str(int(v))) for v in lats])
        ax.minorticks_off()
        ax.set_title(_short(sym), fontsize=9.5)
    for ax in axes.ravel()[len(order):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    _figure_legend(fig, axes[0, 0])
    _save(fig, path, note, top=0.965)


def plot_intervals(cells: pd.DataFrame, order: list[str], labels: list[str], path: Path, ylabel: str, note: str,
                   color: str | None = None, highlight: dict | None = None, ncol: int = 2):
    """One panel per symbol: mean ± 1.96 s.e. for each category in ``labels`` (x axis, in that
    order), as points with intervals, not joined. ``cells``: symbol, label, mean, se.
    ``highlight``: label -> colour, for categories drawn in another colour."""
    color = color or SERIES[0]
    fig, axes = _grid3(len(order), height=3.0, ncol=ncol)
    x = np.arange(len(labels))
    for ax, sym in zip(axes.ravel(), order):
        d = cells[cells.symbol == sym].set_index("label").reindex(labels)
        for i, lab in enumerate(labels):
            c = (highlight or {}).get(lab, color)
            ax.errorbar(x[i], d.loc[lab, "mean"], yerr=1.96 * d.loc[lab, "se"], marker="o", ms=3.5, color=c,
                        elinewidth=1, capsize=0, lw=0)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=7)
        ax.set_title(_short(sym), fontsize=9.5)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    _save(fig, path, note)

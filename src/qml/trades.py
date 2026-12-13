"""Trade data: validation, aggressor signing, availability clock, trade-flow features,
and alignment with top-of-book quotes.

Clock rule: trades carry only an exchange time ``time_us``. A trade is treated as
observable at ``avail_us = time_us + delay_us`` (an explicit assumption, see
docs/phase2-plan.md). Trade-flow features at decision time ``t`` use only
trades with ``avail_us <= t``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class TradeReport:
    n_input: int = 0
    n_missing: int = 0
    n_nonpositive: int = 0
    n_duplicate_ids: int = 0
    n_id_gaps: int = 0
    n_missing_ids: int = 0
    n_time_inversions: int = 0
    n_output: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def validate_trades(df: pd.DataFrame) -> tuple[pd.DataFrame, TradeReport]:
    rep = TradeReport(n_input=len(df))
    out = df
    m = out[["price", "qty", "time_us", "is_buyer_maker"]].isna().any(axis=1)
    rep.n_missing = int(m.sum())
    out = out[~m]
    m = (out["price"] <= 0) | (out["qty"] <= 0)
    rep.n_nonpositive = int(m.sum())
    out = out[~m]
    m = out.duplicated(subset="trade_id", keep="first")
    rep.n_duplicate_ids = int(m.sum())
    out = out[~m].sort_values("trade_id", kind="mergesort")
    gaps = np.diff(out["trade_id"].to_numpy())
    rep.n_id_gaps = int((gaps > 1).sum())
    rep.n_missing_ids = int((gaps[gaps > 1] - 1).sum())
    rep.n_time_inversions = int((np.diff(out["time_us"].to_numpy()) < 0).sum())
    # Keep trade-id (matching-engine) order; if times invert, sort stably by time
    # so that as-of lookups are well defined.
    if rep.n_time_inversions:
        out = out.sort_values(["time_us", "trade_id"], kind="mergesort")
    out = out.reset_index(drop=True)
    rep.n_output = len(out)
    return out, rep


def sign_trades(df: pd.DataFrame, delay_us: int) -> pd.DataFrame:
    """Aggressor sign: +1 buyer-initiated, -1 seller-initiated.

    ``is_buyer_maker`` True means the buyer was the resting (maker) order, so the
    seller was the aggressor.
    """
    out = df.copy()
    out["sign"] = np.where(out["is_buyer_maker"].to_numpy(), -1, 1).astype(np.int8)
    out["signed_qty"] = out["sign"] * out["qty"]
    out["avail_us"] = out["time_us"] + int(delay_us)
    return out


def window_sum(avail_us: np.ndarray, x: np.ndarray, t_us: np.ndarray, window_ms: float) -> np.ndarray:
    """Sum of ``x`` over trades with avail_us in (t - w, t]."""
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float))])
    hi = np.searchsorted(avail_us, t_us, side="right")
    lo = np.searchsorted(avail_us, t_us - int(round(window_ms * 1000)), side="right")
    return cs[hi] - cs[lo]


def trade_flow_features(trades: pd.DataFrame, t_us: np.ndarray, window_ms: float) -> pd.DataFrame:
    """Trade-flow imbalance (signed volume), total volume, normalised TFI and count."""
    a = trades["avail_us"].to_numpy()
    sv = window_sum(a, trades["signed_qty"].to_numpy(), t_us, window_ms)
    vol = window_sum(a, trades["qty"].to_numpy(), t_us, window_ms)
    cnt = window_sum(a, np.ones(len(trades)), t_us, window_ms)
    with np.errstate(invalid="ignore", divide="ignore"):
        ntfi = np.where(vol > 0, sv / vol, 0.0)
    w = int(window_ms)
    return pd.DataFrame({f"tfi_{w}ms": sv, f"tvol_{w}ms": vol, f"ntfi_{w}ms": ntfi, f"ntrades_{w}ms": cnt})


PRICE_LOCATIONS = ["below_bid", "at_bid", "inside", "at_ask", "above_ask"]


def align_with_quotes(trades: pd.DataFrame, quotes: pd.DataFrame, tick: float) -> pd.DataFrame:
    """Locate each trade price relative to the BBO prevailing on the *exchange* clock.

    ``quotes`` must be sorted by ``timestamp`` (exchange time, µs). The prevailing
    quote is the last one with timestamp <= trade time. Trades before the first
    quote get location NaN.
    """
    qts = quotes["timestamp"].to_numpy()
    if np.any(np.diff(qts) < 0):
        raise ValueError("quotes must be sorted by exchange timestamp")
    i = np.searchsorted(qts, trades["time_us"].to_numpy(), side="right") - 1
    ok = i >= 0
    j = np.maximum(i, 0)
    bid = quotes["bid_price"].to_numpy()[j]
    ask = quotes["ask_price"].to_numpy()[j]
    p = trades["price"].to_numpy()
    eps = tick * 1e-3
    loc = np.select(
        [p < bid - eps, np.abs(p - bid) <= eps, np.abs(p - ask) <= eps, p > ask + eps],
        ["below_bid", "at_bid", "at_ask", "above_ask"],
        default="inside",
    ).astype(object)
    loc[~ok] = None
    out = pd.DataFrame({
        "location": loc,
        "sign": trades["sign"].to_numpy() if "sign" in trades else np.nan,
        "quote_age_us": np.where(ok, trades["time_us"].to_numpy() - qts[j], -1),
        "dist_ticks": np.where(p > ask, (p - ask) / tick, np.where(p < bid, (bid - p) / tick, 0.0)),
    })
    return out


def split_flow_by_quote_time(
    trades: pd.DataFrame, t_us: np.ndarray, window_ms: float, quote_exchange_us: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Split windowed signed volume at decision time t into

    * ``fresh``: trades executed *after* the exchange timestamp of the quote
      observed at t (not yet reflected in the quote we hold), and
    * ``stale``: trades executed at or before it.

    Both use only trades with avail_us <= t. Requires trades sorted by time_us.
    """
    a = trades["avail_us"].to_numpy()
    tx = trades["time_us"].to_numpy()
    cs = np.concatenate([[0.0], np.cumsum(trades["signed_qty"].to_numpy(dtype=float))])
    lo = np.searchsorted(a, t_us - int(round(window_ms * 1000)), side="right")
    hi = np.searchsorted(a, t_us, side="right")
    b = np.clip(np.searchsorted(tx, quote_exchange_us, side="right"), lo, hi)
    return cs[hi] - cs[b], cs[b] - cs[lo]

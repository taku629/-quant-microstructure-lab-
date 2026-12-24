"""Top-of-book features. All features at row ``i`` use rows ``<= i`` only.

Notation (per quote update n): bid price P^b_n, bid size q^b_n, ask P^a_n, q^a_n.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mid_price(bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    return 0.5 * (bid + ask)


def spread(bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    return ask - bid


def spread_bps(bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    return (ask - bid) / mid_price(bid, ask) * 1e4


def order_book_imbalance(bid_size: np.ndarray, ask_size: np.ndarray) -> np.ndarray:
    """Level-1 imbalance in [-1, 1]: (q^b - q^a) / (q^b + q^a)."""
    return (bid_size - ask_size) / (bid_size + ask_size)


def weighted_mid(bid, ask, bid_size, ask_size) -> np.ndarray:
    """Size-weighted mid ("micro-price" in the common practitioner sense):

        P_w = (P^b q^a + P^a q^b) / (q^a + q^b)

    NB: this is *not* Stoikov's (2018) micro-price, which is the limit of
    expected future mids and requires estimating a Markov model; that is a
    Phase 2 item. We report the weighted mid and call it so.
    """
    return (bid * ask_size + ask * bid_size) / (bid_size + ask_size)


def order_flow_imbalance(bid, bid_size, ask, ask_size) -> np.ndarray:
    """Per-event OFI of Cont, Kukanov & Stoikov (2014), level 1:

        e_n = 1{P^b_n >= P^b_{n-1}} q^b_n - 1{P^b_n <= P^b_{n-1}} q^b_{n-1}
            - 1{P^a_n <= P^a_{n-1}} q^a_n + 1{P^a_n >= P^a_{n-1}} q^a_{n-1}

    e_0 is defined as 0. Units: base asset (BTC).
    """
    bid, bid_size, ask, ask_size = map(np.asarray, (bid, bid_size, ask, ask_size))
    e = np.zeros(len(bid), dtype=float)
    if len(bid) < 2:
        return e
    pb, qb, pa, qa = bid[1:], bid_size[1:], ask[1:], ask_size[1:]
    pb0, qb0, pa0, qa0 = bid[:-1], bid_size[:-1], ask[:-1], ask_size[:-1]
    e[1:] = (
        (pb >= pb0) * qb
        - (pb <= pb0) * qb0
        - (pa <= pa0) * qa
        + (pa >= pa0) * qa0
    )
    return e


def trailing_sum_by_time(ts_us: np.ndarray, x: np.ndarray, window_us: int) -> np.ndarray:
    """Sum of x over events with ts in (t_i - window, t_i] (inclusive of current event).

    Uses cumulative sums + binary search; O(n log n), purely backward-looking.
    """
    ts_us = np.asarray(ts_us)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    left = np.searchsorted(ts_us, ts_us - window_us, side="right")
    right = np.arange(1, len(ts_us) + 1)
    return cs[right] - cs[left]


def build_event_features(df: pd.DataFrame, ofi_windows_ms=(100, 500, 1000, 5000),
                         inplace: bool = False) -> pd.DataFrame:
    """Add features to a cleaned quotes frame sorted by local_timestamp.
    ``inplace=True`` adds the columns to ``df`` itself (saves a copy on large days)."""
    out = df if inplace else df.copy()
    b, a = out["bid_price"].to_numpy(), out["ask_price"].to_numpy()
    qb, qa = out["bid_amount"].to_numpy(), out["ask_amount"].to_numpy()
    out["mid"] = mid_price(b, a)
    out["spread"] = spread(b, a)
    out["spread_bps"] = spread_bps(b, a)
    out["obi"] = order_book_imbalance(qb, qa)
    out["wmid"] = weighted_mid(b, a, qb, qa)
    out["wmid_dev_bps"] = (out["wmid"] - out["mid"]) / out["mid"] * 1e4
    out["ofi"] = order_flow_imbalance(b, qb, a, qa)
    ts = out["local_timestamp"].to_numpy()
    for w in ofi_windows_ms:
        out[f"ofi_{w}ms"] = trailing_sum_by_time(ts, out["ofi"].to_numpy(), w * 1000)
    out["latency_us"] = out["local_timestamp"] - out["timestamp"]
    return out


def ofi_over_window(events: pd.DataFrame, t_us: np.ndarray, window_ms: int) -> np.ndarray:
    """Sum of per-event OFI over events with local_timestamp in (t - w, t].

    Defined on arbitrary query times (e.g. a sampling grid), backward-looking only.
    """
    ts = events["local_timestamp"].to_numpy()
    cs = np.concatenate([[0.0], np.cumsum(events["ofi"].to_numpy())])
    hi = np.searchsorted(ts, t_us, side="right")
    lo = np.searchsorted(ts, t_us - window_ms * 1000, side="right")
    return cs[hi] - cs[lo]

"""Queue-position-aware simulation of passive (post-only) orders at the touch.

Level-1 FIFO approximation, independent orders of negligible size, no inventory.
The rules are fixed in docs/phase3-plan.md; in short, for a buy order at price P
arriving at exchange time ``ta`` (mirror everything for sells):

* the order is placed only if the best bid at ``ta`` equals P (else ``MISSED``);
  it joins behind the displayed bid size: Q = Q0;
* events strictly after ``ta`` and up to ``te`` are processed in time order,
  trades before book updates when timestamps are equal (a trade causes the
  book change that follows it);
* seller-initiated trade at P: Q -= qty, filled when Q < 0;
  seller-initiated trade below P: filled (trade-through);
* book update with best ask <= P: filled (an incoming sell at P would have
  matched us);
* book update with best bid == P and displayed size D:
  - ``PESSIMISTIC``: Q = min(Q, D) (cancellations come from behind us whenever
    possible);
  - ``PROPORTIONAL``: unexplained size reductions (cancellations) are spread
    uniformly over the queue, Q -= cancels * Q / D_expected, then Q = min(Q, D);
* book update with best bid < P (our level emptied): Q = 0;
* best bid > P: our level is not visible on L1; Q is kept and re-capped by the
  displayed size when the level becomes the best bid again.

Our order is assumed not to affect other participants.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np
import pandas as pd

PESSIMISTIC = 0
PROPORTIONAL = 1
UNFILLED, FILLED, MISSED = 0, 1, 2
# how a fill happened
REASON_NONE, REASON_QUEUE, REASON_TRADE_THROUGH, REASON_OPPOSITE_TOUCH = 0, 1, 2, 3
REASON_NAMES = {REASON_QUEUE: "queue depleted", REASON_TRADE_THROUGH: "trade through",
                REASON_OPPOSITE_TOUCH: "opposite touch at our price"}


@dataclass
class Market:
    """Exchange-clock streams for one day. Times in µs, sorted ascending."""

    book_t: np.ndarray
    bid: np.ndarray
    bid_qty: np.ndarray
    ask: np.ndarray
    ask_qty: np.ndarray
    trade_t: np.ndarray
    trade_px: np.ndarray
    trade_qty: np.ndarray
    trade_seller_aggr: np.ndarray  # True if the seller was the aggressor

    @classmethod
    def from_frames(cls, book: pd.DataFrame, trades: pd.DataFrame) -> Market:
        """``book``: columns timestamp (exchange µs), bid/ask price and amount.
        ``trades``: time_us, price, qty, is_buyer_maker."""
        bt = book["timestamp"].to_numpy(np.int64)
        tt = trades["time_us"].to_numpy(np.int64)
        if np.any(np.diff(bt) < 0) or np.any(np.diff(tt) < 0):
            raise ValueError("book and trades must be sorted by exchange time")
        return cls(
            bt, book["bid_price"].to_numpy(float), book["bid_amount"].to_numpy(float),
            book["ask_price"].to_numpy(float), book["ask_amount"].to_numpy(float),
            tt, trades["price"].to_numpy(float), trades["qty"].to_numpy(float),
            trades["is_buyer_maker"].to_numpy(bool),
        )


@numba.njit(cache=True)
def _simulate(book_t, bid, bid_qty, ask, ask_qty, trade_t, trade_px, trade_qty, trade_sell,
              arrive, expire, side, price, model, eps):
    n = arrive.shape[0]
    status = np.zeros(n, np.int8)
    fill_t = np.full(n, -1, np.int64)
    q0 = np.full(n, np.nan)
    reason = np.zeros(n, np.int8)
    nb = book_t.shape[0]
    nt = trade_t.shape[0]
    for k in range(n):
        ta = arrive[k]
        te = expire[k]
        s = side[k]
        p = price[k]
        # book state as of arrival: last update with time <= ta
        lo, hi = 0, nb
        while lo < hi:
            mid = (lo + hi) // 2
            if book_t[mid] <= ta:
                lo = mid + 1
            else:
                hi = mid
        ib = lo - 1
        if ib < 0:
            status[k] = MISSED
            continue
        touch = bid[ib] if s > 0 else ask[ib]
        if abs(touch - p) > eps:
            status[k] = MISSED
            continue
        Q = bid_qty[ib] if s > 0 else ask_qty[ib]
        q0[k] = Q
        d_prev = Q
        traded = 0.0
        visible = True
        # first trade strictly after ta
        lo, hi = 0, nt
        while lo < hi:
            mid = (lo + hi) // 2
            if trade_t[mid] <= ta:
                lo = mid + 1
            else:
                hi = mid
        it = lo
        ib += 1
        while ib < nb and book_t[ib] <= ta:  # updates at ta are already in the state
            ib += 1
        filled = False
        while True:
            t_tr = trade_t[it] if it < nt else np.iinfo(np.int64).max
            t_bk = book_t[ib] if ib < nb else np.iinfo(np.int64).max
            if t_tr <= t_bk:
                t_ev = t_tr
                if t_ev > te or it >= nt:
                    break
                px = trade_px[it]
                # passive buy is hit by seller-initiated trades, passive sell by buyer-initiated
                hits_us = trade_sell[it] if s > 0 else not trade_sell[it]
                if hits_us:
                    if abs(px - p) <= eps:
                        Q -= trade_qty[it]
                        traded += trade_qty[it]
                        if Q < -1e-12:
                            filled = True
                            reason[k] = 1
                    elif (s > 0 and px < p) or (s < 0 and px > p):
                        filled = True
                        reason[k] = 2
                if filled:
                    fill_t[k] = t_ev
                    break
                it += 1
            else:
                t_ev = t_bk
                if t_ev > te or ib >= nb:
                    break
                own = bid[ib] if s > 0 else ask[ib]
                own_q = bid_qty[ib] if s > 0 else ask_qty[ib]
                opp = ask[ib] if s > 0 else bid[ib]
                if (s > 0 and opp <= p + eps) or (s < 0 and opp >= p - eps):
                    fill_t[k] = t_ev
                    filled = True
                    reason[k] = 3
                    break
                if abs(own - p) <= eps:
                    D = own_q
                    if visible and model == PROPORTIONAL:
                        d_exp = d_prev - traded
                        if d_exp > 0.0 and D < d_exp and Q > 0.0:
                            Q -= (d_exp - D) * Q / d_exp
                    if Q > D:
                        Q = D
                    d_prev = D
                    traded = 0.0
                    visible = True
                elif (s > 0 and own < p) or (s < 0 and own > p):
                    Q = 0.0  # our level emptied: we would be alone at the touch
                    d_prev = 0.0
                    traded = 0.0
                    visible = True
                else:
                    visible = False  # a better price exists; our level is not on L1
                    traded = 0.0
                ib += 1
        status[k] = FILLED if filled else UNFILLED
    return status, fill_t, q0, reason


def simulate(market: Market, arrive_us, expire_us, side, price, model: int = PESSIMISTIC,
             tick: float = 0.1) -> pd.DataFrame:
    """Simulate independent passive orders. ``side`` +1 buy / -1 sell; ``price`` the
    intended limit price (the touch observed at decision time)."""
    arrive_us = np.asarray(arrive_us, np.int64)
    status, fill_t, q0, reason = _simulate(
        market.book_t, market.bid, market.bid_qty, market.ask, market.ask_qty,
        market.trade_t, market.trade_px, market.trade_qty, market.trade_seller_aggr,
        arrive_us, np.asarray(expire_us, np.int64), np.asarray(side, np.int64),
        np.asarray(price, float), int(model), tick * 1e-3,
    )
    return pd.DataFrame({"status": status, "fill_t_us": fill_t, "q0": q0, "fill_reason": reason})


def markouts(book_t: np.ndarray, mid: np.ndarray, fill_t_us: np.ndarray, side: np.ndarray,
             price: np.ndarray, horizons_ms=(100, 1000, 5000, 30000), end_us: int | None = None) -> pd.DataFrame:
    """s * (mid(t_fill + τ) - P) / P in bps, mid as-of on the exchange clock.
    NaN for unfilled orders (fill_t < 0) or when t_fill + τ is past ``end_us``."""
    end = int(book_t[-1]) if end_us is None else int(end_us)
    out = {}
    ok = fill_t_us >= 0
    for h in horizons_ms:
        tq = fill_t_us + h * 1000
        i = np.searchsorted(book_t, tq, side="right") - 1
        m = side * (mid[np.maximum(i, 0)] - price) / price * 1e4
        out[f"markout_{h}ms"] = np.where(ok & (tq <= end) & (i >= 0), m, np.nan)
    return pd.DataFrame(out)

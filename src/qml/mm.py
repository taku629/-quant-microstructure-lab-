"""Stateful two-sided quoting on level-1 data (Phase 7).

A market maker keeps at most one unit-size, post-only order per side at the
touch, moves it when the observed touch moves, and carries inventory. Matching
follows the Phase 3 rules of :mod:`qml.lobsim` exactly (L1 FIFO, two queue
models, trade-through and opposite-touch fills, events at the same exchange time
as one of our actions happen before it). The rules are fixed in
docs/phase7-plan.md. In short:

* Decisions happen at observation-clock times ``dec_t`` (every observed
  bookTicker update). The strategy wants a bid at the observed best bid while its
  *known* inventory is below ``limit`` and the bid is not withdrawn by the signal,
  and the mirror for the ask.
* If the wanted price differs from the order the strategy believes it has on that
  side, it sends a cancel and, if a price is wanted, a new order. Both take effect
  at exchange time t + L, the cancel first.
* A new order joins behind the displayed size if the touch at arrival equals its
  price; otherwise it is not placed ("missed").
* The strategy learns of a fill or a miss at exchange time + L. Until then it
  behaves as if the order were still resting.

``always_replace`` and ``rest_us`` give a *schedule mode* (cancel and re-send
both sides at every decision, orders expire after ``rest_us``). With 1 s
decisions and a 1 s rest it reproduces ``qml.lobsim`` for the Phase 4 random
orders, which is how the shared matching rules are checked.

Times are integer microseconds. Side index 0 is the bid (s = +1), 1 the ask
(s = −1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np
import pandas as pd

from qml import lobsim

PENDING, LIVE, FILLED, MISSED, CANCELLED, EXPIRED = 0, 1, 2, 3, 4, 5
STATUS_NAMES = {PENDING: "pending", LIVE: "live", FILLED: "filled", MISSED: "missed",
                CANCELLED: "cancelled", EXPIRED: "expired"}
_NEW, _CANCEL = 0, 1
_K_FILL, _K_MISS, _K_EXPIRE = 0, 1, 2  # own-order feedback: filled / not placed / expired
_RING = 1 << 20
_PROPORTIONAL = lobsim.PROPORTIONAL

STAT_NAMES = ("n_orders", "n_missed", "n_fills", "n_stale_fills", "n_cancels_effective", "n_expired",
              "presence_bid_us", "presence_ask_us", "max_abs_inventory", "mean_abs_inventory",
              "final_inventory", "window_us", "n_errors")


@numba.njit(cache=True)
def _grow(a, n):
    b = np.empty(n, a.dtype)
    b[: a.shape[0]] = a
    return b


@numba.njit(cache=True)
def _run(book_t, bid, bid_qty, ask, ask_qty, trade_t, trade_px, trade_qty, trade_sell,
         dec_t, dec_bid, dec_ask, sig_t, sig_wb, sig_wa,
         lat, limit, model, eps, always_replace, rest, t_end, keep_on_withdraw):
    nb = book_t.shape[0]
    nt = trade_t.shape[0]
    nd = dec_t.shape[0]
    ns = sig_t.shape[0]
    big = np.iinfo(np.int64).max
    mask = _RING - 1
    # pending actions (FIFO: effective times are non-decreasing)
    a_t = np.empty(_RING, np.int64)
    a_side = np.empty(_RING, np.int64)
    a_kind = np.empty(_RING, np.int64)
    a_oid = np.empty(_RING, np.int64)
    a_head = 0
    a_tail = 0
    # own-order feedback (FIFO)
    k_t = np.empty(_RING, np.int64)
    k_side = np.empty(_RING, np.int64)
    k_kind = np.empty(_RING, np.int64)
    k_oid = np.empty(_RING, np.int64)
    k_head = 0
    k_tail = 0
    # orders (growable)
    cap = 1024
    o_side = np.empty(cap, np.int64)
    o_px = np.empty(cap)
    o_sent = np.empty(cap, np.int64)
    o_status = np.empty(cap, np.int64)
    o_fill_t = np.empty(cap, np.int64)
    o_q0 = np.empty(cap)
    o_reason = np.empty(cap, np.int64)
    o_stale = np.empty(cap, np.int64)
    o_inv = np.empty(cap, np.int64)
    o_seq = np.empty(cap, np.int64)
    n_orders = 0
    # exchange-side state of our live order per side
    live = np.full(2, -1, np.int64)
    q = np.zeros(2)
    d_prev = np.zeros(2)
    traded = np.zeros(2)
    visible = np.ones(2, np.bool_)
    expire = np.full(2, big, np.int64)
    live_since = np.zeros(2, np.int64)
    presence = np.zeros(2, np.int64)
    max_cancel_oid = np.full(2, -1, np.int64)
    # strategy state
    bel_oid = np.full(2, -1, np.int64)
    bel_px = np.zeros(2)
    known_inv = 0
    inv = 0
    max_abs_inv = 0
    inv_area = 0.0
    t_inv = dec_t[0] if nd > 0 else 0
    n_missed = 0
    n_fills = 0
    n_stale = 0
    n_cancel_eff = 0
    n_expired = 0
    n_errors = 0
    ib = 0
    it = 0
    idec = 0
    isig = -1
    cur_b = -1
    while True:
        t_tr = trade_t[it] if it < nt else big
        t_bk = book_t[ib] if ib < nb else big
        t_ex = t_tr if t_tr < t_bk else t_bk
        t_exp = expire[0] if expire[0] < expire[1] else expire[1]
        t_act = a_t[a_head & mask] if a_head < a_tail else big
        t_kn = k_t[k_head & mask] if k_head < k_tail else big
        t_dc = dec_t[idec] if idec < nd else big
        tmin = t_ex
        if t_exp < tmin:
            tmin = t_exp
        if t_act < tmin:
            tmin = t_act
        if t_kn < tmin:
            tmin = t_kn
        if t_dc < tmin:
            tmin = t_dc
        if tmin == big or tmin > t_end:
            break
        if t_ex == tmin:
            if t_tr <= t_bk:  # trades before book updates at equal times
                px = trade_px[it]
                for j in range(2):
                    oid = live[j]
                    if oid < 0:
                        continue
                    s = 1 - 2 * j
                    p = o_px[oid]
                    hits = trade_sell[it] if s > 0 else not trade_sell[it]
                    if not hits:
                        continue
                    reason = 0
                    if abs(px - p) <= eps:
                        q[j] -= trade_qty[it]
                        traded[j] += trade_qty[it]
                        if q[j] < -1e-12:
                            reason = 1
                    elif (s > 0 and px < p) or (s < 0 and px > p):
                        reason = 2
                    if reason > 0:
                        o_status[oid] = FILLED
                        o_fill_t[oid] = t_tr
                        o_reason[oid] = reason
                        o_stale[oid] = 1 if oid <= max_cancel_oid[j] else 0
                        n_stale += o_stale[oid]
                        n_fills += 1
                        inv_area += abs(inv) * (t_tr - t_inv)
                        t_inv = t_tr
                        inv += s
                        if abs(inv) > max_abs_inv:
                            max_abs_inv = abs(inv)
                        o_inv[oid] = inv
                        o_seq[oid] = n_fills - 1
                        presence[j] += t_tr - live_since[j]
                        live[j] = -1
                        expire[j] = big
                        k_t[k_tail & mask] = t_tr + lat
                        k_side[k_tail & mask] = j
                        k_kind[k_tail & mask] = _K_FILL
                        k_oid[k_tail & mask] = oid
                        k_tail += 1
                it += 1
            else:
                for j in range(2):
                    oid = live[j]
                    if oid < 0:
                        continue
                    s = 1 - 2 * j
                    p = o_px[oid]
                    own = bid[ib] if s > 0 else ask[ib]
                    own_q = bid_qty[ib] if s > 0 else ask_qty[ib]
                    opp = ask[ib] if s > 0 else bid[ib]
                    if (s > 0 and opp <= p + eps) or (s < 0 and opp >= p - eps):
                        o_status[oid] = FILLED
                        o_fill_t[oid] = t_bk
                        o_reason[oid] = 3
                        o_stale[oid] = 1 if oid <= max_cancel_oid[j] else 0
                        n_stale += o_stale[oid]
                        n_fills += 1
                        inv_area += abs(inv) * (t_bk - t_inv)
                        t_inv = t_bk
                        inv += s
                        if abs(inv) > max_abs_inv:
                            max_abs_inv = abs(inv)
                        o_inv[oid] = inv
                        o_seq[oid] = n_fills - 1
                        presence[j] += t_bk - live_since[j]
                        live[j] = -1
                        expire[j] = big
                        k_t[k_tail & mask] = t_bk + lat
                        k_side[k_tail & mask] = j
                        k_kind[k_tail & mask] = _K_FILL
                        k_oid[k_tail & mask] = oid
                        k_tail += 1
                        continue
                    if abs(own - p) <= eps:
                        dd = own_q
                        if visible[j] and model == _PROPORTIONAL:
                            d_exp = d_prev[j] - traded[j]
                            if d_exp > 0.0 and dd < d_exp and q[j] > 0.0:
                                q[j] -= (d_exp - dd) * q[j] / d_exp
                        if q[j] > dd:
                            q[j] = dd
                        d_prev[j] = dd
                        traded[j] = 0.0
                        visible[j] = True
                    elif (s > 0 and own < p) or (s < 0 and own > p):
                        q[j] = 0.0
                        d_prev[j] = 0.0
                        traded[j] = 0.0
                        visible[j] = True
                    else:
                        visible[j] = False
                        traded[j] = 0.0
                cur_b = ib
                ib += 1
            continue
        if t_exp == tmin:
            for j in range(2):
                if expire[j] == tmin and live[j] >= 0:
                    o_status[live[j]] = EXPIRED
                    presence[j] += tmin - live_since[j]
                    # the strategy learns of the expiry one latency later, like a miss
                    k_t[k_tail & mask] = tmin + lat
                    k_side[k_tail & mask] = j
                    k_kind[k_tail & mask] = _K_EXPIRE
                    k_oid[k_tail & mask] = live[j]
                    k_tail += 1
                    live[j] = -1
                    expire[j] = big
                    n_expired += 1
            continue
        if t_act == tmin:
            r = a_head & mask
            j = a_side[r]
            oid = a_oid[r]
            a_head += 1
            if a_kind[r] == _CANCEL:
                if live[j] == oid:
                    o_status[oid] = CANCELLED
                    presence[j] += tmin - live_since[j]
                    live[j] = -1
                    expire[j] = big
                    n_cancel_eff += 1
                continue
            touch = np.nan
            if cur_b >= 0:
                touch = bid[cur_b] if j == 0 else ask[cur_b]
            if cur_b >= 0 and abs(touch - o_px[oid]) <= eps:
                if live[j] >= 0:  # cannot happen: every new order is preceded by a cancel
                    n_errors += 1
                    o_status[live[j]] = CANCELLED
                    presence[j] += tmin - live_since[j]
                live[j] = oid
                qq = bid_qty[cur_b] if j == 0 else ask_qty[cur_b]
                q[j] = qq
                o_q0[oid] = qq
                d_prev[j] = qq
                traded[j] = 0.0
                visible[j] = True
                live_since[j] = tmin
                expire[j] = tmin + rest if rest > 0 else big
                o_status[oid] = LIVE
            else:
                o_status[oid] = MISSED
                n_missed += 1
                k_t[k_tail & mask] = tmin + lat
                k_side[k_tail & mask] = j
                k_kind[k_tail & mask] = _K_MISS
                k_oid[k_tail & mask] = oid
                k_tail += 1
            continue
        if t_kn == tmin:
            r = k_head & mask
            j = k_side[r]
            if k_kind[r] == _K_FILL:
                known_inv += 1 - 2 * j
            if bel_oid[j] == k_oid[r]:
                bel_oid[j] = -1
            k_head += 1
            continue
        # decision
        while isig + 1 < ns and sig_t[isig + 1] <= t_dc:
            isig += 1
        wb = sig_wb[isig] if isig >= 0 else False
        wa = sig_wa[isig] if isig >= 0 else False
        for j in range(2):
            obs = dec_bid[idec] if j == 0 else dec_ask[idec]
            if j == 0:
                allowed = known_inv < limit and np.isfinite(obs)
                wd = wb
            else:
                allowed = known_inv > -limit and np.isfinite(obs)
                wd = wa
            want = allowed and not wd
            drop = not want
            if keep_on_withdraw and allowed and wd:
                drop = False  # keep a resting order at the same price, but send nothing new
            if bel_oid[j] >= 0 and (always_replace or drop or abs(bel_px[j] - obs) > eps):
                a_t[a_tail & mask] = t_dc + lat
                a_side[a_tail & mask] = j
                a_kind[a_tail & mask] = _CANCEL
                a_oid[a_tail & mask] = bel_oid[j]
                a_tail += 1
                if bel_oid[j] > max_cancel_oid[j]:
                    max_cancel_oid[j] = bel_oid[j]
                bel_oid[j] = -1
            if want and bel_oid[j] < 0:
                if n_orders == o_side.shape[0]:
                    cap = 2 * n_orders
                    o_side = _grow(o_side, cap)
                    o_px = _grow(o_px, cap)
                    o_sent = _grow(o_sent, cap)
                    o_status = _grow(o_status, cap)
                    o_fill_t = _grow(o_fill_t, cap)
                    o_q0 = _grow(o_q0, cap)
                    o_reason = _grow(o_reason, cap)
                    o_stale = _grow(o_stale, cap)
                    o_inv = _grow(o_inv, cap)
                    o_seq = _grow(o_seq, cap)
                oid = n_orders
                n_orders += 1
                o_side[oid] = j
                o_px[oid] = obs
                o_sent[oid] = t_dc
                o_status[oid] = PENDING
                o_fill_t[oid] = -1
                o_q0[oid] = np.nan
                o_reason[oid] = 0
                o_stale[oid] = 0
                o_inv[oid] = 0
                o_seq[oid] = -1
                a_t[a_tail & mask] = t_dc + lat
                a_side[a_tail & mask] = j
                a_kind[a_tail & mask] = _NEW
                a_oid[a_tail & mask] = oid
                a_tail += 1
                bel_oid[j] = oid
                bel_px[j] = obs
        if a_tail - a_head > _RING - 8 or k_tail - k_head > _RING - 8:
            n_errors += 1_000_000  # ring overflow: the run is invalid
            break
        idec += 1
    t_stop = t_end if t_end < big else t_inv
    for j in range(2):
        if live[j] >= 0:
            presence[j] += t_stop - live_since[j]
    inv_area += abs(inv) * (t_stop - t_inv)
    t0 = dec_t[0] if nd > 0 else t_stop
    window = t_stop - t0
    stats = np.array([n_orders, n_missed, n_fills, n_stale, n_cancel_eff, n_expired,
                      presence[0], presence[1], max_abs_inv,
                      inv_area / window if window > 0 else 0.0, inv, window, n_errors], np.float64)
    return (o_side[:n_orders], o_px[:n_orders], o_sent[:n_orders], o_status[:n_orders],
            o_fill_t[:n_orders], o_q0[:n_orders], o_reason[:n_orders], o_stale[:n_orders],
            o_inv[:n_orders], o_seq[:n_orders], stats)


@dataclass
class QuoteRun:
    orders: pd.DataFrame  # one row per order sent
    stats: dict

    @property
    def fills(self) -> pd.DataFrame:
        """Filled orders in the order the engine filled them."""
        return self.orders[self.orders["status"] == FILLED].sort_values("fill_seq")


def simulate_quotes(market: lobsim.Market, dec_t, dec_bid, dec_ask, latency_us: int, limit: int,
                    model: int = lobsim.PESSIMISTIC, tick: float = 0.1, *, sig_t=None, withdraw_bid=None,
                    withdraw_ask=None, keep_on_withdraw: bool = False, always_replace: bool = False,
                    rest_us: int = 0,
                    t_end: int | None = None) -> QuoteRun:
    """Run the quoting engine. ``dec_*``: decision times (observation clock, sorted) and the
    touch observed at each. ``sig_t``/``withdraw_*``: optional signal (withdraw that side
    while the latest signal point at or before the decision says so). With
    ``keep_on_withdraw`` a withdrawal only stops new orders on that side; a resting order at
    the observed touch is kept (exploratory variant, Phase 7)."""
    dec_t = np.asarray(dec_t, np.int64)
    if np.any(np.diff(dec_t) < 0):
        raise ValueError("decision times must be sorted")
    if sig_t is None:
        sig_t = np.empty(0, np.int64)
        withdraw_bid = np.empty(0, np.bool_)
        withdraw_ask = np.empty(0, np.bool_)
    elif withdraw_bid is None or withdraw_ask is None:
        raise ValueError("sig_t needs both withdraw_bid and withdraw_ask")
    sig_t = np.asarray(sig_t, np.int64)
    if np.any(np.diff(sig_t) < 0):
        raise ValueError("signal times must be sorted")
    dec_bid, dec_ask = np.asarray(dec_bid, float), np.asarray(dec_ask, float)
    withdraw_bid, withdraw_ask = np.asarray(withdraw_bid, np.bool_), np.asarray(withdraw_ask, np.bool_)
    if not (dec_t.ndim == dec_bid.ndim == dec_ask.ndim == 1 and len(dec_t) == len(dec_bid) == len(dec_ask)):
        raise ValueError("dec_t, dec_bid and dec_ask must be 1-d arrays of the same length")
    if not (sig_t.ndim == withdraw_bid.ndim == withdraw_ask.ndim == 1
            and len(sig_t) == len(withdraw_bid) == len(withdraw_ask)):
        raise ValueError("sig_t, withdraw_bid and withdraw_ask must be 1-d arrays of the same length")
    if t_end is None:
        t_end = int(max(market.book_t[-1], market.trade_t[-1] if len(market.trade_t) else 0))
    out = _run(market.book_t, market.bid, market.bid_qty, market.ask, market.ask_qty,
               market.trade_t, market.trade_px, market.trade_qty, market.trade_seller_aggr,
               dec_t, dec_bid, dec_ask, sig_t, withdraw_bid, withdraw_ask,
               int(latency_us), int(limit), int(model), tick * 1e-3, bool(always_replace), int(rest_us),
               int(t_end), bool(keep_on_withdraw))
    side, px, sent, status, fill_t, q0, reason, stale, inv, seq, st = out
    orders = pd.DataFrame({"side": np.where(side == 0, 1, -1).astype(np.int8), "price": px,
                           "sent_t_us": sent, "status": status.astype(np.int8), "fill_t_us": fill_t,
                           "q0": q0, "fill_reason": reason.astype(np.int8), "stale": stale.astype(bool),
                           "inventory_after": inv.astype(np.int32), "fill_seq": seq})
    stats = dict(zip(STAT_NAMES, st.tolist()))
    if stats["n_errors"] > 0:
        raise RuntimeError(f"quoting engine reported {stats['n_errors']:.0f} errors")
    return QuoteRun(orders, stats)


def decompose(book_t: np.ndarray, mid: np.ndarray, fill_t: np.ndarray, side: np.ndarray, price: np.ndarray,
              p0: float, t_end: int, horizon_us: int = 1_000_000) -> pd.DataFrame:
    """Per-fill PnL in bps of one unit's notional (P0), split exactly into the captured
    spread (vs the mid strictly before the fill), adverse selection over ``horizon_us`` and
    holding to ``t_end`` (all mids on the exchange clock)."""
    fill_t = np.asarray(fill_t, np.int64)
    s = np.asarray(side, float)
    price = np.asarray(price, float)
    i_pre = np.searchsorted(book_t, fill_t, side="left") - 1
    m_pre = np.where(i_pre >= 0, mid[np.maximum(i_pre, 0)], np.nan)
    t_h = np.minimum(fill_t + horizon_us, t_end)
    m_h = mid[np.searchsorted(book_t, t_h, side="right") - 1]
    m_end = mid[np.searchsorted(book_t, t_end, side="right") - 1]
    k = 1e4 / p0
    out = pd.DataFrame({
        "spread": k * s * (m_pre - price),
        "adverse": k * s * (m_h - m_pre),
        "holding": k * s * (m_end - m_h),
    })
    out["pnl"] = k * s * (m_end - price)
    return out

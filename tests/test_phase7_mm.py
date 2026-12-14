"""Phase 7 quoting engine (qml.mm): equivalence with qml.lobsim in schedule mode, latency
of own-order feedback, cancels in flight, re-quoting, misses, inventory limit, decomposition."""

import numpy as np
import pandas as pd
import pytest

from qml import lobsim, mm


def mk(book_rows, trade_rows):
    b = pd.DataFrame(book_rows, columns=["timestamp", "bid_price", "bid_amount", "ask_price", "ask_amount"])
    t = pd.DataFrame(trade_rows, columns=["time_us", "price", "qty", "is_buyer_maker"])
    return lobsim.Market.from_frames(b, t)


def random_market(seed, n=4000, tick=0.1):
    """Random L1 stream on a millisecond clock (ties between trades and quotes are common)."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.integers(0, 3, n)) * 1000 + 1000
    bid_ticks = 1000 + np.cumsum(rng.choice([-1, 0, 0, 0, 0, 1], n))
    spread = rng.choice([1, 1, 1, 2], n)
    bid = bid_ticks * tick
    ask = (bid_ticks + spread) * tick
    bq = rng.integers(1, 8, n).astype(float)
    aq = rng.integers(1, 8, n).astype(float)
    book = pd.DataFrame({"timestamp": t, "bid_price": bid, "bid_amount": bq, "ask_price": ask, "ask_amount": aq})
    nt = n // 2
    it = np.sort(rng.integers(0, n, nt))
    sell = rng.random(nt) < 0.5
    through = rng.random(nt) < 0.05
    px = np.where(sell, bid[it] - through * tick, ask[it] + through * tick)
    trades = pd.DataFrame({"time_us": t[it] + rng.integers(0, 2, nt) * 1000, "price": px,
                           "qty": rng.integers(1, 5, nt).astype(float), "is_buyer_maker": sell})
    trades = trades.sort_values("time_us", kind="stable").reset_index(drop=True)
    return book, trades


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("model", [lobsim.PESSIMISTIC, lobsim.PROPORTIONAL])
@pytest.mark.parametrize("lat_ms,every_ms,rest_ms", [(5, 50, 50), (1, 20, 20), (20, 60, 30)])
def test_schedule_mode_reproduces_lobsim(seed, model, lat_ms, every_ms, rest_ms):
    book, trades = random_market(seed)
    m = lobsim.Market.from_frames(book, trades)
    t = book["timestamp"].to_numpy()
    dec = np.arange(t[0] + every_ms * 1000, t[-1] - 200_000, every_ms * 1000)
    i = np.searchsorted(t, dec, side="right") - 1
    dbid, dask = book["bid_price"].to_numpy()[i], book["ask_price"].to_numpy()[i]
    run = mm.simulate_quotes(m, dec, dbid, dask, lat_ms * 1000, limit=10**9, model=model, tick=0.1,
                             always_replace=True, rest_us=rest_ms * 1000)
    o = run.orders
    assert len(o) == 2 * len(dec)
    arrive = np.repeat(dec, 2) + lat_ms * 1000
    side = np.tile([1, -1], len(dec))
    price = np.column_stack([dbid, dask]).ravel()
    ref = lobsim.simulate(m, arrive, arrive + rest_ms * 1000, side, price, model=model, tick=0.1)
    status = np.select([o.status == mm.FILLED, o.status == mm.MISSED], [lobsim.FILLED, lobsim.MISSED],
                       lobsim.UNFILLED)
    assert np.array_equal(o["side"].to_numpy(), side)
    assert np.array_equal(status, ref["status"].to_numpy())
    f = status == lobsim.FILLED
    assert f.sum() > 10
    assert np.array_equal(o["fill_t_us"].to_numpy()[f], ref["fill_t_us"].to_numpy()[f])
    assert np.array_equal(o["fill_reason"].to_numpy()[f], ref["fill_reason"].to_numpy()[f])
    placed = status != lobsim.MISSED
    np.testing.assert_array_equal(o["q0"].to_numpy()[placed], ref["q0"].to_numpy()[placed])


BOOK = [(0, 100.0, 2.0, 100.1, 3.0)]
DEC = np.arange(1000, 200_000, 1000)  # a decision every millisecond


def quotes(m, lat=5000, limit=5, dec=DEC, **kw):
    n = len(dec)
    return mm.simulate_quotes(m, dec, np.full(n, 100.0), np.full(n, 100.1), lat, limit=limit, tick=0.1,
                              t_end=200_000, **kw)


def test_requote_waits_for_own_fill_feedback():
    m = mk(BOOK, [(20_000, 100.0, 5.0, True)])  # sells 5 at the bid: our bid (queue 2) fills at 20 ms
    r = quotes(m, lat=5000)
    bids = r.orders[r.orders.side == 1]
    assert bids.iloc[0].status == mm.FILLED and bids.iloc[0].fill_t_us == 20_000
    # the fill is known at 25 ms: the next bid is sent at the first decision at or after that
    assert bids.iloc[1].sent_t_us == 25_000
    assert r.stats["n_fills"] == 1 and r.stats["final_inventory"] == 1


def test_inventory_limit_uses_known_inventory():
    m = mk(BOOK, [(20_000, 100.0, 5.0, True), (40_000, 100.0, 50.0, True)])
    r = quotes(m, lat=5000, limit=1)
    bids = r.orders[r.orders.side == 1]
    assert len(bids) == 1  # after the known fill, inventory 1 = limit: no new bid
    asks = r.orders[r.orders.side == -1]
    assert len(asks) == 1 and asks.iloc[0].status == mm.LIVE


def test_fill_while_cancel_in_flight_is_stale():
    # signal withdraws the ask from 50 ms: cancel effective at 55 ms
    sig_t = np.array([0, 50_000])
    wa = np.array([False, True])
    wb = np.array([False, False])
    for t_trade, filled in ((55_000, True), (56_000, False)):
        m = mk(BOOK, [(t_trade, 100.1, 10.0, False)])  # buyer lifts 10 at the ask (queue 3)
        r = quotes(m, lat=5000, sig_t=sig_t, withdraw_bid=wb, withdraw_ask=wa)
        ask = r.orders[r.orders.side == -1].iloc[0]
        if filled:  # same millisecond as the cancel: the trade comes first
            assert ask.status == mm.FILLED and ask.stale
            assert r.stats["n_stale_fills"] == 1
        else:
            assert ask.status == mm.CANCELLED and r.stats["n_fills"] == 0


def test_requote_only_on_price_change():
    book = BOOK + [(30_000, 100.0, 9.0, 100.1, 1.0),  # size change only
                   (60_000, 99.9, 1.0, 100.1, 4.0)]  # bid level emptied, spread widens
    m = mk(book, [])
    dec = np.array([1000, 30_000, 60_000, 61_000])
    bid = np.array([100.0, 100.0, 99.9, 99.9])
    ask = np.full(4, 100.1)
    r = mm.simulate_quotes(m, dec, bid, ask, 5000, limit=5, tick=0.1, t_end=200_000)
    o = r.orders
    assert len(o) == 3  # initial bid and ask, then one bid re-quote at 60 ms
    assert list(o.sent_t_us) == [1000, 1000, 60_000]
    assert list(o.side) == [1, -1, 1]
    assert list(o.status) == [mm.CANCELLED, mm.LIVE, mm.LIVE]
    assert r.stats["n_cancels_effective"] == 1


def test_one_tick_touch_move_fills_the_opposite_quote():
    m = mk(BOOK + [(60_000, 100.1, 1.0, 100.2, 4.0)], [])  # the ask level at 100.1 is gone
    r = quotes(m, lat=5000, dec=np.array([1000, 2000]))
    ask = r.orders[r.orders.side == -1].iloc[0]
    assert ask.status == mm.FILLED and ask.fill_t_us == 60_000 and ask.fill_reason == lobsim.REASON_OPPOSITE_TOUCH


def test_missed_order_is_resent_after_feedback():
    book = [(0, 100.0, 2.0, 100.1, 3.0), (3000, 99.9, 2.0, 100.0, 3.0), (4000, 100.0, 2.0, 100.1, 3.0)]
    m = mk(book, [])
    dec = np.array([1000, 2000, 6000, 7000, 12_000])
    r = mm.simulate_quotes(m, dec, np.full(5, 100.0), np.full(5, 100.1), 2000, limit=5, tick=0.1, t_end=50_000)
    bids = r.orders[r.orders.side == 1]
    # sent at 1 ms, arrives at 3 ms when the bid is 99.9: missed, known at 5 ms, re-sent at 6 ms
    assert bids.iloc[0].status == mm.MISSED
    assert bids.iloc[1].sent_t_us == 6000 and bids.iloc[1].status == mm.LIVE
    assert r.stats["n_missed"] >= 1


def test_inventory_bookkeeping_and_latency_overshoot():
    """Inventory follows the fills. With near-instant feedback it exceeds the limit by at most
    one unit. With 5 ms feedback, re-quotes sent before a fill is known can also fill,
    so the overshoot can be larger. That is part of what Phase 7 measures."""
    book, trades = random_market(7, n=6000)
    m = lobsim.Market.from_frames(book, trades)
    t = book["timestamp"].to_numpy()
    over = {}
    for lat in (1, 5000):
        for limit in (1, 3):
            r = mm.simulate_quotes(m, t, book["bid_price"].to_numpy(), book["ask_price"].to_numpy(), lat,
                                   limit=limit, tick=0.1)
            inv = np.cumsum(r.fills["side"].to_numpy())
            assert np.array_equal(inv, r.fills["inventory_after"].to_numpy())
            assert r.stats["max_abs_inventory"] == np.abs(inv).max()
            assert r.stats["final_inventory"] == inv[-1]
            over[lat, limit] = np.abs(inv).max() - limit
    assert over[1, 1] <= 1 and over[1, 3] <= 1
    assert over[5000, 1] >= over[1, 1]


def test_decompose_is_exact():
    book_t = np.array([0, 10, 20, 1_000_020, 2_000_000])
    mid = np.array([100.05, 100.05, 99.95, 99.85, 100.25])
    d = mm.decompose(book_t, mid, np.array([20, 1_000_020]), np.array([1, -1]), np.array([100.0, 99.9]),
                     p0=100.0, t_end=2_000_000)
    # buy at 100.0, mid just before 100.05: spread +0.05; mid 1 s later 99.85: adverse -0.2
    np.testing.assert_allclose(d.loc[0, ["spread", "adverse", "holding", "pnl"]],
                               np.array([0.05, -0.20, 0.40, 0.25]) * 100, atol=1e-9)
    np.testing.assert_allclose(d[["spread", "adverse", "holding"]].sum(axis=1), d["pnl"], atol=1e-9)


def test_keep_on_withdraw_keeps_resting_order_but_sends_no_new_one():
    sig_t = np.array([0, 50_000])
    wa = np.array([False, True])
    wb = np.array([False, False])
    m = mk(BOOK + [(100_000, 100.0, 2.0, 100.2, 3.0)], [(80_000, 100.1, 10.0, False)])
    keep = quotes(m, lat=5000, sig_t=sig_t, withdraw_bid=wb, withdraw_ask=wa, keep_on_withdraw=True)
    ask = keep.orders[keep.orders.side == -1]
    # the resting ask is not cancelled at 50 ms and fills at 80 ms; no new ask is sent afterwards
    assert len(ask) == 1 and ask.iloc[0].status == mm.FILLED and ask.iloc[0].fill_t_us == 80_000
    assert not ask.iloc[0].stale
    cancel = quotes(m, lat=5000, sig_t=sig_t, withdraw_bid=wb, withdraw_ask=wa)
    ask = cancel.orders[cancel.orders.side == -1]
    assert len(ask) == 1 and ask.iloc[0].status == mm.CANCELLED


def test_keep_on_withdraw_cancels_when_the_touch_moves():
    sig_t = np.array([0, 50_000])
    wa = np.array([False, True])
    wb = np.array([False, False])
    m = mk(BOOK + [(60_000, 100.0, 2.0, 100.2, 3.0)], [])
    dec = np.array([1000, 50_000, 60_000, 70_000])
    r = mm.simulate_quotes(m, dec, np.full(4, 100.0), np.array([100.1, 100.1, 100.2, 100.2]), 5000, limit=5,
                           tick=0.1, t_end=200_000, sig_t=sig_t, withdraw_bid=wb, withdraw_ask=wa,
                           keep_on_withdraw=True)
    ask = r.orders[r.orders.side == -1]
    assert len(ask) == 1 and ask.iloc[0].status == mm.CANCELLED  # touch moved: cancelled, not re-sent


def test_expired_order_is_requoted_after_feedback():
    # constant touch, no trades: with a 50 ms rest the bid expires and must be re-sent once the
    # strategy learns of the expiry (expiry + latency), not left empty for the rest of the run
    m = mk(BOOK, [])
    r = quotes(m, lat=5000, rest_us=50_000)
    bids = r.orders[r.orders["side"] == 1].reset_index(drop=True)
    assert bids.loc[0, "status"] == mm.EXPIRED
    # first bid decided at 1 ms, live 6–56 ms, expires at 56 ms, known at 61 ms, re-sent at 61 ms
    assert bids.loc[1, "sent_t_us"] == 61_000
    assert len(bids) >= 3
    assert r.stats["n_expired"] >= 2


def test_mismatched_input_lengths_raise():
    m = mk(BOOK, [])
    n = len(DEC)
    with pytest.raises(ValueError):
        mm.simulate_quotes(m, DEC, np.full(n - 1, 100.0), np.full(n, 100.1), 5000, limit=5, tick=0.1)
    with pytest.raises(ValueError):
        mm.simulate_quotes(m, DEC, np.full(n, 100.0), np.full(n, 100.1), 5000, limit=5, tick=0.1,
                           sig_t=np.array([0, 1000]), withdraw_bid=np.array([True]),
                           withdraw_ask=np.array([False, False]))
    with pytest.raises(ValueError):
        mm.simulate_quotes(m, DEC, np.full(n, 100.0), np.full(n, 100.1), 5000, limit=5, tick=0.1,
                           sig_t=np.array([0, 1000]))

"""Hand-built scenarios for each queue rule in qml.lobsim (see docs/phase3-plan.md)."""

import numpy as np
import pandas as pd

from qml import lobsim as S


def mk(book_rows, trade_rows):
    """book rows: (t, bid, bid_qty, ask, ask_qty); trade rows: (t, price, qty, seller_aggressor)."""
    b = pd.DataFrame(book_rows, columns=["timestamp", "bid_price", "bid_amount", "ask_price", "ask_amount"])
    t = pd.DataFrame(trade_rows, columns=["time_us", "price", "qty", "is_buyer_maker"])
    return S.Market.from_frames(b, t)


def run(m, arrive, side, price, expire=None, model=S.PESSIMISTIC):
    expire = arrive + 1_000_000 if expire is None else expire
    return S.simulate(m, [arrive], [expire], [side], [price], model=model, tick=0.1).iloc[0]


BOOK0 = [(0, 100.0, 2.0, 100.1, 3.0)]


def test_fill_when_queue_ahead_exhausted():
    m = mk(BOOK0, [(10, 100.0, 1.5, True), (20, 100.0, 0.5, True), (30, 100.0, 0.1, True)])
    r = run(m, 5, +1, 100.0)
    # Q0 = 2: after 1.5 -> 0.5, after 0.5 -> 0 (not yet), after 0.1 -> -0.1 filled
    assert r.status == S.FILLED and r.fill_t_us == 30 and r.q0 == 2.0
    assert r.fill_reason == S.REASON_QUEUE


def test_buyer_initiated_trades_do_not_fill_a_bid():
    m = mk(BOOK0, [(10, 100.0, 5.0, False)])
    r = run(m, 5, +1, 100.0)
    assert r.status == S.UNFILLED and r.fill_reason == S.REASON_NONE


def test_trade_through_fills():
    m = mk(BOOK0, [(10, 99.9, 0.01, True)])
    r = run(m, 5, +1, 100.0)
    assert r.status == S.FILLED and r.fill_t_us == 10 and r.fill_reason == S.REASON_TRADE_THROUGH


def test_opposite_touch_moving_onto_our_price_fills():
    m = mk(BOOK0 + [(10, 99.9, 1.0, 100.0, 1.0)], [])
    r = run(m, 5, +1, 100.0)
    assert r.status == S.FILLED and r.fill_t_us == 10 and r.fill_reason == S.REASON_OPPOSITE_TOUCH


def test_missed_when_touch_changed_before_arrival():
    m = mk(BOOK0 + [(3, 100.1, 1.0, 100.2, 1.0)], [])
    assert run(m, 5, +1, 100.0).status == S.MISSED


def test_trades_at_arrival_millisecond_do_not_count():
    m = mk(BOOK0, [(5, 100.0, 10.0, True)])
    assert run(m, 5, +1, 100.0).status == S.UNFILLED


def test_expiry():
    m = mk(BOOK0, [(2_000_000, 100.0, 10.0, True)])
    assert run(m, 5, +1, 100.0).status == S.UNFILLED


def test_queue_models_differ_on_cancellations():
    # join behind 4; 6 more join behind us (D=10); 4 cancel (D=6); then a 3-lot sells at P
    book = BOOK0[:0] + [(0, 100.0, 4.0, 100.1, 3.0), (10, 100.0, 10.0, 100.1, 3.0), (20, 100.0, 6.0, 100.1, 3.0)]
    m = mk(book, [(30, 100.0, 3.0, True)])
    pess = run(m, 5, +1, 100.0, model=S.PESSIMISTIC)  # Q stays 4 -> 1 left
    prop = run(m, 5, +1, 100.0, model=S.PROPORTIONAL)  # Q = 4 - 4*4/10 = 2.4 -> filled
    assert pess.status == S.UNFILLED
    assert prop.status == S.FILLED and prop.fill_t_us == 30


def test_displayed_size_caps_queue_in_both_models():
    # D drops from 2 to 0.5: at most 0.5 can be ahead of us
    m = mk(BOOK0 + [(10, 100.0, 0.5, 100.1, 3.0)], [(20, 100.0, 0.6, True)])
    for model in (S.PESSIMISTIC, S.PROPORTIONAL):
        assert run(m, 5, +1, 100.0, model=model).status == S.FILLED


def test_level_emptied_sets_queue_to_zero():
    # bid level 100.0 disappears (bid -> 99.9) without trades: we would be alone at 100.0
    m = mk(BOOK0 + [(10, 99.9, 5.0, 100.1, 3.0)], [(20, 99.9, 0.01, True)])
    r = run(m, 5, +1, 100.0)
    assert r.status == S.FILLED and r.fill_t_us == 20


def test_level_hidden_behind_better_price_keeps_queue():
    # a better bid appears; trades at our price still deplete our queue
    m = mk(BOOK0 + [(10, 100.1, 1.0, 100.2, 3.0)], [(20, 100.1, 1.0, True), (30, 100.0, 2.5, True)])
    r = run(m, 5, +1, 100.0)
    assert r.status == S.FILLED and r.fill_t_us == 30


def test_sell_side_mirror():
    m = mk(BOOK0, [(10, 100.1, 2.0, False), (20, 100.1, 1.5, False)])
    r = run(m, 5, -1, 100.1)  # Q0 = 3: 3 - 2 - 1.5 < 0
    assert r.status == S.FILLED and r.fill_t_us == 20
    m2 = mk(BOOK0, [(10, 100.2, 0.01, False)])  # buy trades through our ask
    assert run(m2, 5, -1, 100.1).status == S.FILLED
    m3 = mk(BOOK0, [(10, 100.1, 9.0, True)])  # seller-initiated: cannot hit an ask
    assert run(m3, 5, -1, 100.1).status == S.UNFILLED


def test_same_timestamp_trade_processed_before_book_update():
    # trade of 1.5 and the book update reflecting it share t=10: no double counting
    m = mk(BOOK0 + [(10, 100.0, 0.5, 100.1, 3.0)], [(10, 100.0, 1.5, True), (20, 100.0, 0.4, True)])
    for model in (S.PESSIMISTIC, S.PROPORTIONAL):
        assert run(m, 5, +1, 100.0, model=model).status == S.UNFILLED  # 2 - 1.5 - 0.4 = 0.1 ahead


def test_markouts():
    bt = np.array([0, 1000, 2000])
    mid = np.array([100.0, 101.0, 99.0])
    out = S.markouts(bt, mid, np.array([0, -1, 1500]), np.array([1, 1, -1]), np.array([100.0, 100.0, 101.0]),
                     horizons_ms=(1,))
    assert np.isclose(out["markout_1ms"][0], 1 / 100 * 1e4)
    assert np.isnan(out["markout_1ms"][1])  # unfilled
    assert np.isnan(out["markout_1ms"][2])  # 1500 + 1000 > end of data

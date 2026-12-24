import numpy as np
import pandas as pd

from qml import levels


def _book(rows):
    return pd.DataFrame(rows, columns=["local_timestamp", "bid_price", "bid_amount", "ask_price", "ask_amount"])


def test_touch_events_classifies_moves():
    b = _book([
        (1, 100.0, 5, 100.1, 5),
        (2, 100.0, 3, 100.2, 4),   # ask up -> revealed ask level at 100.2
        (3, 100.1, 1, 100.2, 4),   # bid up -> new bid level at 100.1
        (4, 100.1, 2, 100.2, 4),   # size change only -> no event
        (5, 100.0, 7, 100.1, 2),   # bid down (revealed) and ask down (new), same update
    ])
    ev = levels.touch_events(b, tick=0.1)
    got = list(zip(ev["t_obs_us"], ev["side"], ev["price"].round(1), ev["kind"], ev["size_at_event"]))
    assert got == [
        (2, -1, 100.2, levels.REVEALED, 4.0),
        (3, 1, 100.1, levels.NEW, 1.0),
        (5, 1, 100.0, levels.REVEALED, 7.0),
        (5, -1, 100.1, levels.NEW, 2.0),
    ]


def test_touch_events_ignore_float_noise():
    b = _book([(1, 0.30000000000000004, 1, 0.4, 1), (2, 0.3, 1, 0.4, 1)])
    assert len(levels.touch_events(b, tick=0.1)) == 0


def test_touch_events_only_use_current_and_previous_row():
    # an event at row i depends only on rows i-1 and i (no look-ahead)
    rng = np.random.default_rng(0)
    bid = 100 + np.cumsum(rng.integers(-1, 2, 200)) * 0.1
    b = _book([(i, bid[i], 1, bid[i] + 0.1, 1) for i in range(200)])
    full = levels.touch_events(b, 0.1)
    head = levels.touch_events(b.iloc[:120], 0.1)
    pd.testing.assert_frame_equal(full[full.t_obs_us < 120].reset_index(drop=True), head)

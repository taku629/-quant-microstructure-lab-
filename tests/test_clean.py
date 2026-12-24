import numpy as np
import pandas as pd

from qml.clean import causal_outlier_mask, validate_and_clean


def _df(rows):
    return pd.DataFrame(rows, columns=["timestamp", "local_timestamp", "ask_amount", "ask_price",
                                       "bid_price", "bid_amount"])


def test_cleaning_rules():
    df = _df([
        [1, 2, 1.0, 100.01, 100.00, 1.0],
        [1, 2, 1.0, 100.01, 100.00, 1.0],  # duplicate
        [3, 4, 1.0, 100.00, 100.01, 1.0],  # crossed
        [5, 6, np.nan, 100.01, 100.00, 1.0],  # missing
        [7, 8, 0.0, 100.01, 100.00, 1.0],  # zero size
        [9, 3, 1.0, 100.02, 100.01, 1.0],  # local ts out of order
        [11, 12, 1.0, 100.02, 100.02, 1.0],  # locked
    ])
    out, rep = validate_and_clean(df)
    assert rep.n_duplicates == 1 and rep.n_crossed_or_locked == 2
    assert rep.n_missing == 1 and rep.n_nonpositive == 1
    assert rep.n_local_ts_inversions == 1
    assert rep.n_negative_latency == 1  # ts=9, local=3
    assert out["local_timestamp"].is_monotonic_increasing
    assert len(out) == rep.n_output == 2


def test_outlier_mask_causal():
    mid = np.full(100, 100.0)
    mid[50] = 150.0
    m = causal_outlier_mask(mid, window=20, max_dev_bps=200)
    assert m[50] and m.sum() == 1
    # appending future data never changes earlier decisions
    m2 = causal_outlier_mask(np.concatenate([mid, np.full(10, 1e6)]), 20, 200)
    np.testing.assert_array_equal(m2[:100], m)

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from qml import analysis as A
from qml import data as D


def test_oos_r2_and_hit_rate():
    y = np.array([1.0, -1.0, 2.0, 0.0])
    assert A.oos_r2(y, np.zeros(4)) == 0.0
    assert A.oos_r2(y, y) == 1.0
    hr, n = A.hit_rate(np.array([1.0, 1.0, -1.0, 1.0]), y)
    assert n == 3 and hr == pytest.approx(1 / 3)  # zero return excluded


def test_nonoverlap_mask():
    m = A.nonoverlap_mask(np.arange(20), horizon_ms=500, grid_step_ms=100)
    assert m.sum() == 4 and m[0] and m[5]


def test_url_and_free_date():
    assert D.dataset_url("binance", "quotes", dt.date(2025, 11, 1), "BTCUSDT") == (
        "https://datasets.tardis.dev/v1/binance/quotes/2025/11/01/BTCUSDT.csv.gz")
    assert D.is_free_date(dt.date(2025, 11, 1)) and not D.is_free_date(dt.date(2025, 11, 2))
    with pytest.raises(ValueError):
        D.download("binance", "quotes", dt.date(2025, 11, 2), "BTCUSDT", "x")


def test_csv_parquet_roundtrip(tmp_path):
    p = tmp_path / "q.csv.gz"
    pd.DataFrame({
        "exchange": ["binance"] * 2, "symbol": ["BTCUSDT"] * 2,
        "timestamp": [1, 2], "local_timestamp": [3, 4],
        "ask_amount": [1.0, 2.0], "ask_price": [10.01, 10.02],
        "bid_price": [10.0, 10.01], "bid_amount": [3.0, 4.0],
    }).to_csv(p, index=False)
    df = D.load_quotes_csv(p)
    assert list(df["seq"]) == [0, 1]
    D.write_parquet(df, tmp_path / "q.parquet")
    back = D.read_parquet(tmp_path / "q.parquet")
    pd.testing.assert_frame_equal(df.reset_index(drop=True), back, check_categorical=False)

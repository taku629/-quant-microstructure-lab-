import datetime as dt
import zipfile

import numpy as np
import pandas as pd
import pytest

from qml import binance_archive as ba
from qml import trades as T


def test_archive_url_and_checksum():
    d = dt.date(2025, 11, 1)
    assert ba.archive_url("spot", "trades", "BTCUSDT", d) == (
        "https://data.binance.vision/data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-2025-11-01.zip")
    h = "a" * 64
    assert ba.parse_checksum(f"{h}  BTCUSDT-trades-2025-11-01.zip\n") == h
    with pytest.raises(ValueError):
        ba.parse_checksum("not-a-hash  file.zip")


def test_to_microseconds_units():
    assert ba.to_microseconds(np.array([1_761_955_200]))[0] == 1_761_955_200_000_000  # s
    assert ba.to_microseconds(np.array([1_761_955_200_123]))[0] == 1_761_955_200_123_000  # ms
    assert ba.to_microseconds(np.array([1_761_955_200_123_456]))[0] == 1_761_955_200_123_456  # µs
    assert ba.to_microseconds(np.array([1_761_955_200_123_456_789]))[0] == 1_761_955_200_123_456  # ns


def _zip(tmp_path, name, text):
    p = tmp_path / (name + ".zip")
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(name + ".csv", text)
    return p


def test_load_spot_trades(tmp_path):
    p = _zip(tmp_path, "t", "1,100.0,0.5,50.0,1761955200098001,False,True\n"
                            "2,99.99,0.1,9.999,1761955200098002,True,True\n")
    df = ba.load_spot_trades(p)
    assert list(df["trade_id"]) == [1, 2]
    assert df["is_buyer_maker"].tolist() == [False, True]
    assert df["time_us"].iloc[0] == 1761955200098001


def test_load_futures_bookticker(tmp_path):
    p = _zip(tmp_path, "b", "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time\n"
                            "10,100.0,1.0,100.1,2.0,1698796800003,1698796800008\n")
    df = ba.load_futures_bookticker(p)
    assert df["event_time_us"].iloc[0] == 1698796800008000
    assert df["bid_amount"].iloc[0] == 1.0 and df["ask_price"].iloc[0] == 100.1


def _trades(rows):
    return pd.DataFrame(rows, columns=["trade_id", "price", "qty", "time_us", "is_buyer_maker"])


def test_validate_and_sign_trades():
    df = _trades([[1, 100.0, 1.0, 10, False], [1, 100.0, 1.0, 10, False],  # duplicate id
                  [4, 100.0, 2.0, 20, True],  # ids 2, 3 missing
                  [5, -1.0, 1.0, 30, True]])  # bad price
    out, rep = T.validate_trades(df)
    assert rep.n_duplicate_ids == 1 and rep.n_nonpositive == 1
    assert rep.n_id_gaps == 1 and rep.n_missing_ids == 2 and rep.n_output == 2
    s = T.sign_trades(out, delay_us=5)
    assert s["sign"].tolist() == [1, -1]  # buyer maker => seller aggressor
    assert s["signed_qty"].tolist() == [1.0, -2.0]
    assert s["avail_us"].tolist() == [15, 25]


def test_trade_flow_respects_availability_clock():
    tr = T.sign_trades(_trades([[1, 1.0, 1.0, 100, False], [2, 1.0, 3.0, 200, True]]), delay_us=50)
    # at t=249 the second trade (avail 250) is not yet observable
    f = T.trade_flow_features(tr, np.array([149, 150, 249, 250]), window_ms=1)
    np.testing.assert_allclose(f["tfi_1ms"], [0, 1, 1, -2])
    np.testing.assert_allclose(f["tvol_1ms"], [0, 1, 1, 4])
    np.testing.assert_allclose(f["ntrades_1ms"], [0, 1, 1, 2])


def test_split_flow_by_quote_time_partitions():
    tr = T.sign_trades(_trades([[1, 1.0, 1.0, 100, False], [2, 1.0, 2.0, 200, False],
                                [3, 1.0, 4.0, 300, True]]), delay_us=0)
    t = np.array([300])
    fresh, stale = T.split_flow_by_quote_time(tr, t, window_ms=1, quote_exchange_us=np.array([150]))
    assert fresh[0] == 2.0 - 4.0 and stale[0] == 1.0
    total = T.window_sum(tr["avail_us"].to_numpy(), tr["signed_qty"].to_numpy(), t, 1)
    assert fresh[0] + stale[0] == total[0]


def test_align_with_quotes_locations():
    q = pd.DataFrame({"timestamp": [0, 100], "bid_price": [10.00, 10.05], "ask_price": [10.01, 10.06]})
    tr = T.sign_trades(_trades([[1, 10.01, 1, 50, False], [2, 10.00, 1, 60, True], [3, 10.03, 1, 70, False],
                                [4, 10.06, 1, 150, False], [5, 10.04, 1, 160, True]]), 0)
    al = T.align_with_quotes(tr, q, tick=0.01)
    assert al["location"].tolist() == ["at_ask", "at_bid", "above_ask", "at_ask", "below_bid"]
    np.testing.assert_allclose(al["dist_ticks"], [0, 0, 2, 0, 1])
    with pytest.raises(ValueError):
        T.align_with_quotes(tr, q.iloc[::-1], tick=0.01)

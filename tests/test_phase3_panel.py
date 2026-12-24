import zipfile

import numpy as np

from qml import binance_archive as ba
from qml import panel


def test_off_tick():
    px = np.array([34417.4, 34417.43, 34582.97, 100.0, 0.30000000000000004])
    np.testing.assert_array_equal(panel.off_tick(px, 0.1), [False, True, True, False, False])


def test_load_futures_trades(tmp_path):
    p = tmp_path / "t.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("t.csv", "id,price,qty,quote_qty,time,is_buyer_maker\n"
                            "4244484021,34651.4,0.01,346.514,1698796805027,false\n"
                            "4244484022,34651.3,0.05,1732.57,1698796805029,true\n")
    df = ba.load_futures_trades(p)
    assert df["time_us"].tolist() == [1698796805027000, 1698796805029000]
    assert df["is_buyer_maker"].tolist() == [False, True]
    assert list(df.columns[:2]) == ["trade_id", "price"]


def test_feature_sets_use_only_backward_windows():
    for h in panel.HORIZONS_MS:
        for cols in panel.feature_sets(h).values():
            assert not any(c.startswith("ret_") for c in cols)  # labels never used as features


def test_feature_sets_have_no_duplicate_columns():
    for h in panel.HORIZONS_MS:
        for cols in panel.feature_sets(h).values():
            assert len(cols) == len(set(cols))

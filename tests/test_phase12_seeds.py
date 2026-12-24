"""Phase 12: more network seeds. The networks-only path gives the same networks as the full
path, seeds are independent of which other seeds are fitted, and the stored test predictions
reproduce the R² rows. Synthetic data only."""

import datetime as dt
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qml import analysis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
phase8 = importlib.import_module("run_phase8")
aged = importlib.import_module("test_phase10_aged")

DAY = dt.date(2024, 1, 1)


def fit(train, gt, **kw):
    rows, meta, _ = phase8.fit_models("TEST", DAY, train, gt, nets=("mlp",), wide=False, phase4_refit=False,
                                      signal=False, **kw)
    return pd.DataFrame(rows), meta


@pytest.fixture(scope="module")
def data():
    return [aged.grid(0), aged.grid(1)], aged.grid(2)


def test_networks_only_path_gives_the_same_networks(data):
    train, gt = data
    r_full, m_full = fit(train, gt)
    preds = {}
    r_nets, m_nets = fit(train, gt, nets_only=True, keep_preds=preds)
    assert set(r_nets.model) == {"MLP", "MLP seed 0", "MLP seed 1", "MLP seed 2"}
    for k, v in m_nets["pred_sha256"].items():
        assert m_full["pred_sha256"][k] == v
    a = r_full[r_full.model.str.startswith("MLP")].reset_index(drop=True)[list(r_nets.columns)]
    pd.testing.assert_frame_equal(a, r_nets.reset_index(drop=True))
    # stored predictions reproduce every R² row, and their mean the ensemble
    for h in phase8.HORIZONS:
        y = preds[f"y {h}ms"]
        for s in (0, 1, 2):
            got = analysis.oos_r2(y, preds[f"MLP seed {s} {h}ms"])
            assert got == r_nets[(r_nets.model == f"MLP seed {s}") & (r_nets.horizon_ms == h)].oos_r2.iloc[0]
        ens = analysis.oos_r2(y, np.mean([preds[f"MLP seed {s} {h}ms"] for s in (0, 1, 2)], axis=0))
        assert ens == r_nets[(r_nets.model == "MLP") & (r_nets.horizon_ms == h)].oos_r2.iloc[0]


def test_a_seed_does_not_depend_on_the_other_seeds(data):
    train, gt = data
    _, m_a = fit(train, gt, nets_only=True, seeds=(0, 1, 2, 3))
    _, m_b = fit(train, gt, nets_only=True, seeds=(3,))
    assert m_a["pred_sha256"]["MLP seed 3"] == m_b["pred_sha256"]["MLP seed 3"]
    assert m_a["pred_sha256"]["MLP seed 3"] != m_a["pred_sha256"]["MLP seed 0"]


def test_networks_only_needs_no_signal_and_no_phase4_refit(data):
    train, gt = data
    with pytest.raises(ValueError):
        phase8.fit_models("TEST", DAY, train, gt, nets=("mlp",), wide=False, phase4_refit=False, signal=True,
                          nets_only=True)
    with pytest.raises(ValueError):
        phase8.fit_models("TEST", DAY, train, gt, nets=("mlp",), wide=False, phase4_refit=True, signal=False,
                          nets_only=True)

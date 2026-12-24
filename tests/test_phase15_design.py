"""Phase 15: the untouched days, the training windows and the pooled linear combinations."""

from __future__ import annotations

import datetime as dt
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("sklearn")
phase15 = importlib.import_module("run_phase15")
phase8 = importlib.import_module("run_phase8")
phase9 = importlib.import_module("run_phase9")
phase14 = importlib.import_module("run_phase14")


def test_test_days_are_untouched():
    used = set(phase8.DAYS) | set(phase9.BLOCK) | set(phase14.DAYS)
    assert len(phase15.TEST_DAYS) == 8
    assert not set(phase15.TEST_DAYS) & used


def test_every_test_day_has_16_previous_days_in_its_block():
    for d in phase15.TEST_DAYS:
        b = phase15.block_of(d)
        k = b.index(d)
        assert k >= phase15.TRAIN_DAYS
        window = b[k - phase15.TRAIN_DAYS:k]
        assert all((y - x).days == 1 for x, y in zip(window, window[1:]))
        assert window[-1] == d - dt.timedelta(days=1)


def test_combine_matches_pooled_for_a_plain_difference():
    rng = np.random.default_rng(0)
    arr = {("GBM full", c): rng.normal(size=(8, 4)) for c in phase15.CONFIGS}
    v = phase15.combine(arr, {("GBM full", "h4"): 1, ("GBM full", "n2"): -1})
    ref = phase14.pooled(arr["GBM full", "h4"], arr["GBM full", "n2"])
    assert v["mean"] == pytest.approx(ref["mean"]) and v["lo"] == pytest.approx(ref["lo"])
    assert v["se_seed"] == 0


def test_combine_uses_the_same_seed_resample_in_both_arms():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(8, 4))
    boot = rng.normal(size=(50, 8, 4))
    arr = {("CNN", "h4"): base + 1, ("CNN", "n2"): base,
           ("CNN boot", "h4"): boot + 1, ("CNN boot", "n2"): boot}
    v = phase15.combine(arr, {("CNN", "h4"): 1, ("CNN", "n2"): -1})
    assert v["mean"] == pytest.approx(1.0)
    assert v["se_seed"] == pytest.approx(0.0, abs=1e-12)  # a paired resample cancels a common seed effect


def test_combine_leave_one_out_drops_a_day():
    rng = np.random.default_rng(2)
    arr = {("GBM full", "h4"): rng.normal(size=(8, 4)), ("GBM full", "n2"): rng.normal(size=(8, 4))}
    v = phase15.combine(arr, {("GBM full", "h4"): 1, ("GBM full", "n2"): -1}, keep=list(range(7)))
    assert v["n_days"] == 7

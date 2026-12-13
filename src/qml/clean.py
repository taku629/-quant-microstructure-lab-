"""Validation and cleaning of top-of-book quote data.

Design rules
------------
* Every rule is *causal*: deciding whether row ``i`` is kept never uses rows ``> i``.
  (A centred rolling median, for instance, would leak future prices into the
  sample selection.)
* Rows are ordered by ``local_timestamp`` (the time at which the information
  became observable to our capture process), ties broken by capture order ``seq``.
* Every dropped row is counted in a report so the cleaning is auditable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

PRICE_SIZE_COLS = ["ask_amount", "ask_price", "bid_price", "bid_amount"]


@dataclass
class CleaningReport:
    n_input: int = 0
    n_missing: int = 0
    n_nonpositive: int = 0
    n_duplicates: int = 0
    n_local_ts_inversions: int = 0
    n_exchange_ts_inversions: int = 0
    n_crossed_or_locked: int = 0
    n_price_outliers: int = 0
    n_negative_latency: int = 0
    n_output: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def causal_outlier_mask(mid: np.ndarray, window: int = 500, max_dev_bps: float = 200.0) -> np.ndarray:
    """Flag mids deviating more than ``max_dev_bps`` from the median of the
    previous ``window`` *kept-candidate* mids (strictly past observations)."""
    s = pd.Series(mid)
    ref = s.shift(1).rolling(window, min_periods=1).median().to_numpy()
    dev = np.abs(mid / ref - 1.0) * 1e4
    mask = dev > max_dev_bps
    mask[0] = False
    return np.nan_to_num(mask, nan=False).astype(bool)


def validate_and_clean(
    df: pd.DataFrame,
    outlier_window: int = 500,
    outlier_max_dev_bps: float = 200.0,
    drop_locked: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    rep = CleaningReport(n_input=len(df))
    # no defensive copy: every step below returns a new frame (inputs reach ~40M rows)
    out = df if "seq" in df.columns else df.assign(seq=np.arange(len(df)))

    m = out[PRICE_SIZE_COLS + ["timestamp", "local_timestamp"]].isna().any(axis=1)
    rep.n_missing = int(m.sum())
    out = out[~m]

    m = (out[PRICE_SIZE_COLS] <= 0).any(axis=1)
    rep.n_nonpositive = int(m.sum())
    out = out[~m]

    # Exact duplicates (same timestamps and same book state) carry no information.
    key = ["timestamp", "local_timestamp"] + PRICE_SIZE_COLS
    m = out.duplicated(subset=key, keep="first")
    rep.n_duplicates = int(m.sum())
    out = out[~m]

    # Ordering: count inversions in the raw capture order before sorting.
    rep.n_local_ts_inversions = int((np.diff(out["local_timestamp"].to_numpy()) < 0).sum())
    out = out.sort_values(["local_timestamp", "seq"], kind="mergesort")
    rep.n_exchange_ts_inversions = int((np.diff(out["timestamp"].to_numpy()) < 0).sum())
    if rep.n_exchange_ts_inversions:
        rep.notes.append(
            "exchange timestamps are not monotone in arrival order; arrival order is kept "
            "because it is what a live system would observe"
        )

    lat = out["local_timestamp"].to_numpy() - out["timestamp"].to_numpy()
    rep.n_negative_latency = int((lat < 0).sum())  # flagged (clock skew), not dropped

    bad = out["bid_price"] > out["ask_price"]
    if drop_locked:
        bad |= out["bid_price"] == out["ask_price"]
    rep.n_crossed_or_locked = int(bad.sum())
    out = out[~bad]

    mid = 0.5 * (out["bid_price"].to_numpy() + out["ask_price"].to_numpy())
    m = causal_outlier_mask(mid, outlier_window, outlier_max_dev_bps)
    rep.n_price_outliers = int(m.sum())
    out = out[~m]

    out = out.reset_index(drop=True)
    rep.n_output = len(out)
    return out, rep

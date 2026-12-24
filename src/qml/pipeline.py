"""Shared pipeline steps for the Tardis.dev quotes day (used by Phase 1 and Phase 2)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import data, features, labels, splits
from .clean import CleaningReport, validate_and_clean

GRID_MS = 100
GRID_COLS = ["mid", "spread", "spread_bps", "obi", "wmid_dev_bps"]


def build_quote_events(raw: Path) -> tuple[pd.DataFrame, CleaningReport]:
    df = data.load_quotes_csv(raw)
    clean, rep = validate_and_clean(df)
    return features.build_event_features(clean), rep


def build_grid(ev: pd.DataFrame, horizons=labels.HORIZONS_MS, grid_ms: int = GRID_MS,
               fractions=splits.DEFAULT_FRACTIONS):
    """Point-in-time grid with features, forward/backward returns and purged splits.

    Returns (grid, split bounds, data end in µs).
    """
    day_end = int(ev["local_timestamp"].iloc[-1])
    grid_t = labels.make_grid(ev["local_timestamp"].to_numpy(), grid_ms)
    g = labels.sample_on_grid(ev, grid_t, GRID_COLS)
    for w in horizons:
        g[f"ofi_{w}ms"] = features.ofi_over_window(ev, g["t_us"].to_numpy(), w)
    g = pd.concat(
        [g, labels.forward_returns(ev, g["t_us"].to_numpy(), horizons, day_end),
         labels.backward_returns(ev, g["t_us"].to_numpy(), horizons)],
        axis=1,
    )
    bounds = splits.chronological_bounds(int(g["t_us"].iloc[0]), day_end, fractions)
    g["split"] = splits.assign_split(g["t_us"].to_numpy(), bounds, max(horizons) * 1000)
    return g, bounds, day_end

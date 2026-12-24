# Phase 6 plan

Written before implementation (2026-12-14), before any Phase 6 statistic was
computed. Hypotheses are pre-registered here and reported in
[results-phase6.md](results-phase6.md) whether supported or not.

## Why this scope

Phases 3–5 studied the Binance USD-M perpetual on its own. The same assets also
trade on Binance **spot**, in a separate matching engine with its own order flow.
Two questions follow, and they are different questions:

1. **Price discovery** (which market moves first?), measured on the exchange
   clocks, regardless of whether anyone could trade on it.
2. **Predictability for a participant** (does spot order flow, observed with a
   realistic delay, improve forecasts of the perpetual's mid?), measured on the
   observation clock with the Phase 3–4 walk-forward. A third, economic question
   is whether it helps the passive orders of Phases 3–5.

The answer to (1) can be "the perpetual leads" while (2) is still "spot adds
something", or the reverse. Both are reported.

Not in Phase 6: spot order-book data (not in the archive), other exchanges,
funding-rate or basis trading, anything live or paper-traded.

## Data

* **Perpetual:** the Phase 4 panel (nine USD-M perpetuals, first day of each
  month 2023-06-01 … 2024-03-01): `bookTicker`, `trades`, and the Phase 4 grid
  cache (100 ms observation-clock grid with features and labels).
* **Spot (new):** `spot/daily/trades` for the same nine USDT pairs and days from
  data.binance.vision (no key, SHA-256 verified, ≈ 430 MB). Columns: trade id,
  price, qty, quote qty, trade time (ms on these dates), is-buyer-maker. The spot
  `bookTicker` archive does not exist (HTTP 404), so **there are no spot quotes**.
* **Secondary, BTC only:** `BTCFDUSD` spot trades, available from 2023-09-01.
  Binance's zero-fee FDUSD pairs took a large share of BTC spot volume from late
  2023, so BTCUSDT alone may understate spot activity.

## Clocks

* Exchange clocks: perpetual trade `time` and bookTicker `transaction_time`
  (futures engine); spot trade `time` (spot engine). The two engines' clocks are
  **assumed** synchronised. A clock offset of a few ms cannot be detected from
  the archives, so results that depend on single-digit-ms lags are flagged.
* Observation clock (Phases 3–5): perpetual bookTicker `event_time`;
  perpetual trades available at time + δ_pub (daily median, 4–6 ms).
* Spot trades become available at **time + δ_s**. δ_s is unknown: the archive
  has no publish time. Default **δ_s = 10 ms** (twice the perpetual's median
  δ_pub). Sensitivity: δ_s ∈ {0, 5, 10, 20, 50, 100} ms. δ_s = 0 is not
  tradable and is reported only as an information bound.

## A. Lead-lag on exchange clocks

Per symbol-day, on the period where both venues trade:

* 10 ms bins on each venue's exchange clock; last trade price in each bin
  (previous-tick); log return per bin in bps. Trade prices are used for **both**
  venues, so that neither side benefits from quote updates the other lacks.
* C(ℓ) = corr(r_perp(k), r_spot(k + ℓ)) for ℓ = −100 … 100 bins (±1 s);
  ℓ > 0 means a perpetual move precedes the spot move.
* **Lead-lag ratio** LLR = Σ_{ℓ=1..100} C(ℓ)² / Σ_{ℓ=1..100} C(−ℓ)²
  (Huth & Abergel 2014 style). LLR > 1: the perpetual leads.
  Robustness: lags 2 … 100 bins only (drops ±10 ms, where a clock offset would
  matter most).
* Descriptive: C(0), the lag of the largest |C(ℓ)|, the same cross-correlation
  for signed trade volume (quote currency) per bin, and each venue's share of
  quote volume and of trades.

## B. Predictability of the perpetual (observation clock)

Spot features at grid time t use only spot trades with time + δ_s ≤ t
(window (t − w, t], w = the label horizon h, plus 5 s context):

* `s_tfi_w`: spot signed volume (base asset); `s_ntfi_w`: signed / total volume;
  `s_tfi_5000ms`;
* `s_ret_w`: log return of the last spot trade price over (t − w, t], bps;
* `basis_dev`: 10⁴·log(last spot price / perpetual mid) at t, minus its mean
  over the grid points in (t − 60 s, t] (causal).

Walk-forward exactly as Phase 4 (train on the two previous panel days, stride 5,
validation = last 20% of the second day with a purge of the longest horizon,
refit on both days, test on the next day with non-overlapping labels; 8 test
days per symbol; ridge with α chosen on validation). Models: Phase 4's
**full** set, and **full + spot**. Horizons 100 ms, 500 ms, 1 s, 5 s.
Gain = OOS R²(full + spot) − OOS R²(full), paired within test day, mean ± 1.96
s.e. across the 8 test days.

**Check before analysis:** the `full` model must reproduce Phase 4's
`walkforward_r2.csv` exactly (same data, same code path).

Descriptive, to keep explanation and prediction apart (Phase 1 rule): per
symbol-day, correlation of `s_ntfi_w` with the perpetual's mid return over
the **same** window (t − w, t] (contemporaneous) and over (t, t + w]
(predictive), w ∈ {100 ms, 1 s}, non-overlapping samples. The same is shown
for the perpetual's own `ntfi_w`.

## C. Spot flow and passive perpetual orders

The Phase 4 simulated random orders (every 1 s, both sides, L = 5 ms, rest 1 s,
both queue models; decision time stored in the Phase 4 cache) are split by the
sign of the spot signed volume over the second before the decision (δ_s = 10 ms):

* **with**: side · sign(s_tfi_1000ms) > 0 (a bid while spot buyers dominate);
* **against**: side · sign(s_tfi_1000ms) < 0;
* **none**: no spot trade in the window (excluded from the comparison).

Per symbol-day: fill rate and mean 1 s markout of fills in each group; paired
difference against − with.

## Hypotheses (pre-registered)

* **H26 (spot adds information).** At the 100 ms horizon with δ_s = 10 ms,
  full + spot has a higher walk-forward OOS R² than full on **every** symbol
  (paired gain, 95% CI above 0).
* **H27 (it is absorbed fast).** The 100 ms gain at δ_s = 100 ms is lower than
  at δ_s = 0 (paired within test day, CI below 0) on at least 7 of the 9
  symbols.
* **H28 (the perpetual leads).** Mean log LLR across days is above 0 (95% CI
  above 0) on **every** symbol (primary lag range ±10 ms … ±1 s).
* **H29 (spot flow as a maker filter).** Random passive orders placed
  **against** the previous second's spot flow have a lower mean 1 s markout
  than orders placed **with** it (paired, CI below 0) on every symbol, under
  both queue models.

Secondary (descriptive, BTC only): H26 at δ_s = 10 ms with spot flow features
from BTCUSDT and BTCFDUSD pooled (BTCFDUSD missing before 2023-09 is treated as
no trades). Price features stay on BTCUSDT.

## Caveats known in advance

* The two engines' clocks may differ by an unknown offset. Lead-lag at ±10 ms
  and δ_s ≤ 10 ms results are the most exposed; the robustness range and the δ_s
  sensitivity are there for this.
* Spot is seen only through trades. Spot quote changes without trades are
  invisible, which biases toward "the perpetual leads" in A. That is why A uses
  perpetual trades rather than its quotes.
* Nine symbols and ten days per symbol; dependence within days; uncertainty
  across days as before. Eight test days in B.
* No claim about profits: B reports R², C reports markouts before fees.

## Work items and GitHub issue candidates (Phase 6)

| # | Work item | Labels |
|---|---|---|
| P6-1 | Spot trades: download, validation, tick inference, per-day cache; BTCFDUSD for BTC | `data`, `phase-6` |
| P6-2 | `qml.leadlag`: binned previous-tick returns, cross-correlation, lead-lag ratio, with unit tests | `eval` |
| P6-3 | Spot features with an availability delay (`s_tfi`, `s_ntfi`, `s_ret`, `basis_dev`), with no-look-ahead tests | `features` |
| P6-4 | Walk-forward full vs full + spot across δ_s; reproduce Phase 4 | `eval` |
| P6-5 | Passive orders split by spot flow (Phase 4 simulation cache) | `sim`, `eval` |
| P6-6 | Results write-up and figures | `docs` |

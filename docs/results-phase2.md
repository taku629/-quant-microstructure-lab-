# Phase 2 results

Produced by `python scripts/run_phase2.py` (≈ 100 s). Plan and pre-registered
hypotheses: [phase2-plan.md](phase2-plan.md). All tables are in
[`reports/phase2/`](../reports/phase2/); inputs and their SHA-256 are in
`reports/phase2/run_metadata.json`:

| input | SHA-256 |
|---|---|
| Tardis.dev binance quotes BTCUSDT 2025-11-01 | `72d192f5…76b2e8` |
| data.binance.vision spot trades BTCUSDT 2025-11-01 | `bc255b30…969833` |
| data.binance.vision USD-M futures bookTicker BTCUSDT 2023-11-01 | `b941f13c…698a13` |

> **Scope warning.** Sections B–F use **one day** of one instrument with in-day
> splits; section G uses **one other day** of a **different instrument** (USD-M
> perpetual futures, 2023). Confidence intervals account for serial dependence
> within the test period (moving-block bootstrap, 60 s blocks, 1,000 draws,
> fixed seed). They cannot account for regime variation across days.

## B. Trades vs conflated quotes (H5)

1,994,214 spot trades: no missing values, duplicate or missing trade ids, or time
inversions. Aggressor flags agree with the price side 99.98% of the time when a
trade prints at the touch.

| trade price vs BBO in force on the exchange clock | all trades | first fill of each taker group* |
|---|---|---|
| below bid | 25.4% | 4.6% |
| at bid | 23.8% | 36.8% |
| inside | 0.06% | 0.05% |
| at ask | 24.0% | 49.7% |
| above ask | 26.7% | 8.8% |

\* trades with the same microsecond timestamp and aggressor side, used as a
proxy for one taker order (377,514 groups).

* Many prints outside the BBO come from orders sweeping several levels, which
  would print outside even with a perfect quote feed. Even so, **13.4% of first
  fills** print outside the conflated BBO, by a median of 301 ticks (3.01 USDT).
* Shifting the quote clock by −100…+100 ms never brings the all-trades share
  below 51.7% (minimum at −20 ms), so this is not a timestamp offset.

**H5 supported.** The ~100 ms `quotes` feed misses many book changes that trades reveal.

## C. Trade-flow imbalance (H6)

TFI = signed taker volume (base asset) over (t−h, t] on the **availability
clock** (exchange trade time + δ, δ = 5 ms). Test period, non-overlapping
samples, 95% CI in brackets.

| feature | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| OBI | 0.095 [0.087, 0.103] | 0.164 [0.150, 0.178] | 0.197 [0.175, 0.219] | 0.280 [0.234, 0.325] |
| OFI | 0.160 [0.135, 0.187] | 0.181 [0.154, 0.208] | 0.177 [0.146, 0.210] | 0.212 [0.154, 0.269] |
| TFI | 0.430 [0.352, 0.529] | 0.245 [0.181, 0.321] | 0.201 [0.157, 0.262] | 0.131 [0.085, 0.179] |
| TFI, δ = 50 ms | 0.264 [0.210, 0.341] | 0.150 [0.103, 0.215] | 0.130 [0.092, 0.173] | 0.128 [0.084, 0.176] |
| TFI, trades **after** the observed quote's exchange time | 0.465 [0.403, 0.538] | 0.292 [0.212, 0.415] | 0.226 [0.158, 0.333] | 0.132 [0.074, 0.183] |
| TFI, trades **already reflected** in the observed quote | 0.121 [0.088, 0.215] | 0.142 [0.099, 0.203] | 0.130 [0.103, 0.160] | 0.124 [0.081, 0.171] |

(Pearson correlation with the forward mid return; full table with
contemporaneous correlations and hit rates in `correlations_with_ci.csv`.)

**The 100 ms TFI result is mostly catch-up, not alpha.** Short-horizon TFI
predictability comes from trades executed *after* the exchange timestamp of the
quote snapshot held at t. Those trades have already moved the real book; the
conflated quote shows that move ~100 ms later. Under the δ assumption the
trades were observable at t, so this is not look-ahead. But the "predicted" move
is the stale quote updating, and nobody could have traded at the stale price.
Consistent with this:

* the correlation falls from 0.43 to 0.26 when δ goes from 5 ms to 50 ms;
* at 100 ms the contemporaneous correlation (0.09) is *lower* than the predictive one.

## D. Ridge models (H6)

Fitted on train, α chosen on validation from {0, 1e-4 … 1}, test evaluated once.
OOS R² against a zero forecast, 95% CI:

| model | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| OBI | 0.009 [0.007, 0.010] | 0.026 [0.021, 0.031] | 0.037 [0.028, 0.047] | 0.074 [0.045, 0.103] |
| OBI+OFI | 0.029 [0.023, 0.037] | 0.046 [0.038, 0.055] | 0.053 [0.041, 0.065] | 0.084 [0.054, 0.114] |
| OBI+OFI+TFI (incl. catch-up) | 0.147 [0.120, 0.178] | 0.078 [0.062, 0.093] | 0.068 [0.054, 0.083] | 0.086 [0.055, 0.116] |
| OBI+OFI+stale TFI | 0.040 [0.028, 0.053] | 0.051 [0.042, 0.060] | 0.056 [0.044, 0.068] | 0.084 [0.054, 0.114] |
| Δ from stale TFI vs OBI+OFI | 0.011 [−0.002, 0.023] | 0.005 [0.001, 0.010] | 0.003 [0.001, 0.005] | 0.000 [−0.002, 0.002] |

**H6: supported once catch-up is removed.** Trade flow that the quote already
reflects adds at most ~0.01 to OOS R², and nothing distinguishable from zero at
5 s. Including catch-up trades raises 100 ms R² five-fold, but see section C.

## E. Stoikov micro-price (H7)

Estimated on train, 100 ms samples, 10 imbalance bins, 1-tick spread only
(99.99% of test samples), symmetrised, 6 iterations.

**Data problem.** Only 1,060 of 7,857 train mid changes (13.5%) are within
the paper's admissible jumps of ±0.5 / ±1 tick. On 100 ms conflated data the
median non-zero mid change between consecutive 100 ms samples over the day is
223 ticks. The estimator converges
(last iteration changes g by 0.008 ticks), but it describes only the rare
small-jump transitions.

Test MSE ratios vs the mid (< 1 = better), 95% CI:

| forecast | next mid change | mid at t+1 s | mid at t+5 s |
|---|---|---|---|
| weighted mid | 0.9998 [0.9997, 0.9999] | 0.9994 [0.9993, 0.9995] | 0.9997 [0.9996, 0.9998] |
| micro-price, paper (|ΔM| ≤ 1 tick) | 0.9996 [0.9995, 0.9998] | 0.9990 [0.9989, 0.9992] | 0.9995 [0.9993, 0.9996] |
| micro-price, all jumps (our extension) | 1.42 [1.26, 1.60] | 9.13 [7.21, 11.63] | 1.76 [1.55, 2.08] |
| one-step G1, all jumps (expected next jump) | 0.945 [0.909, 0.978] | 1.35 [1.25, 1.50] | 0.928 [0.902, 0.955] |

* **H7, as stated: supported statistically, negligible in size.** The paper's
  micro-price beats the mid and the weighted mid with CIs excluding 1, but by
  0.01–0.1% of MSE: its adjustment is at most 0.81 ticks (≈ 0.0007 bps),
  while mid moves are hundreds of ticks.
* **Our all-jumps extension fails.** The series Σ Bⁿ G1 has not converged after
  6 terms (last term 93 ticks), and forecasts are much worse than the mid.
  With persistent imbalance after large jumps, B mixes slowly, so the infinite
  horizon limit is not a useful forecast here. We report it as a negative result.
* The one-step term G1 (expected size of the next mid change) does improve on
  the mid for the next-change and 5 s targets (5–7% lower MSE). It is worse at
  1 s, where the jump it predicts often has not happened yet.

## F. Costs (H8)

Ridge predictions (train fit), thresholds at train quantiles of |prediction|,
entry 5 ms after the decision at the quoted touch, exit at the touch after h.
Test period, non-overlapping. **Not a backtest** (no queue, impact, or partial
fills; quotes are the conflated feed, so executable prices are themselves stale).

| model | h | threshold | trades | mean mid P&L (bps) | mean exec. P&L (bps) | net, 10 bps/side |
|---|---|---|---|---|---|---|
| OBI+OFI | 1 s | p90 | 1,117 | 0.158 | 0.157 | −19.84 |
| OBI+OFI | 1 s | p99 | 75 | 0.210 | 0.209 | −19.79 |
| OBI+OFI | 5 s | p90 | 165 | 0.418 | 0.417 | −19.58 |
| OBI+OFI | 5 s | p99 | 11 | 0.846 | 0.845 | −19.16 |
| OBI+OFI+TFI | 1 s | p99.9 | 8 | 1.117 | 1.116 | −18.88 |

(Full table: `cost_breakeven.csv`.)

* The spread is ~0.0009 bps, so crossing it costs almost nothing. **Fees
  dominate.** At a taker fee of 10 bps per side (Binance's standard spot
  rate as published at the time of writing; verify before relying on it),
  round-trip cost is 20 bps, against gross edges of 0.16–0.85 bps.
* **H8: supported**, with one exception to "below 1 bp". The OBI+OFI+TFI model at
  the p99.9 threshold shows 1.1 bps from only 8 trades, and its TFI input includes
  the catch-up effect. The p99/p99.9 rows rest on 1–89 trades and are anecdotal.

## G. Tick-by-tick vs conflated top of book (H9)

USD-M futures bookTicker, 2023-11-01: 11,711,463 updates after removing 13,068
exact duplicates. Median inter-arrival 1 ms; 46% of updates share a millisecond
with the previous one. Spread is 1 tick (0.1 USDT) 95.5% of the time;
`event_time − transaction_time` p50 6 ms, p99 12 ms. Conflating to 100 ms keeps
753,288 snapshots and 78,005 of 382,352 mid changes (80% of mid changes are
not visible at 100 ms).

Decisions every 10 ms on the exchange event clock; labels always from the
**tick-by-tick** mid over (t+d, t+d+h]; whole day; nothing fitted.

| feed | feature | h | d = 0 | 10 ms | 50 ms | 100 ms | 250 ms |
|---|---|---|---|---|---|---|---|
| tick-by-tick | OBI | 100 ms | 0.879 | 0.870 | 0.839 | 0.808 | 0.741 |
| conflated 100 ms | OBI | 100 ms | 0.870 | 0.862 | 0.832 | 0.803 | 0.737 |
| tick-by-tick | OFI | 100 ms | 0.797 | 0.784 | 0.745 | 0.710 | 0.642 |
| conflated 100 ms | OFI | 100 ms | 0.778 | 0.767 | 0.733 | 0.700 | 0.636 |
| tick-by-tick | OBI | 1 s | 0.779 | 0.776 | 0.762 | 0.751 | 0.724 |
| conflated 100 ms | OBI | 1 s | 0.776 | 0.773 | 0.759 | 0.748 | 0.722 |

(Sign hit rate among non-zero signals and returns; ~78k samples for h = 100 ms,
~29k for h = 1 s; full table in `conflation_latency.csv`.)

* **H9, first part: supported.** On tick data, OBI's 100 ms hit rate drops by
  0.8 points within 10 ms and 4.0 points within 50 ms of reaction delay.
* **H9, second part: not supported.** The conflated feed shows almost the same
  decay curve, only ~1 point lower. Conflation costs little signal at these
  horizons. In this study the conflated snapshot is assumed available at its
  boundary with zero delay, which favours the conflated feed.
* **Lesson for Phase 1.** Phase 1's flat latency curve for d ≤ 10 ms came from
  measuring the *label* on the conflated feed: the label cannot change until
  the next snapshot. To measure latency sensitivity, labels must come from a
  non-conflated source.
* At h = 1 s, OFI from the conflated feed correlates better with future returns
  than tick OFI (0.126 vs 0.106 at d = 0), plausibly because conflation filters
  quote flicker. Not investigated further.

## Summary of hypotheses

| hypothesis | verdict |
|---|---|
| H5 trades print outside the conflated BBO | supported |
| H6 trade flow adds little beyond OBI+OFI | supported once catch-up is excluded; full TFI adds a lot at ≤ 500 ms, but that is the stale quote catching up |
| H7 micro-price beats mid and weighted mid | supported statistically (paper variant), economically negligible; all-jumps extension fails |
| H8 not profitable after taker fees; gross < 1 bp | supported (one 8-trade exception at 1.1 bps) |
| H9 early latency decay visible on tick data, invisible when conflated | first part supported, second part not supported |

## Caveats and open items

* One day per dataset; no cross-day validation. Multi-day panel blocked by the
  Tardis.dev anonymous quota (`retryAfterSeconds` ≈ 12.5 days from 2026-12-13).
* δ = 5 ms trade availability is an assumption; only δ = 50 ms was tested as an
  alternative.
* Taker groups (same µs and side) approximate taker orders; Binance spot
  trades do not carry an order id.
* Section G uses futures, not spot, and a 2023 date; conclusions about the spot
  feed are by analogy.
* Fee level should be checked against Binance's current schedule. Maker
  strategies (fees can be lower, and spread is earned) are out of scope until a
  queue-aware simulator exists (Phase 3).
* Binance public-data terms of use have not been reviewed in detail; raw data is
  not redistributed (same policy as Tardis.dev).

# Phase 4 plan

Written before implementation (2026-12-13), before any Phase 4 statistic was
computed. Hypotheses are pre-registered here and reported in
[results-phase4.md](results-phase4.md) whether supported or not.

## Why this scope

Phase 3 found, for BTCUSDT only, that passive fills lose 0.6–0.7 bps within 1 s,
while the half spread a maker earns is only ≈ 0.01–0.02 bps. BTCUSDT is an
extreme **small-tick** contract: the tick (0.1 USDT) is ≈ 0.02–0.04 bps of the
price. Theory and earlier equity studies (e.g. Gould & Bonart 2016, queue
imbalance in large- vs small-tick stocks) suggest that queues, imbalance and
maker economics all depend on the **relative tick size**. Phase 3 cannot say
whether its conclusions are specific to one small-tick contract.

Phase 4 therefore takes a **cross-section of nine USD-M perpetuals** whose
relative tick sizes span two orders of magnitude, on the same ten days and with
the same pipeline. It also closes two Phase 3 open items:

* **#33**: separate order-book imbalance from queue length in the H15 result
  with a regression instead of terciles.
* **#35**: are the trade-id gaps in the `trades` archive real? Binance also
  publishes `aggTrades`, which carry trade-id ranges; if those ranges cover the
  missing ids, the gaps are an artefact of the `trades` archive.

Not in Phase 4: inventory-aware market making, depth beyond L1, deep models,
gradient-boosted trees (Phase 3 already compared them), spot–perpetual lead-lag,
and anything live or paper-traded.

## Data

| dataset | symbols | days |
|---|---|---|
| USD-M futures `bookTicker`, `trades`, `aggTrades` (data.binance.vision, SHA-256 verified) | BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT, DOGEUSDT, ADAUSDT, LTCUSDT, LINKUSDT | first day of each month, 2023-06-01 … 2024-03-01 (10 days, as in Phase 3) |

**Selection rule.** Large, long-listed USD-M perpetuals for which all 30 files
(3 types × 10 days) exist, chosen to span relative tick size from ≈ 0.02 bps
(BTCUSDT) to ≈ 3 bps (ADAUSDT). The only data inspected before choosing was the
file listing and sizes, plus prices and ids from the first rows of two aggTrades
files (BTCUSDT, ADAUSDT, 2023-11-01), to confirm the file format and the
range of relative tick sizes. Total download ≈ 7.4 GB.

## Definitions

* **Tick size**, inferred per symbol-day: the largest c ∈ {1, 2, 5} × 10^k such
  that ≥ 99.9% of bid and ask prices are multiples of c. Quotes off that grid are
  dropped and counted, as in Phase 3. The exchange API that publishes tick sizes
  is not used (no network access to it, and the archive has no metadata).
* **Relative tick size** = tick / mean mid of the day, in bps. Symbol level: the
  mean over its 10 days.
* **Queue-to-trade ratio** = median displayed size at the touch / median trade
  size (both in base units), per symbol-day. The touch size is sampled at each
  simulated order's arrival (every second, both sides); the trade size is that of
  an individual trade in the `trades` file.
* Clocks, features, labels, grid and the passive-order simulator are exactly as
  in Phase 3 ([phase3-plan.md](phase3-plan.md)): observation clock = `event_time`,
  trades available at `time + δ_pub`, decisions every 1 s per side, rest 1 s,
  L = 5 ms, pessimistic and proportional queue models, markouts on the exchange
  clock at τ ∈ {0, 100 ms, 1 s, 5 s, 30 s}.

## Statistics

Per symbol-day: OBI predictive correlation at h ∈ {100, 500, 1000, 5000} ms
(non-overlapping samples); fill rate; markouts; half spread; queue-to-trade ratio.

Per symbol: walk-forward OOS R² of ridge OBI+OFI and ridge "full" (Phase 3
feature set), with the Phase 3 protocol (8 test days; train on the two previous
days, tune α on the last 20% of the previous day, purged).

**Cross-sectional tests.**
* Primary: Spearman rank correlation, across the 9 symbols, between the symbol's
  mean relative tick size and the symbol's mean statistic. One-sided p-value from
  the exact permutation distribution (all 9! orderings). Significance level 0.05.
* Secondary: the same Spearman correlation computed across symbols on each day,
  then mean ± 1.96 s.e. across the 10 days.
* The cross-section cannot separate relative tick size from things that move
  with it (price level, liquidity, trader population). Results are associations.

## Hypotheses (pre-registered)

* **H17 (imbalance and tick size).** OBI predicts better for larger-tick
  symbols: Spearman(relative tick, mean OBI predictive correlation) > 0 at
  h = 100 ms and at h = 1 s, and Spearman(relative tick, walk-forward OOS R² of
  ridge OBI+OFI) > 0 at h = 100 ms (primary test, p < 0.05 each).
  *Caveat noted beforehand:* in Phase 3, BTCUSDT's relative tick fell in 2024
  (price rose) while predictability rose, so the time-series evidence points the
  other way.
* **H18 (maker economics and tick size).** Mean passive markout at τ = 1 s
  increases with relative tick size (Spearman > 0, p < 0.05, under both queue
  models), and it is **positive** (lower end of the across-day 95% CI > 0) for
  every symbol whose mean relative tick is ≥ 2 bps, under the proportional model.
* **H19 (queues and tick size).** The queue-to-trade ratio increases and the
  fill rate of placed orders decreases with relative tick size (Spearman > 0
  and < 0 respectively, p < 0.05, pessimistic model for the fill rate).
* **H20 (imbalance vs queue length, open item #33).** For each symbol-day,
  regress the 1 s markout of fills (L = 5 ms) on side·OBI, log(Q₀ / median trade
  size), a side dummy and a constant (OLS). For BTCUSDT, the mean side·OBI
  coefficient across the 10 days is **not negative** (its 95% CI includes 0 or
  lies above 0), and the mean log-queue coefficient is negative (CI below 0).
  Both models. Reported for all symbols. These regressions describe the fills;
  they are not used to make any decision, so they are fitted in-sample per day.
* **H21 (trade-id gaps, open item #35).** At least 99% of the trade ids missing
  from the `trades` archive lie inside an `aggTrades` [first_trade_id,
  last_trade_id] range (the gaps are an artefact of the `trades` archive), and
  re-running the BTCUSDT simulation with `aggTrades` as the trade source changes
  the mean 1 s markout by less than 0.05 bps under both queue models.

## Work items and GitHub issue candidates (Phase 4)

| # | Work item | Labels |
|---|---|---|
| P4-1 | Tick-size inference with unit tests; panel builder generalised to any symbol | `data`, `phase-4` |
| P4-2 | `aggTrades` loader; coverage of `trades` id gaps; aggTrades as an alternative simulator input | `data` |
| P4-3 | Cross-section runner: 9 symbols × 10 days, per-symbol cache, low memory | `pipeline` |
| P4-4 | Cross-sectional statistics: relative tick vs predictability, fills, markouts; exact permutation Spearman | `eval` |
| P4-5 | Markout regression on side·OBI and log queue (per symbol-day) | `research` |
| P4-6 | Results write-up, figures | `docs` |

Phase 3 outputs must still reproduce byte-identically after the refactor
(BTCUSDT keeps the fixed tick 0.1 there).

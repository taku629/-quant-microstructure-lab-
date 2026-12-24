# Phase 2 plan

Written before implementation (2026-12-13). Results go to
[results-phase2.md](results-phase2.md); hypotheses below are stated before
looking at any Phase 2 output and are reported whether supported or not.

## Constraint discovered at the start of Phase 2

The anonymous Tardis.dev quota is exhausted for this project's network:
every request returns HTTP 429 with
`{"code": 277, "message": "This account has reached its data transfer limit.", "retryAfterSeconds": 1083409}`
(≈ 12.5 days, i.e. around 2026-12-25). The multi-day Tardis panel planned for
Phase 2 is therefore **blocked** and moved to the end of the issue list.

A second free, key-less source was added: **Binance's public data archive**
(`https://data.binance.vision`), which publishes daily files with SHA-256
`.CHECKSUM` companions. It has, among others:

| dataset | path | relevant property |
|---|---|---|
| spot trades | `data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-YYYY-MM-DD.zip` | every trade, µs exchange time, aggressor flag; **same day as our Tardis quotes is available** |
| USD-M futures bookTicker | `data/futures/um/daily/bookTicker/BTCUSDT/BTCUSDT-bookTicker-YYYY-MM-DD.zip` | tick-by-tick best bid/ask (not conflated); available for older dates only (2023-11-01 and 2024-03-01 found; 2025-11-01 returns 404) |

## Scope (what Phase 2 adds)

| # | Work item | Question |
|---|---|---|
| P2-1 | Binance archive downloader with checksum verification; schema + licence notes | — |
| P2-2 | Spot trades 2025-11-01: validation; alignment with the Tardis quotes on the exchange clock | How much does the ~100 ms conflated quote feed hide? |
| P2-3 | Trade-flow features (signed volume / trade-flow imbalance TFI, trade count) on the capture clock with an explicit availability delay | Does trade flow add predictive information beyond OBI and OFI? |
| P2-4 | Stoikov (2018) micro-price, estimated on train, evaluated on test | Does it forecast future mids better than the mid and the weighted mid? |
| P2-5 | Multivariate ridge model, regularisation chosen on validation, test used once | Combined OOS R² |
| P2-6 | Block-bootstrap confidence intervals (resolves Phase 1 open item 14) | Are the Phase 1/2 statistics distinguishable from zero? |
| P2-7 | Transaction-cost / break-even analysis with an illustrative taker rule | Is the predictability economically meaningful? |
| P2-8 | Tick-by-tick vs conflated top of book (futures bookTicker 2023-11-01) | How much signal and latency information does 100 ms conflation destroy? |

Not in Phase 2 (Phase 3): queue-position-aware simulation, non-linear / deep
models, cross-venue analysis, any form of live or paper trading.

## Hypotheses (pre-registered)

* **H5.** Some trades on 2025-11-01 print outside the conflated BBO prevailing on
  the exchange clock, i.e. the 100 ms quotes miss intra-snapshot book changes.
* **H6.** Trailing trade-flow imbalance has positive predictive correlation with
  forward mid returns, but adds little OOS R² once OBI and OFI are included.
* **H7.** The Stoikov micro-price has lower out-of-sample MSE for the mid at the
  next mid change than both the mid and the weighted mid.
* **H8.** No rule based on these signals is profitable after taker fees and the
  spread; gross (pre-fee) edges are below 1 bp per trade.
* **H9.** On tick-by-tick data the OBI predictive hit rate decays measurably
  within the first 10–50 ms of reaction delay; on the same data conflated to
  100 ms, that early decay is invisible.

## Leakage and clock rules added in Phase 2

* **Trades have no capture timestamp.** A trade with exchange time `τ` is treated
  as observable at `τ + δ`, with `δ` defaulting to 5 ms: about twice the p99
  capture delay of the quote feed on the same day (2.31 ms) and close to its
  p99.9 (5.51 ms). Trades reach Tardis on a different stream, so this is an
  assumption, not a measurement; a sensitivity run with δ = 50 ms is reported.
* **Futures bookTicker has no capture timestamp.** Decisions are on the exchange
  `event_time` clock plus an explicit reaction delay `d`, which is the swept
  variable in P2-8.
* All fitted quantities (micro-price transition matrices, ridge coefficients,
  standardisation means/SDs, cost-rule thresholds) are estimated on **train**
  only; hyper-parameters (ridge α, threshold) on **validation** only; **test** is
  evaluated once.
* Bootstrap: moving-block bootstrap on the non-overlapping evaluation samples,
  fixed seed, block length reported.

## GitHub issue candidates (Phase 2)

1. **data: Binance public archive downloader with SHA-256 verification** — `data`, `phase-2`
2. **data: document data.binance.vision schemas and terms** — `data`, `legal`
3. **data: trades↔quotes alignment report (conflation diagnostic)** — `data`, `question`
4. **features: trade-flow imbalance on the capture clock with availability delay** — `features`, `leakage`
5. **model: Stoikov micro-price estimator** — `model`
6. **model: ridge baseline with validation-only tuning** — `model`, `leakage`
7. **eval: moving-block bootstrap CIs** — `eval` (closes Phase 1 item 14)
8. **eval: cost model and break-even analysis** — `eval`, `costs`
9. **research: tick-by-tick vs 100 ms conflated top of book** — `research`, `latency`
10. **data: multi-day Tardis panel (first-of-month days)** — `data`, **blocked** until the Tardis quota resets

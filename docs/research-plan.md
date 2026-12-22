# Research plan

## 1. Questions

Using free, publicly downloadable tick data (Tardis.dev, first day of each month),
we study the top of the limit order book (LOB) of a very liquid crypto spot market
(Binance BTCUSDT):

* **Q1 – Price formation (contemporaneous).** How much of the mid-price change over
  an interval is explained by order flow imbalance (OFI) measured over the *same*
  interval? (Replication target: Cont, Kukanov & Stoikov 2014.)
* **Q2 – Short-horizon predictability.** Do quantities observable at time *t*
  (queue imbalance, weighted mid, trailing OFI) predict the mid-price change over
  (t, t+h] for h ∈ {100 ms, 500 ms, 1 s, 5 s} *out of sample*?
* **Q3 – Latency.** How fast does any predictability decay when the reaction is
  delayed by *d* milliseconds, and how does the data's own timestamping (exchange
  vs capture clocks, conflation) bound what can be measured?
* **Q4 – Costs (Phase 2+).** Is any predictability economically meaningful once
  spread, fees and latency are accounted for?

Hypotheses (stated before looking at results; to be reported whether supported or not):

* H1: Same-interval OFI explains a large share of mid changes, increasing with h.
* H2: Level-1 queue imbalance has positive out-of-sample predictive correlation
  with the next mid move (Gould & Bonart 2016; Cartea, Donnelly & Jaimungal 2018).
* H3: Predictive correlations are much smaller than contemporaneous ones.
* H4: Predictive magnitudes are far below round-trip taker costs.

## 2. Prior work (selected)

| Topic | Reference | Relevance |
|---|---|---|
| OFI and price impact | Cont, Kukanov & Stoikov (2014), *J. Financial Econometrics* 12(1) | OFI definition used here; linear contemporaneous impact |
| Multi-level OFI | Xu, Gould & Howison (2018), arXiv:1907.06230 | Phase 2 extension (needs depth data) |
| Cross-impact of OFI | Cont, Cucuringu & Zhang (2023), *Quantitative Finance* 23(1) | Contemporaneous vs forward-looking OFI, cross-asset |
| Queue imbalance | Gould & Bonart (2016), *Market Microstructure and Liquidity* 2(2) | Imbalance as one-tick-ahead predictor |
| Order-book signals | Cartea, Donnelly & Jaimungal (2018), *Applied Math. Finance* 25(1) | Volume imbalance in trading strategies |
| Micro-price | Stoikov (2018), *Quantitative Finance* 18(12) | Proper micro-price; we only implement the weighted mid in Phase 1 |
| Deep LOB models | Zhang, Zohren & Roberts (2019), *IEEE TSP* (DeepLOB); Kolm, Turiel & Westray (2023), *Mathematical Finance* | Phase 3+ benchmarks |
| Universal features | Sirignano & Cont (2019), *Quantitative Finance* 19(9) | Cross-asset model universality |
| Benchmark data | Ntakaris et al. (2018), *J. Forecasting* (FI-2010) | Known leakage/overlap pitfalls in LOB benchmarks |
| Textbooks | Hasbrouck (2007) *Empirical Market Microstructure*; Bouchaud, Bonart, Donier & Gould (2018) *Trades, Quotes and Prices*; Cartea, Jaimungal & Penalva (2015) *Algorithmic and High-Frequency Trading* | Background, notation |
| Leakage / CV | López de Prado (2018) *Advances in Financial Machine Learning* (purging, embargo) | Split design |
| OOS R² | Campbell & Thompson (2008), *Review of Financial Studies* 21(4) | Zero-forecast benchmark |

Existing open-source tools surveyed (none of their code is vendored here):

* `tardis-dev` Python client / `tardis-machine` – data access (we use plain HTTPS instead to avoid a dependency).
* `hftbacktest` (nkaz001) – queue-position- and latency-aware backtester; candidate for Phase 3.
* ABIDES (J.P. Morgan AI Research) – agent-based market simulator.
* LOBSTER – academic NASDAQ LOB data (not free; not used).

The reference list was compiled from the author's knowledge; bibliographic details
should be verified before citing (tracked as an open item).

## 3. Data

See [data-source.md](data-source.md). Phase 1 uses **one day**: Binance spot
BTCUSDT `quotes`, 2025-11-01 (UTC). One day is enough to build and validate the
pipeline; it is **not** enough for general conclusions.

## 4. Methodology and leakage controls

* **Clocks.** `timestamp` (exchange) and `local_timestamp` (capture) are kept
  separately. All decisions, features and labels use the **capture clock**,
  because a live system can only act on information once it has arrived. The
  difference is analysed as latency.
* **Ordering.** Events are sorted by `local_timestamp`, ties broken by capture
  order; inversions in either clock are counted.
* **Causal cleaning.** Outlier filters use only past observations.
* **Point-in-time sampling.** Features are sampled on a 100 ms grid as-of the
  last event with `local_timestamp <= t`; the quote's age is recorded.
* **Labels.** `ret_h(t) = log(mid(asof(t+h)) / mid(asof(t)))` in bps; NaN if t+h
  is past the end of the data (no padding across the day boundary).
* **Overlap.** Labels on a 100 ms grid overlap for h > 100 ms. All reported
  statistics use a non-overlapping sub-sample (stride ≥ h).
* **Splits.** Chronological 60/20/20 (train/val/test) within the day; a sample is
  kept only if its whole label window lies inside its split (purge = max h = 5 s).
  Any coefficient (univariate OLS) is fit on train only and evaluated on val/test.
* **Contemporaneous vs predictive.** Reported side by side:
  contemporaneous = feature over (t−h, t] vs return over (t−h, t];
  predictive = feature at t vs return over (t, t+h].
* **Reproducibility.** Raw file SHA-256, library versions and split boundaries
  are written to `reports/phase1/run_metadata.json`. No randomness is used.

## 5. Phases

* **Phase 1 (done).** Data pipeline, features, labels, descriptive and
  univariate predictive statistics on one day.
* **Phase 2 (done, see [phase2-plan.md](phase2-plan.md), [results-phase2.md](results-phase2.md)).**
  Trades (Binance archive), trade-flow imbalance, Stoikov micro-price, ridge
  models, block-bootstrap inference, cost/break-even analysis, tick-by-tick vs
  conflated feed. The multi-day Tardis panel was blocked by the anonymous quota
  and is carried over, together with multi-level OFI from depth data.
* **Phase 3 (done, see [phase3-plan.md](phase3-plan.md), [results-phase3.md](results-phase3.md)).**
  Ten-day tick-by-tick futures panel (data.binance.vision), walk-forward ridge
  vs gradient-boosted trees across days, queue-position-aware passive-order
  simulator, markouts and break-even maker fees, latency. The Tardis.dev panel
  is still blocked by the anonymous quota.
* **Phase 4 (done, see [phase4-plan.md](phase4-plan.md), [results-phase4.md](results-phase4.md)).**
  Cross-section of nine USD-M perpetuals by relative tick size, imbalance vs
  queue length in fill quality, trade-id gaps across the trades and aggTrades
  archives.
* **Phase 5 (done, see [phase5-plan.md](phase5-plan.md), [results-phase5.md](results-phase5.md)).**
  Queue priority from top-of-book data: orders reacting to new and revealed
  touch levels vs random-time orders, latencies 1–50 ms, on the Phase 4 panel.
* **Phase 6 (done, see [phase6-plan.md](phase6-plan.md), [results-phase6.md](results-phase6.md)).**
  Spot vs perpetual on the same panel: lead-lag on exchange clocks (10 ms and
  1 ms), spot features under an assumed publication delay in the walk-forward
  forecast, and passive perpetual orders split by spot flow.
* **Phase 7 (done, see [phase7-plan.md](phase7-plan.md), [results-phase7.md](results-phase7.md)).**
  A simulated two-sided quoter at the touch with an inventory limit, order and
  cancel latency and delayed own-fill feedback. Its loss before fees is split
  into spread, adverse selection within 1 s and holding. It is tested with and
  without a filter that withdraws the quote the 100 ms forecast says will be
  picked off.
* **Phase 8 (done, see [phase8-plan.md](phase8-plan.md), [results-phase8.md](results-phase8.md)).**
  Neural networks on the recent history of the book (MLP and causal temporal
  CNN, JAX on CPU) against ridge regression and gradient-boosted trees on
  hand-built features, at 100 ms to 5 s, and the Phase 7 quote filter driven by
  each model's forecast.
* **Phase 9 (done, see [phase9-plan.md](phase9-plan.md), [results-phase9.md](results-phase9.md)).**
  Learning curves: ridge, gradient-boosted trees and the Phase 8 CNN trained on
  1, 2, 4, 8 and 16 days before each test day, on 24 consecutive days of four
  perpetuals, at 100 ms to 5 s.
* **Phase 10 (done, see [phase10-plan.md](phase10-plan.md), [results-phase10.md](results-phase10.md)).**
  The age of the training data at a fixed amount: the same models trained on
  four consecutive days ending 1, 5, 9 or 13 days before the test day, on the
  Phase 9 panel. And Phase 8 refitted with every process on one core, to test
  whether its conclusions depend on the thread count.
* **Phase 11 (done, see [phase11-plan.md](phase11-plan.md), [results-phase11.md](results-phase11.md)).**
  Recency-weighted training days: the Phase 9 models trained on the 16 days
  before each test day, with each day weighted 2^(−age/H) for half-lives of
  2, 4 and 8 days, against equal weights through the same code path and
  against the most recent 4 and 8 days alone.
* **Phase 12 (done, see [phase12-plan.md](phase12-plan.md), [results-phase12.md](results-phase12.md)).**
  Seed robustness: Phase 11's CNN refitted with nine seeds, to test whether
  its recency verdict replicates on new, independent seed ensembles and holds
  with nine seeds when any one test day is left out.
* **Phase 13 (done, see [phase13-plan.md](phase13-plan.md), [results-phase13.md](results-phase13.md)).**
  Phase 8's CNN verdicts against ridge (H36) and the trees (H37) re-judged
  with nine seeds on one core, with a leave-one-day-out rule; Phase 11's CNN
  against the trees with nine seeds from the Phase 12 predictions.
* **Phase 14 (done, see [phase14-plan.md](phase14-plan.md), [results-phase14.md](results-phase14.md)).**
  A one-shot confirmation: the frozen Phase 8 job (ridge, trees, nine-seed
  CNN) on ten days no phase had used, judged by the average effect across
  contracts with an interval that includes seed noise, together with Phase 8's
  count rules and a check that each effect kept at least half its size.
* **Phase 15 (done, see [phase15-plan.md](phase15-plan.md), [results-phase15.md](results-phase15.md)).** The
  longer, recency-weighted training of Phases 9–12 (16 days, half-life 4
  days) against 2 days and against equal weights, with the nine-seed CNN and
  the trees, once on two untouched blocks (July 2023, February 2024). More
  days replicate; recency weighting does not.
* **Later phases (not started; need approval).** Depth beyond L1, other
  venues, larger models. No live trading, ever.

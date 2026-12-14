# Phase 5 plan

Written before implementation (2026-12-14), before any Phase 5 statistic was
computed. Hypotheses are pre-registered here and reported in
[results-phase5.md](results-phase5.md) whether supported or not.

## Why this scope

Phases 3–4 found that a passive order which joins the **back** of the displayed
queue at a random time loses 0.6–1.4 bps within one second on every contract,
even when it joins a short queue. The usual argument for why market making can
pay in large-tick markets is **queue priority**: orders that are first at a new
price level are filled before the level breaks and suffer less adverse
selection. Phase 4 listed this as open item #42 and said it needs order-level
data.

Part of it can be measured with top-of-book data alone. A **new price level**
appears at the touch when the best bid moves **up** or the best ask moves
**down**: no resting order can be at a price better than the previous touch, so
everything displayed there was placed after the move. The opposite moves (bid
down, ask up) **reveal** an older level whose queue was built earlier.
Phase 5 simulates orders that react to these events and compares them with the
Phase 3–4 random-time orders, across latencies, on the Phase 4 panel.

Not in Phase 5: inventory management, order cancellation rules beyond a fixed
resting time, depth beyond L1, other data sources, and anything live or
paper-traded.

## Data

The Phase 4 panel, unchanged: nine Binance USD-M perpetuals (BTC, ETH, SOL,
BNB, LINK, LTC, DOGE, XRP, ADA, all quoted in USDT), `bookTicker` and `trades`, first day of each month
2023-06-01 … 2024-03-01, from data.binance.vision (SHA-256 verified). The raw
files are already downloaded; no new data source.

## Strategies (decision rules fixed here)

Every order is a negligible-size post-only limit order, independent of all others
(no inventory, no impact), simulated with the Phase 3 queue-position simulator
(`qml.lobsim`, pessimistic and proportional queue models).

| strategy | decision time (observation clock) | side and price |
|---|---|---|
| **random** | every 1 s on the Phase 3 grid (as Phases 3–4) | both sides, at the observed touch |
| **new level** | each bookTicker update in which the bid rises (or the ask falls) relative to the previous update | that side, at the new touch price |
| **revealed level** | each update in which the bid falls (or the ask rises) | that side, at the new touch price |

* Events are detected on the cleaned bookTicker, ordered by the observation clock
  (`event_time`). An update in which both sides move creates one event per side.
* The order arrives at exchange time t_obs + L, L ∈ {1, 5, 20, 50} ms (default 5).
  If the touch on that side is no longer at the intended price, the order is
  **missed**. Otherwise it joins behind the **whole displayed size at arrival**,
  which includes everyone who joined between the event and our arrival (the
  race).
* Orders rest **1 s** (primary). A **10 s** rest is run at L = 5 ms for the new-level
  and random strategies (secondary, descriptive).
* Events and decisions are used only inside the Phase 3 grid window (from 5 s
  after both streams start to the end of the book data).
* Markouts as in Phases 3–4: side · (mid(t_fill + τ) − P) / P in bps,
  exchange clock, τ ∈ {0, 100 ms, 1 s, 5 s, 30 s}.
* Race measure: queue ahead at arrival divided by the displayed size at the
  event (new-level strategy).

Check before analysis: the random strategy at L = 5 ms must reproduce the
Phase 4 fill rates and markouts exactly. The decision rule and simulator are the same.

## Statistics

Per symbol-day and strategy × latency × queue model: number of decisions,
miss rate, fill rate of placed orders, mean markouts of fills, median queue at
arrival. Uncertainty: mean across the 10 days ± 1.96 s.e., per symbol.
Comparisons between strategies or latencies are **paired within symbol-day**
(difference of daily means, then mean ± 1.96 s.e. across days).
Break-even maker fee = mean markout (as in Phase 3).

## Hypotheses (pre-registered)

* **H22 (priority helps).** On **every** symbol, new-level orders have a
  higher mean 1 s markout than random orders (paired difference, 95% CI above 0),
  L = 5 ms, rest 1 s, under both queue models.
* **H23 (priority pays on large ticks).** For every symbol whose Phase 4 mean
  relative tick is ≥ 1 bp (LINK, LTC, DOGE, XRP, ADA), new-level orders have a
  **positive** mean 1 s markout (lower end of the 95% CI > 0), L = 5 ms,
  proportional model.
* **H24 (latency race).** For new-level orders, the mean 1 s markout at
  L = 50 ms is lower than at L = 1 ms (paired within day, CI below 0) on every
  symbol. This decline is larger than the same decline for random orders
  (difference-in-differences CI below 0) on at least 7 of the 9 symbols.
  Proportional model; the pessimistic model is reported alongside.
* **H25 (revealed levels).** On every symbol, revealed-level orders have a
  lower mean 1 s markout than random orders (paired, CI below 0), L = 5 ms,
  proportional model.

Seven of nine symbols for the difference-in-differences, and "every symbol"
elsewhere, are strict on purpose: with 9 symbols and two queue models, a lenient
criterion would almost always find something.

## Caveats known in advance

* L1 cannot show whether the order that created a level is one order or many,
  or whether orders behind us cancel. The queue models from Phase 3 still apply.
* Observation is the exchange's publish time (`event_time`), which is about 5 ms
  after matching. A real participant also has network delay on top of L.
* Many events are generated by the same price moves, so orders within a day are
  dependent. Uncertainty is taken across days.

## Work items and GitHub issue candidates (Phase 5)

| # | Work item | Labels |
|---|---|---|
| P5-1 | `qml.levels`: detection of new and revealed touch levels, with unit tests | `features`, `phase-5` |
| P5-2 | Phase 5 runner: three strategies × 4 latencies × 2 queue models × 9 symbols × 10 days; reproduce the Phase 4 random-order numbers | `sim` |
| P5-3 | Paired comparisons, latency difference-in-differences, break-even fees | `eval` |
| P5-4 | Results write-up and figures | `docs` |

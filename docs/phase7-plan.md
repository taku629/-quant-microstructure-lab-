# Phase 7 plan

Written before implementation (2026-12-14), before any Phase 7 statistic was
computed. Hypotheses are pre-registered here and reported in
[results-phase7.md](results-phase7.md) whether supported or not.

## Why this scope

Phases 3–6 measured **independent** passive orders: one order rests for 1 s, is
filled or not, and is marked out. Each order was studied on its own. A market maker is
different in three ways:

1. it is **always** in the book on both sides and moves its quotes when the touch
   moves, so it joins new and revealed levels (Phase 5) as a matter of course;
2. cancelling a stale quote takes time, so it can be **filled while the cancel is
   in flight**. This is the latency risk specific to market making;
3. it carries **inventory**, so a loss can come from holding a position as well as
   from the fill itself.

Phase 7 builds a stateful simulator for this. It asks how much a simple
two-sided quoter loses before fees, where the loss comes from (spread,
adverse selection within 1 s, holding), whether the Phase 4 forecast can
reduce it by pulling the quote that the forecast says will be picked off, and
how this depends on latency.

This is a simulation on public L1 data and nothing is traded. The results
are statements about the simulator's assumptions (below) as much as about the
market. There is no profit claim, no parameter search for profitability, and
nothing live or paper-traded.

Not in Phase 7: quoting behind the touch (the queue there is not visible on L1),
order sizes that move the market, deep models, other venues.

## Data

The Phase 4 panel, unchanged: nine Binance USD-M perpetuals (BTC, ETH, SOL, BNB,
LINK, LTC, DOGE, XRP, ADA, USDT-quoted), `bookTicker` and `trades`, first day of
each month 2023-06-01 … 2024-03-01, plus the Phase 4 grid cache (100 ms
observation-clock grid with features and labels). No new download.

## Clocks and latency (as Phases 3–6)

* Matching (queue depletion, fills) uses the **exchange clock**: `bookTicker`
  `transaction_time` and trade time.
* Decisions use the **observation clock**: a book update is seen at its
  `event_time`. Forecasts come from the 100 ms grid. At observation time t the
  strategy uses the forecast of the latest grid point ≤ t.
* L is the round-trip latency, L ∈ {1, 5, 20, 50} ms (primary 5 ms). An order or
  cancel decided at observation time t takes effect at exchange time t + L.
* **Own-order feedback**: the strategy learns of a fill, or of an order that was
  not placed, at exchange time + L. Until then it behaves as if the order were
  still resting. This is conservative, since a one-way private feed would be
  faster.

## Simulator (`qml.mm`; rules fixed here)

Matching rules are those of the Phase 3 simulator (`qml.lobsim`): L1 FIFO, join
behind the displayed size, two queue models (pessimistic, proportional),
trade-through and opposite-touch fills, and events at the same exchange
millisecond as one of our actions happen before it. New here:

* At most **one order per side** is live. Each order is **one unit**: a fixed base
  quantity worth about 1 USDT at the day's first mid P₀. It is of negligible
  size: it does not move the displayed queue and is always filled whole.
* **Decision events:** every observed `bookTicker` update inside the Phase 3 grid
  window. At each one the strategy computes a desired bid (the observed best bid,
  or none) and a desired ask. If the desired price differs from the order the
  strategy believes it has on that side, it sends a cancel and, if a price is
  desired, a new order. Both take effect at t + L, the cancel first.
* **Arrival:** as Phase 3. If the touch on that side at arrival is not the
  intended price, the order is not placed. The strategy learns of this at
  arrival + L and re-sends at its next decision.
* **Inventory limit N:** a bid is desired only while the known inventory is
  < N, an ask only while it is > −N. Primary N = 5. Because of latency the true
  inventory can briefly exceed N; the maximum is reported.
* **End of day:** open orders are dropped. Inventory is marked at the last mid of
  the window. No flattening cost is charged; the end-of-day inventory is
  reported.

### Strategies

| name | desired quotes |
|---|---|
| **S0 symmetric** | both sides at the observed touch, subject to the inventory limit |
| **S1 forecast filter** | as S0, but the ask is withdrawn while the 100 ms forecast is above θ_hi and the bid while it is below θ_lo |
| oracle (descriptive, not tradable) | as S1, but using the sign of the **realised** 100 ms mid return. Withdraw the bid if the mid falls, the ask if it rises. An upper bound for a 100 ms filter |

The S1 forecast is the Phase 4 walk-forward ridge model `full` at h = 100 ms. It
is trained on the two previous days with α chosen on the purged validation
slice, exactly as Phase 4, and predicts every grid point of the test day. The
thresholds are the **20th and 80th percentiles** of the same fitted model's
predictions on the previous day. That is training data, so nothing from the test
day is used. S1 and the oracle exist on the eight test days (2023-08 … 2024-03).

### PnL and its decomposition

For fill i (side s = +1 buy, −1 sell, price P, exchange time t), with m(·) the
exchange-clock mid, m(t⁻) the last mid strictly before t, and M_T the mid at the
end of the window, in bps of one unit's notional:

```
pnl_i     = 1e4 · s · (M_T − P) / P₀
          = spread_i + adverse_i + holding_i
spread_i  = 1e4 · s · (m(t⁻) − P) / P₀               captured half spread
adverse_i = 1e4 · s · (m(t + 1 s) − m(t⁻)) / P₀      adverse selection within 1 s
holding_i = 1e4 · s · (M_T − m(t + 1 s)) / P₀         from 1 s to the end of the day
```

The day's PnL is the sum over fills. **PnL per fill** is that sum divided by the
number of fills. It equals the break-even maker fee in bps; a fee or rebate
shifts it one for one. Fees are a parameter, as in Phases 3–5; no fee is
assumed.

Also reported per run: fills per day, orders sent, orders not placed, cancels,
**fills while a cancel was in flight**, share of time with a live order per
side, maximum and mean |inventory|, and end-of-day inventory.

### Runs

* S0: 9 symbols × 10 days × L ∈ {1, 5, 20, 50} × 2 queue models, N = 5.
* S1: 9 symbols × 8 test days × the same latencies and queue models, N = 5.
* Oracle: test days, L = 5 ms, both queue models.
* Secondary at L = 5 ms: N ∈ {1, 20} for S0 and S1. Filter quantiles 10/90 and
  30/70 for S1.

### Check before analysis

In **schedule mode** (decisions only at the Phase 4 1 s decision times, both
sides, always re-sent, 1 s rest, no inventory limit), the engine must reproduce
`qml.lobsim` exactly for the Phase 4 random orders. That means the same filled
or unfilled status and the same fill times, on every symbol-day, at L = 5 ms,
under both queue models. If it does not, nothing else is reported until the
difference is understood.

## Statistics

Per symbol: mean across days ± 1.96 s.e. (10 days for S0-only statistics, the 8
test days whenever S1 or the oracle is involved). Comparisons between strategies
or latencies are **paired within symbol-day**: the difference of daily values,
then mean ± 1.96 s.e. across days. A daily value is the day's PnL per fill. Days
with fewer than 20 fills in a run are dropped from that run's statistics, with
the count reported.

## Hypotheses (pre-registered)

The priors come from Phases 3–5. Independent passive orders lose 0.6–1.3 bps
within 1 s on these contracts, and losses grow to 5 s and 30 s. Orders that join
new or revealed levels lose less than random orders, but still lose. Phase 4's
ridge forecast has out-of-sample R² of 1–4% at 100 ms.

* **H30 (the quoter loses before fees).** S0 at N = 5, L = 5 ms: PnL per fill
  has CI < 0 on every symbol under both queue models (18 of 18).
* **H31 (the forecast filter helps).** S1 − S0 PnL per fill (paired, test days,
  L = 5 ms) has CI > 0 on ≥ 7 of 9 symbols under each queue model.
* **H32 (but not enough).** S1 PnL per fill (L = 5 ms) has CI < 0 on every symbol
  under both queue models (18 of 18): the filter does not make quoting profitable
  even before fees.
* **H33 (latency costs the quoter).** S0 PnL per fill at L = 50 ms minus
  L = 1 ms has CI < 0 on ≥ 7 of 9 symbols under each queue model.
* **H34 (the loss is mostly fast).** For S0 at L = 5 ms, spread + adverse
  (1 s) has CI < 0 on every symbol. It also accounts for at least half of the
  total loss per fill (point estimates) on ≥ 7 of 9 symbols, under both queue
  models.

Descriptive, no hypothesis: inventory limit N, filter quantiles, the oracle,
fills while a cancel was in flight, the split of S1's gain between fewer fills
and better fills.

## Caveats known in advance

* L1 only: we can join the touch, not the level behind it. A real market maker
  would also quote deeper and keep queue priority there.
* Unit-size orders do not affect the queue or other participants. A real quote
  is seen by others and changes their behaviour.
* The 1 s, 5 s and 30 s markouts of Phases 3–5 are not directly comparable with
  the holding component here, which runs to the end of the day.
* Daily PnL depends on end-of-day inventory. It is bounded by N units, and its
  contribution is reported.
* Eight test days per symbol, and days are not independent across symbols.

## Work items and GitHub issue candidates (Phase 7)

| # | Work item | Labels |
|---|---|---|
| P7-1 | `qml.mm`: stateful two-sided quoting engine (one order per side, order/cancel latency, delayed own-fill feedback, inventory limit, quote withdrawal), with unit tests and an exact equivalence test against `qml.lobsim` | `sim` |
| P7-2 | Per symbol-day market cache (cleaned book on both clocks, validated trades) from the Phase 4 raw files | `data` |
| P7-3 | Walk-forward 100 ms forecasts on the test days and previous-day thresholds | `eval` |
| P7-4 | Runs (S0, S1, oracle × latency × queue model × N) and the PnL decomposition | `sim`, `eval` |
| P7-5 | Hypothesis tests, paired comparisons, figures | `eval` |
| P7-6 | Results write-up | `docs` |

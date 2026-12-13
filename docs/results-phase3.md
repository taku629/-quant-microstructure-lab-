# Phase 3 results

Produced by `python scripts/run_phase3.py`. Plan, simulator rules and
pre-registered hypotheses: [phase3-plan.md](phase3-plan.md), written before any
Phase 3 result was seen. All tables are in [`reports/phase3/`](../reports/phase3/);
input SHA-256s (checked against Binance's `.CHECKSUM` files), library versions
and configuration are in `reports/phase3/daily_summary.csv` and
`reports/phase3/run_metadata.json`. Two consecutive runs produce byte-identical
CSV files.

> **Scope.** One instrument (Binance USD-M BTCUSDT perpetual), ten days (the
> first day of each month, 2023-06 … 2024-03), top of book only. Uncertainty is
> the spread **across days** (mean of daily statistics ± 1.96 s.e., n = 10, or
> n = 8 test days for walk-forward). Days are a month apart, so treating them as
> independent is reasonable, but ten days of one market is still a small sample.
> The passive-order results come from a **simulator** with explicit assumptions
> (below), not from real orders.

## A. Data (10 days)

| | min | max |
|---|---|---|
| bookTicker updates / day | 8.6 M (2023-10-01) | 38.3 M (2024-03-01) |
| trades / day | 1.6 M (2023-07-01) | 5.0 M (2023-11-01) |
| median `event_time − transaction_time` (δ_pub) | 5 ms | 6 ms |
| 99th percentile of the same | 9 ms | 19 ms |
| share of updates with a 1-tick (0.1 USDT) spread | 95.5% | 99.6% |
| mean mid | 25,839 | 61,956 |

Data-quality findings, all counted per day in `daily_summary.csv`:

* **Off-tick quotes.** 234–277 updates/day on four days (1 on another) have a
  price that is not a multiple of the 0.1 tick (e.g. 34417.43, size 0.001). They
  are dropped before cleaning.
* **Exact duplicate rows** in bookTicker: 5.9 k–25 k/day, but 444 k on
  2024-02-01 and 704 k on 2024-03-01. Removed.
* **Trade-id gaps** on every day: 7 to 9,267 missing ids (0.4% of trades on
  2023-10-01, ≤ 0.06% elsewhere). Missing trades mean missing queue depletion
  in the simulator, which makes simulated fills slightly **too rare**.
* **Late first trade**: on some days the first trade is up to 5.0 s after
  midnight (2023-11-01). The sampling grid starts 5 s after the later of the
  first book update and the first available trade.

## B. Stability across days (H10)

Predictive Pearson correlation of the feature at t with the mid return over
(t, t+h], non-overlapping samples, each day separately (`daily_correlations.csv`,
fig. 1):

| feature | 100 ms | 500 ms | 1 s | 5 s | days > 0 |
|---|---|---|---|---|---|
| OBI | 0.059 … 0.217 | 0.092 … 0.289 | 0.110 … 0.295 | 0.115 … 0.283 | 10/10 at every h |
| OFI | 0.078 … 0.195 | 0.074 … 0.167 | 0.068 … 0.173 | 0.051 … 0.152 | 10/10 at every h |
| TFI | 0.064 … 0.229 | 0.025 … 0.143 | 0.020 … 0.221 | −0.048 … 0.192 | 10/10, except one day at 5 s |

(min … max over days.) The weakest day for OBI and OFI is 2023-10-01 (a Sunday)
at every horizon.

**H10 supported**: OBI and OFI are positive on every day at every horizon.

![daily correlations](../reports/phase3/fig1_daily_correlations.png)

## C. Walk-forward across days (H11, H12)

For each test day k (8 test days, 2023-08-01 … 2024-03-01): fit on days k−2
and k−1 (training rows every 5th grid point), choose hyper-parameters on the last
20% of day k−1 (purged from the training set), refit on both full days, and score
once on day k with non-overlapping samples. OOS R² is against a zero forecast.

| model | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| ridge OBI+OFI | 0.032 ± 0.009 | 0.042 ± 0.014 | 0.046 ± 0.016 | 0.034 ± 0.009 |
| ridge OBI+OFI+TFI | 0.046 ± 0.012 | 0.043 ± 0.013 | 0.045 ± 0.014 | 0.034 ± 0.010 |
| ridge full (8 features) | 0.044 ± 0.012 | 0.043 ± 0.012 | 0.042 ± 0.016 | 0.030 ± 0.013 |
| gradient-boosted trees, full | 0.062 ± 0.013 | 0.060 ± 0.014 | 0.058 ± 0.016 | 0.032 ± 0.011 |

(mean over test days ± 1.96 s.e.; per-day values in `walkforward_r2.csv`.)
Every model has positive OOS R² on every test day, except ridge full at 5 s on
2023-10-01 (−0.001).

Paired differences, test day by test day (`walkforward_deltas.csv`):

| comparison | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| ΔR² from adding TFI to ridge OBI+OFI | **0.0137** [0.0069, 0.0205], 7/8 days > 0 | 0.0012 [−0.0011, 0.0035], 5/8 | −0.0002 [−0.0067, 0.0062], 3/8 | −0.0004 [−0.0067, 0.0059], 4/8 |
| ΔR² GBM − ridge (same features) | **0.0185** [0.0102, 0.0268], 7/8 | **0.0166** [0.0105, 0.0226], 7/8 | **0.0159** [0.0104, 0.0214], 8/8 | 0.0027 [−0.0022, 0.0076], 6/8 |

* **H11 not supported at 100 ms; supported at ≥ 500 ms.** On tick-by-tick quotes,
  TFI still adds 0.014 R² at 100 ms (pre-registered threshold 0.01), and nothing
  at longer horizons. Phase 2 found +0.117 at 100 ms on the conflated spot feed,
  so most, but not all, of that effect was the stale quote catching up. The
  remaining effect lasts about 100 ms. It could also be a clock artefact: trade
  availability uses the **book's** median publication delay, which may not hold
  for the trade stream (open item).
* **H12 not supported at ≤ 1 s.** Gradient-boosted trees beat ridge by
  0.016–0.019 R² (a 37–43% relative gain), consistently across days. At 5 s the
  difference is not distinguishable from zero.
* Predictability rises over the sample: test days in 2024 have the highest
  R² at every horizon. We did not test why (price level, tick size relative to
  price, and activity all change together).

![walk-forward](../reports/phase3/fig2_walkforward_r2.png)

## D. Passive (maker) orders at the touch (H13–H16)

Simulator (`qml.lobsim`, rules fixed in the plan): every 1 s of observation
time, for bid and ask separately, a negligible-size post-only order at the
current touch price arrives at exchange time t + L, joins behind the displayed
size, and rests 1 s. Queue ahead shrinks with trades at our price. Cancellations
come from behind us (**pessimistic**) or uniformly through the queue
(**proportional**). An order also fills if a trade prints through our price, or if
the opposite touch reaches our price. Equal-timestamp events are treated as
happening before our arrival. Markout of a fill at price P:
`side · (mid(t_fill + τ) − P) / P` in bps, on the exchange clock. Default L = 5 ms.

There are 2 × 86,400 ≈ 172,800 decisions per day for each latency and queue model. The order is not placed (the touch
moved during L) for 1.0% of decisions at L = 1 ms and 4.9% at L = 50 ms.

### Fill rates and markouts (H13)

| | pessimistic | proportional |
|---|---|---|
| fill rate of placed orders within 1 s | 15.4% [11.9, 18.9] | 17.8% [13.6, 21.9] |
| markout τ = 0 | −0.037 [−0.078, 0.005] | −0.022 [−0.054, 0.011] |
| τ = 100 ms | −0.458 [−0.490, −0.425] | −0.383 [−0.416, −0.349] |
| τ = 1 s | −0.675 [−0.716, −0.635] | −0.592 [−0.636, −0.548] |
| τ = 5 s | −0.850 [−0.887, −0.813] | −0.766 [−0.806, −0.726] |
| τ = 30 s | −0.911 [−0.977, −0.845] | −0.829 [−0.900, −0.758] |

(bps; L = 5 ms; `sim_fill_rates.csv`, `sim_markouts.csv`.)

**H13 supported, under both queue models.** Passive fills lose 0.6–0.7 bps
within one second and about 0.9 bps within 30 s. With a 0.1 USDT tick
on a 26–62 k USDT price, the half spread a maker earns is only **0.008–0.019 bps**,
which is about 1/40 of the adverse selection. On this contract, earning the
spread is negligible; the economics are almost entirely adverse selection versus fees.

How the order fills (`sim_fill_reason_*.csv`, L = 5 ms):

| fill mechanism | share (pess. / prop.) | markout τ = 1 s (pess. / prop.) |
|---|---|---|
| queue ahead depleted by trades at our price | 61% / 83% | −0.62 / −0.57 |
| trade printed through our price | 29% / 12% | −0.81 / −0.76 |
| opposite touch moved onto our price | 11% / 5% | −0.65 / −0.58 |

Trade-through fills are the most adverse by construction, but even ordinary
queue-depletion fills lose ≈ 0.6 bps. So the negative markout does not depend
on the simulator's trade-through rule.

![markouts](../reports/phase3/fig3_markouts.png)

### Queue position at join (H14)

Within-day terciles of the displayed size we joined behind (median 0.24 / 1.70 /
5.90 BTC, pessimistic):

| queue ahead | τ = 1 s (pess. / prop.) | τ = 5 s (pess. / prop.) |
|---|---|---|
| short | −0.536 / −0.489 | −0.728 / −0.686 |
| medium | −0.639 / −0.543 | −0.810 / −0.711 |
| long | −0.851 / −0.744 | −1.011 / −0.900 |

**H14 supported.** Short and long queues differ by ≈ 0.3 bps at 1 s (non-overlapping CIs). An
order that only fills after a long queue has been consumed is filled by a large,
informed flow.

![queue position](../reports/phase3/fig4_queue_position.png)

### Conditioning on OBI (H15)

"Favourable" = bid when OBI > threshold, ask when OBI < −threshold, which is the
side the imbalance predicts will not be run over. L = 5 ms, pessimistic model
(proportional in `sim_obi_filter_*.csv`; same ordering):

| filter | fill rate | markout τ = 1 s | τ = 5 s |
|---|---|---|---|
| none | 15.4% | −0.675 | −0.850 |
| favourable, sign only | 6.1% | −0.877 | −1.019 |
| favourable, \|OBI\| > 0.5 | 4.7% | −0.915 | −1.038 |
| favourable, \|OBI\| > 0.8 | 3.9% | −0.943 | −1.093 |
| unfavourable, sign only | 24.7% | −0.630 | −0.811 |
| unfavourable, \|OBI\| > 0.5 | 33.9% | −0.585 | −0.781 |
| unfavourable, \|OBI\| > 0.8 | 45.8% | −0.551 | −0.755 |

**H15: first part reversed, second part supported.** Quoting on the "favourable"
side gives **worse** markouts, and the stronger the filter the worse. The
pre-registered intuition was wrong about which fills occur. On the favourable side
our queue is long (OBI is high because our side is heavy), so we are filled
rarely, and mostly when the prediction fails and the heavy side is consumed.

Exploratory check (not pre-registered;
`sim_obi_side_by_queue_tercile_*.csv`): within each queue-length tercile, the
favourable/unfavourable gap largely disappears:

| queue-ahead tercile | favourable: markout τ = 1 s (median queue, fills) | unfavourable: markout τ = 1 s (median queue, fills) |
|---|---|---|
| short | −0.52 [−0.67, −0.38] (0.41 BTC, 635) | −0.54 [−0.58, −0.49] (0.24 BTC, 86,837) |
| medium | −0.70 [−0.93, −0.47] (2.27 BTC, 3,821) | −0.63 [−0.68, −0.58] (1.67 BTC, 83,643) |
| long | −0.89 [−0.93, −0.85] (7.57 BTC, 47,436) | −0.82 [−0.86, −0.77] (4.74 BTC, 40,033) |

(pessimistic model, L = 5 ms, fills pooled over 10 days; the proportional model
gives the same pattern.) Most favourable-side fills (91%) fall in the long-queue
tercile. Within terciles the gap is 0 (short), not distinguishable from 0
(medium), and −0.07 bps (long), where the favourable side still has a longer
median queue (7.6 vs 4.7 BTC).

So most of the reversal is the queue-length effect of H14. *(Corrected in Phase 4: a
regression that controls for queue length continuously attributes only ≈ 25–40% of
the BTCUSDT gap to queue length and the rest to imbalance itself; see
[results-phase4.md](results-phase4.md), section D.)* Whether a residual
OBI effect remains could not be separated from queue length with terciles
(open item). Even in the best
subset (unfavourable side, |OBI| > 0.8), fills lose 0.55 bps at 1 s.

**Break-even maker fee.** If the position could be closed at the mid τ later with
no further cost, the break-even entry fee equals the mean markout. That is
**negative in every cell we computed at τ ≥ 100 ms**: a maker **rebate** of at least
≈ 0.5 bps (best subset, τ = 1 s, proportional model) to ≈ 0.9 bps (unconditional,
τ = 30 s) per fill would be needed just to break even. A real exit costs more
(another maker fill with its own adverse selection, or a taker fee plus half a
spread). We have not verified Binance's current USD-M fee schedule or rebate
programmes, so we do not state a net P&L at any specific fee.

### Latency (H16)

Paired within-day differences against L = 1 ms (`sim_latency_paired_diffs.csv`):

| L | Δ fill rate (pp), pess. / prop. | Δ markout τ = 1 s (bps), pess. / prop. | days worse |
|---|---|---|---|
| 5 ms | −0.14 / −0.15 | −0.003 / −0.002 | 10/10 |
| 20 ms | −0.50 / −0.51 | −0.008 / −0.006 | 10/10 |
| 50 ms | −1.21 / −1.25 | −0.017 / −0.011 | 10/10 |

**H16 supported in direction; the size is economically negligible.** Every day,
higher latency means fewer fills and slightly worse markouts. But 50 ms of
latency costs only ≈ 0.01–0.02 bps per fill, against ≈ 0.6 bps of adverse
selection. In this design latency matters through the miss rate and fill rate
more than through fill quality. L is measured from the feed's publish time
(`event_time`), so real network delay to the client comes on top. One-second
decisions are also far too slow to test the race for queue priority that
latency matters most for.

![latency](../reports/phase3/fig5_latency.png)

## Summary of hypotheses

| hypothesis | verdict |
|---|---|
| H10 OBI and OFI predictive on every day | supported (10/10 days, all horizons) |
| H11 TFI adds < 0.01 R² on tick data | not supported at 100 ms (+0.014); supported at ≥ 500 ms |
| H12 GBM not better than ridge by > 0.01 | not supported at ≤ 1 s (+0.016 to +0.019); supported at 5 s |
| H13 passive fills have negative markouts at τ ≥ 1 s | supported (≈ −0.6 to −0.9 bps, both queue models) |
| H14 longer queue at join → worse markouts | supported |
| H15 OBI filter improves markouts; break-even fee < 0 | first part **reversed** (filter makes fills worse; partly through queue length, mostly not — see Phase 4 §D); second part supported |
| H16 latency lowers fill rate and worsens markouts | supported in direction; magnitude negligible (≤ 0.02 bps) |

## Caveats and open items

* **Simulator assumptions.** Top of book only; FIFO; our order has no size and
  no impact; other participants do not react to us; hidden or iceberg liquidity
  and self-trade prevention are not modelled. The two queue models bracket
  plausible cancellation behaviour but are not proven bounds. Book timestamps have
  1 ms resolution and same-ms ordering is resolved against us. Trade-id gaps
  (above) make fills slightly too rare.
* **Independent orders, no inventory.** This measures the quality of individual
  fills, not a market-making strategy. Inventory, quote management and exit
  costs are not modelled.
* **Trade availability clock.** δ_pub is the bookTicker's median publication
  delay applied to trades. A capture-timestamped trade feed (Tardis.dev, once
  the anonymous quota resets) is needed to confirm it. This matters most for the
  100 ms TFI result.
* **Ten days, one contract, one exchange.** First-of-month days include weekends
  and New Year's Day. Futures, not spot. bookTicker archives were found only for
  2023-06 … 2024-03-15 (2024-04 onward: 404), so the panel cannot be extended to
  recent dates with this source.
* **Fees** are not verified; we report break-even values instead of P&L.
* The OBI × queue-length analysis is exploratory and was added after seeing the
  H15 result.

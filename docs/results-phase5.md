# Phase 5 results

Produced by `python scripts/run_phase5.py`. Plan and pre-registered hypotheses:
[phase5-plan.md](phase5-plan.md), written before any Phase 5 statistic was
computed. All tables are in [`reports/phase5/`](../reports/phase5/); the SHA-256 of
every input file is in `symbol_day_inputs.csv` and the run configuration in
`run_metadata.json`. Re-running from the cache reproduces all CSV files byte for byte
(checked).

> **Scope.** The Phase 4 panel: nine Binance USD-M perpetuals, first day of each
> month 2023-06 … 2024-03, top of book only. Every order is simulated with the
> Phase 3 queue-position simulator: one negligible-size post-only limit order,
> independent of all others, joining **behind the whole displayed size** when it
> arrives. The simulated participant reacts to the **public** feed: it sees a
> book update at its publish time (`event_time`, 4–6 ms after matching, daily
> medians, all symbols) and its order reaches the exchange L ms later. It is
> never the order that created a level. Uncertainty is mean ± 1.96 s.e. across
> the 10 days of each symbol. Comparisons are paired within symbol-day. Unless
> stated otherwise: L = 5 ms, rest 1 s, 1 s markout in bps.

## A. Check and event counts

**Check (pre-registered).** The random strategy at L = 5 ms reproduces Phase 4 on
all 90 symbol-days: the largest absolute difference is 5.0 × 10⁻⁷ in fill rate and
4.9 × 10⁻⁶ bps in 1 s markout under either queue model. That is float32 storage
plus the 6 significant digits of the Phase 4 CSV (`check_random_vs_phase4.csv`).

| symbol | rel. tick (bps) | random orders/day | new-level events/day | revealed-level events/day | new-level fills/day |
|---|---|---|---|---|---|
| BTCUSDT | 0.03 | 172,786 | 175,355 | 152,494 | 19,184 |
| ETHUSDT | 0.05 | 172,785 | 161,239 | 144,520 | 19,050 |
| SOLUSDT | 0.31 | 172,785 | 639,904 | 502,894 | 166,042 |
| BNBUSDT | 0.39 | 172,782 | 51,049 | 46,503 | 7,680 |
| LINKUSDT | 1.08 | 172,785 | 91,826 | 86,173 | 26,021 |
| LTCUSDT | 1.31 | 172,785 | 49,660 | 49,074 | 15,508 |
| DOGEUSDT | 1.32 | 172,784 | 86,696 | 81,454 | 28,853 |
| XRPUSDT | 1.81 | 172,785 | 16,162 | 16,086 | 3,419 |
| ADAUSDT | 2.84 | 172,783 | 18,213 | 18,107 | 3,733 |

(Means over 10 days. Fills: proportional model, L = 5 ms. The smallest
new-level sample on any symbol-day is 446 fills, XRPUSDT, pessimistic model.)

## B. The race to a new level (descriptive)

An order is **missed** if, when it arrives, the touch on its side is no longer at
the intended price. The **race ratio** is the queue ahead of a placed order at
arrival divided by the displayed size in the update that created the level
(median over placed orders). New-level orders, proportional model:

| symbol | miss rate, L = 1 / 5 / 20 / 50 ms | race ratio, L = 1 / 5 / 20 / 50 ms | random orders: miss rate, L = 5 / 50 ms |
|---|---|---|---|
| BTCUSDT | 0.44 / 0.52 / 0.66 / 0.73 | 3.9 / 4.6 / 5.6 / 6.0 | 0.014 / 0.049 |
| ETHUSDT | 0.40 / 0.49 / 0.63 / 0.71 | 3.9 / 4.8 / 6.1 / 6.6 | 0.013 / 0.049 |
| SOLUSDT | 0.37 / 0.45 / 0.55 / 0.63 | 2.0 / 2.6 / 3.3 / 3.6 | 0.039 / 0.133 |
| BNBUSDT | 0.23 / 0.29 / 0.38 / 0.45 | 3.2 / 4.2 / 6.2 / 7.4 | 0.005 / 0.022 |
| LINKUSDT | 0.16 / 0.19 / 0.26 / 0.32 | 3.0 / 4.2 / 5.1 / 5.7 | 0.008 / 0.042 |
| LTCUSDT | 0.08 / 0.11 / 0.17 / 0.23 | 5.1 / 6.9 / 8.9 / 9.9 | 0.005 / 0.026 |
| DOGEUSDT | 0.10 / 0.13 / 0.19 / 0.25 | 5.0 / 6.6 / 8.4 / 9.5 | 0.007 / 0.033 |
| XRPUSDT | 0.04 / 0.06 / 0.09 / 0.12 | 8.9 / 10.9 / 12.6 / 13.6 | 0.002 / 0.011 |
| ADAUSDT | 0.03 / 0.04 / 0.06 / 0.08 | 7.4 / 9.8 / 11.9 / 12.9 | 0.002 / 0.012 |

* On BTC and ETH, **44% and 40% of new levels are no longer the touch 1 ms after
  their publication**, i.e. roughly 6 ms after their creation on the exchange
  clock. The touch has moved again, in either direction. Small-tick contracts
  generate many short-lived improvements. On the large-tick contracts the share
  is 3–10%.
* Even at L = 1 ms the order arrives behind a queue that is median 2–9 times the
  size that created the level. The queue keeps growing with L. A participant who
  reacts to the public feed is therefore far from first at the level. The
  publication delay alone (4–6 ms) is enough for others to join first.
* Revealed-level orders have almost the same miss rates (0.50 on BTC at
  L = 5 ms, 0.045 on ADA; `summary_by_cell.csv`). Random orders are rarely
  missed (0.2–4% at L = 5 ms).

## C. New levels vs random orders (H22, H23)

1 s markout of fills (bps), proportional model, L = 5 ms
([fig1](../reports/phase5/fig1_markout_by_strategy.png),
[fig2](../reports/phase5/fig2_fill_rate_by_strategy.png)):

| symbol | random | new level | revealed level | fill rate: new level | fill rate: random |
|---|---|---|---|---|---|
| BTCUSDT | −0.59 | −0.51 | −0.52 | 0.23 | 0.18 |
| ETHUSDT | −0.69 | −0.58 | −0.58 | 0.23 | 0.17 |
| SOLUSDT | −0.85 | −0.59 | −0.76 | 0.50 | 0.35 |
| BNBUSDT | −0.78 | −0.52 | −0.65 | 0.22 | 0.10 |
| LINKUSDT | −0.99 | −0.55 | −0.85 | 0.32 | 0.18 |
| LTCUSDT | −1.04 | −0.68 | −0.89 | 0.26 | 0.12 |
| DOGEUSDT | −1.00 | −0.64 | −0.81 | 0.30 | 0.13 |
| XRPUSDT | −0.99 | −0.61 | −0.83 | 0.20 | 0.07 |
| ADAUSDT | −1.33 | −0.76 | −1.17 | 0.20 | 0.08 |

(Fill rates are of placed, i.e. not missed, orders.)

**H22 — supported (18 of 18).** New-level minus random, paired within day, mean
[95% CI] (`h22_new_minus_random.csv`):

| symbol | rel. tick (bps) | pessimistic | proportional |
|---|---|---|---|
| BTCUSDT | 0.03 | +0.09 [+0.05, +0.13] | +0.08 [+0.05, +0.12] |
| ETHUSDT | 0.05 | +0.10 [+0.07, +0.14] | +0.11 [+0.08, +0.14] |
| SOLUSDT | 0.31 | +0.25 [+0.22, +0.28] | +0.26 [+0.23, +0.29] |
| BNBUSDT | 0.39 | +0.24 [+0.19, +0.29] | +0.26 [+0.21, +0.31] |
| LINKUSDT | 1.08 | +0.40 [+0.33, +0.48] | +0.44 [+0.35, +0.52] |
| LTCUSDT | 1.31 | +0.31 [+0.23, +0.39] | +0.36 [+0.28, +0.44] |
| DOGEUSDT | 1.32 | +0.31 [+0.27, +0.35] | +0.36 [+0.32, +0.41] |
| XRPUSDT | 1.81 | +0.29 [+0.21, +0.37] | +0.37 [+0.25, +0.49] |
| ADAUSDT | 2.84 | +0.45 [+0.34, +0.55] | +0.57 [+0.43, +0.71] |

New-level orders are filled more often and lose less than random orders on every
contract. The gain is larger on the large-tick contracts (descriptive; not tested
across symbols). Section E shows that on
BTC and ETH the gain is **not** specific to new levels.

**H23 — not supported (0 of 5).** New-level orders on the large-tick contracts
still lose money within 1 s (`h23_new_level_large_tick.csv`):

| symbol | rel. tick (bps) | proportional | pessimistic | half spread (bps) |
|---|---|---|---|---|
| LINKUSDT | 1.08 | −0.55 [−0.63, −0.48] | −0.62 [−0.70, −0.54] | ≈ 0.54 |
| LTCUSDT | 1.31 | −0.68 [−0.79, −0.57] | −0.76 [−0.87, −0.66] | ≈ 0.65 |
| DOGEUSDT | 1.32 | −0.64 [−0.73, −0.55] | −0.72 [−0.80, −0.64] | ≈ 0.66 |
| XRPUSDT | 1.81 | −0.61 [−0.71, −0.52] | −0.78 [−0.84, −0.73] | ≈ 0.90 |
| ADAUSDT | 2.84 | −0.76 [−0.87, −0.65] | −0.93 [−1.04, −0.83] | ≈ 1.42 |

(Half spread ≈ relative tick / 2; the spread is one tick 95–99.6% of the time on
these contracts, Phase 4.) No symbol comes close: the upper ends of the
intervals are −0.48 bps or lower.

**Break-even maker fee** (= mean 1 s markout of fills, as in Phase 3; negative
means a rebate is needed; `break_even_fee.csv`). With L = 5 ms and the
proportional model, a rebate of at least 0.51 (BTC) to 0.76 bps (ADA) per fill is
needed for new-level orders, 0.52–1.17 bps for revealed-level orders and
0.59–1.33 bps for random orders. The pessimistic model needs 0.56–0.93 bps for
new-level orders. This assumes the position is closed at the mid 1 s later with
no further cost. Binance's fee schedule is still unverified.

## D. Latency (H24)

1 s markout at L = 50 ms minus L = 1 ms, paired within day, proportional model
unless stated ([fig3](../reports/phase5/fig3_latency.png), `h24_latency.csv`):

| symbol | new level | random | difference in differences | DiD, pessimistic |
|---|---|---|---|---|
| BTCUSDT | −0.13 [−0.18, −0.09] | −0.011 [−0.015, −0.006] | −0.12 [−0.17, −0.08] | −0.13 [−0.18, −0.09] |
| ETHUSDT | −0.13 [−0.15, −0.10] | −0.011 [−0.017, −0.006] | −0.11 [−0.14, −0.09] | −0.11 [−0.14, −0.08] |
| SOLUSDT | −0.13 [−0.17, −0.09] | −0.034 [−0.048, −0.019] | −0.10 [−0.15, −0.05] | −0.09 [−0.14, −0.05] |
| BNBUSDT | −0.14 [−0.18, −0.10] | −0.009 [−0.012, −0.006] | −0.13 [−0.17, −0.09] | −0.12 [−0.16, −0.09] |
| LINKUSDT | −0.15 [−0.23, −0.07] | −0.015 [−0.022, −0.008] | −0.13 [−0.21, −0.05] | −0.09 [−0.16, −0.03] |
| LTCUSDT | −0.23 [−0.28, −0.17] | −0.011 [−0.021, −0.002] | −0.22 [−0.26, −0.17] | −0.17 [−0.22, −0.12] |
| DOGEUSDT | −0.21 [−0.27, −0.16] | −0.012 [−0.024, +0.001] | −0.20 [−0.26, −0.14] | −0.16 [−0.22, −0.09] |
| XRPUSDT | −0.23 [−0.37, −0.09] | −0.006 [−0.010, −0.002] | −0.23 [−0.37, −0.09] | −0.11 [−0.22, −0.01] |
| ADAUSDT | −0.36 [−0.50, −0.21] | −0.008 [−0.010, −0.006] | −0.35 [−0.49, −0.20] | −0.25 [−0.37, −0.13] |

**H24 — supported.** The new-level decline has its CI below 0 on 9 of 9 symbols,
and so does the difference in differences (7 required), under both queue models.
Latency matters about ten times more for orders that react to a new level than
for random orders: 0.13–0.36 bps against 0.006–0.034 bps. The random-order
figure agrees with Phase 3 (≈ 0.01–0.02 bps for BTC). Latency also changes
*which* orders are placed: miss rates rise with L (section B). The decline
therefore combines a longer queue ahead with a different set of surviving
levels, and the two are not separated here. Even at L = 1 ms no symbol's
new-level markout is positive: the highest is −0.47 bps (BNB) and ADA is −0.64
(`summary_by_cell.csv`).

## E. Revealed levels (H25) and what the new-level gain is made of

**H25 — not supported; reversed.** Revealed-level orders do **better** than
random orders, not worse. Revealed minus random, paired
(`h25_revealed_minus_random.csv`):

| symbol | proportional | pessimistic | revealed fill rate | median queue: revealed / random |
|---|---|---|---|---|
| BTCUSDT | +0.07 [+0.04, +0.11] | +0.13 [+0.10, +0.16] | 0.86 | 0.02 |
| ETHUSDT | +0.11 [+0.09, +0.13] | +0.14 [+0.12, +0.17] | 0.82 | 0.02 |
| SOLUSDT | +0.10 [+0.06, +0.14] | +0.10 [+0.06, +0.15] | 0.69 | 0.40 |
| BNBUSDT | +0.13 [+0.07, +0.19] | +0.13 [+0.07, +0.19] | 0.55 | 0.23 |
| LINKUSDT | +0.14 [+0.08, +0.20] | +0.13 [+0.06, +0.20] | 0.47 | 1.14 |
| LTCUSDT | +0.15 [+0.11, +0.19] | +0.12 [+0.08, +0.17] | 0.42 | 0.92 |
| DOGEUSDT | +0.19 [+0.12, +0.26] | +0.16 [+0.09, +0.24] | 0.41 | 1.05 |
| XRPUSDT | +0.16 [+0.10, +0.22] | +0.12 [+0.06, +0.18] | 0.27 | 1.21 |
| ADAUSDT | +0.17 [+0.01, +0.32] | +0.08 [−0.07, +0.23] | 0.18 | 2.02 |

The CI is above 0 on 9 of 9 symbols (proportional) and on 8 of 9 (pessimistic;
ADA's interval contains 0). On the large-tick contracts the revealed level's
queue is as long as a random order's, or twice as long on ADA, yet its fills are
still better. We had expected an old, long queue to mean filling only when the
level breaks. On BTC and ETH the revealed level is usually thin
(median queue 2% of a random order's), so it fills 82–86% of the time.

**New level minus revealed level (exploratory, not pre-registered).** Both
strategies post just after the touch on their side has moved. They differ in
queue position: first-arrivals at a new level versus behind an older queue. They
also differ in the direction of the preceding move relative to the order's side.
1 s markout, paired, proportional model (`new_minus_revealed_exploratory.csv`):

| symbol | L = 1 ms | L = 5 ms | L = 50 ms | τ = 0 markout, L = 5 ms |
|---|---|---|---|---|
| BTCUSDT | +0.03 [−0.02, +0.09] | +0.01 [−0.04, +0.06] | −0.10 [−0.15, −0.06] | +0.03 [+0.01, +0.06] |
| ETHUSDT | +0.02 [−0.03, +0.06] | +0.00 [−0.03, +0.04] | −0.09 [−0.12, −0.05] | +0.02 [−0.00, +0.05] |
| SOLUSDT | +0.19 [+0.13, +0.25] | +0.16 [+0.11, +0.21] | +0.09 [+0.07, +0.12] | +0.03 [−0.01, +0.07] |
| BNBUSDT | +0.17 [+0.11, +0.24] | +0.13 [+0.06, +0.20] | +0.05 [−0.03, +0.14] | +0.04 [+0.01, +0.08] |
| LINKUSDT | +0.34 [+0.21, +0.48] | +0.30 [+0.16, +0.43] | +0.26 [+0.11, +0.41] | +0.10 [+0.02, +0.19] |
| LTCUSDT | +0.28 [+0.18, +0.39] | +0.21 [+0.11, +0.30] | +0.08 [+0.02, +0.15] | +0.16 [+0.09, +0.22] |
| DOGEUSDT | +0.22 [+0.12, +0.32] | +0.17 [+0.09, +0.26] | +0.08 [+0.04, +0.12] | +0.14 [+0.07, +0.21] |
| XRPUSDT | +0.28 [+0.11, +0.45] | +0.21 [+0.09, +0.33] | +0.09 [+0.02, +0.16] | +0.19 [+0.09, +0.28] |
| ADAUSDT | +0.50 [+0.25, +0.76] | +0.40 [+0.17, +0.64] | +0.20 [+0.10, +0.30] | +0.09 [−0.08, +0.26] |

* On **BTC and ETH**, new-level and revealed-level fills are indistinguishable at
  L ≤ 5 ms, and new-level fills are worse at 50 ms. The H22 gain over random
  orders on these two contracts comes with posting just after a touch move,
  whichever kind. It is not specific to new levels.
* On the other seven contracts, new-level fills beat revealed-level fills by
  0.13–0.40 bps at L = 5 ms. The advantage shrinks with latency on all seven,
  by 25% (LINK) to 71% (LTC) from 1 to 50 ms. This is the pattern queue priority
  would produce,
  but the direction of the preceding move also differs between the two
  strategies. We cannot attribute the gap to priority alone.
* Because the paired means are additive, the new − random gain of H22 splits
  exactly into revealed − random (H25) plus new − revealed. On the large-tick
  contracts the two parts are of similar size (e.g. ADA: 0.17 + 0.40 = 0.57).

## F. Where the markout comes from (exploratory)

Markout by horizon τ, proportional model, L = 5 ms
([fig4](../reports/phase5/fig4_markout_curves.png), all symbols in `summary_by_cell.csv`):

| symbol | strategy | τ = 0 | 100 ms | 1 s | 5 s | 30 s |
|---|---|---|---|---|---|---|
| BTCUSDT | random | −0.02 | −0.38 | −0.59 | −0.77 | −0.83 |
| BTCUSDT | new level | +0.02 | −0.38 | −0.51 | −0.56 | −0.62 |
| BTCUSDT | revealed level | −0.02 | −0.27 | −0.52 | −0.68 | −0.80 |
| SOLUSDT | random | −0.16 | −0.70 | −0.85 | −0.93 | −0.95 |
| SOLUSDT | new level | −0.09 | −0.51 | −0.59 | −0.64 | −0.61 |
| SOLUSDT | revealed level | −0.12 | −0.58 | −0.76 | −0.85 | −0.89 |
| XRPUSDT | random | −0.22 | −0.84 | −0.99 | −1.10 | −1.18 |
| XRPUSDT | new level | +0.28 | −0.42 | −0.61 | −0.72 | −0.77 |
| XRPUSDT | revealed level | +0.09 | −0.61 | −0.83 | −0.87 | −0.80 |
| ADAUSDT | random | −0.39 | −1.27 | −1.33 | −1.30 | −1.32 |
| ADAUSDT | new level | +0.46 | −0.62 | −0.76 | −1.00 | −0.86 |
| ADAUSDT | revealed level | +0.38 | −0.84 | −1.17 | −1.40 | −1.38 |

The simulator records why each order filled: the queue ahead was depleted, a
trade went through our price, or the opposite touch reached our price. For
**queue-depletion** fills (`fill_reasons_exploratory.csv`, proportional model):

| symbol | share of fills: new / random | τ = 0: new / random | 1 s: new / random |
|---|---|---|---|
| BTCUSDT | 0.61 / 0.83 | +0.00 / −0.02 | −0.44 / −0.57 |
| ETHUSDT | 0.61 / 0.79 | −0.01 / −0.03 | −0.52 / −0.67 |
| SOLUSDT | 0.53 / 0.53 | +0.01 / −0.08 | −0.53 / −0.80 |
| BNBUSDT | 0.66 / 0.59 | +0.05 / −0.03 | −0.46 / −0.75 |
| LINKUSDT | 0.66 / 0.57 | +0.22 / +0.01 | −0.49 / −0.94 |
| LTCUSDT | 0.79 / 0.63 | +0.28 / +0.01 | −0.59 / −0.98 |
| DOGEUSDT | 0.77 / 0.64 | +0.28 / −0.01 | −0.55 / −0.95 |
| XRPUSDT | 0.88 / 0.79 | +0.40 / −0.08 | −0.54 / −0.95 |
| ADAUSDT | 0.84 / 0.66 | +0.68 / +0.03 | −0.67 / −1.26 |

* On the large-tick contracts, new-level orders are often filled while their
  level is still standing. At the moment of the fill the mid is still half a
  spread away, which gives a positive τ = 0 markout (ADA +0.68 bps on average,
  against a 1.42 bps half spread). This is what queue priority buys.
  Random orders, filled at the back of the queue, are filled mostly as the
  level breaks (τ = 0 ≈ 0).
* By 1 s the mid has moved against these fills by more than the half spread
  they captured. Even these best-case fills lose 0.44–0.67 bps at 1 s on every
  contract. This is why H23 fails.
* After the fill, the markout keeps falling for random orders until about 5 s.
  For new-level orders it falls less (BTC) or partly recovers by 30 s (SOL,
  ADA). Means at 5–30 s are noisier.

## G. Ten-second rest (secondary, descriptive)

L = 5 ms, proportional model, new level vs random (`secondary_rest_10s.csv`):

| symbol | fill rate: new / random | 1 s markout: new / random | new − random | 30 s markout: new / random |
|---|---|---|---|---|
| BTCUSDT | 0.56 / 0.63 | −0.58 / −0.44 | −0.14 [−0.18, −0.10] | −0.66 / −0.66 |
| ETHUSDT | 0.58 / 0.63 | −0.63 / −0.53 | −0.10 [−0.13, −0.06] | −0.66 / −0.73 |
| SOLUSDT | 0.80 / 0.74 | −0.62 / −0.80 | +0.18 [+0.14, +0.21] | −0.66 / −0.90 |
| BNBUSDT | 0.57 / 0.49 | −0.54 / −0.61 | +0.07 [+0.03, +0.11] | −0.65 / −0.82 |
| LINKUSDT | 0.68 / 0.59 | −0.57 / −0.84 | +0.27 [+0.21, +0.33] | −0.70 / −1.02 |
| LTCUSDT | 0.61 / 0.49 | −0.63 / −0.80 | +0.17 [+0.11, +0.23] | −0.74 / −1.05 |
| DOGEUSDT | 0.62 / 0.47 | −0.58 / −0.77 | +0.19 [+0.15, +0.24] | −0.65 / −1.00 |
| XRPUSDT | 0.55 / 0.41 | −0.44 / −0.54 | +0.10 [+0.02, +0.19] | −0.59 / −0.79 |
| ADAUSDT | 0.58 / 0.37 | −0.62 / −0.99 | +0.37 [+0.25, +0.50] | −0.70 / −1.08 |

With a 10 s rest, BTC and ETH new-level orders are **worse** than random orders
at 1 s (pessimistic model: BTC −0.04 [−0.07, −0.00], ETH −0.00 [−0.02, +0.02]).
The large-tick ranking is unchanged. Every 1 s markout is still negative.
Random orders' 1 s markouts are less negative with a 10 s rest than with 1 s on
every contract, under both models. Fills in the first second are the same orders
under both settings. The extra fills, 1–10 s after arrival, must therefore be
less adversely selected on average. This was not analysed further.

## Summary of hypotheses

| hypothesis | verdict |
|---|---|
| H22 new-level orders beat random orders, every symbol, both models | **supported** (18/18; +0.08 to +0.57 bps). On BTC/ETH the gain is shared by revealed-level orders (exploratory) |
| H23 new-level 1 s markout > 0 for relative tick ≥ 1 bp | **not supported** (0/5; −0.55 to −0.76 bps, proportional) |
| H24 new-level markout falls from L = 1 to 50 ms, more than for random orders | **supported** (decline 9/9, DiD 9/9, both models) |
| H25 revealed-level orders worse than random | **not supported, reversed** (better on 9/9 proportional, 8/9 pessimistic) |

## Caveats and open items

* **Who is simulated.** A participant who reacts to the public feed, at least
  one publication delay (4–6 ms median) behind the exchange. The value of
  *creating* a level, i.e. being the first order in the queue, is not measured.
  The race ratios in section B show how far back such a participant is. An
  order-level (L3) feed or the participant's own order data would be needed.
* **Queue models.** As in Phases 3–4: L1 cannot show cancellations behind us,
  or whether the creating size is one order or many. The two models bound the
  queue position. They give the same verdict on every hypothesis. The only
  per-symbol difference in significance is ADA in H25 (pessimistic: CI contains 0).
* **New vs revealed is not a clean priority test.** The two strategies differ in
  queue position and in the direction of the preceding move relative to the
  order's side (momentum or reversal after a touch move). A comparison that
  holds the move fixed would separate the two. For example: the same side and
  the same move, joining the new level versus the level behind it. It needs
  depth beyond L1 (open item).
* **Latency effects include selection.** Missed orders are not placed, and
  which levels survive depends on L. H24's decline is not a pure queue-length
  effect.
* **Dependence.** Many orders on one day come from the same price moves, and
  new- and revealed-level orders often from the same update (one side's bid
  falls while the other side's ask falls). Uncertainty is taken across days
  (n = 10 per symbol). The nine symbols are not independent markets.
* **Flicker.** On BTC/ETH/SOL many new levels last less than a few
  milliseconds. Whether these are real orders or very short-lived quotes cannot
  be told from L1. Our orders join them only if the level survives until arrival.
* **Fees.** No mean markout at τ ≥ 100 ms is positive in any cell: every
  strategy, latency, queue model and rest time. A maker rebate of ≥ 0.44 bps
  would be needed just to break even at 1 s, before exit costs. That is the
  least negative 1 s markout in this phase, reached by both BTC random and XRP
  new level, 10 s rest, proportional.

Open items found during Phase 5 (also in
[implementation-plan.md](implementation-plan.md)):

* **Separate priority from move direction:** with depth data (levels 2+), compare
  joining a new level with joining the level just behind it after the same move.
* **Why are random orders less adversely selected with a 10 s rest?** Fill
  timing within the rest; not analysed.
* **Publish-delay-free participant:** what a participant who sees matching
  events without δ_pub would get is an upper bound worth estimating. It cannot be
  done honestly with public data, because the creation size is all we see.

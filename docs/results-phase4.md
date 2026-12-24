# Phase 4 results

Produced by `python scripts/run_phase4.py`. Plan and pre-registered hypotheses:
[phase4-plan.md](phase4-plan.md), written before any Phase 4 statistic was
computed. All tables are in [`reports/phase4/`](../reports/phase4/); the SHA-256 of
every input file is in `symbol_day_summary.csv` and the run configuration in
`run_metadata.json`. Re-running from the cache reproduces all CSV files byte for byte.

> **Scope.** Nine Binance USD-M perpetuals, the same ten days as Phase 3 (first
> day of each month, 2023-06 … 2024-03), top of book only. Cross-sectional tests
> have **n = 9 symbols**. Relative tick size moves together with price level,
> liquidity and the trader population, so every cross-sectional result is an
> association, not an effect of the tick size. Passive-order results come from
> the Phase 3 simulator (join the back of the displayed queue at the touch,
> rest 1 s), not from real orders.

## A. Data

| symbol | tick | mean mid | relative tick (bps) | 1-tick spread share | book updates/day | trades/day |
|---|---|---|---|---|---|---|
| BTCUSDT | 0.1 | 35,998 | 0.030 | 98.1% | 16.1 M | 3.20 M |
| ETHUSDT | 0.01 | 2,085 | 0.050 | 97.8% | 12.2 M | 2.32 M |
| SOLUSDT | 0.001 | 54.0 | 0.31 | 84.1% | 6.6 M | 2.14 M |
| BNBUSDT | 0.01 | 269 | 0.39 | 96.2% | 1.9 M | 0.53 M |
| LINKUSDT | 0.001 | 11.1 | 1.08 | 95.1% | 2.4 M | 0.74 M |
| LTCUSDT | 0.01 | 78.6 | 1.31 | 98.2% | 2.5 M | 0.77 M |
| DOGEUSDT | 0.00001 | 0.079 | 1.32 | 97.4% | 2.8 M | 0.92 M |
| XRPUSDT | 0.0001 | 0.561 | 1.81 | 99.6% | 3.3 M | 0.66 M |
| ADAUSDT | 0.0001 | 0.393 | 2.84 | 99.3% | 2.2 M | 0.41 M |

(means over the 10 days; `symbol_summary.csv`, per day in `symbol_day_summary.csv`.)

* The inferred tick never changed within a symbol over the ten days, and
  ≥ 99.999% of quotes lie on its grid on every symbol-day. Off-tick quotes were
  found only for BTCUSDT (1,027 over 10 days) and BNBUSDT (5).
* Exact duplicate bookTicker rows: 1.3 M (BTC), 2.7 M (ETH) and 0.4 M (SOL) over
  10 days, < 30 k for the others. No crossed books, clock inversions or price
  outliers anywhere.
* Every symbol is "large-tick" in the operational sense that the spread is one
  tick most of the time (84–99.6%). The relative tick in bps of price, which
  is the variable we pre-registered, varies about 100-fold.

## B. Imbalance and tick size (H17)

| symbol | OBI corr 100 ms | OBI corr 1 s | OBI corr 5 s | walk-forward R² ridge OBI+OFI, 100 ms | … 5 s |
|---|---|---|---|---|---|
| BTCUSDT | 0.139 | 0.214 | 0.200 | 0.032 | 0.034 |
| ETHUSDT | 0.137 | 0.209 | 0.178 | 0.032 | 0.027 |
| SOLUSDT | 0.132 | 0.148 | 0.103 | 0.022 | 0.009 |
| BNBUSDT | 0.103 | 0.186 | 0.187 | 0.015 | 0.030 |
| LINKUSDT | 0.124 | 0.177 | 0.146 | 0.019 | 0.020 |
| LTCUSDT | 0.114 | 0.183 | 0.178 | 0.013 | 0.037 |
| DOGEUSDT | 0.106 | 0.164 | 0.157 | 0.011 | 0.026 |
| XRPUSDT | 0.104 | 0.187 | 0.202 | 0.012 | 0.037 |
| ADAUSDT | 0.118 | 0.203 | 0.205 | 0.015 | 0.040 |

Pre-registered tests (Spearman across the 9 symbol means, exact one-sided
permutation p-value; secondary: per-day Spearman across symbols, mean [95% CI]
over 10 days):

| test | ρ (symbol means) | p (predicted: > 0) | per-day ρ |
|---|---|---|---|
| rel. tick vs OBI corr, 100 ms | −0.65 | 0.97 | −0.44 [−0.66, −0.21] |
| rel. tick vs OBI corr, 1 s | −0.22 | 0.72 | −0.11 [−0.39, 0.17] |
| rel. tick vs walk-forward R² (OBI+OFI), 100 ms | −0.78 | 0.99 | −0.54 [−0.76, −0.33] (8 test days) |

**H17 not supported.** At 100 ms the association runs the **other way**:
the small-tick contracts (BTC, ETH) are the most predictable from imbalance. At 1 s there is
no clear association. At 5 s the large-tick contracts catch up (ADA, XRP and LTC
have the highest walk-forward R² at 5 s), but this horizon was not part of the
pre-registered test.

Exploratory (added after seeing the result): restricting to 100 ms windows in
which the mid moves, the OBI sign hit rate is also highest for BTC (0.91) and ETH
(0.89), and lowest for SOL (0.73). Spearman with relative tick: −0.18 (p = 0.69).
So the reversal is not only because large-tick mids move less often (moves happen in 1.6%
of 100 ms windows for XRP vs 5.9% for BTC). Relative tick in bps of price
appears to be a poor measure of "tickness" in this cross-section. The most
active contracts are the most predictable at short horizons.

![tick vs predictability](../reports/phase4/fig1_tick_vs_predictability.png)

## C. Maker economics and tick size (H18, H19)

| symbol | half spread (bps) | fill rate (pess. / prop.) | markout τ = 1 s (pess. / prop.) | markout τ = 5 s (pess. / prop.) |
|---|---|---|---|---|
| BTCUSDT | 0.015 | 15.4% / 17.7% | −0.68 / −0.59 | −0.85 / −0.77 |
| ETHUSDT | 0.026 | 16.1% / 17.4% | −0.75 / −0.69 | −0.90 / −0.84 |
| SOLUSDT | 0.16 | 34.3% / 35.1% | −0.88 / −0.85 | −0.96 / −0.93 |
| BNBUSDT | 0.19 | 10.1% / 10.4% | −0.80 / −0.78 | −0.95 / −0.93 |
| LINKUSDT | 0.54 | 17.5% / 17.9% | −1.03 / −0.99 | −1.14 / −1.11 |
| LTCUSDT | 0.66 | 12.1% / 12.4% | −1.07 / −1.04 | −1.20 / −1.17 |
| DOGEUSDT | 0.66 | 12.7% / 12.9% | −1.03 / −1.00 | −1.14 / −1.11 |
| XRPUSDT | 0.90 | 6.6% / 6.9% | −1.07 / −0.99 | −1.17 / −1.10 |
| ADAUSDT | 1.42 | 7.4% / 7.6% | −1.38 / −1.33 | −1.34 / −1.30 |

(L = 5 ms; markouts in bps, measured from the fill price, so they already include
the half spread earned. The BTCUSDT row reproduces Phase 3 exactly.)

| test | ρ | p | per-day ρ |
|---|---|---|---|
| rel. tick vs markout 1 s, pessimistic (predicted > 0) | −0.93 | 1.00 | −0.91 [−0.96, −0.87] |
| rel. tick vs markout 1 s, proportional (predicted > 0) | −0.87 | 1.00 | −0.89 [−0.95, −0.83] |
| rel. tick vs queue / median trade size (predicted > 0) | −0.10 | 0.61 | −0.15 [−0.23, −0.08] |
| rel. tick vs fill rate, pessimistic (predicted < 0) | −0.68 | **0.025** | −0.64 [−0.73, −0.54], 10/10 days |

* **H18 not supported, and reversed.** Markouts get **worse** with relative tick
  size in every day's cross-section. The only symbol with relative tick ≥ 2 bps
  (ADAUSDT) has a 1 s markout of −1.33 [−1.48, −1.18] bps (proportional),
  clearly negative, although its half spread is 1.42 bps. A fill at the back
  of a large-tick queue arrives mostly when the level is about to break. At
  τ = 0 ADA fills are already at −0.86 / −0.40 bps (pess. / prop.), against
  −0.04 / −0.02 for BTC.
* **H19 partly supported.** The fill rate falls with relative tick size, as
  predicted. The pre-registered queue measure (median touch size / median
  individual trade size) shows no association. BTC and ETH have
  queues ≈ 840–960× their median trade because their median trade is tiny.
  Exploratory, with a different normaliser: queue at the touch in **seconds of
  one-sided traded volume** rises clearly with relative tick (BTC 5 s, SOL 1 s,
  XRP 15 s, ADA 24 s; ρ = 0.83, p = 0.004).
* Exploratory: even fills from the **shortest** within-day tercile of queue at
  join lose money on every symbol (1 s markout −0.49 bps for BTC to −1.24 for
  ADA, proportional). Joining the back of the queue at a random time never
  pays here. Being early in the queue, which matters most in large-tick markets,
  is not something this simulator can represent (open item).

![tick vs markouts](../reports/phase4/fig2_tick_vs_markouts.png)
![tick vs queues](../reports/phase4/fig3_tick_vs_queues.png)
![markout curves](../reports/phase4/fig4_markout_curves.png)

## D. Imbalance vs queue length in fill quality (H20, open item #33)

Per symbol-day OLS of the 1 s markout of each fill on side·OBI,
log(Q₀ / median trade size), a side dummy and a constant. Mean coefficient over
10 days [95% CI] (`markout_regression_summary.csv`):

| symbol | side·OBI (pess.) | side·OBI (prop.) | log queue (pess.) | log queue (prop.) |
|---|---|---|---|---|
| BTCUSDT | **−0.131** [−0.191, −0.071] | **−0.142** [−0.196, −0.087] | −0.045 [−0.052, −0.039] | −0.028 [−0.035, −0.022] |
| ETHUSDT | −0.058 [−0.099, −0.017] | −0.062 [−0.095, −0.029] | −0.044 [−0.049, −0.039] | −0.036 [−0.041, −0.031] |
| SOLUSDT | 0.187 [0.138, 0.236] | 0.183 [0.137, 0.230] | −0.111 [−0.137, −0.084] | −0.107 [−0.131, −0.083] |
| BNBUSDT | 0.036 [−0.013, 0.086] | 0.040 [−0.010, 0.090] | −0.066 [−0.081, −0.052] | −0.065 [−0.080, −0.050] |
| LINKUSDT | 0.114 [0.029, 0.199] | 0.112 [0.027, 0.196] | −0.106 [−0.142, −0.071] | −0.106 [−0.139, −0.072] |
| LTCUSDT | 0.066 [0.018, 0.113] | 0.065 [0.021, 0.110] | −0.109 [−0.144, −0.073] | −0.109 [−0.143, −0.076] |
| DOGEUSDT | 0.064 [0.023, 0.106] | 0.072 [0.034, 0.111] | −0.117 [−0.138, −0.095] | −0.120 [−0.141, −0.099] |
| XRPUSDT | 0.143 [0.043, 0.243] | 0.108 [0.012, 0.204] | −0.147 [−0.191, −0.103] | −0.146 [−0.187, −0.104] |
| ADAUSDT | 0.230 [0.119, 0.340] | 0.247 [0.139, 0.354] | −0.156 [−0.201, −0.112] | −0.162 [−0.211, −0.113] |

**H20: first part not supported, second part supported.** For BTCUSDT the
side·OBI coefficient stays negative after controlling for queue length (CI
below 0 under both models), and the queue coefficient is negative as predicted.
A rough decomposition of the BTC favourable-minus-unfavourable gap in 1 s
markouts (−0.25 / −0.22 bps, pess. / prop.) with these coefficients attributes
≈ −0.16 / −0.17 bps to imbalance and ≈ −0.10 / −0.06 bps to queue length.

> **Correction to Phase 3.** [results-phase3.md](results-phase3.md) said that
> "most of the reversal is the queue-length effect", based on a tercile split.
> The regression here suggests the opposite for BTCUSDT: queue length accounts
> for roughly 25–40% of the gap, and imbalance itself for the rest. The Phase 3 text has
> been amended to point here.

Across symbols the sign of the imbalance coefficient flips. It is negative for the two
smallest-tick contracts (BTC, ETH), and positive for SOL, LINK, LTC, DOGE,
XRP and ADA (CIs above 0); BNB is not distinguishable from 0. On the larger-tick
contracts, once queue length is held fixed, quoting on the side that imbalance
favours does give better fills. Longer queues mean worse fills on every symbol.
These regressions are descriptive (in-sample, per day). They do not make
the fills profitable: every symbol's mean markout is below −0.5 bps.

![regression](../reports/phase4/fig5_markout_regression.png)

## E. Trade-id gaps (H21, open item #35)

| | missing trade ids (10 days) | inside an aggTrades id range | share |
|---|---|---|---|
| BTCUSDT | 12,352 | 5,584 | 45% |
| ETHUSDT | 5,358 | 2,545 | 47% |
| SOLUSDT | 4,649 | 1,710 | 37% |
| LTCUSDT | 2,300 | 1,010 | 44% |
| others (5 symbols) | 2,877 | 935 | 32% |
| **all** | **27,536** | **11,784** | **43%** |

(`trade_id_coverage_summary.csv`.)

* **H21, first part, not supported**: only 43% of the missing ids fall inside an
  aggTrades range (pre-registered threshold 99%).
* The data still clarify what the gaps are. aggTrades' own ids are
  contiguous on every symbol-day (no gaps). For every aggregate whose id range
  lies inside the `trades` file's span (≈ 35.3 M aggregates in total), the
  aggregate quantity equals the summed quantity of the trades present in its
  range (0 mismatches), including ranges that contain missing ids. Both
  archives therefore agree on traded volume. The missing ids carry **no volume
  visible in either archive**: they look like skipped ids, not lost trades. We cannot tell
  whether they correspond to executions that Binance does not publish.
* **H21, second part, supported**: simulating BTCUSDT with aggTrades instead of
  trades changes the 1 s markout by +0.0004 [−0.0002, 0.0011] bps (pessimistic)
  and +0.0022 [0.0013, 0.0031] bps (proportional), far below 0.05 bps. Fill rates
  rise by 0.09 / 0.16 percentage points, because an aggregate is matched as one event.

## Summary of hypotheses

| hypothesis | verdict |
|---|---|
| H17 OBI predicts better for larger relative tick | **not supported**; at 100 ms the association is reversed (ρ = −0.65) |
| H18 maker markouts improve with relative tick; positive for ≥ 2 bps | **not supported, reversed** (ρ = −0.93 / −0.87); ADA −1.33 bps |
| H19 queue/trade rises and fill rate falls with relative tick | fill rate: supported (p = 0.025); queue / median trade: not supported |
| H20 BTC: imbalance coefficient not negative given queue; queue coefficient negative | first part not supported (−0.13 to −0.14); second part supported |
| H21 ≥ 99% of trade-id gaps covered by aggTrades; aggTrades simulation changes BTC markout < 0.05 bps | first part not supported (43%), but the gaps carry no volume; second part supported |

## Caveats and open items

* **n = 9**, chosen for liquidity and tick range, not at random; relative tick
  size is confounded with price level, activity and participants.
* The simulator joins at the **back** of the displayed queue at a random time.
  It cannot measure the value of queue priority (joining a new price level first),
  which is the main source of maker profit in large-tick markets. A test needs
  level-creation events and order-level data, which the L1 archive does not
  have (open item).
* The pre-registered queue normaliser (median individual trade) is dominated
  by differences in trade-size distributions. The seconds-of-volume measure is
  exploratory.
* The H17 counter-result rests on Pearson correlations and R² at fixed horizons.
  The exploratory hit rate conditional on a move points the same way, but other
  definitions (e.g. probability of the next mid move) were not computed.
* Fees: break-even maker fees are below −0.5 bps (a rebate) on every symbol, the
  same conclusion as Phase 3. Binance's fee schedule is still unverified.

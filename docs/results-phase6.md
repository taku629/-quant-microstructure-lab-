# Phase 6 results

Produced by `python scripts/run_phase6.py`. Plan and pre-registered hypotheses:
[phase6-plan.md](phase6-plan.md), written before any Phase 6 statistic was
computed. All tables are in [`reports/phase6/`](../reports/phase6/); the SHA-256 of
every input file is in `symbol_day_inputs.csv` and the run configuration in
`run_metadata.json`. Re-running reproduces all CSV files byte for byte (checked).
Files whose name ends in `_exploratory` hold analyses that were **not**
pre-registered.

> **Scope.** Nine Binance USD-M perpetuals and the spot pairs of the same name
> (USDT-quoted), first day of each month 2023-06 … 2024-03. Spot is seen only
> through its trades: the archive has no spot quotes. Exchange-clock results
> (part B) say which market moves first. Observation-clock results (part C)
> assume spot trades become visible δ_s after their trade time; δ_s is not in
> the data. All uncertainty is mean ± 1.96 s.e. across days (10 per symbol, or
> 8 walk-forward test days).

## A. Data

| symbol | perp rel. tick (bps) | spot rel. tick (bps) | spot share of quote volume | spot trades/day | perp trades/day | 10 ms bins with a price change: spot / perp |
|---|---|---|---|---|---|---|
| BTCUSDT | 0.03 | 0.003 | 11% | 1,164,970 | 3,199,760 | 2.38% / 3.95% |
| ETHUSDT | 0.05 | 0.05 | 12% | 604,570 | 2,316,030 | 1.40% / 2.68% |
| SOLUSDT | 0.31 | 3.08 | 14% | 497,759 | 2,136,880 | 0.89% / 3.43% |
| BNBUSDT | 0.39 | 3.86 | 34% | 193,464 | 526,785 | 0.49% / 0.78% |
| LINKUSDT | 1.08 | 1.08 | 15% | 162,109 | 741,983 | 0.43% / 1.07% |
| LTCUSDT | 1.31 | 1.31 | 15% | 182,484 | 774,063 | 0.46% / 1.03% |
| DOGEUSDT | 1.32 | 1.31 | 16% | 240,707 | 918,593 | 0.55% / 1.11% |
| XRPUSDT | 1.81 | 1.81 | 25% | 189,108 | 658,574 | 0.41% / 0.88% |
| ADAUSDT | 2.84 | 2.84 | 15% | 109,010 | 412,212 | 0.23% / 0.53% |

(Means over 10 days; `symbol_summary.csv`. Volume share = spot / (spot + perpetual)
quote volume.)

* 33.4 M spot trades over 90 symbol-days: no missing values, duplicate ids, id
  gaps or time inversions. Every spot price lies on the inferred tick grid.
* The perpetual has 2.7–4.6 times as many trades as spot and 2–8 times its
  quote volume.
* Spot ticks equal the perpetual's except BTC (10× finer), SOL and BNB (10×
  coarser: about 3–4 bps).
* **BTCFDUSD** carried 5% of BTC spot quote volume (USDT + FDUSD pairs) on
  2023-09-01 and 47–70% from 2023-10-01. BTCUSDT alone therefore understates BTC
  spot activity in the second half of the panel (see C).

## B. Which market moves first? (exchange clocks, H28)

Log lead-lag ratio of 10 ms trade-price returns, perpetual vs spot; > 0 means
perpetual moves are followed by spot moves more than the reverse
([fig1](../reports/phase6/fig1_ccf_returns.png),
[fig2](../reports/phase6/fig2_lead_lag_ratio.png), `leadlag_summary.csv`):

| symbol | returns, lags 10 ms – 1 s (primary) | returns, lags 20 ms – 1 s | signed volume, lags 10 ms – 1 s | corr. at lag 0, returns |
|---|---|---|---|---|
| BTCUSDT | +1.41 [+0.97, +1.85] | +0.85 [+0.47, +1.23] | +2.14 [+1.87, +2.40] | 0.091 |
| ETHUSDT | +1.28 [+0.87, +1.69] | +0.79 [+0.53, +1.04] | +2.02 [+1.62, +2.42] | 0.099 |
| SOLUSDT | +0.65 [+0.32, +0.97] | +0.35 [+0.04, +0.66] | +0.06 [−0.67, +0.79] | 0.084 |
| BNBUSDT | −0.03 [−0.50, +0.44] | −0.26 [−0.63, +0.11] | −0.74 [−1.53, +0.05] | 0.024 |
| LINKUSDT | +0.71 [+0.39, +1.02] | +0.65 [+0.42, +0.88] | −0.16 [−0.61, +0.30] | 0.100 |
| LTCUSDT | +0.86 [+0.53, +1.19] | +0.59 [+0.32, +0.86] | −0.30 [−0.95, +0.34] | 0.060 |
| DOGEUSDT | +1.08 [+0.43, +1.73] | +0.51 [−0.08, +1.11] | +0.87 [−0.01, +1.76] | 0.069 |
| XRPUSDT | +0.74 [+0.34, +1.15] | +0.35 [+0.02, +0.68] | −0.02 [−0.70, +0.67] | 0.025 |
| ADAUSDT | +0.09 [−0.23, +0.41] | +0.29 [+0.07, +0.50] | −1.28 [−2.18, −0.39] | 0.034 |

**H28 — not supported (7 of 9).** The perpetual leads on seven contracts. On
BNB and ADA the interval contains 0. BTC and ETH show the strongest leadership,
which also holds for signed volume. In **trading activity** (signed volume),
ADA's spot trades come first (−1.28) and the other contracts are mixed. With
lags from 20 ms, BNB, XRP and ADA all have spot-first signed volume
(−1.3 to −1.5, CIs below 0). Almost all of the correlation lies within ±50 ms
(fig1). That range holds 87–95% of the squared mean cross-correlation for
returns and at least 98% for signed volume. Beyond ±100 ms no lag exceeds 0.02
in absolute value.

![cross-correlation, 10 ms](../reports/phase6/fig1_ccf_returns.png)

![lead-lag ratio](../reports/phase6/fig2_lead_lag_ratio.png)

### Exploratory: the 1 ms picture

The lags above are dominated by the ±10 ms bins, where an offset between the two
engines' clocks would matter most. The 10 ms peak moved from +10 ms to 0 ms on
seven contracts between 2023-11-01 and 2023-12-01 (`leadlag_daily.csv`). We
therefore recomputed the cross-correlations at **1 ms** resolution, the
resolution of the timestamps, for lags up to ±30 ms. This uses an exact sparse
estimator, `qml.leadlag.sparse_cross_correlation`, tested against the dense one.
The period split at 2023-12 was chosen after seeing this, so everything here is
exploratory ([fig5](../reports/phase6/fig5_ccf_1ms_signed_volume.png),
`ccf_1ms_by_period_exploratory.csv`, `leadlag_1ms_daily_exploratory.csv`).

* Before 2023-12 the signed-volume cross-correlation is **bimodal**, with little
  at lag 0 (0.004–0.014 against peaks of 0.03–0.08). One peak sits at
  **+6 to +8 ms**: perpetual trades followed by spot trades in the same
  direction. On seven contracts the other sits at **−7 to −9 ms**: spot first.
  This is the pattern of cross-venue arbitrage reacting to each venue in turn.
  BTC and ETH have essentially only the perpetual-first peak. Their spot-first
  side peaks at −2 to −3 ms at a quarter of the height.
* From 2023-12 the perpetual-first peak is at **+3 to +5 ms** on every contract.
  The spot-first peak is at **−5 to −7 ms** on six contracts. SOL no longer
  has one. Cross-venue reactions became 2–4 ms faster between the November and
  December panel days, on all contracts at once. Lag 0 also grew
  (0.02–0.05).
* **Clock offset.** If reactions take the same time in both directions, the
  offset between the engines' clocks is the midpoint of the two peaks. On the
  contracts with two clear peaks, it is −1 to 0 ms before 2023-12 (seven
  contracts) and −1.5 to −1 ms after (six). That is small compared with
  δ_s = 10 ms. If the two directions differ in speed, the offset is not
  identified.
* Share of the squared 1 ms correlation over lags −30 … +30 ms that lies at
  positive (perpetual-first) lags. Returns, mean of daily shares, before / from
  2023-12:
  BTC 0.77 / 0.88, ETH 0.69 / 0.86, SOL 0.56 / 0.83, DOGE 0.79 / 0.75,
  ADA 0.49 / 0.51, BNB 0.65 / 0.43. For signed volume it is about 0.9 on BTC
  and ETH and 0.3 on ADA in both periods.
* The 10 ms LLR for returns rose from 2023-12 on BTC (1.21 → 1.72), ETH
  (1.04 → 1.64) and SOL (0.32 → 1.14). It fell on XRP (1.10 → 0.21) and BNB
  (0.32 → −0.55) (`leadlag_by_period_exploratory.csv`; 6 and 4 days).

![cross-correlation, 1 ms, by period](../reports/phase6/fig5_ccf_1ms_signed_volume.png)

## C. Does spot information help forecast the perpetual? (observation clock, H26, H27)

Walk-forward OOS R² gain from adding spot features to Phase 4's `full` ridge
model, 100 ms horizon, by assumed spot delay δ_s, in units of 10⁻³
([fig3](../reports/phase6/fig3_r2_gain_vs_spot_delay.png), `gain_by_delta.csv`):

| symbol | R² of `full` | δ_s = 0 | 5 ms | **10 ms** [95% CI] | 20 ms | 50 ms | 100 ms |
|---|---|---|---|---|---|---|---|
| BTCUSDT | 43.5 | +12.6 | +7.5 | **+5.8** [+2.1, +9.4] | +3.3 | +1.8 | +1.9 |
| ETHUSDT | 26.9 | +13.4 | +8.9 | **+7.9** [+3.3, +12.4] | +5.2 | −0.5 | −0.1 |
| SOLUSDT | 20.3 | +5.2 | +3.1 | **+1.5** [+0.1, +2.8] | +0.6 | −0.0 | −0.2 |
| BNBUSDT | 12.7 | +3.3 | +1.7 | +0.9 [−0.6, +2.3] | +0.2 | +0.1 | −0.1 |
| LINKUSDT | 19.7 | +3.3 | +1.5 | +0.8 [−0.5, +2.0] | +0.7 | +0.2 | +0.3 |
| LTCUSDT | 13.8 | +2.8 | +1.6 | +0.6 [−0.4, +1.6] | +0.2 | −0.0 | −0.1 |
| DOGEUSDT | 9.9 | +4.1 | +1.9 | **+1.1** [+0.2, +2.0] | +0.8 | +0.2 | +0.1 |
| XRPUSDT | 10.5 | +3.7 | +2.5 | +1.5 [−0.4, +3.5] | +1.0 | +0.7 | +0.8 |
| ADAUSDT | 15.4 | +2.7 | +1.8 | **+1.1** [+0.4, +1.8] | +0.6 | +0.4 | +0.4 |

**Check (pre-registered).** The `full` model reproduces Phase 4 on all 288
symbol × test-day × horizon cells: the largest |ΔR²| is 5.0 × 10⁻⁸, which is the
6-digit rounding of the Phase 4 CSV. α is identical everywhere
(`check_full_vs_phase4.csv`).

**H26 — not supported (5 of 9).** At δ_s = 10 ms, spot features help on BTC,
ETH, SOL, DOGE and ADA. On BNB, LINK, LTC and XRP the interval contains 0.
With no delay (δ_s = 0, which no participant achieves) the gain is positive
on all nine contracts and large relative to the base model. It is
+12.6 × 10⁻³ on a base of 43.5 × 10⁻³ for BTC, +13.4 on 26.9 for ETH, and
+2.7 to +5.2 on bases of 10 to 20 elsewhere.

**H27 — supported (8 of 9).** Gain at δ_s = 100 ms minus gain at δ_s = 0 has
its CI below 0 on every symbol except LINK (−2.9 [−6.3, +0.4] × 10⁻³). Most of the
spot information that helps at 100 ms is gone after 10–20 ms. At δ_s = 20 ms,
BTC keeps 26% of its δ_s = 0 gain and ETH 39%. At δ_s = 50 ms the interval
contains 0 on eight of nine contracts (ADA: +0.4 [+0.1, +0.6]). That is the
same time scale as the cross-venue reactions in part B.

![R² gain vs spot delay](../reports/phase6/fig3_r2_gain_vs_spot_delay.png)

Longer horizons, δ_s = 10 ms (× 10⁻³; `gain_by_delta.csv`):

| symbol | 500 ms | 1 s | 5 s |
|---|---|---|---|
| BTCUSDT | +1.7 [−1.2, +4.6] | +1.7 [+0.1, +3.3] | −2.6 [−6.8, +1.5] |
| ETHUSDT | +3.4 [+0.2, +6.6] | +2.5 [−0.2, +5.3] | −6.5 [−16.9, +3.9] |
| SOLUSDT | +1.1 [+0.4, +1.9] | +0.5 [−1.4, +2.4] | −0.9 [−2.5, +0.7] |
| BNBUSDT | +0.4 [+0.0, +0.8] | +0.0 [−0.6, +0.7] | −0.9 [−1.9, +0.2] |
| LINKUSDT | +0.3 [−1.1, +1.7] | −0.2 [−1.9, +1.5] | −1.2 [−3.4, +1.0] |
| LTCUSDT | +0.9 [−0.6, +2.4] | +1.2 [−0.0, +2.4] | +0.0 [−2.1, +2.1] |
| DOGEUSDT | +1.0 [−0.2, +2.3] | +1.0 [+0.2, +1.7] | +0.5 [−1.0, +2.1] |
| XRPUSDT | +2.3 [−0.7, +5.2] | +4.2 [−0.1, +8.5] | −0.6 [−2.7, +1.5] |
| ADAUSDT | +1.1 [+0.0, +2.2] | +0.8 [−0.8, +2.3] | +0.4 [−4.9, +5.6] |

At 5 s the spot features make out-of-sample forecasts **worse** on six
contracts, none significantly. The validation-chosen ridge penalty evidently
does not remove the noise they add at this horizon. The picture is the same
for every δ_s. Only SOL at δ_s = 100 ms has an interval that excludes 0:
−1.3 [−2.6, −0.0] (`gain_by_delta.csv`).

**Explanation vs prediction** (Phase 1 rule; mean daily correlation with the
perpetual's mid return, δ_s = 10 ms, `contemp_vs_pred_summary.csv`):

| symbol | spot flow, same 100 ms | spot flow, next 100 ms | perpetual flow, same 100 ms | perpetual flow, next 100 ms | spot flow, same 1 s | spot flow, next 1 s |
|---|---|---|---|---|---|---|
| BTCUSDT | 0.14 | 0.056 | 0.19 | 0.075 | 0.25 | 0.064 |
| ETHUSDT | 0.18 | 0.063 | 0.24 | 0.081 | 0.27 | 0.055 |
| SOLUSDT | 0.23 | 0.056 | 0.42 | 0.090 | 0.33 | 0.032 |
| BNBUSDT | 0.10 | 0.030 | 0.32 | 0.069 | 0.16 | 0.040 |
| LINKUSDT | 0.28 | 0.063 | 0.42 | 0.079 | 0.38 | 0.051 |
| LTCUSDT | 0.22 | 0.050 | 0.38 | 0.065 | 0.29 | 0.038 |
| DOGEUSDT | 0.25 | 0.055 | 0.36 | 0.065 | 0.33 | 0.041 |
| XRPUSDT | 0.17 | 0.040 | 0.26 | 0.047 | 0.25 | 0.047 |
| ADAUSDT | 0.19 | 0.042 | 0.34 | 0.055 | 0.29 | 0.040 |

Spot order flow is clearly associated with the perpetual's move **in the same
window** (0.10–0.38) and much more weakly with the next one (0.03–0.06). Most of
what spot flow "explains" has already happened in the perpetual by the time
the flow is observed. The same holds, at higher levels, for the perpetual's own
flow.

**Secondary: BTC with BTCFDUSD** (`secondary_btc_fdusd.csv`). Pooling
BTCFDUSD's trades into the spot flow features changes the 100 ms gain at
δ_s = 10 ms from +5.8 [+2.1, +9.4] to +6.6 [+3.1, +10.0] × 10⁻³. At 1 s it goes
from +1.7 [+0.1, +3.3] to +2.4 [+0.9, +3.9]. The FDUSD pair adds a little and
changes no conclusion.

**Exploratory: by period** (`gain_by_period_exploratory.csv`; 4 test days per
period, so the intervals there are wide). The 100 ms gain at δ_s = 10 ms fell after
2023-12 on eight of nine contracts. Examples: BTC +8.0 → +3.6, ETH +11.2 → +4.6,
SOL +2.4 → +0.5 and XRP +3.1 → −0.0 × 10⁻³. DOGE is the exception
(+0.1 → +2.0). This is consistent with the faster cross-venue reactions in part B: with a
fixed δ_s, less of the spot information is left by the time it is seen.

## D. Spot flow and passive perpetual orders (H29)

The Phase 4 random orders (both sides every second, L = 5 ms, rest 1 s), split by
the sign of the previous second's spot signed volume (δ_s = 10 ms). "With" is a
bid while spot buyers dominate, or an ask while spot sellers dominate. Each
decision time with spot flow contributes one "with" and one "against" order, so
the comparison is paired by construction
([fig4](../reports/phase6/fig4_maker_by_spot_flow.png),
`maker_summary.csv`, `h29_against_minus_with.csv`; proportional model unless
stated). Markouts are in bps of the fill price, per filled order, as in Phase 4:

| symbol | share of orders: with / against / none | fill rate: with / against | 1 s markout: with / against | against − with, pessimistic | against − with, proportional |
|---|---|---|---|---|---|
| BTCUSDT | 0.47 / 0.47 / 0.07 | 0.148 / 0.217 | −0.61 / −0.58 | +0.05 [+0.03, +0.06] | +0.04 [+0.02, +0.05] |
| ETHUSDT | 0.37 / 0.37 / 0.26 | 0.162 / 0.221 | −0.71 / −0.69 | +0.03 [+0.01, +0.05] | +0.02 [+0.00, +0.04] |
| SOLUSDT | 0.28 / 0.28 / 0.44 | 0.379 / 0.417 | −0.79 / −0.88 | −0.08 [−0.12, −0.04] | −0.09 [−0.13, −0.05] |
| BNBUSDT | 0.30 / 0.30 / 0.40 | 0.103 / 0.131 | −0.75 / −0.81 | −0.05 [−0.08, −0.02] | −0.06 [−0.09, −0.02] |
| LINKUSDT | 0.16 / 0.16 / 0.67 | 0.205 / 0.255 | −0.86 / −0.99 | −0.13 [−0.19, −0.07] | −0.14 [−0.20, −0.07] |
| LTCUSDT | 0.22 / 0.22 / 0.57 | 0.135 / 0.170 | −0.99 / −1.03 | −0.03 [−0.08, +0.03] | −0.03 [−0.08, +0.02] |
| DOGEUSDT | 0.18 / 0.18 / 0.64 | 0.145 / 0.181 | −0.92 / −1.01 | −0.08 [−0.15, −0.02] | −0.09 [−0.16, −0.02] |
| XRPUSDT | 0.25 / 0.25 / 0.50 | 0.069 / 0.096 | −0.94 / −0.97 | −0.02 [−0.07, +0.02] | −0.03 [−0.07, +0.01] |
| ADAUSDT | 0.15 / 0.15 / 0.70 | 0.084 / 0.112 | −1.15 / −1.34 | −0.19 [−0.38, −0.01] | −0.19 [−0.38, −0.01] |

**H29 — not supported (10 of 18).** Orders against the spot flow lose more on
SOL, BNB, LINK, DOGE and ADA under both models. On LTC and XRP the difference is
not significant. On **BTC and ETH it is reversed**: orders against the spot flow
lose *less*. On every contract, orders against the spot flow are filled more
often (+2.6 to +6.9 percentage points; `h29_against_minus_with.csv`). Every
group's markout is negative.

![maker markouts by spot flow](../reports/phase6/fig4_maker_by_spot_flow.png)

**Exploratory: holding queue length and imbalance fixed**
(`maker_regression_summary_exploratory.csv`). The Phase 4 regression of a
fill's 1 s markout on side·OBI, log queue and side gets one more term:
side · sign(spot flow) (+1 with, −1 against, 0 none). The coefficient (mean of
daily OLS, proportional model) is +0.005 [+0.000, +0.010] on BTC and
+0.009 [−0.002, +0.020] on ETH. On the other seven contracts it is
+0.02 to +0.09. Their CIs exclude 0, except that LTC's lower end is 0.000.
Under the pessimistic model the XRP and LTC intervals contain 0. Holding queue
length and OBI fixed, "with spot flow" is never worse, so on BTC and ETH the
raw reversal must come from differences in imbalance or queue length between
the two groups. On these two contracts, fills with favourable imbalance have
worse markouts (side·OBI −0.14 and −0.06) and longer queues predict worse
markouts, as in Phase 4 (H20). This decomposition was not pre-registered.

## Summary of hypotheses

| hypothesis | verdict |
|---|---|
| H26 spot features add 100 ms R² at δ_s = 10 ms, every symbol | **not supported** (5/9; all 9 at δ_s = 0) |
| H27 the gain is lower at δ_s = 100 ms than at 0 on ≥ 7 symbols | **supported** (8/9) |
| H28 the perpetual leads spot (log LLR > 0), every symbol | **not supported** (7/9; BNB and ADA undecided) |
| H29 passive orders against spot flow have worse markouts, every symbol, both models | **not supported** (10/18; reversed on BTC and ETH, which disappears in an exploratory regression on queue length and OBI) |

## Caveats and open items

* **Clocks.** The two engines' clocks are assumed synchronised. The 1 ms
  analysis suggests an offset of about 1 ms or less. That estimate assumes
  equal reaction delays in both directions and is not identified otherwise.
* **δ_s is assumed.** The archive has no publication time for spot trades.
  Results at δ_s ≤ 10 ms are the information available to the fastest
  participants, and only if their spot feed arrives that quickly.
* **Spot quotes are missing.** Spot quote changes without trades are invisible.
  This can make spot look slower than it is in part B, and it limits the spot
  features in part C.
* **FDUSD.** From 2023-10 about half or more of BTC spot volume traded against
  FDUSD. It was added for BTC as a secondary check. ETH and the others were not
  checked.
* **Period split.** The change around 2023-12 is seen on monthly samples only:
  the exact date and its cause (exchange infrastructure, participants) are
  unknown. The split was chosen after seeing the data.
* **No profits.** Part C reports R² and part D markouts before fees. All passive
  markouts remain negative, as in Phases 3–5.

Open items (also in [implementation-plan.md](implementation-plan.md)):

* **When did cross-venue reactions speed up?** Daily data between 2023-11-01 and
  2023-12-01 would date the change; the 1 ms tools are in place.
* **Spot features at longer horizons hurt out of sample.** Feature scaling
  across months (volume in base units, the basis) is one candidate cause. Not
  investigated.
* **Other venues.** The same analysis against another exchange needs a free
  archive with trade-level timestamps.

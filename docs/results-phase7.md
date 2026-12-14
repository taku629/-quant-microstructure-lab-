# Phase 7 results

Produced by `python scripts/run_phase7.py`. Plan and pre-registered hypotheses:
[phase7-plan.md](phase7-plan.md), written before any Phase 7 statistic was
computed. All tables are in [`reports/phase7/`](../reports/phase7/). The SHA-256 of
every input file is in `symbol_day_inputs.csv` and the run configuration in
`run_metadata.json`. Re-running reproduces all CSV files byte for byte (checked).
Files whose name ends in `_exploratory` hold analyses that were **not**
pre-registered.

> **Scope.** A simulated two-sided quoter on nine Binance USD-M perpetuals
> (USDT-quoted), first day of each month 2023-06 … 2024-03. It uses L1 public
> data only, unit-size orders and the Phase 3 matching rules. Nothing is traded.
> All numbers are before fees: **PnL per fill is the break-even maker fee**
> (bps of notional), and every value below is negative. These are statements about
> the simulator's assumptions (see the plan) as much as about the market.
> Uncertainty is mean ± 1.96 s.e. across days: 10 per symbol, or the 8
> walk-forward test days whenever the forecast filter or the oracle is involved.
> Comparisons are paired within symbol-day.

## A. Data and checks

* Same panel and cache as Phase 4 (90 symbol-days); no new download. Decisions
  are taken at every observed `bookTicker` update inside the grid window
  (`n_decisions` in `symbol_day_inputs.csv`: 0.9–38 M per symbol-day).
* **Schedule-mode check (passed).** With decisions only at the Phase 4 1 s
  decision times, both sides always re-sent, a 1 s rest and no inventory limit,
  the engine reproduces `qml.lobsim` for every Phase 4 random order. That is 180
  symbol-day × queue-model runs and 31,101,232 orders, with 0 differences in
  filled/unfilled status and 0 in fill time (`check_schedule_vs_phase4.csv`).
  The same check runs in the unit tests on synthetic markets.
* **Forecasts.** The walk-forward ridge `full` model at h = 100 ms was refitted
  as in Phase 4. Its out-of-sample R² equals Phase 4's on every test day
  (`forecasts_and_thresholds.csv`, column `abs_diff_vs_phase4`; max
  below 1e-7). Means over test days: BTC 0.044, ETH 0.027, SOL 0.020,
  LINK 0.020, ADA 0.015, LTC 0.014, BNB 0.013, XRP 0.011, DOGE 0.010. The
  thresholds θ_lo, θ_hi (20th/80th percentiles of the previous day's
  predictions of the 100 ms log mid return) average about ±0.013 bps (BNB) to
  ±0.048 bps (SOL): the forecasts are small next to a tick.
* No run had fewer than 20 fills on any day, so no day was dropped
  (`days_dropped_few_fills.csv` is empty). The engine reported no internal errors.

## B. The symmetric quoter loses, and mostly within 1 s (H30, H34)

S0 (both sides at the observed touch, N = 5, L = 5 ms), 10 days. PnL per fill
under both queue models, and the decomposition under the proportional model
(`summary_primary.csv`; [fig1](../reports/phase7/fig1_s0_pnl_decomposition.png)):

| symbol | PnL/fill, pessimistic | PnL/fill, proportional | fills/day (prop.) | spread | adverse, 1 s | holding |
|---|---|---|---|---|---|---|
| BTCUSDT | −0.72 [−0.77, −0.68] | −0.61 [−0.65, −0.58] | 74,425 | +0.02 | −0.49 | −0.15 |
| ETHUSDT | −0.77 [−0.81, −0.73] | −0.68 [−0.71, −0.64] | 72,226 | +0.04 | −0.57 | −0.14 |
| SOLUSDT | −0.81 [−0.89, −0.74] | −0.76 [−0.83, −0.69] | 196,007 | +0.14 | −0.83 | −0.07 |
| BNBUSDT | −0.77 [−0.82, −0.71] | −0.67 [−0.73, −0.62] | 34,790 | +0.18 | −0.71 | −0.15 |
| LINKUSDT | −0.95 [−1.04, −0.87] | −0.84 [−0.90, −0.77] | 62,978 | +0.49 | −1.19 | −0.14 |
| LTCUSDT | −1.03 [−1.11, −0.95] | −0.84 [−0.94, −0.74] | 45,495 | +0.64 | −1.33 | −0.15 |
| DOGEUSDT | −0.98 [−1.06, −0.90] | −0.79 [−0.91, −0.68] | 54,868 | +0.64 | −1.30 | −0.14 |
| XRPUSDT | −0.96 [−1.07, −0.86] | −0.58 [−0.73, −0.42] | 21,609 | +0.90 | −1.29 | −0.19 |
| ADAUSDT | −1.09 [−1.25, −0.94] | −0.74 [−0.87, −0.61] | 20,483 | +1.39 | −2.07 | −0.06 |

(bps of one unit's notional; spread + adverse + holding = PnL per fill exactly.
Symbols are ordered by relative tick size. P₀ and the end-of-window mark M_T are
exchange-clock mids at the first and last grid times g₀ and g₁. g₁ is also the
exchange-clock end of the run, as in Phases 3–6, where an observation-clock time
plus the latency is used as an exchange time; an order decided at g₁ arrives
after the end and is never placed.)

**H30 — supported (18 of 18).** PnL per fill is negative on every symbol under
both queue models: −0.58 to −1.09 bps before fees. That is the range of the 1 s
markouts of independent passive orders in Phases 3–5 (0.6–1.3 bps).

**H34 — supported.** Spread + adverse selection within 1 s is negative on every
symbol and model (18 of 18; `h34_fast_component.csv`). It is 75–100% of the total
loss per fill under the pessimistic model and 67–91% under the proportional
model, so at least half on 9 of 9 symbols under each model. The spread captured
grows with the relative tick (from 0.02 bps on BTC to 1.4 bps on ADA), and so,
roughly, does adverse selection, which exceeds it on every symbol. The holding component
(1 s to the end of the window, including the end-of-day mark) is −0.06 to −0.19
bps per fill.

How the quoter operates (proportional model, 10 days, L = 5 ms):

| symbol | orders sent/day | share not placed | time quoted | fills with a cancel in flight | max \|inventory\| | mean \|inventory\| |
|---|---|---|---|---|---|---|
| BTCUSDT | 321,214 | 0.51 | 0.76 | 0.007 | 6.0 | 3.7 |
| ETHUSDT | 298,765 | 0.49 | 0.78 | 0.010 | 6.0 | 3.5 |
| SOLUSDT | 1,102,900 | 0.47 | 0.85 | 0.049 | 6.1 | 2.9 |
| BNBUSDT | 102,474 | 0.30 | 0.85 | 0.021 | 6.0 | 3.1 |
| LINKUSDT | 184,741 | 0.24 | 0.87 | 0.022 | 6.0 | 2.9 |
| LTCUSDT | 108,822 | 0.18 | 0.87 | 0.010 | 5.8 | 2.9 |
| DOGEUSDT | 174,760 | 0.20 | 0.88 | 0.016 | 6.0 | 2.9 |
| XRPUSDT | 42,508 | 0.15 | 0.87 | 0.002 | 5.4 | 3.0 |
| ADAUSDT | 43,681 | 0.15 | 0.89 | 0.003 | 5.3 | 2.8 |

(Time quoted is the mean share of the window with a live order, over the two
sides. Max |inventory| is the mean over days of the daily maximum.)

* On BTC, ETH and SOL about half the orders arrive after the touch has moved
  and are not placed. The quoter is then out of the book until it learns this,
  5 ms later.
* **Inventory overshoots the limit.** A new quote is sent before an earlier
  fill is known, so the true inventory exceeds N = 5 on 84% of symbol-days
  (every day on BTC, ETH, SOL, BNB and LINK; 45% on XRP and ADA). The largest
  value seen is 7 at L = 5 ms and 8 at L = 50 ms (S1 at 50 ms: 10). End-of-day
  |inventory| averages 2.8 units.
* Fill causes, all fills pooled: 67% queue depletion, 12% trade-through and 22%
  the opposite touch moving onto our price (proportional model; pessimistic
  50/18/32%).

## C. The forecast filter does not improve PnL per fill (H31, H32)

S1 withdraws the ask while the 100 ms forecast is above θ_hi and the bid while it
is below θ_lo. Test days, L = 5 ms, paired with S0 on the same days
(`paired_comparisons.csv`, [fig3](../reports/phase7/fig3_filter_gain.png)):

| symbol | S1, pessimistic | S1 − S0, pessimistic | S1, proportional | S1 − S0, proportional |
|---|---|---|---|---|
| BTCUSDT | −0.77 [−0.86, −0.69] | −0.056 [−0.095, −0.017] | −0.60 [−0.67, −0.52] | +0.021 [−0.016, +0.058] |
| ETHUSDT | −0.83 [−0.88, −0.77] | −0.057 [−0.075, −0.039] | −0.68 [−0.73, −0.63] | −0.002 [−0.027, +0.023] |
| SOLUSDT | −0.78 [−0.86, −0.70] | +0.006 [−0.020, +0.033] | −0.74 [−0.81, −0.67] | +0.000 [−0.027, +0.027] |
| BNBUSDT | −0.83 [−0.93, −0.73] | −0.073 [−0.135, −0.011] | −0.72 [−0.82, −0.62] | −0.050 [−0.108, +0.008] |
| LINKUSDT | −0.98 [−1.12, −0.85] | −0.052 [−0.098, −0.006] | −0.90 [−1.03, −0.77] | −0.070 [−0.136, −0.004] |
| LTCUSDT | −1.24 [−1.40, −1.09] | −0.203 [−0.301, −0.104] | −1.04 [−1.18, −0.90] | −0.205 [−0.291, −0.119] |
| DOGEUSDT | −1.00 [−1.11, −0.89] | −0.048 [−0.114, +0.018] | −0.89 [−1.00, −0.78] | −0.116 [−0.175, −0.058] |
| XRPUSDT | −1.15 [−1.29, −1.02] | −0.208 [−0.266, −0.150] | −0.79 [−1.05, −0.53] | −0.220 [−0.325, −0.115] |
| ADAUSDT | −1.30 [−1.63, −0.97] | −0.152 [−0.373, +0.069] | −1.04 [−1.35, −0.73] | −0.254 [−0.512, +0.005] |

**H31 — not supported (0 of 9 under each model).** The filter improves PnL per
fill on no symbol. It is significantly **worse** on 6 symbols under the
pessimistic model (BTC, ETH, BNB, LINK, LTC, XRP) and on 4 under the
proportional model (LINK, LTC, DOGE, XRP). Elsewhere the difference is not
significant. The deterioration is largest on the large-tick contracts LTC, XRP
and ADA (−0.15 to −0.25 bps).

**H32 — supported (18 of 18).** S1 loses on every symbol under both models,
−0.60 to −1.30 bps per fill.

**What the filter does change** (proportional model; `filter_gain_split.csv`).
S1 − S0 in PnL per day, split exactly into fewer fills, (n₁ − n₀)·pnl₀, and a
change in PnL per fill, n₁·(pnl₁ − pnl₀):

| symbol | S1 fills vs S0 | S1 − S0 PnL per day (bps · unit) | of which: fewer fills | of which: change in PnL per fill |
|---|---|---|---|---|
| BTCUSDT | −60% | +30,531 [+22,994, +38,068] | +30,085 | +446 [−395, +1,287] |
| ETHUSDT | −58% | +30,491 [+22,601, +38,380] | +30,809 | −318 [−1,223, +586] |
| SOLUSDT | −39% | +61,113 [+30,053, +92,174] | +62,558 | −1,445 [−5,812, +2,923] |
| BNBUSDT | −55% | +12,321 [+8,979, +15,663] | +13,189 | −868 [−1,670, −66] |
| LINKUSDT | −46% | +26,550 [+12,519, +40,580] | +27,690 | −1,141 [−2,847, +566] |
| LTCUSDT | −56% | +12,424 [+5,618, +19,231] | +14,457 | −2,033 [−2,869, −1,197] |
| DOGEUSDT | −47% | +22,686 [−2,684, +48,056] | +26,290 | −3,605 [−8,382, +1,172] |
| XRPUSDT | −64% | +8,015 [+2,931, +13,099] | +9,816 | −1,801 [−2,951, −651] |
| ADAUSDT | −58% | +9,192 [+4,015, +14,369] | +10,946 | −1,754 [−3,464, −43] |

S1 has 39–64% fewer fills, so it loses less **per day**: daily PnL is higher on
every symbol (CI > 0 on 8 of 9 under each model; DOGE's interval contains 0).
Fewer fills account for all of it (99–122% of the difference). The change in
PnL per fill is negative on eight symbols (BTC: +446, not significant). A
quoter that simply quoted less often, with an unchanged loss per fill, would
save the same amount per day.

**Where the per-fill loss comes from.** By component (proportional model,
`summary_primary.csv`), adverse selection within 1 s per fill is worse for S1
than for S0 on every symbol (point estimates): by 0.01 bps on SOL, 0.02–0.08 on
BTC, ETH, BNB and LINK, and 0.17–0.26 on DOGE, LTC, XRP and ADA. The holding
component improves slightly (by 0.00–0.07 bps). S1 also sends 1.8–5.0 times as
many cancels per day as S0 on eight symbols (SOL: about the same number), and
the share of its fills that happen while a cancel is in flight is 3–6% at
L = 5 ms, against 0.2–4% for S0. That share grows to 14–19% at L = 50 ms
([fig4](../reports/phase7/fig4_stale_fills_vs_latency.png)). The exploratory
analysis in section E shows that these fills do **not** explain the
deterioration. It comes from the fills without a cancel in flight, and it
disappears if the filter keeps its resting orders.

**The oracle.** The same filter driven by the sign of the *realised* 100 ms mid
return (not tradable) improves PnL per fill by +0.09 to +0.37 bps on every
symbol under both models, with CIs above 0. The simulator therefore rewards a
filter that knows the next move. Even the oracle still loses per fill: −0.24
to −0.65 bps under the proportional model. A filter that switches on the
100 ms grid, with 5 ms latency, cannot avoid all adverse fills.

## D. Latency (H33)

S0 PnL per fill at L = 50 ms minus L = 1 ms, paired within symbol-day, 10 days
(`paired_comparisons.csv`; S1 on test days for reference;
[fig2](../reports/phase7/fig2_pnl_vs_latency.png)):

| symbol | S0, pessimistic | S0, proportional | S1, pessimistic | S1, proportional |
|---|---|---|---|---|
| BTCUSDT | −0.067 [−0.095, −0.040] | −0.020 [−0.043, +0.002] | −0.094 [−0.139, −0.050] | −0.054 [−0.095, −0.014] |
| ETHUSDT | −0.072 [−0.100, −0.044] | −0.031 [−0.052, −0.009] | −0.088 [−0.115, −0.060] | −0.053 [−0.080, −0.027] |
| SOLUSDT | −0.088 [−0.111, −0.065] | −0.087 [−0.109, −0.065] | −0.114 [−0.164, −0.063] | −0.117 [−0.164, −0.069] |
| BNBUSDT | −0.067 [−0.083, −0.052] | −0.051 [−0.063, −0.039] | −0.093 [−0.138, −0.048] | −0.088 [−0.128, −0.048] |
| LINKUSDT | −0.101 [−0.131, −0.072] | −0.099 [−0.129, −0.069] | −0.100 [−0.144, −0.056] | −0.134 [−0.185, −0.082] |
| LTCUSDT | −0.097 [−0.137, −0.057] | −0.092 [−0.132, −0.051] | −0.109 [−0.175, −0.043] | −0.148 [−0.256, −0.041] |
| DOGEUSDT | −0.099 [−0.141, −0.056] | −0.094 [−0.130, −0.058] | −0.117 [−0.172, −0.063] | −0.143 [−0.182, −0.104] |
| XRPUSDT | −0.034 [−0.060, −0.008] | −0.031 [−0.069, +0.007] | −0.030 [−0.118, +0.058] | −0.086 [−0.142, −0.029] |
| ADAUSDT | −0.076 [−0.114, −0.039] | −0.079 [−0.118, −0.040] | −0.074 [−0.169, +0.020] | −0.141 [−0.255, −0.026] |

**H33 — supported (9 of 9 pessimistic, 7 of 9 proportional).** Going from
1 ms to 50 ms costs 0.02–0.10 bps per fill. Under the proportional model BTC and
XRP are not significant. The cost is small next to the level of the loss
(0.6–1.1 bps), but fills also fall: S0 has 14–46% fewer fills at 50 ms than at
1 ms under the pessimistic model and 20–46% under the proportional model (ratio
of mean daily fills, `by_latency.csv`). S1's latency cost is larger than S0's on 9 of 9
symbols under the proportional model and 6 of 9 under the pessimistic model
(point estimates; S1 is measured on the test days only). S1 cancels more, and
its fills with a cancel in flight grow fastest with latency (fig4).

## E. Secondary and exploratory

### Inventory limit and filter thresholds (secondary, L = 5 ms)

`secondary_inventory_limit.csv`, `secondary_filter_quantile.csv`:

* **N = 1** has 31–57% fewer fills than N = 5 (S0). Its PnL per fill is better
  under the proportional model on all 9 symbols, by 0.03–0.08 bps. Under the
  pessimistic model the two are within 0.06 bps of each other. **N = 20** gives
  S0 10–42% more fills, with PnL per fill within 0.04 bps of N = 5, except XRP
  under the pessimistic model (+0.15).
* For **S1 at N = 20**, PnL per fill is worse than at N = 5 on ADA (−1.59 vs
  −1.30, pessimistic), LTC (−1.58 vs −1.24) and XRP (−1.25 vs −1.15). On these
  three the holding component grows (ADA −0.03 → −0.31, LTC −0.19 → −0.54,
  XRP −0.16 → −0.25), while spread and adverse selection hardly change. This
  fits inventory building up on the side the filter keeps open, but was not
  tested. All of this bullet list is point estimates (no paired test).
* **Filter quantiles** 10/90 and 30/70 behave like 20/80: S1(q) − S0 is never
  significantly positive. With the wider 30/70 band (withdrawing more often),
  the deterioration on LTC, XRP and ADA is larger (−0.20 to −0.36 bps, against
  −0.15 to −0.25 at 20/80).

### Exploratory (not pre-registered): why the filter hurts

This analysis was added after the H31 result was known. **S1-keep** is S1
with one change: when the forecast says withdraw, it sends no new order on that
side but leaves a resting order in place. The order is still cancelled if the
touch moves away from it. It was run on the test days at L = 5 ms, together
with S0 and S1 (`keep_variant_summary_exploratory.csv`,
`fill_causes_exploratory.csv`; S1 − S0 there equals the H31 table). "Fast" is
spread + adverse selection within 1 s per fill. The holding component is left
out of the split, because for a subset of fills it is dominated by end-of-day
noise.

| symbol | S1 − S0, fast, fills without a cancel in flight (prop.) | S1-keep − S0, PnL/fill (pess.) | S1-keep − S0, PnL/fill (prop.) | S1 − S0, share of fills by queue depletion (prop.) |
|---|---|---|---|---|
| BTCUSDT | −0.02 [−0.04, −0.00] | −0.017 [−0.037, +0.003] | +0.030 [+0.009, +0.051] | +0.01 [−0.01, +0.02] |
| ETHUSDT | −0.04 [−0.06, −0.03] | −0.021 [−0.035, −0.008] | +0.018 [+0.000, +0.035] | +0.00 [−0.01, +0.02] |
| SOLUSDT | −0.02 [−0.03, +0.00] | −0.003 [−0.017, +0.012] | +0.001 [−0.015, +0.016] | −0.03 [−0.05, −0.02] |
| BNBUSDT | −0.08 [−0.10, −0.06] | −0.005 [−0.034, +0.024] | +0.013 [−0.012, +0.039] | −0.06 [−0.08, −0.04] |
| LINKUSDT | −0.09 [−0.15, −0.03] | −0.010 [−0.029, +0.009] | −0.002 [−0.022, +0.017] | −0.07 [−0.09, −0.05] |
| LTCUSDT | −0.21 [−0.27, −0.15] | −0.016 [−0.030, −0.001] | +0.000 [−0.014, +0.015] | −0.12 [−0.14, −0.10] |
| DOGEUSDT | −0.19 [−0.23, −0.14] | −0.022 [−0.060, +0.016] | −0.003 [−0.036, +0.030] | −0.11 [−0.14, −0.08] |
| XRPUSDT | −0.21 [−0.25, −0.17] | −0.023 [−0.048, +0.002] | +0.009 [−0.011, +0.028] | −0.09 [−0.12, −0.06] |
| ADAUSDT | −0.28 [−0.43, −0.14] | +0.004 [−0.041, +0.049] | +0.011 [−0.017, +0.039] | −0.12 [−0.14, −0.11] |

* **Fills with a cancel in flight are not the cause.** S1's fast loss is worse
  than S0's by about as much among the fills *without* a cancel in flight
  (column 1; CI < 0 on 8 of 9 under each model) as among all fills. Fills with
  a cancel in flight are 3–6% of S1's fills. Their fast loss per fill is at most
  0.33 bps worse than the others' (`fast_stale_pf`, proportional), so they move
  S1's average by 0.01 bps or less.
* **Keeping the resting order removes the damage.** S1-keep's fast loss is
  smaller than S1's on 8 of 9 symbols under each model (SOL: no difference), and
  its PnL per fill is better than S1's on 5 (pessimistic) and 6 (proportional)
  of 9. It has slightly fewer fills with a cancel in flight than S0.
* **But it does not beat quoting all the time.** S1-keep − S0 is within
  ±0.03 bps on every symbol: above 0 on BTC and ETH under the proportional
  model, below 0 on ETH and LTC under the pessimistic model, not significant
  elsewhere. It has 10–36% fewer fills than S0.
* **How S1's fills happen.** Fewer of them come from the queue ahead being
  traded away, and more from the price moving through the order: the opposite
  touch moving onto our price, or a trade through it. The shift is largest on
  DOGE, LTC, XRP and ADA (−0.09 to −0.12 in the share by queue depletion,
  proportional; −0.11 to −0.17 pessimistic), the contracts where S1's fast
  loss per fill grows most. This is what one would expect if the cancelled
  orders had been near the front of the queue and their replacements join at
  the back, so that they are filled mainly when the level is about to go. The queue
  ahead at join (`mean_log_q0_fills`) does not settle it. It is longer for
  S1's fills on BTC, ETH, BNB and SOL (and LINK under the proportional model)
  but shorter on LTC, XRP and ADA under the pessimistic model. The channel is
  therefore not identified.

In this simulator, then, the forecast's information is worth roughly nothing
per fill once the quote is never cancelled for it (S1-keep), and less than
nothing if it is (S1). The oracle shows that a perfect 100 ms signal would be
worth 0.1–0.4 bps per fill.

## Summary of hypotheses

| hypothesis | verdict |
|---|---|
| H30 S0 loses per fill (CI < 0), every symbol, both models | **supported** (18/18) |
| H31 the forecast filter improves PnL per fill on ≥ 7 of 9, each model | **not supported** (0/9 under each model; significantly worse on 6/9 pessimistic and 4/9 proportional) |
| H32 S1 still loses per fill, every symbol, both models | **supported** (18/18) |
| H33 S0 loses more per fill at 50 ms than at 1 ms on ≥ 7 of 9, each model | **supported** (9/9 pessimistic, 7/9 proportional) |
| H34 spread + adverse(1 s) < 0 everywhere and ≥ half of the loss on ≥ 7 of 9 | **supported** (18/18; 9/9 under each model) |

## Caveats and open items

* **L1 only.** The quoter joins the touch and nothing behind it. A real market
  maker also rests deeper and keeps queue priority there; the L1 archive does
  not show those queues.
* **Unit size, no impact.** A real quote is visible to others and changes their
  behaviour. Here it changes nothing.
* **Queue models are assumptions.** The pessimistic model takes cancellations
  from behind our order whenever possible; the proportional model spreads them
  through the queue. Neither is estimated from data.
* **Feedback is conservative.** Own fills are learnt one full round trip after
  they happen. A one-way private feed would be faster and would shrink the
  inventory overshoot and the fills with a cancel in flight.
* **The filter is the simplest one.** It uses one horizon, symmetric quantile
  thresholds and the Phase 4 features. A filter that only blocks new quotes,
  or that reacts to the forecast's change rather than its level, was not
  pre-registered (section E is exploratory).
* **Holding runs to the end of the day.** It includes the mark of the
  end-of-day inventory (2.8 units on average for S0) and is not comparable
  with the 5 s and 30 s markouts of Phases 3–5.
* **Small samples.** 8 test days per symbol for S1, and days are not independent
  across symbols.
* **No profit claim.** Every configuration loses before fees. A maker rebate of
  the size of the loss per fill (0.6–1.3 bps) would be needed to break even,
  and only in this simulator.

Open items (also in [implementation-plan.md](implementation-plan.md)):

* **A filter that does not cancel.** S1-keep recovers S0's PnL per fill
  but does not beat it. Filters that act on new quotes only, on large predicted
  moves only, or on the forecast's change rather than its level were not
  tested, and none was pre-registered.
* **The channel of the cancel cost.** Queue position at join does not line up
  with the deterioration on every contract. Tracking each order's queue
  position at fill would separate lost priority from timing.
* **Inventory.** The hard limit is overshot by up to 2 units at L = 5 ms and
  by up to 5 at L = 50 ms (S1), and S1 at N = 20 builds inventory on the
  large-tick contracts. Skewing the quotes by inventory means quoting behind
  the touch, which needs depth beyond L1.
* **Feedback latency.** Own fills are learnt a full round trip late. A
  separate one-way feedback delay would show how much of the overshoot and of
  the fills with a cancel in flight comes from that assumption.
* **Why the oracle loses.** A perfect 100 ms signal still loses 0.24–0.65 bps
  per fill. How much of that is the 100 ms grid and how much the 5 ms latency
  is not measured.

## Code review after the first publication

A code review of the Phase 7 commits found no error in the matching rules and
eight smaller problems, all fixed. None changes a published number: re-running
`run_phase7.py` from the caches reproduces every CSV file byte for byte, and the
schedule-mode check was repeated on three symbol-days with 0 differences.

* `qml.mm`: an order that expired (only possible with a rest time, i.e. in
  schedule mode) gave the strategy no feedback, so outside schedule mode it
  would have stopped quoting that side. Expiry now reaches the strategy one
  latency later, like a miss (new unit test). Input arrays of unequal length
  are now rejected instead of read past their end.
* `run_phase7.py`: the H34b share is defined only when both the fast component
  and the total are losses; days with fewer than 20 fills now leave every
  statistic of a run, not only the per-fill ones (no day had so few);
  rebuilding the forecasts deletes the per-day runs that used the old ones;
  the mean log queue ahead ignores non-positive sizes.
* Documentation: the fill loss from 1 to 50 ms was misquoted as 20–41%; it is
  14–46% (corrected above). How P₀, M_T and the end of the run are placed on
  the two clocks is now stated under the table in section B.

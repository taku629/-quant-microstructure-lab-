# Phase 8 results

Produced by `python scripts/run_phase8.py` (stages `fit`, `econ`, `report`,
`repro`). **Addendum (Phase 10):** the whole run was repeated with every
process on one core; H36 does not survive it and is marked *fragile*
(Section I). **Addendum (Phase 13):** with nine CNN seeds, H36 is again 6 of
9 (not supported) and H37 holds (Section J). **Addendum (Phase 14):** on 8
untouched test days, the ranking GBM full > CNN > ridge full at 100 ms
replicates at about the same size, and the CNN again beats ridge on 6 of 9
contracts ([results-phase14.md](results-phase14.md)). Plan and pre-registered hypotheses: [phase8-plan.md](phase8-plan.md),
committed before any Phase 8 out-of-sample statistic was computed. All tables
are in [`reports/phase8/`](../reports/phase8/); the run configuration, library
versions and thread settings are in `run_metadata.json`. Rows and files marked
*exploratory* were **not** pre-registered.

> **Scope.** Forecasts of the log mid return over 100 ms, 500 ms, 1 s and 5 s on
> nine Binance USD-M perpetuals, 8 walk-forward test days per contract
> (2023-08-01 … 2024-03-01, first of each month), L1 public data only.
> Five models: ridge regression and gradient-boosted trees on the Phase 4
> hand-built features, and ridge, an MLP and a causal temporal CNN on the last
> 3.2 s of the book (32 steps of 100 ms). Nothing is traded. Uncertainty is
> mean ± 1.96 s.e. across the 8 test days of a symbol; comparisons are paired
> within the test day. R² is out of sample against a zero forecast, on
> non-overlapping test samples; differences are in **percentage points (pp) of
> R²**. "CI > 0" below means the lower end of that interval is above zero.

## A. Checks before analysis

* **Phase 4 reproduction (passed).** `ridge full` refitted as in Phase 4
  reproduces Phase 4 on all 288 symbol-day-horizons
  (`check_phase4_reproduction.csv`). Phase 4's published
  `walkforward_r2.csv` keeps only 6 significant digits, so a 1e-9 comparison
  against the file itself is impossible. The check therefore has two parts:
  Phase 8 against a full-precision rerun of Phase 4's own walk-forward code
  (largest difference 0, same α everywhere), and that rerun against the
  published file at its printed precision (identical everywhere).
* **Quoting engine unchanged (passed).** S0 uses no forecast. Its 144 runs
  (72 symbol-days × 2 queue models) equal Phase 7's S0 at L = 5 ms, N = 5:
  identical fill counts, and identical PnL, spread, adverse and holding
  components at Phase 7's printed precision.
* No quoting run had fewer than 20 fills on any day, so no day was dropped
  (`econ_days_dropped_few_fills.csv`).
* **Bit-for-bit reproducibility (passed).** Section G.

## B. Accuracy at 100 ms (H35–H38)

Mean out-of-sample R² (%) over the 8 test days (`r2_summary.csv`;
[fig3](../reports/phase8/fig3_r2_levels_100ms.png)):

| symbol | ridge full | ridge window | GBM full | MLP | CNN |
|---|---|---|---|---|---|
| BTCUSDT | 4.03 | 3.88 | **6.15** | 4.35 | 4.51 |
| ETHUSDT | 2.76 | 3.56 | **5.64** | 2.95 | 4.01 |
| SOLUSDT | 2.00 | 1.50 | **3.01** | 1.51 | 2.10 |
| BNBUSDT | 1.25 | 1.96 | **2.56** | 1.83 | 2.21 |
| LINKUSDT | 2.03 | 2.28 | **3.02** | 2.43 | 2.83 |
| LTCUSDT | 1.37 | 1.61 | **3.30** | 0.91 | 2.12 |
| DOGEUSDT | 0.94 | 1.25 | **2.86** | 1.34 | 2.00 |
| XRPUSDT | 1.09 | 1.16 | **3.10** | 1.72 | 2.36 |
| ADAUSDT | 1.60 | 0.21 | **4.06** | 1.97 | 3.18 |

(Symbols ordered by relative tick size. All models are trained on the same
rows, without the Phase 4 refit on the validation slice, so `ridge full` here
is slightly different from Phase 4's.)

Paired differences, pp of R² (`paired_r2.csv`;
[fig1](../reports/phase8/fig1_r2_gain_100ms.png)); ✓ CI > 0, ✗ CI < 0:

| symbol | GBM full − ridge full | CNN − ridge full | CNN − GBM full | ridge window − ridge full | MLP − ridge full |
|---|---|---|---|---|---|
| BTCUSDT | +2.12 [+1.00, +3.24] ✓ | +0.48 [−0.94, +1.90] | −1.64 [−2.64, −0.64] ✗ | −0.15 [−1.05, +0.74] | +0.32 [−0.96, +1.60] |
| ETHUSDT | +2.89 [+2.06, +3.71] ✓ | +1.25 [+0.44, +2.07] ✓ | −1.63 [−2.36, −0.90] ✗ | +0.80 [−0.11, +1.71] | +0.19 [−1.01, +1.39] |
| SOLUSDT | +1.00 [+0.14, +1.87] ✓ | +0.09 [−1.06, +1.24] | −0.91 [−1.54, −0.29] ✗ | −0.50 [−2.57, +1.56] | −0.50 [−1.90, +0.90] |
| BNBUSDT | +1.31 [+0.15, +2.46] ✓ | +0.96 [+0.09, +1.83] ✓ | −0.34 [−0.71, +0.03] | +0.71 [−0.17, +1.59] | +0.59 [−0.19, +1.36] |
| LINKUSDT | +0.99 [+0.51, +1.46] ✓ | +0.79 [+0.55, +1.04] ✓ | −0.19 [−0.57, +0.18] | +0.25 [−0.15, +0.65] | +0.40 [+0.11, +0.70] ✓ |
| LTCUSDT | +1.93 [+1.37, +2.48] ✓ | +0.74 [+0.25, +1.23] ✓ | −1.18 [−1.58, −0.79] ✗ | +0.23 [−0.25, +0.71] | −0.46 [−1.95, +1.02] |
| DOGEUSDT | +1.92 [+1.46, +2.37] ✓ | +1.06 [+0.57, +1.55] ✓ | −0.86 [−1.18, −0.54] ✗ | +0.31 [−0.38, +1.00] | +0.40 [−0.62, +1.42] |
| XRPUSDT | +2.01 [+1.51, +2.51] ✓ | +1.27 [+0.57, +1.98] ✓ | −0.74 [−1.38, −0.09] ✗ | +0.07 [−0.73, +0.87] | +0.63 [−0.01, +1.27] |
| ADAUSDT | +2.46 [+1.33, +3.59] ✓ | +1.58 [+0.10, +3.06] ✓ | −0.88 [−1.45, −0.31] ✗ | −1.39 [−5.98, +3.19] | +0.37 [−1.23, +1.97] |

**H35 — supported (9 of 9).** Gradient-boosted trees on the hand-built
features beat ridge on every contract, by 1.0–2.9 pp: 1.5–3.0 times ridge's
R². This extends Phase 3's BTC-only result (+1.6–1.9 pp at ≤ 1 s) to the
cross-section. The gain is largest in pp on ETH and ADA and smallest on LINK and
SOL. It is not ordered by relative tick size.

**H36 — supported (7 of 9, the threshold); fragile.** The CNN beats ridge on 7
contracts, by 0.7–1.6 pp. On BTC (+0.48) and SOL (+0.09) the interval
includes zero. Refitted on one core (Phase 10, Section I below), ADA's
interval includes zero as well (+1.42 [−0.09, +2.93]), and H36 is not
supported (6 of 9). With nine seeds (Phase 13, Section J) it is still 6 of 9.

**H37 — supported (0 of 9).** The CNN beats the trees nowhere. It is
significantly **worse** on 7 of 9 contracts (by 0.7–1.6 pp); only BNB and LINK
are ties. Three seconds of book history in a neural network did not substitute
for the hand-built features in trees.

**H38 — not supported (0 of 9).** Ridge on the same 258 window inputs as the
networks is not better than ridge on the 8 hand-built features anywhere; point
estimates range from −1.39 (ADA) to +0.80 pp (ETH). What the CNN gains over
ridge therefore does not come from simply giving a linear model the history
(see E for the penalty grid).

The MLP on the same window is better than ridge on 1 of 9 (LINK) and worse
than the trees on 9 of 9. The CNN beats the MLP on 5 of 9 and is never worse.

## C. Horizons (H39)

Paired gains over `ridge full`, pp of R², at the other horizons
([fig2](../reports/phase8/fig2_r2_gain_by_horizon.png); full tables in
`paired_r2.csv`). Number of contracts with CI > 0 / CI < 0:

| comparison | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| GBM full − ridge full | 9 / 0 | 9 / 0 | 8 / 0 | 1 / 1 |
| CNN − ridge full | 7 / 0 | 5 / 0 | 5 / 0 | 0 / 0 |
| CNN − GBM full | 0 / 7 | 0 / 2 | 0 / 1 | 0 / 0 |
| ridge window − ridge full | 0 / 0 | 1 / 0 | 2 / 0 | 0 / 1 |
| MLP − ridge full | 1 / 0 | 2 / 0 | 1 / 0 | 0 / 0 |

**H39 — supported (9 of 9 for both models).** Every contract's gain over ridge
is smaller at 5 s than at 100 ms. For the trees it falls from 1.0–2.9 pp to
−0.35…+0.84 pp; for the CNN from 0.1–1.6 pp to −0.14…+0.77 pp. At 5 s the trees
are better than ridge on one contract (XRP) and worse on one (SOL); no other
model is better anywhere. Between 100 ms and 1 s the CNN closes most of its gap to
the trees (7 contracts significantly worse at 100 ms, 1 at 1 s).

## D. The networks: seeds, early stopping, chosen settings (secondary)

* **Seeds matter; the ensemble matters more.** At 100 ms a single seed has a
  negative test R² on 32% (MLP) and 11% (CNN) of symbol-days. The mean of three
  seeds beats the best single seed on 99% (MLP) and 82% (CNN) of symbol-days.
  The median gain of the ensemble over the average single seed is +1.35 pp (MLP)
  and +0.65 pp (CNN). The median range across seeds is 0.6 pp (MLP) and 0.7 pp
  (CNN) (`seeds.csv`). A single-seed comparison would have looked much worse
  for the networks.
* **Early stopping is early.** The best validation epoch has median 4
  (range 1–14) for the MLP and 8 (1–22) for the CNN; no run reached the
  30-epoch cap. Validation loss starts rising after a few passes over two days
  of data.
* **Trees stop early as well.** The number of boosting iterations chosen on
  validation has median 63 at 100 ms and 40 at 5 s (range 10–296); none reached
  the 300 cap.
* **Ridge penalty.** The largest pre-registered α (1.0) is chosen on 28–50% of
  symbol-days for `ridge full` and 47–53% for `ridge window`, depending on the
  horizon (`chosen_settings.csv`). Section E checks whether a larger α would
  have helped.

## E. Exploratory

**A wider ridge penalty grid.** A smoke test of the runner on one symbol-day
(BTCUSDT 2023-08-01, before the full run; it printed that day's test R² for
every model) showed both ridge models at the largest pre-registered α. The
pre-registered models were left unchanged. Both ridge models were also fitted
with the grid extended by α = 10, 100 and 1000, chosen on the same validation
rows (rows marked `wide alpha grid, exploratory`). α > 1 is then chosen on 7%
(`ridge full`) and 16% (`ridge window`) of symbol-day-horizons. On test days the
wider grid changes neither model significantly on any contract at any horizon,
and the window ridge still does not beat the hand-built ridge (0 of 9 at
100 ms). The penalty grid is not why H38 failed.

**One bad day for every window model on ADA.** On ADAUSDT 2023-12-01 the
window ridge has a test R² of −17% (100 ms) and −31% (500 ms and 1 s), with a
small α chosen on validation. The MLP (−4.4%, −5.3%, −1.8%) and the CNN
(−2.4%, −1.8%, +0.4%) are also at or below zero that day. The hand-built models
are not: ridge full +0.7%, +2.3%, +4.2%. That single day explains ADA's wide
intervals in the window-ridge columns: without it, ADA's window ridge averages
2.7% at 100 ms against 1.7% for ridge full. The cause was not isolated. Two
candidates are visible in the inputs: ADA's quoted spread is wider than one
tick at only 1 grid point in 4,600–8,700 (2023-10-01 … 2023-12-01), so after
standardisation a one-tick widening is a 40–90 s.d. outlier, clipped at 10 and repeated across the
32-step window; and ADA's price rose about 30% from 2023-11-01 to 2023-12-01,
which shrinks a one-tick move in bps.

## F. Economic link: does a better forecast rescue the filter? (H40)

The Phase 7 quoter (S0: always at the touch on both sides; S1: withdraw the
side the forecast says will be picked off; S1-keep: stop new quotes on that
side but keep a resting order), L = 5 ms, inventory limit N = 5, 8 test days.
Thresholds are the 20th/80th percentiles of the same model's predictions on
the previous day. PnL per fill, bps of notional, before fees: S0 loses 0.72–1.15
(pessimistic) and 0.57–0.83 (proportional) bps per fill on these days.

Difference in PnL per fill vs S0, bps (`econ_summary.csv`;
[fig4](../reports/phase8/fig4_filter_by_forecast.png)):

| symbol | S1 ridge, pess. | S1 GBM, pess. | S1 CNN, pess. | S1 ridge, prop. | S1 GBM, prop. | S1 CNN, prop. |
|---|---|---|---|---|---|---|
| BTCUSDT | −0.06 [−0.10, −0.02] ✗ | −0.07 [−0.12, −0.01] ✗ | −0.05 [−0.11, +0.01] | +0.02 [−0.02, +0.06] | +0.01 [−0.04, +0.05] | +0.03 [−0.02, +0.08] |
| ETHUSDT | −0.06 [−0.08, −0.04] ✗ | −0.05 [−0.09, −0.00] ✗ | −0.04 [−0.08, −0.01] ✗ | −0.00 [−0.03, +0.02] | +0.00 [−0.04, +0.04] | +0.01 [−0.02, +0.05] |
| SOLUSDT | +0.01 [−0.02, +0.03] | +0.01 [−0.02, +0.04] | +0.00 [−0.02, +0.02] | +0.00 [−0.03, +0.03] | +0.01 [−0.02, +0.03] | +0.00 [−0.02, +0.02] |
| BNBUSDT | −0.07 [−0.13, −0.00] ✗ | −0.08 [−0.13, −0.04] ✗ | −0.05 [−0.11, −0.00] ✗ | −0.05 [−0.11, +0.01] | −0.06 [−0.10, −0.02] ✗ | −0.02 [−0.07, +0.03] |
| LINKUSDT | −0.05 [−0.10, −0.01] ✗ | −0.06 [−0.10, −0.02] ✗ | −0.05 [−0.09, −0.01] ✗ | −0.07 [−0.14, −0.01] ✗ | −0.09 [−0.15, −0.03] ✗ | −0.06 [−0.11, −0.01] ✗ |
| LTCUSDT | −0.21 [−0.31, −0.11] ✗ | −0.21 [−0.29, −0.13] ✗ | −0.15 [−0.22, −0.07] ✗ | −0.21 [−0.30, −0.13] ✗ | −0.28 [−0.39, −0.17] ✗ | −0.14 [−0.24, −0.05] ✗ |
| DOGEUSDT | −0.04 [−0.13, +0.04] | −0.04 [−0.18, +0.09] | −0.08 [−0.14, −0.01] ✗ | −0.12 [−0.18, −0.05] ✗ | −0.15 [−0.26, −0.04] ✗ | −0.13 [−0.17, −0.10] ✗ |
| XRPUSDT | −0.19 [−0.25, −0.14] ✗ | −0.17 [−0.26, −0.08] ✗ | −0.03 [−0.12, +0.05] | −0.20 [−0.29, −0.11] ✗ | −0.32 [−0.46, −0.18] ✗ | −0.08 [−0.19, +0.03] |
| ADAUSDT | −0.16 [−0.38, +0.07] | −0.11 [−0.35, +0.12] | −0.36 [−0.64, −0.07] ✗ | −0.27 [−0.53, −0.01] ✗ | −0.31 [−0.58, −0.03] ✗ | −0.37 [−0.70, −0.04] ✗ |

**H40 — supported (0 of 9 under each queue model).** With the CNN forecast the
filter improves PnL per fill on no contract. It is significantly worse on 6 of
9 (pessimistic) and 4 of 9 (proportional). The same holds for the other
forecasts: worse on 6 and 5 of 9 with ridge (Phase 7 found 6 and 4 with the
refitted ridge), and on 6 and 6 with the trees. No forecast makes S1 better
than S0 anywhere.

Secondary:

* **The most accurate forecaster gives no better filter.** S1 with the trees
  is never better than S1 with ridge, and is worse on 2 of 9 (proportional: LTC,
  XRP). S1 with the CNN is better than with ridge on 1 (pessimistic) and 2
  (proportional) contracts, and better than with the trees on 2 and 5. In the
  first second after the fill (spread + adverse selection), CNN-filtered fills
  are better than tree-filtered fills on 4 (pessimistic) and 8 (proportional)
  contracts, but still worse than S0 on 8 and 6.
* **Fills.** S1 trades 39–72% fewer fills than S0, whatever the forecast.
  S1-keep with the CNN trades 10–43% fewer.
* **S1-keep** (Phase 7's exploratory variant) again removes most of the
  damage. Against S0 it is never better under the pessimistic model, where it
  is worse on 2 (ridge, trees) and 4 (CNN) of 9. Under the proportional model
  it is better on 2 (ridge, trees: BTC and ETH) and 1 (CNN: BTC) of 9, and
  never worse.

## G. Reproducibility

* Each process pins OpenMP, BLAS and numba to one thread (`thread_env` in
  `run_metadata.json`); parallel runs use separate processes, one symbol-day
  each.
* **Correction (found during Phase 9, 2026-12-14).** This section first said
  that XLA was pinned to one thread too, so that results did not depend on the
  number of cores. That was wrong. The XLA flags in `thread_env` did not limit
  JAX: XLA's CPU backend sized its thread pool to the cores the process could
  use (4 here), so the MLP and CNN ran with 4 threads per process.
  * Their predictions are bit-identical on reruns on this 4-core machine (the
    refit check below).
  * A synthetic CNN fit gave three different outputs with 1, 2 and 4 visible
    cores. On a machine with another core count, the CNN results will
    therefore not be bit-identical.
  * Measured afterwards (Phase 9, exploratory), on the two symbol-days of the
    refit check below, refitted on one core:
    * The MLP's predictions were bit-identical, as were all chosen settings.
    * The CNN's predictions differed for every seed. On DOGEUSDT 2024-03-01
      its R² moved by at most 0.06 pp. On BTCUSDT 2023-08-01, where one seed
      was already unstable, it moved by −1.0 pp at 100 ms and +1.0 pp at 5 s.
    * Whether the CNN conclusions (H36, H37, H39) hold on one core was not
      checked here: that needed all 72 symbol-days to be rerun. See
      [results-phase9.md](results-phase9.md), Section F. Phase 10 reran them:
      see Section I.
  * Ridge and trees are not affected.
  * From Phase 9 on, every fit process is pinned to one core.
* **Refit check (passed).** BTCUSDT 2023-08-01 and DOGEUSDT 2024-03-01 were
  refitted from scratch (all models, all seeds) after the full run, in a
  separate process while another stage was running. All 46 items are
  identical (`reproducibility.csv`): the SHA-256 of every model's test-day
  predictions (each horizon and seed), every R² value, the thresholds and
  chosen settings, and the withdrawal flags.
* Re-running the report stage reproduces every CSV file byte for byte (checked).
* Run time, measured in our container (4 cores): the fit stage takes about
  5.7 min per symbol-day in one process (≈ 2 h for 72 symbol-days with 4
  processes, 2–3 GB RAM each). The quoting stage takes 40–110 s per BTC
  symbol-day, with up to 8.1 GB RAM (BTCUSDT 2024-03-01). The report takes
  about 3 min, most of it rerunning Phase 4's walk-forward for the check.

## H. Deviations from the plan

1. **Reproduction check.** The plan asked for agreement with
   `walkforward_r2.csv` to 1e-9. That file has 6 significant digits, so the
   check was done against a full-precision rerun of Phase 4's code, and the
   rerun against the file at its printed precision (Section A).
2. **Wide penalty grid (exploratory, Section E),** added after a one-day smoke
   test that printed test-day R². No pre-registered setting was changed.
3. **One thread per process.** The plan said "a fixed thread configuration".
   A first attempt with two multi-threaded processes oversubscribed the 4 cores
   and was stopped before any symbol-day finished; its output was deleted and
   not used.
4. **Memory.** Two attempts of the quoting stage with 4 and then 2 parallel
   processes ran out of memory on BTCUSDT 2024-03-01. That day was then run
   alone; every other symbol-day's result comes from a completed run (one file
   per symbol-day, written at the end of the run).

## Interpretation and caveats

* Trees on 8 hand-built features remain the best short-horizon forecaster in
  this panel. A small causal CNN on 3.2 s of L1 history beats ridge on most
  contracts but not the trees. A linear model on the same history does not beat
  ridge on the summary features at all. Whatever the CNN extracts from the
  history is non-linear, and the trees get more from non-linearity in the
  summary features.
* All gains fade by 5 s: the extra information is short-lived.
* Higher R² did not translate into a better quote filter. The filter's problem
  (Phase 7: cancelled orders lose queue priority and fills come more often from
  the price moving through) is not one that a more accurate 100 ms forecast
  fixes.
* **Small networks, little tuning, CPU only.** Larger networks, other
  architectures (LSTM, attention), longer windows, more training days and
  multi-level depth (DeepLOB-style inputs) were not tried. A negative result
  says *these* models do not beat trees, not that no network can.
* Two training days per test day; 8 test days per contract; days are not
  independent across contracts. Nine symbol-level tests per hypothesis, no
  multiplicity correction, as in earlier phases.
* Simulated quoting at L1 with unit size, no fees, the Phase 3 matching rules
  and the Phase 7 engine's assumptions.

## I. Addendum (Phase 10): the whole run on one core

Pre-registered in [phase10-plan.md](phase10-plan.md) (Part B); full results in
[results-phase10.md](results-phase10.md), Section F. All 72 symbol-days were
refitted with every process on one core, so XLA ran one thread, with the same
code, data, settings and seeds. The quoting stage and this report were rerun on
the new forecasts (`reports/phase10/phase8_one_core/`). The run published
above stays as it is: it was run as pre-registered and is one valid draw. The
one-core run is another.

* **Only the CNN changes.** The predictions of ridge full, ridge window, the
  trees and the MLP are bit-identical on all 72 symbol-days, and so are their
  chosen settings and quote-filter thresholds. The CNN's predictions differ on
  every symbol-day; its stopping epochs differ on 53 of 72.

Verdicts with 4 XLA threads (published) and on one core:

| hypothesis | 4 threads | one core |
|---|---|---|
| H35 (trees vs ridge) | 9 of 9, supported | 9 of 9, supported |
| **H36 (CNN vs ridge)** | **7 of 9, supported** | **6 of 9, not supported: fragile** |
| H37 (CNN vs trees, at most 2 of 9) | 0 of 9, supported | 0 of 9, supported |
| H38 (window ridge vs ridge) | 0 of 9, not supported | 0 of 9, not supported |
| H39, trees | 9 of 9, supported | 9 of 9, supported |
| H39, CNN | 9 of 9, supported | 8 of 9, supported |
| H40, pessimistic (at most 2 of 9) | 0 of 9, supported | 0 of 9, supported |
| H40, proportional (at most 2 of 9) | 0 of 9, supported | 0 of 9, supported |

Per contract, CNN − ridge full at 100 ms, pp of R² (✓ CI > 0):

| symbol | 4 threads | one core | change |
|---|---|---|---|
| BTCUSDT | +0.48 [−0.94, +1.90] | +0.38 [−1.20, +1.95] | −0.11 |
| ETHUSDT | +1.25 [+0.44, +2.07] ✓ | +1.24 [+0.51, +1.98] ✓ | −0.01 |
| SOLUSDT | +0.09 [−1.06, +1.24] | +0.07 [−1.02, +1.17] | −0.02 |
| BNBUSDT | +0.96 [+0.09, +1.83] ✓ | +0.97 [+0.09, +1.85] ✓ | +0.01 |
| LINKUSDT | +0.79 [+0.55, +1.04] ✓ | +0.74 [+0.52, +0.96] ✓ | −0.05 |
| LTCUSDT | +0.74 [+0.25, +1.23] ✓ | +0.76 [+0.23, +1.29] ✓ | +0.02 |
| DOGEUSDT | +1.06 [+0.57, +1.55] ✓ | +1.07 [+0.59, +1.55] ✓ | +0.01 |
| XRPUSDT | +1.27 [+0.57, +1.98] ✓ | +1.25 [+0.54, +1.97] ✓ | −0.02 |
| ADAUSDT | +1.58 [+0.10, +3.06] ✓ | +1.42 [−0.09, +2.93] | −0.16 |

(The change is the CNN's own change: ridge full is identical in both runs.)

* **H36** rested on 7 contracts against a threshold of 7, and on one core
  ADA's lower bound falls from +0.10 to −0.09 pp. What survives is "the CNN
  beats ridge on 6–7 of 9 contracts at 100 ms".
* **H39 (CNN):** on one core the CNN's gain over ridge on BTC is larger at
  5 s (+0.69 pp) than at 100 ms (+0.38 pp), so 8 of 9 instead of 9.
* **H37 and H40 are unchanged,** with the same counts: the CNN is worse than
  the trees on the same 7 contracts at 100 ms, and the quote filter with the
  CNN forecast is better than S0 on no contract. With the CNN forecast S1 is
  significantly worse than S0 on 3 of 9 contracts under the pessimistic queue
  model (6 above) and on 4 under the proportional one (4 above).
* The CNN's mean R² per contract moves by at most 0.16 pp at 100 ms and
  0.34 pp at 5 s. Per symbol-day the change is usually small (a median of
  0.07 pp, against a median range of 0.7 pp across the three seeds) but reaches
  2.5 pp on a day with an unstable seed. This is training noise that the
  day-to-day confidence intervals above do not include.

## J. Addendum (Phase 13): nine CNN seeds

Phase 13 refitted the CNN jobs of this phase with seeds 0–8, on one core
([results-phase13.md](results-phase13.md)). Seeds 0–2 reproduce Section I's
networks bit for bit.

* **H36 with nine seeds:** CI > 0 on 6 of 9 contracts at 100 ms (ADA +1.61
  [−0.22, +3.43]; BTC and SOL also include zero). Two new three-seed
  ensembles give 4 and 5 of 9, and only 2 of the 84 three-seed ensembles
  that can be formed from the nine seeds reach 7. The published 7 of 9 was a
  favourable draw.
* **H37 with nine seeds:** CI > 0 on 0 of 9; the CNN is significantly worse
  than the trees on 5 of 9 (7 with three seeds).
* A single CNN seed is below ridge on average at 100 ms (1.78% against
  1.90% R²); the CNN's edge over ridge comes from averaging seeds.

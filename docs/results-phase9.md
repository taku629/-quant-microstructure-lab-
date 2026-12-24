# Phase 9 results

Produced by `python scripts/run_phase9.py` (stages `data`, `fit`, `report`,
`repro`, and the exploratory `phase8-one-core`). Plan and pre-registered
hypotheses: [phase9-plan.md](phase9-plan.md), committed before any Phase 9
out-of-sample statistic was computed. All tables are in
[`reports/phase9/`](../reports/phase9/). The run configuration, library versions
and thread settings are in `run_metadata.json`. Rows and files marked
*exploratory* were **not** pre-registered.

**Addendum (Phase 15):** on two untouched blocks, 16 training days (with a
4-day half-life) beat 2 days by +0.62 pp for the trees and +1.49 pp for the
nine-seed CNN at 100 ms, so the learning-curve gain replicates
([results-phase15.md](results-phase15.md)).

> **Scope.** How does each forecaster's out-of-sample R² change with the number
> of training days? Four Binance USD-M perpetuals (BTCUSDT, SOLUSDT, LTCUSDT,
> ADAUSDT; relative tick 0.03–2.84 bps), 24 consecutive days
> 2023-11-07 … 2023-11-30. The last 8 days are test days. For each test day the
> models are trained on the **n ∈ {1, 2, 4, 8, 16} days before it**. The last
> 20% of the previous day is the validation slice for every n. n = 2 is Phase 8's
> protocol. Models: ridge and gradient-boosted trees (GBM) on the Phase 4
> hand-built features, ridge on the 32-step window, and Phase 8's causal CNN
> (three seeds averaged), all with Phase 8's settings. Horizons are 100 ms to 5 s.
> Nothing is traded. Uncertainty is mean ± 1.96 s.e. across the 8 test days of
> a symbol, with comparisons paired within the test day. R² is out of sample
> against a zero forecast, on non-overlapping test samples. Differences are in
> **percentage points (pp) of R²**. "CI > 0" means the lower end of that
> interval is above zero.

## A. Checks before analysis

* **Inputs.** All 96 symbol-days are complete. Each has 863,896–863,950 grid
  points of 100 ms, and the tick is constant within each symbol over the block.
  Book updates, trades and the SHA-256 of both source files are in
  `symbol_day_inputs.csv`.
* **One core per fit.** All 160 jobs ran on one CPU core with one XLA thread.
  The report stage checks this from each job's record (`cpu_cores`,
  `xla_threads` in `chosen_settings.csv`) and refuses to run otherwise. See G
  for why this matters.
* **Phase 8 protocol.** After the runner was refactored for n training days,
  Phase 8's own reproducibility check was still bit-identical (46 of 46 items;
  [plan](phase9-plan.md)).
* **Bit-for-bit reproducibility (passed).** See Section F.

## B. Learning curves at 100 ms (H41–H45)

Mean out-of-sample R² (%) over the 8 test days (`learning_curve.csv`;
[fig1](../reports/phase9/fig1_learning_curve_100ms.png)):

| symbol | model | n = 1 | n = 2 | n = 4 | n = 8 | n = 16 |
|---|---|---|---|---|---|---|
| BTCUSDT | ridge full | 3.25 | 4.15 | 4.43 | 4.74 | 4.34 |
| | ridge window | 3.30 | 3.70 | 3.54 | 3.91 | 3.76 |
| | GBM full | 4.69 | 5.07 | 5.78 | 6.29 | 6.56 |
| | CNN | 3.40 | 4.27 | 5.26 | 6.36 | **6.71** |
| SOLUSDT | ridge full | 2.68 | 2.81 | 2.92 | 2.95 | 2.84 |
| | ridge window | 2.98 | 3.06 | 3.15 | 3.10 | 2.94 |
| | GBM full | 3.48 | 3.64 | 3.83 | **3.95** | 3.84 |
| | CNN | 2.73 | 3.21 | 3.52 | 3.79 | 3.54 |
| LTCUSDT | ridge full | 1.36 | 1.41 | 1.27 | 1.42 | 1.65 |
| | ridge window | 1.50 | 1.63 | 1.87 | 1.79 | 1.78 |
| | GBM full | 2.40 | 2.80 | 3.06 | 3.22 | 3.28 |
| | CNN | 1.75 | 2.49 | 2.95 | 3.35 | **3.37** |
| ADAUSDT | ridge full | 2.03 | 2.03 | 2.07 | 2.08 | 2.03 |
| | ridge window | 3.03 | 3.12 | 3.24 | 3.15 | 3.06 |
| | GBM full | 4.82 | 5.26 | 5.52 | **5.82** | 5.64 |
| | CNN | 4.21 | 4.74 | 5.29 | 5.56 | 5.57 |

Paired differences, pp of R² (`paired.csv`); ✓ CI > 0, ✗ CI < 0:

| symbol | GBM full, n=16 − n=2 | CNN, n=16 − n=2 | ridge full, n=16 − n=2 | [CNN − GBM full], n=16 minus n=2 | CNN − GBM full, n=2 | CNN − GBM full, n=16 |
|---|---|---|---|---|---|---|
| BTCUSDT | +1.49 [+1.09, +1.89] ✓ | +2.44 [+1.48, +3.40] ✓ | +0.20 [−1.12, +1.51] | +0.95 [+0.16, +1.74] ✓ | −0.80 [−1.37, −0.22] ✗ | +0.15 [−0.49, +0.79] |
| SOLUSDT | +0.20 [+0.07, +0.33] ✓ | +0.33 [−0.29, +0.96] | +0.03 [−0.16, +0.22] | +0.13 [−0.40, +0.67] | −0.43 [−0.53, −0.33] ✗ | −0.29 [−0.74, +0.15] |
| LTCUSDT | +0.48 [+0.19, +0.78] ✓ | +0.88 [+0.45, +1.30] ✓ | +0.23 [+0.07, +0.39] ✓ | +0.39 [+0.04, +0.75] ✓ | −0.31 [−0.59, −0.03] ✗ | +0.08 [−0.11, +0.28] |
| ADAUSDT | +0.38 [+0.03, +0.73] ✓ | +0.83 [+0.55, +1.11] ✓ | +0.00 [−0.14, +0.14] | +0.45 [+0.29, +0.62] ✓ | −0.52 [−0.78, −0.26] ✗ | −0.06 [−0.26, +0.13] |

**H41 — supported (4 of 4).** The trees gain from 16 days of history over 2 on
every contract, by 0.2–1.5 pp (+5% to +29% of their n = 2 R²). The gain is
largest on BTC.

**H42 — supported (3 of 4, the threshold).** The CNN gains on BTC, LTC and ADA,
by 0.8–2.4 pp (+18% to +57%). On SOL the point estimate is +0.33 pp and the
interval includes zero. On four of SOL's eight n = 16 test days one of the
three seeds forecast almost nothing (Section E).

**H43 — supported (3 of 4).** The CNN gains more than the trees on BTC, LTC and
ADA, by 0.4–1.0 pp. On SOL the interval includes zero. On every contract the
CNN's point gain is the larger one, 1.6–2.2 times the trees' gain.

**H44 — supported (0 of 4), and the trees' lead is gone.** At n = 16 the CNN
beats the trees nowhere. It is also no longer worse anywhere: the four
differences are −0.29 to +0.15 pp, all with intervals that include zero. At
n = 2 the CNN was significantly worse than the trees on all four contracts
(−0.31 to −0.80 pp), as in Phase 8. More history removes the trees' advantage
at 100 ms but does not reverse it.

**H45 — supported (1 of 4).** ridge full gains from 16 days only on LTC
(+0.23 pp). Elsewhere the change is between 0.00 and +0.20 pp, and on BTC the
interval is ±1.3 pp wide. The window ridge does not gain anywhere either
(−0.12 to +0.15 pp, no interval excludes zero).

## C. Shape of the curve and other horizons (secondary)

Number of contracts with CI > 0 / CI < 0 (`paired.csv`;
[fig2](../reports/phase9/fig2_cnn_minus_gbm_by_training_days.png),
[fig3](../reports/phase9/fig3_learning_curve_5s.png)):

| comparison | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| GBM full, n=1 − n=2 | 0 / 3 | 0 / 3 | 0 / 1 | 0 / 2 |
| GBM full, n=4 − n=2 | 4 / 0 | 0 / 0 | 2 / 0 | 0 / 0 |
| GBM full, n=8 − n=2 | 4 / 0 | 1 / 0 | 0 / 0 | 1 / 0 |
| GBM full, n=16 − n=2 | 4 / 0 | 0 / 1 | 0 / 0 | 1 / 0 |
| GBM full, n=16 − n=8 *(exploratory)* | 1 / 1 | 0 / 3 | 0 / 2 | 0 / 0 |
| CNN, n=1 − n=2 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 1 |
| CNN, n=4 − n=2 | 4 / 0 | 2 / 0 | 2 / 0 | 1 / 0 |
| CNN, n=8 − n=2 | 4 / 0 | 3 / 0 | 1 / 0 | 1 / 0 |
| CNN, n=16 − n=2 | 3 / 0 | 1 / 0 | 0 / 0 | 0 / 0 |
| CNN, n=16 − n=8 *(exploratory)* | 0 / 0 | 0 / 1 | 0 / 2 | 1 / 0 |
| ridge full, n=1 − n=2 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| ridge full, n=16 − n=2 | 1 / 0 | 1 / 0 | 0 / 0 | 0 / 0 |
| ridge window, n=1 − n=2 | 0 / 3 | 0 / 3 | 0 / 4 | 0 / 1 |
| ridge window, n=16 − n=2 | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 0 |
| [CNN − GBM full], n=16 minus n=2 | 3 / 0 | 2 / 0 | 2 / 0 | 0 / 0 |
| CNN − GBM full, n=1 | 0 / 4 | 1 / 1 | 1 / 0 | 3 / 0 |
| CNN − GBM full, n=2 | 0 / 4 | 3 / 0 | 2 / 0 | 3 / 0 |
| CNN − GBM full, n=4 | 0 / 2 | 3 / 0 | 1 / 0 | 3 / 0 |
| CNN − GBM full, n=8 | 0 / 2 | 3 / 0 | 3 / 0 | 3 / 0 |
| CNN − GBM full, n=16 | 0 / 0 | 2 / 0 | 1 / 0 | 3 / 0 |
| GBM full − ridge full, n=2 | 4 / 0 | 4 / 0 | 4 / 0 | 1 / 1 |
| GBM full − ridge full, n=16 | 4 / 0 | 4 / 0 | 4 / 0 | 2 / 0 |
| CNN − ridge full, n=2 | 3 / 0 | 4 / 0 | 4 / 0 | 2 / 0 |
| CNN − ridge full, n=16 | 4 / 0 | 4 / 0 | 4 / 0 | 3 / 0 |

* **One day is too little for the non-linear models.** Training on the first
  80% of the previous day only (n = 1) is worse than n = 2 for the CNN on 4 of 4
  contracts at 100 ms to 1 s, and for the trees on 3 of 4 at 100 and 500 ms.
  It does not matter for ridge full.
* **Most of the gain comes by 8 days.** At 100 ms both the trees and the CNN
  are better at n = 4 and n = 8 than at n = 2 on all four contracts. From 8 to
  16 days *(exploratory comparison)* the CNN changes nowhere at 100 ms. The trees
  gain on BTC (+0.27 pp) and lose on SOL (−0.11 pp). At 500 ms and 1 s, 16 days
  are worse than 8 for the trees on 2–3 contracts and for the CNN on 1–2. SOL
  peaks at n = 8 for both models, and ADA for the trees. More days are also older days, so this
  design cannot tell whether the extra data stops helping or the older data
  starts to hurt.
* **History matters mainly at 100 ms.** At 500 ms to 5 s, 16 days instead of 2
  help the trees once (SOL, 5 s) and hurt them once (LTC, 500 ms). They help the
  CNN once (BTC, 500 ms). The CNN's gain over the trees still grows with history at
  500 ms and 1 s (2 of 4).
* **At 500 ms and beyond the CNN already beats the trees at n = 2** on 2–3
  of 4 contracts. In Phase 8 (the same protocol on other days, one day per month
  from August 2023 to March 2024) the CNN beat the trees on no contract at any
  horizon. For these four symbols it was worse at 100 ms on all four and at
  500 ms on LTC. Here, at 100 ms and n = 2, the CNN trails the trees by
  0.3–0.8 pp, against 0.9–1.6 pp in Phase 8. Which model is better beyond
  100 ms therefore depends on the period, as well as on the amount of
  history.
* At n = 16, both non-linear models beat ridge full on every contract at
  100 ms to 1 s.

## D. Chosen settings (secondary)

* **Boosting iterations.** The median number chosen at 100 ms is 66, 94.5,
  123, 134 and 94 for n = 1, 2, 4, 8 and 16. The 300 cap was reached on 10 of
  640 job-horizons (`chosen_settings.csv`):
  * 7 at 100 ms: BTC at n = 2 (1), 8 (2) and 16 (1); ADA at n = 8 (1) and 16 (2);
  * 1 at 500 ms: LTC, n = 16;
  * 2 at 5 s: SOL, n = 16.

  Six of the 10 are at n = 16 (of 128 n = 16 job-horizons). In Phase 8 the cap
  was never reached. On those days, the trees with 8–16 days of history may be
  held back by the cap. The plan fixed the cap so that n is the only thing that
  changes.
* **Network epochs.** The best validation epoch falls as n grows. By seed,
  the median is 11–14 at n = 1 and 5–6 at n = 16, because each pass covers more
  data. At most 26 epochs were run; the 30-epoch cap was never reached.
* **Ridge penalty.** At 100 ms the largest α (1.0) is chosen for ridge full on
  10 of 32 symbol-days at n = 1 and on 23 of 32 at n = 16. Phase 8 showed that a
  wider grid does not change ridge's test R² significantly (Phase 8, Section E).
  This was not re-checked here.

## E. CNN seeds (secondary)

* **The three-seed average beats the best single seed** on 94–100% of
  symbol-days at 100 ms, for every n. The median gain over the average single
  seed falls only slightly with n, from 0.59 pp at n = 1 to 0.49 pp at n = 16
  (`seeds.csv`).
* **A single seed has negative test R² at 100 ms** on 5.2% of symbol-days at
  n = 1 and 2, and on 1.0–2.1% at n = 4, 8 and 16 (Phase 8: 11% at n = 2).
* **One seed fails on SOL.** On 7 SOL jobs, CNN seed 1 has a test R² within
  0.2 pp of zero at all four horizons:
  * n = 2, 4 and 8: once each;
  * n = 16: 4 of 8 test days (2023-11-23, 24, 27 and 28).

  The other two seeds of the same jobs score 2.0–4.3% at 100 ms. This pattern fits a network
  that has collapsed to an almost constant output. Predictions are not stored,
  so this was not checked directly. The ensemble averages such a seed with
  the two working ones, which shrinks its forecast. SOL's mean seed range at
  100 ms and n = 16 is 2.05 pp, against 0.3–1.0 pp for every other symbol and n.
  SOL's weak CNN result in H42 and H43 includes these four days. They were not
  removed: the plan fixes the ensemble as the mean of three seeds.

## F. Reproducibility and compute

* **Pinned to one core.** Each fit process is pinned to one CPU core before
  JAX loads, so XLA runs one thread. BLAS, OpenMP and numba are pinned to one
  thread, as in Phase 8. Each job records its core and XLA thread count. With
  one core, the CNN's output was the same on every core of the machine and
  under contention from other jobs (synthetic check). Section G explains why
  this was added.
* **Refit check (passed).** BTCUSDT 2023-11-23 (n = 4) and ADAUSDT 2023-11-30
  (n = 8) were refitted from scratch after the full run, each on its own core
  while other stages ran on the other cores. All 36 items are identical
  (`reproducibility.csv`): the SHA-256 of every model's test-day predictions
  (each horizon and seed), every R² value and every chosen setting.
* **Restart check (passed).** The container restarted after 94 of 160 jobs
  (2026-12-15, about 01:06 UTC). The four jobs running at that moment were
  lost, and the scheduler was restarted. It skips completed jobs (a job's
  record is written last). Two jobs finished before the restart (BTCUSDT and
  ADAUSDT, 2023-11-23, n = 2) were then refitted. All 36 items were identical
  (`reproducibility_extra.csv`).
* Re-running the report stage reproduces every CSV file byte for byte
  (checked).
* **Compute.** The 160 jobs took 25.1 CPU-hours, against about 22 estimated in
  the plan. Four ran at a time, one per core, from 21:05 to 03:32 UTC (6.5 h,
  including the restart). Median time per job was 184, 275, 372, 711 and
  1,247 s for n = 1, 2, 4, 8 and 16. Median peak memory was 1.7, 2.0, 2.2, 2.6
  and 3.7 GB; the largest was 3.85 GB. These times include contention from the
  other three jobs. For about 25 minutes after the restart, they also include
  the restart check, which shared one core with a scheduled job.

**Phase 8 refitted on one core *(exploratory)*.** Phase 8's two
reproducibility symbol-days were refitted with every model pinned to one core.
They were then compared with Phase 8's cache, which XLA computed with 4 threads
(`phase8_one_core_r2.csv`, `phase8_one_core_settings.csv`):

* **Unchanged.** Ridge, trees and the MLP: their predictions are bit-identical,
  so on these two days the MLP does not depend on XLA's thread count. All
  chosen settings are identical, including every network's best epoch.
* **Changed.** The CNN's predictions differ for every seed on both days.
  * On DOGEUSDT 2024-03-01 the ensemble's R² changes by at most 0.06 pp, and
    single seeds by at most 0.28 pp.
  * On BTCUSDT 2023-08-01 one seed was already far below zero with 4 threads
    (−2.7% at 100 ms). On one core that seed falls to −8.6%. The ensemble's R²
    changes by −1.0 pp at 100 ms and +1.0 pp at 5 s (3.48% → 2.48% and
    5.07% → 6.11%).

The thread count changes the order of floating-point sums. For the CNN this
acts like another source of seed noise: small where the training is stable,
large where a seed is already unstable. Two symbol-days cannot show whether
Phase 8's CNN conclusions would change on one core. All 72 symbol-days were not
rerun. The same holds for Phase 9's CNN on a machine whose floating-point order
differs, such as another CPU type or other library versions.

*Update (Phase 10):* all 72 symbol-days were rerun on one core. Only the CNN
changed, and one of its verdicts, H36, did not hold (7 → 6 of 9). See
[results-phase10.md](results-phase10.md), Section F.

## G. Deviations from the plan

1. **Thread pinning.** The plan says "Every process runs single-threaded, as in
   Phase 8." Phase 8 did not run single-threaded. Its XLA flags did not limit
   JAX, which sized its CPU thread pool to the process's cores (4 here). On a
   synthetic fit, the CNN's output differed with 1, 2 and 4 visible cores.
   This was found during the Phase 9 fit stage, from its run times:
   * The first launch ran without core pinning. After 28 of 160 jobs it was
     stopped, and those 28 job files were set aside unread. Only run time and
     memory were read; no R² value was looked at.
   * Every fit process was then pinned to one core, and all 160 jobs were run
     from scratch.
   * Phase 8's documentation was corrected
     ([results-phase8.md](results-phase8.md), Section G).
2. **Memory budget.** The plan says 12.5 GB. With the measured peak of about
   3.5–3.8 GB at n = 16, only three such jobs fit in it. The budget was raised
   to 13.5 GB (the machine has about 16 GB) before the run whose results are
   reported here. It only affects scheduling.
3. **Container restart** during the fit stage (Section F). No job was dropped
   or rerun selectively: all 160 jobs come from completed runs.
4. **Added after the plan *(exploratory)*:**
   * the n = 16 − n = 8 comparisons (Section C);
   * the restart check (Section F);
   * the Phase 8 one-core refit (Section F).

## Interpretation and caveats

* **Phase 8's question "is it the amount of data?" gets a partial yes.** With
  two training days, trees on 8 hand-built features beat the CNN on 3.2 s of
  book history at 100 ms on every contract. With 8–16 days the two are
  indistinguishable. Both models improve with history, and the CNN improves
  1.6–2.2 times as much. Ridge does not improve at all, so it is the non-linear
  models that need more data.
* **More data did not make the network better than the trees** at 100 ms.
  The trees' iteration cap was reached on some n = 8–16 days, so the trees'
  learning curve may be understated there. The comparison at large n is
  between fixed settings, not tuned ones.
* **Beyond 8 days, little or nothing.** Whether extra data stops helping, or
  older days start to hurt, cannot be separated here. Both the amount and the
  age of the data change with n.
  *Follow-up:* Phase 10 found that older days are worth less per day, and
  Phase 11 that weighting the 16 days by recency (half-life 4 days) beats both
  16 equal days and the 8 most recent days for the trees, and less robustly
  for the CNN ([results-phase11.md](results-phase11.md)).
* **One month, four contracts.** All test days are in late November 2023.
  Consecutive test days are serially correlated, so the ±1.96 s.e. intervals
  may be too narrow. "≥ 3 of 4" is a weak cross-sectional test. Five
  hypotheses at four symbols each, with no multiplicity correction, as in
  earlier phases.
* **The CNN versus trees comparison beyond 100 ms differs from Phase 8** on
  these days, even at n = 2 (Section C). A comparison on one period is not a
  general ranking.
* **The CNN is sensitive to floating-point order.** On one Phase 8 day,
  changing only XLA's thread count moved its R² by 1 pp (Section F). Phase 9's
  results are bit-for-bit reproducible with the same libraries and CPU type.
  On other set-ups, per-day CNN numbers may differ. On the two days measured,
  the difference was 0.06 pp on one and 1.0 pp on the other, similar to the
  seed spread.
* **Small fixed network, one validation slice.** The validation slice (20% of
  one day) is the same for every n. It chooses the stopping epoch and the
  iterations, which is noisy. Seeds that fail are kept by design (one SOL seed
  on 4 of 8 days at n = 16). Larger networks, other architectures, tuning per
  n, and depth beyond L1 were not tried.

# Phase 12 results

Produced by `python scripts/run_phase12.py` (stages `check`, `fit`, `report`,
`repro`). Plan and pre-registered hypotheses: [phase12-plan.md](phase12-plan.md),
committed before any Phase 12 out-of-sample statistic was computed. All tables
are in [`reports/phase12/`](../reports/phase12/). Rows and files marked
*exploratory* were **not** pre-registered.

> **Scope.** Phase 11's CNN jobs, refitted with **nine seeds** (0, 1, …, 8)
> instead of three: four Binance USD-M perpetuals, test days 2023-11-23 …
> 2023-11-30, training on the 16 days before the test day with day weights of
> half-life H = 4 days or with equal weights. Nothing else changes. A seed sets
> the network's initial weights and the order of its training rows. An
> ensemble's forecast is the mean of its seeds' forecasts. The published
> ensemble is seeds 0-2. Seeds 3-5 and 6-8 are two new, independent ensembles
> of the same size, and seeds 0-8 is the nine-seed ensemble.
>
> Nothing is traded. Uncertainty is mean ± 1.96 s.e. across the 8 test days of
> a symbol, with comparisons paired within the test day. R² is out of sample
> against a zero forecast, on non-overlapping test samples. Differences are in
> **percentage points (pp) of R²**. "CI > 0" means the lower end of that
> interval is above zero, "CI < 0" that the upper end is below zero. In the
> tables, **bold** marks CI > 0 and *italics* CI < 0.

**Summary.** Both pre-registered hypotheses hold, against our expectation that
a new three-seed ensemble would pass H51 only about half the time. Recency
weighting (H = 4) helps the CNN at 100 ms on the same 3 of 4 contracts (SOL,
LTC, ADA) with seeds 3-5, with seeds 6-8 and with all nine seeds, and the
nine-seed result keeps 3 of 4 whichever test day is left out. Over all 84
three-seed ensembles that can be formed from the nine seeds, 80 give 3 of 4
and 4 give 2 of 4. The fragility reported in Phase 11 belonged to the
published ensemble: of the 84, seeds 0-2 is the only one that drops to 1 of 4
when a test day is left out. BTCUSDT is the contract that never passes; its
gain is within the seed noise. Single seeds are much noisier than ensembles:
a single seed passes on 3 of 4 for only 4 of the 9 seeds.

## A. Checks

* **Code path (passed, before the plan).** BTCUSDT 2023-11-23, H = 4, seeds
  0-2 through the networks-only path: 13 of 13 items identical to Phase 11's
  job (`path_check.csv`).
* **Seeds 0-2 against the published jobs, every job (passed).** For all 64
  jobs, the prediction digests, R² at all four horizons, best epoch and epochs
  run of seeds 0, 1 and 2, and the ensemble's R² recomputed from the stored
  predictions, are identical to Phase 11's H = 4 jobs and Phase 9's n = 16
  jobs (equal weights) (`published_check.csv`, all rows `True`). So seeds 0-2
  in this phase **are** the published ensemble, and seeds 3-8 were fitted on
  exactly the same rows.
* **One core per fit.** All 64 jobs ran on one CPU core and one XLA thread
  (`cpu_cores`, `xla_threads` in `chosen_settings.csv`; the report checks
  them).
* **Refit check.** See Section F.

## B. Recency weighting at 100 ms, by seed (H53, H54)

CNN with H = 4 minus CNN with equal weights, 100 ms, pp of R²
(`paired.csv`):

| ensemble | BTC | SOL | LTC | ADA | CI > 0 |
|---|---|---|---|---|---|
| seeds 0-2 (published) | +0.22 [-0.05, +0.49] | **+0.52 [+0.02, +1.02]** | **+0.29 [+0.17, +0.41]** | **+0.28 [+0.02, +0.54]** | 3 of 4 |
| seeds 3-5 | +0.08 [-0.15, +0.31] | **+0.52 [+0.23, +0.80]** | **+0.35 [+0.16, +0.54]** | **+0.32 [+0.23, +0.40]** | 3 of 4 |
| seeds 6-8 | +0.01 [-0.15, +0.17] | **+0.46 [+0.15, +0.76]** | **+0.28 [+0.05, +0.51]** | **+0.31 [+0.18, +0.43]** | 3 of 4 |
| seeds 0-8 | +0.11 [-0.06, +0.27] | **+0.45 [+0.11, +0.80]** | **+0.32 [+0.17, +0.47]** | **+0.29 [+0.20, +0.38]** | 3 of 4 |
| seed 0 | +0.58 [-0.17, +1.34] | **+0.58 [+0.12, +1.05]** | **+0.27 [+0.09, +0.44]** | **+0.30 [+0.06, +0.55]** | 3 of 4 |
| seed 1 | -0.23 [-0.59, +0.12] | +0.76 [-1.11, +2.63] | **+0.26 [+0.01, +0.51]** | **+0.32 [+0.07, +0.58]** | 2 of 4 |
| seed 2 | +0.15 [-0.42, +0.72] | **+0.47 [+0.11, +0.83]** | +0.13 [-0.25, +0.51] | +0.29 [-0.10, +0.68] | 1 of 4 |
| seed 3 | +0.07 [-0.20, +0.35] | **+0.78 [+0.40, +1.16]** | +0.23 [-0.05, +0.51] | **+0.27 [+0.12, +0.42]** | 2 of 4 |
| seed 4 | -0.08 [-0.62, +0.47] | **+0.36 [+0.06, +0.67]** | **+0.33 [+0.05, +0.61]** | **+0.32 [+0.22, +0.41]** | 3 of 4 |
| seed 5 | +0.16 [-0.18, +0.49] | **+0.63 [+0.26, +1.00]** | **+0.40 [+0.16, +0.63]** | **+0.37 [+0.10, +0.65]** | 3 of 4 |
| seed 6 | +0.06 [-0.42, +0.54] | **+0.64 [+0.09, +1.18]** | +0.24 [-0.04, +0.53] | **+0.24 [+0.05, +0.43]** | 2 of 4 |
| seed 7 | **+0.29 [+0.05, +0.53]** | **+0.43 [+0.15, +0.72]** | +0.21 [-0.05, +0.47] | **+0.40 [+0.15, +0.64]** | 3 of 4 |
| seed 8 | -0.11 [-0.42, +0.19] | **+0.65 [+0.34, +0.96]** | +0.35 [-0.02, +0.71] | **+0.37 [+0.14, +0.60]** | 2 of 4 |

No ensemble and no seed has CI < 0 on any contract.

Leave one test day out, number of contracts with CI > 0 at 100 ms
(`leave_one_day_out.csv`; columns are the day left out):

| ensemble | 11-23 | 11-24 | 11-25 | 11-26 | 11-27 | 11-28 | 11-29 | 11-30 |
|---|---|---|---|---|---|---|---|---|
| seeds 0-2 (published) | 3 | 2 | 1 | 2 | 1 | 1 | 2 | 2 |
| seeds 3-5 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| seeds 6-8 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| seeds 0-8 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

**Verdicts** (`hypotheses.csv`, `verdicts.csv`):

* **H53 (H51 replicates on new seeds): supported.** Seeds 3-5: CI > 0 on
  3 of 4. Seeds 6-8: CI > 0 on 3 of 4. Both are the same three contracts as
  the published ensemble (SOL, LTC, ADA), with point estimates within
  0.07 pp of the published ones on those contracts.
* **H54 (holds with nine seeds, robustly): supported.** Seeds 0-8: CI > 0 on
  3 of 4, and 3 of 4 with each of the 8 test days left out (all 9 counts are
  3).

The size of the gain with nine seeds is 0.29–0.45 pp on SOL, LTC and ADA
(5–12% of the nine-seed CNN's R² with equal weights, `seed_spread.csv`) and 0.11 pp on
BTC, where the interval includes zero.

## C. Three-seed ensembles and other horizons (secondary)

Over all 84 three-seed ensembles from the nine seeds, the number of contracts
with CI > 0 (`three_seed_count_distribution.csv`; the 84 overlap and are not
independent draws):

| horizon | 1 of 4 | 2 of 4 | 3 of 4 | 4 of 4 | ≥ 3 of 4 |
|---|---|---|---|---|---|
| 100 ms | 0 | 4 | 79 | 1 | 80 of 84 (95%) |
| 500 ms | 0 | 0 | 33 | 51 | 84 of 84 |
| 1 s | 0 | 5 | 62 | 17 | 79 of 84 (94%) |
| 5 s | 36 | 45 | 3 | 0 | 3 of 84 (4%) |

No three-seed ensemble has CI < 0 on any contract at any horizon. Among the
20 ensembles that share no seed with the published one (seeds from 3-8 only),
the 100 ms count is 3 of 4 for all 20 (`three_seed_ensembles.csv`).

*Exploratory* (`three_seed_by_symbol_exploratory.csv`): at 100 ms, ADA and LTC
have CI > 0 in 84 of 84 ensembles, SOL in 80 and BTC in 1. At 500 ms, BTC has
CI > 0 in 52 of 84, at 1 s in 17, at 5 s in 2.

*Exploratory* (`three_seed_leave_one_day_out_exploratory.csv`): applying the
leave-one-day-out rule of H54 to each three-seed ensemble at 100 ms, the
worst count over the 8 days left out is 3 for 46 ensembles, 2 for 37 and 1
for one: seeds 0-2, the published ensemble.

The named ensembles at the other horizons (`paired.csv`):

| horizon | seeds 0-2 | seeds 3-5 | seeds 6-8 | seeds 0-8 |
|---|---|---|---|---|
| 500 ms | 3 of 4 | 3 of 4 | 3 of 4 | 4 of 4 |
| 1 s | 3 of 4 | 3 of 4 | 3 of 4 | 4 of 4 |
| 5 s | 2 of 4 | 2 of 4 | 1 of 4 | 2 of 4 |

With nine seeds, BTC joins at 500 ms (+0.32 [+0.11, +0.54] pp) and 1 s
(+0.24 [+0.05, +0.42] pp). At 5 s the gain is 0.04–0.20 pp and CI > 0 on LTC
and ADA only. The leave-one-day-out counts for seeds 0-8 are 4 of 4 on every
day at 500 ms and 1 s, and 2–3 of 4 at 5 s (`leave_one_day_out.csv`).

## D. How noisy is a seed? (secondary)

Mean over symbols of the CNN's R² (pp), and the standard deviation of a test
day's R² across single seeds and across three-seed ensembles, averaged over
days (`seed_spread.csv`; both weightings pooled):

| horizon | R², one seed | R², three seeds | R², nine seeds | s.d., one seed | s.d., three seeds |
|---|---|---|---|---|---|
| 100 ms | 4.33 | 4.93 | 5.13 | 0.44 | 0.16 |
| 500 ms | 4.84 | 5.27 | 5.41 | 0.36 | 0.12 |
| 1 s | 4.74 | 5.09 | 5.21 | 0.32 | 0.12 |
| 5 s | 3.92 | 4.14 | 4.22 | 0.23 | 0.10 |

* **The seed noise on a day is as large as the effect.** At 100 ms, a single
  seed's R² on a given day varies by 0.44 pp (s.d.) across seeds; the recency
  gain is 0.3–0.5 pp. Averaging three seeds cuts the spread to 0.16 pp. This
  is why single seeds pass H51 on 1–3 of 4 while ensembles pass on 3.
* **The spread is largest on SOL and BTC.** At 100 ms, one seed's s.d. is
  0.66–0.76 pp on SOL and 0.54 pp on BTC, against 0.19–0.32 pp on ADA and
  LTC.
* **More seeds help R², with diminishing returns.** At 100 ms, three seeds
  add 0.61 pp over one, and nine add a further 0.20 pp over three. The gain
  from nine seeds is the same with both weightings to within 0.04 pp on each
  contract and horizon, so it does not change the recency comparison.

So a three-seed CNN, as published in Phases 8–11, is on average about 0.2 pp
of R² below a nine-seed CNN on the same data (0.1–0.3 pp by contract at
100 ms). The
CNN-against-trees comparisons of earlier phases were not refitted here.

## E. Settings (secondary)

The stopping epoch is chosen on validation for each seed separately
(`chosen_settings.csv`). Across the 576 seed-jobs, the best epoch ranges from
1 to 24 and the number of epochs run from 4 to 27, out of at most 30.

## F. Reproducibility and compute

* **Refit check (`reproducibility.csv`).** ADAUSDT 2023-11-27 with equal
  weights was refitted from scratch after the main run (about 1 hour in one
  process). All 13 items are bit-identical: the prediction digests of all
  nine seeds and of the ensemble, all R² values, the chosen settings and the
  stored test predictions. The job was first fitted after the third container
  restart, in a fresh container. The first run of this check reported the stored
  predictions as different because of a bug in the comparison (Section G);
  the table is from the second run.
* **Report.** Rerunning the report stage reproduces every pre-registered
  table and the figure byte for byte (Section G).
* **Compute.** 64 jobs, 67.2 CPU-hours (the plan estimated about 60): a median
  of 3,619 s per job (2,111–6,258 s), peak memory 3.62–3.81 GB per job. Three
  jobs ran at a time on the 4-core, 16 GB container: about 24 hours of
  wall-clock time, including three container restarts (Section G). Fit times
  count only the run that finished; the partly fitted jobs lost at the
  restarts are not counted. The stored test predictions take 5.5 GB in the
  git-ignored `data/processed/phase12/`.
* Library versions are in `run_metadata.json`.

## G. Deviations from the plan

* **Container restarts.** The container restarted three times during the fit
  stage. Each time, the jobs that were running were lost and refitted from
  scratch on the next run; the finished jobs were kept, as the plan allows
  (each job is cached when it finishes). Seeds 0-2 of every job, including
  the refitted ones, are bit-identical to the published jobs (Section A).
* **Refit check run twice.** The first run reported 12 of 13 items
  identical and "stored test predictions" as different. The stored labels
  hold one missing value (NaN) per horizon, for the last sample of the day,
  which every R² skips; an exact array comparison counts NaN as unequal to
  itself. The comparison was changed to treat NaN as equal to NaN (commit
  `4b00d97`) and the check was rerun from scratch: 13 of 13 identical. All
  prediction digests matched in both runs.
* **Exploratory additions.** The per-contract counts over the 84 three-seed
  ensembles and their leave-one-day-out counts
  (`three_seed_by_symbol_exploratory.csv`,
  `three_seed_leave_one_day_out_exploratory.csv`) were added to the report
  after the results were seen. Rerunning the report with them left every
  other output byte-identical. They change no verdict.

## Interpretation and caveats

* **The CNN's recency gain is real at the ensemble level, on the same three
  contracts.** Phase 11's H51 passed narrowly and looked fragile. With new
  seeds it replicates twice, and with nine seeds it survives leaving out any
  test day. The gain itself (+0.3 to +0.5 pp at 100 ms on SOL, LTC and ADA)
  barely moves between ensembles.
* **The fragility was the published draw.** Of the 84 three-seed ensembles,
  seeds 0-2 is the least robust to leaving out a day. Phase 12 was started
  *because* that draw looked fragile, so it was selected for being extreme;
  this is what regression to the mean looks like. A verdict that rests on one
  three-seed ensemble can be far from typical even when the ensemble's own
  intervals look fine: the confidence intervals in this lab measure
  day-to-day variation, not seed variation.
* **BTC is not helped at 100 ms.** Its gain is 0.01–0.22 pp across the named
  ensembles and the seeds disagree in sign; BTC has the largest seed noise.
  The trees showed the same in Phase 11 (−0.00 pp). With nine seeds BTC
  gains at 500 ms and 1 s, but only 17–52 of 84 three-seed ensembles see
  that, so it should not be read as robust.
* **Counts of contracts are a coarse statistic.** With four contracts, a
  single interval crossing zero moves the verdict. Here the gain on SOL, LTC
  and ADA is clear of zero by a margin that seed choice does not erase, and
  BTC's is not; that, more than "3 of 4", is the finding.
* **What this does not show.** Seeds are one source of training noise. The
  summation order (Phase 10) and library versions were held fixed. The test
  days and contracts are those of Phase 11, so this measures how much the
  verdict depends on the seeds, on the same data; it is not a test of
  recency weighting on new data. Consecutive test days are serially
  correlated.
* **For later phases:** CNN verdicts should be based on more than three
  seeds, or at least checked against a second, disjoint ensemble. The
  leave-one-day-out rule of H54 is cheap and was informative here.

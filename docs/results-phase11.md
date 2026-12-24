# Phase 11 results

Produced by `python scripts/run_phase11.py` (stages `check`, `fit`, `report`,
`repro`). Plan and pre-registered hypotheses: [phase11-plan.md](phase11-plan.md),
committed before any Phase 11 out-of-sample statistic was computed. All tables
are in [`reports/phase11/`](../reports/phase11/). Rows and files marked
*exploratory* were **not** pre-registered.

**Addendum (Phase 15):** on two untouched blocks (July 2023, February 2024),
H = 4 does **not** beat equal weights: −0.03 pp for the trees and −0.07 pp
for the nine-seed CNN at 100 ms, both intervals including zero. The gain of
16 days over 2 replicates. The recency result here is specific to this
block ([results-phase15.md](results-phase15.md)).

> **Scope.** Same panel, models and settings as Phases 9 and 10: four Binance
> USD-M perpetuals, test days 2023-11-23 … 2023-11-30, ridge on 8 hand-built
> features (ridge full), ridge on the 32-step window (ridge window),
> gradient-boosted trees (GBM) and the Phase 8 CNN. Every model is trained on
> the **16 days before the test day, with each day weighted 2^(−a/H)**: a is
> the day's age (0 for the day before the test day), H the half-life, 2, 4 or
> 8 days. The baseline is equal weights through the same code path.
> Validation (the last 20% of the day before the test day) and test rows are
> unweighted and the same for every weighting.
>
> Nothing is traded. Uncertainty is mean ± 1.96 s.e. across the 8 test days of
> a symbol, with comparisons paired within the test day. R² is out of sample
> against a zero forecast, on non-overlapping test samples. Differences are in
> **percentage points (pp) of R²**. "CI > 0" means the lower end of that
> interval is above zero, "CI < 0" that the upper end is below zero. In the
> tables, **bold** marks CI > 0 and *italics* CI < 0.

**Summary.** All three pre-registered hypotheses hold. With a half-life of
4 days, the trees gain 0.19–0.42 pp of R² at 100 ms on 3 of 4 contracts
(5–7% of their R²) and the CNN 0.28–0.52 pp on 3 of 4 (5–15%). Ridge on 8
summary features gains on none. The CNN's result is fragile: leave out any one
of the 8 test days, except the first, and it holds on only 1 or 2 of 4. The
trees' result holds on 3 of 4 whichever day is left out. Weighted training
also beats training on the 4 or 8 most recent days alone: keeping the old
days with a small weight is better than both keeping them at full weight and
dropping them.

## A. Checks

* **Unchanged code paths (passed, before the plan).** After the changes for
  Phase 11, Phase 9's refit check (36 of 36 items), Phase 10's code-path check
  (18 of 18) and Phase 8's refit check in its published 4-thread setting
  (46 of 46) are bit-identical.
* **Equal weights through the weighted code path.** On BTCUSDT 2023-11-23
  (before the plan; `path_check.csv`), the CNN was bit-identical to Phase 9's
  n = 16 job, and both ridge models agreed to 4e-16 in R². The trees did not:
  scikit-learn draws the rows for its bin edges differently once weights are
  passed, even unit weights. On all 32 symbol-days (the equal-weight baseline
  jobs, `paired.csv`, "code path" rows):
  * ridge full and ridge window: same penalties everywhere, R² identical to
    print precision;
  * trees: the chosen number of iterations differs on 25–27 of 32 symbol-days
    per horizon. The daily R² moves by a median of 0.03 pp at 100 ms (largest
    0.18 pp) and by up to 0.34 pp at 5 s, with no systematic sign: the mean
    difference has CI > 0 or CI < 0 on 0 of 4 contracts at every horizon.

  This is why the trees' baseline was refitted through the weighted path.
* **One core per fit.** All 128 jobs ran on one CPU core. The 96 weighted jobs
  ran XLA on one thread. The 32 equal-weight jobs fit no network, so XLA
  started no thread there (`cpu_cores`, `xla_threads` in
  `chosen_settings.csv`; the report checks them, see Section I).
* **Refit check.** See Section H.

## B. Recency weighting at 100 ms (H50–H52)

Mean out-of-sample R² (%) over the 8 test days (`r2_by_weighting.csv`;
[fig1](../reports/phase11/fig1_r2_by_half_life_100ms.png)). "equal": 16 days,
equal weights. "4 recent" and "8 recent": Phase 9's n = 4 and n = 8 jobs, the
most recent 4 or 8 days, unweighted.

| symbol | model | 4 recent | 8 recent | equal | H = 8 | H = 4 | H = 2 |
|---|---|---|---|---|---|---|---|
| BTCUSDT | ridge full | 4.43 | 4.74 | 4.34 | 4.53 | 4.64 | 4.57 |
| | ridge window | 3.54 | 3.91 | 3.76 | 3.87 | 3.92 | 3.86 |
| | GBM full | 5.78 | 6.29 | 6.56 | 6.57 | 6.55 | 6.35 |
| | CNN | 5.26 | 6.36 | 6.71 | 7.05 | 6.94 | 6.44 |
| SOLUSDT | ridge full | 2.92 | 2.95 | 2.84 | 2.88 | 2.95 | 2.96 |
| | ridge window | 3.15 | 3.10 | 2.94 | 3.00 | 3.10 | 3.18 |
| | GBM full | 3.83 | 3.95 | 3.84 | 3.93 | 4.03 | 4.05 |
| | CNN | 3.52 | 3.79 | 3.54 | 3.86 | 4.07 | 3.87 |
| LTCUSDT | ridge full | 1.27 | 1.42 | 1.65 | 1.63 | 1.60 | 1.10 |
| | ridge window | 1.87 | 1.79 | 1.78 | 1.81 | 1.87 | 1.84 |
| | GBM full | 3.06 | 3.22 | 3.33 | 3.52 | 3.58 | 3.67 |
| | CNN | 2.95 | 3.35 | 3.37 | 3.55 | 3.65 | 3.49 |
| ADAUSDT | ridge full | 2.07 | 2.08 | 2.03 | 2.01 | 2.12 | 2.10 |
| | ridge window | 3.24 | 3.15 | 3.06 | 3.13 | 3.15 | 3.16 |
| | GBM full | 5.52 | 5.82 | 5.65 | 5.92 | 6.07 | 6.10 |
| | CNN | 5.29 | 5.56 | 5.57 | 5.80 | 5.85 | 5.81 |

Weighted minus equal weights, 100 ms, paired within the test day (pp;
`paired.csv`):

| symbol | model | H = 8 | H = 4 | H = 2 |
|---|---|---|---|---|
| BTCUSDT | ridge full | +0.19 [−0.09, +0.47] | +0.29 [−0.10, +0.69] | +0.22 [−0.23, +0.67] |
| SOLUSDT | ridge full | +0.05 [−0.05, +0.14] | +0.12 [−0.02, +0.25] | **+0.13 [+0.00, +0.26]** |
| LTCUSDT | ridge full | −0.02 [−0.06, +0.03] | −0.04 [−0.16, +0.07] | −0.55 [−1.37, +0.28] |
| ADAUSDT | ridge full | −0.01 [−0.04, +0.02] | +0.10 [−0.04, +0.23] | +0.07 [−0.06, +0.20] |
| BTCUSDT | ridge window | **+0.11 [+0.03, +0.20]** | **+0.16 [+0.03, +0.29]** | +0.10 [−0.09, +0.29] |
| SOLUSDT | ridge window | +0.05 [−0.02, +0.12] | **+0.15 [+0.04, +0.27]** | **+0.24 [+0.11, +0.37]** |
| LTCUSDT | ridge window | +0.03 [−0.02, +0.08] | +0.09 [−0.02, +0.20] | +0.06 [−0.09, +0.21] |
| ADAUSDT | ridge window | **+0.07 [+0.03, +0.11]** | **+0.09 [+0.02, +0.15]** | **+0.09 [+0.00, +0.19]** |
| BTCUSDT | GBM full | +0.02 [−0.08, +0.11] | −0.00 [−0.11, +0.11] | *−0.21 [−0.37, −0.05]* |
| SOLUSDT | GBM full | **+0.10 [+0.05, +0.15]** | **+0.19 [+0.11, +0.27]** | **+0.21 [+0.15, +0.28]** |
| LTCUSDT | GBM full | **+0.18 [+0.06, +0.30]** | **+0.24 [+0.13, +0.36]** | **+0.33 [+0.17, +0.49]** |
| ADAUSDT | GBM full | **+0.27 [+0.13, +0.41]** | **+0.42 [+0.23, +0.61]** | **+0.45 [+0.21, +0.70]** |
| BTCUSDT | CNN | **+0.33 [+0.14, +0.52]** | +0.22 [−0.05, +0.49] | −0.27 [−0.62, +0.09] |
| SOLUSDT | CNN | +0.32 [−0.10, +0.73] | **+0.52 [+0.02, +1.02]** | +0.32 [−0.25, +0.90] |
| LTCUSDT | CNN | **+0.18 [+0.08, +0.29]** | **+0.29 [+0.17, +0.41]** | +0.13 [−0.07, +0.32] |
| ADAUSDT | CNN | **+0.23 [+0.07, +0.40]** | **+0.28 [+0.02, +0.54]** | +0.24 [−0.00, +0.48] |

| | criterion (H = 4 − equal, 100 ms) | CI > 0 | CI < 0 | verdict |
|---|---|---|---|---|
| H50 | GBM full: CI > 0 on ≥ 3 of 4 | 3 | 0 | **supported** |
| H51 | CNN: CI > 0 on ≥ 3 of 4 | 3 | 0 | **supported, fragile** (see below) |
| H52 | ridge full: CI > 0 on at most 1 of 4 | 0 | 0 | **supported** |

* **H50.** The trees gain on SOL, LTC and ADA, by 5–7% of their R². On BTC
  the difference is zero (−0.00 [−0.11, +0.11]). H = 4 beats equal weights
  on 27 of the 32 symbol-days.
* **H51.** The CNN's point estimate is positive on all 4 contracts, and H = 4
  beats equal weights on 26 of 32 symbol-days. But two of the three
  intervals that clear zero do so by 0.02 pp (SOL, ADA).
* **H52.** ridge full gains on none of the 4 contracts. Its point estimates
  are small and of both signs.

**How robust are H50 and H51? (exploratory; `robustness_exploratory.csv`)**

* **One test day left out.** The pre-registered count, recomputed on the
  other 7 days:
  * trees: 3 of 4 whichever day is left out;
  * CNN: 3 of 4 only when 2023-11-23 is left out. Leaving out any other day
    gives 1 of 4 (2023-11-25, 27, 28) or 2 of 4 (2023-11-24, 26, 29, 30);
  * ridge full: 0 of 4, or 1 of 4 when 2023-11-27 is left out; H52 holds
    either way.
* **Each CNN seed on its own** (H = 4 − equal for that seed): CI > 0 on 3, 2
  and 1 of 4 for seeds 0, 1 and 2.

So H51 is supported by the pre-registered rule, but it does not survive
leaving out most single days. It is marked fragile, as H36 was in Phase 10.
H50 does not depend on any single day.

*Follow-up (Phase 12, [results-phase12.md](results-phase12.md)).* Refitted
with nine seeds, the CNN's gain replicates on two new three-seed ensembles
(seeds 3-5 and 6-8: 3 of 4 each, on the same contracts) and on the nine-seed
ensemble, which keeps 3 of 4 whichever test day is left out. Of the 84
three-seed ensembles from the nine seeds, 80 give 3 of 4; the published
seeds 0-2 is the least robust of them. The fragility above was the seed
draw, not the effect.

## C. The shape over H, and other horizons (secondary)

Number of contracts with CI > 0 / CI < 0, weighted minus equal weights
(`paired.csv`):

| model | H | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|---|
| ridge full | 8 | 0 / 0 | 1 / 1 | 2 / 0 | 2 / 0 |
| | 4 | 0 / 0 | 1 / 1 | 0 / 0 | 2 / 0 |
| | 2 | 1 / 0 | 1 / 1 | 0 / 0 | 0 / 0 |
| ridge window | 8 | 2 / 0 | 3 / 0 | 3 / 0 | 2 / 0 |
| | 4 | 3 / 0 | 2 / 0 | 2 / 0 | 2 / 0 |
| | 2 | 2 / 0 | 2 / 0 | 1 / 0 | 2 / 0 |
| GBM full | 8 | 3 / 0 | 3 / 0 | 2 / 0 | 2 / 0 |
| | 4 | 3 / 0 | 2 / 0 | 3 / 0 | 0 / 0 |
| | 2 | 3 / 1 | 3 / 0 | 2 / 0 | 1 / 0 |
| CNN | 8 | 3 / 0 | 2 / 0 | 2 / 0 | 2 / 0 |
| | 4 | 3 / 0 | 3 / 0 | 3 / 0 | 2 / 0 |
| | 2 | 0 / 0 | 3 / 0 | 3 / 0 | 1 / 0 |

H = 4 − equal at the longer horizons (pp):

| model | horizon | BTCUSDT | SOLUSDT | LTCUSDT | ADAUSDT |
|---|---|---|---|---|---|
| GBM full | 500 ms | +0.11 [−0.00, +0.22] | **+0.09 [+0.08, +0.11]** | +0.09 [−0.12, +0.29] | **+0.20 [+0.11, +0.29]** |
| | 1 s | **+0.15 [+0.04, +0.26]** | +0.04 [−0.03, +0.10] | **+0.11 [+0.01, +0.20]** | **+0.15 [+0.12, +0.18]** |
| | 5 s | +0.09 [−0.08, +0.26] | −0.00 [−0.09, +0.08] | −0.02 [−0.11, +0.07] | +0.08 [−0.00, +0.16] |
| CNN | 500 ms | +0.14 [−0.10, +0.39] | **+0.26 [+0.08, +0.45]** | **+0.40 [+0.18, +0.62]** | **+0.32 [+0.11, +0.53]** |
| | 1 s | +0.09 [−0.37, +0.56] | **+0.16 [+0.03, +0.29]** | **+0.30 [+0.12, +0.47]** | **+0.25 [+0.14, +0.36]** |
| | 5 s | +0.16 [−0.03, +0.34] | +0.08 [−0.01, +0.16] | **+0.09 [+0.04, +0.15]** | **+0.24 [+0.08, +0.39]** |

* **The gain does not need a precise half-life, but H = 2 is too short for the
  CNN at 100 ms and for the trees on BTC.** The trees gain on 3 of 4 at
  100 ms with H = 2, 4 or 8. On BTC, H = 2 makes them worse (−0.21 pp). The
  CNN gains on 3 of 4 with H = 4 or 8, on none with H = 2 at 100 ms (BTC
  −0.27 pp), but on 3 of 4 with H = 2 at 500 ms and 1 s.
* **No contract and horizon loses with H = 4 or 8 for the trees or the CNN.**
  The only CI < 0 among them is the trees on BTC with H = 2 at 100 ms.
* **The gain fades at 5 s for the trees** (H = 4: 0 of 4) **but not for the
  CNN** (2 of 4).
* **A linear model on the raw window gains too.** ridge window gains on 1–3
  of 4 at every horizon and half-life (by 0.03–0.25 pp where CI > 0) and loses
  on none. The linear model that does not gain is ridge full, on 8 summary
  features.
* **ridge full is unstable when recent days get the weight.** Its largest
  movements are single bad days. On BTC 2023-11-25 at 1 s, ridge full scores
  −9.6% with H = 4, against +0.2% with equal weights; the 4 and 8 most recent
  days alone give −10.4% and −7.7% on the same day. The same day on LTC at
  100 ms gives −3.4% with H = 2. So the instability comes with the recent
  days, not with the way they are weighted. ridge full also loses a little on
  ADA at 500 ms with every half-life (−0.02 to −0.10 pp, CI < 0).

## D. Against the most recent days alone (secondary)

Weighting keeps the old days with a small weight. The alternative is to drop
them: Phase 9's n = 4 and n = 8 jobs. H = 4 minus these, 100 ms (pp; these
comparisons cross code paths, which moves the trees by a median of 0.03 pp a
day, Section A):

| model | minus | BTCUSDT | SOLUSDT | LTCUSDT | ADAUSDT |
|---|---|---|---|---|---|
| GBM full | 4 recent | **+0.77 [+0.57, +0.97]** | **+0.20 [+0.08, +0.32]** | **+0.51 [+0.25, +0.78]** | **+0.54 [+0.35, +0.73]** |
| | 8 recent | **+0.26 [+0.13, +0.39]** | **+0.08 [+0.04, +0.11]** | **+0.36 [+0.13, +0.59]** | **+0.25 [+0.19, +0.30]** |
| CNN | 4 recent | **+1.68 [+1.21, +2.15]** | **+0.55 [+0.33, +0.77]** | **+0.70 [+0.45, +0.95]** | **+0.56 [+0.37, +0.75]** |
| | 8 recent | **+0.58 [+0.10, +1.06]** | +0.27 [−0.02, +0.57] | **+0.30 [+0.11, +0.49]** | **+0.29 [+0.17, +0.41]** |
| ridge full | 8 recent | −0.11 [−0.43, +0.22] | +0.00 [−0.02, +0.02] | +0.18 [−0.13, +0.49] | +0.04 [−0.02, +0.10] |

* At 100 ms, H = 4 beats the 8 most recent days on 4 of 4 contracts for the
  trees and 3 of 4 for the CNN, and the 4 most recent days on 4 of 4 for
  both. Every half-life beats the 4 most recent days on 4 of 4 for both
  models.
* At longer horizons the edge over the 8 most recent days narrows for the
  trees (1 of 4 at 500 ms, 1 s and 5 s) but stays for the CNN (3 of 4 at
  500 ms and 5 s, 1 of 4 at 1 s).

## E. The CNN against the trees (secondary)

Both models gain from weighting, by similar amounts, so their gap barely
moves. [CNN − GBM full] with H = 4 minus the same with equal weights has
CI > 0 or < 0 on 0 of 4 contracts at 100 ms, 500 ms and 1 s, and on 1 of 4 at
5 s (LTC, +0.11 pp). CNN − GBM full (`paired.csv`):

| training | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| equal | 0 / 0 | 2 / 0 | 1 / 0 | 3 / 0 |
| H = 8 | 0 / 0 | 3 / 0 | 2 / 0 | 3 / 0 |
| H = 4 | 0 / 0 | 3 / 0 | 2 / 0 | 4 / 0 |
| H = 2 | 0 / 2 | 3 / 0 | 3 / 0 | 3 / 0 |

(CI > 0 / CI < 0, of 4 contracts.) At 100 ms the CNN beats the trees on no
contract with any weighting, as in Phases 8 and 9. At 500 ms to 5 s it leads
on 1–4 of 4, slightly more often with recency weights than with equal
weights.

## F. Half-life chosen on validation (exploratory)

For each symbol, test day, model and horizon, the half-life in {2, 4, 8} with
the highest validation R² was taken (`validation_r2.csv`,
`validation_choice_counts.csv`). Equal weights were not a candidate (the
CNN's equal-weight jobs are Phase 9's, which did not record a validation R²).

* **Validation favours the shortest half-life.** H = 2 is chosen on 12–20 of
  32 symbol-days per horizon for the trees and ridge full, and on 17–23 for
  ridge window. The CNN is split (100 ms: 7, 15 and 10 for H = 2, 4, 8).
  Validation is the end of the day before the test day, the day that H = 2
  weights most, so this choice leans short by construction.
* **Against equal weights at 100 ms:** CNN CI > 0 on 4 of 4 (+0.29 to
  +0.53 pp), trees 3 of 4, ridge window 3 of 4, ridge full 0 of 4. The levels
  are within 0.13 pp of fixed H = 4 for the trees and the CNN, so choosing H
  on validation did not clearly improve on fixing H = 4 in advance (no paired
  test of the two was run).

## G. Settings and seeds (secondary)

* **Trees fitted with recency weights run longer.** Median boosting
  iterations at 100 ms: 87 with equal weights, 89.5 (H = 2), 112 (H = 4) and
  104 (H = 8); at 1 s: 38.5, 71, 66 and 74.5 (`chosen_settings.csv`). In
  Phase 10, trees fitted on old data stopped early. Validation is on the
  newest day, so a plausible reading is that a model that leans on recent
  days keeps improving on it for longer.
* **CNN epochs.** Median best epoch 6–7 with H = 4 (5–6 for Phase 9's equal
  weights); no seed ran all 30 epochs.
* **Ridge penalties (medians).** ridge window at 100 ms drops from 1 to 0.1
  with every half-life. ridge full drops at 100 ms with H = 2 (1 → 0.1) and at
  5 s (0.1 → 0.01 with H = 2 and 4). The other medians are unchanged.
* **Seeds.** A single seed has negative test R² at 100 ms on 4, 3 and 3 of 96
  seed-days with H = 2, 4 and 8, against 2 of 96 with equal weights
  (`r2_daily.csv`). The three-seed average beats the average seed by similar
  amounts for every weighting (`seeds.csv`). SOL's seed 1 has a near-zero
  forecast (test R² within 0.2 pp of zero at all four horizons) on 1, 2 and
  4 test days with H = 2, 4 and 8, and on 4 with equal weights (Phase 9's
  known case). Weighting does not cause it.

## H. Reproducibility and compute

* **Refit check (`reproducibility.csv`).** SOLUSDT 2023-11-25 with H = 4 and
  LTCUSDT 2023-11-28 with H = 2 were refitted from scratch after the main run
  (45 min in one process).
  All 38 items are bit-identical: the prediction digests of every model,
  horizon and CNN seed, all R² values, the chosen settings and the
  validation R². The SOL job was first fitted before the container restart
  (Section I) and the LTC job after it.
* **Report.** Rerunning the report stage reproduces every table and figure
  byte for byte (5 s).
* **Compute.** 128 jobs, 39.6 CPU-hours:
  * the 32 equal-weight jobs (no network): 2.0 CPU-hours, a median of 226 s
    each;
  * the 96 weighted jobs: 37.5 CPU-hours, a median of 1,338 s each
    (891–2,344 s), against 1,247 s for Phase 9's n = 16 jobs;
  * peak memory 3.70–3.87 GB per job.

  Three jobs ran at a time on the 4-core, 16 GB container: about 13.7 hours of
  wall-clock time, including one container restart (below).
* Library versions are in `run_metadata.json`.

## I. Deviations from the plan

* **XLA thread check for the equal-weight jobs.** The plan said the report
  refuses to run unless every job ran on one XLA thread. The equal-weight
  jobs fit no network, so JAX never starts and the job records 0 XLA threads.
  The check was changed to accept 0 or 1 for those jobs only (commit
  `abe41a3`, after the plan and before any weighted result was seen). The
  weighted jobs all recorded 1.
* **Container restart.** The container restarted during the fit stage. Three
  H = 2 jobs that were running were lost and refitted from scratch; the 118
  finished jobs were kept, as the plan allows (each job is cached when it
  finishes).
* **Exploratory additions.** The leave-one-day-out and single-seed counts in
  Section B (`robustness_exploratory.csv`) were added to the report after the
  results were seen. They change no verdict.

## Interpretation and caveats

* **Old days are worth keeping, at a lower weight.** Phase 9 found that the
  trees and the CNN gain from more days, but little beyond 8. Phase 10 found
  that old days are worse days. Weighting reconciles the two: with a
  half-life of 4 days (about 10 effective days), the trees beat both 16 equal
  days and the 8 most recent days on 3–4 of 4 contracts at 100 ms. The gain
  is modest: 0.2–0.4 pp for the trees, against the 0.3–1.2 pp they lost in
  Phase 10 on 13–16-day-old data.
* **It is the flexible models that care,** as in Phase 10. The linear model on
  8 summary features does not gain. The linear model on the raw 32-step
  window does, a little. What goes stale may be in the detail that summary
  features average away; this is not tested.
* **The CNN's gain is consistent in sign but not robust per contract.** Its
  point estimates with H = 4 are positive on 4 of 4 contracts at all four
  horizons, but the count of contracts with CI > 0 depends on single days and
  single seeds.
  Phase 10 showed that the CNN's daily R² moves by a median of 0.07 pp when
  only the summation order changes; its gains here are 0.2–0.5 pp.
* **Weights and effective sample size move together** (plan caveat). H = 4
  has about 10 effective days. It beats 16 equal days, which have more
  effective days, so recency matters. It also beats the 8 most recent days
  unweighted, which have fewer, so part of that edge may be the extra data.
  The design does not separate the two cleanly.
* **Settings were not re-tuned for the weights.** The trees choose more
  iterations under weighting; other settings may also be off.
* **One month, one regime, four contracts, 8 test days,** as in Phases 9 and
  10. Consecutive test days are serially correlated.

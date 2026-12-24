# Phase 13 results

Produced by `python scripts/run_phase13.py` (stages `check`, `fit`, `report`,
`repro`). Plan and pre-registered hypotheses: [phase13-plan.md](phase13-plan.md),
committed before any Phase 13 out-of-sample statistic was computed. All tables
are in [`reports/phase13/`](../reports/phase13/).

> **Follow-up (Phase 14).** The same job on 8 untouched test days gives the
> same picture: CNN − ridge is positive pooled (+1.09 pp) but CI > 0 on 6 of
> 9 contracts, with BNB, SOL and XRP missing; no single seed beats ridge. See
> [results-phase14.md](results-phase14.md).

> **Scope.** Phase 8's CNN jobs, refitted with **nine seeds** (0, 1, …, 8)
> instead of three. The data are nine Binance USD-M perpetuals with 8
> walk-forward test days (the first of each month, 2023-08-01 … 2024-03-01).
> Each test day trains on the two previous panel days. Nothing else changes.
> Every fit runs on one core. The reference is therefore **Phase 10's one-core
> rerun of Phase 8**, not the published 4-thread run. Seeds 0-2 reproduce the
> one-core run bit for bit. Seeds 3-5 and 6-8 are two new, independent
> three-seed ensembles, and seeds 0-8 is the nine-seed ensemble. ridge full
> and GBM full are Phase 8's baselines, taken unchanged from the same cache.
>
> Nothing is traded. Each interval is the mean ± 1.96 s.e. across a symbol's
> 8 test days. Comparisons are paired within the test day. R² is out of
> sample against a zero forecast, on non-overlapping test samples.
> Differences are in **percentage points (pp) of R²**. "CI > 0" means the
> lower end of that interval is above zero, and "CI < 0" means the upper end
> is below zero. In the tables, **bold** marks CI > 0 and *italics* CI < 0.

**Summary.** Two of the three pre-registered hypotheses fail.
* **H55 fails.** With nine seeds, the CNN beats ridge on 6 of 9 contracts at
  100 ms, the same count as the one-core three-seed run. We expected 7.
  ADAUSDT's gain rises from +1.42 to +1.61 pp, but its interval widens to
  [−0.22, +3.43], so it does not cross the line. BTC and SOL stay far from
  it.
* **H56 fails.** Leaving out one test day can drop the count to 5.
* **H57 holds.** The nine-seed CNN beats the trees on 0 of 9 contracts. It
  is significantly worse on 5 of 9, down from 7 with three seeds.

The three-seed distribution puts the published 4-thread result in context.
Of the 84 three-seed ensembles that can be formed from the nine seeds, only
2 beat ridge on ≥ 7 of 9 at 100 ms. Most give 4–6. Phase 8's "7 of 9" was a
lucky draw.

The CNN's edge over ridge comes from ensembling, not from a single network.
At 100 ms, a single seed beats ridge on at most 1 of 9 contracts. Averaged
over contracts, a single seed's R² (1.78%) is below ridge's (1.90%), and
ensembles reach 2.66% with three seeds and 2.96% with nine.

## A. Checks

* **Code path (passed, before the plan).** We refitted BTCUSDT 2023-08-01
  with seeds 0-2 through the networks-only path. All 16 of 16 items are
  identical to Phase 10's one-core job (`path_check.csv`).
* **Seeds 0-2 against the one-core jobs, every job (passed).** For all 72
  jobs, these items are identical to Phase 10's one-core jobs
  (`published_check.csv`, 1,152 rows, all `True`):
  * the prediction digests of seeds 0, 1 and 2;
  * their R² at all four horizons, best epoch and epochs run;
  * the R² of the seeds 0-2 ensemble at each horizon, recomputed from the
    stored predictions.

  So seeds 0-2 here **are** the one-core ensemble, and seeds 3-8 were fitted
  on exactly the same rows.
* **One core per fit.** All 72 jobs ran on one CPU core and one XLA thread.
  This is recorded in `cpu_cores` and `xla_threads` in `chosen_settings.csv`,
  and the report checks it.
* **Refit check.** See Section F.

## B. CNN against ridge at 100 ms (H55, H56)

CNN minus ridge full, 100 ms, pp of R² (`paired.csv`):

| contract | seeds 0-2 | seeds 3-5 | seeds 6-8 | seeds 0-8 |
|---|---|---|---|---|
| BTC | +0.38 [−1.20, +1.95] | +0.18 [−1.10, +1.46] | +0.90 [−0.47, +2.26] | +0.91 [−0.37, +2.19] |
| ETH | **+1.24 [+0.51, +1.98]** | **+1.01 [+0.21, +1.81]** | **+1.42 [+0.71, +2.13]** | **+1.59 [+0.85, +2.33]** |
| BNB | **+0.97 [+0.09, +1.85]** | +0.80 [−0.07, +1.66] | **+0.99 [+0.11, +1.87]** | **+1.10 [+0.18, +2.02]** |
| SOL | +0.07 [−1.02, +1.17] | −0.19 [−1.25, +0.87] | +0.10 [−0.72, +0.91] | +0.22 [−0.79, +1.22] |
| XRP | **+1.25 [+0.54, +1.97]** | **+0.85 [+0.10, +1.59]** | **+1.05 [+0.40, +1.70]** | **+1.31 [+0.66, +1.96]** |
| DOGE | **+1.07 [+0.59, +1.55]** | **+0.76 [+0.21, +1.31]** | **+1.01 [+0.50, +1.51]** | **+1.21 [+0.78, +1.64]** |
| ADA | +1.42 [−0.09, +2.93] | +0.87 [−1.91, +3.64] | +1.37 [−0.34, +3.08] | +1.61 [−0.22, +3.43] |
| LTC | **+0.76 [+0.23, +1.29]** | −0.02 [−0.89, +0.85] | +0.35 [−0.36, +1.06] | **+0.73 [+0.18, +1.27]** |
| LINK | **+0.74 [+0.52, +0.96]** | **+0.59 [+0.30, +0.89]** | **+0.67 [+0.38, +0.96]** | **+0.87 [+0.64, +1.10]** |
| **CI > 0** | 6 | 4 | 5 | **6** |

No interval is below zero.

* **H55 — not supported.** With nine seeds, CI > 0 on 6 of 9 contracts:
  ETH, BNB, XRP, DOGE, LTC and LINK. The criterion is ≥ 7.
  * Nine seeds raise the gain on every contract but LTC (−0.03 pp). ADA
    rises by 0.19 pp, and
    its lower end still moves from −0.09 to −0.22 pp.
  * ADA's day-to-day spread grows with the seed count (s.e. 0.77 → 0.93
    pp). The extra seeds help more on some days than on others, so the
    interval does not move clear of zero.
  * BTC (+0.91) and SOL (+0.22) have intervals more than 1 pp wide on each
    side.
* **H56 — not supported.** Leaving out each test day in turn gives the
  counts below (`leave_one_day_out.csv`). The worst is 5, when 2024-03-01
  is left out.

| left out | 08-01 | 09-01 | 10-01 | 11-01 | 12-01 | 01-01 | 02-01 | 03-01 |
|---|---|---|---|---|---|---|---|---|
| CI > 0 (of 9) | 7 | 6 | 6 | 6 | 7 | 6 | 6 | 5 |

* **Replication with new seeds.** The two new three-seed ensembles give 4
  of 9 (seeds 3-5) and 5 of 9 (seeds 6-8). Both are below the one-core
  run's 6 and the published run's 7. ETH, XRP, DOGE and LINK pass with all
  four named ensembles. These four contracts are the stable core of the
  CNN's advantage over ridge.

![CNN minus ridge, 100 ms, by seeds](../reports/phase13/fig1_cnn_minus_ridge_by_seeds_100ms.png)

## C. CNN against the trees at 100 ms (H57)

CNN minus GBM full, 100 ms, pp of R² (`paired.csv`):

| contract | seeds 0-2 | seeds 3-5 | seeds 6-8 | seeds 0-8 |
|---|---|---|---|---|
| BTC | *−1.74 [−2.76, −0.73]* | *−1.94 [−2.85, −1.02]* | *−1.22 [−2.15, −0.30]* | *−1.21 [−2.11, −0.31]* |
| ETH | *−1.64 [−2.34, −0.95]* | *−1.87 [−2.73, −1.01]* | *−1.46 [−2.11, −0.82]* | *−1.30 [−1.96, −0.64]* |
| BNB | −0.34 [−0.69, +0.01] | *−0.51 [−0.93, −0.09]* | −0.32 [−0.67, +0.04] | −0.21 [−0.55, +0.14] |
| SOL | *−0.93 [−1.55, −0.31]* | *−1.19 [−1.82, −0.56]* | *−0.91 [−1.38, −0.43]* | *−0.79 [−1.29, −0.28]* |
| XRP | *−0.75 [−1.46, −0.05]* | *−1.16 [−1.92, −0.41]* | *−0.96 [−1.64, −0.27]* | −0.70 [−1.40, +0.00] |
| DOGE | *−0.84 [−1.12, −0.57]* | *−1.16 [−1.69, −0.63]* | *−0.91 [−1.29, −0.53]* | *−0.71 [−1.11, −0.30]* |
| ADA | *−1.04 [−1.74, −0.35]* | −1.60 [−3.53, +0.34] | *−1.09 [−1.88, −0.30]* | −0.86 [−1.80, +0.09] |
| LTC | *−1.16 [−1.56, −0.77]* | *−1.94 [−2.77, −1.12]* | *−1.58 [−2.24, −0.91]* | *−1.20 [−1.69, −0.71]* |
| LINK | −0.25 [−0.58, +0.09] | *−0.39 [−0.78, −0.01]* | *−0.32 [−0.60, −0.03]* | −0.12 [−0.43, +0.20] |
| CI > 0 | 0 | 0 | 0 | **0** |
| CI < 0 | 7 | 8 | 8 | 5 |

* **H57 — supported.** With nine seeds, CI > 0 on 0 of 9 contracts. The
  criterion is at most 2. With any one test day left out, the count stays
  at 0, and CI < 0 holds on 5 or 6 contracts.
* **Nine seeds narrow the gap to the trees.** Against seeds 0-2, the gap
  shrinks by 0.05–0.53 pp on every contract but LTC (−1.16 → −1.20).
  * Contracts where the CNN is significantly worse: 7 with seeds 0-2, 8 with
    each new three-seed ensemble, 5 with nine seeds.
  * XRP's upper end is 0.00 pp, rounded. It sits on the line and is not
    counted as below zero.
  * Every single seed is significantly worse than the trees on 8 or 9 of 9.

## D. Three-seed ensembles and other horizons (secondary)

### All 84 three-seed ensembles

These are all the ways of choosing three of the nine seeds. Each cell is
the number of ensembles that give the stated count of contracts
(`three_seed_distribution_ci_above_0.csv`,
`three_seed_distribution_ci_below_0.csv`, `three_seed_ensembles.csv`).

CNN − ridge full, number of contracts with CI > 0:

| horizon | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 100 ms | | | | | 24 | 40 | 18 | 2 |
| 500 ms | | | | 1 | 2 | 20 | 49 | 12 |
| 1 s | | | | 6 | 31 | 39 | 8 | |
| 5 s | 38 | 38 | 7 | 1 | | | | |

CNN − GBM full, number of contracts with CI < 0:

| horizon | 0 | 1 | 2 | 3 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| 100 ms | | | | | 3 | 25 | 39 | 17 |
| 500 ms | | 19 | 59 | 6 | | | | |
| 1 s | 6 | 27 | 45 | 6 | | | | |
| 5 s | 83 | 1 | | | | | | |

* **At 100 ms, a random three-seed draw supports H36 with probability about
  2 in 84.** The two draws that do are seeds 0, 2, 6 and seeds 1, 2, 6. The
  one-core seeds 0-2 give 6, a typical-to-good draw. The published 4-thread
  run's 7 came from the same seeds with a different summation order (Phase
  10).
* **Against the trees, no three-seed ensemble beats GBM at 100 ms or 1 s.**
  At 500 ms, 5 of 84 beat it on one contract, and at 5 s, 11 of 84 do. At
  100 ms, every ensemble is significantly worse on at least 6 of 9.

### Other horizons, seeds 0-8 (`paired.csv`)

| horizon | CNN − ridge: CI > 0 / CI < 0 | CNN − GBM: CI > 0 / CI < 0 |
|---|---|---|
| 100 ms | 6 / 0 | 0 / 5 |
| 500 ms | 7 / 0 | 1 (LINK) / 1 (ETH) |
| 1 s | 6 / 0 | 1 (LINK) / 0 |
| 5 s | 3 / 0 | 0 / 0 |

* At 500 ms, the nine-seed CNN beats ridge on 7 of 9. ADA and SOL miss.
  With three seeds the count was 5.
* Against the trees, the gap at 500 ms and beyond is within noise on most
  contracts. LINK is the only contract where the nine-seed CNN beats the
  trees, at 500 ms (+0.35 [+0.11, +0.58]) and 1 s (+0.12 [+0.02, +0.23]).
* None of these horizons had a hypothesis.

## E. How noisy is a seed? (secondary)

This section uses `seed_spread.csv` and `r2_by_ensemble.csv`.

| 100 ms, mean over 9 contracts | single seed | three seeds | nine seeds | ridge full | GBM full |
|---|---|---|---|---|---|
| R² (%) | 1.78 | 2.66 | 2.96 | 1.90 | 3.74 |
| s.d. across draws on a day (pp) | 0.70 | 0.26 | — | — | — |

Notes on the columns:
* The single-seed and three-seed columns average over all 9 single seeds
  and all 84 three-seed draws.
* ridge full and GBM full are the one-core cache's values, which are the
  published Phase 8 values.

What the table shows:
* **Three seeds add 0.88 pp over one; nine add 0.29 pp over three.** This
  matches Phase 12, where nine seeds added about 0.2 pp over three on
  another panel.
* **The gain from more seeds is about as large as the CNN's margin over
  ridge.** So the verdict against ridge depends on the seed count.
* **Single seeds are noisy.** Their s.d. on a day is 0.37 pp on BNB and
  0.93–1.00 pp on ADA, BTC, ETH and LTC, comparable to the margins being
  tested.

Nine-seed R² at 100 ms, by contract (%):

| | BTC | ETH | BNB | SOL | XRP | DOGE | ADA | LTC | LINK |
|---|---|---|---|---|---|---|---|---|---|
| seeds 0-2 | 4.41 | 4.00 | 2.22 | 2.08 | 2.34 | 2.01 | 3.02 | 2.13 | 2.77 |
| seeds 0-8 | 4.94 | 4.35 | 2.35 | 2.22 | 2.40 | 2.15 | 3.21 | 2.10 | 2.90 |

LTC is the only contract where nine seeds do slightly worse than seeds 0-2.
Seeds 0-2 is a good draw for LTC: seeds 3-5 give 1.36%.

## F. Phase 11's CNN against the trees, nine seeds (Part B, secondary)

This part uses Phase 12's stored predictions (Phase 9 panel: BTC, SOL, LTC
and ADA; test days 2023-11-23 … 30) and Phase 11's GBM full jobs, with the
same training weights. It needed no new fit (`phase11_cnn_minus_gbm.csv`).

CNN minus GBM full, 100 ms, pp of R²:

| training | ensemble | BTC | SOL | LTC | ADA |
|---|---|---|---|---|---|
| H = 4 | seeds 0-2 | +0.38 [−0.26, +1.02] | +0.04 [−0.15, +0.23] | +0.08 [−0.17, +0.32] | −0.22 [−0.44, +0.01] |
| H = 4 | seeds 0-8 | +0.60 [−0.06, +1.26] | **+0.14 [+0.02, +0.26]** | +0.26 [−0.02, +0.54] | −0.11 [−0.30, +0.08] |
| equal | seeds 0-2 | +0.16 [−0.49, +0.80] | −0.29 [−0.74, +0.15] | +0.03 [−0.14, +0.21] | −0.08 [−0.26, +0.11] |
| equal | seeds 0-8 | +0.49 [−0.11, +1.09] | −0.12 [−0.55, +0.31] | **+0.18 [+0.01, +0.36]** | +0.02 [−0.13, +0.17] |

Count of contracts with CI > 0 / CI < 0, seeds 0-8:

| training | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| H = 4 | 1 / 0 | 4 / 0 | 3 / 0 | 4 / 0 |
| equal | 1 / 0 | 4 / 0 | 2 / 0 | 3 / 0 |

* **On the Phase 9 panel, the CNN is level with or better than the trees.**
  * That panel trains on 16 days, not 2.
  * At 100 ms the nine-seed CNN beats GBM on one contract and is worse on
    none.
  * At 500 ms it beats GBM on all 4 contracts with either weighting.
* **Single seeds tell the opposite story at 100 ms.** Every single seed is
  significantly worse than the trees on 2–4 of 4 contracts.
* This contrast with Part A is descriptive. The two panels differ in
  contracts, test days and, above all, the amount of training data. It is
  consistent with Phase 9's H43, that the CNN gains more than the trees
  from more training days, but it does not test that.

## G. Settings, reproducibility and compute

* **Settings.** The stopping epoch is chosen on validation for each seed
  (`chosen_settings.csv`). Across the 648 seed-jobs, the best epoch ranges
  from 1 to 24 and the number of epochs run from 4 to 27, out of at most 30.
* **Refit check (`reproducibility.csv`).** We refitted DOGEUSDT 2024-03-01
  from scratch after the main run (about 12 min in one process). All 13
  items are bit-identical: the prediction digests of all nine seeds and of
  the ensemble, all R² values, the chosen settings and the stored test
  predictions. Missing labels are compared as equal, as the plan states.
* **Report.** Rerunning the report stage reproduces every table and the
  figure byte for byte.
* **Compute.**
  * Jobs: 72 jobs took 13.1 CPU-hours (the plan estimated about 14). The
    median job took 661 s (range 294–933 s), and peak memory was 2.23–2.35
    GB per job.
  * Wall time: four jobs ran at a time on the 4-core container, so the fit
    stage took about 3 h 20 min, with no container restart.
  * Storage: the stored test predictions take 6.2 GB in the git-ignored
    `data/processed/phase13/` (Section H).
* Library versions are in `run_metadata.json`.

## H. Deviations from the plan

* **Storage.** The plan estimated about 1 GB of stored predictions. They
  take 6.2 GB (about 88 MB per job): we underestimated the number of test
  samples per day. The data are git-ignored, and nothing else is affected.
* No other deviation: no job was dropped or refitted, and no
  non-pre-registered table was added.

## Interpretation and caveats

* **H36's "7 of 9" does not survive more seeds.**
  * Counts by seed set:
    * Published 4-thread run: 7 of 9.
    * One-core rerun with the same seeds: 6.
    * Two new three-seed ensembles: 4 and 5.
    * Nine seeds: 6.
    * All 84 three-seed draws: 2 of 84 reach 7.
  * The CNN does beat ridge at 100 ms on a stable core of four contracts
    (ETH, XRP, DOGE, LINK), and on BNB and LTC with nine seeds. It does not
    on BTC and SOL, and ADA is unresolved.
  * We expected nine seeds to tip ADA over the line. They raised its gain
    but not its lower end.
* **H37's conclusion stands: on two days of training, the trees beat the
  CNN.** With nine seeds the gap narrows by up to 0.53 pp on 8 of 9 contracts. The CNN remains
  significantly worse on 5 of 9 contracts and better on none.
* **The CNN's advantage over ridge is an ensembling effect.** A single
  network is worse than ridge on average at 100 ms. An ensemble of three
  is better, and nine is better still. Any comparison of a network with a
  linear model in this lab should state the ensemble size. The seed count
  is part of the model, not a nuisance.
* **Phase 8's published verdict was not wrong, but fragile.** It used a
  draw of seeds and a summation order that happened to give 7. Phase 12
  found the same pattern: the earlier result came from an unusual draw.
  The confidence intervals here measure day-to-day variation only.
  Seed-to-seed variation is of the same order (Section E), and a
  seed-aware interval (implementation item 113) would make that explicit.
* **What this does not show.**
  * The data are the same as Phase 8's, so this re-judges the verdicts. It
    is not a test on new data.
  * Summation order and library versions were held fixed.
  * The MLP, also fitted with three seeds in Phase 8, was not re-judged.
  * "≥ 7 of 9" is a coarse rule, and ADA alone decided H55.

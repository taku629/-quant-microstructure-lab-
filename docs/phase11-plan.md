# Phase 11 plan

Written before any Phase 11 out-of-sample statistic was computed (2026-12-15).
Hypotheses are pre-registered here. They are reported in
[results-phase11.md](results-phase11.md) whether supported or not.

Before this plan was written:

* **Phases 9 and 10 results.** All were known. The baseline below, 16 days
  with equal weights, is Phase 9's n = 16 job for the CNN, so the CNN's
  baseline test R² is already published
  ([results-phase9.md](results-phase9.md), Section B). For the other models,
  Phase 9's n = 16 results are published, and the baseline differs from them
  only by the code path (see the check below). No model with unequal day
  weights had been fitted on real data.
* **Code-path checks.** They are described under Reproducibility below. One
  of them fitted a real job with **equal** weights through the new code path
  and compared it with Phase 9's cached job. It showed how close the weighted
  code path is to the unweighted one, and it changed the design (the baseline
  jobs below). It says nothing about unequal weights.

## Why this scope

Phase 9 found that the trees and the CNN gain from more training days, but
little beyond 8. Phase 10 held the amount of data fixed and found that older
days are worth less: four days ending 13 days before the test day give the
trees 8–24% and the CNN 21–48% less R² than the four most recent days. A
linear model on 8 summary features did not care.

The usual answer to "more data helps, but old data are worse" is to keep the
old data and give them less weight. **Does weighting the training days by
recency beat weighting them equally?**

The other candidates are still blocked or lower priority:

* Multi-level depth needs the Tardis.dev free files. The anonymous quota for
  this network was exhausted on 2026-12-14, with about 11 days to wait.
* Other venues have no free archive reachable from this environment.

This is forecasting on public data only. Nothing is traded, and there is no
profit claim.

## Data and protocol

Phase 9's panel is reused, with no new download:

* symbols BTCUSDT, SOLUSDT, LTCUSDT and ADAUSDT;
* 24 consecutive days, 2023-11-07 … 2023-11-30;
* the same 8 test days, 2023-11-23 … 2023-11-30;
* the same grids.

For each symbol, test day k and **half-life H ∈ {2, 4, 8} days**:

* **Training rows: exactly those of Phase 9's n = 16 job.** Days k−16 … k−1;
  the newest day is cut 5 s before its last 20%; every 5th row of the
  concatenation.
* **Day weights.** Every training row of day k−1−a (a = 0 for the day before
  the test day, a = 15 for the oldest) has weight 2^(−a/H). The weights are
  rescaled to average 1 over the training rows.
* **Validation rows: the last 20% of day k−1,** as in Phase 9, unweighted.
  They choose the ridge penalty, the boosting iterations and the networks'
  stopping epoch, as before.
* **Test:** day k, with non-overlapping samples at each horizon, unweighted.
* **The baseline is equal weights through the same weighted code path**
  ("equal"). The check below showed that scikit-learn's trees change when
  weights are passed at all, even unit weights. So ridge full, ridge window and
  the trees are refitted with all 16 day weights equal to 1 (32 jobs without
  the CNN). The CNN with unit weights is bit-identical to Phase 9's n = 16 job
  (the check), so its cached results are reused. Phase 9's n = 4 and n = 8 jobs
  (the most recent 4 and 8 days, unweighted code path) are secondary
  baselines.

What the weights mean, with days of equal size:

| H (days) | weight of the oldest day (a = 15) | effective number of days | weight on the newest 4 days |
|---|---|---|---|
| 2 | 0.006 | 5.8 | 75% |
| 4 | 0.07 | 10.2 | 53% |
| 8 | 0.27 | 13.9 | 39% |
| equal | 1 | 16 | 25% |

The effective number of days is (Σw)² / Σw² (Kish). The newest day is in fact
only about 80% of a day, so the shares are approximate.

### How each model uses the weights

* **ridge full and ridge window:** the same estimators computed on the
  weighted empirical distribution of the training rows: weighted feature
  means and scales, weighted least squares, and the penalty α times the sum of
  the weights.
* **GBM full:** `sample_weight` in scikit-learn's
  `HistGradientBoostingRegressor` (its own handling). In scikit-learn 1.10 the
  rows used to choose the bin edges are then drawn with probabilities
  proportional to the weights, and the hessians are the weights.
  `min_samples_leaf` still counts rows.
* **CNN:** the training loss of a batch is the mean of the weighted squared
  errors. Batches, the row order, the input scaling (fitted on the training
  days without weights) and the target scale are unchanged.

Without weights the code computes exactly what it did before (separate code
paths; see Reproducibility).

### Models (Phase 9 = Phase 8 settings, fixed)

* **ridge full:** the hand-built features.
* **ridge window:** the 32-step window.
* **GBM full:** the hand-built features, at most 300 iterations.
* **CNN:** seeds 0, 1 and 2, averaged; at most 30 epochs, patience 3.

All settings are the same as in Phase 9. Nothing is tuned for the weights.

### Evaluation

Out-of-sample R² against a zero forecast, per symbol, test day, horizon, model
and weighting. Per symbol, differences are paired within the test day: mean
± 1.96 s.e. across the 8 test days, as in Phases 8–10. Comparisons:

* each model with H = 2, 4, 8 against the same model with equal weights;
* the same against Phase 9's 4 and 8 most recent days;
* CNN − GBM full and GBM full − ridge full for each weighting;
* [CNN − GBM full](H) − [CNN − GBM full](equal weights).

### Hypotheses (pre-registered; primary horizon 100 ms, H = 4 vs equal weights)

Each comparison is against equal weights through the same code path.

* **H50 (recency weighting helps the trees).** GBM full with H = 4 − GBM full
  with equal weights has CI > 0 on ≥ 3 of 4 symbols.
* **H51 (and the network).** CNN with H = 4 − CNN with equal weights has
  CI > 0 on ≥ 3 of 4 symbols.
* **H52 (but not a linear model on a few summary features).** ridge full with
  H = 4 − ridge full with equal weights has CI > 0 on at most 1 of 4 symbols.

What we expect, and why the test may fail: at 100 ms Phase 9 found 16 equal
days about as good as 8. So the gain from down-weighting old days may be
small, and a smaller effective amount of data may cancel it. H = 4 was chosen
as the middle of the grid before any weighted fit.

Secondary, descriptive (no hypothesis):

* H = 2 and H = 8: the shape of the effect;
* 500 ms, 1 s and 5 s; at 500 ms and 1 s Phase 9 found 16 equal days worse
  than 8 on several contracts;
* the weighted models against the 4 and 8 most recent days;
* the CNN − GBM gap by weighting;
* seeds, chosen settings, fit time and memory.

Exploratory (marked as such):

* **H chosen on validation.** Each model records its validation R² at its
  chosen setting. Per symbol, test day, model and horizon, the H in
  {2, 4, 8} with the highest validation R² is taken (ties: the longer
  half-life), and its test R² is compared with equal weights. Equal weights
  are not a candidate here, because the CNN's equal-weight results come from
  Phase 9, which did not record a validation R².

## Reproducibility

* Every fit process is pinned to one core before JAX loads, so XLA runs one
  thread. Each job records its core and XLA thread counts. The report refuses
  to run unless every job ran on one core and one XLA thread.
* **Unchanged code paths (checked before this plan was committed).** After
  the changes for Phase 11:
  * Phase 9's own refit check (36 items) is bit-identical;
  * Phase 10's code-path check (18 items) is bit-identical;
  * Phase 8's own refit check, in its original 4-thread setting (46 items), is
    bit-identical.
* **Weighted path with equal weights (checked before this plan was
  committed).** BTCUSDT 2023-11-23 with 16 equally weighted days through the
  weighted code path, against Phase 9's cached n = 16 job
  (`reports/phase11/path_check.csv`, `path_check_settings.csv`). The results
  are given below.
* **The same on every symbol-day (secondary).** The 32 equal-weight jobs are
  compared with Phase 9's n = 16 jobs for ridge full, ridge window and the
  trees ("code path" rows in `paired.csv`).
* **Refit check.** Two weighted jobs are refitted from scratch after the main
  run and compared with the cache bit for bit (prediction digests, R², chosen
  settings, validation R²):
  * SOLUSDT 2023-11-25, H = 4;
  * LTCUSDT 2023-11-28, H = 2.
* Library versions are recorded in `run_metadata.json`.

Results of the checks before this plan:

* Phase 9's refit check: 36 of 36 items identical.
* Phase 10's code-path check: 18 of 18 items identical.
* Phase 8's refit check (4 XLA threads, as published): 46 of 46 items
  identical.
* Equal weights through the weighted code path, BTCUSDT 2023-11-23, 16 days:
  * **CNN:** every seed's and the average's predictions bit-identical to
    Phase 9's job, and the same stopping epochs.
  * **ridge full and ridge window:** test R² equal to within 4e-16, same
    penalties; predictions not bit-identical (different floating-point order).
  * **GBM full:** different. Test R² moved by 0.01–0.07 pp (100 ms:
    7.34% → 7.40%), and the chosen iterations changed at every horizon
    (100 ms: 124 → 128; 500 ms: 203 → 179). The cause is scikit-learn's
    handling of weights described above, not the weights themselves. This is
    why the trees' baseline is refitted through the weighted path.

## Compute budget

Measured in Phase 9: a 16-day job took a median of 1,247 s on one core and
3.65–3.85 GB at peak. Weights do not change the amount of work.

| part | jobs | estimate |
|---|---|---|
| equal weights, without the CNN | 32 | ≈ 3–5 CPU-hours |
| H = 4, 8, 2 | 96 | ≈ 33 CPU-hours |

With a memory budget of 13.5 GB, three jobs run at a time (3.9 GB each), so
the fit stage takes about 12–13 hours. It runs the equal-weight jobs first,
then H = 4, 8 and 2.
All jobs are run, and none is dropped for its result. Each job is cached when
it finishes, so an interrupted run resumes.

## Caveats known in advance

* **One regime, one month,** as in Phases 9 and 10.
* **One weighting family.** Exponential decay by calendar day only. Weights by
  volatility regime, by weekday, or learned from validation are not tried.
* **Settings are not re-tuned for the weights.** The ridge grid, the boosting
  cap and the networks' settings were chosen for equal weights.
* **Weights and effective sample size move together.** A shorter half-life
  puts more weight on recent days and also uses less of the data. The design
  does not separate the two; the comparison with the 4 and 8 most recent days
  helps to read it.
* **Consecutive test days are serially correlated,** and four symbols make
  "≥ 3 of 4" a weak cross-sectional test.

## Work items and GitHub issue candidates (Phase 11)

| # | Work item | Labels |
|---|---|---|
| P11-1 | Row weights in ridge, window ridge and the networks' loss; `sample_weight` for the trees; day weights and validation R² in `fit_models`; tests (duplicated rows, equal weights, zero weight, unit weights in the networks) | `models` |
| P11-2 | Runner (half-lives 2, 4, 8 and equal-weight baseline jobs, one core per job), equal-weight code-path check, unchanged-path checks | `models`, `eval` |
| P11-3 | Paired comparisons, hypothesis checks, figures, validation choice (exploratory), refit check | `eval` |
| P11-4 | Results write-up | `docs` |

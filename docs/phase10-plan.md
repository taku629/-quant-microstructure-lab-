# Phase 10 plan

Written before any Phase 10 out-of-sample statistic was computed (2026-12-15).
Hypotheses are pre-registered here. They are reported in
[results-phase10.md](results-phase10.md) whether supported or not.

Before this plan was written:

* **Phase 9 results.** All Phase 9 results were known. The block of age 0
  below *is* Phase 9's n = 4 job, so its test R² is already published
  ([results-phase9.md](results-phase9.md), Section B). No block of age 4, 8
  or 12 had been fitted.
* **Code-path check.** It compares prediction digests only. The new code path
  (a validation day separate from the training days) was run on one Phase 9 job,
  with the validation day equal to the last training day: BTCUSDT 2023-11-23,
  n = 4. It was compared with Phase 9's cached job.
* **Phase 8 on one core.** Two Phase 8 symbol-days were refitted on one core
  in Phase 9, and their R² was published (results-phase9.md, Section F).
  No other Phase 8 symbol-day has been refitted.

## Why this scope

Phase 9 found that the trees and the CNN gain from more training days up to
about 8, and not beyond. Its design could not say why: more days are also
older days. Phase 10 holds the amount of data fixed and varies only its age:
**is a day of data from two weeks ago worth less than a day from yesterday?**

Phase 9 also found that Phase 8's networks ran with 4 XLA threads. On one of
two symbol-days refitted on one core, the CNN's R² moved by 1 pp. Part B
refits all of Phase 8 on one core. It then checks whether Phase 8's
conclusions survive.

The other candidates are still blocked or lower priority:

* Multi-level depth needs the Tardis.dev free files. The anonymous quota for
  this network was exhausted on 2026-12-14, with about 11 days to wait.
* Other venues have no free archive reachable from this environment.

This is forecasting on public data only. Nothing is traded, and there is no
profit claim.

## Part A: age of the training data

### Data and protocol

Phase 9's panel is reused, with no new download:

* symbols BTCUSDT, SOLUSDT, LTCUSDT and ADAUSDT;
* 24 consecutive days, 2023-11-07 … 2023-11-30;
* the same 8 test days, 2023-11-23 … 2023-11-30;
* the same grids.

For each symbol, test day k and **block age g ∈ {0, 4, 8, 12}**:

* **Training rows: four consecutive days, k−g−4 … k−g−1.** The first three
  days are used whole. The fourth (newest) is cut 5 s before its last 20%, as
  in Phases 8 and 9. Every 5th row of the concatenation is used. Every block
  therefore has the same amount of data. The four blocks are disjoint and
  together cover the 16 days before the test day.
* **Validation rows: the last 20% of day k−1, the same for every g.** They
  choose the ridge penalty, the boosting iterations and the networks'
  stopping epoch. For g > 0, day k−1 is not a training day. It supplies
  validation rows only.
* **Test:** day k, with non-overlapping samples at each horizon.
* **g = 0 is exactly Phase 9's n = 4 job.** Its cached results are reused. The
  code-path check above showed that the new path, with the validation day equal
  to the last training day, reproduces that job bit for bit. All 18 items
  were identical (`reports/phase10/path_check.csv`): every prediction digest,
  every R² and every chosen setting.
* Scalers are fitted on the training rows only. Windows never reach into the
  previous day, and every input is known at the decision time (Phase 8).

### Models (Phase 9 = Phase 8 settings, fixed)

* **ridge full:** the hand-built features.
* **ridge window:** the 32-step window.
* **GBM full:** the hand-built features, at most 300 iterations.
* **CNN:** seeds 0, 1 and 2, averaged; at most 30 epochs, patience 3.

All settings are the same as in Phase 9.

### Evaluation

Out-of-sample R² against a zero forecast, per symbol, test day, horizon, model
and g. Per symbol, differences are paired within the test day: mean ± 1.96 s.e.
across the 8 test days, as in Phases 8 and 9. Comparisons:

* each model at g vs the same model at g = 0, and at g = 12 vs g = 4;
* CNN − GBM full and GBM full − ridge full at each g;
* [CNN − GBM full](g) − [CNN − GBM full](0).

### Hypotheses (pre-registered; primary horizon 100 ms, g = 12 vs g = 0)

* **H46 (older data are worse data for the trees).** GBM full at g = 12 − GBM
  full at g = 0 has CI < 0 on ≥ 3 of 4 symbols.
* **H47 (and for the network).** CNN at g = 12 − CNN at g = 0 has CI < 0 on
  ≥ 3 of 4 symbols.
* **H48 (but not for a linear model on a few summary features).** ridge full
  at g = 12 − ridge full at g = 0 has CI < 0 on at most 1 of 4 symbols.

Secondary, descriptive (no hypothesis):

* every g and horizon;
* ridge window;
* g = 4 and g = 8: where along the 16 days the change happens;
* the CNN − GBM gap by g;
* seeds, chosen settings, fit time and memory.

## Part B: Phase 8 on one core

`scripts/run_phase8.py --one-core` refits all 72 Phase 8 symbol-days with
every process pinned to one core, so that XLA runs one thread. Everything else
is unchanged: the code, the settings, the data and the seeds.

* The quoting stage then reruns with the new forecasts.
* The Phase 8 report is rebuilt from the new cache into
  `reports/phase10/phase8_one_core/`.
* The published `reports/phase8/` and its cache are not touched.

Pre-registered checks:

* **B1 (only the CNN depends on the thread count).** On all 72 symbol-days,
  every prediction of ridge full, ridge window, GBM full and the MLP is
  bit-identical to the published run. So are all chosen settings, except
  where they depend on the CNN.
* **H49 (Phase 8's conclusions survive one core).** The verdicts of all
  Phase 8 hypotheses that involve the CNN are the same as published:
  * H36 (CNN vs ridge);
  * H37 (CNN vs trees);
  * H39 (CNN part: gain fades with the horizon);
  * H40 (the quote filter with the CNN forecast, both queue models).

  H35 and H38 do not involve a network and are expected to be identical.

**Decision rule.** The published Phase 8 run stays as it is. It was run as
pre-registered and is one valid draw. The one-core run is another.
[results-phase8.md](results-phase8.md) gets an addendum with:

* the one-core verdicts;
* the per-contract CNN differences between the two runs;
* the word **fragile** on any verdict that differs.

## Reproducibility

* Every fit process is pinned to one core before JAX loads, so XLA runs one
  thread. Each job records its core and XLA thread counts. The report refuses
  to run unless every job ran on one core and one XLA thread.
* **Part A refit check.** Two jobs are refitted from scratch after the main
  run and compared with the cache bit for bit (prediction digests, R²,
  chosen settings):
  * BTCUSDT 2023-11-23, g = 12;
  * ADAUSDT 2023-11-30, g = 4.
* **Part B refit check.** Phase 8's own two-case refit check is rerun with
  `--one-core`.
* **Unchanged code paths.** After the changes for Phase 10, Phase 8's own
  refit check, in its original 4-thread setting, is still bit-identical
  (46 of 46 items, checked before this plan was committed).
* Library versions are recorded in `run_metadata.json`.

## Compute budget

Measured in Phase 9 (one core per job, four jobs at a time):

* a 4-day job took a median of 372 s and 2.2 GB;
* a Phase 8 symbol-day on one core took about 6 min.

| part | jobs | estimate |
|---|---|---|
| A: g = 4, 8, 12 | 96 | ≈ 11 CPU-hours (≈ 3 h with 4 jobs) |
| B: Phase 8 fit, one core | 72 | ≈ 8 CPU-hours (≈ 2 h with 4 jobs) |
| B: Phase 8 quoting | 72 | ≈ 1 h, one process (up to 8 GB RAM) |

The memory budget is 13.5 GB for parallel fit jobs, as in Phase 9. All jobs
are run, and none is dropped for its result.

## Caveats known in advance

* **One regime, one month.** All test days are in late November 2023, and
  all training days are in November 2023. "Two weeks old" here means the first
  half of the same month.
* **Age is measured against the test day, but validation is always day
  k−1.** For g = 0 the validation rows follow the training rows directly. For
  g > 0 there is a gap. Iterations and epochs are therefore chosen on data
  that are newer than the training data, which may help older blocks.
* **Consecutive test days are serially correlated.** The 1.96 s.e. intervals
  treat them as independent and may be too narrow.
* **Four symbols.** "≥ 3 of 4" is a weak cross-sectional test.
* **Calendar effects.** Blocks of different ages cover different weekdays.
  Each block has four consecutive days, so each mixes weekdays and weekends
  differently. The design does not control for this.
* **Fixed settings**, as in Phase 9.

## Work items and GitHub issue candidates (Phase 10)

| # | Work item | Labels |
|---|---|---|
| P10-1 | `fit_models`: a validation day separate from the training block, with tests (equivalence when it is the last training day; unused rows do not matter; order enforced) | `models`, `leakage` |
| P10-2 | Runner for Part A (block ages 4, 8, 12, one core per job), code-path check against Phase 9 | `models`, `eval` |
| P10-3 | `run_phase8.py --one-core`: separate cache and report folder, one core per process | `infra`, `eval` |
| P10-4 | Paired comparisons, hypothesis checks, figures, refit checks | `eval` |
| P10-5 | Phase 8 one-core comparison: digests, verdicts, addendum to results-phase8.md | `eval`, `docs` |
| P10-6 | Results write-up | `docs` |

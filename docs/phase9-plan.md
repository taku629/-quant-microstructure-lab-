# Phase 9 plan

Written before any Phase 9 out-of-sample statistic was computed (2026-12-14).
Hypotheses are pre-registered here. They are reported in
[results-phase9.md](results-phase9.md) whether supported or not.

Before this plan was written:

* The new data were downloaded and gridded.
* One fit job was timed on training-only days: BTCUSDT, with 2023-11-22 as
  the evaluation day and 4 or 15 training days before it. 2023-11-22 is a
  training day for every test day and is not a test day. Only run time, memory,
  the chosen boosting iterations and the network epochs were looked at. R² values
  were not printed.
* These timings set the compute budget below.
* No test day was used.

## Why this scope

Phase 8 found the following at 100 ms, with **two training days per test day**:

* Gradient-boosted trees beat ridge on all nine contracts.
* A small temporal CNN beat ridge on seven of nine.
* The CNN never beat the trees.

Its caveats name the obvious objection: networks may need more data than ridge
or trees, and two days is little. Phase 9 asks this directly: **how does each
model's out-of-sample R² change with the number of training days, and does the
gap between the CNN and the trees close as history grows?**

The other candidates listed after Phase 8 were multi-level depth and other
venues. Both are still blocked:

* The Tardis.dev free files are blocked: the anonymous quota for this
  project's network was still exhausted on 2026-12-14 (code 277, about 11 days
  to wait).
* Other venues have no free archive reachable from this environment.

This is forecasting on public data only. Nothing is traded, and there is no
profit claim.

## Data

The Phase 4 panel has one day per month, so it cannot supply 16 consecutive
training days. Phase 9 downloads a new consecutive block from
data.binance.vision. No API key is needed, and the files are checksum-verified.
Raw and processed data stay in the git-ignored `data/` directory.

* **Symbols:** BTCUSDT, SOLUSDT, LTCUSDT, ADAUSDT (USD-M perpetuals). They span
  the relative tick sizes of the Phase 4 panel: 0.03, 0.31, 1.31 and
  2.84 bps of price there.
* **Days:** 24 consecutive days, 2023-11-07 … 2023-11-30.
  * The **test days** are the last 8: 2023-11-23 … 2023-11-30.
  * The first test day has 16 days before it in the block.
  * The block lies inside the Phase 4 date range but contains none of the
    Phase 4 panel days (2023-11-01 and 2023-12-01).
* **Grid:** the Phase 4 100 ms observation-clock grid (`qml.panel.build_day`),
  with the tick inferred per symbol-day. Every symbol-day has 863,896–863,950
  grid points. Inputs per symbol-day (tick, grid size, book updates, trades,
  SHA-256 of both source files) are written to `symbol_day_inputs.csv`.

## Protocol

For each symbol, test day k and **training length n ∈ {1, 2, 4, 8, 16} days**:

* **Training rows:**
  * all of days k−n … k−2;
  * day k−1 up to 5 s before its validation slice.
  * Every 5th row of their concatenation is used, as in Phase 8.
* **Validation rows:** the last 20% of day k−1, the same rows for every n.
  They choose the ridge penalty, the number of boosting iterations and the
  networks' stopping epoch. Nothing else.
* **Test:** day k, non-overlapping samples at each horizon.

With n = 2 this is exactly Phase 8's protocol.

The Phase 8 code (`run_phase8.fit_models`) is used unchanged in its numerics.
It was refactored so that it can take any number of training days and so that
it loads them one day at a time. After the refactor, Phase 8's reproducibility
check (two symbol-days, 46 items: prediction digests, R², settings, thresholds,
withdrawal flags) is bit-identical to the cached Phase 8 results.

Days are not dropped or reordered. Windows never reach into the previous day,
and every input is known at the decision time (Phase 8).

## Models (Phase 8 settings, fixed)

| name | inputs | fitting |
|---|---|---|
| ridge full | hand-built (Phase 4 "full") | α ∈ {0, 1e-4, 1e-3, 1e-2, 0.1, 1} chosen on validation R² per horizon |
| ridge window | 32-step window + context | as ridge full |
| GBM full | hand-built | `HistGradientBoostingRegressor` with Phase 8's settings. Iterations (≤ 300) chosen on validation R² per horizon |
| CNN | 32-step window + context | Phase 8's temporal CNN (16 channels, dilations 1/2/4/8). AdamW, at most 30 epochs, patience 3. Seeds 0, 1, 2, and the prediction is their mean |

The MLP, the wide ridge grid and the Phase 7 quoter link of Phase 8 are not
run. Only the CNN is run because it was the better of the two networks in
Phase 8.

Settings do not change with n. In particular, the iteration cap (300) and the
epoch cap (30) are the same for every n. The chosen iterations and epochs are
reported, so a binding cap would be visible.

## Evaluation

Out-of-sample R² against a zero forecast, per symbol, test day, horizon, model
and n. Per symbol, differences are paired within the test day: mean ± 1.96 s.e.
across the 8 test days, as in Phase 8. Comparisons:

* each model at n vs the same model at n = 2;
* CNN − GBM full, GBM full − ridge full and CNN − ridge full at each n;
* the change in the CNN − GBM gap: [CNN − GBM](n) − [CNN − GBM](2).

## Hypotheses (pre-registered; primary horizon 100 ms, n = 16 vs n = 2)

* **H41 (trees use more history).** GBM full at n = 16 − GBM full at n = 2 has
  CI > 0 on ≥ 3 of 4 symbols.
* **H42 (the network uses more history).** CNN at n = 16 − CNN at n = 2 has
  CI > 0 on ≥ 3 of 4 symbols.
* **H43 (the network gains more than the trees).**
  [CNN − GBM full](n = 16) − [CNN − GBM full](n = 2) has CI > 0 on ≥ 3 of 4
  symbols.
* **H44 (but still does not beat the trees).** CNN − GBM full at n = 16 has
  CI > 0 on 0 of 4 symbols.
* **H45 (a linear model on a dozen features needs little history).** ridge full
  at n = 16 − ridge full at n = 2 has CI > 0 on at most 1 of 4 symbols.

Secondary, descriptive (no hypothesis):

* full learning curves (all n) of every model at all four horizons;
* ridge window;
* n = 1 (one day, the validation day's own first 80%);
* seed spread of the CNN;
* chosen iterations, epochs and ridge penalties;
* fit time and peak memory per job.

## Reproducibility

Two jobs are refitted from scratch after the main run and compared with the
cache bit for bit (prediction digests, R², chosen settings):

* BTCUSDT, 2023-11-23, n = 4;
* ADAUSDT, 2023-11-30, n = 8.

Every process runs single-threaded, as in Phase 8. Parallelism comes from
separate processes, so results do not depend on the schedule. Library versions
are recorded in `run_metadata.json`.

## Compute budget

The CNN dominates the run time, and memory grows with n. The timing runs
(BTCUSDT, one thread):

| n | time | peak memory |
|---|---|---|
| 4 | 482 s (another job running) | 2.8 GB |
| 15 | 971 s | 7.3 GB |
| 15, after the change below | 929 s (another job running for half of it) | 3.6 GB |

After the first timings, the runner was changed to hold one copy of the
window features instead of three. The numerics are unchanged: Phase 8's
reproducibility check is again bit-identical (46 of 46 items), and the n = 15
timing chose the same iterations and epochs as before.

The full design is 4 symbols × 8 test days × 5 values of n = 160 jobs, about
22 CPU-hours. Jobs run four at a time (one per core) within a 12.5 GB memory
budget: a job starts only if the planning estimates of the running jobs plus
its own fit in the budget. All 160 jobs are run. None is dropped for its
result.

## Caveats known in advance

* **One regime, one month.** All test days are in late November 2023. A result
  here is about this month, not about crypto futures in general.
* **Consecutive test days are serially correlated.** The 1.96 s.e. interval
  treats them as independent and may be too narrow.
* **More days are also older days.** n confounds the amount of data with its
  age. If the market drifts, old days may hurt. The design cannot separate the
  two.
* **Four symbols.** "≥ 3 of 4" is a weak cross-sectional test. The symbols were
  chosen for their tick sizes before any result was seen.
* **Fixed settings.** With 8× more data, a larger network or more boosting
  iterations might be better. The settings stay at Phase 8's values so that n is
  the only thing that changes.
* **The validation slice is the same for every n.** It is the last 20% of one
  day, so the selection of iterations and epochs is noisy whatever n is.

## Work items and GitHub issue candidates (Phase 9)

| # | Work item | Labels |
|---|---|---|
| P9-1 | Data: 4 symbols × 24 consecutive days from data.binance.vision, grid per symbol-day with input digests | `data` |
| P9-2 | Refactor `run_phase8.fit_models` to take n training days one at a time, with Phase 8's reproducibility check re-run | `models`, `eval` |
| P9-3 | Runner: learning-curve jobs with a memory-budgeted scheduler, cached per job | `models`, `eval` |
| P9-4 | Paired comparisons, hypothesis checks, figures, reproducibility check on two jobs | `eval` |
| P9-5 | Results write-up | `docs` |

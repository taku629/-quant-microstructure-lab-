# Phase 15 plan

Written before any Phase 15 data were downloaded (2026-12-21). Hypotheses
are pre-registered here and will be reported in
[results-phase15.md](results-phase15.md) whether supported or not.

## Why this phase

Phase 14 confirmed Phase 8's frozen **two-day** job on untouched days. The
lab's other forecasting claims come from Phases 9–12:
* longer training helps the trees and the CNN at 100 ms;
* it helps the CNN more than the trees;
* weighting recent days more (half-life H = 4 days) helps both;
* with 16 recency-weighted days, the nine-seed CNN catches up with the
  trees, and beats them at 500 ms.

All four claims were found on **one block of 24 consecutive days**
(2023-11-07 … 30, 8 test days, four contracts), and that block was
re-analysed in four phases. Like the Phase 8 days before Phase 14, it has
become a validation set. Phase 15 runs the Phase 9–12 jobs, frozen,
**once**, on test days that no phase has used.

Nothing is traded, and there is no profit claim.

## Data

**Contracts.** Phase 9's four Binance USD-M perpetuals: BTCUSDT, SOLUSDT,
LTCUSDT and ADAUSDT. They cover relative ticks from 0.03 to 2.84 bps. The
data are `bookTicker` and `trades` from data.binance.vision, SHA-256
verified, gridded with the unchanged Phase 4 code.

**Two blocks of 20 consecutive days.**
* **Block A:** 2023-07-04 … 2023-07-23, with test days **2023-07-20 …
  23** (Thu–Sun).
* **Block B:** 2024-02-04 … 2024-02-23, with test days **2024-02-20 …
  23** (Tue–Fri).

Each test day needs the 16 consecutive days before it, and the free
tick-level archive covers 2023-05-16/20 … 2024-03-30 only (Phase 14). That
rules out spreading the 8 test days over the year:
* each test day spread out would need 16 days of its own;
* 8 such days would be ≈ 550 symbol-days of grids (≈ 25 GB), and the
  machine has 13 GB free.

Two blocks of 4 test days need 160 symbol-days (≈ 7.7 GB). That gives two
market regimes rather than one, far from November 2023 and from each other.

**How the dates were chosen.** The dates were fixed before any data for
them were seen: the 20th–23rd of the month, in July 2023 and February 2024.
* **The 20th–23rd.** The 1st and 4th are used test days, and a
  16-day window must fit before the test days within one month's data.
* **Those two months.** July 2023 is the second full month of the archive
  and February 2024 its last full month (March 2024 ends on the 30th). Both
  are at least three months from the November 2023 block.

**Untouched.**
* **Test days.** No test day is a day of an earlier panel (1st or 4th of
  a month, 2023-11-07 … 30, 2025-11-01). We checked that no file in
  `data/` and no line in `docs/`, `reports/`, `scripts/`, `src/` or `tests/`
  mentions a day from 2023-07-05 … 23 or 2024-02-05 … 23. The one match
  is `reports/phase14/data_summary.csv`: the last book timestamp of
  2024-02-04 is 00:00:00.005 on 2024-02-05. A test
  (`tests/test_phase15_design.py`) checks that the test days are disjoint
  from all earlier panels.
* **Training days.** Two training days were used before:
  * 2023-07-04 was a Phase 14 training day;
  * 2024-02-04 was a Phase 14 test day.

  They are training days here and are never evaluated, so this leaks
  nothing about the new test days.
* **Availability.** All 320 files exist on data.binance.vision. HEAD
  requests were made on 2026-12-21; nothing was downloaded.
* **Disk.** To make room, Phase 14's raw zips (6.2 GB) were deleted.
  Phase 14's grids and recorded checksums are kept, and the zips can be
  downloaded again and verified. The Phase 15 data stage deletes each raw
  zip after its grid and checksum are written (`--keep-raw` keeps them).

## The frozen jobs

For each contract and test day, three training configurations are fitted.
Each fits ridge full, ridge window, GBM full and the CNN with seeds 0-8,
every process on one core:

| config | training data | origin |
|---|---|---|
| `n2` | the 2 days before the test day, unweighted | Phase 9's n = 2 job |
| `eq` | the 16 days before it, equal weights through the weighted code path | Phase 11's baseline |
| `h4` | the 16 days before it, day weights 2^(−age/4) | Phase 11's H = 4 job |

* **Fixed across configurations.** Validation is the last 20% of the day
  before the test day in all three. The purge, stride, features and model
  settings are those of Phases 8–12. Nothing is tuned for Phase 15.
* **CNN.** The ensemble is the mean of the nine seeds.
* **Stored outputs.** Each job stores:
  * R² rows, chosen settings and prediction digests;
  * the sufficient statistics of the nine seeds' test predictions, as in
    Phase 14.
* **Code.** `scripts/run_phase15.py`. Library code is unchanged.

## Statistic

The statistic is Phase 14's pooled one, over four contracts:
1. Take the difference in R² for each test day, averaged over the 4
   contracts.
2. Average it over the 8 test days.
3. Form the interval mean ± t(7, 0.975) · √(se_day² + var_seed).
   * se_day is sd/√8 across days.
   * var_seed is the variance of the pooled mean over 2,000 resamples of
     the nine seeds, with replacement (fixed random seed 15).
   * The same seed resample is used in every configuration, so seed
     effects shared by two configurations cancel in their difference.
     Training days differ between configurations, so the networks are
     still different networks.

**No count rule.** Phase 14 showed that "CI > 0 on k of n contracts" mostly
measures power with 8 days (`implementation-plan.md` item 121), so it is
not used. The pooled rule alone is more lenient. Three things make the
hypotheses stricter:
* **Block rule.** Each direction hypothesis also needs a positive point
  estimate **in each block** on its own.
* **Size hypotheses.** Three hypotheses test whether an effect kept at
  least half its old size.
* **Reported in full.** Per-contract intervals are reported for every
  comparison.

**Why the block rule.** The 4 test days of a block are consecutive days of
one regime and are not independent. se_day treats them as independent and
may be too small. With only two blocks, a between-block variance cannot be
estimated. Requiring the sign in both blocks guards against one block
carrying the result.

## Old-day reference (computed before this plan; not evidence)

On Phase 9's test days (2023-11-23 … 30), with the same statistic and the
same code (`reports/phase15/old_reference.csv`), the inputs were:
* ridge and GBM from Phases 9 and 11;
* the 16-day CNN from Phase 12's stored predictions;
* the 2-day CNN with nine seeds, newly fitted for this reference (stage
  `oldref`).

At 100 ms, in pp of R² (interval as above):

| comparison | old mean | interval |
|---|---|---|
| GBM: 16 days H=4 − 2 days | +0.86 | [+0.63, +1.10] |
| CNN: 16 days H=4 − 2 days | +1.46 | [+1.11, +1.81] |
| CNN gain − GBM gain | +0.60 | [+0.29, +0.90] |
| GBM: H=4 − equal | +0.21 | [+0.12, +0.31] |
| CNN: H=4 − equal | +0.29 | [+0.11, +0.47] |
| CNN − GBM, 16 days H=4 | +0.22 | [−0.01, +0.46] |
| CNN − GBM, 16 days H=4, **500 ms** | +0.91 | [+0.56, +1.26] |

These old intervals come from 8 consecutive days of one regime, so they are
narrow. Intervals on two blocks of different regimes will be wider.

A dry run of the report stage, on these old days dressed as a Phase 15
cache (the first and last 4 test days as blocks), gave the expected values.
All hypotheses hold there, as they must on the days where they were found.
It also found a bug: a block's test days were taken from the whole block,
not its last four days. The bug was fixed before this plan was committed.

## Hypotheses (pre-registered)

**Direction.** Each holds only if both parts hold:
* (a) the pooled lower end is above zero;
* (b) the point estimate is positive in block A and in block B.

The horizon is 100 ms unless stated.

* **H64 (longer training helps the trees; Phase 9 H41, Phase 11 H50).**
  GBM full, 16 days H=4 − 2 days.
* **H65 (it helps the CNN; Phase 9 H42, Phase 11 H51).** CNN (seeds 0-8),
  16 days H=4 − 2 days.
* **H66 (it helps the CNN more; Phase 9 H43).** (CNN 16 days H=4 − CNN
  2 days) − (GBM 16 days H=4 − GBM 2 days).
* **H67 (recency weighting helps the trees; Phase 11 H50).** GBM full,
  H=4 − equal weights, 16 days.
* **H68 (recency weighting helps the CNN; Phase 11 H51, Phase 12 H53).**
  CNN (seeds 0-8), H=4 − equal weights.
* **H69 (with 16 recency-weighted days the CNN beats the trees at
  500 ms; Phase 9 C, Phase 13 Part B).** CNN − GBM full, both 16 days H=4,
  **500 ms**.

**Size.** Each holds if the new pooled mean is at least half the old one,
on point estimates. The new − old interval (± 1.96 s.e.) is reported as
well.
* **H70.** The H64 comparison: threshold +0.43 pp (old +0.86).
* **H71.** The H65 comparison: threshold +0.73 pp (old +1.46).
* **H72.** The H69 comparison (500 ms): threshold +0.46 pp (old +0.91).

**At 100 ms, CNN − GBM with 16 days H=4 is not a hypothesis.** Its old
interval includes zero. It is reported.

**What we expect, and why.**
* **H64, H65 likely hold.** They are large effects on the old days: the
  lower ends are about 6 and 8 standard errors above zero.
* **H69, H70, H71 likely hold.** The effects are large, but they come
  from one regime.
* **H66 and H72 are about even.**
* **H67 and H68 are less likely than not to hold.**
  * The effects are 0.2–0.3 pp.
  * Their old lower ends are only about 3 and 1.5 standard errors above
    zero, on narrow single-regime intervals.
  * Recency weighting should matter less when the regime is stable within
    a block, and more when it is not. We have no prior on which the new
    blocks are.

**Multiple testing.** Nine hypotheses are tested, with no correction.
Each pooled part is one-sided at 2.5%. The block rule and the size
hypotheses only make a false confirmation less likely. We will report a
Bonferroni check, as in Phase 14.

## Secondary (descriptive; no hypothesis)

* **All comparisons at all four horizons.** Pooled (`pooled.csv`), by block
  (`pooled_by_block.csv`) and per contract (`per_contract.csv`). The
  comparisons include:
  * CNN − GBM at each configuration;
  * GBM and CNN, equal − 2 days;
  * ridge, 16 days H=4 − 2 days and H=4 − equal;
  * the best configuration against ridge.
* **Mean R² by model and configuration** (`mean_r2.csv`).
* **Leave one test day out.** The six direction comparisons at their
  horizon.
* **Old against new days.** Every comparison and horizon
  (`old_vs_new_days.csv`).
* **Data and compute.** A summary of the new days, fit times and memory.

Not in scope:
* other half-lives (H = 2, 8);
* more than 16 days;
* the MLP;
* other contracts;
* the quoting stage.

## The one-shot rule

* The report stage computes the hypotheses once.
* **If a bug is found after that run:**
  * we fix it, rerun, and report **both** outputs, with the fix's commit;
  * the hypotheses are judged on the fixed run only if the bug made the
    first run wrong.
* No model, setting or statistic is changed for these days after the data
  stage starts. Anything computed later on them is labelled *exploratory*.

## Reproducibility

**Checks before this plan (all passed).**
* **`n2` against Phase 9.** All 32 old `n2` jobs were compared with
  Phase 9's n = 2 jobs. The items were prediction digests and R² of ridge
  full, ridge window and GBM full at four horizons, and of CNN seeds 0-2.
  **672 of 672 identical** (`oldref_check.csv`).
* **`eq` and `h4` against Phases 11 and 12** (BTCUSDT 2023-11-23):
  * ridge full, ridge window and GBM full against Phase 11's H = 0 and
    H = 4 jobs;
  * CNN seeds 0-2 against Phase 11's H = 4 job;
  * CNN seeds 0-8 and the ensemble against Phase 12.

  The ensemble R² from the sufficient statistics agreed within 10⁻⁶.
  **36 of 36 (`eq`) and 42 of 42 (`h4`) identical**
  (`path_check_eq.csv`, `path_check_h4.csv`).

**During and after the run.**
* **One core.** Every job records its core and XLA thread counts. The
  report refuses to run otherwise.
* **Refit check.** One job (LTCUSDT 2024-02-23, `h4`) is refitted from
  scratch after the main run and compared bit for bit.
* **Report rerun.** The report is rerun, and its outputs must be
  byte-identical.

## Compute budget

Measured costs come from the checks:
* `n2`: median 703 s, 2.2 GB;
* `eq`: 3,062 s, 3.79 GB;
* `h4`: 3,623 s, 3.79 GB.

| part | jobs | estimate |
|---|---|---|
| data: 4 contracts × 40 days | 160 | ≈ 7.7 GB of grids; raw zips deleted after gridding |
| fit: 3 configurations × 4 contracts × 8 test days | 96 | ≈ 64 CPU-hours |
| refit check | 1 | ≈ 1 h |

* **Wall clock.** Three 16-day jobs fit in memory at a time, so the fit
  stage takes about 22–24 h.
* **Resuming.** Every job is cached when it finishes, so an interruption
  resumes.
* **All jobs.** All are run, and none is dropped for its result.

## Caveats known in advance

* **Same ten months.** As in Phase 14, both blocks lie within the archive
  (2023-05 … 2024-03), so this says nothing about later years.
* **Two regimes, eight days.** The day-level interval may be too narrow
  (consecutive days). The block rule is the guard. A between-block
  variance cannot be estimated from two blocks.
* **Four contracts.** These are Phase 9's, chosen for their range of
  relative tick. Pooling over 4 is noisier than over 9.
* **Frozen settings.** The half-life H = 4 and the 16 days were chosen on
  the old block. This phase tests that choice. It does not search for a
  better one.

## Work items and GitHub issue candidates (Phase 15)

| # | Work item | Labels |
|---|---|---|
| P15-1 | Runner (three configurations, sufficient statistics, pooled linear combinations, block rule), tests, code-path checks, old-day reference | `eval`, `models` |
| P15-2 | Data: two 20-day blocks, 4 contracts, raw deleted after gridding | `data` |
| P15-3 | Fit, report (hypotheses, secondary tables, figure), refit check | `eval` |
| P15-4 | Results write-up | `docs` |

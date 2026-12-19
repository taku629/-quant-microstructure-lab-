# Phase 14 plan

Written before any Phase 14 data were downloaded (2026-12-19). Hypotheses are
pre-registered here and will be reported in
[results-phase14.md](results-phase14.md) whether supported or not.

## Why this phase

Phases 10–13 kept re-checking Phase 8's verdicts **on the same 8 test days**:
* on one core (Phase 10);
* with more seeds (Phase 13).

Each check was pre-registered, but each was designed after the previous
results were seen. Over several phases, the Phase 8 test days have become a
validation set. Count rules such as "≥ 7 of 9 contracts" made this worse:
one contract crossing the line flipped a verdict, which invited another
check.

Phase 14 stops this. It runs the Phase 8 job, frozen, **once**, on days that
no phase has downloaded, looked at or used, and judges the lab's main
forecasting claims with a pooled statistic fixed in advance. After this
phase, these days count as used like any other.

This is forecasting on public data only. Nothing is traded, and there is no
profit claim.

## Data

**Why not a later period.** We proposed testing on 2024-04 onward. That
cannot be done: the free tick-by-tick USD-M `bookTicker` archive on
data.binance.vision covers **2023-05-16/20 to 2024-03-30** only. We probed
BTCUSDT on 2026-12-19:
* 2023-05-15 returns 404 and 2023-05-20 returns 200;
* 2024-03-30 returns 200 and 2024-03-31 returns 404;
* all nine contracts are present on 2023-06-02 and 2024-03-30.

The fresh days therefore lie inside the same ten months as the earlier
panels. They are out of sample in the sense that matters here: no model,
statistic or setting in the lab has been computed on them. They are **not**
a later market regime.

**Days.** The **4th of each month, 2023-06-04 … 2024-03-04** (10 days); the
test days are **2023-08-04 … 2024-03-04** (8 days).

* **Untouched.** Earlier phases used three sets of days:
  * the 1st of each month 2023-06 … 2024-03 (Phases 3–8, 10, 13);
  * 2023-11-07 … 2023-11-30 (Phases 9–12);
  * 2025-11-01 (Phases 1–2).

  No 4th of a month is among them. Before this plan was written, we
  checked that no file in `data/` and no line in `docs/`, `reports/`,
  `scripts/`, `src/` or `tests/` mentions a 4th-of-month date. A test now
  checks that the new days are disjoint from the Phase 8 and Phase 9 panels.
* **Why the 4th.** Every day from the 7th to the 30th of November 2023 is
  used. A monthly series needs a day of the month that is free in every
  month, so it must fall between the 2nd and the 6th. The 4th is also three
  days from the nearest used day, so it is not adjacent to one. It was
  chosen before any data were seen.
* **Weekdays.** The days fall on different weekdays: Sun, Tue, Fri, Mon,
  Wed, Sat, Mon, Thu, Sun, Mon. Three of the 8 test days are weekend days
  (Sat 2023-11-04 and Sun 2024-02-04, plus the Sunday 2023-06-04, which is
  a training day). Weekend days were part of the Phase 8 panel as well.
* **Contracts and files.** The data are the nine Binance USD-M perpetuals of
  Phases 4–8, 13 (BTC, ETH, BNB, SOL, XRP, DOGE, ADA, LTC, LINK), `bookTicker`
  and `trades`. They are SHA-256 verified on download. The 100 ms grid is
  built with the unchanged Phase 4 code (`panel.build_day`).
* **Licence.** As before, raw files are not committed or redistributed, and
  `data/` is git-ignored.

The data stage computes no forecast or out-of-sample statistic. It writes
the grid and a data summary per symbol-day: number of updates and trades,
publication delay, longest gap and off-tick quotes dropped.

## The frozen job

This is Phase 8's job exactly, as rerun on one core (Phase 10) and with
nine CNN seeds (Phase 13). Nothing is tuned for Phase 14.

* **Training.** Each test day trains on the panel's two previous days.
  Validation is the last 20% of the later day, with the same purge, stride
  and feature set as Phase 8.
* **Models:**
  * ridge full, with its penalty chosen on validation;
  * GBM full, with Phase 8's parameters and its number of iterations chosen
    on validation;
  * the CNN, with Phase 8's settings and seeds 0 … 8; the ensemble is their
    mean.

  ridge window is fitted as well, because it is part of the job; it is not
  analysed.
* **Process.** Every fit process runs on one core, so XLA runs one thread.
* **Code.** The code is `scripts/run_phase14.py`. Library code is unchanged
  and the library versions are those of Phase 13.
* **Stored outputs.** Each job stores:
  * the R² rows, the chosen settings and the prediction digests;
  * for the CNN, the sufficient statistics of the nine seeds' test
    predictions (y′y, P′y and P′P on the non-overlapping test samples where
    all are finite).

  The R² of any ensemble of the seeds follows exactly from these
  statistics, so the predictions themselves are not stored.

## Statistic (changed from earlier phases, and why)

Earlier phases counted contracts whose own interval excludes zero. A count
mixes the size of an effect with each contract's noise. Phase 13 showed it
can flip on one contract.

Phase 14 judges the **average effect across the nine contracts**:

1. For each test day t, take the difference in R² between two models,
   averaged over the 9 contracts: d_t.
2. Compute the mean of d_t over the 8 test days.
3. **Day component.** The standard error of that mean across days:
   se_day = sd(d_t)/√8. Days are the independent units. Contracts on the
   same day are not independent, so they are averaged first.
4. **Seed component (comparisons with the CNN).** Resample the nine seeds
   with replacement 2,000 times (fixed random seed 14), and recompute the
   pooled mean for each resampled ensemble. var_seed is the variance of
   these means. It measures how much the verdict depends on which nine
   seeds were drawn. Phase 13 showed this matters.
5. **Interval.** mean ± t(7, 0.975) · √(se_day² + var_seed), with
   t(7, 0.975) = 2.365.
   * With only 8 days, we use the t quantile rather than 1.96 because it is
     the honest one.
   * Adding var_seed is conservative: se_day already contains some seed
     noise.

A hypothesis on a difference holds if the **lower end is above zero**.

**What the rule would have said on the old Phase 8 days.** We applied this
rule to the old days to calibrate expectations
(from Phase 13's stored predictions and Phase 10's one-core baselines;
the report reproduces it in `old_vs_new_days.csv`). Those days are already used, so this is not
evidence. At 100 ms, in pp of R²:

| comparison | mean | se_day | se_seed | interval |
|---|---|---|---|---|
| GBM full − ridge full | +1.85 | 0.25 | — | [+1.25, +2.45] |
| CNN − ridge full | +1.06 | 0.23 | 0.08 | [+0.48, +1.64] |
| GBM full − CNN | +0.79 | 0.17 | 0.08 | [+0.34, +1.24] |

The pooled rule is **more lenient** than the count rules it replaces. H36,
which failed in Phase 13 as a count, passes here on the old days. We chose
it because it answers the question we care about: is the average effect
positive? The per-contract counts are still reported (secondary). The
change is stated here so that it cannot be mistaken for moving the
goalposts after seeing the new data.

## Hypotheses (pre-registered; 100 ms, test days 2023-08-04 … 2024-03-04)

* **H58 (trees beat ridge; Phase 8 H35).** GBM full − ridge full, pooled:
  lower end > 0.
* **H59 (the nine-seed CNN beats ridge; Phase 8 H36, Phase 13 H55).** CNN
  (seeds 0-8) − ridge full, pooled, with the seed component: lower end > 0.
* **H60 (the trees beat the CNN; Phase 8 H37, Phase 13 H57).** GBM full −
  CNN (seeds 0-8), pooled, with the seed component: lower end > 0.
  * H37 was phrased as "the CNN does not beat the trees", which a null
    result would satisfy.
  * H60 asks for the stronger claim, that the trees are better. If H60
    fails because the interval includes zero, we will say that the lab's
    "trees beat the CNN" is not confirmed. We will not say that it is
    refuted.

**What we expect, and why.**
* On the old days, all three hold, with means 4 to 7 standard errors
  above zero.
* If the effects on new days are about the same size, all three should
  hold. H60 is the most likely to fail: its margin is the smallest, and
  the old days already showed the CNN–tree gap varying by contract.
* H58 failing would be the biggest surprise. Trees have beaten ridge at
  100 ms in every phase since Phase 3.

Three hypotheses are tested, each at the 95% level. No multiple-testing
correction is applied. Each criterion is one-sided at 2.5%. With three true nulls, the chance of
at least one false confirmation would be up to about 7%. We will say so in the results.

## Secondary (descriptive; no hypothesis)

* **Horizons.** The pooled comparisons at 500 ms, 1 s and 5 s.
* **Per contract.** Each contract's difference, mean ± 1.96 s.e. over days
  as in Phase 8, with the counts that Phase 8's count rules would give.
  These are reported so that the change of statistic can be seen.
* **Seed count.** Each single seed's pooled CNN − ridge, and the mean,
  minimum and maximum over the 84 three-seed ensembles. Does a single seed
  fall below ridge again, as in Phase 13?
* **Leave one test day out.** The pooled comparisons at 100 ms.
* **Old against new days.** The same statistic on the old Phase 8 days, and
  new − old with a ± 1.96 s.e. interval (independent sets of days). Do the
  effects shrink on fresh data?
* **Data.** A summary of the new days, and fit times and memory.

Not in scope:
* the MLP;
* ridge window against ridge full (H38);
* the quoting stage (H40), which would need the Phase 7 simulator rerun;
* recency weighting and longer training (Phases 9–12), which need many
  consecutive days per test day.

## The one-shot rule

* The report stage computes the hypotheses once.
* If a bug is found after that run:
  * we fix it, rerun, and report **both** outputs, with the fix's commit;
  * the hypotheses are judged on the fixed run only if the bug made the
    first run wrong, not because the fix changes a verdict.
* No model, setting or statistic is added or changed for these days after
  the data stage starts.
* Anything computed later on them is labelled *exploratory*.

## Reproducibility

* **Code path (checked before this plan was committed).** The frozen job
  was run on Phase 8's first job, BTCUSDT 2023-08-01 (old data), and
  compared with:
  * Phase 10's one-core job: digests and R² of ridge full and GBM full at
    all four horizons, and of CNN seeds 0-2;
  * Phase 13's job: digests and R² of CNN seeds 0-8 and of the ensemble;
  * the ensemble R² recomputed from the sufficient statistics, which must
    agree to within 10⁻⁶.

  Results are in `reports/phase14/path_check.csv`, and the outcome is
  recorded below.
* **One core per fit.** Each job records its core and XLA thread counts.
  The report refuses to run unless every job ran on one core and one XLA
  thread.
* **Refit check.** One job (DOGEUSDT 2024-03-04) is refitted from scratch
  after the main run and compared bit for bit: digests, all R² values,
  settings and the sufficient statistics.
* **Tests.** `tests/test_phase14_pooled.py` covers:
  * that the sufficient statistics reproduce the ensemble and single-seed
    R²;
  * the pooled interval with and without the seed component;
  * the fixed seed resamples;
  * that the new days are disjoint from the earlier panels.

**Result of the check before this plan: 37 of 37 items identical.**

* **Against Phase 10's one-core job.** The digests and R² of ridge full and
  GBM full at all four horizons, and of CNN seeds 0, 1 and 2, are
  identical.
* **Against Phase 13's job.** The digests and R² of CNN seeds 0-8 and of
  the nine-seed ensemble are identical.
* **Sufficient statistics.** The nine-seed R² recomputed from them differs
  from the stored value by at most 3.3 × 10⁻¹⁶.
* **Cost.** The job took 644 s on one core and 2.33 GB at peak.

So the frozen job is exactly the Phase 8 / Phase 13 job, and it will be
applied to the new days unchanged.

## Compute budget

| part | jobs | estimate |
|---|---|---|
| data: 9 contracts × 10 days | 90 | ≈ 7 GB of downloads, ≈ 2.5 GB of grids |
| fit: ridge, GBM, CNN × 9 seeds | 72 | ≈ 11 min each (644 s measured), ≈ 13 CPU-hours |
| refit check | 1 | ≈ 15 min |
| report | — | ≈ 15 min |

* **Fit.** Four jobs run at a time, so the fit stage takes about 3.5 hours.
* **Disk.** The sufficient statistics take a few MB. About 17 GB of disk
  is free.
* **Resuming.** All jobs are run, and none is dropped for its result. Each
  job is cached when it finishes, so an interrupted run resumes.

## Caveats known in advance

* **Same ten months.** The new days are interleaved with the old ones, not
  later. A result here says the effects are not an artefact of the
  particular old test days. It does not say they persist into 2024–2026.
* **Eight test days.** The intervals are wide, and a failed hypothesis may
  be a lack of power rather than a lack of effect.
* **Training days a month apart.** These are Phase 8's design, kept
  frozen. Phase 9 showed that more, and more recent, training days help
  the CNN more than the trees. This phase does not test the best
  configuration, only the frozen one.
* **The pooled statistic weights contracts equally.** It can hide a
  contract where the sign flips. The per-contract table shows this.

## Work items and GitHub issue candidates (Phase 14)

| # | Work item | Labels |
|---|---|---|
| P14-1 | Runner (frozen Phase 8 job on new days, sufficient statistics, pooled seed-aware statistic), tests, code-path check | `eval`, `models` |
| P14-2 | Data: download and grid the 4th of each month, 9 contracts | `data` |
| P14-3 | Fit, report (hypotheses, secondary tables, figure), refit check | `eval` |
| P14-4 | Results write-up | `docs` |

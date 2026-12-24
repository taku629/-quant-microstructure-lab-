# Phase 15 results

Produced by `python scripts/run_phase15.py` (stages `oldref`, `check`,
`data`, `fit`, `report`, `repro`). Plan and pre-registered hypotheses:
[phase15-plan.md](phase15-plan.md), committed (`1f61239`) before any
Phase 15 test day was downloaded. All tables are in
[`reports/phase15/`](../reports/phase15/).

> **Scope.** The best training configuration found on the Phase 9 block
> (16 days, day weights with a half-life of 4 days) was run **once** on
> two blocks of days that no earlier phase had used. The run compared three
> frozen configurations, for four Binance USD-M perpetuals (BTCUSDT,
> SOLUSDT, LTCUSDT, ADAUSDT):
>
> | name | training |
> |---|---|
> | `n2` | the 2 previous days, unweighted (Phase 9's n = 2 job) |
> | `eq` | the 16 previous days, equal weights |
> | `h4` | the 16 previous days, weights 2^(−age/4) |
>
> * **Block A:** 2023-07-04 … 23, with test days 2023-07-20 … 23.
> * **Block B:** 2024-02-04 … 23, with test days 2024-02-20 … 23.
>
> Each configuration fits ridge full, ridge window, GBM full and the CNN
> with seeds 0-8 (the ensemble is the mean), on one core.
>
> Nothing is traded. Differences are in **percentage points (pp) of R²**,
> out of sample against a zero forecast. The **pooled** statistic averages
> a difference over the four contracts on each test day, then over the 8
> test days. Its interval is mean ± t(7, 0.975) · √(se_day² + var_seed).
> var_seed comes from 2,000 paired resamples of the nine seeds (seed 15),
> and is zero for comparisons without the CNN. **Per-contract** intervals
> are mean ± 1.96 s.e. over a contract's 8 test days.

**Summary.** The report stage was run once. Seven of the nine
pre-registered hypotheses hold, and two fail. Every verdict was the one
the plan called likely, except the two about-even calls (H66 and H72),
which both hold.

* **Training on 16 days instead of 2 replicates on fresh days.** At
  100 ms:

  | comparison | old days | new days | new / old |
  |---|---|---|---|
  | GBM: 16 days H=4 − 2 days | +0.86 | +0.62 [+0.53, +0.72] | 0.72 |
  | CNN: 16 days H=4 − 2 days | +1.46 | +1.49 [+1.28, +1.71] | 1.02 |
  | CNN gain − GBM gain | +0.60 | +0.87 [+0.66, +1.08] | 1.46 |

* **The CNN beats the trees at 500 ms with 16 weighted days (H69).** The
  difference is +1.01 [+0.72, +1.29] pp, against +0.91 on the old days. It
  is significant on all four contracts.
* **Recency weighting does not replicate (H67 and H68 fail).** With
  16 days, H=4 − equal weights is −0.03 pp for the trees and −0.07 pp for
  the CNN at 100 ms. Both intervals include zero, and both point estimates
  are negative in both blocks. Both are significantly smaller than on the
  old days.

What this settles and what it does not:

* **The gain is from more data, not from weighting it.** "Use 16 days, not
  2" is the finding that survives a fresh test, for both models and most
  of all for the CNN. "Weight recent days more" was an effect of the block
  it was tuned on (Phase 11), or one too small for this design to see.
  Equal weights do at least as well on the new days.
* **The model ranking depends on the training length.**
  * With 2 days, the trees beat the CNN at 100 ms (CNN − GBM
    −0.39 [−0.70, −0.08] pp), as in Phase 14.
  * With 16 days, the CNN beats the trees at 100 ms (+0.48 [+0.14,
    +0.82], not a hypothesis) and at 500 ms (H69).

  At 100 ms the 16-day CNN lead comes almost entirely from BTCUSDT; the
  other three contracts are within ±0.25 pp of zero.
* **Gains are uneven across contracts.** BTCUSDT gains most from longer
  training: +1.57 pp for the trees and +3.29 pp for the CNN at 100 ms. For
  the trees, the gain on SOLUSDT and ADAUSDT is not significant. A
  four-contract mean says little about any one contract.
* **Still the same ten months.** Both blocks lie within 2023-05 … 2024-03,
  because the free tick-level archive ends on 2024-03-30. This says
  nothing about later years.

## A. Checks

* **Code path (passed, before the plan).**
  * `n2` against Phase 9: 672 of 672 items identical
    (`oldref_check.csv`).
  * `eq` against Phases 11 and 12: 36 of 36 identical
    (`path_check_eq.csv`).
  * `h4` against Phases 11 and 12: 42 of 42 identical
    (`path_check_h4.csv`).
* **One core per fit.** All 96 jobs ran on one CPU core and one XLA thread
  (`chosen_settings.csv`). The report checks this and refuses to run
  otherwise.
* **Refit check (passed).** LTCUSDT 2024-02-23 (`h4`) was refitted from
  scratch after the main run. All **25 of 25** items are identical
  (`reproducibility.csv`):
  * the prediction digests of ridge full, GBM full and ridge window at
    four horizons;
  * the digests of CNN seeds 0-8 and of the ensemble;
  * all R² values, the chosen settings and the sufficient statistics.
* **Report rerun.** Running the report stage a second time gave
  byte-identical output for all 18 files in `reports/phase15/` (md5).
* **One shot.** The hypotheses were computed by the first report run.
  Nothing in the code, settings or statistic was changed after the data
  stage started (`git diff` against `1f61239` was empty before the fit
  resumed and before the report). No bug was found, so there is one run
  to report.

## B. Pre-registered hypotheses

From `hypotheses.csv`, in pp. A direction hypothesis holds only if
(a) the pooled lower end is above zero and (b) the mean is positive in
both blocks.

| hypothesis | comparison | horizon | (a) pooled mean [interval] | (b) block A / block B | verdict |
|---|---|---|---|---|---|
| H64 | GBM: 16 days H=4 − 2 days | 100 ms | +0.62 [+0.53, +0.72] ✓ | +0.56 / +0.69 ✓ | **holds** |
| H65 | CNN: 16 days H=4 − 2 days | 100 ms | +1.49 [+1.28, +1.71] ✓ | +1.51 / +1.48 ✓ | **holds** |
| H66 | CNN gain − GBM gain | 100 ms | +0.87 [+0.66, +1.08] ✓ | +0.95 / +0.79 ✓ | **holds** |
| H67 | GBM: H=4 − equal | 100 ms | −0.03 [−0.08, +0.02] ✗ | −0.02 / −0.05 ✗ | **fails** |
| H68 | CNN: H=4 − equal | 100 ms | −0.07 [−0.21, +0.08] ✗ | −0.01 / −0.13 ✗ | **fails** |
| H69 | CNN − GBM, 16 days H=4 | **500 ms** | +1.01 [+0.72, +1.29] ✓ | +0.84 / +1.18 ✓ | **holds** |

| hypothesis | comparison | old pooled mean | threshold (½ old) | new pooled mean | new − old [± 1.96 s.e.] | verdict |
|---|---|---|---|---|---|---|
| H70 | as H64 | +0.86 | +0.43 | +0.62 | −0.24 [−0.45, −0.03] | **holds** |
| H71 | as H65 | +1.46 | +0.73 | +1.49 | +0.03 [−0.31, +0.37] | **holds** |
| H72 | as H69 (500 ms) | +0.91 | +0.46 | +1.01 | +0.10 [−0.28, +0.47] | **holds** |

* **In `hypotheses.csv`,** the `new_minus_old_lo`/`_hi` columns of the
  H70–H72 rows hold the new − old interval.
* **H70 holds, but the effect shrank.** The trees' gain from 16 days is
  72% of its old size, and the new − old interval excludes zero. The rule
  asked for half, so H70 holds. The size on old days was too high for the
  trees, though not for the CNN.
* **Pooled components.** For H65, se_day = 0.077 pp and se_seed =
  0.049 pp. For H69 they are 0.113 and 0.043. For the GBM comparisons the
  seed component is zero.
* **Multiple testing.** Nine hypotheses were tested with no correction, as
  stated in the plan. As a check (not pre-registered), a Bonferroni
  correction over the six direction tests widens each pooled interval to
  t(7, 1 − 0.025/6) = 3.64 standard errors. The lower ends are then:
  * H64: +0.48
  * H65: +1.16
  * H66: +0.55
  * H67: −0.10
  * H68: −0.29
  * H69: +0.57

  No verdict changes.
* **Against our predictions.** We expected H64, H65, H69, H70 and H71 to
  hold, and H67 and H68 to fail. We called H66 and H72 about even. All of
  these came out as expected, and H66 and H72 both hold.

## C. Per contract

From `per_contract.csv`: mean [mean ± 1.96 s.e.] over 8 test days, in pp.
**Bold** marks an interval that excludes zero.

| contract | GBM: 16d H=4 − 2d | CNN: 16d H=4 − 2d | CNN gain − GBM gain | GBM: H=4 − equal | CNN: H=4 − equal | CNN − GBM, 16d H=4, 500 ms |
|---|---|---|---|---|---|---|
| BTCUSDT | **+1.57 [+1.11, +2.03]** | **+3.29 [+2.37, +4.22]** | **+1.72 [+1.18, +2.26]** | **−0.12 [−0.20, −0.04]** | **−0.31 [−0.52, −0.09]** | **+1.33 [+0.84, +1.82]** |
| SOLUSDT | +0.12 [−0.03, +0.27] | **+0.63 [+0.29, +0.97]** | **+0.51 [+0.26, +0.77]** | −0.04 [−0.18, +0.10] | −0.06 [−0.21, +0.09] | **+0.78 [+0.56, +0.99]** |
| LTCUSDT | **+0.63 [+0.49, +0.76]** | **+1.07 [+0.75, +1.39]** | **+0.45 [+0.21, +0.69]** | +0.07 [−0.02, +0.17] | −0.04 [−0.25, +0.16] | **+1.10 [+0.54, +1.67]** |
| ADAUSDT | +0.19 [−0.16, +0.53] | **+0.98 [+0.52, +1.44]** | **+0.80 [+0.25, +1.34]** | −0.04 [−0.18, +0.11] | +0.14 [−0.11, +0.39] | **+0.82 [+0.04, +1.60]** |
| > 0 / < 0 | 2 / 0 | 4 / 0 | 4 / 0 | 0 / 1 | 0 / 1 | 4 / 0 |

* **BTCUSDT carries much of the 100 ms gain.** It has the largest gain
  from longer training for both models. For the trees, its gain is
  2.5 times the pooled mean.
* **Recency weighting is significantly worse on BTCUSDT,** for both
  models. On the other three contracts it is within ±0.15 pp of zero.
* **CNN − GBM at 100 ms (not a hypothesis):**
  * With 16 days H=4: BTCUSDT +1.46 [+1.08, +1.85]. SOLUSDT +0.06,
    LTCUSDT +0.16 and ADAUSDT +0.23, all with intervals that include zero.
  * With 2 days: negative on all four contracts, and significant on three
    (SOLUSDT −0.45, LTCUSDT −0.29, ADAUSDT −0.57; BTCUSDT −0.26
    [−0.56, +0.05]).

![Per-contract comparisons at 100 ms](../reports/phase15/fig1_comparisons_by_contract_100ms.png)

The figure shows the six comparisons at 100 ms, per contract, with
± 1.96 s.e. bars. Its y-axis is the R² difference as a fraction
(0.01 = 1 pp). The last panel item is CNN − GBM at 100 ms, not H69's
500 ms.

## D. Pooled comparisons at all horizons (secondary)

From `pooled.csv`, in pp. **Bold** marks an interval that excludes zero.

| comparison | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| GBM: 16d H=4 − 2d | **+0.62 [+0.53, +0.72]** | +0.08 [−0.07, +0.24] | +0.19 [−0.02, +0.40] | +0.12 [−0.10, +0.34] |
| CNN: 16d H=4 − 2d | **+1.49 [+1.28, +1.71]** | **+0.71 [+0.44, +0.98]** | **+0.38 [+0.12, +0.64]** | +0.13 [−0.07, +0.33] |
| CNN gain − GBM gain | **+0.87 [+0.66, +1.08]** | **+0.63 [+0.33, +0.92]** | +0.19 [−0.10, +0.48] | +0.01 [−0.18, +0.20] |
| GBM: H=4 − equal | −0.03 [−0.08, +0.02] | +0.03 [−0.04, +0.10] | +0.01 [−0.03, +0.06] | −0.06 [−0.23, +0.12] |
| CNN: H=4 − equal | −0.07 [−0.21, +0.08] | +0.02 [−0.08, +0.12] | −0.00 [−0.10, +0.10] | −0.04 [−0.17, +0.08] |
| CNN − GBM, 16d H=4 | **+0.48 [+0.14, +0.82]** | **+1.01 [+0.72, +1.29]** | +0.43 [−0.07, +0.93] | +0.22 [−0.17, +0.62] |
| CNN − GBM, 16d equal | **+0.51 [+0.25, +0.77]** | **+1.02 [+0.72, +1.32]** | +0.45 [−0.05, +0.95] | +0.21 [−0.07, +0.49] |
| CNN − GBM, 2d | **−0.39 [−0.70, −0.08]** | **+0.38 [+0.01, +0.75]** | +0.24 [−0.13, +0.62] | +0.22 [−0.19, +0.62] |
| GBM: equal − 2d | **+0.66 [+0.55, +0.77]** | +0.05 [−0.16, +0.27] | +0.18 [−0.00, +0.36] | +0.18 [−0.06, +0.42] |
| CNN: equal − 2d | **+1.56 [+1.38, +1.74]** | **+0.69 [+0.38, +1.00]** | **+0.38 [+0.07, +0.70]** | **+0.18 [+0.00, +0.35]** |
| ridge: 16d H=4 − 2d | +0.13 [−0.06, +0.33] | +0.08 [−0.13, +0.29] | +0.06 [−0.17, +0.28] | −0.13 [−0.56, +0.29] |
| ridge: H=4 − equal | +0.05 [−0.04, +0.14] | +0.02 [−0.09, +0.13] | **+0.06 [+0.00, +0.11]** | −0.01 [−0.04, +0.02] |
| GBM − ridge, 16d H=4 | **+2.38 [+1.84, +2.91]** | **+1.54 [+1.20, +1.87]** | **+1.29 [+1.06, +1.52]** | +0.41 [−0.10, +0.92] |
| CNN − ridge, 16d H=4 | **+2.86 [+2.28, +3.43]** | **+2.54 [+2.03, +3.05]** | **+1.72 [+1.28, +2.17]** | **+0.63 [+0.38, +0.89]** |

* **The gain from more days falls with the horizon.** For the CNN it is
  +1.49 pp at 100 ms and +0.13 pp at 5 s. For the trees it is
  significant only at 100 ms.
* **Equal − 2 days is about as large as H=4 − 2 days** at every horizon,
  for both models. It is slightly larger for the CNN at 100 ms (+1.56
  against +1.49).
* **Ridge barely gains from more days.** At 100 ms, the 16-day gain is
  +0.13 pp, with an interval that includes zero. The ridge H=4 − equal
  interval at 1 s has a lower end of +0.004 pp. It is one of 56 cells, and
  we do not read anything into it.

## E. Mean R²

From `mean_r2.csv`: R² in %, averaged over 4 contracts × 8 test days.

| horizon | model | 2 days | 16 days equal | 16 days H=4 |
|---|---|---|---|---|
| 100 ms | CNN | 4.95 | **6.52** | 6.45 |
| 100 ms | GBM full | 5.35 | 6.00 | 5.97 |
| 100 ms | ridge full | 3.46 | 3.55 | 3.59 |
| 500 ms | CNN | 6.44 | 7.13 | **7.15** |
| 500 ms | GBM full | 6.06 | 6.11 | 6.14 |
| 500 ms | ridge full | 4.53 | 4.59 | 4.61 |
| 1 s | CNN | 6.33 | **6.71** | 6.71 |
| 1 s | GBM full | 6.08 | 6.26 | 6.28 |
| 1 s | ridge full | 4.93 | 4.93 | 4.99 |
| 5 s | CNN | 4.08 | **4.25** | 4.21 |
| 5 s | GBM full | 3.86 | 4.04 | 3.99 |
| 5 s | ridge full | 3.71 | 3.59 | 3.58 |

**Bold** marks the best cell at each horizon. On these days the best
configuration is the CNN with 16 days at every horizon. The equal-weight
and H=4 versions are within 0.07 pp of each other.

## F. Old against new days

From `old_vs_new_days.csv`, at the hypotheses' horizons, in pp. The old
days are Phase 9's test days 2023-11-23 … 30 (refitted for this phase with
nine seeds, `old_reference.csv`).

| comparison | horizon | old | new | new − old [± 1.96 s.e.] |
|---|---|---|---|---|
| GBM: 16d H=4 − 2d | 100 ms | +0.86 | +0.62 | **−0.24 [−0.45, −0.03]** |
| CNN: 16d H=4 − 2d | 100 ms | +1.46 | +1.49 | +0.03 [−0.31, +0.37] |
| CNN gain − GBM gain | 100 ms | +0.60 | +0.87 | +0.27 [−0.03, +0.58] |
| GBM: H=4 − equal | 100 ms | +0.21 | −0.03 | **−0.24 [−0.33, −0.16]** |
| CNN: H=4 − equal | 100 ms | +0.29 | −0.07 | **−0.36 [−0.55, −0.17]** |
| CNN − GBM, 16d H=4 | 100 ms | +0.22 | +0.48 | +0.25 [−0.09, +0.60] |
| CNN − GBM, 16d H=4 | 500 ms | +0.91 | +1.01 | +0.10 [−0.28, +0.47] |
| CNN − GBM, 2d | 100 ms | −0.37 | −0.39 | −0.02 [−0.38, +0.35] |

* **The recency-weighting gain is gone at 100 ms, 500 ms and 1 s.** For
  both models, H=4 − equal is significantly smaller on the new days at
  each of these horizons. For example, the trees at 500 ms show
  −0.09 [−0.17, −0.01], and at 1 s −0.10 [−0.16, −0.04]. At 5 s the CNN
  difference is still significant (−0.15 [−0.29, −0.01]) and the trees'
  is not.
* **The training-length effect for the CNN is the same size as before.**
  For the trees it is smaller.

## G. Leave one test day out

From `leave_one_day_out.csv`: the six direction comparisons, each with one
of the 8 test days left out (t with 6 degrees of freedom).

| comparison | horizon | lowest lower end | highest upper end | verdict on (a) in all 8 |
|---|---|---|---|---|
| GBM: 16d H=4 − 2d | 100 ms | +0.51 | +0.74 | holds |
| CNN: 16d H=4 − 2d | 100 ms | +1.23 | +1.77 | holds |
| CNN gain − GBM gain | 100 ms | +0.61 | +1.13 | holds |
| GBM: H=4 − equal | 100 ms | −0.09 | +0.03 | fails |
| CNN: H=4 − equal | 100 ms | −0.26 | +0.12 | fails |
| CNN − GBM, 16d H=4 | 500 ms | +0.65 | +1.36 | holds |

No single day decides any pooled part.

## H. Data and compute

* **Data.**
  * 160 day files (4 contracts × 40 days), from data.binance.vision, each
    checked against its published SHA-256.
  * 1.46 billion book updates and 251 million trades.
  * The longest gap between book updates on any day was 7.8 s.
  * 4,160 off-tick quotes were dropped, out of 1.46 billion.
  * The grids take 7.4 GB in `data/processed/phase15/`. The raw zips were
    deleted after gridding, and their checksums are kept in each day's
    info file. No data are committed.
* **Compute (`chosen_settings.csv`).**

  | configuration | jobs | median fit | range | peak memory |
  |---|---|---|---|---|
  | `n2` | 32 | 744 s | 485–1,034 s | 2.27–2.39 GB |
  | `eq` | 32 | 4,063 s | 2,449–6,524 s | 3.73–3.84 GB |
  | `h4` | 32 | 3,451 s | 2,479–4,566 s | 3.74–3.91 GB |

  The total is 75.6 CPU-hours, against the plan's estimate of about 64.
  `eq` was slower than `h4` only because most `eq` jobs ran on the slower
  host after a container restart (see below). The fit times measure the
  host, not the configuration.

## I. Deviations from the plan

None of these touched a model, a setting or a statistic.

* **Data stage: three out-of-memory failures.** Gridding a BTCUSDT day of
  February 2024 took 5–9 GB.
  * The data stage first ran three days in parallel and ran out of memory.
  * It was restarted two at a time and ran out of memory again, with two
    BTCUSDT days at about 7.3 GB each.
  * It was restarted with BTCUSDT one day at a time. That failed once more,
    with one BTCUSDT day at 9.2 GB while the other contracts ran.
  * Finally BTCUSDT was gridded alone, serially, and the other contracts
    two at a time.

  An unfinished day is rebuilt from its raw files on the next run. The
  fit stage, chained after the data stage, refused to start while grids
  were missing. All 160 grids were finished (14:50 UTC on 2026-12-21)
  before any fit started.
* **Two container restarts during the fit.**
  * The first was at about 04:03 UTC on 2026-12-22, with 40 jobs cached.
  * The second was at about 12:25 UTC, with 51 jobs cached. It was found at
    14:11.

  Each time, the fit stage was rerun after checking that the runner was
  unchanged. Cached jobs were kept, and the jobs that were running were
  refitted from scratch. Each job is fitted independently with fixed
  seeds, so a restart cannot change a result. The refit check (section A)
  tests this.
* **A slower host after the first restart.** `eq` jobs took 4,300–6,500 s
  instead of about 3,000 s. With the restarts, the fit stage took about
  31 h of wall clock (14:50 UTC on 2026-12-21 to 21:31 UTC on 2026-12-22)
  instead of 22–24 h. About 4.5 h of that was lost while the second
  restart went unnoticed. This changed the wall clock, not the results.
* **Phase 14's raw zips were deleted** to make room (164 files, 6.17 GB).
  Their checksums are kept in the Phase 14 info files, and its grids are
  kept.

## Interpretation

* **The recommended training setup is now "16 days, equal weights".** The
  16-day effect replicates for both models, and most for the CNN.
  Weighting by recency does not. Equal weights are simpler and do at least
  as well on fresh days.
* **Phase 11's recency result was a block-specific effect.** On the old
  block (November 2023), H = 4 beat equal weights by 0.2–0.3 pp, with
  narrow intervals. On two new blocks it does not. Phase 11 chose H = 4 on
  that same block, so its intervals were too narrow for a claim about
  other periods. This is the case the block rule in the plan was written
  for.
* **"Which model is best" has no answer without the training length.**
  * With 2 days of training, the trees beat the CNN at 100 ms (Phase 14,
    and here).
  * With 16 days, the CNN is best at every horizon on mean R². It is
    significantly better than the trees at 100 ms and 500 ms.
  * At 100 ms its lead rests on BTCUSDT. At 500 ms it is significant on
    all four contracts.
* **Caveats.**
  * Eight test days in two blocks, from the same ten months.
  * Four contracts, with BTCUSDT carrying much of the gain.
  * R² is not profit: nothing here includes costs or a trading rule.

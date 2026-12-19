# Phase 14 results

Produced by `python scripts/run_phase14.py` (stages `data`, `fit`, `report`,
`repro`). Plan and pre-registered hypotheses: [phase14-plan.md](phase14-plan.md),
committed (`06dbd9d`) and amended (`17f273b`) before any Phase 14 data were
downloaded. All tables are in [`reports/phase14/`](../reports/phase14/).

> **Scope.** Phase 8's job, frozen (ridge full, GBM full, and the CNN with
> nine seeds, on one core), run **once** on days that no earlier phase had
> downloaded or used: the **4th of each month**, 2023-06-04 … 2024-03-04.
> The test days are 2023-08-04 … 2024-03-04 (8 days), for the same nine
> Binance USD-M perpetuals. Each test day trains on the two previous panel
> days, as in Phase 8.
>
> Nothing is traded. Differences are in **percentage points (pp) of R²**,
> out of sample against a zero forecast, on non-overlapping test samples.
> The **pooled** statistic averages a difference over the nine contracts on
> each test day. Its interval is mean ± t(7, 0.975) · √(se_day² + var_seed).
> var_seed applies only to comparisons with the CNN, and comes from 2,000
> resamples of the nine seeds. **Per-contract** intervals are mean ± 1.96
> s.e. over a contract's 8 test days, exactly as in Phase 8. "CI > 0" means
> the lower end is above zero.

**Summary.** The report stage was run once, and five of the six
pre-registered hypotheses hold.

* **The three effects replicate on fresh days, at about their old size.**
  At 100 ms:

  | comparison | old days | new days | new / old |
  |---|---|---|---|
  | GBM full − ridge full | +1.85 | +1.74 [+1.28, +2.19] | 0.94 |
  | CNN − ridge full | +1.06 | +1.09 [+0.65, +1.52] | 1.02 |
  | GBM full − CNN | +0.79 | +0.65 [+0.32, +0.99] | 0.83 |

  None of the three new − old differences is distinguishable from zero.
* **H58 holds.** The trees beat ridge pooled, and on 9 of 9 contracts.
* **H59 fails, as we predicted in the plan.** The nine-seed CNN beats ridge
  pooled, but on only **6 of 9** contracts, short of the 7 required. The
  same count as on the old days, with a different set of misses.
* **H60 holds.** The trees beat the CNN pooled. The CNN beats the trees on
  0 of 9 contracts.
* **H61–H63 hold.** Each effect is at least half its old size.

What this settles and what it does not:

* The ranking **GBM > nine-seed CNN > ridge at 100 ms** is not an artefact
  of the old test days. It replicates in direction and size on 8 untouched
  days.
* "The CNN beats ridge on ≥ 7 of 9 contracts" fails for the third time
  (Phase 10, Phase 13, Phase 14). The pooled gain is the same size as
  before, but which contracts miss changes from one set of days to the
  next. The miss is contract-level noise around a positive average, not a
  contract where the CNN is reliably worse. That is our reading. The
  pre-registered verdict is "not supported", and we keep it.
* This is a test within the same ten months (2023-06 … 2024-03), because the
  free tick-level archive ends on 2024-03-30. It does not show that the
  effects persist into a later regime.

## A. Checks

* **Code path (passed, before the plan).** The frozen job was refitted on
  old data (BTCUSDT 2023-08-01). All 37 of 37 items were identical to
  Phases 10 and 13 (`path_check.csv`). The ensemble R² recomputed from the
  sufficient statistics matched to within 3.3 × 10⁻¹⁶.
* **One core per fit.** All 72 jobs ran on one CPU core and one XLA thread
  (`chosen_settings.csv`). The report checks this and refuses to run
  otherwise.
* **Refit check (passed).** DOGEUSDT 2024-03-04 was refitted from scratch
  after the main run. All **25 of 25** items are identical
  (`reproducibility.csv`):
  * the prediction digests of ridge full, GBM full and ridge window at
    four horizons;
  * the digests of CNN seeds 0-8 and of the ensemble;
  * all R² values, the chosen settings and the sufficient statistics.
* **Report rerun.** Running the report stage a second time gave
  byte-identical CSVs and figure (md5).
* **One shot.** The hypotheses were computed by the first report run.
  Nothing in the code, settings or statistic was changed after the data
  stage started. No bug was found, so there is one run to report.

## B. Pre-registered hypotheses (100 ms)

From `hypotheses.csv`:

| hypothesis | comparison | (a) pooled mean [interval] | (b) count | verdict |
|---|---|---|---|---|
| H58 | GBM full − ridge full | +1.74 [+1.28, +2.19] ✓ | CI > 0 on 9 of 9 (need ≥ 7) ✓ | **holds** |
| H59 | CNN (seeds 0-8) − ridge full | +1.09 [+0.65, +1.52] ✓ | CI > 0 on **6 of 9** (need ≥ 7) ✗ | **fails** |
| H60 | GBM full − CNN (seeds 0-8) | +0.65 [+0.32, +0.99] ✓ | CNN − GBM full CI > 0 on 0 of 9 (need ≤ 2) ✓ | **holds** |

| hypothesis | comparison | old pooled mean | threshold (½ old) | new pooled mean | new − old [± 1.96 s.e.] | verdict |
|---|---|---|---|---|---|---|
| H61 | GBM full − ridge full | +1.85 | +0.92 | +1.74 | −0.11 [−0.73, +0.51] | **holds** |
| H62 | CNN − ridge full | +1.06 | +0.53 | +1.09 | +0.03 [−0.58, +0.63] | **holds** |
| H63 | GBM full − CNN | +0.79 | +0.39 | +0.65 | −0.14 [−0.60, +0.33] | **holds** |

* **In `hypotheses.csv`,** the `lo`/`hi` columns of the H61–H63 rows hold
  the new − old interval, not an interval for the new mean.
* **Pooled components.** For CNN − ridge, se_day = 0.16 pp and
  se_seed = 0.09 pp. For GBM − CNN they are 0.11 and 0.09. The seed
  component is about as large as the day component, so leaving it out
  would have narrowed these intervals noticeably.
* **Multiple testing.** Six hypotheses were tested with no correction, as
  stated in the plan. As a check (not pre-registered), a Bonferroni
  correction over six tests widens each pooled interval to
  t(7, 1 − 0.025/6) = 3.64 standard errors. The lower ends would then be
  +1.04, +0.41 and +0.13 pp, all still above zero, so no pooled part
  changes.
* **Against our predictions.** In the plan we expected H58 and H60 to hold,
  H59 to fail on its count, and H61 to hold. H62 and H63 we called about
  even. All of these came out as expected, and H62 and H63 both hold.

## C. Per contract (100 ms)

From `per_contract.csv`: mean [mean ± 1.96 s.e.] over 8 test days, in pp.
**Bold** marks CI > 0.

| contract | GBM full − ridge full | CNN − ridge full | GBM full − CNN |
|---|---|---|---|
| BTCUSDT | **+2.06 [+1.08, +3.05]** | **+1.04 [+0.11, +1.97]** | **+1.02 [+0.39, +1.66]** |
| ETHUSDT | **+2.24 [+1.67, +2.81]** | **+0.99 [+0.40, +1.57]** | **+1.25 [+0.86, +1.64]** |
| BNBUSDT | **+0.69 [+0.08, +1.29]** | +0.40 [−0.35, +1.15] | **+0.28 [+0.01, +0.56]** |
| SOLUSDT | **+1.25 [+0.79, +1.71]** | +1.03 [−0.18, +2.24] | +0.22 [−0.67, +1.12] |
| XRPUSDT | **+2.33 [+1.36, +3.29]** | +1.01 [−0.01, +2.04] | **+1.31 [+0.61, +2.01]** |
| DOGEUSDT | **+1.13 [+0.14, +2.12]** | **+0.80 [+0.23, +1.37]** | +0.33 [−0.28, +0.94] |
| ADAUSDT | **+2.89 [+1.84, +3.93]** | **+2.49 [+1.73, +3.25]** | +0.40 [−0.03, +0.82] |
| LTCUSDT | **+1.89 [+1.21, +2.57]** | **+1.12 [+0.29, +1.96]** | **+0.76 [+0.35, +1.18]** |
| LINKUSDT | **+1.16 [+0.69, +1.63]** | **+0.88 [+0.49, +1.26]** | **+0.28 [+0.07, +0.50]** |
| CI > 0 | 9 of 9 | 6 of 9 | 6 of 9 |

* **Every point estimate is positive,** in all three columns, for all nine
  contracts.
* **H59's three misses are BNB, SOL and XRP.** XRP misses by 0.01 pp. On the
  old days the misses were ADA, BTC and SOL (Phase 13). On the new days
  ADA has the largest CNN gain of any contract (+2.49), and BTC is above
  the line. Only SOL misses on both sets of days. Its CNN − ridge interval
  is the widest in this table.
* **The trees are significantly better than the CNN on 6 of 9 contracts**
  (5 of 9 on the old days with nine seeds).

Counts at the other horizons (`per_contract_counts.csv`), CI > 0 / CI < 0
of 9:

| comparison | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| GBM full − ridge full | 9 / 0 | 8 / 0 | 8 / 0 | 1 / 0 |
| CNN − ridge full | 6 / 0 | 7 / 0 | 7 / 0 | 4 / 0 |
| GBM full − CNN | 6 / 0 | 0 / 1 | 0 / 1 | 0 / 2 |

## D. Pooled comparisons at all horizons (secondary)

From `pooled.csv`, in pp:

| comparison | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| GBM full − ridge full | **+1.74 [+1.28, +2.19]** | **+1.52 [+0.99, +2.05]** | **+1.35 [+0.88, +1.82]** | +0.30 [−0.16, +0.77] |
| CNN − ridge full | **+1.09 [+0.65, +1.52]** | **+1.48 [+0.99, +1.98]** | **+1.33 [+0.73, +1.94]** | **+0.60 [+0.16, +1.05]** |
| GBM full − CNN | **+0.65 [+0.32, +0.99]** | +0.04 [−0.30, +0.37] | +0.02 [−0.29, +0.33] | −0.30 [−0.70, +0.10] |

* **The trees lead the CNN only at 100 ms.** At 500 ms and 1 s the two are
  indistinguishable. At 5 s the CNN is ahead by 0.30 pp, and that interval
  includes zero.
* **At 5 s, only the CNN beats ridge.** The trees do not, pooled.
* **The pattern is the same on the old days** (`old_vs_new_days.csv`).
  * Pooled GBM − CNN there is +0.05, +0.01 and −0.16 pp at 500 ms, 1 s and
    5 s.
  * Pooled GBM − ridge at 5 s is +0.29 pp, with an interval including zero.

## E. Old against new days

From `old_vs_new_days.csv`. The old days are the first of each month,
2023-08-01 … 2024-03-01, with Phase 10's one-core baselines and Phase 13's
nine-seed CNN. They use the same pooled statistic, so the numbers here are
pooled, not Phase 8's per-contract numbers. The new − old interval is
± 1.96 s.e., treating the two sets of days as independent.

| comparison | horizon | old | new | new − old |
|---|---|---|---|---|
| GBM full − ridge full | 100 ms | +1.85 | +1.74 | −0.11 [−0.73, +0.51] |
| | 500 ms | +1.26 | +1.52 | +0.26 [−0.28, +0.80] |
| | 1 s | +1.05 | +1.35 | +0.30 [−0.15, +0.76] |
| | 5 s | +0.29 | +0.30 | +0.01 [−0.47, +0.49] |
| CNN − ridge full | 100 ms | +1.06 | +1.09 | +0.03 [−0.58, +0.63] |
| | 500 ms | +1.21 | +1.48 | +0.27 [−0.31, +0.86] |
| | 1 s | +1.04 | +1.33 | +0.30 [−0.31, +0.91] |
| | 5 s | +0.45 | +0.60 | +0.15 [−0.28, +0.58] |
| GBM full − CNN | 100 ms | +0.79 | +0.65 | −0.14 [−0.60, +0.33] |
| | 500 ms | +0.05 | +0.04 | −0.02 [−0.43, +0.40] |
| | 1 s | +0.01 | +0.02 | +0.01 [−0.38, +0.39] |
| | 5 s | −0.16 | −0.30 | −0.14 [−0.56, +0.29] |

* **We see no sign of shrinkage on fresh data.** Eight of the twelve
  differences are positive and four negative, and none excludes zero. We expected some
  winner's-curse shrinkage, mostly in the CNN comparisons. There is none
  that 8 days can detect.
* **These intervals are wide (±0.4–0.6 pp).** Shrinkage of a third of the
  100 ms effects would still be inside them.

## F. Seed count

From `cnn_minus_ridge_by_seed_count.csv`: pooled CNN − ridge full at 100 ms.
For single seeds only se_day is used, as each is one fixed network per job.

| CNN | pooled mean | interval |
|---|---|---|
| seed 0 | −0.20 | [−0.86, +0.47] |
| seed 1 | −0.45 | [−1.56, +0.66] |
| seed 2 | −0.29 | [−1.72, +1.15] |
| seed 3 | −0.28 | [−0.91, +0.34] |
| seed 4 | −0.35 | [−0.95, +0.24] |
| seed 5 | −0.89 | [−2.02, +0.24] |
| seed 6 | −0.08 | [−0.78, +0.63] |
| seed 7 | +0.19 | [−0.36, +0.75] |
| seed 8 | −0.07 | [−0.74, +0.59] |
| 84 three-seed ensembles | mean +0.75 | min +0.56, max +0.92 |
| nine seeds | +1.09 | [+0.65, +1.52] |

* **A single network does not beat ridge at 100 ms.**
  * 8 of the 9 seeds have a negative pooled mean.
  * The average single seed is −0.27 pp.
  * No seed's interval excludes zero in either direction.
* **Ensembles do beat ridge.** Every one of the 84 three-seed ensembles
  has a positive pooled mean (+0.75 pp on average). Nine seeds give
  +1.09 pp, about 45% more.
* **The same as Phase 13 on the old days.** The CNN's gain over ridge comes
  from averaging networks.
* **Mean R² at 100 ms** (`r2_daily.csv`, over 9 contracts × 8 days):

  | model | mean R² |
  |---|---|
  | single seed (average) | 1.60% (range 0.98% for seed 5 to 2.06% for seed 7) |
  | ridge full | 1.87% |
  | nine-seed CNN | 2.95% |
  | GBM full | 3.60% |

At 500 ms and 1 s, single seeds are mostly slightly above ridge: 8 of 9
and 7 of 9 positive pooled means. Only seed 7 at 500 ms and 1 s has an
interval above zero. At 5 s all nine seeds are below ridge, while the
three-seed ensembles average +0.37 pp.

## G. Leave one test day out (100 ms)

From `leave_one_day_out.csv` (7 days, t(6, 0.975) = 2.447):

| comparison | pooled mean range | lowest lower end |
|---|---|---|
| GBM full − ridge full | +1.65 … +1.82 | +1.16 (2023-10-04 left out) |
| CNN − ridge full | +0.98 … +1.20 | +0.55 (2023-09-04 left out) |
| GBM full − CNN | +0.59 … +0.72 | +0.24 (2023-09-04 left out) |

* **No single day drives any pooled result.** All 24 lower ends are above
  zero.
* **The test is not of the same kind as Phase 13's H56.** Phase 13's count
  dropped to 5 of 9 when one day was left out. The pooled statistic is
  more stable by construction. We noted in the plan that this is also why
  it is more lenient.

## H. Data and compute

* **Data** (`data_summary.csv`). 90 symbol-days, all present and
  SHA-256 verified:
  * 485 million book updates and 114 million trades;
  * 863,892–863,950 grid points per day;
  * median publication delay 4–6 ms;
  * longest book gap 7.6 s (SOLUSDT 2023-08-04).

  811 off-tick BTCUSDT quotes were dropped, on 5 days, as in Phase 4's
  code. No other contract had any.
* **Fit** (`chosen_settings.csv`). 72 jobs, all on one core:
  * 14.2 CPU-hours in total;
  * median 690 s per job (468–1,084 s);
  * peak memory 2.27–2.37 GB;
  * CNN best epoch 2–29 and epochs run 5–30 (648 seed-jobs).
* **Wall clock.** The data stage ran until 08:07 UTC (2026-12-19), with 3
  in parallel. The fit stage ran from 08:07 to 11:44 UTC (3.6 h), with 4
  in parallel. There were no restarts.
* **Disk.** The grids take 4.1 GB. The sufficient statistics replace the
  predictions (6.2 GB in Phase 13) and take a few MB.
* **Deviations from the plan.**
  * The grids took 4.1 GB, not ≈ 2.5 GB.
  * The fit took 14.2 CPU-hours, not ≈ 13.
  * Nothing else deviated.

## Interpretation

* **What Phase 14 establishes.** On days that no model, setting or
  statistic in the lab had touched, the frozen Phase 8 job gives the same
  ranking at 100 ms, with effects of the same size:
  * GBM full > nine-seed CNN > ridge full;
  * gains of about +1.7, +1.1 and +0.7 pp of R².

  The worry behind this phase was that Phases 10–13 had turned the Phase 8
  test days into a validation set. That worry does not change any
  conclusion about these three comparisons.
* **What it does not establish.**
  * **Persistence.** The days are interleaved with the old ones within the
    same ten months, so this is not evidence that the effects persist.
  * **The best configuration.** The job is Phase 8's, with two training
    days a month apart. Phases 9–11 showed that consecutive, more recent
    training days help, and the CNN more than the trees. That
    configuration has not been tested on fresh days.
  * **Trading.** R² gains of 1–2 pp on 100 ms mid-price changes are a
    statement about forecasting, not about profit. Nothing in this phase
    accounts for costs or execution.
* **On the count rule.** H59 is "not supported", and it stays that way. The
  evidence of Phases 13 and 14 together is consistent with a positive
  average CNN gain on every contract. With 8 days, the gain is not
  resolved on roughly a third of the contracts, and which third changes
  with the days. Whether the CNN beats ridge on "≥ 7 of 9" contracts is
  therefore mostly a question about power, not about the CNN. We do not
  propose testing it again.
* **On the CNN itself.** The CNN's advantage over ridge is an ensemble
  effect: no single network beats ridge at 100 ms. A comparison of "a CNN"
  with ridge or trees should state the ensemble size.
* **These days are now used.** Any later phase that computes on the 4th of
  a month must treat those days like the other used panels.

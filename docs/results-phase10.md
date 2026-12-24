# Phase 10 results

Produced by `python scripts/run_phase10.py` (stages `check`, `fit`, `report`,
`repro`) and `python scripts/run_phase8.py --one-core` (Part B). Plan and
pre-registered hypotheses: [phase10-plan.md](phase10-plan.md), committed before
any Phase 10 out-of-sample statistic was computed. All tables are in
[`reports/phase10/`](../reports/phase10/). Rows and files marked *exploratory*
were **not** pre-registered.

> **Scope.**
>
> * **Part A: is older training data worse data?** Same panel, models and
>   settings as Phase 9: four Binance USD-M perpetuals, test days
>   2023-11-23 … 2023-11-30, ridge, gradient-boosted trees (GBM) and the
>   Phase 8 CNN. The models are trained on a **fixed amount of data, four
>   consecutive days, ending g = 0, 4, 8 or 12 days before the day before the
>   test day**. Validation (the last 20% of the day before the test day) and
>   test rows are the same for every g. g = 0 is Phase 9's n = 4 job.
> * **Part B: Phase 8 refitted with every process on one core** and compared
>   with the published Phase 8 run, in which XLA used 4 threads.
>
> Nothing is traded. Uncertainty is mean ± 1.96 s.e. across the 8 test days of
> a symbol, with comparisons paired within the test day. R² is out of sample
> against a zero forecast, on non-overlapping test samples. Differences are in
> **percentage points (pp) of R²**. "CI < 0" means the upper end of that
> interval is below zero.

## A. Checks

* **Code path (passed, before the plan).** With the validation day equal to
  the last training day, the aged-block code path reproduces Phase 9's
  BTCUSDT 2023-11-23 n = 4 job bit for bit (18 of 18 items,
  `path_check.csv`). After the changes, Phase 8's own refit check in its
  original setting is still bit-identical (46 of 46).
* **One core per fit.** All 96 new jobs ran on one CPU core with one XLA
  thread (`cpu_cores`, `xla_threads` in `chosen_settings.csv`; the report
  checks them). The 32 jobs with g = 0 are Phase 9's, which ran the same way.
* **Refit checks.** See Section F.

## B. Age of the training data at 100 ms (H46–H48)

Mean out-of-sample R² (%) over the 8 test days (`r2_by_age.csv`;
[fig1](../reports/phase10/fig1_r2_by_age_100ms.png)). Block age g: the newest
training day is g + 1 days before the test day, the oldest g + 4.

| symbol | model | g = 0 | g = 4 | g = 8 | g = 12 |
|---|---|---|---|---|---|
| BTCUSDT | ridge full | 4.43 | 5.06 | 4.22 | 4.11 |
| | ridge window | 3.54 | 3.78 | 3.91 | 3.50 |
| | GBM full | 5.78 | 5.91 | 5.46 | 5.54 |
| | CNN | 5.26 | 5.30 | 4.46 | 4.14 |
| SOLUSDT | ridge full | 2.92 | 2.86 | 2.80 | 2.87 |
| | ridge window | 3.15 | 2.95 | 2.76 | 2.74 |
| | GBM full | 3.83 | 3.72 | 3.60 | 3.54 |
| | CNN | 3.52 | 3.31 | 2.66 | 2.48 |
| LTCUSDT | ridge full | 1.27 | 1.18 | 1.45 | 1.32 |
| | ridge window | 1.87 | 1.78 | 1.65 | 1.43 |
| | GBM full | 3.06 | 2.81 | 2.66 | 2.33 |
| | CNN | 2.95 | 2.67 | 2.15 | 1.54 |
| ADAUSDT | ridge full | 2.07 | 1.91 | 2.08 | 1.97 |
| | ridge window | 3.24 | 3.03 | 2.84 | 2.63 |
| | GBM full | 5.52 | 5.20 | 4.64 | 4.31 |
| | CNN | 5.29 | 4.69 | 4.45 | 4.04 |

Paired differences, g = 12 − g = 0, pp of R² (`paired.csv`); ✓ CI > 0,
✗ CI < 0:

| symbol | ridge full | ridge window | GBM full | CNN | [CNN − GBM full], g=12 minus g=0 |
|---|---|---|---|---|---|
| BTCUSDT | −0.32 [−1.49, +0.86] | −0.03 [−0.93, +0.87] | −0.24 [−0.54, +0.06] | −1.11 [−2.01, −0.22] ✗ | −0.87 [−1.62, −0.13] ✗ |
| SOLUSDT | −0.05 [−0.14, +0.03] | −0.40 [−0.52, −0.29] ✗ | −0.29 [−0.43, −0.16] ✗ | −1.04 [−1.55, −0.53] ✗ | −0.75 [−1.27, −0.23] ✗ |
| LTCUSDT | +0.06 [−0.28, +0.39] | −0.45 [−0.70, −0.19] ✗ | −0.74 [−0.89, −0.59] ✗ | −1.41 [−1.87, −0.95] ✗ | −0.67 [−1.11, −0.24] ✗ |
| ADAUSDT | −0.10 [−0.24, +0.05] | −0.61 [−0.83, −0.39] ✗ | −1.21 [−1.69, −0.74] ✗ | −1.24 [−1.79, −0.70] ✗ | −0.03 [−0.43, +0.37] |

**H46 — supported (3 of 4).** Trees trained on days 13–16 before the test day
are worse than trees trained on days 1–4 on SOL, LTC and ADA, by 0.3–1.2 pp
(8–24% of their R²). On BTC the point estimate is −0.24 pp (−4%) and the
interval includes zero.

**H47 — supported (4 of 4).** The CNN loses 1.0–1.4 pp on every contract, 21–48%
of its R². This is the largest loss of any model. The CNN loses more than the
trees on BTC, SOL and LTC (last column).

**H48 — supported (0 of 4).** ridge full on the 8
hand-built features does not depend on the age of its data. The four
differences are −0.32 to +0.06 pp, and no interval excludes zero.

The loss with age is consistent from day to day. With g = 12 instead of 0, the
CNN is worse on 30 of 32 symbol-days and the trees on 29 of 32 (ridge full: 22
of 32). Each test day has its own g = 12 block. Together they cover
2023-11-07 … 11-17, so no single old day drives the result.

## C. Where the loss happens, and other horizons (secondary)

Number of contracts with CI > 0 / CI < 0 (`paired.csv`;
[fig2](../reports/phase10/fig2_r2_by_age_5s.png)):

| comparison | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| GBM full, g=4 − g=0 | 0 / 3 | 0 / 3 | 0 / 3 | 0 / 2 |
| GBM full, g=8 − g=0 | 0 / 3 | 0 / 3 | 0 / 4 | 0 / 1 |
| GBM full, g=12 − g=0 | 0 / 3 | 0 / 3 | 0 / 4 | 0 / 2 |
| GBM full, g=12 − g=4 | 0 / 4 | 0 / 3 | 0 / 3 | 0 / 2 |
| CNN, g=4 − g=0 | 0 / 2 | 0 / 3 | 0 / 3 | 0 / 2 |
| CNN, g=8 − g=0 | 0 / 3 | 0 / 4 | 0 / 4 | 0 / 3 |
| CNN, g=12 − g=0 | 0 / 4 | 0 / 4 | 0 / 3 | 0 / 3 |
| CNN, g=12 − g=4 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 2 |
| ridge full, g=4 − g=0 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 0 |
| ridge full, g=8 − g=0 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| ridge full, g=12 − g=0 | 0 / 0 | 0 / 2 | 0 / 3 | 0 / 0 |
| ridge window, g=12 − g=0 | 0 / 3 | 0 / 2 | 0 / 2 | 0 / 2 |
| [CNN − GBM full], g=12 minus g=0 | 0 / 3 | 0 / 2 | 0 / 3 | 0 / 1 |
| CNN − GBM full, g=0 | 0 / 2 | 3 / 0 | 1 / 0 | 3 / 0 |
| CNN − GBM full, g=12 | 0 / 3 | 1 / 1 | 1 / 1 | 1 / 0 |
| GBM full − ridge full, g=0 | 3 / 0 | 4 / 0 | 4 / 0 | 2 / 0 |
| GBM full − ridge full, g=12 | 4 / 0 | 3 / 0 | 3 / 0 | 2 / 1 |

* **The loss grows with age.** Four days older already costs the trees on 3
  of 4 contracts, and the CNN on 2 of 4, at 100 ms. From g = 4 to g = 12 both
  lose again on 4 of 4. No comparison of an older block with a newer one is
  significantly positive for any model at any horizon.
* **It is not only a 100 ms effect.** At g = 12 the non-linear models lose at
  every horizon, on 2–4 contracts. In Phase 9, more days mattered mainly at
  100 ms.
* **The window ridge loses too** (3 of 4 at 100 ms). ridge full loses at 500 ms
  and 1 s on 2–3 contracts, by at most 0.8 pp (BTC, 500 ms; otherwise ≤ 0.2 pp).
  Of all the models, the linear model on summary features is the least
  sensitive to age.
* **The ranking of the models changes with age.** On fresh data at 500 ms and
  5 s, the CNN beats the trees on 3 of 4 contracts (g = 0). On data 13–16 days
  old it does so on 1, and at 100 ms it is worse than the trees on 3 instead
  of 2. At 100 ms to 1 s the trees beat ridge on 3–4 contracts at every age.

## D. Chosen settings (secondary)

* **Trees fitted on older data stop much earlier.** The median number of
  boosting iterations chosen at 100 ms is 123 at g = 0, and 45.5, 28.5 and 24.5
  at g = 4, 8 and 12. Validation is always on the day before the test day, and it
  stops adding trees that model the older days. The 300 cap was reached once
  (BTCUSDT 2023-11-26, g = 4, 100 ms).
* **Network epochs.** The median best epoch falls slightly with age, from
  7–8.5 at g = 0 to 6 at g = 12, by seed. The 30-epoch cap was never reached.

## E. CNN seeds (secondary)

* **Single seeds fail more often on old data.** A single seed has negative
  test R² at 100 ms on 2.1% of symbol-days at g = 0, and on 7.3%, 17.7% and
  20.8% at g = 4, 8 and 12. The mean range across seeds at 100 ms grows with
  age on 3 of 4 contracts. The three-seed average's gain over the average
  single seed grows with age on all 4 (`seeds.csv`).
* SOL's seed 1 gives a near-zero forecast (test R² within 0.2 pp of zero at
  all four horizons) on 6 jobs, at every age. One of them, at g = 0, is the
  Phase 9 job already reported there.

## F. Part B: Phase 8 on one core (B1, H49)

All 72 Phase 8 symbol-days were refitted with every process pinned to one
core, so XLA ran one thread. Code, data, settings and seeds were unchanged. The
quoting stage and the Phase 8 report were then rerun on the new forecasts
(`reports/phase10/phase8_one_core/`). The published run, in which XLA used 4
threads, is untouched. Every one-core job recorded one core and one XLA thread
(the report checks it). The Phase 4 reproduction check passed again (288 of
288, largest difference 0).

**B1 — holds.** Prediction digests, compared symbol-day by symbol-day
(`phase8_digests.csv`; 72 symbol-days × 4 horizons, seeds included for the
networks):

| model | identical |
|---|---|
| ridge full | 288 of 288 |
| ridge window | 288 of 288 |
| GBM full | 288 of 288 |
| MLP | 288 of 288 |
| CNN | 0 of 288 |

The chosen settings are identical on 19 of 72 symbol-days. On the other 53,
only the CNN's best and last epochs differ (by seed: 22, 28 and 30
symbol-days). Every ridge penalty, every number of boosting iterations and
every MLP epoch is the same. The thresholds of the quote filter differ only
for the CNN. Every R² and every quoting result that does not use the CNN is
identical.

**The CNN changes a little on most days and a lot on a few.** For the
three-seed average, the change in daily R² has a median of 0.07 pp at 100 ms
(0.06–0.07 pp at the other horizons) and a maximum of 2.5 pp (LTCUSDT
2023-08-01, 5 s). For single seeds the median change at 100 ms is 0.09 pp,
against a median range across the three seeds on a symbol-day of 0.68 pp
(published) and 0.64 pp (one core). The five largest single-seed changes
(4.2–9.3 pp) are all on a seed whose R² was below 0.4% in one of the two runs;
the largest is LTCUSDT 2023-08-01, 5 s, seed 1: −3.3% → −12.6%. A single seed
has negative R² at 100 ms on 11.1% of symbol-days in the published run and on
12.5% on one core. Mean CNN R² per contract (%), 8 test days
(`reports/phase8/r2_summary.csv`, `reports/phase10/phase8_one_core/r2_summary.csv`):

| symbol | 100 ms, 4 threads | 100 ms, one core | 5 s, 4 threads | 5 s, one core |
|---|---|---|---|---|
| BTCUSDT | 4.51 | 4.41 | 3.36 | 3.70 |
| ETHUSDT | 4.01 | 4.00 | 2.37 | 2.29 |
| SOLUSDT | 2.10 | 2.08 | 0.73 | 0.57 |
| BNBUSDT | 2.21 | 2.22 | 2.75 | 2.77 |
| LINKUSDT | 2.83 | 2.77 | 1.78 | 1.80 |
| LTCUSDT | 2.12 | 2.13 | 3.19 | 2.99 |
| DOGEUSDT | 2.00 | 2.01 | 2.44 | 2.54 |
| XRPUSDT | 2.36 | 2.34 | 3.79 | 3.97 |
| ADAUSDT | 3.18 | 3.02 | 4.56 | 4.74 |

Per contract the mean moves by at most 0.16 pp at 100 ms and 0.34 pp at 5 s.

**Phase 8 verdicts** (`phase8_verdicts.csv`; counts of contracts meeting each
criterion):

| hypothesis | criterion | 4 threads (published) | one core | same verdict |
|---|---|---|---|---|
| H35 | GBM full − ridge full, 100 ms: CI > 0 on ≥ 7 of 9 | 9, supported | 9, supported | yes |
| **H36** | **CNN − ridge full, 100 ms: CI > 0 on ≥ 7 of 9** | **7, supported** | **6, not supported** | **no** |
| H37 | CNN − GBM full, 100 ms: CI > 0 on at most 2 of 9 | 0, supported | 0, supported | yes |
| H38 | ridge window − ridge full, 100 ms: CI > 0 on ≥ 7 of 9 | 0, not supported | 0, not supported | yes |
| H39 | GBM full: gain over ridge smaller at 5 s than at 100 ms, ≥ 7 of 9 | 9, supported | 9, supported | yes |
| H39 | CNN: the same | 9, supported | 8, supported | yes |
| H40 | S1 with the CNN − S0, PnL per fill, pessimistic: CI > 0 on at most 2 of 9 | 0, supported | 0, supported | yes |
| H40 | the same, proportional | 0, supported | 0, supported | yes |

**H49 — not supported.** One of the four CNN verdicts changes.

* **H36 is fragile.** It held with 7 of 9 contracts against a threshold of 7.
  On one core ADAUSDT drops out: CNN − ridge full is +1.58 [+0.10, +3.06] pp
  with 4 threads and +1.42 [−0.09, +2.93] pp on one core. The other eight
  contracts change by 0.01–0.11 pp, and BTC and SOL stay non-significant.
  (Phase 13: with nine seeds the count is still 6 of 9, and only 2 of 84
  three-seed ensembles reach 7; see [results-phase13.md](results-phase13.md).)
* **H39 (CNN) holds with 8 of 9 instead of 9.** On one core the CNN's gain
  over ridge on BTCUSDT is larger at 5 s (+0.69 pp) than at 100 ms (+0.38 pp).
  Neither is significant.
* **H37 and H40 are unchanged,** and so are their counts: the CNN is
  significantly worse than the trees on the same 7 contracts at 100 ms, and S1
  with the CNN forecast is better than S0 on no contract under either queue
  model.

Other counts that change (secondary; contracts with CI > 0 / CI < 0, 4 threads
→ one core):

| comparison | 100 ms | 500 ms | 1 s | 5 s |
|---|---|---|---|---|
| CNN − ridge full | 7 / 0 → 6 / 0 | 5 / 0 → 5 / 0 | 5 / 0 → 5 / 0 | 0 / 0 → 2 / 0 |
| CNN − GBM full | 0 / 7 → 0 / 7 | 0 / 2 → 0 / 1 | 0 / 1 → 0 / 0 | 0 / 0 → 0 / 0 |
| CNN − ridge window | 5 / 0 → 6 / 0 | 4 / 0 → 3 / 0 | 2 / 0 → 3 / 0 | 2 / 0 → 1 / 0 |
| CNN − MLP | 5 / 0 → 5 / 0 | 6 / 0 → 5 / 0 | 5 / 0 → 6 / 0 | 6 / 0 → 5 / 0 |

Comparisons without the CNN are identical. In the quoting results
(`phase8_econ_summary_both.csv`), S1 with the CNN forecast is significantly
worse than S0 on 3 of 9 contracts under the pessimistic queue model (published:
6) and on 4 of 9 under the proportional one (published: 4). S1-keep with the
CNN (exploratory in Phase 8) is better than S0 under the proportional model on
3 of 9 (published: 1). The PnL per fill of any CNN comparison moves by at most
0.06 bps, and fill counts by at most 1.7%.

## G. Reproducibility and compute

* **Part A refit check (passed).** BTCUSDT 2023-11-23 (g = 12) and ADAUSDT
  2023-11-30 (g = 4) were refitted from scratch after the main run. They ran on
  one core shared with a Part B job. All 36 items are identical
  (`reproducibility.csv`): every prediction digest (each model, horizon and
  seed), every R² and every chosen setting.
* **Part B refit check (passed).** Phase 8's own refit check, BTCUSDT
  2023-08-01 and DOGEUSDT 2024-03-01, was rerun on one core after the main
  run, alone on its core. All 46 items are identical to the one-core cache
  (`phase8_one_core/reproducibility.csv`): every prediction digest, every R²,
  the thresholds and settings, and the withdrawal flags. On one core the CNN
  is as reproducible as the other models.
* Re-running the Phase 10 report reproduces every output file byte for byte,
  figures included. This was checked twice after Part B: the Part A files
  against the committed ones, and all 15 files against the previous run.
* **Compute.**
  * Part A: the 96 new jobs took 9.6 CPU-hours, against about 11 estimated.
    Four ran at a time, one per core, from 06:07 to 08:40 UTC on 2026-12-15.
    Median time per job was 369, 371 and 334 s for g = 4, 8 and 12, and peak
    memory was at most 2.5 GB.
  * Part B: the 72 one-core fits ran four at a time from 08:40 to 10:19 UTC
    (at most 6.6 CPU-hours, against about 8 estimated). The quoting stage, in
    one process, took 29 min, and the Phase 8 report 4 min.

## H. Deviations from the plan

None. The plan's compute estimate for the quoting stage (about 1 h) was too
high; this changes nothing in the analysis.

## Interpretation and caveats

* **Older training data are worse data for the non-linear models.** With the
  amount of data fixed at four days, a block that ends 13 days before the test
  day gives the trees 8–24% less R² than the most recent block on 3 of 4
  contracts, and the CNN 21–48% less on all 4. The loss grows with age (g = 12
  is worse than g = 4 on 4 of 4 for both). A linear model on 8 summary
  features does not care (0 of 4). What the linear model learns, such as the
  sign and size of the imbalance effect, is stable across these two weeks.
  What the flexible models learn on top of it is not.
* **This qualifies Phase 9.** In Phase 9, 16 days of history beat 2 for the
  trees and the CNN. Part A shows that the oldest of those 16 days are worth
  less, per day, than the newest. More data helps despite their age, not
  because old data are as good as new. Weighting the training days by recency
  was not tried.

  *Follow-up (Phase 11):* with each of the 16 days weighted by a half-life of
  4 days, the trees beat equal weights on 3 of 4 contracts at 100 ms and the
  CNN on 3 of 4 (fragile); both also beat the 8 most recent days alone. See
  [results-phase11.md](results-phase11.md).
* **The CNN's advantage is the most perishable.** On fresh data it beats the
  trees at 500 ms and at 5 s on 3 of 4 contracts. On data 13–16 days old it does
  so on 1. Its single seeds also fail more often on old data.
* **Network results in this lab carry training noise that the confidence
  intervals do not show.** The intervals measure day-to-day variation of one
  fitted model. Running the same CNN with a different thread count changes
  floating-point rounding, which changes the training path. Usually the
  result moves little (a median of 0.07 pp per day, about a tenth of the
  spread between seeds), but on days where a seed is unstable it moves by
  several pp. Three seeds averaged reduce this noise but do not remove it. A count-based verdict with a contract near its
  bound (H36: 7 of 9 against a threshold of 7, ADA's lower bound +0.10 pp) can
  flip. The tree, ridge and MLP results were bit-identical and are not
  affected.
* **Neither Phase 8 run is the right one.** Both are valid draws, as the plan
  says. The published run stays. H36 is now reported as fragile: "the CNN
  beats ridge on 6–7 of 9 contracts". The conclusion that the CNN does not
  beat the trees (H37) holds in both runs.
* **Caveats on Part A**, as listed in the plan:
  * one regime: all days are in November 2023, and "two weeks old" means the
    first half of the same month;
  * validation is always on day k−1, which is newer than the training block
    for g > 0; this may favour older blocks, if anything;
  * blocks of different ages mix weekdays and weekends differently, and the
    design does not control for calendar effects;
  * consecutive test days are serially correlated, so the intervals may be
    too narrow;
  * four symbols make "≥ 3 of 4" a weak cross-sectional test;
  * settings were fixed, as in Phase 9.
* **Caveats on Part B.** Two draws (4 threads and one core) show that the CNN
  verdicts can move. They do not show how often. More draws, for example
  more seeds, would be needed to give each verdict a probability.

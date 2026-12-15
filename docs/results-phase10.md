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

## F. Reproducibility and compute

* **Part A refit check (passed).** BTCUSDT 2023-11-23 (g = 12) and ADAUSDT
  2023-11-30 (g = 4) were refitted from scratch after the main run. They ran on
  one core shared with a Part B job. All 36 items are identical
  (`reproducibility.csv`): every prediction digest (each model, horizon and
  seed), every R² and every chosen setting.

* **Compute.** The 96 new jobs took 9.6 CPU-hours, against about 11 estimated.
  Four ran at a time, one per core, from 06:07 to 08:40 UTC on 2026-12-15.
  Median time per job was 369, 371 and 334 s for g = 4, 8 and 12, and peak
  memory was at most 2.5 GB.

**Part B (Phase 8 on one core): running; results to follow.**

## G. Deviations from the plan

None so far for Part A. Part B: to follow.

## Interpretation and caveats

To follow with Part B.

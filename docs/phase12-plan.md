# Phase 12 plan

Written before any Phase 12 out-of-sample statistic was computed (2026-12-16).
Hypotheses are pre-registered here. They are reported in
[results-phase12.md](results-phase12.md) whether supported or not.

Before this plan was written:

* **Phases 8–11 results.** All were known, including the CNN's single-seed
  results for seeds 0, 1 and 2 in Phase 11 (H = 4 against equal weights at
  100 ms: CI > 0 on 3, 2 and 1 of 4 contracts, `robustness_exploratory.csv`).
* **Code-path check.** One job (BTCUSDT 2023-11-23, H = 4) was refitted with
  seeds 0, 1 and 2 only, through the new networks-only code path, and compared
  with Phase 11's cached job (see Reproducibility). No seed other than 0, 1
  and 2 had been fitted on real data.

## Why this scope

Two count-based verdicts on the CNN have turned out fragile:

* H36 (Phase 8, the CNN beats ridge on ≥ 7 of 9 contracts) dropped to 6 of 9
  when only the floating-point summation order changed (Phase 10).
* H51 (Phase 11, recency weights help the CNN on ≥ 3 of 4 contracts) held,
  but leaving out any test day other than the first gives 1 or 2 of 4, and
  the three seeds on their own give 3, 2 and 1 of 4.

The confidence intervals in this lab measure day-to-day variation of one
fitted ensemble. They do not include the variation from the networks' random
initialisation and row order. **How much of the CNN's verdict is the seed
draw?** This phase refits Phase 11's CNN with nine seeds and asks whether
H51 replicates on new, independent seeds, and whether it holds with nine.

The other candidates are lower priority or blocked:

* tuning the trees for the weights (implementation item 104);
* multi-level depth, which needs the Tardis.dev free files (the anonymous
  quota for this network is expected back around 2026-12-25).

This is forecasting on public data only. Nothing is traded, and there is no
profit claim.

## Data and protocol

Phase 11's CNN jobs are refitted, with no new download and no other change:

* symbols BTCUSDT, SOLUSDT, LTCUSDT and ADAUSDT; test days 2023-11-23 …
  2023-11-30;
* training on the 16 days before the test day, either with day weights of
  half-life H = 4 days or with equal weights (both through Phase 11's
  weighted code path), the same training, validation and test rows;
* the CNN with the Phase 8 settings (at most 30 epochs, patience 3, stopping
  epoch chosen on validation);
* **seeds 0, 1, …, 8** instead of 0, 1 and 2. A seed sets the initial
  weights and the order of the training rows. Seeds 0, 1 and 2 must
  reproduce the published networks bit for bit; a seed's network does not
  depend on which other seeds are fitted (tested).

Each job fits only the CNN (no ridge, no trees: the networks-only path gives
the same networks, tested) and stores every seed's test predictions on the
non-overlapping test samples. Ensembles are formed afterwards, as the mean of
their seeds' predictions, as in Phases 8–11:

* **seeds 0-2:** the published ensemble (Phase 11's numbers, reproduced);
* **seeds 3-5** and **seeds 6-8:** two new, independent three-seed ensembles,
  the same size as the published one;
* **seeds 0-8:** the nine-seed ensemble;
* all 84 three-seed ensembles from the nine seeds (descriptive).

Evaluation, as in Phase 11: out-of-sample R² against a zero forecast; per
symbol, CNN with H = 4 minus CNN with equal weights, paired within the test
day, mean ± 1.96 s.e. across the 8 test days.

### Hypotheses (pre-registered; 100 ms, CNN with H = 4 minus equal weights)

* **H53 (H51 replicates on new seeds).** On **each** of the two new
  ensembles, seeds 3-5 and seeds 6-8, the difference has CI > 0 on ≥ 3 of 4
  contracts. Supported only if both do.
* **H54 (and holds with nine seeds, robustly).** For the nine-seed ensemble,
  the difference has CI > 0 on ≥ 3 of 4 contracts, **and** still on ≥ 3 of 4
  with any one of the 8 test days left out (8 recomputations, 7 days each).
  Supported only if all 9 counts are ≥ 3.

What we expect, and why: the published ensemble passed H51 narrowly, and its
seeds on their own gave 3, 2 and 1 of 4. Its point estimates were positive on
4 of 4. So we expect the effect itself (a positive mean difference) to
persist, and a count of 3 of 4 to be a coin flip for a new three-seed
ensemble. If seed noise is a large part of the CNN's daily R², nine seeds
should narrow the intervals and make H54 more likely than H53. Both may fail.

The leave-one-day-out rule in H54 is the robustness rule proposed in
implementation item 106. It is pre-registered here for the first time.

Secondary, descriptive (no hypothesis):

* 500 ms, 1 s and 5 s;
* the distribution, over the 84 three-seed ensembles, of the number of
  contracts with CI > 0, at each horizon. The share of ensembles with ≥ 3 of
  4 is the chance that a random three-seed draw supports H51;
* the spread across seeds: the standard deviation of a day's R² across
  single seeds and across three-seed ensembles, against the effect;
* how much nine seeds add to three: the R² of the nine-seed ensemble against
  the three-seed ensembles;
* fit time and memory.

## Reproducibility

* Every fit process is pinned to one core before JAX loads, so XLA runs one
  thread. Each job records its core and XLA thread counts. The report refuses
  to run unless every job ran on one core and one XLA thread.
* **Unchanged default path.** The changes to `fit_models` only add options
  (seed list, networks only, stored predictions). With the defaults it skips
  nothing and computes what it did before; the full test suite passes.
* **Code path (checked before this plan was committed).** BTCUSDT 2023-11-23,
  H = 4, seeds 0, 1 and 2, networks only, against Phase 11's cached job
  (`reports/phase12/path_check.csv`): prediction digests, R² and epochs of
  each seed, and the ensemble's R² recomputed from the stored predictions.
  The result is given below.
* **Every job (report).** For all 64 jobs, seeds 0, 1 and 2 are compared with
  the published jobs (Phase 11's H = 4 jobs, Phase 9's n = 16 jobs for equal
  weights, which Phase 11 showed are bit-identical to the weighted code path
  with equal weights): prediction digests, R², epochs, and the ensemble R²
  from the stored predictions. The report refuses to run unless all are
  identical.
* **Refit check.** One job (ADAUSDT 2023-11-27, equal weights) is refitted
  from scratch after the main run and compared bit for bit, stored
  predictions included.
* Library versions are recorded in `run_metadata.json`.

Result of the check before this plan: 13 of 13 items identical. For each of
seeds 0, 1 and 2, the prediction digest, the R² at all four horizons, the
best epoch and the number of epochs run equal Phase 11's; the ensemble's
100 ms R² recomputed from the stored predictions equals the published one
exactly. The job took 1,141 s on one core and 3.69 GB at peak.

## Compute budget

Measured in the check: 1,141 s for three seeds, almost all of it the
networks.

| part | jobs | estimate |
|---|---|---|
| CNN, 9 seeds, H = 4 and equal weights | 64 | ≈ 3,300 s each, ≈ 60 CPU-hours |
| refit check | 1 | ≈ 1 hour |

With a memory budget of 13.5 GB, three jobs run at a time (3.7–3.9 GB each),
so the fit stage takes about 20 hours. The stored predictions take about
5 GB in the git-ignored `data/processed/phase12/`.

All jobs are run, and none is dropped for its result. Each job is cached when
it finishes, so an interrupted run resumes.

## Caveats known in advance

* **Seeds are one source of training noise, not all of it.** The summation
  order (Phase 10) and the library versions are held fixed here.
* **Nine seeds give two independent replications of the published ensemble's
  size, not a distribution.** The 84 three-seed ensembles overlap and are not
  independent draws.
* **The test days and contracts are those of Phase 11.** This phase measures
  how much the CNN verdict depends on the seeds, on the same data. It does
  not test the recency effect on new data.
* **Consecutive test days are serially correlated,** and four symbols make
  "≥ 3 of 4" a weak cross-sectional test.

## Work items and GitHub issue candidates (Phase 12)

| # | Work item | Labels |
|---|---|---|
| P12-1 | `fit_models`: seed list, networks-only path, stored test predictions; tests (same networks as the full path, seeds independent of each other, stored predictions reproduce the R² rows) | `models` |
| P12-2 | Runner (nine seeds, H = 4 and equal weights, one core per job), code-path check, check of seeds 0-2 against the published jobs | `models`, `eval` |
| P12-3 | Ensembles, paired comparisons, leave-one-day-out, three-seed distribution, hypotheses, figure, refit check | `eval` |
| P12-4 | Results write-up | `docs` |

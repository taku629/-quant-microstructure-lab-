# Phase 13 plan

Written before any Phase 13 out-of-sample statistic was computed (2026-12-18).
Hypotheses are pre-registered here. They are reported in
[results-phase13.md](results-phase13.md) whether supported or not.

Before this plan was written:

* **Phases 8–12 results.** All were known. In particular:
  * Phase 8, with three CNN seeds: H36 (CNN − ridge full, CI > 0 on ≥ 7 of 9
    contracts at 100 ms) held with 7 of 9 when XLA ran 4 threads and failed
    with 6 of 9 on one core (Phase 10; ADAUSDT +1.42 [−0.09, +2.93] pp). H37
    (CNN − GBM full, CI > 0 on at most 2 of 9) held with 0 of 9 in both runs;
    the CNN was significantly worse than the trees on 7 of 9.
  * Phase 12: on another panel, nine seeds raised the CNN's R² by about
    0.2 pp over three seeds at 100 ms, and a single three-seed ensemble could
    be far from typical in its verdicts.
* **Code-path check.** One job (BTCUSDT 2023-08-01) was refitted with seeds
  0, 1 and 2 only, through the networks-only code path, and compared with
  Phase 10's one-core cache (see Reproducibility). No seed other than 0, 1
  and 2 had been fitted on the Phase 8 panel.

## Why this scope

Phase 12 showed that one three-seed ensemble can give a verdict far from
the typical one for its size, and recommended re-judging the CNN's earlier
verdicts with more seeds (implementation item 112). The CNN's verdicts in
Phase 8 are the oldest and were judged with three seeds:

* H36, the CNN against ridge, is the verdict that flipped when only the
  summation order changed. It is the one most likely to depend on the seeds.
* H37, the CNN against the trees, held clearly. Nine seeds test whether the
  gap to the trees is partly the seed draw.

The Phase 11 comparison of the CNN with the trees on the Phase 9 panel
(H = 4 and equal weights) needs no new fit: Phase 12 stored nine seeds'
predictions for it. It is added as a secondary item.

The other open items are lower priority or blocked:

* tuning the trees for recency weights (item 104);
* a seed-aware confidence interval (item 113);
* multi-level depth, which needs the Tardis.dev free files (the anonymous
  quota for this network is expected back around 2026-12-25).

This is forecasting on public data only. Nothing is traded, and there is no
profit claim.

## Data and protocol

### Part A: Phase 8's CNN with nine seeds

Phase 8's jobs are refitted with no new download and no other change:

* nine Binance USD-M perpetuals (BTC, ETH, BNB, SOL, XRP, DOGE, ADA, LTC,
  LINK); 8 walk-forward test days, the first of each month from 2023-08-01
  to 2024-03-01;
* training on the panel's two previous days (the first day of each of the
  two previous months), validation on the last 20% of the later one, the
  same training, validation and test rows as Phase 8;
* the CNN with the Phase 8 settings (at most 30 epochs, patience 3, stopping
  epoch chosen on validation);
* **seeds 0, 1, …, 8** instead of 0, 1 and 2;
* every fit process on one core, so XLA runs one thread.

**The reference is Phase 10's one-core rerun of Phase 8**
(`data/processed/phase8_one_core/`), not the published 4-thread run: only
on one core are the networks reproducible bit for bit, and Phase 13 runs on
one core. Seeds 0, 1 and 2 must reproduce that run's networks bit for bit.
ridge full and GBM full are taken from the same cache; their predictions are
bit-identical to the published Phase 8 run (Phase 10).

Each job fits only the CNN and stores every seed's test predictions on the
non-overlapping test samples. Ensembles are formed afterwards as the mean of
their seeds' predictions:

* **seeds 0-2:** the one-core run's ensemble (reproduced);
* **seeds 3-5** and **seeds 6-8:** two new, independent three-seed ensembles;
* **seeds 0-8:** the nine-seed ensemble;
* all 84 three-seed ensembles from the nine seeds (descriptive).

Evaluation, as in Phase 8: out-of-sample R² against a zero forecast; per
symbol, CNN minus ridge full and CNN minus GBM full, paired within the test
day, mean ± 1.96 s.e. across the 8 test days.

### Part B: Phase 11's CNN against the trees, with nine seeds (no new fit)

From the Phase 12 predictions (seeds 0-8 of Phase 11's CNN jobs, H = 4 and
equal weights) and Phase 11's GBM full jobs: CNN minus GBM full per symbol,
weighting and horizon, for the named ensembles and single seeds. Descriptive
only.

### Hypotheses (pre-registered; 100 ms, nine-seed CNN, Part A)

* **H55 (H36 with nine seeds).** CNN (seeds 0-8) − ridge full has CI > 0 on
  ≥ 7 of 9 contracts.
* **H56 (and robustly).** The same count is still ≥ 7 of 9 with any one of
  the 8 test days left out (8 recomputations, 7 days each). Supported only
  if all 8 counts are ≥ 7. This is the robustness rule of Phase 12's H54.
* **H57 (H37 with nine seeds).** CNN (seeds 0-8) − GBM full has CI > 0 on at
  most 2 of 9 contracts.

What we expect, and why: on one core, the three-seed CNN beat ridge on 6 of
9, with ADA just short (lower end −0.09 pp) and BTC and SOL far from it
(point estimates +0.38 and +0.07 pp, intervals over ±1 pp wide). If nine
seeds add about 0.2–0.3 pp, as in Phase 12, ADA should cross and BTC and SOL
should not: H55 is likely to hold with exactly 7 of 9, and H56 is then
likely to fail, because leaving out a day can drop one contract below the
line. The CNN was 0.7–1.6 pp worse than the trees on 7 contracts, more than
nine seeds should add, so we expect H57 to hold and the CNN to remain
significantly worse than the trees on most contracts. Any of the three may
fail.

Secondary, descriptive (no hypothesis):

* 500 ms, 1 s and 5 s, for both comparisons;
* the two new three-seed ensembles (seeds 3-5, 6-8) on the H36 and H37
  criteria: do they replicate the one-core verdicts (6 of 9 and 0 of 9)?
* over the 84 three-seed ensembles: the number of contracts with CI > 0
  against ridge and with CI < 0 against the trees. The share with ≥ 7 of 9
  against ridge is the chance that a random three-seed draw supports H36;
* the spread across seeds on this panel, and how much nine seeds add to
  three;
* Part B;
* fit time and memory.

Not in scope: the MLP (also three seeds in Phase 8; not re-judged), H39 for
the CNN (reported descriptively only through the other horizons), and H40,
which needs the quoting stage rerun with a new forecast.

## Reproducibility

* Every fit process is pinned to one core before JAX loads. Each job records
  its core and XLA thread counts; the report refuses to run unless every job
  ran on one core and one XLA thread.
* **Code path (checked before this plan was committed).** BTCUSDT
  2023-08-01, seeds 0, 1 and 2, networks only, against Phase 10's one-core
  job (`reports/phase13/path_check.csv`): prediction digests, R² and epochs
  of each seed, and the ensemble's R² at all four horizons recomputed from
  the stored predictions.
* **Every job (report).** For all 72 jobs, seeds 0, 1 and 2 are compared
  with Phase 10's one-core jobs in the same way. The report refuses to run
  unless all are identical.
* **Refit check.** One job (DOGEUSDT 2024-03-01) is refitted from scratch
  after the main run and compared bit for bit, stored predictions included
  (missing labels compared as equal).
* Library versions are recorded in `run_metadata.json`. The code is
  `scripts/run_phase13.py`; no library code changes.

Result of the check before this plan: 16 of 16 items identical. For each of
seeds 0, 1 and 2, the prediction digest, the R² at all four horizons, the
best epoch and the number of epochs run equal the one-core run's; the
ensemble's R² at each horizon, recomputed from the stored predictions,
equals the one-core run's exactly. The job took 231 s on one core and
1.96 GB at peak.

## Compute budget

| part | jobs | estimate |
|---|---|---|
| CNN, 9 seeds | 72 | ≈ 700 s each, ≈ 14 CPU-hours |
| refit check | 1 | ≈ 12 min |
| report, Part B included | — | ≈ 10 min |

Four jobs run at a time (about 2–2.5 GB each), so the fit stage takes about
4 hours. The stored predictions take about 1 GB in the git-ignored
`data/processed/phase13/`.

All jobs are run, and none is dropped for its result. Each job is cached when
it finishes, so an interrupted run resumes.

## Caveats known in advance

* **The reference is the one-core run.** Its three-seed verdict on H36
  (6 of 9) differs from the published one (7 of 9). Nine seeds are compared
  with the one-core three seeds, which they contain.
* **Seeds are one source of training noise.** Summation order and library
  versions are held fixed.
* **Nine seeds give two independent replications of the three-seed size,
  not a distribution.** The 84 three-seed ensembles overlap.
* **Same data as Phase 8.** This measures how much the verdicts depend on
  the seeds; it is not a test on new data. Test days are a month apart, so
  serial correlation is weaker than in Phases 9–12, but the walk-forward
  design still mixes market regimes.
* **"≥ 7 of 9" is a coarse rule,** and the robustness rule makes it
  stricter. A contract whose interval sits on the line can decide H55 and
  H56.

## Work items and GitHub issue candidates (Phase 13)

| # | Work item | Labels |
|---|---|---|
| P13-1 | Runner (nine seeds on the Phase 8 panel, one core per job), code-path check, check of seeds 0-2 against the one-core jobs | `models`, `eval` |
| P13-2 | Paired comparisons with ridge and the trees, leave-one-day-out, three-seed distribution, seed spread, Part B, hypotheses, figure, refit check | `eval` |
| P13-3 | Results write-up | `docs` |

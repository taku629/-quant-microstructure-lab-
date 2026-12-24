# Implementation plan and GitHub issue candidates

## Phase 1 plan (implemented)

| # | Step | Module / file | Status |
|---|---|---|---|
| 1 | Literature & OSS survey, research plan | `docs/research-plan.md` | done |
| 2 | Verify Tardis.dev free access, schema, terms | `docs/data-source.md` | done (terms: open item) |
| 3 | Download 1 day Binance BTCUSDT quotes | `qml.data.download`, `scripts/run_phase1.py` | done |
| 4 | Validation & causal cleaning | `qml.clean` | done |
| 5 | Parquet persistence (zstd) | `qml.data.write_parquet` | done |
| 6 | Mid, spread, OBI, OFI, weighted mid | `qml.features` | done |
| 7 | Labels at 100 ms / 500 ms / 1 s / 5 s | `qml.labels` | done |
| 8 | Point-in-time features only | `qml.labels.sample_on_grid`, tests | done |
| 9 | Figures of distributions & forward returns | `qml.plots` | done |
| 10 | pytest + GitHub Actions | `tests/`, `.github/workflows/ci.yml` | done |

## Issue candidates

Phase 1 (each maps to one row above; can be opened as closed/tracking issues)

1. **docs: research plan and literature survey** — label `docs`, `phase-1`
2. **data: verify Tardis.dev free tier, schema and licence** — `data`, `phase-1`
3. **data: downloader with 429 back-off and SHA-256 provenance** — `data`
4. **data: validation and causal cleaning with audit report** — `data`, `leakage`
5. **data: Parquet storage layout** — `data`
6. **features: L1 microstructure features (mid, spread, OBI, OFI, weighted mid)** — `features`
7. **labels: multi-horizon forward returns with boundary handling** — `labels`, `leakage`
8. **eval: chronological splits with purging; contemporaneous vs predictive stats** — `eval`, `leakage`
9. **viz: Phase 1 figures** — `viz`
10. **ci: pytest + ruff on GitHub Actions** — `ci`

Open items found during Phase 1

11. **data: confirm the origin/conflation of Binance spot `quotes`** (observed ~100 ms cadence) and compare with `book_ticker`/`incremental_book_L2` — `data`, `question`
12. **legal: confirm with Tardis.dev that publishing aggregate figures from free samples is permitted** — `legal`
13. **docs: verify bibliography details** — `docs`
14. **eval: HAC / block-bootstrap standard errors for decile plots and correlations** — `eval` (correlations and R²: done in Phase 2; decile plots: open)

Phase 2 (implemented; plan and issue list in [phase2-plan.md](phase2-plan.md))

15. Multi-day panel over first-of-month days; walk-forward splits across days — **blocked** (Tardis.dev quota).
16. Trades + depth data: trade-flow imbalance **done**; multi-level OFI from depth — open.
17. Stoikov (2018) micro-price estimation — **done**.
18. Transaction-cost model — break-even **done**; latency/queue-aware simulation → Phase 3.
19. Predictive models beyond univariate OLS, tuned on validation only — ridge **done**.

Open items found during Phase 2

20. **data: confirm δ (trade availability delay)** with a capture-timestamped trade feed (e.g. Tardis `trades` once the quota resets) — `data`, `leakage`
21. **research: catch-up effect** — measure how much of any "trade-flow alpha" on conflated quotes is the stale quote updating; require labels from a non-conflated source — `research`
22. **model: micro-price for small-tick / conflated data** — the paper's estimator discards 86% of mid changes; the all-jumps variant diverges — `model`, `question`
23. **legal: review Binance public-data terms** — `legal`
24. **eval: verify Binance spot fee schedule used in the cost analysis** — `costs`

Phase 3 (implemented; plan and issue list in [phase3-plan.md](phase3-plan.md),
results in [results-phase3.md](results-phase3.md))

25. Futures trades loader and 10-day panel builder with cache — **done** (`qml.panel`).
26. Per-day stability of OBI/OFI/TFI — **done**.
27. Walk-forward ridge vs gradient-boosted trees across days — **done**.
28. Queue-position-aware passive-order simulator with unit tests — **done** (`qml.lobsim`).
29. Passive-fill study: markouts, fill mechanism, queue position, OBI conditioning, latency — **done**.
30. Break-even maker fee — **done** (reported as break-even, not P&L).

Open items found during Phase 3

31. **data: measure trade publication delay directly** (Tardis.dev `trades` with
    capture timestamps once the anonymous quota resets) — the 100 ms TFI result
    depends on it — `data`, `leakage`, `blocked`
32. **costs: verify Binance USD-M maker/taker fees and rebate programmes** — `costs`
33. **research: OBI vs queue length** — separate the two in a model (e.g.
    regression of markout on OBI and log queue size) instead of terciles;
    pre-register first — `research`
34. **sim: depth beyond L1** — queue ahead at non-touch levels and multi-level
    OFI need depth data (Tardis `book_snapshot_*` or `incremental_book_L2`) — `sim`, `data`
35. **data: trade-id gaps** — check whether the missing ids are absent from the
    exchange stream or only from the archive — `data`
36. **research: why predictability rises in 2024** (price level, relative tick
    size, activity) — `research`

Phase 4 (implemented; plan and issue list in [phase4-plan.md](phase4-plan.md),
results in [results-phase4.md](results-phase4.md))

37. Tick-size inference; panel builder for any symbol — **done** (`qml.ticks`, `qml.panel`).
38. aggTrades loader, trade-id gap coverage, aggTrades as simulator input — **done** (closes #35 as far as the archives allow).
39. 9-symbol cross-section runner with per-symbol cache — **done**.
40. Cross-sectional tests (exact permutation Spearman) — **done**.
41. Markout regression on side·OBI and log queue — **done** (closes #33; corrects a Phase 3 interpretation).

Open items found during Phase 4

42. **research: queue priority** — the simulator always joins the back of the
    displayed queue; measuring the value of being first at a new price level
    needs level-creation events and order-level (L3) data — `research`, `data`
43. **research: what predicts imbalance informativeness across contracts** —
    relative tick in bps of price did not; candidates: activity, tick relative
    to short-horizon volatility, trade-size distribution. Pre-register before
    testing — `research`
44. **data: trade ids missing from both archives** — ask Binance or compare with a
    live websocket capture whether these ids are executions — `data`

Phase 5 (implemented; plan and issue list in [phase5-plan.md](phase5-plan.md),
results in [results-phase5.md](results-phase5.md))

45. `qml.levels`: new / revealed touch-level events with unit tests — **done** (P5-1).
46. Phase 5 runner: 3 strategies × 4 latencies × 2 queue models × 9 symbols × 10 days;
    random orders reproduce Phase 4 — **done** (P5-2).
47. Paired comparisons, latency difference-in-differences, break-even fees — **done** (P5-3).
48. Results write-up and figures — **done** (P5-4).

Item 42 (queue priority) is answered as far as L1 allows. The value of reacting
to a new level from the public feed was measured; the value of *creating* it
was not.

Open items found during Phase 5

49. **research: priority vs move direction** — new- and revealed-level orders
    differ in queue position *and* in the direction of the preceding touch move.
    Holding the move fixed (join the new level vs the level just behind it)
    needs depth beyond L1 — `research`, `data`
50. **research: rest-time selection** — random orders' 1 s markouts improve with a
    10 s rest, so fills 1–10 s after arrival are less adversely selected; not
    analysed — `research`
51. **research: flicker** — 40–44% of new BTC/ETH levels are no longer the touch
    after ~6 ms on the exchange clock; whether these are real orders cannot be
    told from L1 — `research`, `data`

Phase 6 (implemented; plan and issue list in [phase6-plan.md](phase6-plan.md),
results in [results-phase6.md](results-phase6.md))

52. Spot trades for the nine USDT pairs and BTCFDUSD: download, validation,
    tick inference, per-day cache — **done** (P6-1).
53. `qml.leadlag`: binned previous-tick returns, cross-correlation, lead-lag
    ratio, and an exact sparse estimator for 1 ms bins, with unit tests —
    **done** (P6-2).
54. `qml.spot`: spot features with an availability delay, with no-look-ahead
    tests — **done** (P6-3).
55. Walk-forward `full` vs `full + spot` across six spot delays; `full`
    reproduces Phase 4 — **done** (P6-4).
56. Passive orders split by spot flow, with an exploratory markout regression —
    **done** (P6-5).
57. Results write-up and figures — **done** (P6-6).

Open items found during Phase 6

58. **research: date the speed-up** — cross-venue reaction peaks moved from
    ±7–8 ms to +3–5 / −5–7 ms between the 2023-11-01 and 2023-12-01 panel days.
    Daily data in between would date it — `research`
59. **research: spot features hurt at 5 s** — out-of-sample R² gain is negative
    on six of nine contracts at the 5 s horizon. Feature scaling across months
    is a candidate cause — `research`, `features`
60. **data: spot quotes** — the archive has no spot `bookTicker`. A free source of
    historical spot quotes would allow quote-based lead-lag — `data`
61. **research: other quote assets** — BTCFDUSD carried about half of BTC spot
    volume from 2023-10. Only BTC was checked — `research`, `data`

Phase 7 (implemented; plan and issue list in [phase7-plan.md](phase7-plan.md),
results in [results-phase7.md](results-phase7.md))

62. `qml.mm`: stateful two-sided quoting engine (one order per side, order and
    cancel latency, delayed own-fill feedback, inventory limit, quote
    withdrawal), with unit tests and an exact equivalence test against
    `qml.lobsim` — **done** (P7-1).
63. Per symbol-day market cache from the Phase 4 raw files — **done** (P7-2;
    the runs reload the Phase 4 files through `qml.panel` instead of keeping a
    separate cache).
64. Walk-forward 100 ms forecasts on the test days and previous-day
    thresholds; R² reproduces Phase 4 — **done** (P7-3).
65. Runs (S0, S1, oracle × latency × queue model × inventory limit) and the
    exact PnL decomposition — **done** (P7-4).
66. Hypothesis tests, paired comparisons, figures — **done** (P7-5).
67. Results write-up — **done** (P7-6).

Open items found during Phase 7

68. **research: a filter that does not cancel** — S1-keep (exploratory) removes
    the forecast filter's loss but does not beat quoting all the time. Filters
    on new quotes only, on large moves only, or on the forecast's change are
    untested — `research`
69. **research: cost of cancelling** — S1's fills come less from queue depletion
    and more from the price moving through; queue length at join does not
    explain it on every contract. Per-order queue position at fill would —
    `research`, `sim`
70. **research: inventory** — the hard limit is overshot by up to 2 units at 5 ms
    and 5 at 50 ms; inventory-skewed quoting needs depth beyond L1 — `research`, `data`
71. **sim: one-way feedback delay** — own fills are learnt one round trip late;
    a separate feedback delay would measure that assumption's effect — `sim`
72. **research: why the oracle loses** — a perfect 100 ms signal still loses
    0.24–0.65 bps per fill; grid resolution vs latency not separated —
    `research`

Phase 8 (implemented; plan and issue list in [phase8-plan.md](phase8-plan.md),
results in [results-phase8.md](results-phase8.md))

73. `qml.deep`: causal window construction across days, MLP and temporal CNN in
    JAX, early stopping, chunked ridge on the window, with unit tests
    (causality, day boundaries, determinism, equivalence with
    `qml.models.fit_ridge`) — **done** (P8-1).
74. Walk-forward runner for ridge full (with the Phase 4 reproduction check),
    ridge window, GBM full, MLP and CNN, with prediction digests — **done**
    (P8-2).
75. Economic link: Phase 7 quoter with each model's forecast — **done** (P8-3).
76. Hypothesis tests, figures, bit-for-bit reproducibility check on two
    symbol-days — **done** (P8-4).
77. Results write-up — **done** (P8-5).

Open items found during Phase 8

78. **research: why the CNN loses to trees** — the trees on 8 summary features
    beat a CNN on 3.2 s of history at 100 ms. Trees on the window, the CNN with
    the summary features as extra inputs, and more training days are untested —
    `research`, `models`
79. **research: window models on ADAUSDT 2023-12-01** — every window model has
    its worst ADA day there (window ridge R² −17% to −31%); near-constant
    inputs (spread in ticks) and a 30% price move are candidates, not tested —
    `research`, `features`
80. **models: robust scaling of window inputs** — standardisation with ±10 s.d.
    clipping turns rare one-tick spread changes into large inputs; rank or
    categorical encodings are untested — `models`
81. **research: forecast accuracy vs filter value** — the most accurate
    forecaster (trees) gives no better quote filter than ridge. Which property
    of a forecast matters for the filter (calibration in the tails, timing,
    side) is not measured — `research`, `sim`

Phase 9 (implemented; plan and issue list in [phase9-plan.md](phase9-plan.md),
results in [results-phase9.md](results-phase9.md))

82. Data: 4 symbols × 24 consecutive days from data.binance.vision, grid per
    symbol-day with input digests — **done** (P9-1).
83. `run_phase8.fit_models` takes n training days, loaded one at a time;
    Phase 8's reproducibility check re-run (46 of 46 identical) — **done**
    (P9-2).
84. Learning-curve runner with a memory-budgeted scheduler, one core per job,
    cached per job — **done** (P9-3).
85. Paired comparisons, hypothesis checks, figures, reproducibility check on
    two jobs — **done** (P9-4).
86. Results write-up — **done** (P9-5).

Open items found during Phase 9

78 (updated). **research: why the CNN loses to trees** — with 8–16 training days
    it no longer does at 100 ms (Phase 9). Trees on the window and the CNN with
    the summary features as extra inputs are still untested — `research`,
    `models`
87. **models: seed failures** — one CNN seed gave a near-zero forecast on 4 of 8
    SOL test days at n = 16. Choosing or dropping seeds on validation loss, or
    restarting a collapsed seed, is untested — `models`
88. **models: settings per training length** — the boosting cap (300) was
    reached on 6 of 128 job-horizons at n = 16, and the ridge grid's largest α
    was chosen more often with more data. Tuning per n is untested — `models`
89. **research: age vs amount of training data** — 16 days were no better than 8
    and sometimes worse. Weighting recent days more, or a fixed amount of data at
    different ages, would separate the two — `research`
90. **infra: thread pinning in Phase 8** — Phase 8's CNN ran with 4 XLA
    threads. On one of two symbol-days refitted on one core, its R² moved by
    1 pp. A one-core rerun of all 72 Phase 8 symbol-days would show whether
    H36, H37 and H39 hold — `infra`, `eval`
91. **models: CNN sensitivity to floating-point order** — the CNN's result on
    a day can change by as much as the seed spread when only the summation order
    changes. More seeds, or averaging over the order as well, are untested —
    `models`

Phase 10 (implemented; plan and issue list in [phase10-plan.md](phase10-plan.md),
results in [results-phase10.md](results-phase10.md)): the age of the training
data at a fixed amount (item 89), and Phase 8 refitted on one core (item 90)

92. `fit_models` takes a validation day separate from the training block,
    with tests (equivalence when it is the last training day, unused rows,
    order) — **done** (P10-1).
93. Part A runner (block ages 4, 8, 12, one core per job) and the code-path
    check against Phase 9 (18 of 18 identical) — **done** (P10-2).
94. `run_phase8.py --one-core`: separate cache and report folder, one core
    per process, core and XLA thread counts recorded — **done** (P10-3).
95. Paired comparisons, hypothesis checks, figures, refit checks — **done**
    (P10-4).
96. Phase 8 one-core comparison (digests, verdicts) and the addendum to
    results-phase8.md — **done** (P10-5).
97. Results write-up — **done** (P10-6).

Open items found during Phase 10

89 (updated). **research: age vs amount of training data** — with the amount
    fixed, older days are worse for the trees and the CNN, not for ridge
    (Phase 10). Weighting the training days by recency is untested —
    `research`, `models`
90 (closed). **infra: thread pinning in Phase 8** — rerun on one core in
    Phase 10: only the CNN changes, and H36 is fragile (7 → 6 of 9).
91 (updated). **models: CNN sensitivity to floating-point order** — on all
    72 Phase 8 symbol-days the CNN's daily R² moved by a median of 0.07 pp and
    up to 2.5 pp, enough to flip one count-based verdict. More seeds, and
    verdicts that state how many draws they hold in, are untested — `models`,
    `eval`
98. **research: why old data hurt the flexible models** — which part of what
    the trees and the CNN learn goes stale (the features' distributions, the
    relationship to the label, or the volatility level) is not measured; the
    design also mixes age with calendar effects — `research`
99. **eval: validation on the day before the test day** — for older blocks it
    chooses iterations and epochs on newer data. A validation slice inside the
    block would show how much this helps the older blocks — `eval`

Phase 11 (implemented; plan and issue list in [phase11-plan.md](phase11-plan.md),
results in [results-phase11.md](results-phase11.md)): recency-weighted training
days (item 89)

100. Row weights in ridge, window ridge and the networks' loss;
     `sample_weight` for the trees; day weights and validation R² in
     `fit_models`; tests (duplicated rows, equal weights, zero weight, unit
     weights in the networks) — **done** (P11-1).
101. Runner (half-lives 2, 4, 8 and equal-weight baseline jobs, one core per
     job), equal-weight code-path check, unchanged-path checks — **done**
     (P11-2).
102. Paired comparisons, hypothesis checks, figures, validation choice
     (exploratory), leave-one-day-out and single-seed counts (exploratory),
     refit check — **done** (P11-3).
103. Results write-up — **done** (P11-4).

Open items found during Phase 11

89 (closed). **research: age vs amount of training data** — recency weights
    with a half-life of 4 days beat equal weights for the trees (3 of 4,
    robust) and the CNN (3 of 4, fragile), and beat the most recent days
    alone (Phase 11).
104. **models: tune for the weights** — the trees run more boosting
    iterations under recency weights, and no setting was re-tuned. Tuning the
    half-life jointly with the iteration cap and the learning rate, on a
    validation slice that is not the most heavily weighted day, is untested
    — `models`, `eval`
105. **research: what goes stale** — ridge on the raw 32-step window gains
    from recency weights and ridge on 8 summary features does not. Which
    window features' relationship to the label drifts is not measured (see
    also item 98) — `research`
106. **eval: robustness of count-based verdicts** — H36 (Phase 10) and H51
    (Phase 11) pass the pre-registered count but fail when single days or
    seeds are left out. A pre-registered robustness rule (for example, the
    count must hold with any one day left out) would make such verdicts
    comparable — `eval`
107. **models: ridge full on outlier days** — with weight on the recent days,
    ridge full loses up to 10 pp of R² on one test day (BTC 2023-11-25, 1 s),
    as do the most recent days alone. A robust loss or clipped features are
    untested — `models`

Phase 12 (implemented; plan and issue list in [phase12-plan.md](phase12-plan.md),
results in [results-phase12.md](results-phase12.md)): how much of the CNN's
verdicts is the seed draw (item 106)

108. `fit_models`: seed list, networks-only path, stored test predictions;
     tests — **done** (P12-1).
109. Runner (nine seeds, H = 4 and equal weights, one core per job),
     code-path check, check of seeds 0-2 against the published jobs —
     **done** (P12-2).
110. Ensembles, paired comparisons, leave-one-day-out, three-seed
     distribution, seed spread, exploratory per-contract counts, refit check
     — **done** (P12-3).
111. Results write-up — **done** (P12-4).

Open items found during Phase 12

106 (closed for H51). **eval: robustness of count-based verdicts** — with
     nine seeds H51 holds with any one test day left out; the fragility was
     the published seed draw (Phase 12). H36 (Phase 8, CNN against ridge) has
     not been rechecked with more seeds.
112. **eval: refit earlier CNN verdicts with more seeds** — a nine-seed CNN
     is about 0.2 pp of R² above a three-seed one at 100 ms. The CNN against
     ridge (H36) and against the trees (H37, Phase 11's gap) were judged with
     three seeds and are not refitted — `eval`, `models`
113. **eval: seed noise in the intervals** — the confidence intervals measure
     day-to-day variation of one fitted ensemble. A seed-aware interval (for
     example, resampling seeds and days together) is untested — `eval`

Phase 13 (implemented; plan and issue list in [phase13-plan.md](phase13-plan.md),
results in [results-phase13.md](results-phase13.md)): Phase 8's CNN verdicts
(H36, H37) with nine seeds, and Phase 11's CNN against the trees with nine
seeds (item 112)

114. Runner (nine seeds on the Phase 8 panel, one core per job), code-path
     check, check of seeds 0-2 against the one-core jobs — **done** (P13-1).
115. Paired comparisons with ridge and the trees, leave-one-day-out,
     three-seed distribution, seed spread, Part B, hypotheses, figure, refit
     check — **done** (P13-2).
116. Results write-up — **done** (P13-3).

Open items found during Phase 13

112 (closed). **eval: refit earlier CNN verdicts with more seeds** — with
     nine seeds H36 fails (6 of 9) and H37 holds (0 of 9; CNN worse on 5).
     Phase 11's CNN against the trees with nine seeds: level or better. The
     MLP (three seeds in Phase 8) is not re-judged — `eval`, `models`
113. (still open, more pressing) **eval: seed noise in the intervals** —
     Phase 13 shows seed-to-seed variation of the same order as the margins
     tested (single-seed s.d. 0.70 pp on a day at 100 ms) — `eval`
117. **models: ensemble size as a model setting** — a single CNN seed is
     below ridge at 100 ms on the Phase 8 panel; three and nine seeds are
     above. Comparisons of networks with linear models should fix and report
     the ensemble size; the gain beyond nine seeds is untested — `models`
118. ~~**eval: CNN against the trees by training length**~~ — answered
     in Phase 15 on one panel: with 2 days the trees lead at 100 ms
     (−0.39 pp CNN − GBM), with 16 days the CNN leads (+0.48 pp, mostly
     BTCUSDT; +1.01 pp at 500 ms). Originally: the trees beat the
     CNN with 2 training days (Phase 8 panel) and not with 16 (Phase 9
     panel), but the panels also differ in contracts and test days. A
     same-panel comparison with nine seeds is untested — `eval`

Phase 14 (implemented; plan and issue list in [phase14-plan.md](phase14-plan.md),
results in [results-phase14.md](results-phase14.md)): the frozen Phase 8 job,
once, on ten untouched days (the 4th of each month), judged with a pooled,
seed-aware statistic (items 113, 117).

119. ~~**eval: one-shot confirmation on untouched days**~~ — done: P14-1 …
     P14-4. GBM > nine-seed CNN > ridge at 100 ms replicates at about its old
     size; the CNN's per-contract count against ridge is again 6 of 9
120. **data: a later regime** — the free tick-level `bookTicker` archive ends
     on 2024-03-30, so every panel lies in 2023-05 … 2024-03. Whether the
     rankings persist needs another free source of tick-level L1 data
     (e.g. Tardis.dev free files, once the quota allows) — `data`
121. **eval: retire count rules for model comparisons** — with 8 test days,
     "CI > 0 on ≥ 7 of 9" mostly measures power: the CNN − ridge misses
     moved from ADA, BTC, SOL to BNB, SOL, XRP with the same pooled effect.
     Later phases should pre-register a pooled statistic, with seed noise,
     as the primary criterion — `eval`
122. ~~**eval: the best configuration on fresh days**~~ — done in
     Phase 15. Originally: Phase 14 confirmed the
     frozen two-day job only; the consecutive-day, longer-training setting
     of Phases 9–11 has not been tested on unused days — `eval`

Phase 15 (implemented; plan and issue list in [phase15-plan.md](phase15-plan.md),
results in [results-phase15.md](results-phase15.md)): Phases 9–12's 16-day,
recency-weighted training against 2 days and against equal weights, once, on
two untouched 20-day blocks (items 121, 122).

123. ~~**eval: longer and recency-weighted training on untouched days**~~ —
     done: P15-1 … P15-4. 16 days beat 2 for both models (most for the CNN);
     a 4-day half-life does not beat equal weights (H67, H68 not supported)
124. **models: drop recency weighting as the default** — Phase 11's H = 4
     gain was specific to its block. Later phases should train on 16 days
     with equal weights unless a new test supports weighting — `models`
125. **eval: per-contract concentration** — much of the 100 ms gain from
     longer training, and the CNN's 100 ms lead over the trees, comes from
     BTCUSDT. Whether it is the contract's tick size, its volume or its
     share of the panel is untested — `eval`
126. **eval: more than 16 days** — the CNN's gain from 2 to 16 days has not
     levelled off at 100 ms; 24 or 32 days are untested, and memory
     (3.9 GB per 16-day job) is the limit on this machine — `eval`, `infra`
127. **infra: data-stage memory** — gridding one BTCUSDT day of February
     2024 needs up to 9 GB; the data stage should cap its parallelism by
     measured size, not by day count — `infra`

Phase 16+ (do **not** start without approval): multi-level depth (Tardis.dev
free files, once the anonymous quota allows), other venues, larger models.

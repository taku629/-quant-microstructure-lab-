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

Phase 9+ (do **not** start without approval): multi-level depth (Tardis.dev
free files, once the anonymous quota allows), other venues, larger models.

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

Phase 3+ (do **not** start without approval): queue-position-aware simulation,
maker strategies, non-linear models, cross-venue analysis.

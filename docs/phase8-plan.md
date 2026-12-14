# Phase 8 plan

Written before implementation of the runner (2026-12-14), before any Phase 8
out-of-sample statistic was computed. Hypotheses are pre-registered here and
reported in [results-phase8.md](results-phase8.md) whether supported or not.

Before this plan was written, the model code (`qml.deep`) was timed on the first
two panel days (2023-06-01 and 2023-07-01, BTCUSDT): training and validation rows
only. No test day was used. The timings fixed the CNN width (16 channels) and the
number of seeds (3) within the compute budget. The validation losses seen during
timing were not used for anything else.

## Why this scope

The candidates listed after Phase 7 were deep models, multi-level depth and
other venues. Depth beyond L1 needs the Tardis.dev free files, and the anonymous
quota for this project's network is still exhausted: on 2026-12-14 the server
returned code 277 with about 11 days to wait. Other venues have no free archive
reachable from this environment. That leaves deep models. They are also the
next question in the forecasting line of this project:

* Phase 3 (BTC only): gradient-boosted trees beat ridge on the same features by
  0.016–0.019 R² at horizons of 1 s or less.
* Phase 4 (nine contracts): ridge reaches an out-of-sample R² of 1–4% at
  100 ms.
* Phase 7: a filter on this forecast did not improve a quoter.

Phase 8 asks whether **neural networks that see the recent history of the
book** forecast short-horizon returns better than ridge regression and
gradient-boosted trees on hand-built features, across the nine contracts. It
then asks whether a better forecast changes the Phase 7 result.

This is forecasting on public data only. Nothing is traded, and there is no
profit claim. Models and settings are fixed here; there is no search over
architectures beyond early stopping and the ridge penalty.

## Data

The Phase 4 panel and its 100 ms observation-clock grid cache, unchanged: nine
Binance USD-M perpetuals (BTC, ETH, SOL, BNB, LINK, LTC, DOGE, XRP, ADA),
first day of each month 2023-06-01 … 2024-03-01. No new download.

## Inputs (all known at the decision time t, observation clock)

* **Hand-built features** ("full", Phase 4, per horizon h): OBI, spread in ticks,
  OFI, TFI, normalised TFI and trade count over h, OFI and TFI over 5 s.
* **Window inputs** for the neural networks and the linear window model. The
  last W = 32 grid steps (t − 3.1 s … t) of eight per-step features: OFI, TFI,
  normalised TFI and trade count over the previous 100 ms, OBI, spread in ticks,
  weighted-mid deviation (bps), and the log mid return over the previous
  100 ms (bps). Two context features are added at t: OFI and TFI over 5 s.
  Windows never reach into the previous day. Steps before the start of the day
  are zeros, the training mean after standardisation.
* **Standardisation**: mean and standard deviation from training rows only,
  values clipped at ±10 s.d.

## Targets and splits (as Phase 4)

Targets are the log mid returns over 100 ms, 500 ms, 1 s and 5 s on the
observation clock (bps). Walk-forward over days, for each test day k = 3 … 10
(2023-08-01 … 2024-03-01):

* **Training rows**: day k−2, plus day k−1 up to 5 s before the validation
  slice. Every 5th grid row is used.
* **Validation rows**: the last 20% of day k−1. They choose the ridge penalty,
  the number of boosting iterations and the stopping epoch. Nothing else.
* **Test**: day k, non-overlapping samples at each horizon.

**All models in the comparisons are trained on the same training rows and are
not refitted on the validation slice.** This differs from Phase 4, which
refitted ridge on both days. Phase 4's ridge, with its refit, is recomputed
only as a reproduction check.

## Models (fixed here)

| name | inputs | fitting |
|---|---|---|
| ridge full | hand-built | ridge, α ∈ {0, 1e-4, 1e-3, 1e-2, 0.1, 1} chosen on validation R² per horizon |
| ridge window | window + context (258 inputs) | as ridge full |
| GBM full | hand-built | `HistGradientBoostingRegressor`: learning rate 0.05, 63 leaves, ≥ 500 rows per leaf, L2 1.0, no subsampling. The number of iterations (≤ 300) is chosen on validation R² per horizon |
| MLP | window + context | 258 → 64 → 64 → 4 (ReLU), one output per horizon |
| CNN | window + context | four causal dilated convolutions (kernel 3, dilations 1/2/4/8, 16 channels, receptive field 31 steps). The last step plus context → 32 → 4 |

Neural networks are trained with AdamW (learning rate 1e-3, weight decay 1e-4,
batch 1024) on the mean over horizons of the squared error of standardised
targets. Training runs at most 30 epochs. The parameters of the epoch with the
lowest validation loss are kept (patience 3). Each network is trained with
seeds 0, 1 and 2, and the prediction is the mean of the three. Runs are on CPU
(JAX) with fixed seeds.

## Evaluation

Out-of-sample R² against a zero forecast, per symbol and test day, on
non-overlapping test samples (as Phase 4). Per symbol, model differences are
paired within the test day: mean ± 1.96 s.e. across the 8 test days.

### Check before analysis

`ridge full` with the Phase 4 refit must reproduce Phase 4's
`walkforward_r2.csv` (ridge full) on every symbol, test day and horizon to
1e-9. If it does not, nothing else is reported until the difference is
understood.

## Hypotheses (pre-registered; primary horizon 100 ms)

* **H35 (trees beat ridge across contracts).** GBM full − ridge full has
  CI > 0 on ≥ 7 of 9 symbols. This extends Phase 3's BTC result.
* **H36 (a deep sequence model beats ridge).** CNN − ridge full has CI > 0 on
  ≥ 7 of 9 symbols.
* **H37 (but not trees).** CNN − GBM full has CI > 0 on at most 2 of 9
  symbols.
* **H38 (history helps a linear model).** ridge window − ridge full has CI > 0
  on ≥ 7 of 9 symbols.
* **H39 (gains are short-lived).** For both GBM full and CNN, the gain over
  ridge full is smaller at 5 s than at 100 ms (point estimates) on ≥ 7 of 9
  symbols.
* **H40 (a better forecast does not rescue the filter).** In the Phase 7
  quoter (L = 5 ms, N = 5, 20/80 previous-day thresholds of the same model's
  predictions), S1 with the CNN forecast − S0 has PnL per fill with CI > 0 on
  at most 2 of 9 symbols under each queue model.

Secondary, descriptive (no hypothesis):

* All models at all four horizons.
* The MLP.
* S1 and S1-keep with the ridge, GBM and CNN forecasts against S0, and
  against each other.
* Seed spread of the networks (R² of single seeds).
* Number of epochs and iterations chosen.

## Economic link (Phase 7 engine, unchanged)

On each test day, S0, S1 and S1-keep run at L = 5 ms, N = 5, under both queue
models. S1 and S1-keep use the 100 ms forecast of ridge full (no refit), GBM
full and the CNN. Thresholds are the 20th and 80th percentiles of the same
fitted model's predictions on day k−1. Statistics follow Phase 7: PnL per fill,
paired within symbol-day.

## Reproducibility

Fixed seeds. The networks run on CPU, where XLA is expected to be deterministic
for a fixed thread configuration. Re-running a subset (two symbol-days) must
reproduce the cached predictions bit for bit. If it does not, the size of the
difference is reported. JAX, jaxlib and optax versions are recorded in
`run_metadata.json`.

## Caveats known in advance

* **Small networks, little tuning.** Larger networks, other architectures
  (LSTM, attention) and longer windows were not tried: the budget is a CPU.
  A negative result says that *these* models do not help, not that no network
  can.
* **L1 only.** DeepLOB-style models use ten levels of depth, which this panel
  does not have.
* **Two training days per test day,** as in Phases 3–6. Networks may need more
  data than ridge does.
* **Eight test days per symbol,** and days are not independent across symbols.

## Work items and GitHub issue candidates (Phase 8)

| # | Work item | Labels |
|---|---|---|
| P8-1 | `qml.deep`: causal window construction across days, MLP and temporal CNN in JAX, early stopping, chunked ridge on the window, with unit tests (causality, day boundaries, determinism, equivalence with `qml.models.fit_ridge`) | `models`, `leakage` |
| P8-2 | Walk-forward runner: ridge full (with the Phase 4 reproduction check), ridge window, GBM full, MLP, CNN, per symbol and test day, with cached predictions | `models`, `eval` |
| P8-3 | Economic link: Phase 7 quoter with each model's forecast | `sim`, `eval` |
| P8-4 | Hypothesis tests, figures, reproducibility check on a subset | `eval` |
| P8-5 | Results write-up | `docs` |

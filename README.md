# quant-microstructure-lab

Reproducible research on limit-order-book microstructure with **free, public tick
data**: order-book imbalance, order flow, price formation, short-horizon
predictability, latency, and (later) transaction costs.

* No API keys, no paid data, **no live trading**.
* Raw data is **never** committed (third-party licence); you download it yourself.
* Strict leakage control: capture-clock decisions, causal cleaning, point-in-time
  features, purged chronological splits, non-overlapping evaluation.
* Every published number is produced by the code in this repo; see
  [docs/results-phase1.md](docs/results-phase1.md), including the hypotheses that
  were **not** supported.

**Status: Phase 2 complete.** Phase 1: data pipeline and descriptive/univariate
analysis on one day. Phase 2: trades, trade-flow imbalance, Stoikov micro-price,
ridge models with bootstrap CIs, cost break-even, tick-by-tick vs conflated feeds.
Phase 3 is not started. See [docs/research-plan.md](docs/research-plan.md).

## Reproduce Phase 1 (Ubuntu / WSL2)

```bash
git clone <this repo> && cd quant-microstructure-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                    # unit tests (synthetic data, no network)
python scripts/run_phase1.py --date 2025-11-01 --symbol BTCUSDT
```

The script:

1. downloads `https://datasets.tardis.dev/v1/binance/quotes/2025/11/01/BTCUSDT.csv.gz`
   (~10 MB) to `data/raw/` (free tier: first day of each month only; HTTP 429 is retried);
2. validates and cleans it, writes Parquet to `data/processed/`;
3. builds features and labels, splits chronologically with purging;
4. writes figures, CSV tables and `run_metadata.json` to `reports/phase1/`.

Runtime is ~20 s on a laptop.

### Phase 2

```bash
python scripts/run_phase2.py          # ~105 s, 4.6 GB peak RAM (measured); downloads ~165 MB
python scripts/run_phase2.py --skip-conflation   # without the 1.1 GB futures file
```

This additionally downloads, from `https://data.binance.vision` (no key;
SHA-256 verified against Binance's `.CHECKSUM` files):
`spot/daily/trades/BTCUSDT/BTCUSDT-trades-2025-11-01.zip` and
`futures/um/daily/bookTicker/BTCUSDT/BTCUSDT-bookTicker-2023-11-01.zip`.
Outputs go to `reports/phase2/`; two consecutive runs produce byte-identical files. Check that the raw file's SHA-256 printed by the
script equals `72d192f5389dab8e91c953bd2cec02fa0b277c9b95873659350a91c03976b2e8`;
if it does, `reports/phase1/*.csv` should match the committed versions. If
anonymous download is throttled (`code 277`, "data transfer limit"), retry later
or download manually and pass `--raw-file path/to/file.csv.gz`.

## Layout

```
src/qml/
  data.py       download, schema-checked CSV loading, Parquet I/O, SHA-256
  clean.py      validation & causal cleaning with an audit report
  features.py   mid, spread, OBI, OFI (Cont-Kukanov-Stoikov), weighted mid
  labels.py     as-of grid sampling, forward/backward returns, delayed labels
  splits.py     chronological train/val/test with purging
  analysis.py   correlations, OOS R², hit rate, decile tables
  plots.py      figures
  pipeline.py   shared quote-event / grid construction (Phase 1 and 2)
  binance_archive.py  data.binance.vision download (checksum-verified) and loaders
  trades.py     trade validation, aggressor sign, availability clock, TFI, trade/quote alignment
  microprice.py Stoikov (2018) micro-price estimator
  models.py     ridge with train-only standardisation, validation-only tuning
  inference.py  moving-block bootstrap
  costs.py      executable returns and break-even taker rule (not a backtest)
  conflation.py emulate a 100 ms conflated feed from tick-by-tick data
scripts/run_phase1.py   Phase 1 pipeline
scripts/run_phase2.py   Phase 2 pipeline
tests/                  pytest suite (incl. causality / no-look-ahead tests)
docs/                   research plan, data source notes, results, issue list
reports/phase1/         generated figures and aggregate tables (no raw data)
```

## Key definitions

* Decision clock: `local_timestamp` (when information was received). `timestamp`
  (exchange) is used only for latency analysis.
* `OBI = (q_bid − q_ask) / (q_bid + q_ask)` at level 1.
* `OFI` per event as in Cont, Kukanov & Stoikov (2014), summed over (t−w, t].
* Weighted mid `(P_bid q_ask + P_ask q_bid)/(q_bid + q_ask)` — *not* Stoikov's micro-price.
* Label `ret_h(t) = 10⁴ · log(mid(asof(t+h)) / mid(asof(t)))`, NaN past the end of data.

## Phase 1 headline (one day only, test period)

* Same-window OFI vs mid change: ρ = 0.50 (100 ms) to 0.72 (5 s).
* Forward-looking: OFI ρ ≈ 0.16–0.21; level-1 OBI ρ ≈ 0.10–0.28; OOS R² ≤ 0.07.
* Mid moves are rare (99.1% of 100 ms windows have zero change) and tiny relative to costs.
* The Binance spot `quotes` file is conflated at ~100 ms, which limits latency analysis.

Details and caveats: [docs/results-phase1.md](docs/results-phase1.md).

## Phase 2 headline

* 13.4% of taker orders' first fills print outside the ~100 ms conflated BBO.
  The quote feed misses book changes.
* Trade-flow imbalance looks strongly predictive at 100 ms (ρ = 0.43), but that
  comes almost entirely from trades the stale quote has not yet absorbed. Trade
  flow already reflected in the quote adds ≤ 0.011 OOS R² beyond OBI+OFI.
* Stoikov's micro-price beats the mid by a statistically clear but negligible
  0.01–0.1% MSE. On this data 86% of mid changes exceed its 1-tick jump set.
* Gross edges of 0.16–0.85 bps vs ~20 bps round-trip taker fees: nothing survives costs.
* On tick-by-tick futures data, OBI's hit rate falls 4 points within 50 ms of
  reaction delay. Conflating to 100 ms costs only ~1 point.

Details: [docs/results-phase2.md](docs/results-phase2.md).
Open questions: [docs/implementation-plan.md](docs/implementation-plan.md).

## Data licence

Market data © Tardis.dev / Binance, subject to their terms. This repository
contains only code and aggregate statistics/figures. See
[docs/data-source.md](docs/data-source.md).

## Licence

Code: MIT (see `LICENSE`).

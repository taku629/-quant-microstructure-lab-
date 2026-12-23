# quant-microstructure-lab

Reproducible research on limit-order-book microstructure with **free, public tick
data**: order-book imbalance, order flow, price formation, short-horizon
predictability, latency, and transaction costs (simulated, never live).

* No API keys, no paid data, **no live trading**.
* Raw data is **never** committed (third-party licence); you download it yourself.
* Strict leakage control: capture-clock decisions, causal cleaning, point-in-time
  features, purged chronological splits, non-overlapping evaluation.
* Every published number is produced by the code in this repo; see
  [docs/results-phase1.md](docs/results-phase1.md), [phase 2](docs/results-phase2.md),
  [phase 3](docs/results-phase3.md), [phase 4](docs/results-phase4.md), [phase 5](docs/results-phase5.md),
  [phase 6](docs/results-phase6.md), [phase 7](docs/results-phase7.md), [phase 8](docs/results-phase8.md),
  [phase 9](docs/results-phase9.md), [phase 10](docs/results-phase10.md),
  [phase 11](docs/results-phase11.md), [phase 12](docs/results-phase12.md),
  [phase 13](docs/results-phase13.md), [phase 14](docs/results-phase14.md) and
  [phase 15](docs/results-phase15.md), including the hypotheses that were
  **not** supported.

**Status: Phase 15 complete.** What the fifteen phases established, what was
overturned and what is untested: [docs/synthesis.md](docs/synthesis.md). Phase 1: data pipeline and descriptive/univariate
analysis on one day. Phase 2: trades, trade-flow imbalance, Stoikov micro-price,
ridge models with bootstrap CIs, cost break-even, tick-by-tick vs conflated feeds.
Phase 3: a 10-day tick-by-tick futures panel, walk-forward ridge vs
gradient-boosted trees across days, and a queue-position-aware passive-order
simulator (fill rates, markouts, queue position, OBI conditioning, latency).
Phase 4: a cross-section of nine USD-M perpetuals by relative tick size
(predictability, queues, maker markouts), imbalance vs queue length in fill
quality, and the trade-id gaps of the Binance archives.
Phase 5: queue priority from top-of-book data. Orders that react to new and
revealed touch levels are compared with random-time orders, across latencies
of 1–50 ms.
Phase 6: spot vs perpetual. Which market's trades move first (exchange clocks,
10 ms and 1 ms), whether spot trades help forecast the perpetual once their
publication delay is accounted for, and whether spot flow tells a passive
perpetual order which side to avoid.
Phase 7: a simulated two-sided quoter at the touch, with an inventory limit,
order and cancel latency and delayed own-fill feedback. Where its loss comes
from, and whether withdrawing the quote that the 100 ms forecast says will be
picked off reduces it.
Phase 8: neural networks on the recent history of the book (an MLP and a causal
temporal CNN, in JAX on CPU) against ridge regression and gradient-boosted
trees on hand-built features, and whether a more accurate forecast changes the
Phase 7 result.
Phase 9: learning curves. The same models trained on 1 to 16 days before each
test day, on 24 consecutive days of four perpetuals.
Phase 10: the age of the training data, with its amount fixed (four days
ending 1 to 13 days before the test day), and Phase 8 refitted with every
process on one core.
Phase 11: the same 16 training days with each day weighted by recency
(half-lives of 2, 4 and 8 days), against equal weights and against the most
recent days alone.
Phase 12: Phase 11's CNN refitted with nine seeds instead of three, to measure
how much of its verdict is the draw of random seeds.
Phase 13: Phase 8's CNN verdicts against ridge and the trees re-judged with
nine seeds.
Phase 14: a one-shot confirmation. The frozen Phase 8 job was run once on ten
days that no phase had used (the 4th of each month).
Phase 15: a second one-shot test. 16 training days, weighted by recency or
equally, against 2 days, run once on two untouched 20-day blocks of four
perpetuals.
No further phase is started. See [docs/research-plan.md](docs/research-plan.md).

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

### Phase 3

```bash
python scripts/run_phase3.py            # first run downloads ~1.9 GB (20 zip files) and builds a ~0.9 GB cache
python scripts/run_phase3.py --rebuild  # rebuild the per-day cache from the raw files
```

Downloads USD-M futures `bookTicker` and `trades` for BTCUSDT on the first day of
each month, 2023-06-01 … 2024-03-01, from `https://data.binance.vision`
(SHA-256 verified). Measured in our container: peak RAM 7.75 GB while building
the largest day (2024-03-01, 38 M book updates); ~12 min for `--rebuild` with
the raw files present; ~4.5 min when the per-day cache exists (walk-forward and
tables only). Download time not included. Outputs go to `reports/phase3/`; two
consecutive runs produce byte-identical CSV files.

### Phase 4

```bash
python scripts/run_phase4.py            # first run downloads ~7.4 GB (270 zip files) and builds a ~4.6 GB cache
```

BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT, DOGEUSDT, ADAUSDT, LTCUSDT,
LINKUSDT: USD-M `bookTicker`, `trades` and `aggTrades` on the ten Phase 3 days
(SHA-256 verified). Measured in our container: peak RAM 8.1 GB (building
BTCUSDT 2024-03-01); ≈ 40 min for the first run in our container (the
BTCUSDT bookTicker/trades files were already downloaded; download time depends
on bandwidth); ≈ 3.5 min when the cache exists. Outputs go to `reports/phase4/`; re-running from
the cache reproduces the CSV files byte for byte.

### Phase 5

```bash
python scripts/run_phase5.py            # uses the Phase 4 raw files; builds a ~3.4 GB simulation cache
```

No new downloads: the same 9 symbols × 10 days of `bookTicker` and `trades` as
Phase 4. Measured in our container: ≈ 39 min for the first run, ≈ 1.3 min when
the cache exists. Peak RAM 8.3 GB, measured on the heaviest symbol-day (SOLUSDT
2023-11-01, 4.1 M orders × 9 runs). Outputs go to `reports/phase5/`; re-running from the
cache reproduces the CSV files byte for byte.

### Phase 6

```bash
python scripts/run_phase6.py            # spot trades + Phase 4 cache; builds the Phase 4 cache if missing
```

Downloads spot `trades` for the nine USDT pairs on the same ten days, plus
BTCFDUSD from 2023-09-01: 97 files, ≈ 640 MB, each checked against its
SHA-256. It reuses the Phase 4 raw files and its 100 ms feature cache. Measured
in our container: ≈ 48 min for the first run, ≈ 36 min when the per-day
caches (≈ 530 MB in `data/processed/phase6/`) exist. Peak RAM 6.9 GB. Outputs
go to `reports/phase6/`; re-running reproduces the CSV files byte for byte.

### Phase 7

```bash
python scripts/run_phase7.py            # uses the Phase 4 raw files and grid cache; builds them if missing
```

No new downloads. Measured in our container: ≈ 50 min for the first run with
the Phase 4 cache in place (up to 30 quoting runs and 6 exploratory ones per
symbol-day, plus a schedule-mode check against the Phase 4 simulator on every
symbol-day), ≈ 5 s when the per-day caches (≈ 630 MB in
`data/processed/phase7/`) exist. Peak RAM 8.5 GB. Outputs go to
`reports/phase7/`; re-running reproduces the CSV files byte for byte.

### Phase 8

```bash
pip install -e ".[deep]"                               # JAX and optax (CPU)
python scripts/run_phase8.py --stage fit --jobs 4      # all models, 72 symbol-days
python scripts/run_phase8.py --stage econ              # Phase 7 quoter with each forecast
python scripts/run_phase8.py --stage report            # checks, tables, hypotheses, figures
python scripts/run_phase8.py --stage repro             # optional: refit two symbol-days, compare bit for bit
```

No new downloads; uses the Phase 4 raw files and grid cache. Every process pins
BLAS, OpenMP and numba to one thread, and `--jobs` runs symbol-days in parallel
processes. JAX is not pinned: XLA uses one thread per core the process can use,
so the CNN results are bit-identical only on a machine with the same number of
cores (4 here). `--one-core` (Phase 10) pins every process to one core and
writes to a separate cache and `reports/phase10/phase8_one_core/`. Refitted
that way, only the CNN changes, and H36 is no longer supported (6 of 9). See
[results-phase8.md](docs/results-phase8.md), Sections G and I. Measured in
our container (4 cores): the fit stage takes ≈ 5.7 min per symbol-day (≈ 2 h
with `--jobs 4`, 2–3 GB RAM per process); the quoting stage 40–110 s per BTC symbol-day with up to 8.1 GB
RAM (BTCUSDT 2024-03-01: run it alone); the report ≈ 3 min. Caches: ≈ 200 MB in
`data/processed/phase8/`. Outputs go to `reports/phase8/`; re-running the
report reproduces the CSV files byte for byte, and the `repro` stage
reproduces the cached predictions bit for bit.

### Phase 9

```bash
pip install -e ".[deep]"
python scripts/run_phase9.py --stage data --jobs 2               # 4 symbols x 24 days, download + grid
python scripts/run_phase9.py --stage fit --jobs 4 --mem-gb 13.5  # 160 jobs, one core each
python scripts/run_phase9.py --stage report                      # learning curves, hypotheses, figures
python scripts/run_phase9.py --stage repro                       # optional: refit two jobs, compare bit for bit
python scripts/run_phase9.py --stage phase8-one-core             # optional, exploratory: Phase 8 on one core
```

Downloads 192 files (8.3 GB) from data.binance.vision (no API key, checksums
verified) into the git-ignored `data/`. The grid cache takes another 4.6 GB in
`data/processed/phase9/`. Every fit process is pinned to one CPU core before JAX
loads, so XLA runs one thread. The results therefore do not depend on the
machine's core count, given the same library versions and CPU type. `--jobs`
runs jobs in parallel, one per core, within the memory budget `--mem-gb`.
Measured in our container (4 cores, 16 GB):

* the fit stage takes 25 CPU-hours (≈ 6.5 h with `--jobs 4`);
* a job takes a median of 3 min (1 training day) to 21 min (16 days), with
  at most 3.9 GB RAM;
* the report takes 15 s.

Each job is cached when it finishes, so an interrupted fit stage resumes where
it stopped. `phase8-one-core` needs the Phase 4 grids and Phase 8's cached
results. Outputs go to `reports/phase9/`.

### Phase 10

```bash
pip install -e ".[deep]"
python scripts/run_phase9.py --stage data --jobs 2               # Phase 9 panel, if not present
python scripts/run_phase9.py --stage fit --windows 4 --jobs 4    # g = 0 (Phase 9's n = 4), if not cached
python scripts/run_phase10.py --stage check                      # new code path = Phase 9 n = 4, bit for bit
python scripts/run_phase10.py --stage fit --jobs 4               # Part A: 96 jobs, one core each
python scripts/run_phase8.py --one-core --stage fit --jobs 4     # Part B: Phase 8 on one core
python scripts/run_phase8.py --one-core --stage econ
python scripts/run_phase8.py --one-core --stage report
python scripts/run_phase10.py --stage report                     # tables, hypotheses, figures, Part B comparison
python scripts/run_phase10.py --stage repro                      # optional: refit two jobs, compare bit for bit
python scripts/run_phase8.py --one-core --stage repro            # optional: Phase 8's refit check on one core
```

No new downloads: Part A uses the Phase 9 panel, Part B the Phase 4 files.
Every fit process is pinned to one CPU core. Measured in our container
(4 cores, 16 GB):

* Part A takes 9.6 CPU-hours (≈ 2.5 h with `--jobs 4`), at most 2.5 GB per
  job;
* Part B's fit stage takes at most 6.6 CPU-hours (≈ 1.7 h with `--jobs 4`),
  its quoting stage 29 min in one process, and its report 4 min;
* the Phase 10 report takes a few seconds and reproduces its files byte for
  byte.

The Phase 10 report compares the one-core run with the published Phase 8 run
if `reports/phase10/phase8_one_core/` exists. Outputs go to `reports/phase10/`.

### Phase 11

```bash
pip install -e ".[deep]"
python scripts/run_phase9.py --stage data --jobs 2                        # Phase 9 panel, if not present
python scripts/run_phase9.py --stage fit --windows 4 8 16 --jobs 3        # n = 4, 8, 16, if not cached
python scripts/run_phase11.py --stage check                               # equal weights through the weighted path
python scripts/run_phase11.py --stage fit --jobs 4 --mem-gb 13.5          # 128 jobs, one core each
python scripts/run_phase11.py --stage report                              # tables, hypotheses, figures
python scripts/run_phase11.py --stage repro                               # optional: refit two jobs, compare bit for bit
```

No new downloads: it uses the Phase 9 panel and Phase 9's cached n = 4, 8 and
16 jobs. Every fit process is pinned to one CPU core. Measured in our
container (4 cores, 16 GB):

* the fit stage takes 39.6 CPU-hours (≈ 13.7 h with three jobs at a time,
  which is what `--mem-gb 13.5` allows): 32 equal-weight jobs without the CNN
  (a median of 4 min each) and 96 weighted jobs (a median of 22 min each), at
  most 3.9 GB per job;
* the report takes 5 s and reproduces its files byte for byte.

Outputs go to `reports/phase11/`.

### Phase 12

```bash
pip install -e ".[deep]"
# needs the Phase 9 panel and cached jobs, and Phase 11's cached H = 4 jobs (see above)
python scripts/run_phase12.py --stage check                               # networks-only path vs Phase 11, one job
python scripts/run_phase12.py --stage fit --jobs 4 --mem-gb 13.5          # 64 jobs, CNN with 9 seeds, one core each
python scripts/run_phase12.py --stage report                              # ensembles, hypotheses, figure
python scripts/run_phase12.py --stage repro                               # optional: refit one job, compare bit for bit
```

Measured in our container (4 cores, 16 GB): the fit stage takes 67.2
CPU-hours (a median of 60 min per job, at most 3.9 GB each; about 24 h with
three jobs at a time) and stores 5.5 GB of test predictions in the
git-ignored `data/processed/phase12/`. The report takes a few minutes.
Outputs go to `reports/phase12/`.

### Phase 13

```bash
pip install -e ".[deep]"
# needs the Phase 4 grids and Phase 10's one-core cache of Phase 8 (data/processed/phase8_one_core/),
# and for Part B the Phase 12 predictions and Phase 11's cached GBM jobs (see above)
python scripts/run_phase13.py --stage check                               # networks-only path vs Phase 10, one job
python scripts/run_phase13.py --stage fit --jobs 4 --mem-gb 13.5          # 72 jobs, CNN with 9 seeds, one core each
python scripts/run_phase13.py --stage report                              # ensembles, hypotheses, Part B, figure
python scripts/run_phase13.py --stage repro                               # optional: refit one job, compare bit for bit
```

Measured in our container (4 cores, 16 GB): the fit stage takes 13.1
CPU-hours (a median of 11 min per job, at most 2.4 GB each; about 3 h 20 min
with four jobs at a time) and stores 6.2 GB of test predictions in the
git-ignored `data/processed/phase13/`. Outputs go to `reports/phase13/`.

### Phase 14

```bash
pip install -e ".[deep]"
python scripts/run_phase14.py --stage check                               # frozen job on old data vs Phases 10 and 13
python scripts/run_phase14.py --stage data --jobs 3 --mem-gb 13.5         # download + grid the 4th of each month, 9 contracts
python scripts/run_phase14.py --stage fit --jobs 4 --mem-gb 13.5          # 72 jobs, ridge, GBM, CNN with 9 seeds, one core each
python scripts/run_phase14.py --stage report                              # pooled statistic, hypotheses, tables, figure
python scripts/run_phase14.py --stage repro                               # optional: refit one job, compare bit for bit
```

Measured in our container (4 cores, 16 GB): the data stage downloads 90
symbol-days and writes 4.1 GB of grids to the git-ignored
`data/processed/phase14/`. The fit stage takes 14.2 CPU-hours (a median of
11.5 min per job, at most 2.4 GB each; about 3 h 40 min with four jobs at a
time) and stores only sufficient statistics of the test predictions. The old-day
comparison in the report needs Phase 13's predictions and Phase 10's one-core
cache. Outputs go to `reports/phase14/`.

### Phase 15

```bash
pip install -e ".[deep]"
python scripts/run_phase15.py --stage oldref --jobs 3                     # 2-day job with 9 seeds on Phase 9's test days
python scripts/run_phase15.py --stage check --configs eq                  # 16-day paths vs Phases 11 and 12
python scripts/run_phase15.py --stage check --configs h4
python scripts/run_phase15.py --stage data --jobs 2 --mem-gb 13.5         # two 20-day blocks, 4 contracts (grid BTCUSDT alone)
python scripts/run_phase15.py --stage fit --jobs 3 --mem-gb 13.5          # 96 jobs: 3 configurations, CNN with 9 seeds, one core each
python scripts/run_phase15.py --stage report                              # pooled statistic, block rule, hypotheses, tables, figure
python scripts/run_phase15.py --stage repro                               # optional: refit one job, compare bit for bit
```

Measured in our container (4 cores, 16 GB): the data stage writes 7.4 GB of
grids to the git-ignored `data/processed/phase15/` and deletes the raw zips.
Gridding one BTCUSDT day of February 2024 needs up to 9 GB, so grid
BTCUSDT on its own (`--symbols BTCUSDT --jobs 1`). The fit stage takes
75.6 CPU-hours (medians of 12 min for a 2-day job and about an hour for a
16-day job, at most 3.9 GB each; about 31 h with three jobs at a time). The
old-day reference needs Phase 9's, 11's and 12's caches. Outputs go to
`reports/phase15/`.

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
  panel.py      per-day futures panel: load, clean, features on both clocks, grid, labels
  lobsim.py     queue-position-aware L1 passive-order simulator (numba) and markouts
  ticks.py      tick-size inference from quoted prices
  xsection.py   exact permutation Spearman, markout regressions (Phase 4)
  levels.py     new / revealed touch-level events (Phase 5)
  leadlag.py    binned previous-tick returns, cross-correlation, lead-lag ratio (Phase 6)
  spot.py       spot-trade features with an availability delay (Phase 6)
  mm.py         two-sided quoting engine with latency, inventory limit and PnL decomposition (Phase 7)
  deep.py       causal book-history windows, window ridge, MLP and temporal CNN in JAX (Phase 8)
scripts/run_phase1.py   Phase 1 pipeline
scripts/run_phase2.py   Phase 2 pipeline
scripts/run_phase3.py   Phase 3 pipeline (10-day panel, walk-forward, passive-fill study)
scripts/run_phase4.py   Phase 4 pipeline (9-symbol cross-section, markout regressions, trade-id gaps)
scripts/run_phase5.py   Phase 5 pipeline (new / revealed levels vs random orders, latency race)
scripts/run_phase6.py   Phase 6 pipeline (spot vs perpetual: lead-lag, spot features, maker filter)
scripts/run_phase7.py   Phase 7 pipeline (two-sided quoting: PnL decomposition, forecast filter, latency)
scripts/run_phase8.py   Phase 8 pipeline (neural networks vs ridge and trees, forecast filter by model)
scripts/run_phase9.py   Phase 9 pipeline (learning curves over 1-16 training days)
scripts/run_phase10.py  Phase 10 pipeline (age of the training data; Phase 8 on one core)
scripts/run_phase11.py  Phase 11 pipeline (recency-weighted training days)
scripts/run_phase12.py  Phase 12 pipeline (CNN verdicts against the seed draw)
scripts/run_phase13.py  Phase 13 pipeline (Phase 8's CNN verdicts with nine seeds)
scripts/run_phase14.py  Phase 14 pipeline (one-shot confirmation on untouched days)
scripts/run_phase15.py  Phase 15 pipeline (16 recency-weighted training days on untouched blocks)
tests/                  pytest suite (incl. causality / no-look-ahead tests)
docs/                   research plan, data source notes, results, issue list
reports/phase*/         generated figures and aggregate tables (no raw data)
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

## Phase 3 headline (10 days, BTCUSDT perpetual, tick-by-tick top of book)

* OBI and OFI predict the next 100 ms – 5 s mid return on **every** one of 10 days.
* Walk-forward across days: OOS R² 0.03–0.06. Gradient-boosted trees beat
  ridge by ≈ 0.016–0.019 R² at ≤ 1 s, consistently across days (we had predicted
  they would not). Trade-flow imbalance adds 0.014 R² at 100 ms and nothing
  beyond, far below Phase 2's conflated-feed estimate.
* Simulated passive orders at the touch lose **0.6–0.7 bps within 1 s** of a fill
  (adverse selection), against a half spread of only ≈ 0.01–0.02 bps. Fills behind
  long queues are worse.
* Quoting only on the side order-book imbalance favours makes fills **worse**,
  not better (pre-registered hypothesis reversed). Longer queues explain only
  part of this; see Phase 4.
* Break-even requires a maker **rebate** of ≥ ~0.5 bps per fill in every tested
  subset. Latency of 1 → 50 ms changes markouts by only ≈ 0.01–0.02 bps.

Details: [docs/results-phase3.md](docs/results-phase3.md).

## Phase 4 headline (9 perpetuals, relative tick 0.03–2.8 bps)

Two of the five pre-registered hypotheses failed outright (both reversed) and three held only in part:

* Imbalance is **not** more predictive for larger-tick contracts. At 100 ms it
  is the reverse (BTC and ETH are the most predictable; Spearman −0.65 across
  symbols). At 5 s the large-tick contracts catch up.
* Passive fills are **worse**, not better, for larger-tick contracts: the 1 s
  markout runs from −0.6 bps (BTC) to −1.3 bps (ADA), although ADA's half spread
  is 1.4 bps. Joining the back of a long large-tick queue gets filled mostly when
  the level breaks. Even short-queue fills lose money on every symbol.
* Holding queue length fixed, quoting on the imbalance-favoured side helps on the
  larger-tick contracts but still hurts on BTC and ETH. This corrects a Phase 3
  interpretation.
* About 0.02% of trade ids are missing from the `trades` archive. Fewer than half
  lie inside `aggTrades` ranges, but both archives agree exactly on volume, so the
  gaps carry no visible volume. Using `aggTrades` changes nothing material.

Details: [docs/results-phase4.md](docs/results-phase4.md).

## Phase 5 headline (queue priority from top of book, same panel)

Two of four pre-registered hypotheses held; one failed and one was reversed.

* Orders sent when a **new price level** appears at the touch beat random-time
  orders on every contract: +0.08 (BTC) to +0.57 bps (ADA) at 1 s. On BTC and ETH
  orders that join a **revealed** (older) level do just as well, so there the
  gain comes from posting just after a touch move, not from the new level.
* They still lose money: −0.55 to −0.76 bps at 1 s on every large-tick contract,
  where we had predicted a profit. Fills that capture the half spread while the
  level stands are followed by a larger adverse move within a second.
* A participant who reacts to the public feed is far from first: at 1 ms it
  already joins behind a queue 2–9× the size that created the level, and on BTC
  44% of new levels are no longer the touch when it arrives. Latency costs
  new-level orders 0.13–0.36 bps from 1 to 50 ms, about ten times as much as
  random orders.
* Revealed-level orders do **better** than random orders, not worse (reversed).

Details: [docs/results-phase5.md](docs/results-phase5.md).

## Phase 6 headline (spot vs perpetual, same panel)

One of four pre-registered hypotheses held.

* On exchange clocks the **perpetual moves first** on seven of nine contracts
  (log lead-lag ratio +0.6 to +1.4). On BNB and ADA neither leads, and ADA's
  spot *trades* come first. At 1 ms resolution, signed volume has a
  perpetual-first peak at +6 to +8 ms. Seven contracts also have a spot-first
  peak at −7 to −9 ms. From 2023-12 the peaks sat at +3 to +5 and −5 to −7 ms,
  on all contracts at once (exploratory).
* Spot trades help forecast the perpetual's 100 ms return only if they are seen
  almost immediately. The R² gain is positive on all nine contracts with no
  delay, on five of nine at 10 ms, and close to zero by 50 ms.
* Spot flow says little that the perpetual has not already priced. Its
  correlation with the perpetual's same-window move is 0.10–0.38, and with the
  next window's 0.03–0.06.
* Passive perpetual orders that lean against the recent spot flow lose more on
  five contracts but **less** on BTC and ETH. That reversal goes away once queue
  length and imbalance are held fixed (exploratory).

Details: [docs/results-phase6.md](docs/results-phase6.md).

## Phase 7 headline (two-sided quoting, simulated)

Four of five pre-registered hypotheses held. The one that failed is the one
that would have helped.

* A quoter that always sits at the touch on both sides (inventory limit 5
  units, 5 ms latency) loses 0.58–1.09 bps per fill before fees on every
  contract, under both queue models. It captures 0.02 (BTC) to 1.4 (ADA) bps of
  spread per fill and gives back more than that to adverse selection within
  one second. 67–100% of the loss happens in that first second.
* Withdrawing the quote that the 100 ms forecast says will be picked off does
  **not** improve PnL per fill on any contract. It is significantly worse on 6
  of 9 (pessimistic queue model) and 4 of 9 (proportional). It loses less per
  day only because it trades 39–64% less.
* Exploratory: the damage comes from cancelling. If the filter only stops new
  quotes and leaves resting orders in place, the deterioration disappears, but
  the result is still no better than quoting all the time. A filter that knew
  the realised move would gain 0.1–0.4 bps per fill and still lose.
* Going from 1 to 50 ms latency costs 0.02–0.10 bps per fill and 14–46% of the
  fills. Because fills are learnt one round trip late, inventory overshoots the
  limit.

Details: [docs/results-phase7.md](docs/results-phase7.md).

## Phase 8 headline (neural networks vs trees, 100 ms horizon)

Five of six pre-registered hypotheses held. The one that failed was the one
saying a linear model gains from seeing the history.

* Gradient-boosted trees on 8 hand-built features beat ridge on all nine
  contracts, by 1.0–2.9 percentage points of out-of-sample R² (1.5–3.0 times
  ridge's R²).
* A small causal CNN on the last 3.2 s of the book (32 steps of 100 ms,
  three seeds averaged) beats ridge on 7 of 9 contracts. This is fragile:
  refitted with XLA on one thread instead of four (Phase 10), it does so on 6,
  and with nine seeds (Phase 13) still on 6.
  It beats the trees on none and is significantly worse on 7. An MLP on the same inputs beats ridge on
  1 of 9. Ridge on the same 258 history inputs beats ridge on the 8 summary
  features on none, with the pre-registered penalty grid or a wider one.
* All gains fade with the horizon: at 5 s the trees beat ridge on 1 of 9
  contracts and no other model beats it on any.
* A more accurate forecast does not rescue Phase 7's quote filter. With the
  CNN, the trees or ridge, withdrawing the quote predicted to be picked off
  improves PnL per fill on no contract and is significantly worse on 4–6 of 9.
* Single network seeds are noisy: at 100 ms a single MLP seed has negative test
  R² on 32% of symbol-days. The three-seed average beats the best single seed on
  82–99% of them.

Details: [docs/results-phase8.md](docs/results-phase8.md).

## Phase 9 headline (how much history the forecasters need, 100 ms)

All five pre-registered hypotheses held. Four contracts, 8 test days each
(2023-11-23 … 2023-11-30), each model trained on the n = 1, 2, 4, 8 or 16 days
before the test day.

* Going from 2 to 16 training days helps the trees on 4 of 4 contracts
  (+0.2 to +1.5 percentage points of R²). It helps the CNN on 3 of 4
  (+0.8 to +2.4 pp). It helps ridge on 1 of 4.
* The CNN gains 1.6–2.2 times as much as the trees. With 2 days it is
  significantly worse than the trees on all four contracts. With 16 days the
  two are indistinguishable everywhere (−0.3 to +0.15 pp). It does not overtake
  them.
* Most of the gain comes by 8 days. From 8 to 16 days nothing improves at
  100 ms except the trees on BTC. At 500 ms to 1 s, 16 days are worse than 8 on
  several contracts. One day of history is worse than two for both non-linear
  models.
* History matters mainly at 100 ms. At 500 ms to 5 s the learning curves are
  flat.
* Found on the way: Phase 8's networks had run with 4 XLA threads, not 1.
  Refitted on one core, Phase 8's MLP is bit-identical. Its CNN is not: on one
  of two symbol-days its R² moved by 1 pp. Phase 9 pins every fit to one core,
  and Phase 8's documentation is corrected
  ([results-phase8.md](docs/results-phase8.md), Section G).

Details: [docs/results-phase9.md](docs/results-phase9.md).

## Phase 10 headline (older training data, and Phase 8 on one core)

Part A: all three pre-registered hypotheses held. Same four contracts and
8 test days as Phase 9. Each model was trained on four consecutive days,
ending 1, 5, 9 or 13 days before the test day; validation and test rows were
the same for every age.

* Older data are worse data for the non-linear models. Trained on days 13–16
  before the test day instead of days 1–4, the trees lose 0.3–1.2 percentage
  points of R² on 3 of 4 contracts (8–24% of their R²) and the CNN 1.0–1.4 pp
  on 4 of 4 (21–48%). Ridge on 8 summary features shows no significant loss
  on any (0 of 4).
* The loss grows with age (days 13–16 are worse than days 5–8 on 4 of 4 for
  both models), and it is not limited to 100 ms.
* The CNN's edge over the trees at 500 ms and 5 s on fresh data (3 of 4
  contracts) shrinks to 1 of 4 on old data. Trees fitted on older data stop
  after far fewer boosting iterations (median 123 → 24.5).

Part B: Phase 8 refitted with every process on one core.

* Ridge, trees and the MLP are bit-identical on all 72 symbol-days. The CNN
  changes on every one, by a median of 0.07 pp of R² per day.
* That is enough to flip one verdict. **H36 (the CNN beats ridge on ≥ 7 of 9
  contracts) drops to 6 of 9 and is now marked fragile.** H37 (the CNN does not
  beat the trees) and H40 (no forecast rescues the quote filter) are unchanged.

Details: [docs/results-phase10.md](docs/results-phase10.md).

## Phase 11 headline (recency-weighted training days, 100 ms)

All three pre-registered hypotheses held; one of them is fragile. Same four
contracts, 8 test days and 16 training days as Phase 9, with each training day
weighted 2^(−age/H) and compared with equal weights through the same code path.

* With a half-life of 4 days, the trees gain 0.19–0.42 percentage points of
  R² on 3 of 4 contracts (5–7% of their R²), whichever test day is left out.
* The CNN gains 0.28–0.52 pp on 3 of 4 (5–15%). Its point estimate is
  positive on all 4 contracts at all four horizons, but the count of 3 of 4
  drops to 1–2 when any test day but the first is left out, so it is marked
  fragile. (Phase 12: with nine seeds it is robust; see below.)
* Ridge on 8 summary features gains on none (0 of 4). Ridge on the raw
  32-step window gains a little on 1–3 of 4 at every horizon.
* Keeping the old days at a low weight also beats dropping them: at 100 ms,
  H = 4 beats the 8 most recent days alone on 4 of 4 contracts for the trees
  and 3 of 4 for the CNN. The CNN's gap to the trees is unchanged.

Details: [docs/results-phase11.md](docs/results-phase11.md).

## Phase 12 headline (nine CNN seeds, 100 ms)

Both pre-registered hypotheses held. Phase 11's CNN jobs were refitted with
seeds 0–8; seeds 0–2 reproduce the published networks bit for bit on all 64
jobs.

* The CNN's recency gain (H = 4 against equal weights) replicates on two new
  three-seed ensembles, seeds 3-5 and 6-8: CI > 0 on 3 of 4 contracts each,
  the same three (SOL, LTC, ADA), with gains within 0.07 pp of the published
  ones.
* With nine seeds it is 0.29–0.45 pp on those three contracts, and the count
  stays at 3 of 4 whichever test day is left out. BTC gains 0.11 pp, with an
  interval that includes zero.
* Of the 84 three-seed ensembles from the nine seeds, 80 give 3 of 4. The
  published seeds 0-2 is the only one that drops to 1 of 4 when a test day
  is left out: Phase 11's fragility was the seed draw, not the effect.
* A single seed's R² on a day varies by 0.44 pp across seeds at 100 ms, as
  much as the effect; three seeds cut that to 0.16 pp. Nine seeds add about
  0.2 pp of R² over three.

Details: [docs/results-phase12.md](docs/results-phase12.md).

## Phase 13 headline (Phase 8's CNN with nine seeds, 100 ms)

One of three pre-registered hypotheses held. Phase 8's CNN jobs were refitted
with seeds 0–8 on one core; seeds 0–2 reproduce Phase 10's one-core networks
bit for bit on all 72 jobs.

* Against ridge, the nine-seed CNN has CI > 0 on 6 of 9 contracts, not the
  7 that Phase 8's H36 required (H55 not supported). ADA's gain rises to
  +1.61 pp but its interval is [−0.22, +3.43]. Leaving out one test day can
  drop the count to 5 (H56 not supported).
* Of the 84 three-seed ensembles from the nine seeds, only 2 reach 7 of 9;
  most give 4–6. Phase 8's published "7 of 9" was a lucky draw. The CNN
  beats ridge with every named ensemble on ETH, XRP, DOGE and LINK.
* Against the trees, the nine-seed CNN wins on 0 of 9 (H57 supported) and is
  significantly worse on 5 of 9, down from 7 with three seeds.
* The CNN's edge over ridge is an ensembling effect: a single seed's mean R²
  at 100 ms (1.78%) is below ridge's (1.90%); three seeds give 2.66% and nine
  2.96%.
* On Phase 11's 16-day panel (no new fit), the nine-seed CNN is level with or
  better than the trees: CI > 0 on 1 of 4 contracts at 100 ms and 4 of 4 at
  500 ms, CI < 0 on none.

Details: [docs/results-phase13.md](docs/results-phase13.md).

## Phase 14 headline (one-shot confirmation on untouched days, 100 ms)

Five of six pre-registered hypotheses held. The frozen Phase 8 job (ridge,
trees, nine-seed CNN, one core) was run once on 8 test days no phase had used
(the 4th of each month, 2023-08 … 2024-03), and judged by the average effect
across the nine contracts, with an interval that includes day and seed noise.

* The ranking replicates at about its old size: GBM − ridge +1.74 pp
  [+1.28, +2.19], CNN − ridge +1.09 [+0.65, +1.52], GBM − CNN +0.65
  [+0.32, +0.99]. On the old days these were +1.85, +1.06 and +0.79. None of
  the new − old differences is distinguishable from zero (H58, H60–H63
  supported).
* The CNN beats ridge on 6 of 9 contracts, short of Phase 8's 7 (H59 not
  supported, as predicted). The misses are BNB, SOL and XRP; on the old days
  they were ADA, BTC and SOL.
* No single CNN seed beats ridge at 100 ms (8 of 9 have a negative pooled
  mean); every three-seed ensemble does.
* The trees lead the CNN only at 100 ms; at 500 ms and 1 s they are level.
* The days lie within the same ten months as the old ones (the free
  tick-level archive ends on 2024-03-30), so this says nothing about later
  regimes.

Details: [docs/results-phase14.md](docs/results-phase14.md).

## Phase 15 headline (longer training on untouched days)

Seven of nine pre-registered hypotheses held. Three frozen configurations
(2 training days; 16 days with equal weights; 16 days with a 4-day
half-life) were run once on 8 test days in two untouched blocks (July 2023,
February 2024) for four perpetuals.

* Training on 16 days instead of 2 replicates: at 100 ms +0.62 pp
  [+0.53, +0.72] for the trees (old +0.86) and +1.49 pp [+1.28, +1.71] for
  the nine-seed CNN (old +1.46). The CNN gains more (H64–H66, H70, H71
  supported).
* Weighting recent days more does **not** replicate: H=4 − equal is
  −0.03 pp for the trees and −0.07 pp for the CNN, both intervals
  including zero and both negative in each block (H67, H68 not supported).
  Equal weights do as well.
* With 16 days the CNN beats the trees at 500 ms, +1.01 pp [+0.72, +1.29],
  on all four contracts (H69, H72 supported). At 100 ms it leads by
  +0.48 pp, mostly on BTCUSDT; with 2 days the trees lead (−0.39 pp).
* Much of the 100 ms gain from longer training is on BTCUSDT. Both blocks
  lie in the same ten months as every earlier phase.

Details: [docs/results-phase15.md](docs/results-phase15.md).
Open questions: [docs/implementation-plan.md](docs/implementation-plan.md).

## Data licence

Market data © Tardis.dev / Binance, subject to their terms. This repository
contains only code and aggregate statistics/figures. See
[docs/data-source.md](docs/data-source.md).

## Licence

Code: MIT (see `LICENSE`).

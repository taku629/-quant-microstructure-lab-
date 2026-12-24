# Data sources

Two free, key-less sources are used: Tardis.dev free CSV samples (Phase 1+) and
the Binance public data archive (Phase 2+, see the second half of this page).

# 1. Tardis.dev free CSV datasets

Checked on 2026-12-03/04 from this project's build environment.

## Availability (verified)

* Endpoint: `https://datasets.tardis.dev/v1/{exchange}/{data_type}/{YYYY}/{MM}/{DD}/{symbol}.csv.gz`
* Documentation (<https://docs.tardis.dev/downloadable-csv-files>): *"Historical
  datasets for the first day of each month are available to download without a
  Data API key."*
* Requesting another day without a key returns HTTP 401 with message
  *"For unauthorized requests, only historical CSV market datasets for the first
  day of each month are available"* (observed for 2024-11-02).
* Successful requests answer HTTP 302 to a signed URL on
  `s3.us-east-1.wasabisys.com`; clients must follow redirects.
* Anonymous access is **rate limited**: we observed HTTP 429 responses and
  `"This account has reached its data transfer limit"` (code 277) responses, which
  appear to be applied per source IP/network. On 2026-12-13 every request from
  this project's environment returned code 277 with `retryAfterSeconds` ≈ 1.08 M
  (≈ 12.5 days). `qml.data.download` retries 429 with back-off; if you get code
  277, wait or use another network.
* **Re-checked on 2026-12-23** (for a later-regime test, implementation-plan
  item 120): every request for `binance-futures` `quotes`, `trades` and
  `book_ticker` on 2024-06-01, 2025-06-01 and 2025-07-01 returned code 277,
  with `retryAfterSeconds` between about 0.2 M and 0.96 M (2.5–11 days),
  varying from request to request. One request first answered 302 and the
  next request for the same file answered 277. The limit seems to apply to
  a shared pool of egress addresses, so it cannot be relied on from this
  environment. A download from another network (e.g. the user's own
  machine) may work. The limit is also intermittent: on the same day one
  file (`binance-futures` `quotes`, BTCUSDT 2024-04-01, 18.4 MB) did
  download, and the next request was refused again.
* **`binance-futures` `quotes` are not tick-by-tick** (BTCUSDT 2024-04-01,
  measured 2026-12-23; the file was deleted after the check). It has
  1,300,451 rows. The gap between consecutive exchange timestamps is at
  least 51 ms, with a median of 52 ms and a 99th percentile of 240 ms. That
  is a ~50 ms snapshot feed, against 9–15 million tick-by-tick
  `bookTicker` updates per BTCUSDT day on data.binance.vision in 2023
  (`reports/phase15/data_summary.csv`). A later-regime test on it would
  change the feed and the period at once. Tardis.dev's `book_ticker` type
  should be the tick-by-tick stream, but it could not be downloaded to
  check (quota).
* `scripts/fetch_tardis_free.py` downloads free files (default:
  `binance-futures` `book_ticker` and `trades`, nine contracts,
  2024-04 … 2026-12). It records each file's SHA-256 in a manifest and
  stops at the first code-277 refusal. Rerun it to resume.

## `quotes` schema (observed in the downloaded file)

| column | type | meaning |
|---|---|---|
| exchange | str | `binance` |
| symbol | str | `BTCUSDT` |
| timestamp | int64 | exchange timestamp, µs since Unix epoch, UTC |
| local_timestamp | int64 | time the message was received by Tardis.dev's collector, µs, UTC |
| ask_amount, ask_price | float | best ask size (BTC) and price (USDT) |
| bid_price, bid_amount | float | best bid price and size |

Per the documentation, row order reflects capture order; for equal timestamps the
row position is the tie-breaker (we keep it as `seq`).

### Empirical properties of 2025-11-01 (measured, see `reports/phase1/run_metadata.json`)

* 664,854 rows; no missing values, duplicates, crossed/locked books, or timestamp
  inversions on either clock.
* `local_timestamp − timestamp`: p50 1.44 ms, p99 2.31 ms, max 203.7 ms, never negative.
* **The feed is conflated at ~100 ms.** Median inter-arrival is 100.06 ms; exchange
  timestamps modulo 100 ms lie between 14.2 and 15.4 ms (1st–99th percentile); ~7.7
  updates/s on average and at most 11 in any 1-second bin. This is consistent with a
  snapshot derived from a 100 ms depth stream rather than tick-by-tick `bookTicker`.
  We have **not** confirmed this with Tardis.dev documentation (open item). It
  implies: OFI is computed between 100 ms snapshots (intermediate events are
  invisible), and sub-100 ms latency effects cannot be measured with this file.
* Spread equals one tick (0.01 USDT ≈ 0.0009 bps) in 99.95% of updates.

## Licence / redistribution

* Tardis.dev data is proprietary and governed by its Terms of Service
  (linked from <https://docs.tardis.dev>). We did not find an explicit grant to
  redistribute the free sample files, so **this repository never commits raw or
  row-level processed data** (`data/` is git-ignored). Users download the data
  themselves.
* Only aggregate statistics and figures derived from the data are published in
  `reports/`, with attribution. If Tardis.dev's terms are found to restrict this,
  those files will be removed (open item: confirm with Tardis.dev).

# 2. Binance public data archive (data.binance.vision)

Checked on 2026-12-13.

* Daily zip files at `https://data.binance.vision/data/{spot|futures/um}/daily/{data_type}/{SYMBOL}/{SYMBOL}-{data_type}-{YYYY-MM-DD}.zip`,
  each with a `.CHECKSUM` file containing its SHA-256. No API key.
  `qml.binance_archive.download` verifies every file against it.
* Every calendar day is available for spot `trades`; USD-M futures `bookTicker`
  exists for older dates only. Every date we requested from 2023-06-01 to
  2024-03-15 was present; 2024-04-01 and later (e.g. 2025-11-01) return 404.
  Earlier dates were not probed systematically.
* **The last USD-M futures `bookTicker` day is 2024-03-30** (bucket listing
  for BTCUSDT, checked 2026-12-23). Later days have futures `trades` and
  `bookDepth`, but `bookDepth` is not a substitute. It holds snapshots
  about every 20–60 s of the cumulative depth within ±1 … ±5% of the price
  (`timestamp, percentage, depth, notional`), with no best bid or ask. It
  cannot support the 100 ms L1 models of Phases 3–15.

## Spot `trades` (no header row)

| column | meaning |
|---|---|
| trade_id | sequential trade id |
| price, qty, quote_qty | price (USDT), base quantity (BTC), quote quantity |
| time | exchange trade time; **microseconds** in the 2025 file (Binance spot archives switched from ms to µs on 2025-01-01, so the loader infers the unit from magnitude) |
| is_buyer_maker | True: buyer was the resting order, so the **seller was the aggressor** |
| is_best_match | always True in our file |

2025-11-01: 1,994,214 trades, ids contiguous, no time inversions. There is **no
capture timestamp**: trades are placed on the decision clock at time + δ
(δ = 5 ms by default, see docs/phase2-plan.md).

## USD-M futures `bookTicker` (header row)

| column | meaning |
|---|---|
| update_id | order-book update id (strictly increasing in our file) |
| best_bid_price, best_bid_qty, best_ask_price, best_ask_qty | top of book |
| transaction_time | matching-engine time, ms |
| event_time | time the event was published, ms |

2023-11-01: 11,724,531 rows (1.1 GB unzipped), not conflated: median
inter-arrival 1 ms; 13,068 exact duplicates removed in cleaning. No capture
timestamp; `event_time` is used as the decision clock (proxy).

Phase 3 panel (first day of each month, 2023-06 … 2024-03; counts per day in
`reports/phase3/daily_summary.csv`):

* 8.6–38.3 M rows/day; median `event_time − transaction_time` 5–6 ms (p99 9–19 ms).
* **Off-tick prices**: up to 277 rows/day have prices that are not multiples of
  the 0.1 tick (e.g. 34417.43 with size 0.001). Dropped by `qml.panel.load_day`.
* Exact duplicate rows: 5.9 k–25 k/day, but 444 k (2024-02-01) and 704 k
  (2024-03-01). Removed in cleaning.

## USD-M futures `trades` (header row)

| column | meaning |
|---|---|
| id | trade id (renamed `trade_id`) |
| price, qty, quote_qty | price (USDT), base quantity (BTC), quote quantity |
| time | exchange trade time, **ms** |
| is_buyer_maker | True: the seller was the aggressor |

Loaded by `qml.binance_archive.load_futures_trades`. In the Phase 3 panel:
1.6–5.0 M trades/day, no duplicate ids, no time inversions, but **id gaps on
every day** (7 to 9,267 missing ids/day, at most 0.4% of trades). On some days
the first trade comes up to 5 s after midnight while the book starts
immediately. No capture timestamp: trades become available at
`time + δ_pub`, with δ_pub the day's median bookTicker publication delay
(an approximation; see docs/phase3-plan.md).

## USD-M futures `aggTrades` (header row)

| column | meaning |
|---|---|
| agg_trade_id | aggregate id (contiguous on every symbol-day we loaded) |
| price, quantity | price and total base quantity of the aggregate |
| first_trade_id, last_trade_id | range of `trades` ids it aggregates (fills of one taker order at one price) |
| transact_time | exchange time, ms |
| is_buyer_maker | True: the seller was the aggressor |

Loaded by `qml.binance_archive.load_futures_aggtrades`. Phase 4 compared the two
archives on 9 symbols × 10 days (`reports/phase4/trade_id_coverage_*.csv`):
0.024% of trade ids are missing from `trades`. Only 43% of those lie inside an
aggTrades id range, but every aggregate's quantity equals the summed quantity
of the `trades` rows in its range. Both archives agree on volume, and the
missing ids carry no visible volume.

## Other USD-M symbols (Phase 4)

`bookTicker`, `trades` and `aggTrades` exist for ETHUSDT, BNBUSDT, SOLUSDT,
XRPUSDT, DOGEUSDT, ADAUSDT, LTCUSDT and LINKUSDT on all ten Phase 3 days. The
archive has no instrument metadata, so tick sizes are inferred from prices
(`qml.ticks`). The inferred tick never changed within a symbol over the ten days.

## Spot pairs (Phase 6)

Spot `trades` for the nine USDT pairs of the same name, on the same ten days
(timestamps in **milliseconds** in 2023–2024), plus BTCFDUSD from 2023-09-01,
its first day in the archive. Loaded by `qml.binance_archive.load_spot_trades`.
Over the 90 symbol-days there are 33,441,759 trades, with no missing values,
duplicate ids, id gaps or time inversions. Every price lies on the inferred
tick grid (`reports/phase6/symbol_day_inputs.csv`).

There is **no spot `bookTicker`** in the archive (HTTP 404 on the dates we
requested), so spot quotes are not available. Spot is observed only through its
trades.

## Terms

Binance publishes these files for public download. We have not found a statement
that explicitly permits redistribution, so the same policy applies as for
Tardis.dev: raw and row-level processed data are never committed; only aggregate
statistics and figures are. Reviewing Binance's terms is an open item.

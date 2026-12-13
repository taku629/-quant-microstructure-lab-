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
  exists for older dates only (found: 2023-11-01, 2024-03-01; 2025-11-01 → 404).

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

## Terms

Binance publishes these files for public download. We have not found a statement
that explicitly permits redistribution, so the same policy applies as for
Tardis.dev: raw and row-level processed data are never committed; only aggregate
statistics and figures are. Reviewing Binance's terms is an open item.

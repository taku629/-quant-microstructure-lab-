# Data source: Tardis.dev free CSV datasets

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
* Anonymous access is **rate limited**: we observed HTTP 429 responses and once a
  `"This account has reached its data transfer limit"` (code 277) response, which
  appears to be applied per source IP. `qml.data.download` retries 429 with
  back-off; if you get code 277, wait or use another network.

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

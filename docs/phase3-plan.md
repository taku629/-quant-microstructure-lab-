# Phase 3 plan

Written before implementation (2026-12-13). Hypotheses are pre-registered here
and reported in [results-phase3.md](results-phase3.md) whether supported or not.

## Why this scope

Phases 1–2 rest on a single conflated spot day. Two weaknesses dominate:

1. **One day.** Nothing was validated across days or regimes. The Tardis.dev
   anonymous quota is still exhausted (code 277, retry ≈ 12.5 days), but
   data.binance.vision publishes **tick-by-tick** USD-M futures `bookTicker`
   plus futures `trades` for every day we probed from 2023-06-01 to 2024-03-15.
2. **No execution model.** Phase 2's cost analysis assumed taker fills at stale
   quotes. Taker fees (≈ 20 bps round trip) dwarf every edge found, so the only
   economically interesting question is whether **passive (maker)** orders can
   capture an edge. That needs a queue-position-aware fill model.

Not in Phase 3: cross-venue analysis, deep models, inventory-managed market
making, anything live or paper-traded.

## Data

| dataset | days | notes |
|---|---|---|
| USD-M futures `bookTicker` BTCUSDT | first day of each month, 2023-06-01 … 2024-03-01 (10 days) | tick-by-tick L1, `transaction_time` and `event_time` (ms) |
| USD-M futures `trades` BTCUSDT | same 10 days | trade time (ms), aggressor flag, header row |

First-of-month days are used for comparability with the Tardis.dev free tier
and to spread the panel over ten months of different regimes (they include
weekends and New Year's Day; reported per day).

## Clocks

* **Exchange clock**: `transaction_time` (book) and trade `time`. Used for the
  matching simulation (queue depletion, fills).
* **Observation clock**: a book update is observable at `event_time`; a trade at
  `time + δ_pub`, where δ_pub is the **median `event_time − transaction_time`
  of that day's bookTicker** (≈ 6 ms on 2023-11-01). This replaces Phase 2's
  assumed δ = 5 ms with a quantity measured on the same feed. The trade and
  book streams may differ, so this is still an approximation (open item).
* Decisions happen on a 100 ms grid on the observation clock. Forecast labels
  are the tick-by-tick mid on the observation clock over (t, t+h], as in
  Phases 1–2. Simulated matching (queue depletion, fills) and markouts use the
  exchange clock.

## Work items

| # | Work item | Question |
|---|---|---|
| P3-1 | Futures trades loader; per-day panel builder (cleaning, features, labels, cache) | — |
| P3-2 | Per-day univariate statistics (OBI, OFI, TFI) on tick data | Are the Phase 1–2 relations stable across 10 days? Was the TFI result a conflation artefact? |
| P3-3 | Walk-forward across days: ridge vs gradient-boosted trees, tuned on the previous day | Does a non-linear model add out-of-sample value? |
| P3-4 | Queue-position-aware passive-order simulator (L1, FIFO), two queue models, latency | — |
| P3-5 | Passive-fill study: fill rates, markouts, adverse selection, queue position, OBI filter, latency | Can resting at the touch earn the spread net of adverse selection and fees? |
| P3-6 | Break-even maker fee | What fee or rebate would make it profitable? |

## Passive-order simulator: rules (fixed before seeing results)

One post-only limit order of negligible size at the touch, **independent orders,
no inventory**. This is a fill-and-markout study, not a strategy backtest.

1. **Decision** at grid time t (observation clock), every 1 s, for bid and ask
   separately. Optionally filtered by OBI observed at t.
2. **Arrival** at exchange time t + L (L = round-trip latency, swept over
   1, 5, 20, 50 ms; default 5 ms). If the touch price at arrival differs from the
   price chosen at t, the order is not placed (counted as "missed").
3. **Queue at join**: we join behind the displayed size at our price (Q₀ = displayed qty).
4. **Queue depletion**, for events strictly after arrival:
   * aggressor trade at our price: Q −= qty; **filled when Q < 0**;
   * aggressor trade through our price (a sell below our bid / buy above our ask): filled;
   * opposite touch moves onto our price (ask ≤ our bid): filled;
   * displayed size at our price falls to D without trades explaining it (cancellations):
     * **pessimistic model**: Q = min(Q, D) (cancellations come from behind us unless impossible);
     * **proportional model**: cancellations are spread uniformly over the queue,
       Q −= cancels · Q / D_expected;
   * our price leaves the touch towards the other side (level emptied): Q = 0.
5. **Expiry**: unfilled orders are cancelled after T_rest = 1 s (exchange time).
   No cancel latency beyond that (the order could fill until T_rest).
6. Trades and book updates with the same millisecond as the arrival are treated
   as happening **before** arrival (they cannot fill us), which is conservative.
7. Our order is assumed not to change other participants' behaviour.

**Markout** of a fill at price P, side s (+1 buy, −1 sell), horizon τ:
m_τ = s · (mid(t_fill + τ) − P) / P, in bps, τ ∈ {100 ms, 1 s, 5 s, 30 s}.
P&L of a round trip that exits at the mid after τ = m_τ − maker fee; with a
taker exit add −(half spread + taker fee). Fees are **parameters**; the
break-even maker fee is reported rather than a P&L at an assumed fee.

## Hypotheses (pre-registered)

* **H10.** OBI and OFI have positive predictive correlation with forward mid
  returns at all horizons on **each** of the 10 days.
* **H11.** On tick-by-tick quotes, TFI adds little beyond OBI+OFI (walk-forward
  ΔR² < 0.01 at every horizon). This would confirm that Phase 2's large 100 ms
  TFI effect was the conflated quote catching up.
* **H12.** Gradient-boosted trees do not beat ridge by more than 0.01 OOS R² at
  any horizon (walk-forward mean over test days).
* **H13.** Unconditional passive fills have negative mean markout at τ ≥ 1 s, net
  of the half spread they capture (adverse selection), under both queue models.
* **H14.** Fills that joined behind a larger queue have worse markouts than fills
  that joined behind a smaller one.
* **H15.** Filtering by OBI (bid only when OBI is high, ask only when low) improves
  markouts, but the break-even maker fee stays below 0 (a rebate is needed) at
  τ = 1 s and 5 s.
* **H16.** Higher latency (1 → 50 ms) lowers fill rates and worsens markouts.

## Evaluation protocol

* **Walk-forward over days**: for test day k (k = 3 … 10), train on days k−2 and
  k−1 except the last 20% of day k−1, which serves as validation for
  hyper-parameters; refit on both full days with the chosen values; test once on
  day k. Report per-day OOS R² and the mean ± s.e. across the 8 test days.
* Univariate and simulator statistics are reported per day. Uncertainty is
  reported across days, since days are far apart in time and roughly
  independent.
* Seeds fixed, model hyper-parameter grids listed in the code, no test-day
  information in any fitted quantity.

## GitHub issue candidates (Phase 3)

1. **data: futures trades loader + 10-day panel builder with cache** — `data`, `phase-3`
2. **eval: per-day stability of OBI/OFI/TFI relations** — `eval`
3. **model: walk-forward ridge vs gradient-boosted trees** — `model`, `leakage`
4. **sim: queue-position-aware passive-order simulator (numba) with unit tests** — `sim`
5. **research: passive-fill markouts, queue position, OBI filter, latency** — `research`
6. **eval: break-even maker fee** — `costs`
7. **data: measure trade publication delay directly (Tardis trades with capture timestamps, after quota reset)** — `data`, `blocked`

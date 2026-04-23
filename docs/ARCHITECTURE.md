# Architecture

This document explains why the code looks the way it does — the design decisions,
what was tried and abandoned, and what deliberately isn't in scope.

---

## Goals and constraints

**Goal.** Produce a per-maker scorecard on the 38 GB `quant.parquet` file (568M
rows) on a 16 GB / 66 GB-free laptop, with all metrics backed by tests and the
numbers being defensible to a quantitative-trading reviewer.

**Hard constraints:**
- **16 GB RAM.** Any stage that materializes the full fills frame in Python memory
  gets OOM-killed by the macOS kernel.
- **~80 GB free disk at start of run.** DuckDB needs a scratch budget for window
  functions and ASOF joins; overshooting it crashes the run.
- **Single-machine, no cloud.** The whole thing runs locally.

**Soft constraints:**
- Tests must stay fast (< 2 s for the whole suite on a fixture) so the TDD loop
  is useful.
- Two engines (Polars and DuckDB) both supported, so the test path and the
  production path exercise the same math.

---

## Data flow

```
  ┌────────────────────────────┐
  │ Hugging Face: quant.parquet│  (568M rows, 38 GB)
  │ SII-WANGZJ/Polymarket_data │
  └──────────────┬─────────────┘
                 │  pmm download
                 ▼
  ┌────────────────────────────┐
  │  data/raw/quant.parquet    │
  └──────────────┬─────────────┘
                 │
                 ▼
  ┌────────────────────────────┐
  │  run_metrics()             │  (engine=polars for tests, duckdb for real data)
  │                            │
  │  Stage 1: canonical        │  Project + filter + hash(market_id) → int64
  │  Stage 2: rolling mid      │  5-min VWAP per market
  │  Stage 2: final_mid        │  Last-observed mid per market
  │  Stage 2: right-side cache │  Narrow parquet of (market_id, ts, price) for ASOF
  │  Stage 3: markouts         │  Forward-ASOF per horizon (1 s / 10 s / 60 s / 10 m)
  │  Stage 4: scorecard        │  Final GROUP BY maker + PnL + deciles
  │                            │
  └──────────────┬─────────────┘
                 │
                 ▼
  ┌────────────────────────────┐
  │ data/cache/                │
  │   maker_scorecard.parquet  │  ~100 MB, 915K makers × 18 metrics
  └──────────────┬─────────────┘
                 │
                 ▼
  ┌────────────────────────────┐
  │ scripts/finding_01.py      │
  │   ├─ decile volume-weight  │
  │   └─ Plotly log-x line     │
  └──────────────┬─────────────┘
                 ▼
  docs/findings/01-markouts-by-decile.png


  scripts/finding_02.py (standalone, reads quant.parquet + markets.parquet)
    │
    ├─ Stage A: canonical projection + min-fills filter
    ├─ Stage B: narrow right-side cache for ASOF
    ├─ Stage C: ASOF LEFT JOIN at horizon = 600s
    └─ Stage D: join markets metadata, categorize, bucket by
               time-to-resolution, volume-weighted aggregate
    ▼
  docs/findings/02-markouts-by-market-context.png
  data/cache/markouts_by_market_context.parquet
```

---

## Why two engines

### Polars for tests

The first version of the pipeline was pure Polars, end-to-end lazy, with
`sink_parquet`. It worked beautifully on the 10k-row fixture and crashed
instantly (SIGKILL, exit 137) on the real 568M-row data. Root cause: Polars'
lazy engine is great for the ops that truly stream, but the chain of
`join_asof` + `rolling_sum_by` + `sort-over-group` is a blocking pipeline —
Polars materialized intermediate frames in memory. At 16 GB RAM and 38 GB input,
that's a guaranteed OOM.

We kept the Polars path because:
- Tests stay fast (< 2 s for the whole suite).
- The math is explicit and readable in Polars' expression API.
- The cross-engine equivalence test uses Polars as the reference implementation.

### DuckDB for real data

DuckDB's query planner spills to disk when RAM fills, and its ASOF JOIN is a
first-class operator. The real-data run uses it exclusively. Constraints we tune:
- `SET threads = 2` (more threads build more partial hash tables in parallel; 2
  is the sweet spot for 8-core M-series laptops with 16 GB RAM).
- `SET memory_limit = '10GB'` (6 GB headroom for macOS + Python + the shell).
- `SET temp_directory = 'data/.duckdb_tmp'` (keep spill files on the same disk
  we've free-space-budgeted for).
- `SET preserve_insertion_order = false` (lets DuckDB reorder for perf).

### Cross-engine equivalence

`tests/test_runner_duckdb.py` runs both engines against the synthetic fixture
and asserts column-by-column equality within floating-point tolerance. This
catches drift: if one engine adds a column the other doesn't, or if their math
diverges, the test fails. In practice this caught two bugs during development
(sign conventions and self-match handling in the ASOF).

---

## Pipeline stages

### Stage 1: canonical projection (~10 min on real data)

Projects the raw parquet to the canonical schema:

```
maker             lowercased address
market_id         hash(condition_id) as int64 (for cheap joins + grouping)
price             YES-token price in USDC
yes_amount        YES tokens traded
usdc_amount       USDC leg size
timestamp         unix seconds
maker_side        BUY_YES | SELL_YES (derived from taker-side field)
```

Filters applied in the same pass:
- `maker != taker` (drops self-matches, mostly 2022 legacy noise)
- `0 < price < 1` (drops degenerate boundary prices)
- `token_amount > 0 AND usd_amount > 0` (drops zero-size rows)
- `COUNT(*) OVER market_id >= min_fills` when `--min-fills` is set

**Why hash market_id to int64.** Volume-decile ranking, group-by-market, and all
ASOF joins partition on this column. DuckDB's hash table for 64-bit integers is
~4x smaller than for variable-length strings, and the probe is ~2x faster.
Collision probability at 568M rows with a 64-bit hash is negligible
(Birthday-paradox bound ≈ 2⁻³⁴).

### Stage 2: rolling mid + final mid + right-side cache (~8 min)

**Rolling mid.** Volume-weighted average price over a 5-minute trailing window
per market. DuckDB's `RANGE BETWEEN 300 PRECEDING AND CURRENT ROW` window
function handles this natively and streams.

**Final mid.** Last-observed mid per market. Used in the PnL decomposition as
the reference price for marking open inventory.

**Right-side cache.** A narrow parquet of `(market_id, future_ts, future_price)`
for Stage 3's ASOF joins. Without this cache, each ASOF scan would read the
full 8-column with-mid parquet (~13 GB on real data) five times — 65 GB of
redundant I/O. With the narrow cache, each ASOF scans ~5 GB.

### Stage 3: markouts, one horizon at a time (~28 min)

This is where disk pressure is highest. Each horizon gets its own pass:

1. Read the prior stage's parquet as the left side.
2. ASOF LEFT JOIN with the right-side cache, strict forward inequality:
   `t.timestamp + 1 <= r.future_ts` (picks the smallest strictly-later fill).
3. Compute the markout in a CASE expression (NULL if no match or match beyond
   horizon).
4. Write the result + markout column to a new parquet.
5. Delete the prior intermediate.

**Why staged, not all 4 ASOFs in one SELECT.** An earlier version did all 5
ASOFs in a single SELECT. DuckDB materialized 5 partial hash tables
simultaneously plus the output, blowing through 70 GB of scratch. Staged: each
pass has 1 hash table active, prior intermediates are reclaimed between passes.
Peak disk stays at ~2 × one intermediate parquet.

**Why forward-ASOF (`future_ts > timestamp`, strict).** The naive backward
pattern "largest future_ts ≤ timestamp + H" can match the fill itself when two
fills share a timestamp, contaminating short-horizon markouts with
zero-markout self-matches. Forward-ASOF with strict inequality avoids this.
The regression tests
`test_asof_prefers_genuine_future_over_self_match_{polars,duckdb}` lock this
semantics in both engines.

### Stage 4: scorecard (~20 s)

Final `GROUP BY maker` over the enriched frame:
- `n_fills`, `usdc_volume`, `yes_volume`, `unique_markets`
- `first_fill_ts`, `last_fill_ts`
- `realized_pnl`, `mtm_pnl`, `total_pnl`
- `spread_capture`, `holding_pnl` (⚠ unreliable on real data — see below)
- `final_inventory_yes`
- `markout_1s`, `markout_10s`, `markout_60s`, `markout_600s`
- `volume_decile` (1–10 by USDC volume rank)

Writes to `data/cache/maker_scorecard.parquet`.

---

## PnL decomposition math

Per maker, the scorecard reports two complementary PnL breakdowns:

**Breakdown A — cash vs mark-to-market:**
```
signed_cash      = -usdc_amount if BUY_YES else +usdc_amount
signed_yes       = +yes_amount  if BUY_YES else -yes_amount
realized_pnl     = Σ signed_cash
mtm_pnl          = signed_yes_total × final_mid
total_pnl        = realized_pnl + mtm_pnl                                    ✓ always
```

**Breakdown B — spread-capture vs holding (algebraically equivalent):**
```
spread_capture   = Σ (mid_at_fill − price) × signed_yes_per_fill
holding_pnl      = Σ (final_mid − mid_at_fill) × signed_yes_per_fill
total_pnl        = spread_capture + holding_pnl                              ✓ synthetic data
                                                                             ✗ real data
```

Breakdown A always holds because both sides use `usdc_amount` directly.
Breakdown B relies on the identity `usdc_amount ≡ price × yes_amount`. On the
synthetic fixture this holds by construction. On real `quant.parquet`, the three
source fields are recorded independently, and **51% of rows violate the identity
by more than 1%** — so Breakdown B doesn't work on real data.

We ship both columns in the scorecard for diagnostic transparency, but the
published finding relies only on Breakdown A + markouts. `scripts/smoke_real.py`
has a detailed comment explaining the failure and what to report.

---

## Markout semantics

For each fill, the markout at horizon H is:
```
markout_H = signed_yes × (future_price_H − price)
```
where `signed_yes = +yes_amount` for BUY_YES and `−yes_amount` for SELL_YES,
and `future_price_H` is the price of the nearest subsequent fill in the same
market strictly after the current timestamp and within H seconds.

**Why signed by side.** A maker who bought YES wants price to rise; a maker
who sold YES wants price to fall. The sign flips make "positive markout =
good for the maker" consistent across both sides.

**Why strict future (not backward-ASOF).** Two fills sharing a timestamp on
the same market will match each other under the backward-ASOF pattern,
producing a zero markout that's not an economic observation. Forward-ASOF
with strict inequality means a fill can never be its own future. The
difference between the two patterns is visible on real data: on the fixture
(where timestamps are synthetic and evenly spaced) both engines agree; on
real data, backward-ASOF would have zeroed out ~1% of markout observations
with spurious self-matches.

**Why horizons 1 s / 10 s / 1 min / 10 min, no 1 h.** Short horizons measure
immediate adverse selection; long horizons start mixing in resolution
events (many Polymarket markets resolve within the hour). The 1-hour ASOF
also exhausts local disk on this laptop (see TODOS.md). On real data, 1 s is
100% NULL because Polymarket fills aren't sub-second co-located — we compute
it for completeness but exclude it from the published chart.

---

## Known limits and what would lift them

### markout_1s is 100% NULL on real data

Polymarket's fill density is about one fill per active market per minute.
Almost no market has two fills within 1 second of each other. The ASOF match
set at the 1-second horizon is empty for the vast majority of fills, and the
volume-weighted mean markout per decile is therefore NULL. We keep the
column for completeness (and for future datasets where it might have
signal) but don't chart it.

### markout_3600s (1 h) not computed

The 5th ASOF join exhausts DuckDB's temp directory on a 66-GB-free laptop.
The scratch disk cost at horizon 3600s is the largest of any horizon
because the candidate match density per left row is highest. Moving to a
machine with 150 GB+ free scratch disk would let us add the horizon back.
Tracked in `TODOS.md`.

### PnL decomposition B is unreliable

See the math section above. The identity `usdc_amount ≡ price × yes_amount`
doesn't hold on 51% of source rows. We would need to either recompute
`usdc_amount` as `price × yes_amount` (discarding the source field and
getting a different economic quantity), or recompute `yes_amount` as
`usdc_amount / price` (same issue in reverse), or report only the `realized
+ mtm = total` breakdown. We chose the third.

---

## Deliberately NOT in scope

- **Live trading or quote emission.** This is read-only analysis of historical
  data. No CLOB API integration, no signed orders.
- **Off-chain data.** Polymarket has a hybrid CLOB + off-chain matching layer.
  Only on-chain `OrderFilled` events are in the source dataset; anything
  off-chain (most cancellations, quote history) is invisible.
- **Resting-book reconstruction.** Would enable quoted-spread and fill-rate
  metrics. Out of scope — requires a different data source (HF order-book
  snapshots don't exist for Polymarket publicly).
- **Market-type stratification.** The same maker trades political, sports,
  crypto, and macro markets. A follow-up could slice by market category to
  isolate which market types reward which strategies.
- **Time-of-day / time-to-resolution conditioning.** Aggregating across all
  timestamps obscures important conditioning effects. A follow-up could show
  how markouts evolve as a market approaches resolution.
- **Production-grade deployment.** No CI, no Dockerfile, no packaging for
  installation. This is a one-shot analysis; re-running produces the same
  result.

---

## Reproducibility

All pipeline state is captured in:
- `pyproject.toml` + `uv.lock` (dependency graph)
- `src/pmm/metrics/runner.py` (HORIZONS, MID_WINDOW_SECONDS, DuckDB settings)
- `scripts/finding_01.py` (PUBLISHED_HORIZONS, chart styling)
- `scripts/finding_02.py` (CATEGORY_KEYWORDS for the event_slug classifier, time-to-resolution buckets)
- `tests/fixtures/canonical_small.parquet` + `tests/fixtures/build_fixtures.py`
  (fixture generator is deterministic: `seed=42` via numpy default_rng)

Running the full pipeline fresh reproduces the same scorecard bit-for-bit
(modulo floating-point accumulation order in DuckDB aggregate functions, which
is deterministic with `SET preserve_insertion_order = false` disabled but may
vary slightly across DuckDB versions).

---

## Project timeline (what actually happened)

Built over multiple sessions with four real-data pipeline crashes before the
fifth run succeeded. Each crash was a learning moment captured in the
commit history:

1. **Attempt 1 (Polars streaming):** SIGKILL at stage 2 (rolling mid).
   Polars' lazy engine can't stream window + join_asof + sort chains.
2. **Attempt 2 (DuckDB, single CTE with 5 ASOFs):** Out of disk at stage 3.
   5 concurrent hash tables ≈ 70 GB scratch.
3. **Attempt 3 (staged ASOFs, min-fills 1000):** Out of disk at
   markout_3600s. Even staged, 482M rows × 5 horizons exceeded budget.
4. **Attempt 4 (staged ASOFs, min-fills 5000):** Out of disk at
   markout_3600s. Closer but still not enough headroom for the 5th horizon.
5. **Attempt 5 (staged ASOFs, 4 horizons, min-fills 5000):** Success.
   46 min wall time, 327M rows, 915K makers in scorecard.

Each failure produced a targeted fix (documented in commit messages) rather
than a broad rewrite. The final pipeline is the smallest change from attempt 1
that actually completes.

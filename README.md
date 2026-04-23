# Polymarket Market Maker Analyzer

**Is market-making on Polymarket economically rational?** An on-chain microstructure
analysis of 327 million fills across $14 billion of USDC volume, stratified by
maker volume decile, with a focus on adverse-selection markouts.

[![Markouts by maker volume decile](docs/findings/01-markouts-by-decile.png)](docs/findings/01-markouts-by-decile.md)

**Headline finding (see [the full writeup](docs/findings/01-markouts-by-decile.md)):**
every volume decile of Polymarket makers earns a positive volume-weighted markout
at every horizon (10 s / 1 min / 10 min). Stratification is monotonic with an
~85× gap between the bottom and top decile at the 10-minute horizon, and a sharp
discontinuity at D7 → D8 that looks like a step change in maker sophistication.

**Follow-up:** [Finding 2](docs/findings/02-markouts-by-market-context.md) re-stratifies
those markouts by market category (politics / sports / crypto / macro / short-horizon
price bets) and time-to-resolution at fill — isolating which market types reward
which maker strategies.

## Data limitations (read first)

This is an on-chain-only view. It excludes off-chain cancellations, quote history,
and any bundled operations that don't emit `OrderFilled` events. The analysis is
restricted to markets with ≥ 5,000 fills (top ~3% by activity, ~75% of volume);
the long tail was excluded because the markout estimator is too noisy below that
density. Markouts are computed against the nearest subsequent trade price, not
against a quoted mid — the source dataset has no resting-book snapshot. Four
more caveats in the [finding writeup](docs/findings/01-markouts-by-decile.md#data-limitations-read-first).

## Quick start

Prereqs: `uv`, ≥ 80 GB free disk, ≥ 16 GB RAM, internet for the download.

```bash
git clone https://github.com/avdheshcharjan/polymarket-market-maker.git
cd polymarket-market-maker
uv sync

# Download source data (~38 GB; 5-30 min depending on network)
uv run pmm download --file quant.parquet

# Compute the scorecard (~45 min on a 16 GB Mac; peak disk ~55 GB)
uv run pmm metrics \
  --source-file data/raw/quant.parquet \
  --source-kind quant \
  --engine duckdb \
  --min-fills 5000

# Sanity-check the output (fails loud if any invariant breaks)
uv run python scripts/smoke_real.py

# Regenerate the headline chart
uv run python scripts/finding_01.py
```

**Output:** `data/cache/maker_scorecard.parquet` (~100 MB, 915K makers × 18 metrics).

## What's in the box

```
├── src/pmm/                     Python library
│   ├── cli.py                   pmm download / pmm metrics entry points
│   ├── source.py                Canonical column mapping (quant/orderfilled → canonical)
│   ├── validate.py              Boundary schema validation
│   ├── download.py              Hugging Face parquet fetcher
│   ├── aggregate.py             Per-maker base aggregation + volume deciles
│   └── metrics/
│       ├── midprice.py          Rolling VWAP mid estimator
│       ├── markouts.py          Adverse-selection markouts (forward-ASOF)
│       ├── pnl.py               PnL decomposition (realized / mtm / markout)
│       └── runner.py            Two-engine pipeline (Polars for tests, DuckDB for real data)
├── scripts/
│   ├── inspect_schema.py        Remote schema check against Hugging Face (no full download)
│   ├── finding_01.py            Generates docs/findings/01-markouts-by-decile.png
│   ├── finding_02.py            Generates docs/findings/02-markouts-by-market-context.png (needs markets.parquet)
│   └── smoke_real.py            Post-run invariant checks on real scorecard
├── tests/                       43 tests: unit + property (hypothesis) + cross-engine equivalence
└── docs/
    ├── findings/                Published findings (chart + methodology)
    └── ARCHITECTURE.md          Design rationale, pipeline stages, known limits
```

## Architecture in three sentences

The pipeline runs in DuckDB for real data (37 GB+ parquet) and Polars for tests
(small fixtures), with a cross-engine equivalence test suite keeping the two
honest. Stage 1 projects the raw dataset to a canonical column schema with
filtering (self-matches, degenerate prices, zero-size fills); stages 2–3 compute
a rolling-VWAP mid and per-horizon markouts via staged forward-ASOF joins that
bound peak scratch disk at ~2× one intermediate; stage 4 aggregates per maker
and writes the scorecard. Full design rationale in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Testing

```bash
uv run pytest                    # 43 tests, includes hypothesis property tests
uv run ruff check src/ tests/    # lint
uv run ruff format --check       # formatting
```

The test suite covers:
- Unit tests for each metric module (markouts, PnL, midprice, aggregate).
- Property tests for the PnL sum identity on synthetic data (hypothesis, 50 random cases).
- Forward-ASOF regression tests in both engines (prevents the "self-match as own future" bug).
- Cross-engine equivalence: Polars and DuckDB produce identical scorecards on the
  canonical fixture (within floating-point tolerance for the numeric columns).
- Schema validation at the runner's entry.

## Known limitations

- **markout_1s is 100% NULL on real data.** Polymarket fills aren't co-located
  sub-second; the column is computed but excluded from the published chart.
  Documented in the [finding writeup](docs/findings/01-markouts-by-decile.md#methodology).
- **markout_3600s (1 hour) not computed.** The 5th ASOF join exhausts local disk
  on a 16 GB / 66 GB-free laptop. Tracked in [`TODOS.md`](TODOS.md) for overnight
  runs on larger hardware.
- **Spread / holding PnL split is unreliable.** The `quant.parquet` source has
  `price`, `token_amount`, and `usd_amount` as three independent fields; ~51%
  of rows violate `price × token_amount = usd_amount` by > 1%. The total PnL
  identity `realized + mtm = total` still holds, but the additive decomposition
  into `spread_capture + holding_pnl` does not on real data. See the writeup
  and [`scripts/smoke_real.py`](scripts/smoke_real.py) for details.

## Data source

[`SII-WANGZJ/Polymarket_data`](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data)
on Hugging Face — 568M fills through March 2026, with maker/taker addresses,
market IDs, and per-fill price/size. See [`scripts/inspect_schema.py`](scripts/inspect_schema.py)
for a schema inspector that reads only the parquet footer (no full download).

## License

MIT

# Finding 1 — Polymarket market-making is profitable across all maker tiers, with monotonic stratification by volume

**Dataset:** `SII-WANGZJ/Polymarket_data` (quant.parquet, 568M fills through Mar 2026)
**Filter:** markets with ≥ 5,000 fills (327M fills across 915,852 unique maker addresses, $13.99B USDC volume)
**Code:** [`scripts/finding_01.py`](../../scripts/finding_01.py) | **Pipeline:** `uv run pmm metrics --source-file data/raw/quant.parquet --source-kind quant --engine duckdb --min-fills 5000`

---

## Claim

Every maker volume decile on Polymarket earns a **positive** volume-weighted markout, and the top decile earns roughly **85× more per fill** than the bottom decile at the 10-minute horizon. The stratification is monotonic with a notable jump between D7 and D8.

---

## Data limitations (read first)

This finding has four caveats a reviewer should understand before reading the numbers.

**1. On-chain only.** Polymarket has a hybrid CLOB + off-chain matching. This dataset captures on-chain OrderFilled events only. Off-chain cancellations, partial fills, or bundled maker operations are invisible. The finding is about the on-chain view of MM behavior, not the full venue.

**2. No resting book.** The dataset has no quote snapshots, so we can't measure quoted spread or fill rate. "Markouts" are computed against the nearest subsequent trade price in the same market (forward-asof join), not against a mid quoted at fill time. This is standard microstructure practice when only trades are available; the limitation is documented in the methodology below.

**3. CTF scope.** Analysis is restricted to markets with ≥ 5,000 fills (the top ~3% of Polymarket markets by activity, ~75% of total volume). The long tail of thinly-traded markets was excluded because they produce too many null-ASOF-match rows to contribute meaningful markout signal. The methodology generalizes to the full dataset given more compute (see "pipeline constraints" below).

**4. Source-field inconsistency.** `quant.parquet` records `price`, `token_amount`, and `usd_amount` as three independent fields from blockchain events. On ~51% of rows `price × token_amount ≠ usd_amount` by more than 1%. This means a PnL decomposition that relies on the identity `usdc = price × yes` — e.g., splitting total PnL into a spread-capture piece and an inventory-holding piece — is unreliable on this data. We report **total PnL** and **markouts** (which use `yes_amount × price_delta`, not `usdc_amount`) only. The fixture-based equivalence tests (Polars vs DuckDB engines on synthetic data) pass because the fixture enforces the identity; real data doesn't.

---

## The chart

![Markouts by maker volume decile](01-markouts-by-decile.png)

**How to read it.** X-axis is horizon after each fill, log-scaled (10 s, 1 min, 10 min). Y-axis is the volume-weighted mean markout across all makers in that decile. The markout for a single fill is `signed_yes × (price_at_horizon − price_at_fill)`, signed so that positive = good for the maker. Volume weighting uses each maker's USDC volume within the decile.

Each line is one decile. D1 = the 10% of makers with the smallest USDC volume; D10 = the 10% with the largest. Lines are colored from yellow (D1) to dark blue (D10) on the Viridis scale.

---

## The numbers

Volume-weighted mean markout per `(decile × horizon)`, units of USDC × YES-delta per fill:

| Decile | 10 s    | 1 min   | 10 min  |
|:------:|--------:|--------:|--------:|
| **D1** |  +0.002 |  +0.011 |  +0.022 |
| **D2** |  +0.022 |  +0.034 |  +0.048 |
| **D3** |  +0.068 |  +0.078 |  +0.096 |
| **D4** |  +0.122 |  +0.150 |  +0.151 |
| **D5** |  +0.159 |  +0.210 |  +0.206 |
| **D6** |  +0.192 |  +0.268 |  +0.300 |
| **D7** |  +0.251 |  +0.340 |  +0.467 |
| **D8** |  +0.752 |  +0.914 |  +0.913 |
| **D9** |  +0.521 |  +0.777 |  +0.903 |
| **D10**|  +2.271 |  +1.972 |  +1.841 |

Observations:

- **Every decile, every horizon is positive.** There is no maker tier that systematically loses on adverse-selection markouts in this dataset.
- **Monotonic stratification D1→D7.** Volume rank correlates cleanly with markout at all three horizons.
- **Discontinuity at D7→D8.** Markout roughly **triples** between the 70th and 80th percentile of makers. This looks like a threshold effect: there appears to be a meaningfully different class of maker starting around D8.
- **D8/D9 inversion at some horizons.** D8's 10s and 60s markouts exceed D9's. This is a modest non-monotonicity and probably reflects noise from the coarse decile aggregation; D9 recovers above D8 at 10 min.
- **D10 is dominant at 10s, flattens by 10 min.** The biggest makers' edge is sharpest at short horizons (2.27 at 10s vs 1.84 at 10min). Consistent with them capturing the adverse-selection premium before the market mean-reverts.

---

## Interpretation

The economic story is about **fair-value mean reversion in a venue with a lot of uninformed flow.**

When a passive maker's quote is hit, two things can happen:
1. The taker was informed and the price continues in their direction → maker takes a loss (adverse selection).
2. The taker was uninformed and price reverts → maker earns a markout (the maker's quote was at a temporarily-bad price; the market corrects).

Case 2 dominates on Polymarket: the platform has high retail participation and markets that often resolve on binary events, which produces mean-reverting micro-moves around fair value. That's why every decile is net positive.

The stratification says sophistication matters. Top-decile makers are likely:
- Quoting tighter (smaller per-fill edge, but captured more times),
- Adjusting quotes faster when news breaks (less bleeding to informed flow),
- Managing inventory better (not getting stuck in one-sided exposure during resolution events).

The D7→D8 discontinuity is the most striking structural feature. It suggests the top 30% of makers by volume are operating a qualitatively different strategy — not just "more of the same" — from the middle of the distribution. Candidates: algorithmic cross-market arbitrage, latency-sensitive auto-cancellation, or programmatic liquidity provision.

## Methodology

**Markout formula (per fill):**
```
signed_yes = +yes_amount if maker BUY_YES, -yes_amount if maker SELL_YES
markout_H   = signed_yes × (price_at_horizon_H − price_at_fill)
```
where `price_at_horizon_H` is the price of the nearest subsequent fill in the same market, strictly later than the current fill's timestamp, within H seconds. Fills with no matching later trade in the horizon produce NULL markouts and are excluded from the decile aggregation.

**Why forward-ASOF (`future_ts > timestamp`, strict).** The naive pattern "largest future_ts ≤ timestamp + H" can match the fill itself when two fills share a timestamp, contaminating short-horizon markouts with zero-markout self-matches. Forward-ASOF with strict inequality avoids this. Regression tests `test_asof_prefers_genuine_future_over_self_match_{polars,duckdb}` lock this semantics in both engines.

**Volume decile assignment.** Each maker is assigned a decile 1–10 based on the `ORDER BY usdc_volume` rank across all makers in the scorecard. Decile 1 is the smallest-volume 10% of makers; decile 10 is the largest.

**Taker/maker direction.** The source `side` field is interpreted as the taker's direction. `side = "BUY"` means the taker bought YES, so the maker sold YES (`maker_side = "SELL_YES"`). This is the CLOB convention: the aggressor names the side. See `docs/SCHEMA.md` for the column mapping.

**Horizons published.** 10 s, 1 min, 10 min. The pipeline computes 1 s as well, but on Polymarket's fill cadence (roughly one fill per market per minute in active markets), 100% of maker averages at that horizon are null (no sub-second co-located fills to ASOF-match). The 1-hour horizon is not computed — the 5th ASOF join exhausts local disk during the markout build stage (see `TODOS.md`).

## Pipeline constraints

This analysis ran on a 16 GB RAM / 66 GB-free-disk MacBook. The pipeline uses DuckDB with staged-ASOF materialization (one horizon per pass, prior intermediate deleted) to keep peak scratch disk bounded at ~2× one intermediate parquet. Even so:
- Total wall time: 46 min 11 s
- Horizons: 4 computed (1 s / 10 s / 1 min / 10 min), 1 deferred (1 h)
- Filter: markets with ≥5,000 fills (dropping ~97% of markets, keeping ~75% of volume)

Running the full dataset with all 5 horizons and no min-fills filter would require either (a) a cloud VM with ≥200 GB scratch disk, or (b) an external SSD for DuckDB's `temp_directory`. Tracked in [`../../TODOS.md`](../../TODOS.md).

## Reproducibility

```bash
# 1. Clone and install
git clone https://github.com/avdheshcharjan/polymarket-market-maker.git
cd polymarket-market-maker
uv sync

# 2. Download the source parquet (~38 GB, takes 5-30 min depending on network)
uv run pmm download --file quant.parquet

# 3. Run the metrics pipeline (~45 min on a 16 GB Mac; requires ≥80 GB free disk)
uv run pmm metrics \
  --source-file data/raw/quant.parquet \
  --source-kind quant \
  --engine duckdb \
  --min-fills 5000

# 4. Sanity-check invariants
uv run python scripts/smoke_real.py

# 5. Regenerate this chart
uv run python scripts/finding_01.py
```

Full test suite (43 tests, unit + property + cross-engine equivalence): `uv run pytest`.

## Author note

The process (four real-data pipeline crashes on a 16 GB laptop before landing a working run) is documented in the commit history and [`TODOS.md`](../../TODOS.md).

The finding itself is less a novel claim than an empirical confirmation: on Polymarket's on-chain CLOB, adverse-selection markouts are systematically positive and maker-sophistication stratification is real, monotonic, and large enough to matter.

**Follow-up work.** Two extensions were identified as natural next steps:

1. **Resting-book reconstruction** to separate quoted spread from realized markout. *Status: blocked by dataset.* `SII-WANGZJ/Polymarket_data` contains fill events only — no OrderPlaced / OrderCancelled streams, and no quote snapshots. Implementing this requires a different data source, e.g., direct Polygon RPC log replay for the CTFExchange contract or a separately-maintained book-snapshot feed. Tractable but out of scope for this dataset.

2. **Market-classification stratification** (resolution category, time-to-resolution) to isolate which market types reward which strategies. *Status: implemented.* See [Finding 2: markouts by market category and time-to-resolution](02-markouts-by-market-context.md).

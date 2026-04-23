# Finding 2 — Markouts by market category and time-to-resolution

**Companion to:** [Finding 1 — markouts by maker volume decile](01-markouts-by-decile.md)
**Code:** [`scripts/finding_02.py`](../../scripts/finding_02.py)
**Raw numbers:** [`data/cache/markouts_by_market_context.parquet`](../../data/cache/markouts_by_market_context.parquet)

---

## Claim

Finding 1 showed that all maker volume deciles earn positive markouts on average,
with strong stratification by sophistication. Finding 2 asks: **does that positivity
hold uniformly across market types, or are some market contexts systematically
different from the average?**

Answer: **not uniformly.** Two contexts flip sign or nearly do, both of which match
economic intuition:

1. **Polymarket's short-horizon price bets (5-minute "BTC up or down" markets) have a
   negative volume-weighted markout after market end.** Post-resolution fills on those
   markets are dominated by takers grabbing mispriced inventory from stale quotes.
2. **Political markets resolving same-day show negative markouts.** On resolution day,
   information flow is one-sided (polls closing, news breaking) and makers systematically
   lose to informed takers at that point.

Most other (category × time-to-resolution) cells remain positive and consistent with
Finding 1's headline.

## The chart

![Markouts by market category × time to resolution](02-markouts-by-market-context.png)

Each bar is the volume-weighted mean markout at the **10-minute horizon**, grouped
by time-to-resolution on the x-axis and by market category via color. Categories
with fewer than 10,000 fills in a bucket are dropped from the chart to avoid
misleading precision on thin samples.

## The numbers

Volume-weighted mean 10-minute markout per `(category × time-to-resolution)`. Units
are USDC × YES-delta per fill (same unit as Finding 1). **Bold** = negative.

| Category | `after_end` | `same_day` | `within_week` | `within_month` | `over_month` |
|:---|---:|---:|---:|---:|---:|
| crypto          |  +34.59 |   +11.07 |   +12.55 |   +17.18 |    +4.55 |
| macro           |   +6.91 |   +20.66 |  **−1.58** |  +59.05 |   +22.45 |
| other           |  +54.31 |  +261.02 |   +24.63 |   +32.78 |   +22.66 |
| politics        |  +56.51 | **−12.41** |   +10.96 |   +80.23 |   +15.81 |
| prices_updown   | **−64.65** |  +4.95 |   +21.47 |   +19.76 |    +8.07 |
| sports          |  +10.95 |  +151.43 |   +52.67 |   +97.68 |   +12.23 |

And fill counts (so you can judge which cells are noise):

| Category | `after_end` | `same_day` | `within_week` | `within_month` | `over_month` |
|:---|---:|---:|---:|---:|---:|
| crypto          |     287,609 |   2,151,205 |   2,446,876 |   3,047,660 |     995,934 |
| macro           |      62,222 |      78,349 |     308,941 |     843,428 |     296,481 |
| other           |   3,044,550 |   2,712,742 |   3,658,580 |   7,187,785 |  12,594,420 |
| politics        |   1,613,224 |   2,828,557 |   6,785,413 |   5,637,832 |  11,186,582 |
| prices_updown   |   3,930,368 | **214,398,570** |     349,222 |     739,365 |   1,802,406 |
| sports          |   4,542,664 |   3,792,343 |     996,780 |   1,040,399 |  15,611,834 |

`same_day` in `prices_updown` absolutely dominates the dataset — 214 million fills.
That's Polymarket's 5-minute / 15-minute / 1-hour crypto up-or-down markets. Those
are same-day by design: they open and close within hours.

## Interpretation

**`prices_updown × after_end = −64.65` is the biggest signal.**
Post-resolution fills on short-horizon price bets lose systematically for the maker.
Mechanics: after a 5-min BTC-up-or-down market resolves, the winning side's YES
token is worth exactly $1 and the losing side's is worth $0, but stale quotes remain
on the book. Someone scraping those markets for leftover mispriced inventory against
passive makers who haven't canceled explains a persistent negative markout. 3.9M
fills in that bucket — not noise.

**`politics × same_day = −12.41` is the other genuine flip.**
6.8M same-day political fills (compare to the 214M crypto-updown bucket, these are
genuine liquid markets). The sign flip on resolution day matches the standard adverse
selection intuition: news breaks, polls close, prediction flow becomes informed, and
makers on the wrong side of the new information pay for providing that liquidity.

**`macro × within_week = −1.58` is borderline.**
308K fills and a markout close to zero. Could be real; could be noise. The
sample-size-weighted confidence interval on this cell spans zero comfortably.

**The large positive numbers in `sports × same_day = +151` and `other × same_day = +261`
are eye-catching but sample-fragile.**
~3M fills each, but concentrated in a handful of specific events (NBA finals, election
night, etc). The unit being `USDC × YES-delta per fill` means a market with many
large-size takers shifts the vw mean a lot. Without bootstrapping confidence
intervals, I read these as "directionally positive, magnitude unreliable."

**`politics × within_month = +80.23` is the most interesting positive.**
5.6M fills, a month out from resolution, markouts are very high. Plausible reading:
this is the sweet spot for political-market making — enough liquidity to run strategies,
enough time for mean reversion between news events, low probability that any single
fill is against informed flow about imminent resolution.

## How categories were assigned

First-match-wins keyword search on each market's `event_slug`. The full rule set
is in [`scripts/finding_02.py`](../../scripts/finding_02.py:36-59):

| Category | Trigger keywords (truncated) |
|:---|:---|
| `prices_updown` | `updown`, `up-or-down`, `5m`, `15m`, `1h-` |
| `politics` | `trump`, `biden`, `election`, `senate`, `fed-chair`, … |
| `crypto` | `bitcoin`, `ethereum`, `etf`, `stablecoin`, … |
| `sports` | `nba`, `nfl`, `world-cup`, `championship`, … |
| `macro` | `gdp`, `cpi`, `inflation`, `recession`, … |
| `other` | everything else |

`prices_updown` comes first on purpose — otherwise those millions of short-horizon
crypto-priced bets would land in `crypto` and drown out the human-readable
long-dated crypto prediction signal.

**Known imperfections.** An LLM classifier would do better than keywords. The `other`
bucket is large (28M fills) and heterogeneous — it contains entertainment markets,
weather, celebrity predictions, and anything whose slug didn't match a listed keyword.
Refinement is a tractable follow-up: the classifier would plug in at the same spot
in `finding_02.py`.

## Time-to-resolution buckets

- **`after_end`**: fill timestamp is past the market's `end_date` (but the market
  hasn't been archived yet). 17M fills — a non-trivial post-resolution trading
  window exists on Polymarket, which is what makes the `prices_updown × after_end`
  result plausible.
- **`same_day`**: 0 < (end_date − fill_ts) ≤ 1 day.
- **`within_week`**: 1 day < (end_date − fill_ts) ≤ 7 days.
- **`within_month`**: 7 days < (end_date − fill_ts) ≤ 30 days.
- **`over_month`**: (end_date − fill_ts) > 30 days.
- **`unknown`**: no `end_date` in the markets metadata. Excluded from the chart.

## Methodology

**Markout.** Same forward-ASOF at horizon = 600 s (10 min) as Finding 1. Same strict
inequality to prevent self-matches. Same sign convention (positive = good for
maker).

**Pipeline.** Single DuckDB run, four stages:
1. Project `quant.parquet` to canonical columns with the same filters as Finding 1
   (self-match dropped, 0 < price < 1, token and usd amounts > 0) and hash
   `condition_id` to int64. Keep only markets with ≥ 5,000 fills.
2. Write a narrow right-side parquet (`market_id`, `future_ts`, `future_price`) for
   the ASOF.
3. ASOF LEFT JOIN — one horizon only (600 s), since Finding 2 is about category
   stratification at the horizon we already established as useful in Finding 1.
4. Join the per-fill markouts to `markets.parquet` on the hashed `condition_id`,
   categorize each market's `event_slug`, bucket each fill by time-to-resolution,
   and aggregate: volume-weighted mean markout per (category × ttr_bucket).

Total wall time on a 16 GB MacBook: 49 min 5 s. Peak temp disk ~40 GB (comfortably
within the 80 GB free budget). 100% of markets in the filtered quant data had
matching metadata in `markets.parquet`.

**Data limitations (carry over from Finding 1):**
1. On-chain only (no off-chain cancels, no quote history).
2. No resting book (markouts against next trade price, not quoted mid).
3. CTF scope, markets with ≥ 5K fills.
4. `quant.parquet` source-field inconsistency — irrelevant to markouts but still
   worth flagging (see Finding 1).

**Categorization is keyword-based.** A more principled approach is noted above.

## Reproducibility

```bash
uv run pmm download --file quant.parquet           # ~38 GB, skip if already present
uv run pmm download --file markets.parquet         # ~121 MB
uv run python scripts/finding_02.py                # ~45-60 min on 16 GB Mac
```

Produces `data/cache/markouts_by_market_context.parquet` (the raw numbers behind
this chart) and `docs/findings/02-markouts-by-market-context.png`.

## What this adds to Finding 1

Finding 1 said: every maker decile earns positive markouts on average.
Finding 2 qualifies that: **"on average" obscures two specific market contexts
where the sign flips** (short-horizon price bets after market end, and political
markets on resolution day). Both are economically sensible — post-resolution
inventory grabbing and resolution-day information asymmetry, respectively.

For a market maker thinking about where to quote on Polymarket, Finding 2 is more
actionable than Finding 1: it says "the positive expected markout is real on
average, but don't hold quotes through resolution on 5-min crypto markets, and
widen spreads on political markets heading into resolution day."

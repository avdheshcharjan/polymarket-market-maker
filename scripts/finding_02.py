"""Finding 2: markouts stratified by market category × time-to-resolution.

Unlike Finding 1 (which aggregated markouts per maker over all markets they touched),
this analysis conditions on market metadata:

  - Category: inferred from the market's event_slug via keyword match
    (politics / sports / crypto / prices / macro / other)
  - Time-to-resolution at fill: fill_ts bucketed relative to market end_date
    (same-day / <= 1 week / <= 1 month / > 1 month)

Uses markout_600s (10-minute horizon) as the headline metric. Computes
everything in a single DuckDB query that joins quant.parquet + markets.parquet,
filters to markets with >= 5000 fills (same filter as Finding 1), applies the
forward-ASOF to compute markouts, joins market metadata, buckets, and
aggregates. Runs in ~10-15 minutes on a 16 GB laptop.

Outputs:
  docs/findings/02-markouts-by-market-context.png
  data/cache/markouts_by_market_context.parquet  (raw numbers behind the chart)

See docs/findings/02-markouts-by-market-context.md for interpretation.
"""

from __future__ import annotations

import time
from pathlib import Path

import duckdb
import plotly.express as px
import plotly.io as pio
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent
QUANT = REPO_ROOT / "data" / "raw" / "quant.parquet"
MARKETS = REPO_ROOT / "data" / "raw" / "markets.parquet"
CACHE_DIR = REPO_ROOT / "data" / "cache"
AGG_OUT = CACHE_DIR / "markouts_by_market_context.parquet"
CHART_OUT = REPO_ROOT / "docs" / "findings" / "02-markouts-by-market-context.png"

HORIZON_S = 600  # 10 minutes
MIN_FILLS_PER_MARKET = 5000  # match Finding 1's scope

# Keyword → category. First match wins. Keep these simple and transparent so a
# reviewer can verify them against any market question quickly.
CATEGORY_KEYWORDS: list[tuple[str, list[str]]] = [
    # Short-horizon price bets dominate the dataset ("ETH up or down next 5 min")
    # and would swamp the "crypto" bucket otherwise — split them out first.
    ("prices_updown", ["updown", "up-or-down", "next-", "5m", "15m", "1h-"]),
    (
        "politics",
        [
            "trump",
            "biden",
            "harris",
            "election",
            "senate",
            "congress",
            "president",
            "vance",
            "desantis",
            "musk",
            "republican",
            "democrat",
            "poll",
            "primary",
            "governor",
            "mayor",
            "fed-chair",
            "cabinet",
            "nominee",
        ],
    ),
    (
        "crypto",
        [
            "bitcoin",
            "btc",
            "ethereum",
            "eth",
            "solana",
            "sol",
            "crypto",
            "coinbase",
            "binance",
            "etf",
            "stablecoin",
            "defi",
            "memecoin",
        ],
    ),
    (
        "sports",
        [
            "nba",
            "nfl",
            "mlb",
            "nhl",
            "ufc",
            "football",
            "basketball",
            "soccer",
            "tennis",
            "golf",
            "olympics",
            "world-cup",
            "playoff",
            "championship",
            "super-bowl",
            "premier-league",
            "champions-league",
        ],
    ),
    (
        "macro",
        [
            "gdp",
            "cpi",
            "inflation",
            "recession",
            "unemployment",
            "jobs-report",
            "interest-rate",
            "yield",
            "tariff",
            "oil",
            "gold",
        ],
    ),
]


def categorize_sql() -> str:
    """Build a SQL CASE expression that categorizes an event_slug."""
    cases = []
    for cat, keywords in CATEGORY_KEYWORDS:
        conds = " OR ".join(f"event_slug ILIKE '%{kw}%'" for kw in keywords)
        cases.append(f"WHEN {conds} THEN '{cat}'")
    pad = "\n                "
    return "CASE" + pad + pad.join(cases) + pad + "ELSE 'other'" + "\n            END"


def time_to_resolution_sql() -> str:
    """SQL CASE on the gap between fill_ts and market end_date."""
    return """
        CASE
            WHEN end_date IS NULL THEN 'unknown'
            WHEN EPOCH(end_date) - timestamp < 0 THEN 'after_end'
            WHEN EPOCH(end_date) - timestamp <= 86400 THEN 'same_day'
            WHEN EPOCH(end_date) - timestamp <= 604800 THEN 'within_week'
            WHEN EPOCH(end_date) - timestamp <= 2592000 THEN 'within_month'
            ELSE 'over_month'
        END
    """


def run_aggregation() -> pl.DataFrame:
    """Execute the single-query aggregation. Returns long-form DataFrame."""
    tmp_dir = CACHE_DIR / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for stale in tmp_dir.glob("finding02_*.parquet"):
        stale.unlink(missing_ok=True)

    con = duckdb.connect()
    con.execute("SET threads=2")
    con.execute("SET memory_limit='10GB'")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    def log(stage: str, t0: float, extra: str = "") -> None:
        suffix = f" | {extra}" if extra else ""
        print(f"[finding_02] {stage}: {time.monotonic() - t0:6.1f}s{suffix}", flush=True)

    # Stage A: canonical + market_id hash + min-fills filter.
    t0 = time.monotonic()
    canonical = tmp_dir / "finding02_canonical.parquet"
    con.execute(f"""
        COPY (
            WITH base AS (
                SELECT
                    hash(condition_id)                                         AS market_id,
                    CAST(price AS DOUBLE)                                      AS price,
                    CAST(token_amount AS DOUBLE)                               AS yes_amount,
                    CAST(timestamp AS BIGINT)                                  AS timestamp,
                    CASE WHEN side = 'BUY' THEN 'SELL_YES' ELSE 'BUY_YES' END  AS maker_side
                FROM read_parquet('{QUANT}')
                WHERE maker != taker
                  AND price > 0 AND price < 1
                  AND token_amount > 0 AND usd_amount > 0
            ),
            big_markets AS (
                SELECT market_id
                FROM base
                GROUP BY market_id
                HAVING COUNT(*) >= {MIN_FILLS_PER_MARKET}
            )
            SELECT b.*
            FROM base b
            JOIN big_markets USING (market_id)
        ) TO '{canonical}' (FORMAT PARQUET)
    """)
    row_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{canonical}')").fetchone()[0]
    log("stage A canonical", t0, extra=f"{row_count:,} rows")

    # Stage B: right-side cache (market_id, future_ts, future_price).
    t0 = time.monotonic()
    right_side = tmp_dir / "finding02_right_side.parquet"
    con.execute(f"""
        COPY (
            SELECT market_id, timestamp AS future_ts, price AS future_price
            FROM read_parquet('{canonical}')
            ORDER BY market_id, future_ts
        ) TO '{right_side}' (FORMAT PARQUET)
    """)
    log("stage B right-side cache", t0)

    # Stage C: ASOF markout at 10-min horizon.
    t0 = time.monotonic()
    with_markout = tmp_dir / "finding02_with_markout.parquet"
    con.execute(f"""
        COPY (
            SELECT
                t.market_id,
                t.price,
                t.yes_amount,
                t.timestamp,
                t.maker_side,
                CASE
                    WHEN r.future_ts IS NULL OR r.future_ts > t.timestamp + {HORIZON_S} THEN NULL
                    WHEN t.maker_side = 'BUY_YES'
                        THEN (r.future_price - t.price) * t.yes_amount
                    ELSE (t.price - r.future_price) * t.yes_amount
                END AS markout_600s
            FROM read_parquet('{canonical}') t
            ASOF LEFT JOIN (
                SELECT market_id, future_ts, future_price
                FROM read_parquet('{right_side}')
            ) r
            ON t.market_id = r.market_id AND t.timestamp + 1 <= r.future_ts
        ) TO '{with_markout}' (FORMAT PARQUET)
    """)
    canonical.unlink(missing_ok=True)
    right_side.unlink(missing_ok=True)
    log("stage C markouts (10m ASOF)", t0)

    # Stage D: join market metadata + categorize + bucket + aggregate.
    t0 = time.monotonic()
    con.execute(f"""
        COPY (
            WITH meta AS (
                SELECT
                    hash(condition_id) AS market_id,
                    event_slug,
                    end_date
                FROM read_parquet('{MARKETS}')
            ),
            enriched AS (
                SELECT
                    f.market_id,
                    f.price,
                    f.yes_amount,
                    f.timestamp,
                    f.markout_600s,
                    {categorize_sql()} AS category,
                    {time_to_resolution_sql()} AS ttr_bucket
                FROM read_parquet('{with_markout}') f
                LEFT JOIN meta USING (market_id)
                WHERE f.markout_600s IS NOT NULL
            )
            SELECT
                category,
                ttr_bucket,
                COUNT(*)                                                 AS n_fills,
                SUM(yes_amount)                                          AS total_yes,
                SUM(markout_600s)                                        AS sum_markout,
                SUM(markout_600s * yes_amount) / NULLIF(SUM(yes_amount), 0) AS vw_markout,
                AVG(markout_600s)                                        AS mean_markout
            FROM enriched
            GROUP BY category, ttr_bucket
            ORDER BY category, ttr_bucket
        ) TO '{AGG_OUT}' (FORMAT PARQUET)
    """)
    with_markout.unlink(missing_ok=True)
    log("stage D aggregate by (category, ttr)", t0)
    con.close()
    return pl.read_parquet(AGG_OUT)


def build_chart(agg: pl.DataFrame) -> None:
    """Grouped bar chart: x = time-to-resolution, color = category, y = vw markout."""
    # Standard ordering so the chart reads left-to-right by time-distance.
    ttr_order = ["after_end", "same_day", "within_week", "within_month", "over_month", "unknown"]
    cat_order = ["politics", "sports", "crypto", "prices_updown", "macro", "other"]

    # Drop vanishingly-small buckets so the chart doesn't show noise.
    min_fills_for_chart = 10_000
    plot = (
        agg.filter(pl.col("n_fills") >= min_fills_for_chart)
        .with_columns(
            pl.col("ttr_bucket").cast(pl.Enum(ttr_order)),
            pl.col("category").cast(pl.Enum(cat_order)),
        )
        .sort(["category", "ttr_bucket"])
    )
    plot_pd = plot.to_pandas()

    fig = px.bar(
        plot_pd,
        x="ttr_bucket",
        y="vw_markout",
        color="category",
        barmode="group",
        category_orders={"ttr_bucket": ttr_order, "category": cat_order},
        labels={
            "ttr_bucket": "Time to resolution at fill",
            "vw_markout": "Volume-weighted mean markout at 10-min (USDC × YES per fill)",
            "category": "Market category",
        },
        title=(
            "Polymarket markouts by market category × time-to-resolution<br>"
            "<sup>Horizon 10 min · markets with ≥ 5K fills · "
            "buckets with < 10K fills dropped</sup>"
        ),
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig.update_layout(
        template="plotly_white",
        width=1100,
        height=650,
        margin={"l": 80, "r": 40, "t": 90, "b": 90},
    )
    fig.update_yaxes(zeroline=True, zerolinewidth=1, zerolinecolor="black")

    CHART_OUT.parent.mkdir(parents=True, exist_ok=True)
    pio.write_image(fig, CHART_OUT, format="png", width=1100, height=650, scale=2)
    print(f"wrote {CHART_OUT}")


def print_summary(agg: pl.DataFrame) -> None:
    """Summary table for the writeup."""
    print()
    print("=== SUMMARY: volume-weighted 10-min markout by (category × ttr_bucket) ===")
    ttr_order = ["after_end", "same_day", "within_week", "within_month", "over_month", "unknown"]
    cat_order = ["politics", "sports", "crypto", "prices_updown", "macro", "other"]
    pivot = (
        agg.with_columns(pl.col("vw_markout").round(4))
        .pivot(on="ttr_bucket", index="category", values="vw_markout")
        .sort("category")
    )
    # Reorder columns if present
    cols = ["category"] + [c for c in ttr_order if c in pivot.columns]
    print(pivot.select(cols).to_pandas().to_string(index=False))
    print()
    print("=== n_fills per bucket (for noise judgment) ===")
    n_pivot = agg.pivot(on="ttr_bucket", index="category", values="n_fills").sort("category")
    cols_n = ["category"] + [c for c in ttr_order if c in n_pivot.columns]
    print(n_pivot.select(cols_n).to_pandas().to_string(index=False))
    _ = cat_order  # silence linter; used in chart order


def main() -> None:
    if not QUANT.exists():
        raise SystemExit(
            f"{QUANT} not found. Run `uv run pmm download --file quant.parquet` first."
        )
    if not MARKETS.exists():
        raise SystemExit(
            f"{MARKETS} not found. Run `uv run pmm download --file markets.parquet` first."
        )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    agg = run_aggregation()
    print_summary(agg)
    build_chart(agg)


if __name__ == "__main__":
    main()

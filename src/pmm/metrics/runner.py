"""Metrics runner.

Two engines:

  * "polars"  — uses the existing LazyFrame pipeline. Fine for small inputs
                (fixtures, orderfilled-fallback tests). OOMs on a 38GB parquet
                on 16GB RAM because its ``join_asof`` + ``rolling_sum_by`` +
                ``sort`` chain is non-streaming.

  * "duckdb"  — SQL pipeline. DuckDB's ASOF JOIN and window functions
                spill to disk when RAM fills, so this is what we ship to real
                data. Keeps memory bounded at ``SET memory_limit='12GB'``.

Auto-default: source files larger than ``DUCKDB_THRESHOLD_BYTES`` use duckdb,
smaller use polars. Callers can override with ``engine="polars"|"duckdb"``.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from pmm.metrics.markouts import markouts_per_fill
from pmm.metrics.midprice import attach_rolling_mid
from pmm.source import CANONICAL_COLUMNS, to_canonical_lazy
from pmm.validate import validate_canonical

HORIZONS = (1, 10, 60, 600, 3600)
MID_WINDOW_SECONDS = 300
DUCKDB_THRESHOLD_BYTES = 1_000_000_000  # 1 GB; anything bigger goes through DuckDB


def run_metrics(
    source_file: Path,
    source_kind: str,
    cache_dir: Path,
    engine: str | None = None,
    min_fills_per_market: int | None = None,
) -> dict[str, object]:
    """Compute per-maker scorecard from canonical or raw parquet.

    engine:
        "polars" (fixture/small), "duckdb" (real data), or None (auto).
    min_fills_per_market:
        If set (DuckDB engine only), filters out markets with fewer than
        this many fills before any heavy computation.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_file = Path(source_file)
    if engine is None:
        engine = "duckdb" if source_file.stat().st_size > DUCKDB_THRESHOLD_BYTES else "polars"

    if engine == "polars":
        return _run_polars(source_file, source_kind, cache_dir)
    if engine == "duckdb":
        return _run_duckdb(source_file, source_kind, cache_dir, min_fills_per_market)
    raise ValueError(f"unknown engine: {engine!r}")


# ---------------------------------------------------------------------------
# Polars path (fixture-scale)
# ---------------------------------------------------------------------------

def _scan_canonical(source_file: Path, source_kind: str) -> pl.LazyFrame:
    raw = pl.scan_parquet(source_file)
    raw_cols = set(raw.collect_schema().names())
    if set(CANONICAL_COLUMNS).issubset(raw_cols):
        return raw.select(CANONICAL_COLUMNS)
    if source_kind not in ("quant", "orderfilled"):
        raise ValueError(f"unknown source_kind: {source_kind!r}")
    return to_canonical_lazy(raw, source=source_kind)


def _run_polars(source_file: Path, source_kind: str, cache_dir: Path) -> dict[str, object]:
    lf = _scan_canonical(source_file, source_kind)
    validate_canonical(lf)

    with_mid = attach_rolling_mid(lf, window_seconds=MID_WINDOW_SECONDS)
    with_markouts = markouts_per_fill(with_mid, horizons=HORIZONS)

    final_mid = (
        with_mid.sort(["market_id", "timestamp"])
        .group_by("market_id")
        .agg(pl.col("mid").last().alias("final_mid"))
    )
    enriched = with_markouts.join(final_mid, on="market_id", how="left")

    signed_yes = (
        pl.when(pl.col("maker_side") == "BUY_YES")
        .then(pl.col("yes_amount"))
        .otherwise(-pl.col("yes_amount"))
    )
    signed_cash = (
        pl.when(pl.col("maker_side") == "BUY_YES")
        .then(-pl.col("usdc_amount"))
        .otherwise(pl.col("usdc_amount"))
    )
    enriched = enriched.with_columns(
        signed_yes.alias("_sy"),
        signed_cash.alias("_sc"),
        (signed_yes * pl.col("final_mid")).alias("_mtm_contrib"),
        ((pl.col("mid") - pl.col("price")) * signed_yes).alias("_sprc_contrib"),
        ((pl.col("final_mid") - pl.col("mid")) * signed_yes).alias("_hold_contrib"),
    )

    markout_aggs = [
        pl.col(f"markout_{h}s").mean().alias(f"markout_{h}s") for h in HORIZONS
    ]

    scorecard = (
        enriched.group_by("maker")
        .agg(
            pl.len().alias("n_fills"),
            pl.col("usdc_amount").sum().alias("usdc_volume"),
            pl.col("yes_amount").sum().alias("yes_volume"),
            pl.col("market_id").n_unique().alias("unique_markets"),
            pl.col("timestamp").min().alias("first_fill_ts"),
            pl.col("timestamp").max().alias("last_fill_ts"),
            pl.col("_sc").sum().alias("realized_pnl"),
            pl.col("_mtm_contrib").sum().alias("mtm_pnl"),
            pl.col("_sprc_contrib").sum().alias("spread_capture"),
            pl.col("_hold_contrib").sum().alias("holding_pnl"),
            pl.col("_sy").sum().alias("final_inventory_yes"),
            *markout_aggs,
        )
        .with_columns(
            (pl.col("realized_pnl") + pl.col("mtm_pnl")).alias("total_pnl"),
            (
                (pl.col("usdc_volume").rank("ordinal") - 1) / pl.len() * 10
            )
            .floor()
            .clip(0, 9)
            .cast(pl.Int64)
            .add(1)
            .alias("volume_decile"),
        )
        .sort("usdc_volume", descending=True)
    )

    out_path = cache_dir / "maker_scorecard.parquet"
    scorecard.sink_parquet(out_path)

    row_count = pl.scan_parquet(out_path).select(pl.len()).collect().item()
    return {"scorecard_rows": row_count, "engine": "polars"}


# ---------------------------------------------------------------------------
# DuckDB path (production / real data)
# ---------------------------------------------------------------------------

def _run_duckdb(
    source_file: Path,
    source_kind: str,
    cache_dir: Path,
    min_fills_per_market: int | None,
) -> dict[str, object]:
    import duckdb

    if source_kind not in ("quant", "orderfilled"):
        raise ValueError(f"unknown source_kind: {source_kind!r}")
    if source_kind == "orderfilled":
        raise NotImplementedError(
            "DuckDB path only implemented for 'quant' source. "
            "Use engine='polars' for orderfilled."
        )

    tmp_dir = cache_dir / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / "maker_scorecard.parquet"

    con = duckdb.connect()
    con.execute(f"SET memory_limit='12GB'")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    # Build the canonical view. Detect whether the input already has canonical
    # columns (fixture) or needs the quant-specific mapping.
    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{source_file}')"
    ).fetchall()
    col_names = {row[0] for row in schema}
    canonical_needed = not set(CANONICAL_COLUMNS).issubset(col_names)

    if canonical_needed:
        # quant.parquet schema → canonical. See docs/SCHEMA.md.
        # `side` is the taker's direction; invert for maker_side.
        canonical_sql = f"""
            CREATE OR REPLACE TEMP VIEW canonical AS
            SELECT
                LOWER(maker)                                             AS maker,
                condition_id                                             AS market_id,
                CAST(price AS DOUBLE)                                    AS price,
                CAST(token_amount AS DOUBLE)                             AS yes_amount,
                CAST(usd_amount AS DOUBLE)                               AS usdc_amount,
                CAST(timestamp AS BIGINT)                                AS timestamp,
                CASE WHEN side = 'BUY' THEN 'SELL_YES' ELSE 'BUY_YES' END AS maker_side
            FROM read_parquet('{source_file}')
            WHERE maker != taker
              AND price > 0 AND price < 1
              AND token_amount > 0 AND usd_amount > 0
        """
    else:
        canonical_sql = f"""
            CREATE OR REPLACE TEMP VIEW canonical AS
            SELECT
                maker,
                market_id,
                CAST(price AS DOUBLE)        AS price,
                CAST(yes_amount AS DOUBLE)   AS yes_amount,
                CAST(usdc_amount AS DOUBLE)  AS usdc_amount,
                CAST(timestamp AS BIGINT)    AS timestamp,
                maker_side
            FROM read_parquet('{source_file}')
        """
    con.execute(canonical_sql)

    # Apply min_fills_per_market as a second view if requested.
    if min_fills_per_market is not None and min_fills_per_market > 0:
        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW canonical_filtered AS
            SELECT * FROM canonical
            WHERE market_id IN (
                SELECT market_id FROM canonical
                GROUP BY market_id
                HAVING COUNT(*) >= {int(min_fills_per_market)}
            )
        """)
        base_view = "canonical_filtered"
    else:
        base_view = "canonical"

    # Empty-input guard.
    row_count = con.execute(f"SELECT COUNT(*) FROM {base_view}").fetchone()[0]
    if row_count == 0:
        raise ValueError(
            f"{base_view} is empty after filtering; refusing to compute metrics"
        )

    # Compute rolling 5-min VWAP mid per market (window function).
    # weight by yes_amount (share equivalent), matching the Polars estimator.
    with_mid_sql = f"""
        CREATE OR REPLACE TEMP VIEW with_mid AS
        SELECT
            *,
            SUM(price * yes_amount) OVER (
                PARTITION BY market_id
                ORDER BY timestamp
                RANGE BETWEEN {MID_WINDOW_SECONDS} PRECEDING AND CURRENT ROW
            )
            /
            NULLIF(
                SUM(yes_amount) OVER (
                    PARTITION BY market_id
                    ORDER BY timestamp
                    RANGE BETWEEN {MID_WINDOW_SECONDS} PRECEDING AND CURRENT ROW
                ),
                0
            ) AS mid
        FROM {base_view}
    """
    con.execute(with_mid_sql)

    # Stage 1: materialize with_mid to parquet so subsequent ASOF joins stream
    # instead of re-executing the window function. Also computes final_mid per
    # market in the same pass.
    stage1_path = tmp_dir / "stage1_with_mid.parquet"
    con.execute(f"""
        COPY (SELECT * FROM with_mid) TO '{stage1_path}' (FORMAT PARQUET)
    """)

    final_mid_path = tmp_dir / "final_mid.parquet"
    con.execute(f"""
        COPY (
            SELECT market_id, LAST(mid ORDER BY timestamp) AS final_mid
            FROM read_parquet('{stage1_path}')
            GROUP BY market_id
        ) TO '{final_mid_path}' (FORMAT PARQUET)
    """)

    # Stage 2: one ASOF pass per horizon. Each pass adds a markout_{h}s column
    # and writes to a new parquet. After all horizons, we have a single parquet
    # with all markout columns attached, ready for the final group_by.
    current_path = stage1_path
    for h in HORIZONS:
        next_path = tmp_dir / f"stage2_markout_{h}s.parquet"
        # ASOF LEFT JOIN picks the latest future_ts <= timestamp + h. We also
        # require future_ts > timestamp to prevent a fill from being its own
        # future (would zero out the markout for last-in-market trades).
        con.execute(f"""
            COPY (
                SELECT
                    t1.*,
                    CASE
                        WHEN t2.future_ts IS NULL THEN NULL
                        WHEN t2.future_ts <= t1.timestamp THEN NULL
                        WHEN t1.maker_side = 'BUY_YES'
                            THEN (t2.future_price - t1.price) * t1.yes_amount
                        ELSE (t1.price - t2.future_price) * t1.yes_amount
                    END AS markout_{h}s
                FROM read_parquet('{current_path}') t1
                ASOF LEFT JOIN (
                    SELECT market_id, timestamp AS future_ts, price AS future_price
                    FROM read_parquet('{stage1_path}')
                ) t2
                ON t1.market_id = t2.market_id AND t2.future_ts <= t1.timestamp + {h}
            ) TO '{next_path}' (FORMAT PARQUET)
        """)
        current_path = next_path

    # Stage 3: final aggregation. Join final_mid in, compute signed PnL
    # contributions, group by maker, write scorecard.
    markout_avg_exprs = ", ".join(
        f"AVG(markout_{h}s) AS markout_{h}s" for h in HORIZONS
    )
    con.execute(f"""
        COPY (
            WITH enriched AS (
                SELECT
                    e.*,
                    f.final_mid,
                    CASE WHEN e.maker_side = 'BUY_YES' THEN  e.yes_amount
                                                      ELSE -e.yes_amount END AS _sy,
                    CASE WHEN e.maker_side = 'BUY_YES' THEN -e.usdc_amount
                                                      ELSE  e.usdc_amount END AS _sc,
                    (CASE WHEN e.maker_side = 'BUY_YES' THEN  e.yes_amount
                                                        ELSE -e.yes_amount END)
                        * f.final_mid AS _mtm_contrib,
                    (e.mid - e.price)
                        * (CASE WHEN e.maker_side = 'BUY_YES' THEN  e.yes_amount
                                                              ELSE -e.yes_amount END)
                        AS _sprc_contrib,
                    (f.final_mid - e.mid)
                        * (CASE WHEN e.maker_side = 'BUY_YES' THEN  e.yes_amount
                                                              ELSE -e.yes_amount END)
                        AS _hold_contrib
                FROM read_parquet('{current_path}') e
                LEFT JOIN read_parquet('{final_mid_path}') f USING (market_id)
            ),
            by_maker AS (
                SELECT
                    maker,
                    COUNT(*)                          AS n_fills,
                    SUM(usdc_amount)                  AS usdc_volume,
                    SUM(yes_amount)                   AS yes_volume,
                    COUNT(DISTINCT market_id)         AS unique_markets,
                    MIN(timestamp)                    AS first_fill_ts,
                    MAX(timestamp)                    AS last_fill_ts,
                    SUM(_sc)                          AS realized_pnl,
                    SUM(_mtm_contrib)                 AS mtm_pnl,
                    SUM(_sprc_contrib)                AS spread_capture,
                    SUM(_hold_contrib)                AS holding_pnl,
                    SUM(_sy)                          AS final_inventory_yes,
                    {markout_avg_exprs}
                FROM enriched
                GROUP BY maker
            )
            SELECT
                *,
                realized_pnl + mtm_pnl AS total_pnl,
                LEAST(9, GREATEST(0,
                    CAST(FLOOR(
                        (ROW_NUMBER() OVER (ORDER BY usdc_volume) - 1)
                        * 10.0 / COUNT(*) OVER ()
                    ) AS BIGINT)
                )) + 1 AS volume_decile
            FROM by_maker
            ORDER BY usdc_volume DESC
        ) TO '{out_path}' (FORMAT PARQUET)
    """)

    row_count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{out_path}')"
    ).fetchone()[0]
    con.close()

    # Clean up staged parquet (~several GB on real data).
    for f in tmp_dir.glob("stage*.parquet"):
        f.unlink()
    (tmp_dir / "final_mid.parquet").unlink(missing_ok=True)

    return {"scorecard_rows": row_count, "engine": "duckdb"}

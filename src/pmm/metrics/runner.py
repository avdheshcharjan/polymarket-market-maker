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

# 1-hour horizon (3600s) excluded: the 5th ASOF consistently exhausts disk on
# a 16GB/66GB-free laptop. Many Polymarket markets also resolve within the
# hour, so longer horizons are dominated by resolution events rather than
# adverse selection. See TODOS.md to revisit on bigger hardware.
HORIZONS = (1, 10, 60, 600)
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
    import time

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
    # Clean up any stage artifacts from a previous crashed run so that the
    # COPY statements below do not trip on "file already exists".
    for _stale in tmp_dir.glob("stage*.parquet"):
        _stale.unlink(missing_ok=True)
    out_path = cache_dir / "maker_scorecard.parquet"

    def _log_stage(name: str, t_start: float, extra: str = "") -> None:
        elapsed = time.monotonic() - t_start
        suffix = f" | {extra}" if extra else ""
        print(f"[duckdb] {name}: {elapsed:6.1f}s{suffix}", flush=True)

    con = duckdb.connect()
    # Conservative thread count — ASOF JOINs at this scale scale out poorly
    # with high parallelism because each thread builds a partial hash table.
    # 2 threads × ~8 GB partial = 16 GB spill budget per ASOF, survivable on
    # 60-80 GB free disk.
    con.execute("SET threads=2")
    con.execute("SET memory_limit='10GB'")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    # Detect raw vs canonical schema.
    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{source_file}')"
    ).fetchall()
    col_names = {row[0] for row in schema}
    canonical_needed = not set(CANONICAL_COLUMNS).issubset(col_names)

    # ------------------------------------------------------------------
    # Stage 1: materialize canonical schema to parquet.
    #
    # Two wins:
    #   1. Hash market_id string → int64 once. Every downstream join + group
    #      operates on 8-byte ints instead of variable-length strings. DuckDB
    #      hash tables are ~4x smaller on int64 partition keys.
    #   2. Applies row-level filters (self-match, price bounds, size > 0)
    #      once. Every downstream pass reads a smaller dataset.
    # ------------------------------------------------------------------
    canonical_path = tmp_dir / "stage1_canonical.parquet"
    if canonical_needed:
        canonical_project = """
            LOWER(maker)                                              AS maker,
            hash(condition_id)                                        AS market_id,
            CAST(price AS DOUBLE)                                     AS price,
            CAST(token_amount AS DOUBLE)                              AS yes_amount,
            CAST(usd_amount AS DOUBLE)                                AS usdc_amount,
            CAST(timestamp AS BIGINT)                                 AS timestamp,
            CASE WHEN side = 'BUY' THEN 'SELL_YES' ELSE 'BUY_YES' END AS maker_side
        """
        filter_clause = """
            maker != taker
              AND price > 0 AND price < 1
              AND token_amount > 0 AND usd_amount > 0
        """
    else:
        # Fixture path: already canonical. Hash the (string) market_id for
        # parity with the real-data path.
        canonical_project = """
            maker,
            hash(market_id)              AS market_id,
            CAST(price AS DOUBLE)        AS price,
            CAST(yes_amount AS DOUBLE)   AS yes_amount,
            CAST(usdc_amount AS DOUBLE)  AS usdc_amount,
            CAST(timestamp AS BIGINT)    AS timestamp,
            maker_side
        """
        filter_clause = "TRUE"

    t0 = time.monotonic()
    if min_fills_per_market is not None and min_fills_per_market > 0:
        # Nested CTE: compute canonical rows, then keep only markets with
        # >= N fills. One pass over the source parquet.
        con.execute(f"""
            COPY (
                WITH base AS (
                    SELECT {canonical_project}
                    FROM read_parquet('{source_file}')
                    WHERE {filter_clause}
                ),
                big_markets AS (
                    SELECT market_id
                    FROM base
                    GROUP BY market_id
                    HAVING COUNT(*) >= {int(min_fills_per_market)}
                )
                SELECT base.*
                FROM base
                JOIN big_markets USING (market_id)
            ) TO '{canonical_path}' (FORMAT PARQUET)
        """)
    else:
        con.execute(f"""
            COPY (
                SELECT {canonical_project}
                FROM read_parquet('{source_file}')
                WHERE {filter_clause}
            ) TO '{canonical_path}' (FORMAT PARQUET)
        """)

    # Empty-input guard.
    row_count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{canonical_path}')"
    ).fetchone()[0]
    if row_count == 0:
        raise ValueError(
            "canonical dataset is empty after filtering; refusing to compute metrics"
        )
    _log_stage("stage1 canonical", t0, extra=f"{row_count:,} rows")

    # ------------------------------------------------------------------
    # Stage 2: compute rolling 5-min VWAP mid per market and materialize.
    # Also compute final_mid per market AND a narrow right-side table for
    # the ASOF joins in stage 3 (see eng review finding 4).
    # ------------------------------------------------------------------
    t0 = time.monotonic()
    with_mid_path = tmp_dir / "stage2_with_mid.parquet"
    con.execute(f"""
        COPY (
            SELECT
                *,
                SUM(price * yes_amount) OVER w
                / NULLIF(SUM(yes_amount) OVER w, 0) AS mid
            FROM read_parquet('{canonical_path}')
            WINDOW w AS (
                PARTITION BY market_id
                ORDER BY timestamp
                RANGE BETWEEN {MID_WINDOW_SECONDS} PRECEDING AND CURRENT ROW
            )
        ) TO '{with_mid_path}' (FORMAT PARQUET)
    """)
    # Drop canonical_path; with_mid_path has everything we need.
    canonical_path.unlink()
    _log_stage("stage2 rolling mid", t0)

    t0 = time.monotonic()
    final_mid_path = tmp_dir / "stage2_final_mid.parquet"
    con.execute(f"""
        COPY (
            SELECT market_id, LAST(mid ORDER BY timestamp) AS final_mid
            FROM read_parquet('{with_mid_path}')
            GROUP BY market_id
        ) TO '{final_mid_path}' (FORMAT PARQUET)
    """)
    _log_stage("stage2 final_mid", t0)

    # Narrow right-side parquet for the 5 ASOF joins in stage 3. Without this,
    # each ASOF scans with_mid_path (8 columns × 568M rows ≈ 28 GB). The right
    # side only needs 3 columns (market_id, future_ts, future_price), so the
    # narrow parquet is ~7 GB instead of 28 GB, and DuckDB can reuse the file
    # across all 5 ASOFs cheaply.
    t0 = time.monotonic()
    right_side_path = tmp_dir / "stage2_right_side.parquet"
    con.execute(f"""
        COPY (
            SELECT market_id, timestamp AS future_ts, price AS future_price
            FROM read_parquet('{with_mid_path}')
            ORDER BY market_id, future_ts
        ) TO '{right_side_path}' (FORMAT PARQUET)
    """)
    _log_stage("stage2 right-side cache", t0)

    # Free with_mid_path before stage 3 begins. final_mid was already computed
    # (line ~306) and the right-side copy is on disk. The first ASOF of stage 3
    # reads from with_mid_path only as its LEFT side — but we'll switch it to
    # read from a fresh `current_path` that starts equal to with_mid_path. So
    # we need with_mid_path on disk through the FIRST stage-3 iteration, then
    # the first ASOF's output replaces it.
    #
    # Therefore: unlink with_mid_path AFTER the first iteration, delete
    # current_path after every subsequent iteration. This is what the loop
    # below does. Keeping the decision local to the loop keeps the reader
    # from having to track intermediate file lifetimes across the function.

    # ------------------------------------------------------------------
    # Stage 3: compute markouts one horizon at a time, writing a new
    # intermediate parquet per pass and deleting the prior one.
    #
    # Why staged, not a single SELECT with 4 ASOFs: at 300M+ rows each ASOF
    # builds a hash table against the right-side parquet. DuckDB spills
    # those hash tables to its temp directory. Several ASOFs concurrently
    # means several hash tables materializing simultaneously, plus the
    # final output. Total peak disk exceeded 70 GB on the real-data run
    # with 5 horizons. Staging keeps peak at ~2 × (one intermediate).
    #
    # Correctness: forward-ASOF semantics. `r.future_ts >= t.timestamp + 1`
    # picks the smallest strictly-later future fill; the CASE discards
    # matches outside the horizon.
    # ------------------------------------------------------------------
    current_path = with_mid_path
    for h in HORIZONS:
        t0 = time.monotonic()
        next_path = tmp_dir / f"stage3_markout_{h}s.parquet"
        con.execute(f"""
            COPY (
                SELECT
                    t.*,
                    CASE
                        WHEN r.future_ts IS NULL
                            OR r.future_ts > t.timestamp + {h} THEN NULL
                        WHEN t.maker_side = 'BUY_YES'
                            THEN (r.future_price - t.price) * t.yes_amount
                        ELSE (t.price - r.future_price) * t.yes_amount
                    END AS markout_{h}s
                FROM read_parquet('{current_path}') t
                ASOF LEFT JOIN (
                    SELECT market_id, future_ts, future_price
                    FROM read_parquet('{right_side_path}')
                ) r
                ON t.market_id = r.market_id
                AND t.timestamp + 1 <= r.future_ts
            ) TO '{next_path}' (FORMAT PARQUET)
        """)
        # Delete the prior intermediate before continuing so peak disk stays
        # bounded at ~2 × (one intermediate). On iteration 0, the prior
        # intermediate IS with_mid_path (~13 GB on real data), so unlinking it
        # here reclaims that space before the next ASOF starts.
        current_path.unlink(missing_ok=True)
        current_path = next_path
        _log_stage(f"stage3 markout_{h}s", t0)
    with_markouts_path = current_path

    # ------------------------------------------------------------------
    # Stage 4: final aggregation. Join final_mid in, compute signed PnL
    # contributions, group by maker, write scorecard.
    # ------------------------------------------------------------------
    t0 = time.monotonic()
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
                FROM read_parquet('{with_markouts_path}') e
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
    _log_stage("stage4 scorecard", t0, extra=f"{row_count:,} makers")
    con.close()

    # Clean up staged parquet (~several GB on real data).
    for f in tmp_dir.glob("stage*.parquet"):
        f.unlink(missing_ok=True)

    return {"scorecard_rows": row_count, "engine": "duckdb"}

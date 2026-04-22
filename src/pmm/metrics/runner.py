"""Single-pass metrics runner.

Reads the source parquet via scan_parquet, converts to canonical columns
(if needed), validates schema, then computes all per-maker metrics in one
consolidated group_by. Result is streamed to cache/maker_scorecard.parquet
via sink_parquet — no full materialization of the fills frame.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from pmm.metrics.markouts import markouts_per_fill
from pmm.metrics.midprice import attach_rolling_mid
from pmm.source import CANONICAL_COLUMNS, to_canonical
from pmm.validate import validate_canonical

HORIZONS = (1, 10, 60, 600, 3600)
MID_WINDOW_SECONDS = 300


def _scan_canonical(source_file: Path, source_kind: str) -> pl.LazyFrame:
    """Return a LazyFrame in canonical schema.

    If the file is already canonical (e.g. the test fixture), pass it through
    to keep everything lazy. If not (real quant.parquet with its native column
    names), materialize and run to_canonical, then re-lazify. The materialize
    hit is unavoidable for real data and is what streaming sink_parquet is
    designed for downstream.
    """
    raw = pl.scan_parquet(source_file)
    raw_cols = set(raw.collect_schema().names())
    if set(CANONICAL_COLUMNS).issubset(raw_cols):
        return raw.select(CANONICAL_COLUMNS)
    if source_kind not in ("quant", "orderfilled"):
        raise ValueError(f"unknown source_kind: {source_kind!r}")
    # Non-canonical real data: adapt, then re-lazify.
    df = raw.collect()
    return to_canonical(df, source=source_kind).lazy()


def run_metrics(
    source_file: Path,
    source_kind: str,
    cache_dir: Path,
) -> dict[str, int]:
    cache_dir.mkdir(parents=True, exist_ok=True)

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
        # Per-row PnL contributions. Sum across rows inside group_by.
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
    # sink_parquet streams the write; peak RAM scales with group_by result,
    # which is tiny (thousands of rows), not with input size (hundreds of millions).
    scorecard.sink_parquet(out_path)

    row_count = pl.scan_parquet(out_path).select(pl.len()).collect().item()
    return {"scorecard_rows": row_count}

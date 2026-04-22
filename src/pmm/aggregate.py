"""Per-maker base aggregations. Lazy throughout."""
from __future__ import annotations

import polars as pl


def per_maker_base(lf: pl.LazyFrame) -> pl.LazyFrame:
    """One row per maker with volume, fill count, markets, date span, decile.

    Deciles: 1 = lowest-volume decile, 10 = highest.
    """
    agg = (
        lf.group_by("maker")
        .agg(
            pl.len().alias("n_fills"),
            pl.col("usdc_amount").sum().alias("usdc_volume"),
            pl.col("yes_amount").sum().alias("yes_volume"),
            pl.col("market_id").n_unique().alias("unique_markets"),
            pl.col("timestamp").min().alias("first_fill_ts"),
            pl.col("timestamp").max().alias("last_fill_ts"),
        )
        .with_columns(
            ((pl.col("last_fill_ts") - pl.col("first_fill_ts")) / 86400.0).alias(
                "active_days"
            ),
        )
    )

    return agg.with_columns(
        (
            (pl.col("usdc_volume").rank("ordinal") - 1) / pl.len() * 10
        )
        .floor()
        .clip(0, 9)
        .cast(pl.Int64)
        .add(1)
        .alias("volume_decile")
    )

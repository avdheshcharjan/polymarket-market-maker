"""Adverse-selection markouts — the headline metric.

For each fill, compare fill price to a "future price" `H` seconds later in the
same market. Signed so positive = good for the maker:

    BUY_YES : (future_price - price) * yes_amount
    SELL_YES: (price - future_price) * yes_amount

Future price is approximated by the last observed trade price in the same
market at or before `timestamp + H`, via an as-of join.

We use last-trade-price as a mid proxy because the dataset has no quote/book
snapshot. This is standard microstructure practice when only trades are
available.
"""
from __future__ import annotations

from collections.abc import Iterable

import polars as pl


def markouts_per_fill(
    lf: pl.LazyFrame,
    horizons: Iterable[int] = (1, 10, 60, 600, 3600),
) -> pl.LazyFrame:
    """Attach `markout_{h}s` columns to each fill, one per horizon."""
    horizons = tuple(horizons)
    base_cols = lf.collect_schema().names()

    # Lookup table of (market_id, future_ts, future_price) sorted for as-of join.
    future_prices = (
        lf.select(
            "market_id",
            pl.col("timestamp").alias("future_ts"),
            pl.col("price").alias("future_price"),
        )
        .sort(["market_id", "future_ts"])
    )

    out = lf.sort(["market_id", "timestamp"])
    for h in horizons:
        col = f"markout_{h}s"
        out = (
            out.with_columns((pl.col("timestamp") + h).alias("_target_ts"))
            .join_asof(
                future_prices,
                left_on="_target_ts",
                right_on="future_ts",
                by="market_id",
                strategy="backward",
            )
            .with_columns(
                (
                    pl.when(pl.col("maker_side") == "BUY_YES")
                    .then(pl.col("future_price") - pl.col("price"))
                    .otherwise(pl.col("price") - pl.col("future_price"))
                    * pl.col("yes_amount")
                ).alias(col)
            )
            .drop("_target_ts", "future_price", "future_ts")
        )

    return out.select(*base_cols, *(f"markout_{h}s" for h in horizons))


def markouts_by_decile(
    lf: pl.LazyFrame,
    horizons: Iterable[int] = (1, 10, 60, 600, 3600),
) -> pl.LazyFrame:
    """Mean + volume-weighted mean markout per (volume_decile, horizon).

    Expects a `volume_decile` column on `lf` (attach via per_maker_base join
    before calling).
    """
    horizons = tuple(horizons)
    with_markouts = markouts_per_fill(lf, horizons=horizons)

    frames: list[pl.LazyFrame] = []
    for h in horizons:
        col = f"markout_{h}s"
        frame = (
            with_markouts.filter(pl.col(col).is_not_null())
            .group_by("volume_decile")
            .agg(
                pl.col(col).mean().alias("mean_markout"),
                (
                    (pl.col(col) * pl.col("yes_amount")).sum()
                    / pl.col("yes_amount").sum()
                ).alias("vol_weighted_markout"),
                pl.len().alias("n_fills"),
            )
            .with_columns(pl.lit(h).alias("horizon_s"))
        )
        frames.append(frame)
    return pl.concat(frames, how="vertical")

"""Adverse-selection markouts — the headline metric.

For each fill, compare fill price to a "future price" `H` seconds later in the
same market. Signed so positive = good for the maker:

    BUY_YES : (future_price - price) * yes_amount
    SELL_YES: (price - future_price) * yes_amount

Future price is approximated by the last observed trade price STRICTLY AFTER
the fill and at or before `timestamp + H`, via an as-of join. Rows with no
future trade in the horizon (last fill in a market, or same-second ties only)
get NULL markout — they are excluded from decile aggregation, with `n_fills`
tracked per horizon so we know how much was dropped.

Using last-trade-price as a mid proxy introduces a small direction bias (the
observed price incorporates aggressor side). Documented in the methodology
note. No order-book snapshot is available in the dataset.
"""
from __future__ import annotations

from collections.abc import Iterable

import polars as pl


def markouts_per_fill(
    lf: pl.LazyFrame,
    horizons: Iterable[int] = (1, 10, 60, 600, 3600),
) -> pl.LazyFrame:
    """Attach `markout_{h}s` columns to each fill, one per horizon.

    Self-match prevention: the as-of join picks the last trade with
    ``future_ts <= timestamp + h``. To prevent a fill from being its own
    future (which contaminates short-horizon markouts, especially the last
    trade in a market), we require ``future_ts > timestamp``; otherwise the
    markout is NULL.
    """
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

    # Use forward-asof semantics: find the SMALLEST `future_ts >= timestamp + 1`,
    # i.e. the nearest genuinely later fill. Then check it lies within horizon
    # H; otherwise NULL.
    #
    # The naive backward-asof ("largest future_ts <= timestamp + h") picks
    # self-matches when two fills share a timestamp — it returns the fill
    # itself as its own future, which leaks zero-markout noise into
    # short-horizon averages. Testing with a post-filter does not fix this:
    # once the ASOF commits to the self row, a genuinely later fill that was
    # also within [timestamp, timestamp+h] is lost. Forward-asof fixes both
    # issues because we only match strictly-later rows in the first place.
    out = lf.sort(["market_id", "timestamp"])
    for h in horizons:
        col = f"markout_{h}s"
        raw_markout = (
            pl.when(pl.col("maker_side") == "BUY_YES")
            .then(pl.col("future_price") - pl.col("price"))
            .otherwise(pl.col("price") - pl.col("future_price"))
            * pl.col("yes_amount")
        )
        within_horizon = (
            pl.when(
                pl.col("future_ts").is_not_null()
                & (pl.col("future_ts") <= pl.col("timestamp") + h)
                & (pl.col("future_ts") > pl.col("timestamp"))
            )
            .then(raw_markout)
            .otherwise(pl.lit(None, dtype=pl.Float64))
        )
        out = (
            out.with_columns((pl.col("timestamp") + 1).alias("_strict_future_ts"))
            .join_asof(
                future_prices,
                left_on="_strict_future_ts",
                right_on="future_ts",
                by="market_id",
                strategy="forward",
            )
            .with_columns(within_horizon.alias(col))
            .drop("_strict_future_ts", "future_price", "future_ts")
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

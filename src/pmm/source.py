"""Source-agnostic column mapping.

Downstream metrics code always sees canonical columns. This module maps raw
parquet rows (from either quant.parquet or the orderfilled_part*.parquet
fallback) into the canonical schema.

quant.parquet column semantics documented in docs/SCHEMA.md.
"""
from __future__ import annotations

import polars as pl

CANONICAL_COLUMNS = (
    "maker",        # str, lowercase address
    "market_id",    # str, on-chain condition id
    "price",        # float, USDC per YES, in (0, 1)
    "yes_amount",   # float, YES tokens traded
    "usdc_amount",  # float, USDC leg size
    "timestamp",    # int64, unix seconds
    "maker_side",   # str, "BUY_YES" or "SELL_YES"
)


def to_canonical(df: pl.DataFrame, source: str) -> pl.DataFrame:
    """Map a raw DataFrame to the canonical schema.

    `source` is one of:
      - "quant"       — quant.parquet (price + token_amount + usd_amount + side)
      - "orderfilled" — raw OrderFilled rows with YES/USDC legs
    """
    if source == "quant":
        return _from_quant(df)
    if source == "orderfilled":
        return _from_orderfilled(df)
    raise ValueError(f"unknown source: {source!r}")


def _from_quant(df: pl.DataFrame) -> pl.DataFrame:
    # See docs/SCHEMA.md. `side` is the taker's direction; invert for maker_side.
    return (
        df.filter(
            (pl.col("maker") != pl.col("taker"))
            & (pl.col("price") > 0)
            & (pl.col("price") < 1)
            & (pl.col("token_amount") > 0)
            & (pl.col("usd_amount") > 0)
        )
        .with_columns(
            pl.col("maker").str.to_lowercase().alias("maker"),
            pl.col("condition_id").alias("market_id"),
            pl.col("token_amount").alias("yes_amount"),
            pl.col("usd_amount").alias("usdc_amount"),
            pl.col("timestamp").cast(pl.Int64).alias("timestamp"),
            (
                pl.when(pl.col("side") == "BUY")
                .then(pl.lit("SELL_YES"))
                .otherwise(pl.lit("BUY_YES"))
            ).alias("maker_side"),
        )
        .select(CANONICAL_COLUMNS)
    )


def _from_orderfilled(df: pl.DataFrame) -> pl.DataFrame:
    YES, USDC = "yes", "usdc"
    invalid = df.filter(
        ~(
            ((pl.col("maker_asset_id") == YES) & (pl.col("taker_asset_id") == USDC))
            | ((pl.col("maker_asset_id") == USDC) & (pl.col("taker_asset_id") == YES))
        )
    )
    if invalid.height > 0:
        raise ValueError(
            f"expected YES/USDC pair; got {invalid.height} non-conforming rows"
        )

    maker_delivers_yes = pl.col("maker_asset_id") == YES
    return (
        df.with_columns(
            pl.col("maker").str.to_lowercase().alias("maker"),
            pl.col("condition_id").alias("market_id"),
            pl.when(maker_delivers_yes)
            .then(pl.col("maker_amount_filled").cast(pl.Float64))
            .otherwise(pl.col("taker_amount_filled").cast(pl.Float64))
            .alias("yes_amount"),
            pl.when(maker_delivers_yes)
            .then(pl.col("taker_amount_filled").cast(pl.Float64))
            .otherwise(pl.col("maker_amount_filled").cast(pl.Float64))
            .alias("usdc_amount"),
            pl.when(maker_delivers_yes)
            .then(pl.lit("SELL_YES"))
            .otherwise(pl.lit("BUY_YES"))
            .alias("maker_side"),
            pl.col("timestamp").cast(pl.Int64).alias("timestamp"),
        )
        .with_columns(
            (pl.col("usdc_amount") / pl.col("yes_amount")).alias("price"),
        )
        .select(CANONICAL_COLUMNS)
    )

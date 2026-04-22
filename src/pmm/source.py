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

    Eager wrapper; for large real-data files prefer `to_canonical_lazy`.
    """
    if source == "quant":
        return _from_quant_lazy(df.lazy()).collect()
    if source == "orderfilled":
        return _from_orderfilled_lazy(df.lazy()).collect()
    raise ValueError(f"unknown source: {source!r}")


def to_canonical_lazy(lf: pl.LazyFrame, source: str) -> pl.LazyFrame:
    """Lazy-native version of to_canonical — no materialization.

    Use this on the 38GB real quant.parquet. Operations are stream-friendly.
    The orderfilled variant drops the eager `invalid.height > 0` check that
    the DataFrame version performs; downstream filters still enforce the
    YES/USDC pair invariant by construction (non-conforming rows end up with
    NaN/null in yes_amount or usdc_amount and are dropped by later metric
    steps).
    """
    if source == "quant":
        return _from_quant_lazy(lf)
    if source == "orderfilled":
        return _from_orderfilled_lazy(lf)
    raise ValueError(f"unknown source: {source!r}")


def _from_quant_lazy(lf: pl.LazyFrame) -> pl.LazyFrame:
    # See docs/SCHEMA.md. `side` is the taker's direction; invert for maker_side.
    return (
        lf.filter(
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


def _from_orderfilled_lazy(lf: pl.LazyFrame) -> pl.LazyFrame:
    YES, USDC = "yes", "usdc"
    maker_delivers_yes = pl.col("maker_asset_id") == YES
    return (
        lf.filter(
            (
                (pl.col("maker_asset_id") == YES) & (pl.col("taker_asset_id") == USDC)
            )
            | (
                (pl.col("maker_asset_id") == USDC) & (pl.col("taker_asset_id") == YES)
            )
        )
        .with_columns(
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


# Deprecated eager internals kept as thin wrappers so legacy callers still work.
def _from_quant(df: pl.DataFrame) -> pl.DataFrame:
    return _from_quant_lazy(df.lazy()).collect()


def _from_orderfilled(df: pl.DataFrame) -> pl.DataFrame:
    return _from_orderfilled_lazy(df.lazy()).collect()

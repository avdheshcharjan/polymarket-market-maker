"""Per-market rolling volume-weighted mid price.

Used as the reference mid in both markouts and PnL. VWAP over a trailing
time window avoids the "mid is the same as the fill price" tautology that
would zero out spread_capture.
"""

from __future__ import annotations

import polars as pl


def attach_rolling_mid(lf: pl.LazyFrame, window_seconds: int = 300) -> pl.LazyFrame:
    """Attach a `mid` column = trailing USDC-volume-weighted mean price per market."""
    return (
        lf.sort(["market_id", "timestamp"])
        .with_columns(
            # timestamp is unix seconds; Polars' Datetime needs ms/us/ns, so
            # multiply into ms before casting.
            (pl.col("timestamp") * 1_000).cast(pl.Datetime("ms")).alias("_ts_dt")
        )
        .with_columns(
            # Standard VWAP: Σ(price × size) / Σ(size). The "size" here is
            # yes_amount (the share-equivalent), not usdc_amount. That keeps
            # this identical to sum(usdc_amount) / sum(yes_amount) by the
            # identity price = usdc/yes.
            (
                (pl.col("price") * pl.col("yes_amount"))
                .rolling_sum_by("_ts_dt", window_size=f"{window_seconds}s")
                .over("market_id")
                / pl.col("yes_amount")
                .rolling_sum_by("_ts_dt", window_size=f"{window_seconds}s")
                .over("market_id")
            ).alias("mid")
        )
        .drop("_ts_dt")
    )

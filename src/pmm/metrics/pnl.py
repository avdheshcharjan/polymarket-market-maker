"""Additive per-maker PnL decomposition.

Identity (held per maker):
    total_pnl == realized_pnl + mtm_pnl == spread_capture + holding_pnl

Column semantics (all signed by the maker's side):
    signed_yes = +yes_amount if BUY_YES else -yes_amount
    signed_cash = -usdc_amount if BUY_YES else +usdc_amount

    realized_pnl   = Σ signed_cash                          (cash P&L from fills)
    mtm_pnl        = Σ signed_yes × final_mid               (mark residual inventory)
    spread_capture = Σ (mid − price) × signed_yes           (inside-mid revenue)
    holding_pnl    = Σ (final_mid − mid) × signed_yes       (MTM on carry to close)

Inputs to pnl_decomposition(lf, final_mid_per_market):
  lf: LazyFrame with maker, market_id, timestamp, price, mid,
      yes_amount, usdc_amount, maker_side.
  final_mid_per_market: dict mapping market_id → final mid price (float).

`mid` is the reference mid at each fill, supplied upstream by a rolling
estimator (see pmm.metrics.midprice). Tests pass it explicitly.
"""
from __future__ import annotations

import polars as pl


def _signed_yes() -> pl.Expr:
    return (
        pl.when(pl.col("maker_side") == "BUY_YES")
        .then(pl.col("yes_amount"))
        .otherwise(-pl.col("yes_amount"))
    )


def _signed_cash() -> pl.Expr:
    return (
        pl.when(pl.col("maker_side") == "BUY_YES")
        .then(-pl.col("usdc_amount"))
        .otherwise(pl.col("usdc_amount"))
    )


def pnl_decomposition(
    lf: pl.LazyFrame,
    final_mid_per_market: dict[str, float],
) -> pl.LazyFrame:
    final_mid_df = pl.DataFrame(
        {
            "market_id": list(final_mid_per_market),
            "final_mid": list(final_mid_per_market.values()),
        }
    ).lazy()

    enriched = (
        lf.join(final_mid_df, on="market_id", how="left")
        .with_columns(
            _signed_yes().alias("_signed_yes"),
            _signed_cash().alias("_signed_cash"),
        )
        .with_columns(
            (pl.col("_signed_yes") * pl.col("final_mid")).alias("_mtm_contrib"),
            ((pl.col("mid") - pl.col("price")) * pl.col("_signed_yes")).alias("_sc_contrib"),
            ((pl.col("final_mid") - pl.col("mid")) * pl.col("_signed_yes")).alias("_hp_contrib"),
        )
    )

    return (
        enriched.group_by("maker")
        .agg(
            pl.col("_signed_cash").sum().alias("realized_pnl"),
            pl.col("_mtm_contrib").sum().alias("mtm_pnl"),
            pl.col("_sc_contrib").sum().alias("spread_capture"),
            pl.col("_hp_contrib").sum().alias("holding_pnl"),
            pl.col("_signed_yes").sum().alias("final_inventory_yes"),
        )
        .with_columns(
            (pl.col("realized_pnl") + pl.col("mtm_pnl")).alias("total_pnl")
        )
    )

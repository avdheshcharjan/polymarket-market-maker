"""Boundary validation for canonical LazyFrames.

Fail loud at the runner's entry. A silent missing column or empty dataset
would produce a null-filled scorecard that looks plausible but isn't.
"""

from __future__ import annotations

import polars as pl

from pmm.source import CANONICAL_COLUMNS


def validate_canonical(lf: pl.LazyFrame) -> None:
    cols = set(lf.collect_schema().names())
    missing = set(CANONICAL_COLUMNS) - cols
    if missing:
        raise ValueError(f"canonical schema missing columns: {sorted(missing)}")
    row_count = lf.select(pl.len()).collect().item()
    if row_count == 0:
        raise ValueError("canonical LazyFrame is empty; refusing to compute metrics")

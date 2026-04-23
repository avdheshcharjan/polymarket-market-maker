"""pmm — Polymarket market-maker analyzer."""

from __future__ import annotations

import polars as pl

_MIN_POLARS = (1, 0, 0)
_actual = tuple(int(x) for x in pl.__version__.split(".")[:3])
if _actual < _MIN_POLARS:
    raise RuntimeError(
        f"polars >= {_MIN_POLARS} required; got {pl.__version__}. "
        f"sink_parquet streaming requires 1.x."
    )

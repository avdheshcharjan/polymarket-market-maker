"""Generate a small synthetic canonical-schema fixture for unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

OUT = Path(__file__).parent


def build(n: int = 10_000, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    makers = [f"0xmaker{i:03d}" for i in range(20)]
    markets = [f"0xmarket{i:02d}" for i in range(10)]

    maker_idx = rng.integers(0, len(makers), n)
    market_idx = rng.integers(0, len(markets), n)
    base_ts = 1_700_000_000
    ts = base_ts + np.sort(rng.integers(0, 30 * 86400, n))

    prices = np.clip(rng.normal(0.5, 0.15, n), 0.01, 0.99)
    yes_amt = rng.uniform(1, 1000, n)
    usdc_amt = yes_amt * prices
    sides = rng.choice(["BUY_YES", "SELL_YES"], n)

    return pl.DataFrame(
        {
            "maker": [makers[i] for i in maker_idx],
            "market_id": [markets[i] for i in market_idx],
            "price": prices,
            "yes_amount": yes_amt,
            "usdc_amount": usdc_amt,
            "timestamp": ts.astype(np.int64),
            "maker_side": sides,
        }
    )


def main() -> None:
    df = build()
    out = OUT / "canonical_small.parquet"
    df.write_parquet(out)
    print(f"wrote {out} ({df.height} rows)")


if __name__ == "__main__":
    main()

import numpy as np
import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from pmm.metrics.pnl import pnl_decomposition


def test_pnl_flat_roundtrip():
    # Buy 100 YES @ 0.40 then sell 100 YES @ 0.60. Inventory flat.
    # realized = -40 + 60 = 20. mtm = 0. total = 20.
    # With mid = 0.50 at both fills, final_mid = 0.50:
    #   signed_yes: +100, -100
    #   spread_capture: (0.50-0.40)*(+100) + (0.50-0.60)*(-100) = 10 + 10 = 20
    #   holding_pnl:   (0.50-0.50)*100 + (0.50-0.50)*(-100) = 0
    #   sum = 20 ✓
    df = pl.DataFrame(
        {
            "maker": ["a", "a"],
            "market_id": ["m", "m"],
            "timestamp": [100, 200],
            "price": [0.40, 0.60],
            "mid": [0.50, 0.50],
            "yes_amount": [100.0, 100.0],
            "usdc_amount": [40.0, 60.0],
            "maker_side": ["BUY_YES", "SELL_YES"],
        }
    )
    out = pnl_decomposition(df.lazy(), final_mid_per_market={"m": 0.50}).collect()
    r = out.row(0, named=True)
    assert abs(r["total_pnl"] - 20.0) < 1e-9
    assert abs(r["realized_pnl"] - 20.0) < 1e-9
    assert abs(r["mtm_pnl"]) < 1e-9
    assert abs(r["spread_capture"] - 20.0) < 1e-9
    assert abs(r["holding_pnl"]) < 1e-9
    assert abs(r["spread_capture"] + r["holding_pnl"] - r["total_pnl"]) < 1e-9


@given(
    n=st.integers(min_value=2, max_value=50),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=50, deadline=None)
def test_pnl_sum_identity(n: int, seed: int):
    rng = np.random.default_rng(seed)
    prices = rng.uniform(0.05, 0.95, n).astype(float)
    mids = np.clip(prices + rng.normal(0, 0.01, n), 0.01, 0.99)
    sides = rng.choice(["BUY_YES", "SELL_YES"], n)
    yes = rng.uniform(1, 100, n)
    usdc = yes * prices
    final_mid = float(mids[-1])

    df = pl.DataFrame(
        {
            "maker": ["m"] * n,
            "market_id": ["k"] * n,
            "timestamp": list(range(n)),
            "price": prices,
            "mid": mids,
            "yes_amount": yes,
            "usdc_amount": usdc,
            "maker_side": sides.tolist(),
        }
    )
    out = pnl_decomposition(df.lazy(), final_mid_per_market={"k": final_mid}).collect()
    r = out.row(0, named=True)
    # Core identity: total = spread_capture + holding_pnl
    assert abs(r["spread_capture"] + r["holding_pnl"] - r["total_pnl"]) < 1e-4
    # And total = realized + mtm
    assert abs(r["realized_pnl"] + r["mtm_pnl"] - r["total_pnl"]) < 1e-4


def test_pnl_multiple_makers():
    df = pl.DataFrame(
        {
            "maker": ["a", "b", "a", "b"],
            "market_id": ["m", "m", "m", "m"],
            "timestamp": [100, 110, 120, 130],
            "price": [0.50, 0.50, 0.50, 0.50],
            "mid": [0.50, 0.50, 0.50, 0.50],
            "yes_amount": [10.0, 10.0, 10.0, 10.0],
            "usdc_amount": [5.0, 5.0, 5.0, 5.0],
            "maker_side": ["BUY_YES", "SELL_YES", "SELL_YES", "BUY_YES"],
        }
    )
    out = pnl_decomposition(df.lazy(), final_mid_per_market={"m": 0.50}).collect()
    assert out.height == 2
    for row in out.iter_rows(named=True):
        # Every maker's components sum to total.
        assert abs(row["spread_capture"] + row["holding_pnl"] - row["total_pnl"]) < 1e-9

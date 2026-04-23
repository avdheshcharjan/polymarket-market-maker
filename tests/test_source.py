from __future__ import annotations

import polars as pl

from pmm.source import CANONICAL_COLUMNS, to_canonical


def test_to_canonical_renames_quant_columns():
    # Quant parquet schema (from docs/SCHEMA.md):
    #   timestamp, condition_id, price, token_amount, usd_amount, side, maker, taker
    df = pl.DataFrame(
        {
            "timestamp": [1_700_000_000, 1_700_000_010],
            "condition_id": ["0xcondA", "0xcondA"],
            "market_id": ["mA", "mA"],  # present but unused
            "price": [0.40, 0.60],
            "token_amount": [100.0, 50.0],
            "usd_amount": [40.0, 30.0],
            "side": ["BUY", "SELL"],
            "maker": ["0xMakerA", "0xMakerB"],
            "taker": ["0xTakerX", "0xTakerY"],
        }
    )
    out = to_canonical(df, source="quant")
    assert set(out.columns) == set(CANONICAL_COLUMNS)
    # side=BUY → taker bought YES → maker sold YES
    assert out["maker_side"][0] == "SELL_YES"
    # side=SELL → taker sold YES → maker bought YES
    assert out["maker_side"][1] == "BUY_YES"
    # price passes through
    assert out["price"][0] == 0.40
    # token_amount → yes_amount
    assert out["yes_amount"][0] == 100.0
    # usd_amount → usdc_amount
    assert out["usdc_amount"][0] == 40.0
    # address is lowercased
    assert out["maker"][0] == "0xmakera"
    # condition_id becomes market_id
    assert out["market_id"][0] == "0xcondA"


def test_to_canonical_filters_self_matches():
    df = pl.DataFrame(
        {
            "timestamp": [1, 2],
            "condition_id": ["m", "m"],
            "price": [0.5, 0.5],
            "token_amount": [10.0, 10.0],
            "usd_amount": [5.0, 5.0],
            "side": ["BUY", "BUY"],
            "maker": ["0xSame", "0xOther"],
            "taker": ["0xSame", "0xDiff"],
        }
    )
    out = to_canonical(df, source="quant")
    assert out.height == 1  # self-match dropped
    assert out["maker"][0] == "0xother"


def test_to_canonical_filters_degenerate_prices():
    df = pl.DataFrame(
        {
            "timestamp": [1, 2, 3, 4],
            "condition_id": ["m"] * 4,
            "price": [0.0, 0.99, 1.0, 0.5],  # 0.0 and 1.0 should be dropped
            "token_amount": [10.0] * 4,
            "usd_amount": [1.0] * 4,
            "side": ["BUY"] * 4,
            "maker": [f"0xm{i}" for i in range(4)],
            "taker": [f"0xt{i}" for i in range(4)],
        }
    )
    out = to_canonical(df, source="quant")
    assert out.height == 2  # 0.99 and 0.5 survive
    assert set(out["price"].to_list()) == {0.99, 0.5}


def test_to_canonical_filters_zero_size():
    df = pl.DataFrame(
        {
            "timestamp": [1, 2],
            "condition_id": ["m", "m"],
            "price": [0.5, 0.5],
            "token_amount": [0.0, 10.0],  # first row dropped
            "usd_amount": [0.0, 5.0],
            "side": ["BUY", "BUY"],
            "maker": ["0xa", "0xb"],
            "taker": ["0xc", "0xd"],
        }
    )
    out = to_canonical(df, source="quant")
    assert out.height == 1


def test_to_canonical_renames_orderfilled_columns():
    # orderfilled fallback shape (from the plan's original spec).
    df = pl.DataFrame(
        {
            "maker": ["0xa"],
            "taker": ["0xb"],
            "condition_id": ["m"],
            "maker_amount_filled": [100],
            "taker_amount_filled": [40],
            "maker_asset_id": ["yes"],
            "taker_asset_id": ["usdc"],
            "timestamp": [1_700_000_000],
        }
    )
    out = to_canonical(df, source="orderfilled")
    assert set(CANONICAL_COLUMNS).issubset(out.columns)
    # Maker delivers YES → maker sold YES
    assert out["maker_side"][0] == "SELL_YES"
    # price = USDC leg / YES leg = 40/100 = 0.40
    assert abs(out["price"][0] - 0.40) < 1e-9


def test_to_canonical_rejects_unknown_source():
    import pytest

    df = pl.DataFrame({"x": [1]})
    with pytest.raises(ValueError, match="unknown source"):
        to_canonical(df, source="nope")

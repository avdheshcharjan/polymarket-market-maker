import polars as pl

from pmm.metrics.midprice import attach_rolling_mid


def test_rolling_mid_vwap_in_window():
    df = pl.DataFrame(
        {
            "market_id": ["m"] * 3,
            "timestamp": [100, 110, 120],
            "price": [0.40, 0.50, 0.60],
            "yes_amount": [100.0, 100.0, 100.0],
            "usdc_amount": [40.0, 50.0, 60.0],
            "maker": ["x"] * 3,
            "maker_side": ["BUY_YES"] * 3,
        }
    )
    out = attach_rolling_mid(df.lazy(), window_seconds=60).collect()
    # Rolling VWAP at row 2 (all three in window): (40+50+60)/(100+100+100)=0.50
    assert abs(out["mid"][2] - 0.50) < 1e-9


def test_rolling_mid_preserves_all_canonical_columns():
    df = pl.DataFrame(
        {
            "market_id": ["m", "m"],
            "timestamp": [100, 200],
            "price": [0.5, 0.5],
            "yes_amount": [10.0, 10.0],
            "usdc_amount": [5.0, 5.0],
            "maker": ["a", "b"],
            "maker_side": ["BUY_YES", "SELL_YES"],
        }
    )
    out = attach_rolling_mid(df.lazy(), window_seconds=60).collect()
    expected = (
        "market_id",
        "timestamp",
        "price",
        "yes_amount",
        "usdc_amount",
        "maker",
        "maker_side",
    )
    for col in expected:
        assert col in out.columns
    assert "mid" in out.columns


def test_rolling_mid_isolates_markets():
    # Two markets should not bleed into each other's rolling VWAP.
    df = pl.DataFrame(
        {
            "market_id": ["m1", "m2", "m1", "m2"],
            "timestamp": [100, 100, 110, 110],
            "price": [0.20, 0.80, 0.20, 0.80],
            "yes_amount": [100.0, 100.0, 100.0, 100.0],
            "usdc_amount": [20.0, 80.0, 20.0, 80.0],
            "maker": ["a", "b", "c", "d"],
            "maker_side": ["BUY_YES"] * 4,
        }
    )
    out = attach_rolling_mid(df.lazy(), window_seconds=60).collect()
    m1_mids = out.filter(pl.col("market_id") == "m1")["mid"].to_list()
    m2_mids = out.filter(pl.col("market_id") == "m2")["mid"].to_list()
    assert all(abs(m - 0.20) < 1e-9 for m in m1_mids)
    assert all(abs(m - 0.80) < 1e-9 for m in m2_mids)

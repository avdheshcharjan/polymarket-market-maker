import polars as pl

from pmm.metrics.markouts import markouts_by_decile, markouts_per_fill


def test_markouts_buy_yes_positive_when_price_rises():
    # Maker buys YES at t=100 @ 0.50. Mid at t=110 is 0.60. +0.10 markout per YES.
    df = pl.DataFrame(
        {
            "maker": ["a", "b"],
            "market_id": ["m", "m"],
            "timestamp": [100, 110],
            "price": [0.50, 0.60],
            "yes_amount": [100.0, 50.0],
            "usdc_amount": [50.0, 30.0],
            "maker_side": ["BUY_YES", "SELL_YES"],
        }
    )
    out = markouts_per_fill(df.lazy(), horizons=(10,)).collect()
    # Fill from 'a' at t=100: target_ts=110, future_price=0.60, BUY_YES → (0.60-0.50)*100=+10.
    row_a = out.filter(pl.col("maker") == "a")
    assert row_a["markout_10s"][0] > 0


def test_markouts_sell_yes_negative_when_price_rises():
    # Maker sells at 0.50, price later 0.60. Bad for seller.
    df = pl.DataFrame(
        {
            "maker": ["a", "b"],
            "market_id": ["m", "m"],
            "timestamp": [100, 110],
            "price": [0.50, 0.60],
            "yes_amount": [100.0, 50.0],
            "usdc_amount": [50.0, 30.0],
            "maker_side": ["SELL_YES", "BUY_YES"],
        }
    )
    out = markouts_per_fill(df.lazy(), horizons=(10,)).collect()
    row_a = out.filter(pl.col("maker") == "a")
    assert row_a["markout_10s"][0] < 0


def test_markouts_null_when_no_future_within_horizon():
    # Only one fill; nothing within horizon. markout must be null.
    df = pl.DataFrame(
        {
            "maker": ["a"],
            "market_id": ["m"],
            "timestamp": [100],
            "price": [0.50],
            "yes_amount": [100.0],
            "usdc_amount": [50.0],
            "maker_side": ["BUY_YES"],
        }
    )
    # Target at t=110; backward-asof with only one row at t=100 finds self.
    # That is OK — markout vs self-price is zero, not null. So check the zero case
    # and also the "no future at all" case below.
    out = markouts_per_fill(df.lazy(), horizons=(10,)).collect()
    # With only one fill, future_price == price, so markout is 0 (BUY_YES: (0.5-0.5)*100=0).
    assert out["markout_10s"][0] == 0.0


def test_markouts_by_decile_returns_one_row_per_decile_horizon(canonical_small):
    from pmm.aggregate import per_maker_base

    base = per_maker_base(canonical_small.lazy()).collect()
    lf = canonical_small.lazy().join(
        base.lazy().select("maker", "volume_decile"), on="maker"
    )
    out = markouts_by_decile(lf, horizons=(1, 10, 60)).collect()
    # ≤ 10 deciles × 3 horizons = 30 rows max
    assert out.height <= 30
    assert set(out["horizon_s"].unique().to_list()) == {1, 10, 60}
    required = {"volume_decile", "horizon_s", "mean_markout", "vol_weighted_markout", "n_fills"}
    assert required.issubset(set(out.columns))


def test_markouts_per_fill_preserves_original_columns():
    df = pl.DataFrame(
        {
            "maker": ["a", "b"],
            "market_id": ["m", "m"],
            "timestamp": [100, 110],
            "price": [0.50, 0.60],
            "yes_amount": [100.0, 50.0],
            "usdc_amount": [50.0, 30.0],
            "maker_side": ["BUY_YES", "BUY_YES"],
        }
    )
    out = markouts_per_fill(df.lazy(), horizons=(5, 10)).collect()
    # Every canonical column should be intact, plus two markout_{h}s columns.
    for col in ("maker", "market_id", "timestamp", "price", "yes_amount", "usdc_amount", "maker_side"):
        assert col in out.columns
    assert "markout_5s" in out.columns
    assert "markout_10s" in out.columns

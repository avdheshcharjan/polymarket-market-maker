from pmm.aggregate import per_maker_base


def test_per_maker_base_counts(canonical_small):
    agg = per_maker_base(canonical_small.lazy()).collect()
    assert agg.height == 20
    expected = {
        "maker",
        "n_fills",
        "usdc_volume",
        "yes_volume",
        "unique_markets",
        "first_fill_ts",
        "last_fill_ts",
        "active_days",
        "volume_decile",
    }
    assert expected.issubset(set(agg.columns))
    assert agg["n_fills"].sum() == 10_000
    # deciles are ints in [1, 10]
    assert agg["volume_decile"].min() >= 1
    assert agg["volume_decile"].max() <= 10


def test_per_maker_base_decile_covers_all_buckets_with_enough_makers(canonical_small):
    # 20 makers / 10 deciles = 2 per decile, so every decile should appear.
    agg = per_maker_base(canonical_small.lazy()).collect()
    assert agg["volume_decile"].n_unique() == 10

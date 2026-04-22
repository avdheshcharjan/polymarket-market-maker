from pmm.source import CANONICAL_COLUMNS


def test_canonical_fixture_has_required_columns(canonical_small):
    assert set(canonical_small.columns) == set(CANONICAL_COLUMNS)
    assert canonical_small.height == 10_000


def test_canonical_fixture_prices_are_valid_probabilities(canonical_small):
    assert (canonical_small["price"] > 0).all()
    assert (canonical_small["price"] < 1).all()


def test_canonical_fixture_has_expected_maker_and_market_counts(canonical_small):
    # build_fixtures.py hardcodes 20 makers and 10 markets.
    assert canonical_small["maker"].n_unique() == 20
    assert canonical_small["market_id"].n_unique() == 10


def test_canonical_fixture_maker_side_values(canonical_small):
    # Only canonical maker_side values allowed.
    assert set(canonical_small["maker_side"].unique().to_list()) <= {"BUY_YES", "SELL_YES"}


def test_canonical_fixture_timestamps_are_sorted_or_plausible(canonical_small):
    # build_fixtures sorts timestamps; confirm they're monotonically non-decreasing.
    ts = canonical_small["timestamp"].to_list()
    assert all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1))

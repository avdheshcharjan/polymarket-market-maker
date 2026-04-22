import polars as pl
import pytest

from pmm.source import CANONICAL_COLUMNS
from pmm.validate import validate_canonical


def test_validate_canonical_passes_on_fixture(canonical_small):
    validate_canonical(canonical_small.lazy())  # no raise


def test_validate_canonical_rejects_missing_column():
    df = pl.DataFrame({"maker": ["a"], "price": [0.5]})
    with pytest.raises(ValueError, match="missing"):
        validate_canonical(df.lazy())


def test_validate_canonical_rejects_empty():
    # Construct an empty frame with the right schema.
    empty = pl.DataFrame(
        {
            "maker": pl.Series([], dtype=pl.Utf8),
            "market_id": pl.Series([], dtype=pl.Utf8),
            "price": pl.Series([], dtype=pl.Float64),
            "yes_amount": pl.Series([], dtype=pl.Float64),
            "usdc_amount": pl.Series([], dtype=pl.Float64),
            "timestamp": pl.Series([], dtype=pl.Int64),
            "maker_side": pl.Series([], dtype=pl.Utf8),
        }
    ).lazy()
    assert set(empty.collect_schema().names()) == set(CANONICAL_COLUMNS)
    with pytest.raises(ValueError, match="empty"):
        validate_canonical(empty)

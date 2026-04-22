from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

REPO_ROOT = Path(__file__).parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def canonical_small(fixtures_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(fixtures_dir / "canonical_small.parquet")

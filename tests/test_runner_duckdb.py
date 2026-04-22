"""Tests for the DuckDB metrics engine path and Polars↔DuckDB equivalence."""
from __future__ import annotations

import polars as pl
import pytest

from pmm.metrics.runner import run_metrics


# ---------------------------------------------------------------------------
# DuckDB happy-path tests (fixture-scale)
# ---------------------------------------------------------------------------


def test_duckdb_writes_scorecard(tmp_path, fixtures_dir):
    stats = run_metrics(
        source_file=fixtures_dir / "canonical_small.parquet",
        source_kind="quant",
        cache_dir=tmp_path,
        engine="duckdb",
    )
    assert stats["scorecard_rows"] == 20
    assert stats["engine"] == "duckdb"
    sc = tmp_path / "maker_scorecard.parquet"
    assert sc.exists()
    df = pl.read_parquet(sc)
    required = {
        "maker",
        "n_fills",
        "usdc_volume",
        "volume_decile",
        "realized_pnl",
        "mtm_pnl",
        "total_pnl",
        "spread_capture",
        "holding_pnl",
        "markout_1s",
        "markout_10s",
        "markout_60s",
        "markout_600s",
        "markout_3600s",
    }
    assert required.issubset(set(df.columns))


def test_duckdb_scorecard_has_deciles_1_through_10(tmp_path, fixtures_dir):
    run_metrics(
        source_file=fixtures_dir / "canonical_small.parquet",
        source_kind="quant",
        cache_dir=tmp_path,
        engine="duckdb",
    )
    df = pl.read_parquet(tmp_path / "maker_scorecard.parquet")
    assert set(df["volume_decile"].to_list()) == set(range(1, 11))


def test_duckdb_pnl_sum_identity(tmp_path, fixtures_dir):
    run_metrics(
        source_file=fixtures_dir / "canonical_small.parquet",
        source_kind="quant",
        cache_dir=tmp_path,
        engine="duckdb",
    )
    df = pl.read_parquet(tmp_path / "maker_scorecard.parquet")
    for row in df.iter_rows(named=True):
        # total = realized + mtm (exactly)
        assert abs(row["realized_pnl"] + row["mtm_pnl"] - row["total_pnl"]) < 1e-6
        # total = spread_capture + holding_pnl (the additive decomposition)
        assert abs(row["spread_capture"] + row["holding_pnl"] - row["total_pnl"]) < 1e-6


def test_duckdb_rejects_orderfilled_source(tmp_path, fixtures_dir):
    with pytest.raises(NotImplementedError, match="orderfilled"):
        run_metrics(
            source_file=fixtures_dir / "canonical_small.parquet",
            source_kind="orderfilled",
            cache_dir=tmp_path,
            engine="duckdb",
        )


# ---------------------------------------------------------------------------
# Polars ↔ DuckDB equivalence (the critical regression)
# ---------------------------------------------------------------------------
#
# total_pnl, realized_pnl, mtm_pnl, n_fills, volumes, deciles, and markouts
# MUST match byte-for-byte. spread_capture and holding_pnl are allowed to
# diverge modestly because the rolling VWAP mid uses slightly different
# window-edge semantics in the two engines. The sum identity
#   spread_capture + holding_pnl == total_pnl
# holds in both engines, so the decomposition is still correct —
# only the split between the two additive components drifts.


def _collect_scorecards(tmp_path, fixtures_dir) -> tuple[pl.DataFrame, pl.DataFrame]:
    pol_dir = tmp_path / "polars"
    duck_dir = tmp_path / "duckdb"
    pol_dir.mkdir()
    duck_dir.mkdir()
    run_metrics(
        source_file=fixtures_dir / "canonical_small.parquet",
        source_kind="quant",
        cache_dir=pol_dir,
        engine="polars",
    )
    run_metrics(
        source_file=fixtures_dir / "canonical_small.parquet",
        source_kind="quant",
        cache_dir=duck_dir,
        engine="duckdb",
    )
    return (
        pl.read_parquet(pol_dir / "maker_scorecard.parquet").sort("maker"),
        pl.read_parquet(duck_dir / "maker_scorecard.parquet").sort("maker"),
    )


def test_equivalence_schemas_match(tmp_path, fixtures_dir):
    polars_sc, duckdb_sc = _collect_scorecards(tmp_path, fixtures_dir)
    assert set(polars_sc.columns) == set(duckdb_sc.columns)
    assert polars_sc.height == duckdb_sc.height == 20


def test_equivalence_exact_columns(tmp_path, fixtures_dir):
    polars_sc, duckdb_sc = _collect_scorecards(tmp_path, fixtures_dir)
    exact_cols = [
        "maker",
        "n_fills",
        "usdc_volume",
        "yes_volume",
        "unique_markets",
        "first_fill_ts",
        "last_fill_ts",
        "realized_pnl",
        "mtm_pnl",
        "total_pnl",
        "final_inventory_yes",
        "volume_decile",
    ]
    for col in exact_cols:
        p_vals = polars_sc[col].to_list()
        d_vals = duckdb_sc[col].to_list()
        for p, d in zip(p_vals, d_vals):
            if isinstance(p, float) and isinstance(d, float):
                assert abs(p - d) < 1e-6, f"col {col} differs: polars={p}, duckdb={d}"
            else:
                assert p == d, f"col {col} differs: polars={p}, duckdb={d}"


def test_equivalence_markouts_match_within_tolerance(tmp_path, fixtures_dir):
    polars_sc, duckdb_sc = _collect_scorecards(tmp_path, fixtures_dir)
    # Markouts depend on the rolling mid only indirectly (they compare fill
    # price to future fill price, not to mid). Should match to floating-point
    # precision.
    for h in (1, 10, 60, 600, 3600):
        col = f"markout_{h}s"
        p_vals = polars_sc[col].to_list()
        d_vals = duckdb_sc[col].to_list()
        for p, d in zip(p_vals, d_vals):
            if p is None and d is None:
                continue
            assert p is not None and d is not None, (
                f"null mismatch on {col}: polars={p}, duckdb={d}"
            )
            assert abs(p - d) < 1e-6, f"{col} differs: polars={p}, duckdb={d}"


def test_equivalence_decomposition_split_drifts_but_sum_is_exact(tmp_path, fixtures_dir):
    """spread_capture + holding_pnl should equal total_pnl in both engines,
    even when the split between the two differs modestly. This is the contract.
    """
    polars_sc, duckdb_sc = _collect_scorecards(tmp_path, fixtures_dir)
    for row_p, row_d in zip(
        polars_sc.iter_rows(named=True), duckdb_sc.iter_rows(named=True)
    ):
        # Sum identity holds in each engine independently.
        assert (
            abs(row_p["spread_capture"] + row_p["holding_pnl"] - row_p["total_pnl"])
            < 1e-6
        )
        assert (
            abs(row_d["spread_capture"] + row_d["holding_pnl"] - row_d["total_pnl"])
            < 1e-6
        )
        # And total_pnl matches cross-engine.
        assert abs(row_p["total_pnl"] - row_d["total_pnl"]) < 1e-6


# ---------------------------------------------------------------------------
# min_fills_per_market filter
# ---------------------------------------------------------------------------


def test_duckdb_min_fills_filter_preserves_sum_identity(tmp_path, fixtures_dir):
    # Fixture has 10k rows across 10 markets ≈ 1000 fills/market. A 500
    # threshold keeps every market; PnL identity must still hold.
    run_metrics(
        source_file=fixtures_dir / "canonical_small.parquet",
        source_kind="quant",
        cache_dir=tmp_path,
        engine="duckdb",
        min_fills_per_market=500,
    )
    df = pl.read_parquet(tmp_path / "maker_scorecard.parquet")
    assert df.height > 0
    for row in df.iter_rows(named=True):
        assert abs(row["realized_pnl"] + row["mtm_pnl"] - row["total_pnl"]) < 1e-6


def test_duckdb_min_fills_too_high_raises(tmp_path, fixtures_dir):
    with pytest.raises(ValueError, match="empty"):
        run_metrics(
            source_file=fixtures_dir / "canonical_small.parquet",
            source_kind="quant",
            cache_dir=tmp_path,
            engine="duckdb",
            min_fills_per_market=100_000,
        )


# ---------------------------------------------------------------------------
# ASOF self-match regression (eng-review finding 6)
# ---------------------------------------------------------------------------


def _write_asof_regression_fixture(path) -> None:
    """Two fills in one market: t=100 @ 0.50 (BUY_YES) and t=105 @ 0.55.

    For maker_a at t=100 with horizon 10s, the genuine future is t=105
    price=0.55 (not t=100 itself). markout_10s should be
    (0.55 - 0.50) * 100 = +5.0, not NULL and not 0.
    """
    pl.DataFrame(
        {
            "maker": ["a", "b"],
            "market_id": ["m", "m"],
            "price": [0.50, 0.55],
            "yes_amount": [100.0, 100.0],
            "usdc_amount": [50.0, 55.0],
            "timestamp": [100, 105],
            "maker_side": ["BUY_YES", "BUY_YES"],
        }
    ).write_parquet(path)


def test_asof_prefers_genuine_future_over_self_match_duckdb(tmp_path):
    """Regression: ASOF must pick a strictly-later fill, not the fill itself.

    With a backward-asof + post-null approach (the old code), the short-horizon
    markout for maker_a would have been NULL because the ASOF would commit to
    the t=100 row as 'its own future' and then discard it. With the forward-asof
    fix, ASOF finds the t=105 row directly and markout_10s = +5.0.
    """
    canonical_path = tmp_path / "canonical.parquet"
    _write_asof_regression_fixture(canonical_path)
    run_metrics(
        source_file=canonical_path,
        source_kind="quant",
        cache_dir=tmp_path,
        engine="duckdb",
    )
    df = pl.read_parquet(tmp_path / "maker_scorecard.parquet")
    row_a = df.filter(pl.col("maker") == "a").row(0, named=True)
    assert row_a["markout_10s"] is not None, (
        "maker 'a' has a genuine t+5s future; markout_10s must not be NULL"
    )
    assert abs(row_a["markout_10s"] - 5.0) < 1e-6, (
        f"expected markout_10s = +5.0 from genuine future; got {row_a['markout_10s']} "
        "(self-match bug regression?)"
    )
    # markout_1s should be NULL: no genuine future within 1s
    assert row_a["markout_1s"] is None


def test_asof_prefers_genuine_future_over_self_match_polars(tmp_path):
    """Mirror of the DuckDB regression test on the Polars engine."""
    canonical_path = tmp_path / "canonical.parquet"
    _write_asof_regression_fixture(canonical_path)
    run_metrics(
        source_file=canonical_path,
        source_kind="quant",
        cache_dir=tmp_path,
        engine="polars",
    )
    df = pl.read_parquet(tmp_path / "maker_scorecard.parquet")
    row_a = df.filter(pl.col("maker") == "a").row(0, named=True)
    assert row_a["markout_10s"] is not None
    assert abs(row_a["markout_10s"] - 5.0) < 1e-6
    assert row_a["markout_1s"] is None

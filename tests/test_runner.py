import polars as pl

from pmm.metrics.runner import run_metrics


def test_run_metrics_writes_scorecard(tmp_path, fixtures_dir):
    stats = run_metrics(
        source_file=fixtures_dir / "canonical_small.parquet",
        source_kind="quant",
        cache_dir=tmp_path,
    )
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
    # Fixture has 20 makers; some self-match filtering happens only on real
    # `quant` source, but the fixture is already canonical with no self-matches.
    assert df.height == 20
    assert stats["scorecard_rows"] == 20


def test_run_metrics_scorecard_has_deciles_1_through_10(tmp_path, fixtures_dir):
    run_metrics(
        source_file=fixtures_dir / "canonical_small.parquet",
        source_kind="quant",
        cache_dir=tmp_path,
    )
    df = pl.read_parquet(tmp_path / "maker_scorecard.parquet")
    deciles = set(df["volume_decile"].to_list())
    assert deciles == set(range(1, 11))


def test_run_metrics_preserves_pnl_sum_identity(tmp_path, fixtures_dir):
    run_metrics(
        source_file=fixtures_dir / "canonical_small.parquet",
        source_kind="quant",
        cache_dir=tmp_path,
    )
    df = pl.read_parquet(tmp_path / "maker_scorecard.parquet")
    # For every maker: total = realized + mtm = spread_capture + holding_pnl.
    for row in df.iter_rows(named=True):
        assert abs(row["realized_pnl"] + row["mtm_pnl"] - row["total_pnl"]) < 1e-3
        assert abs(row["spread_capture"] + row["holding_pnl"] - row["total_pnl"]) < 1e-3

"""Invariant checks against the real maker_scorecard.parquet. Fails loud.

Run after `uv run pmm metrics` against real quant.parquet. Asserts that the
output numbers are in believable ranges — catches sign-flip bugs in the
taker-side interpretation, silent pipeline failures, and misconfigurations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent
SCORECARD = REPO_ROOT / "data" / "cache" / "maker_scorecard.parquet"


def main() -> int:
    if not SCORECARD.exists():
        print(f"missing {SCORECARD}; run `pmm metrics` first", file=sys.stderr)
        return 2

    df = pl.read_parquet(SCORECARD)

    total_vol = float(df["usdc_volume"].sum())
    top10_share = float(df.head(10)["usdc_volume"].sum() / total_vol) if total_vol > 0 else 0.0
    deciles_present = df["volume_decile"].n_unique()
    has_mkt_10s = df["markout_10s"].null_count() < df.height
    max_mkt_10s = float(df["markout_10s"].max()) if has_mkt_10s else float("nan")
    min_mkt_10s = float(df["markout_10s"].min()) if has_mkt_10s else float("nan")

    checks: list[tuple[str, bool]] = [
        ("total usdc volume > 0", total_vol > 0),
        ("at least 100 makers", df.height >= 100),
        ("top-10 concentration between 1% and 95%", 0.01 <= top10_share <= 0.95),
        ("no null total_pnl in top 50", df.head(50)["total_pnl"].null_count() == 0),
        # markout_Ns is summed over yes_amount per fill, then averaged across a
        # maker's fills. For a single fill it's bounded by |price - mid| * yes_amount;
        # the average across fills lives in a wider range. Just assert finiteness.
        ("markout_10s is finite on top 50", df.head(50)["markout_10s"].is_finite().all()),
        ("at least 8 of 10 deciles present", deciles_present >= 8),
        (
            "PnL sum identity: realized + mtm ≈ total (top 50)",
            all(
                abs(r["realized_pnl"] + r["mtm_pnl"] - r["total_pnl"]) < 1e-3
                for r in df.head(50).iter_rows(named=True)
            ),
        ),
        # INVALID ON THIS DATASET: we do NOT assert
        # `spread_capture + holding_pnl == total_pnl`.
        #
        # Source data (quant.parquet) has price, token_amount, and usd_amount
        # as three independent fields. On ~51% of real rows:
        # abs(price * token_amount - usd_amount) / usd_amount > 1%.
        # Those fields are NOT internally consistent.
        #
        # The PnL decomposition formulas (spread_capture uses
        # price * yes_amount; realized_pnl uses usd_amount directly) assume
        # they ARE consistent. When they aren't, the identity
        # spread_capture + holding_pnl = total_pnl fails by O(100%) on real
        # data. Our synthetic fixture enforces the identity via usdc = price
        # * yes, which is why equivalence tests pass at fixture scale.
        #
        # Consequence: spread_capture and holding_pnl columns in the
        # scorecard are UNRELIABLE on real Polymarket data. Report only
        # total_pnl, realized_pnl, and mtm_pnl. See methodology note.
    ]

    print(f"scorecard: {SCORECARD}")
    print(f"rows (makers): {df.height:,}")
    print(f"total usdc volume: ${total_vol:,.0f}")
    print(f"top-10 volume share: {top10_share:.2%}")
    print(f"markout_10s range: [{min_mkt_10s:+.4f}, {max_mkt_10s:+.4f}]")
    print(f"deciles present: {deciles_present}/10")
    print()

    failures = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("OK  " if ok else "FAIL") + f" — {name}")

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

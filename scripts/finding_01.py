"""Generate the headline chart: volume-weighted adverse-selection markouts by maker decile.

Reads data/cache/maker_scorecard.parquet produced by `pmm metrics`. Writes
docs/findings/01-markouts-by-decile.png.

Chart shape: x = horizon (log seconds), y = volume-weighted mean markout
across makers in that decile, one line per volume decile. Horizon 1s is
excluded — on real Polymarket data it has no ASOF matches (sub-second fill
co-location is rare), so 100% of maker-averages for that horizon are null.
See docs/findings/01-markouts-by-decile.md for interpretation.
"""
from __future__ import annotations

from pathlib import Path

import plotly.express as px
import plotly.io as pio
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent
SCORECARD = REPO_ROOT / "data" / "cache" / "maker_scorecard.parquet"
OUT = REPO_ROOT / "docs" / "findings" / "01-markouts-by-decile.png"

# Horizons we publish. 1s is computed by the pipeline but 100% null on real
# data (Polymarket fills aren't sub-second co-located). 3600s is not in
# HORIZONS — the 5th ASOF overflows disk on a 16GB/66GB laptop (see TODOS.md).
PUBLISHED_HORIZONS = (10, 60, 600)


def volume_weighted_markout_by_decile(
    scorecard: pl.DataFrame, horizon: int
) -> pl.DataFrame:
    """Per volume-decile: volume-weighted mean of markout_{H}s across makers.

    Volume weight = usdc_volume per maker. NULL markouts (makers with no
    ASOF match in the horizon) are dropped before weighting.
    """
    col = f"markout_{horizon}s"
    return (
        scorecard.filter(pl.col(col).is_not_null())
        .group_by("volume_decile")
        .agg(
            (
                (pl.col(col) * pl.col("usdc_volume")).sum()
                / pl.col("usdc_volume").sum()
            ).alias("vw_markout"),
            pl.len().alias("n_makers"),
            pl.col("usdc_volume").sum().alias("decile_volume"),
        )
        .sort("volume_decile")
    )


def main() -> None:
    if not SCORECARD.exists():
        raise SystemExit(
            f"{SCORECARD} not found; run `uv run pmm metrics` first "
            "(see README for the full pipeline)"
        )
    scorecard = pl.read_parquet(SCORECARD)

    # Build long-form table: (decile, horizon, vw_markout) for the chart.
    rows = []
    for h in PUBLISHED_HORIZONS:
        dec = volume_weighted_markout_by_decile(scorecard, h)
        for row in dec.iter_rows(named=True):
            rows.append(
                {
                    "decile": int(row["volume_decile"]),
                    "horizon_s": h,
                    "vw_markout": float(row["vw_markout"]),
                    "n_makers": int(row["n_makers"]),
                }
            )
    long = pl.DataFrame(rows).to_pandas()

    # Print the table for the methodology writeup.
    print("Volume-weighted mean markout per (decile × horizon):")
    print("(positive = maker captures value; unit = USDC × YES delta per fill)")
    pivot = long.pivot(index="decile", columns="horizon_s", values="vw_markout")
    print(pivot.round(4).to_string())
    print()
    print(f"Makers per decile, horizon 600s slice:")
    dec600 = long[long["horizon_s"] == 600].sort_values("decile")
    print(dec600[["decile", "n_makers"]].to_string(index=False))
    print()

    # Chart.
    fig = px.line(
        long,
        x="horizon_s",
        y="vw_markout",
        color="decile",
        log_x=True,
        markers=True,
        labels={
            "horizon_s": "Horizon after fill (seconds, log scale)",
            "vw_markout": "Volume-weighted mean markout (USDC × YES per fill)",
            "decile": "Maker volume decile",
        },
        title=(
            "Polymarket adverse-selection markouts by maker volume decile<br>"
            "<sup>327M fills across markets with ≥5K fills · "
            "D1 = smallest-volume maker decile, D10 = largest</sup>"
        ),
        color_discrete_sequence=px.colors.sequential.Viridis,
    )
    fig.update_traces(line={"width": 2}, marker={"size": 8})
    fig.update_layout(
        template="plotly_white",
        legend_title_text="Maker<br>decile",
        margin={"l": 80, "r": 40, "t": 90, "b": 70},
        width=1000,
        height=600,
    )
    fig.update_yaxes(zeroline=True, zerolinewidth=1, zerolinecolor="black")
    fig.update_xaxes(tickvals=[10, 60, 600], ticktext=["10 s", "1 min", "10 min"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pio.write_image(fig, OUT, format="png", width=1000, height=600, scale=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

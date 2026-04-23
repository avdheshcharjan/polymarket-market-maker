"""Inspect a parquet file from the SII-WANGZJ/Polymarket_data dataset.

Reads only the parquet footer (schema + row count) over HTTP via fsspec, so
we never have to download the full 38GB file just to learn what's in it.

Exits:
  0 — schema looks usable for maker-stratified analysis
  2 — missing maker address or taker/side flag (pivot required)
"""

from __future__ import annotations

import argparse
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO_ID = "SII-WANGZJ/Polymarket_data"


def _hf_path(filename: str) -> str:
    return f"datasets/{REPO_ID}/{filename}"


def inspect_remote(filename: str) -> dict:
    """Read parquet schema + metadata without downloading the whole file."""
    fs = HfFileSystem()
    path = _hf_path(filename)
    size_bytes = fs.info(path)["size"]

    with fs.open(path, "rb") as f:
        pf = pq.ParquetFile(f)
        schema = pf.schema_arrow
        n_row_groups = pf.num_row_groups
        n_rows = pf.metadata.num_rows
        # Grab the first row group's first few rows for a sample.
        sample = pf.read_row_group(0, columns=None).slice(0, 3).to_pylist()

    cols = set(schema.names)
    needs = {
        "maker_address": bool(cols & {"maker", "maker_address", "lp"}),
        "taker_flag": bool(
            cols & {"side", "is_buy", "maker_side", "direction", "taker", "taker_address"}
        ),
        "price": bool(cols & {"price", "price_yes", "execution_price"}),
        "size_or_amount": bool(
            cols
            & {
                "size",
                "amount",
                "usdc_amount",
                "yes_amount",
                "usd_amount",
                "token_amount",
                "maker_amount_filled",
                "taker_amount_filled",
            }
        ),
        "timestamp": bool(cols & {"timestamp", "ts", "block_time", "time"}),
        "market_id": bool(
            cols & {"market_id", "condition_id", "conditionId", "market", "asset_id", "token_id"}
        ),
    }

    print(f"file: {filename}")
    print(f"size: {size_bytes:,} bytes ({size_bytes / 1e9:.1f} GB)")
    print(f"rows: {n_rows:,}")
    print(f"row groups: {n_row_groups}")
    print("schema:")
    for field in schema:
        print(f"  {field.name}: {field.type}")
    print("sample rows (first 3):")
    for row in sample:
        print(f"  {row}")
    print("heuristic checks (True = column present under a known alias):")
    for k, v in needs.items():
        print(f"  {k}: {v}")
    return needs


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--file",
        default="quant.parquet",
        help="parquet filename in the HF dataset (e.g. quant.parquet, orderfilled_part1.parquet)",
    )
    args = p.parse_args()

    needs = inspect_remote(args.file)
    if not needs["maker_address"]:
        print(
            "WARNING: no maker address column detected; "
            "you cannot do maker-stratified analysis on this file."
        )
        return 2
    if not needs["taker_flag"]:
        print("WARNING: no maker/taker flag. PnL decomposition is unreliable without it.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

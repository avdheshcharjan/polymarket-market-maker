"""pmm command-line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pmm import download as download_mod

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_CACHE = REPO_ROOT / "data" / "cache"


def _cmd_download(args: argparse.Namespace) -> int:
    path = download_mod.download(args.file, DATA_RAW)
    print(path)
    return 0


def _cmd_metrics(args: argparse.Namespace) -> int:
    from pmm.metrics.runner import run_metrics

    stats = run_metrics(
        source_file=args.source_file,
        source_kind=args.source_kind,
        cache_dir=DATA_CACHE,
        engine=args.engine,
        min_fills_per_market=args.min_fills,
    )
    for k, v in stats.items():
        print(f"{k}: {v}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pmm")
    sub = p.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="download a parquet file from HF")
    dl.add_argument("--file", default="quant.parquet")
    dl.set_defaults(func=_cmd_download)

    met = sub.add_parser("metrics", help="compute maker scorecard from a canonical parquet")
    met.add_argument("--source-file", type=Path, required=True)
    met.add_argument("--source-kind", choices=["quant", "orderfilled"], required=True)
    met.add_argument(
        "--engine",
        choices=["polars", "duckdb"],
        default=None,
        help="pipeline engine; default auto (duckdb for >1GB inputs, polars otherwise)",
    )
    met.add_argument(
        "--min-fills",
        type=int,
        default=None,
        help="drop markets with fewer than N fills before metric computation (DuckDB only)",
    )
    met.set_defaults(func=_cmd_metrics)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

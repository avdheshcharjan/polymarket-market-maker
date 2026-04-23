"""Dataset download helper."""

from __future__ import annotations

from pathlib import Path

REPO_ID = "SII-WANGZJ/Polymarket_data"


def download(filename: str, dest: Path) -> Path:
    """Download a file from the HF dataset into `dest`. Raises on empty result."""
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    local = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        local_dir=str(dest),
    )
    path = Path(local)
    if path.stat().st_size == 0:
        raise OSError(f"downloaded file is empty: {path}")
    return path

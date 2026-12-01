"""
Download script for the ClickbaitTR Turkish News Headlines dataset.

Dataset source:
    https://github.com/clickbaittr/turkish-clickbait-dataset
License:
    Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA-4.0)

Usage:
    python data/download_data.py --output_dir data/raw
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict
import urllib.request

BASE_RAW_URL = (
    "https://raw.githubusercontent.com/clickbaittr/"
    "turkish-clickbait-dataset/master/dataset"
)

DATASET_FILES: Dict[str, str] = {
    "diken_non-clickbait.csv": f"{BASE_RAW_URL}/diken_non-clickbait.csv",
    "evrensel_non-clickbait.csv": f"{BASE_RAW_URL}/evrensel_non-clickbait.csv",
    "limon_clickbait.csv": f"{BASE_RAW_URL}/limon_clickbait.csv",
    "spoiler_clickbait.csv": f"{BASE_RAW_URL}/spoiler_clickbait.csv",
}


def download_clickbaittr(output_dir: Path, force: bool = False) -> Dict[str, Path]:
    """Download the four ClickbaitTR CSV files into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded_paths: Dict[str, Path] = {}

    for filename, url in DATASET_FILES.items():
        dest = output_dir / filename
        if dest.exists() and dest.stat().st_size > 0 and not force:
            print(f"[skip] {dest} already exists ({dest.stat().st_size:,} bytes)")
            downloaded_paths[filename] = dest
            continue

        print(f"[download] {url} -> {dest}")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ClickGuard-TR-CIF425/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            data = response.read()
        dest.write_bytes(data)
        print(f"[ok] saved {dest.name} ({len(data):,} bytes)")
        downloaded_paths[filename] = dest

    return downloaded_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download raw ClickbaitTR CSV files into data/raw/."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/raw"),
        help="Target directory for raw CSV files (excluded via .gitignore).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    args = parser.parse_args()
    download_clickbaittr(args.output_dir, force=args.force)


if __name__ == "__main__":
    main()

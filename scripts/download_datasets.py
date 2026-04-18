#!/usr/bin/env python3
"""
NetGuard IDS — Dataset Downloader
Downloads and verifies supported IDS datasets.

Usage:
    python scripts/download_datasets.py --dataset nsl-kdd
    python scripts/download_datasets.py --dataset unsw-nb15
    python scripts/download_datasets.py --list
"""

import os
import sys
import hashlib
import argparse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from rich.console import Console
    from rich.progress import Progress, DownloadColumn, TransferSpeedColumn
    from rich.table import Table
    USE_RICH = True
except ImportError:
    USE_RICH = False

console = Console() if USE_RICH else None


# ─────────────────────────────────────────────
# Dataset registry
# ─────────────────────────────────────────────

DATASETS: Dict[str, dict] = {
"nsl-kdd": {
    "description": "NSL-KDD (2009) — Improved KDD99, 125,973 train records",
    "size": "~15 MB",
    "license": "Public",
    "files": [
        {
            "url": "https://www.unb.ca/cic/datasets/nsl/KDDTrain+.txt",
            "dest": "data/raw/KDDTrain+.txt",
            "name": "Train (TXT)",
        },
        {
            "url": "https://www.unb.ca/cic/datasets/nsl/KDDTest+.txt",
            "dest": "data/raw/KDDTest+.txt",
            "name": "Test (TXT)",
        },
    ],
},
    "unsw-nb15": {
        "description": "UNSW-NB15 (2015) — Modern attacks, 257K records",
        "size": "~100 MB",
        "license": "Research only",
        "files": [
            {
                "url": "https://research.unsw.edu.au/sites/default/files/documents/UNSW-NB15_features.csv",
                "dest": "data/raw/UNSW_NB15_features.csv",
                "name": "Feature list",
            },
        ],
        "manual_note": (
            "Full dataset requires manual download from:\n"
            "  https://research.unsw.edu.au/projects/unsw-nb15-dataset\n"
            "Place files in: data/raw/\n"
            "  - UNSW_NB15_training-set.csv\n"
            "  - UNSW_NB15_testing-set.csv"
        ),
    },
    "cicids2017": {
        "description": "CICIDS2017 — Modern 15-class IDS dataset, ~50GB raw",
        "size": "~7 GB (CSV)",
        "license": "Research only",
        "files": [],
        "manual_note": (
            "Download from: https://www.unb.ca/cic/datasets/ids-2017.html\n"
            "Direct download links (UNB account required):\n"
            "  Monday-WorkingHours.pcap_ISCX.csv\n"
            "  Tuesday-WorkingHours.pcap_ISCX.csv\n"
            "  Wednesday-workingHours.pcap_ISCX.csv\n"
            "  Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv\n"
            "  Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv\n"
            "  Friday-WorkingHours-Morning.pcap_ISCX.csv\n"
            "  Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv\n"
            "  Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv\n"
            "Place all CSVs in: data/raw/cicids2017/"
        ),
    },
    "cse-cic-ids2018": {
        "description": "CSE-CIC-IDS2018 — Most recent, AWS hosted",
        "size": "~7 GB",
        "license": "Research only",
        "files": [],
        "manual_note": (
            "Download from AWS S3 (free, no account needed):\n"
            "  aws s3 sync s3://cse-cic-ids2018/ data/raw/cse_cic_2018/ --no-sign-request\n"
            "Or use the AWS CLI:\n"
            "  pip install awscli\n"
            "  aws s3 ls s3://cse-cic-ids2018/ --no-sign-request"
        ),
    },
}


# ─────────────────────────────────────────────
# Downloader
# ─────────────────────────────────────────────

def download_file(url: str, dest: str) -> bool:
    """Download a file with progress display."""
    Path(dest).parent.mkdir(parents=True, exist_ok=True)

    if Path(dest).exists():
        print(f"  ✓ Already exists: {dest}")
        return True

    print(f"  ↓ Downloading {url}")
    print(f"    → {dest}")

    try:
        def progress_hook(block_count, block_size, total_size):
            downloaded = block_count * block_size
            if total_size > 0:
                pct = min(100, downloaded * 100 / total_size)
                mb = downloaded / (1024 * 1024)
                total_mb = total_size / (1024 * 1024)
                print(f"\r    {pct:.1f}% ({mb:.1f}/{total_mb:.1f} MB)", end="", flush=True)

        urllib.request.urlretrieve(url, dest, reporthook=progress_hook)
        print(f"\n  ✓ Saved: {dest}")
        return True

    except Exception as e:
        print(f"\n  ✗ Failed: {e}")
        return False


def list_datasets() -> None:
    """Print available datasets."""
    print("\n📦 Available Datasets\n")
    print(f"{'Name':<20} {'Description':<45} {'Size':<12} {'License'}")
    print("-" * 100)
    for name, info in DATASETS.items():
        print(f"{name:<20} {info['description']:<45} {info['size']:<12} {info['license']}")
    print()


def download_dataset(name: str) -> None:
    """Download a specific dataset."""
    if name not in DATASETS:
        print(f"✗ Unknown dataset: {name}")
        print(f"  Available: {', '.join(DATASETS.keys())}")
        sys.exit(1)

    ds = DATASETS[name]
    print(f"\n🔽 Dataset: {name}")
    print(f"   {ds['description']}")
    print(f"   Size: {ds['size']}\n")

    if not ds["files"]:
        if "manual_note" in ds:
            print("⚠️  Manual download required:\n")
            print(ds["manual_note"])
        return

    success_count = 0
    for file_info in ds["files"]:
        print(f"  File: {file_info['name']}")
        if download_file(file_info["url"], file_info["dest"]):
            success_count += 1

    if "manual_note" in ds:
        print(f"\n⚠️  Additional files:\n{ds['manual_note']}")

    print(f"\n✅ Downloaded {success_count}/{len(ds['files'])} files")


def verify_dataset(name: str) -> None:
    """Verify dataset files exist."""
    if name not in DATASETS:
        print(f"✗ Unknown dataset: {name}")
        return

    ds = DATASETS[name]
    print(f"\n🔍 Verifying {name}...")

    all_ok = True
    for file_info in ds.get("files", []):
        path = Path(file_info["dest"])
        status = "✓" if path.exists() else "✗"
        size = f"{path.stat().st_size / 1024:.1f} KB" if path.exists() else "MISSING"
        print(f"  {status} {file_info['name']}: {size}")
        if not path.exists():
            all_ok = False

    if all_ok:
        print("✅ All files present")
    else:
        print("⚠️  Some files missing — run download first")


def print_preprocessing_instructions(name: str) -> None:
    """Print dataset-specific preprocessing instructions."""
    instructions = {
        "nsl-kdd": """
📋 NSL-KDD Preprocessing:
  1. The .txt files are comma-separated with 43 columns (41 features + label + difficulty)
  2. No header row — use NSL_KDD_COLUMNS from src/utils/config.py
  3. Run: python src/preprocessing/dataset_loader.py --dataset nsl-kdd
  4. Processed files saved to: data/processed/
        """,
        "cicids2017": """
📋 CICIDS2017 Preprocessing:
  1. CSV files have headers (80 features + Label column)
  2. Label values: BENIGN, DoS Hulk, PortScan, DDoS, DoS GoldenEye, etc.
  3. Some files have whitespace in column names — auto-stripped during load
  4. Run: python src/preprocessing/dataset_loader.py --dataset cicids2017
        """,
        "unsw-nb15": """
📋 UNSW-NB15 Preprocessing:
  1. CSV files have 49 features + label + attack_cat columns
  2. Label: 0=normal, 1=attack
  3. attack_cat: Fuzzers, Analysis, Backdoors, DoS, Exploits, Reconnaissance, Shellcode, Worms
  4. Run: python src/preprocessing/dataset_loader.py --dataset unsw-nb15
        """,
    }
    if name in instructions:
        print(instructions[name])


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="NetGuard IDS — Dataset Manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/download_datasets.py --list
  python scripts/download_datasets.py --dataset nsl-kdd
  python scripts/download_datasets.py --dataset nsl-kdd --verify
  python scripts/download_datasets.py --dataset nsl-kdd --instructions
        """,
    )
    parser.add_argument("--dataset", type=str, help="Dataset name to download")
    parser.add_argument("--list", action="store_true", help="List available datasets")
    parser.add_argument("--verify", action="store_true", help="Verify downloaded files")
    parser.add_argument("--instructions", action="store_true", help="Show preprocessing instructions")
    parser.add_argument("--all", action="store_true", help="Download all auto-downloadable datasets")

    args = parser.parse_args()

    if args.list or not any([args.dataset, args.all]):
        list_datasets()
        return

    if args.all:
        for name in DATASETS:
            download_dataset(name)
        return

    if args.dataset:
        if args.verify:
            verify_dataset(args.dataset)
        elif args.instructions:
            print_preprocessing_instructions(args.dataset)
        else:
            download_dataset(args.dataset)
            verify_dataset(args.dataset)


if __name__ == "__main__":
    main()

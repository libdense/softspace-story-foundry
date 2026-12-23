#!/usr/bin/env python3
"""Download public-domain Dante's Divine Comedy (Project Gutenberg #8800, Cary translation)."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/8800/pg8800.txt"


def fetch_divine_comedy(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists() or out_path.stat().st_size < 100_000:
        urllib.request.urlretrieve(GUTENBERG_URL, str(out_path))
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch public-domain Divine Comedy (Gutenberg #8800).")
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "corpus/pg8800.txt"),
        help="Destination path for pg8800.txt",
    )
    args = ap.parse_args()
    p = fetch_divine_comedy(Path(args.out))
    print(f"Ready: {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fetch assets for all TSX content packages."""

from pathlib import Path

from _fetch import main

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    main([root / name for name in ("robots", "robomimic", "frankakitchen", "robocasa")])

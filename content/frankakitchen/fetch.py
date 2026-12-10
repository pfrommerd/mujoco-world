"""Fetch this content package's assets."""

import sys
from pathlib import Path

package = Path(__file__).resolve().parent
sys.path.insert(0, str(package.parent))

from _fetch import main

if __name__ == "__main__":
    main([package])

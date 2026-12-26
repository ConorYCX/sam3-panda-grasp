#!/usr/bin/env python3
"""Run directly from this checkout without requiring an editable installation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from panda_pick_place.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

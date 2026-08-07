#!/usr/bin/env python3
"""Canonical entry point for MemPrism Router evaluation on Mind2Web."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_memcompiler_planner_mind2web import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())

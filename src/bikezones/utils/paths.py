"""Project paths. Everything is resolved from the repository root, never from the working directory."""

from __future__ import annotations

import os
from pathlib import Path

# src/bikezones/utils/paths.py -> repository root is three levels above the package directory.
# BIKEZONES_ROOT overrides it (used by tests and non-editable installs).
ROOT = Path(os.environ.get("BIKEZONES_ROOT", Path(__file__).resolve().parents[3]))

CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_LEGACY = RAW / "legacy"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
CATALOG = DATA / "catalog"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

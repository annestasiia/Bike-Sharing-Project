"""Employees at their place of work in Wolfsburg (Statistik der Bundesagentur für Arbeit).

Downloads the municipal xlsx (pinned by SHA-256 in data/catalog/ba_employment.yaml) and reads the
Wolfsburg row. Output: data/interim/jobs_total.json with workplace and residence counts and commuters.

Run:  python -m bikezones.data.jobs      (= part of make external)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from bikezones.data.legacy import http_fetch
from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog

OUT = paths.INTERIM / "jobs_total.json"
# 1-based positions of the table columns in a data row (key, name, then table columns 1..13)
COLUMNS = {"residence": 3, "workplace": 11, "live_and_work": 12, "in_commuters": 13, "out_commuters": 14}


class JobsError(RuntimeError):
    pass


def ensure_file(spec: dict[str, Any]) -> Path:
    path = paths.ROOT / spec["file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(http_fetch(spec["url"], timeout=600))
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != spec["sha256"]:
        raise JobsError(f"{path.name}: sha256 {actual[:12]} differs from the catalog {spec['sha256'][:12]}")
    return path


def read_row(path: Path, sheet: str, key: str) -> dict[str, int]:
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    for row in wb[sheet].iter_rows(values_only=True):
        if row and str(row[0]).strip() == key:
            return {name: int(row[pos - 1]) for name, pos in COLUMNS.items()} | {"name": str(row[1]).strip()}
    raise JobsError(f"municipality {key} not found in sheet {sheet}")


def main() -> int:
    spec = load_catalog()["ba_employment"]["file_download"]
    try:
        row = read_row(ensure_file(spec), spec["sheet"], spec["municipality_key"])
    except JobsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  ba_employment  {row['name']}: workplace {row['workplace']:,}, residence {row['residence']:,}, "
          f"in-commuters {row['in_commuters']:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

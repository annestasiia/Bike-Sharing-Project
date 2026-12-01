"""Call a Bike Hamburg 2014: bookings per station and hour (Zenodo 10.5281/zenodo.14711388, CC BY 4.0).

Downloads the CSV pinned by MD5 in data/catalog/call_a_bike_hamburg.yaml into data/raw/external/ and reads the hourly
booking totals over all stations. Used only for the stage 7 weekday profile check.

Run:  python -m bikezones.data.call_a_bike      (= part of make external)
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from bikezones.data.legacy import http_fetch
from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog


class CallABikeError(RuntimeError):
    pass


def entry() -> dict[str, Any]:
    return load_catalog()["call_a_bike_hamburg"]


def md5_of(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def ensure_file() -> Path:
    f = entry()["file"]
    path = paths.ROOT / f["path"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(http_fetch(f["url"], timeout=1200))
    actual = md5_of(path)
    if actual != f["md5"]:
        raise CallABikeError(f"{path.name}: md5 {actual} differs from the catalog {f['md5']}; inspect the file, "
                             "then update the catalog")
    return path


def hourly_totals(path: Path | None = None) -> pd.Series:
    """Bookings over all stations per timestamp (hourly), sorted by time."""
    d = pd.read_csv(path or ensure_file(), usecols=["DATE", "BOOKINGS"], parse_dates=["DATE"])
    return d.groupby("DATE").BOOKINGS.sum().sort_index()


def main() -> int:
    path = ensure_file()
    print(f"  {path.relative_to(paths.ROOT)}: md5 ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

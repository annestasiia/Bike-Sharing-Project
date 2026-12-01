"""Zensus 2022 population on the 100 m grid, cut to the demand area.

Downloads the Destatis zip (pinned by SHA-256 in data/catalog/zensus_population_100m.yaml), reads the
100 m CSV and keeps the cells whose square intersects the bounding box of the demand area. Output:
data/interim/zensus_100m.parquet with columns x, y (cell centre, EPSG:3035) and population.

Run:  python -m bikezones.data.zensus      (= part of make external)
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from bikezones.data.legacy import http_fetch
from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog

OUT = paths.INTERIM / "zensus_100m.parquet"


class ZensusError(RuntimeError):
    pass


def entry() -> dict[str, Any]:
    return load_catalog()["zensus_population_100m"]


def ensure_zip(z: dict[str, Any]) -> Path:
    path = paths.ROOT / z["file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(http_fetch(z["url"], timeout=600))
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != z["sha256"]:
        raise ZensusError(f"{path.name}: sha256 {actual[:12]} differs from the catalog {z['sha256'][:12]}; "
                          "Destatis may have updated the file: inspect it, then update the catalog")
    return path


def parse_population(values: pd.Series) -> pd.Series:
    """'–' / '-' mean exactly zero (dataset description); everything else is an integer count."""
    cleaned = values.astype(str).str.strip().replace({"–": "0", "-": "0", "": "0"})
    return pd.to_numeric(cleaned, errors="raise").astype("int64")


def read_cells(zip_path: Path, member: str, bbox: tuple[float, float, float, float], half: float) -> pd.DataFrame:
    """Cells whose square [x±half, y±half] intersects bbox (minx, miny, maxx, maxy) in the grid CRS."""
    minx, miny, maxx, maxy = bbox
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as f:
        df = pd.read_csv(f, sep=";", usecols=["x_mp_100m", "y_mp_100m", "Einwohner"], dtype={"Einwohner": str})
    keep = ((df.x_mp_100m + half >= minx) & (df.x_mp_100m - half <= maxx)
            & (df.y_mp_100m + half >= miny) & (df.y_mp_100m - half <= maxy))
    df = df[keep]
    return pd.DataFrame({"x": df.x_mp_100m.to_numpy(), "y": df.y_mp_100m.to_numpy(),
                         "population": parse_population(df.Einwohner).to_numpy()})


def main() -> int:
    from bikezones.data.osm_network import demand_area_wgs84

    e = entry()
    z = e["zip"]
    try:
        zip_path = ensure_zip(z)
    except ZensusError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    bbox = tuple(gpd.GeoSeries([demand_area_wgs84()], crs="EPSG:4326").to_crs(z["crs"]).total_bounds)
    cells = read_cells(zip_path, z["member"], bbox, z["cell_size_m"] / 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(OUT, index=False)
    print(f"  zensus_population_100m  {len(cells):>7,d} cells, {cells.population.sum():>9,d} residents "
          f"in the demand-area bbox -> {OUT.relative_to(paths.ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

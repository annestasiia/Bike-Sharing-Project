"""OSM points of interest and buildings for the demand area, from a dated Geofabrik extract.

The public Overpass servers did not deliver the POI and building queries reliably (stage 3), so
these two layers come from the Geofabrik extract of Lower Saxony, a dated file
pinned by SHA-256 in data/catalog/osm_extract.yaml. Steps:
  1. download the dated .osm.pbf (kept; never re-downloaded while the hash matches)
  2. read the GDAL layers `points` (nodes) and `multipolygons` (closed ways, multipolygon relations)
     straight from the extract, limited to the bounding box of the demand area; GDAL assembles the
     relation geometries, so no cropped intermediate file is written
  3. keep POIs (tags from config/destinations.yaml) and buildings inside the demand area, and stop if
     the counts fall outside params demand_checks.osm_* (guards against a wrong extent)
Outputs: data/raw/osm/pois.parquet, data/raw/osm/buildings.parquet

Run:  python -m bikezones.data.osm_extract      (= part of make external)
"""

from __future__ import annotations

import hashlib
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyogrio

from bikezones.data.legacy import http_fetch
from bikezones.data.osm_network import OSM_DIR, demand_area_wgs84
from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog
from bikezones.utils.params import load_params, load_yaml

POI_COLUMNS = ["amenity", "shop", "leisure", "tourism", "healthcare", "railway", "access", "name"]
BUILDING_COLUMNS = ["building", "building:levels", "amenity", "shop", "name"]
# GDAL stores tags without a column of their own as one hstore string: "key"=>"value","key2"=>"value2"
HSTORE = re.compile(r'"((?:[^"\\]|\\.)*)"=>"((?:[^"\\]|\\.)*)"')


def poi_tags(config: dict[str, Any]) -> dict[str, Any]:
    """Tags to keep: the union of all purpose tag lists ('any' -> every value, True)."""
    tags: dict[str, Any] = {}
    for spec in config["purposes"].values():
        for key, values in spec.items():
            if values == "any" or tags.get(key) is True:
                tags[key] = True
            else:
                tags[key] = sorted(set(tags.get(key, [])) | set(values))
    return tags


class ExtractError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_extract(spec: dict[str, Any]) -> Path:
    path = paths.ROOT / spec["file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(http_fetch(spec["url"], timeout=1800))
        tmp.replace(path)
    if spec.get("sha256") and sha256_file(path) != spec["sha256"]:
        raise ExtractError(f"{path.name} differs from the catalog sha256")
    return path


def parse_hstore(text) -> dict[str, str]:
    if not isinstance(text, str):
        return {}
    def unescape(s: str) -> str:
        return s.replace('\\"', '"').replace("\\\\", "\\")
    return {unescape(k): unescape(v) for k, v in HSTORE.findall(text)}


def tag_frame(raw: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One string column per tag: GDAL's own column if it has one, else the value from other_tags."""
    extra = raw["other_tags"] if "other_tags" in raw else pd.Series(None, index=raw.index, dtype=object)
    extra = extra.map(parse_hstore)
    out = pd.DataFrame(index=raw.index)
    for c in columns:
        out[c] = (raw[c] if c in raw else extra.map(lambda t, key=c: t.get(key))).astype("string")
    return out


def select(tags: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    """Rows with at least one tag of spec (value True = any value)."""
    hit = pd.Series(False, index=tags.index)
    for key, values in spec.items():
        col = tags[key]
        hit |= col.notna() & (True if values is True else col.isin(list(values)))
    return hit


def ids(raw: pd.DataFrame, layer: str) -> pd.DataFrame:
    """OSM element type and id: points are nodes; multipolygons come from a way or a relation."""
    if layer == "points":
        return pd.DataFrame({"element": "node", "osmid": raw["osm_id"].astype("int64")}, index=raw.index)
    from_way = raw["osm_way_id"].notna()
    return pd.DataFrame({"element": from_way.map({True: "way", False: "relation"}),
                         "osmid": raw["osm_way_id"].where(from_way, raw["osm_id"]).astype("int64")},
                        index=raw.index)


def read_layer(pbf: Path, layer: str, bbox: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    t = time.time()
    with warnings.catch_warnings():   # GDAL warns about broken rings in OSM; such objects are kept as GDAL repairs them
        warnings.simplefilter("ignore", RuntimeWarning)
        raw = pyogrio.read_dataframe(pbf, layer=layer, bbox=bbox)
    print(f"  osm_extract  read {layer}: {len(raw):,} objects in the bounding box, {time.time() - t:.0f} s")
    return raw


def features(raw: gpd.GeoDataFrame, layer: str, spec: dict[str, Any], columns: list[str]) -> gpd.GeoDataFrame:
    tags = tag_frame(raw, sorted(set(columns) | set(spec)))
    keep = select(tags, spec) & raw.geometry.notna()
    gdf = gpd.GeoDataFrame(pd.concat([ids(raw[keep], layer), tags.loc[keep, columns]], axis=1),
                           geometry=raw.geometry[keep], crs="EPSG:4326")
    return gdf.drop_duplicates(["element", "osmid"]).reset_index(drop=True)


def check_count(name: str, n: int, bounds: list[int]) -> None:
    if not bounds[0] <= n <= bounds[1]:
        raise ExtractError(f"{n:,} {name} in the demand area, expected {bounds[0]:,}..{bounds[1]:,}: "
                           "check the extent and the extract")


def main() -> int:
    spec = load_catalog()["osm_extract"]["extract"]
    checks = load_params()["demand_checks"]
    try:
        source = ensure_extract(spec)
    except ExtractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    area = demand_area_wgs84()
    config = load_yaml(paths.CONFIG / "destinations.yaml")
    tags = {k: (True if v is True else set(v)) for k, v in poi_tags(config).items()}
    points = read_layer(source, "points", area.bounds)
    polygons = read_layer(source, "multipolygons", area.bounds)
    pois = pd.concat([features(points, "points", tags, POI_COLUMNS),
                      features(polygons, "multipolygons", tags, POI_COLUMNS)], ignore_index=True)
    buildings = features(polygons, "multipolygons", {"building": True}, BUILDING_COLUMNS)
    pois = pois[pois.geometry.intersects(area)]
    buildings = buildings[buildings.geometry.intersects(area)]
    try:
        check_count("POIs", len(pois), checks["osm_pois_range"])
        check_count("buildings", len(buildings), checks["osm_buildings_range"])
    except ExtractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    pois.to_parquet(OSM_DIR / "pois.parquet")
    buildings.to_parquet(OSM_DIR / "buildings.parquet")
    print(f"  osm_extract  {source.name}: {len(pois):,} POIs, {len(buildings):,} buildings in the demand area")
    print(pois.element.value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

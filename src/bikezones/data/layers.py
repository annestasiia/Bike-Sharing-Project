"""Read catalogued layers from data/raw/ as GeoDataFrames.

Legacy snapshots are GeoJSON without a `crs` member, i.e. WGS84 lon/lat (RFC 7946). One legacy file,
`src/data/districtBoundaries.json`, is a mapping {district name: FeatureCollection}; it is flattened.
City layers carry their CRS in the file (EPSG:25832).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd

from bikezones.data.legacy import load_pin
from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog, usable_in_results
from bikezones.utils.params import load_study_area

WGS84 = "EPSG:4326"


def layer_path(entry: dict[str, Any]) -> Path:
    if entry.get("legacy"):
        return paths.ROOT / load_pin()["target_dir"] / entry["legacy"]["path"]
    if entry.get("city"):
        return paths.ROOT / entry["city"]["file"]
    raise KeyError(f"{entry.get('name')}: no legacy or city block, cannot locate the file")


def features_of(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        return data["features"]
    if isinstance(data, dict) and all(isinstance(v, dict) and v.get("type") == "FeatureCollection"
                                      for v in data.values()):
        return [f for fc in data.values() for f in fc["features"]]
    raise ValueError("not a FeatureCollection or a mapping of FeatureCollections")


def crs_of(data: Any) -> str:
    name = (data.get("crs") or {}).get("properties", {}).get("name") if isinstance(data, dict) else None
    if not name:
        return WGS84
    return "EPSG:" + name.rsplit(":", 1)[-1]


class UnverifiedLicenceError(RuntimeError):
    pass


def read_layer(name: str, to_metric: bool = True, catalog: dict[str, dict[str, Any]] | None = None,
               require_licence: bool = True) -> gpd.GeoDataFrame:
    """Layer `name` from the catalog, in the metric CRS of the study area (or as stored).

    Refuses layers with `licence_verified: false` unless require_licence=False,
    which only the inventory uses to describe every file.
    """
    catalog = load_catalog() if catalog is None else catalog
    if require_licence and not usable_in_results(catalog[name]):
        raise UnverifiedLicenceError(f"{name}: licence not verified, must not be used in results")
    data = json.loads(layer_path(catalog[name]).read_text(encoding="utf-8"))
    gdf = gpd.GeoDataFrame.from_features(features_of(data), crs=crs_of(data))
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
    return gdf.to_crs(load_study_area()["crs_metric"]) if to_metric else gdf

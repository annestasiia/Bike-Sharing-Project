"""Download the OSM street and path network for the demand area (city + buffer) as one snapshot.

Why not the legacy roads/footways: they cover only the city (not the 2 km buffer of the demand area)
and have no node ids. One `network_type="all"` graph is downloaded with
the tags LTS needs; walk and bike networks are derived from it by tag rules (bikezones.features.network),
so both come from the same snapshot.

The snapshot is kept: an existing file is never re-downloaded unless --refresh is given. Its SHA-256
and download time are written to data/raw/osm/manifest.json and must be copied into the catalog entry
`osm_network` (features_sha256 is not used here; the graph file is pinned as a whole).

Run:  python -m bikezones.data.osm_network            (= part of make external)
      python -m bikezones.data.osm_network --refresh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd

from bikezones.data.layers import read_layer
from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog
from bikezones.utils.params import load_study_area

OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api",
    "https://overpass.private.coffee/api",
    "https://overpass.kumi.systems/api",
)
OSM_DIR = paths.RAW / "osm"
GRAPH_FILE = OSM_DIR / "network_all.graphml"
WAY_TAGS = [
    "highway", "name", "oneway", "maxspeed", "lanes", "access", "foot", "bicycle", "motor_vehicle",
    "cycleway", "cycleway:left", "cycleway:right", "cycleway:both", "oneway:bicycle", "segregated",
    "bicycle_road", "cyclestreet", "sidewalk", "surface", "service", "junction", "zone:maxspeed",
]


def demand_area_wgs84() -> object:
    area = load_study_area()
    crs = area["crs_metric"]
    city = read_layer("city_districts").to_crs(crs).union_all()
    return gpd.GeoSeries([city.buffer(area["demand_area"]["buffer_m"])], crs=crs).to_crs("EPSG:4326").iloc[0]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def with_overpass(call):
    """Run an osmnx download, trying the Overpass mirrors in turn with growing pauses."""
    import osmnx as ox

    ox.settings.log_console = False
    ox.settings.use_cache = False
    ox.settings.requests_timeout = 600
    errors = []
    for attempt in range(len(OVERPASS_ENDPOINTS) * 2):
        url = OVERPASS_ENDPOINTS[attempt % len(OVERPASS_ENDPOINTS)]
        ox.settings.overpass_url = url
        try:
            return call()
        except (OSError, ValueError) as exc:  # network errors; osmnx raises ValueError subclasses for bad responses
            errors.append(f"{url}: {type(exc).__name__}: {str(exc)[:120]}")
            time.sleep(min(60, 10 * 2 ** attempt))
    raise RuntimeError("Overpass download failed on all endpoints:\n  " + "\n  ".join(errors))


def download(refresh: bool = False) -> dict:
    import osmnx as ox

    expected = (load_catalog().get("osm_network") or {}).get("osm", {}).get("graph_sha256")
    if GRAPH_FILE.exists() and not refresh:
        actual = sha256_file(GRAPH_FILE)
        if expected and actual != expected:
            raise RuntimeError(f"{GRAPH_FILE} differs from the catalog (expected {expected[:12]}, got {actual[:12]})")
        return {"action": "kept", "file": GRAPH_FILE.relative_to(paths.ROOT).as_posix(), "graph_sha256": actual}

    ox.settings.useful_tags_way = WAY_TAGS
    graph = with_overpass(lambda: ox.graph_from_polygon(demand_area_wgs84(), network_type="all", simplify=True,
                                                        retain_all=True, truncate_by_edge=True))
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(graph, GRAPH_FILE)
    row = {
        "action": "downloaded",
        "file": GRAPH_FILE.relative_to(paths.ROOT).as_posix(),
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "osmnx_version": ox.__version__,
        "overpass_url": ox.settings.overpass_url,
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "graph_sha256": sha256_file(GRAPH_FILE),
    }
    (OSM_DIR / "manifest.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="download again even if the snapshot exists")
    args = parser.parse_args(argv)
    try:
        row = download(refresh=args.refresh)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(row, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

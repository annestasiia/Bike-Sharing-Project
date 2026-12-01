"""Stage 1: sample sheet for the manual completeness check of OSM bike parking.

Two kinds of rows, each split evenly between the centre-scenario districts and the outer districts:
  osm_parking      random OSM bike parking points: does the city layer show parking here?   -> precision
  school / shop / stop   places where parking is expected: does the city layer show parking? -> recall
                   (recall = among expected places with parking in the city layer, share that OSM has
                   within params audit.parking_match_radius_m)

Reference: the city geoviewer, theme "Fahrradstadtplan", layer "Radverkehrsanlagen" (view only). Each row has a link that opens the viewer at the point.
Fill `city_layer_has_parking` with yes / no / unclear, optionally `city_capacity` and `notes`.

Run:  python scripts/parking_check_sheet.py            (refuses to overwrite a sheet with answers)
      python scripts/parking_check_sheet.py --force
"""

from __future__ import annotations

import argparse
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

from bikezones.data.layers import read_layer
from bikezones.features.audit import CENTRE, OUTER, districts_with_group, fill_capacity, tag_points
from bikezones.utils import paths
from bikezones.utils.params import load_params, load_study_area

SHEET = paths.ROOT / "research" / "parking_check_sample.csv"
VIEWER = "https://geoviewer.stadt.wolfsburg.de/default/?t=projects/gpt/fahrradstadtplan&s=1000&c={x:.0f},{y:.0f}"
OSM = "https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=19/{lat:.6f}/{lon:.6f}"
ANSWER_COLUMNS = ["city_layer_has_parking", "city_capacity", "notes"]


def expected_places(crs: str, districts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    pois = read_layer("legacy_facilities")
    pois = pois[pois.geometry.geom_type == "Point"]
    school = pois[pois.get("amenity").eq("school")].assign(kind="school")
    shop = pois[pois.get("shop").isin(["supermarket", "mall", "department_store"])].assign(kind="shop")
    stops = read_layer("legacy_bus_stops")
    stops = stops[stops.get("name").notna()].drop_duplicates("name").assign(kind="stop")
    places = pd.concat([g[["kind", "name", "geometry"]] for g in (school, shop, stops)], ignore_index=True)
    return tag_points(gpd.GeoDataFrame(places, geometry="geometry", crs=crs), districts)


def stratified(df: pd.DataFrame, n: int, rng: np.random.Generator, by: str) -> pd.DataFrame:
    """n rows, half centre and half outer; within an area, values of `by` take turns (round robin)."""
    picks = []
    for group, quota in ((CENTRE, n // 2), (OUTER, n - n // 2)):
        pool = df[df.area_group == group]
        queues = {k: list(g.index[rng.permutation(len(g))]) for k, g in pool.groupby(by)}
        order = [k for k in rng.permutation(sorted(queues))]
        chosen = []
        while len(chosen) < quota and any(queues.values()):
            for k in order:
                if queues[k] and len(chosen) < quota:
                    chosen.append(queues[k].pop())
        picks.append(pool.loc[chosen])
    return pd.concat(picks)


def build(seed: int) -> pd.DataFrame:
    params, area = load_params(), load_study_area()
    crs, a = area["crs_metric"], params["audit"]
    radius = a["parking_match_radius_m"]["mode"]
    n_osm, n_exp = a["parking_check_sample"]["osm_points"], a["parking_check_sample"]["expected_places"]
    rng = np.random.default_rng(seed)
    districts = districts_with_group(crs)

    parking = tag_points(fill_capacity(read_layer("legacy_bike_parking")), districts)
    parking = parking[parking.district.notna()]
    osm_rows = stratified(parking.assign(kind="osm_parking"), n_osm, rng, by="district")
    osm_rows = osm_rows.assign(name=osm_rows.get("name"), osm_capacity=osm_rows.capacity_n,
                               osm_id=osm_rows["_id"].astype("int64").astype(str))

    places = expected_places(crs, districts)
    places = places[places.district.notna()]
    exp_rows = stratified(places, n_exp, rng, by="kind").assign(osm_capacity=np.nan, osm_id="")

    rows = gpd.GeoDataFrame(pd.concat([osm_rows, exp_rows], ignore_index=True), geometry="geometry", crs=crs)
    nearest = gpd.sjoin_nearest(rows[["geometry"]], parking[["geometry"]], how="left", distance_col="dist")
    dist = nearest[~nearest.index.duplicated()]["dist"].where(rows.kind.ne("osm_parking"))
    rows["osm_parking_dist_m"] = dist.round(0)
    rows["osm_parking_within_radius"] = (dist <= radius).where(dist.notna())
    wgs = rows.geometry.to_crs("EPSG:4326")
    sheet = pd.DataFrame({
        "row": range(1, len(rows) + 1),
        "kind": rows.kind, "name": rows.name.fillna(""), "district": rows.district, "area_group": rows.area_group,
        "osm_id": rows.osm_id, "osm_capacity": rows.osm_capacity,
        "osm_parking_dist_m": rows.osm_parking_dist_m, "osm_parking_within_radius": rows.osm_parking_within_radius,
        "lat": wgs.y.round(6), "lon": wgs.x.round(6),
        "viewer_url": [VIEWER.format(x=p.x, y=p.y) for p in rows.geometry],
        "osm_url": [OSM.format(lat=p.y, lon=p.x) for p in wgs],
    })
    for c in ANSWER_COLUMNS:
        sheet[c] = ""
    return sheet


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="overwrite a sheet that already has answers")
    args = parser.parse_args(argv)
    if SHEET.exists() and not args.force:
        old = pd.read_csv(SHEET, dtype=str).fillna("")
        if (old.get("city_layer_has_parking", pd.Series(dtype=str)) != "").any():
            print(f"ERROR: {SHEET} already has answers; use --force to overwrite", file=sys.stderr)
            return 1
    sheet = build(load_params()["seed"])
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(SHEET, index=False, encoding="utf-8")
    print(f"{len(sheet)} rows -> {SHEET}")
    print(sheet.groupby(["area_group", "kind"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

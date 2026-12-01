"""Stage 1 inventory of the legacy-repository layers.

For every catalog entry with a `legacy:` block it measures the file (objects, geometry types, fields,
CRS, extent, share of objects with OSM ids, share of the city inside the layer's query extent) and
writes data/catalog/legacy_inventory.md. It also fills the `coverage`, `crs`, `features` and
`fields` lines of each catalog entry.

Provenance and the take / not-use decision per layer are judgements, recorded in PROVENANCE below
with the evidence they rest on (the legacy script that wrote the file, ids in the data).

Run:  python scripts/inventory_legacy.py      (= make inventory; needs make data)
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import shapely

from bikezones.data.layers import crs_of, features_of, layer_path, read_layer
from bikezones.data.legacy import load_pin
from bikezones.utils import paths
from bikezones.utils.catalog import legacy_entries
from bikezones.utils.params import load_study_area

OVERPASS_WIDE = "Overpass bbox 52.32,10.57,52.60,10.98 (scripts/downloadWolfsburgData.mjs)"
OVERPASS_NARROW = "Overpass bbox 52.35,10.67,52.50,10.90"
ADMIN = "Overpass area 'Wolfsburg' admin boundary"

# name: (original source, evidence, query extent as (s, w, n, e) or None, decision, reason)
PROVENANCE: dict[str, tuple[str, str, tuple[float, float, float, float] | None, str, str]] = {
    "legacy_bike_parking": ("OSM", f"node ids; {OVERPASS_WIDE}", (52.32, 10.57, 52.60, 10.98),
                            "use", "existing parking: audit, H3 status-quo baseline, candidates (stage 4)"),
    "legacy_car_parking": ("OSM", f"node/way ids; {OVERPASS_WIDE}, access != private", (52.32, 10.57, 52.60, 10.98),
                           "use", "candidate sites at car-park edges (stage 4)"),
    "legacy_bus_stops": ("OSM", f"node ids; {OVERPASS_WIDE}", (52.32, 10.57, 52.60, 10.98),
                         "use", "stops: attraction (stage 3), candidates (stage 4)"),
    "legacy_facilities": ("OSM", f"node/way ids; {OVERPASS_WIDE}", (52.32, 10.57, 52.60, 10.98),
                          "use", "destinations: attraction weights (stage 3), gap map"),
    "legacy_historic": ("OSM", f"node/way ids; {OVERPASS_WIDE}", (52.32, 10.57, 52.60, 10.98),
                        "use", "leisure destinations (stage 3)"),
    "legacy_cycling_official": ("Geoportal Wolfsburg `radwege` (dl-de/by-2.0)",
                                "identical ids and attributes to the WFS on 2026-10-21", None,
                                "use", "current cycling network, basis for LTS (stage 2)"),
    "legacy_cycling_osm": ("OSM", ("way ids; Overpass bbox 52.32,10.57,52.60,10.98 (scripts/downloadCyclingOnly.mjs). "
                                   "Query has cycleways, cycle lanes/tracks and path/track with bicycle access, but not "
                                   "footway + bicycle=yes ('Gehweg, Radfahrer frei')"), (52.32, 10.57, 52.60, 10.98),
                           "use", "cross-check of the city layer (completeness)"),
    "legacy_roads": ("OSM", f"osm_id; {ADMIN} (fetch_roads.py)", None,
                     "use", "street network for graphs and LTS (stage 2)"),
    "legacy_footways": ("OSM", f"osm_id; {ADMIN} (fetch_footways.py)", None,
                        "use", "walk network (stage 2)"),
    "legacy_landuse": ("OSM", "no ids in file; raw Overpass dump scripts/_landuse_raw.json (2026-06-20, ODbL)", None,
                       "use", "filters for candidates and built-up area (stages 3, 4)"),
    "legacy_parks_forests": ("OSM", ("way/relation ids; Overpass bbox 52.32,10.57,52.60,10.98 "
                                     "(scripts/downloadWolfsburgData.mjs, re-written by downloadForestsOnly/ParksOnly.mjs)"),
                             (52.32, 10.57, 52.60, 10.98), "use", "filters for candidates (stage 4)"),
    "legacy_transit": ("OSM", f"node/way ids; {OVERPASS_NARROW} (scripts/fetch-transit.cjs)",
                       (52.35, 10.67, 52.50, 10.90),
                       "use", "rail stations and route lines; bus stops come from legacy_bus_stops"),
    "legacy_bus_routes": ("OSM", "no properties; raw Overpass dump scripts/_bus_routes_raw.json (2026-06-20, ODbL)",
                          None, "not used", "route geometry without attributes; stops are enough"),
    "legacy_buildings": ("OSM", f"way/relation ids; {OVERPASS_NARROW} (scripts/fetch-buildings.cjs)",
                         (52.35, 10.67, 52.50, 10.90), "not used",
                         ("only ~900 facility buildings, not the building stock: unfit for population/jobs "
                          "allocation; full OSM buildings to be loaded in stage 3")),
    "legacy_all_districts": ("Geoportal Wolfsburg `opendata_stadtteile` (dl-de/by-2.0)",
                             "same 42 ids and names as the WFS on 2026-10-21", None,
                             "superseded", "loaded directly from the city as `city_districts`"),
    "legacy_district_boundaries": ("OSM", "scripts/fetch-districts.cjs (Overpass relations)", None,
                                   "superseded", "official boundaries `city_districts` are used instead"),
    "legacy_centrality": ("own work (legacy project)", "scripts/compute_centrality.py", None,
                          "not used", "output of the old method"),
    "legacy_centrality_hubs": ("own work (legacy project)", "scripts/compute_centrality_hubs.py", None,
                               "not used", "output of the old method; H3 baseline dropped"),
    "legacy_missing_links": ("own work (legacy project)",
                             "file holds 2 district polygons (Stadtmitte, Mitte-West), not cycling links",
                             None, "not used", "misnamed in stage 0; no use"),
}

FIELD_LINES = ("coverage", "crs", "features", "fields")


def osm_id_share(features: list[dict]) -> float:
    def has_id(p: dict) -> bool:
        return any(k in p for k in ("_id", "osm_id")) or bool(re.match(r"^(node|way|relation)/\d+$", str(p.get("id"))))
    return sum(has_id(f.get("properties") or {}) for f in features) / max(len(features), 1)


def extent_share(extent: tuple[float, float, float, float] | None, city_wgs84: shapely.Geometry) -> float | None:
    if extent is None:
        return None
    s, w, n, e = extent
    return shapely.box(w, s, e, n).intersection(city_wgs84).area / city_wgs84.area


def inspect(name: str, entry: dict, city_wgs84: shapely.Geometry, city_metric: shapely.Geometry,
            crs_metric: str) -> dict:
    data = json.loads(layer_path(entry).read_text(encoding="utf-8"))
    feats = features_of(data)
    fields = collections.Counter(k for f in feats for k in (f.get("properties") or {}))
    gdf = read_layer(name, require_licence=False)
    inside = gdf.geometry.representative_point().within(city_metric).mean() if len(gdf) else 0.0
    w, s, e, n = gdf.to_crs("EPSG:4326").total_bounds
    source, evidence, extent, decision, reason = PROVENANCE[name]
    return {
        "name": name,
        "file": entry["legacy"]["path"],
        "features": len(feats),
        "geometry": ", ".join(f"{k} {v}" for k, v in collections.Counter(
            (f.get("geometry") or {}).get("type") for f in feats).most_common()),
        "fields": [k for k, _ in fields.most_common(12)],
        "n_fields": len(fields),
        "crs": crs_of(data) + (" (GeoJSON default, no crs member)" if "crs" not in data else ""),
        "bbox": f"{s:.3f},{w:.3f},{n:.3f},{e:.3f}",
        "share_in_city": inside,
        "osm_ids": osm_id_share(feats),
        "extent_share": extent_share(extent, city_wgs84),
        "source": source, "evidence": evidence, "decision": decision, "reason": reason,
        "licence_verified": entry.get("licence_verified"),
        "status": entry.get("status"),
    }


def fill_catalog_lines(path: Path, row: dict) -> None:
    """Replace the four stage-1 placeholder lines of a catalog entry, keeping the rest of the file."""
    coverage = (f"bbox (S,W,N,E) {row['bbox']}; {row['share_in_city']:.0%} of objects inside the city"
                + (f"; query extent covers {row['extent_share']:.1%} of the city area"
                   if row["extent_share"] is not None else ""))
    values = {
        "coverage": json.dumps(coverage, ensure_ascii=False),
        "crs": json.dumps(row["crs"].split(" ")[0]),
        "features": str(row["features"]),
        "fields": json.dumps(row["fields"], ensure_ascii=False),
    }
    text = path.read_text(encoding="utf-8")
    for key in FIELD_LINES:
        text, n = re.subn(rf"(?m)^{key}:.*$", f"{key}: {values[key]}", text, count=1)
        if n != 1:
            raise ValueError(f"{path.name}: no '{key}:' line")
    path.write_text(text, encoding="utf-8")


def markdown(rows: list[dict], pin: dict) -> str:
    def pct(v: float | None) -> str:
        return "–" if v is None else f"{v:.0%}"
    lines = [
        "# Legacy layer inventory (stage 1)",
        "",
        f"Generated by `scripts/inventory_legacy.py` from `{pin['repo']}@{pin['commit'][:7]}`. Do not edit by hand.",
        "",
        ("Columns: *in city* = share of objects inside the official city boundary; *OSM ids* = share of objects "
         "carrying an OSM id; *extent* = share of the city area inside the query extent of the legacy download "
         "script (– = whole city or not a bbox query)."),
        "",
        "| Layer | Objects | Geometry | In city | OSM ids | Extent | Source | Licence ok | Decision |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(f"| `{r['name']}` | {r['features']:,} | {r['geometry']} | {pct(r['share_in_city'])} | "
                     f"{pct(r['osm_ids'])} | {pct(r['extent_share'])} | {r['source']} | "
                     f"{'yes' if r['licence_verified'] else 'no'} | **{r['decision']}** |")
    lines += ["", "## Per layer", ""]
    for r in rows:
        lines += [
            f"### `{r['name']}` — {r['decision']}",
            "",
            f"- File: `{r['file']}`; CRS: {r['crs']}; bbox (S,W,N,E): {r['bbox']}",
            f"- Fields ({r['n_fields']}): {', '.join(r['fields']) or '(none)'}",
            f"- Source: {r['source']}. Evidence: {r['evidence']}",
            f"- Why: {r['reason']}",
            "",
        ]
    lines += [
        "## Snapshot rule",
        "",
        ("Layers marked *use* are taken as snapshots from the pinned commit (status `observed`, `snapshot: true`). "
         "The pinned commit and the git blob hash in each catalog entry make the copy reproducible; a re-download "
         "script per layer is not written."),
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    area = load_study_area()
    crs_metric = area["crs_metric"]
    city_metric = read_layer("city_districts").union_all()
    city_wgs84 = gpd.GeoSeries([city_metric], crs=crs_metric).to_crs("EPSG:4326").iloc[0]
    entries = legacy_entries()
    missing = sorted(set(entries) - set(PROVENANCE))
    if missing:
        print(f"ERROR: no provenance recorded for {missing}", file=sys.stderr)
        return 1
    rows = [inspect(n, e, city_wgs84, city_metric, crs_metric) for n, e in entries.items()]
    order = {"use": 0, "superseded": 1, "not used": 2}
    rows.sort(key=lambda r: (order[r["decision"]], r["name"]))
    for r in rows:
        fill_catalog_lines(paths.CATALOG / f"{r['name']}.yaml", r)
    out = paths.CATALOG / "legacy_inventory.md"
    out.write_text(markdown(rows, load_pin()), encoding="utf-8")
    print(f"{len(rows)} layers -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

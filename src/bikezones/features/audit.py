"""Stage 1 audit: completeness of the cycling network and bike parking, supply on the H3 grid,
spatial clustering (Moran's I, Getis-Ord Gi*) and the gap map.

Run:  python -m bikezones.features.audit      (= make audit; needs make data first)

Outputs
  data/processed/supply_h3.parquet          supply per H3 cell (whole city), with hot-spot labels and gap class
  reports/tables/cycling_completeness.csv   city layer vs OSM, both directions, by class and area
  reports/tables/cycling_class_shares.csv   length of the city network by infrastructure class and area
  reports/tables/cycling_mismatches.csv     long city facility segments without an OSM counterpart (manual check)
  reports/tables/audit_by_district.csv      parking, destinations, stops and gap cells per district
  reports/tables/audit_summary.json         headline numbers for key_numbers.json
  reports/figures/01_infrastructure_gaps.png
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import esda
import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import W

from bikezones.data.layers import read_layer
from bikezones.features import grid
from bikezones.utils import paths
from bikezones.utils.params import load_params, load_study_area, load_yaml

CENTRE, OUTER, CITY = "centre", "outer", "city"
FACILITY_CLASSES = ("separated", "painted", "shared_path")
# OSM highway values of the street network a cyclist uses next to motor traffic
STREET_HIGHWAYS = (
    "primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link",
    "residential", "unclassified", "living_street",
)


# ---------- bike parking ----------

def parse_capacity(values: pd.Series) -> pd.Series:
    """Leading integer of an OSM `capacity` tag ('12', '8;4' -> 8); anything else is missing."""
    def one(v: Any) -> float:
        m = re.match(r"\s*(\d+)", str(v)) if pd.notna(v) else None
        return float(m.group(1)) if m else np.nan
    return values.map(one).astype(float)


def fill_capacity(parking: pd.DataFrame, type_col: str = "bicycle_parking") -> pd.DataFrame:
    """Add `capacity_n` (parsed), `capacity_filled` and `capacity_imputed`.

    Missing values take the median of the same `type_col` value; types without any known capacity
    (or without a type) take the overall median.
    """
    out = parking.copy()
    out["capacity_n"] = parse_capacity(out["capacity"]) if "capacity" in out else np.nan
    types = out[type_col].fillna("unknown") if type_col in out else pd.Series("unknown", index=out.index)
    by_type = out.groupby(types)["capacity_n"].median()
    overall = out["capacity_n"].median()
    fill = types.map(by_type).fillna(overall)
    out["capacity_imputed"] = out["capacity_n"].isna()
    out["capacity_filled"] = out["capacity_n"].fillna(fill)
    return out


# ---------- areas ----------

def districts_with_group(crs: str) -> gpd.GeoDataFrame:
    centre = set(load_study_area()["centre_scenario"]["districts"])
    d = read_layer("city_districts").to_crs(crs)[["name", "geometry"]].rename(columns={"name": "district"})
    d["area_group"] = np.where(d["district"].isin(centre), CENTRE, OUTER)
    return d


def tag_points(points: gpd.GeoDataFrame, districts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add district / area_group; points outside the city get NaN. Same-named OSM tags become osm_<tag>."""
    points = points.rename(columns={c: f"osm_{c}" for c in ("district", "area_group") if c in points})
    j = gpd.sjoin(points, districts, how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    return j.drop(columns=["index_right"])


def split_lines(lines: gpd.GeoDataFrame, districts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Cut lines at district borders; parts outside the city are dropped."""
    return gpd.overlay(lines, districts, how="intersection", keep_geom_type=True)


# ---------- completeness of lines ----------

def matched_length(lines: gpd.GeoSeries, reference: gpd.GeoSeries, buffer_m: float) -> pd.Series:
    """Length of each line that lies within `buffer_m` of any reference line."""
    zone = reference.buffer(buffer_m).union_all()
    return lines.intersection(zone).length


def completeness_table(lines: gpd.GeoDataFrame, reference: gpd.GeoDataFrame, buffer_m: float,
                       by: list[str]) -> pd.DataFrame:
    """Share of the length of `lines` matched by `reference`, per group and for all groups together."""
    df = lines.assign(length_m=lines.geometry.length,
                      matched_m=matched_length(lines.geometry, reference.geometry, buffer_m))
    rows = []
    for keys, g in df.groupby(by, dropna=False):
        rows.append(dict(zip(by, keys if isinstance(keys, tuple) else (keys,)),
                         length_km=g.length_m.sum() / 1e3, matched_km=g.matched_m.sum() / 1e3))
    out = pd.DataFrame(rows)
    out["share"] = out.matched_km / out.length_km
    return out


# ---------- spatial statistics ----------

def weights(cells: list[str]) -> W:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return W(grid.neighbours(cells), id_order=cells, silence_warnings=True)


def moran(y: np.ndarray, w: W, permutations: int, seed: int) -> dict[str, float]:
    np.random.seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = esda.Moran(np.asarray(y, dtype=float), w, transformation="r", permutations=permutations)
    return {"I": float(m.I), "EI": float(m.EI), "z_sim": float(m.z_sim), "p_sim": float(m.p_sim)}


def gi_star(y: np.ndarray, w: W, permutations: int, seed: int) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = esda.G_Local(np.asarray(y, dtype=float), w, transform="B", star=True,
                         permutations=permutations, seed=seed, n_jobs=1)
    return pd.DataFrame({"z": g.Zs, "p": g.p_sim})


def hotspot_label(z: pd.Series, p: pd.Series, alpha: float) -> pd.Series:
    label = np.where((p <= alpha) & (z > 0), "hot", np.where((p <= alpha) & (z < 0), "cold", "ns"))
    return pd.Series(label, index=z.index)


def gap_class(destinations: pd.Series, supply: pd.Series) -> pd.Series:
    """Cross destinations hot spots with supply hot spots."""
    d_hot, s_hot = destinations.eq("hot"), supply.eq("hot")
    return pd.Series(np.select([d_hot & ~s_hot, d_hot & s_hot, ~d_hot & s_hot],
                               ["gap", "matched", "supply_only"], "neither"), index=destinations.index)


# ---------- manual parking check ----------

def wilson_interval(k: int, n: int, level: float) -> tuple[float, float] | None:
    """Wilson score interval for a proportion k/n; stays inside [0, 1] for small n."""
    if n == 0:
        return None
    from scipy.stats import norm
    z = norm.ppf(0.5 + level / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (round(float(centre - half), 4), round(float(centre + half), 4))


def parking_check_estimates(sample: pd.DataFrame, level: float = 0.95) -> dict[str, Any]:
    """Agreement of OSM with the city layer, from the filled check sheet (research/parking_check_sample.csv).

    precision: share of sampled OSM parking points that the city layer also shows.
    recall:    among expected places where the city layer shows parking, share that OSM also has.
    Rows with an empty or 'unclear' answer are left out; counts and Wilson intervals are reported.
    """
    answers = sample["city_layer_has_parking"].fillna("").astype(str).str.strip().str.lower()
    within = sample["osm_parking_within_radius"].astype(str).str.strip().str.lower().eq("true")
    known = answers.isin(["yes", "no"])
    osm = sample["kind"].eq("osm_parking") & known
    exp = sample["kind"].ne("osm_parking") & known & answers.eq("yes")
    k_p, n_p = int((osm & answers.eq("yes")).sum()), int(osm.sum())
    k_r, n_r = int((exp & within).sum()), int(exp.sum())
    return {
        "osm_checked": n_p, "osm_confirmed": k_p,
        "expected_with_parking": n_r, "expected_with_parking_in_osm": k_r,
        "unanswered_or_unclear": int((~known).sum()),
        "precision": round(k_p / n_p, 4) if n_p else None,
        "precision_ci": wilson_interval(k_p, n_p, level),
        "recall": round(k_r / n_r, 4) if n_r else None,
        "recall_ci": wilson_interval(k_r, n_r, level),
        "ci_level": level,
    }


# ---------- run ----------

def write_figure(cells: gpd.GeoDataFrame, facilities: gpd.GeoDataFrame, districts: gpd.GeoDataFrame,
                 path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colours = {"gap": "#d95f02", "matched": "#1b9e77", "supply_only": "#7570b3", "neither": "#f2f2f2"}
    fig, ax = plt.subplots(figsize=(9, 9))
    city_cells = cells[cells.in_city]
    city_cells.plot(ax=ax, color=city_cells.gap_class.map(colours), edgecolor="white", linewidth=0.2)
    facilities.plot(ax=ax, color="#333333", linewidth=0.5)
    districts.boundary.plot(ax=ax, color="#999999", linewidth=0.6)
    districts[districts.area_group == CENTRE].dissolve().boundary.plot(ax=ax, color="black", linewidth=1.4)
    labels = {"gap": "many destinations, little bike parking", "matched": "destinations and parking",
              "supply_only": "parking without a destination cluster", "neither": "no cluster"}
    ax.legend(handles=[Patch(color=colours[k], label=labels[k]) for k in colours], loc="lower left", fontsize=8)
    ax.set_title("Bike parking vs destinations, Gi* hot spots on H3 res 9\n"
                 "lines: city cycling facilities; bold outline: centre scenario", fontsize=10)
    ax.set_axis_off()
    fig.text(0.01, 0.01, "Data: © OpenStreetMap contributors (ODbL); Stadt Wolfsburg (2026) dl-de/by-2-0",
             fontsize=7, color="#555555")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run() -> dict[str, Any]:
    params, area = load_params(), load_study_area()
    a = params["audit"]
    crs, res, seed = area["crs_metric"], area["grid"]["h3_resolution"], params["seed"]
    buffer_m = a["match_buffer_m"]["mode"]
    classes = load_yaml(paths.CONFIG / "cycling_types.yaml")

    districts = districts_with_group(crs)
    city = districts.union_all()

    # cycling network: city layer vs OSM
    official = read_layer("legacy_cycling_official")
    unknown_typ = sorted(set(official["typ"].dropna()) - set(classes["typ_to_class"]))
    if unknown_typ:
        raise ValueError(f"typ values missing in config/cycling_types.yaml: {unknown_typ}")
    official["infra_class"] = official["typ"].map(classes["typ_to_class"]).fillna("other")
    osm_cycling = read_layer("legacy_cycling_osm")
    off_d = split_lines(official[["typ", "infra_class", "geometry"]], districts)
    osm_d = split_lines(osm_cycling[["highway", "geometry"]], districts)

    city_in_osm = completeness_table(off_d, osm_cycling, buffer_m, ["area_group", "infra_class"])
    city_in_osm_all = completeness_table(off_d, osm_cycling, buffer_m, ["area_group"]).assign(infra_class="all")
    fac = off_d[off_d.infra_class.isin(FACILITY_CLASSES)]
    city_fac_all = completeness_table(fac, osm_cycling, buffer_m, ["area_group"]).assign(infra_class="facilities")
    osm_in_city = completeness_table(osm_d, official, buffer_m, ["area_group"]).assign(infra_class="all")
    completeness = pd.concat([
        pd.concat([city_in_osm, city_in_osm_all, city_fac_all]).assign(direction="city_layer_in_osm"),
        osm_in_city.assign(direction="osm_in_city_layer"),
    ], ignore_index=True)[["direction", "area_group", "infra_class", "length_km", "matched_km", "share"]]
    whole = (completeness.groupby(["direction", "infra_class"], as_index=False)[["length_km", "matched_km"]].sum()
             .assign(area_group=CITY))
    whole["share"] = whole.matched_km / whole.length_km
    completeness = pd.concat([completeness, whole], ignore_index=True).sort_values(
        ["direction", "infra_class", "area_group"]).reset_index(drop=True)

    # mismatches: long facility segments of the city layer with little OSM counterpart
    mm = fac.assign(length_m=fac.geometry.length,
                    matched_m=matched_length(fac.geometry, osm_cycling.geometry, buffer_m))
    mm["share"] = mm.matched_m / mm.length_m
    mm = mm[(mm.length_m >= a["mismatch_min_length_m"]) & (mm.share <= a["mismatch_max_share"])]
    pts = gpd.GeoSeries(mm.geometry.representative_point(), crs=crs).to_crs("EPSG:4326")
    mismatches = pd.DataFrame({
        "district": mm.district, "area_group": mm.area_group, "typ": mm.typ,
        "length_m": mm.length_m.round(0), "share_matched": mm.share.round(2),
        "lat": pts.y.round(6), "lon": pts.x.round(6),
    }).sort_values("length_m", ascending=False)

    class_shares = (off_d.assign(length_km=off_d.geometry.length / 1e3)
                    .groupby(["area_group", "infra_class"], as_index=False)["length_km"].sum())
    class_shares = pd.concat([class_shares, class_shares.groupby("infra_class", as_index=False)["length_km"].sum()
                              .assign(area_group=CITY)], ignore_index=True)
    class_shares["share"] = class_shares.length_km / class_shares.groupby("area_group")["length_km"].transform("sum")

    roads = read_layer("legacy_roads")
    streets = split_lines(roads[roads.highway.isin(STREET_HIGHWAYS)][["highway", "geometry"]], districts)
    street_cov = completeness_table(streets, official[official.infra_class.isin(FACILITY_CLASSES)],
                                    buffer_m, ["area_group"])

    # bike parking
    parking = tag_points(fill_capacity(read_layer("legacy_bike_parking")), districts)
    parking_city = parking[parking.district.notna()]
    restricted = parking_city["access"].isin(["private", "customers", "no"]) if "access" in parking_city else False

    # supply on the grid
    cells = grid.cells_covering(city, crs, res)
    cells["in_city"] = cells.geometry.centroid.within(city)
    cells = cells.merge(tag_points(gpd.GeoDataFrame(cells[["h3"]], geometry=cells.geometry.centroid, crs=crs),
                                   districts)[["h3", "district", "area_group"]], on="h3", how="left")

    def count(points: gpd.GeoDataFrame, column: str, value: str | None = None) -> pd.Series:
        h = grid.point_cells(points, res)
        s = points[value].groupby(h).sum() if value else h.value_counts()
        return cells.h3.map(s).fillna(0).rename(column)

    stops = read_layer("legacy_bus_stops")
    pois = read_layer("legacy_facilities")
    pois = pois[pois.geometry.geom_type == "Point"]
    cells["bike_parking_n"] = count(parking, "bike_parking_n").to_numpy()
    cells["bike_parking_capacity"] = count(parking, "bike_parking_capacity", "capacity_filled").to_numpy()
    cells["stops_n"] = count(stops, "stops_n").to_numpy()
    cells["poi_n"] = count(pois, "poi_n").to_numpy()
    lengths = grid.line_length_per_cell(official[["infra_class", "geometry"]], cells, by="infra_class")
    wide = lengths.pivot_table(index="h3", columns="infra_class", values="length_m", aggfunc="sum")
    for c in classes["class_order"]:
        cells[f"cycle_m_{c}"] = cells.h3.map(wide[c] if c in wide else pd.Series(dtype=float)).fillna(0).to_numpy()
    cells["cycle_m_facilities"] = cells[[f"cycle_m_{c}" for c in FACILITY_CLASSES]].sum(axis=1)

    # clustering on cells inside the city
    inside = cells[cells.in_city].reset_index(drop=True)
    w = weights(inside.h3.tolist())
    stats_vars = {"bike_parking_capacity": "parking", "poi_n": "destinations",
                  "cycle_m_facilities": "cycle_facilities", "stops_n": "stops"}
    moran_rows, labels = {}, {}
    for col, short in stats_vars.items():
        y = inside[col].to_numpy()
        moran_rows[col] = moran(y, w, a["permutations"], seed)
        g = gi_star(y, w, a["permutations"], seed)
        labels[f"gi_{short}_z"] = g.z.to_numpy()
        labels[f"gi_{short}_p"] = g.p.to_numpy()
        labels[f"hot_{short}"] = hotspot_label(g.z, g.p, a["p_value"]).to_numpy()
    inside = inside.assign(**labels)
    inside["gap_class"] = gap_class(inside.hot_destinations, inside.hot_parking).to_numpy()
    cells = cells.merge(inside[["h3", *labels, "gap_class"]], on="h3", how="left")

    # write
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(paths.PROCESSED / "supply_h3.parquet")
    # points counted by their own district; cells by the district of their centre
    pois_d, stops_d = tag_points(pois, districts), tag_points(stops, districts)
    by_district = (districts[["district", "area_group"]]
                   .merge(inside.groupby("district").agg(cells=("h3", "size"),
                                                         gap_cells=("gap_class", lambda s: int((s == "gap").sum()))),
                          on="district", how="left")
                   .assign(bike_parking_n=lambda d: d.district.map(parking_city.district.value_counts()),
                           bike_parking_capacity=lambda d: d.district.map(
                               parking_city.groupby("district").capacity_filled.sum()),
                           poi_n=lambda d: d.district.map(pois_d.district.value_counts()),
                           stops_n=lambda d: d.district.map(stops_d.district.value_counts()))
                   .fillna(0)
                   .astype({c: int for c in ("cells", "gap_cells", "bike_parking_n", "bike_parking_capacity",
                                             "poi_n", "stops_n")})
                   .sort_values("poi_n", ascending=False))
    by_district.to_csv(paths.TABLES / "audit_by_district.csv", index=False)
    completeness.round(4).to_csv(paths.TABLES / "cycling_completeness.csv", index=False)
    class_shares.round(4).to_csv(paths.TABLES / "cycling_class_shares.csv", index=False)
    mismatches.to_csv(paths.TABLES / "cycling_mismatches.csv", index=False)
    write_figure(cells, official[official.infra_class.isin(FACILITY_CLASSES)].clip(city), districts,
                 paths.FIGURES / "01_infrastructure_gaps.png")

    def share(direction: str, infra: str, grp: str) -> float:
        r = completeness[(completeness.direction == direction) & (completeness.infra_class == infra)
                         & (completeness.area_group == grp)]
        return round(float(r.share.iloc[0]), 4)

    gaps = inside.gap_class.value_counts()
    summary = {
        "h3_resolution": res,
        "cells_in_city": len(inside),
        "match_buffer_m": buffer_m,
        "cycling": {
            "city_layer_km_in_city": round(float(off_d.geometry.length.sum() / 1e3), 1),
            "osm_layer_km_in_city": round(float(osm_d.geometry.length.sum() / 1e3), 1),
            **{f"city_facilities_in_osm_{g}": share("city_layer_in_osm", "facilities", g) for g in (CENTRE, OUTER, CITY)},
            **{f"osm_in_city_layer_{g}": share("osm_in_city_layer", "all", g) for g in (CENTRE, OUTER, CITY)},
            "mismatch_segments": len(mismatches),
            **{f"streets_with_facility_{r.area_group}": round(float(r.share), 4) for r in street_cov.itertuples()},
        },
        "bike_parking": {
            "osm_points_in_city": len(parking_city),
            "osm_points_centre": int((parking_city.area_group == CENTRE).sum()),
            "share_capacity_missing": round(float(parking_city.capacity_imputed.mean()), 4),
            "capacity_filled_total": int(parking_city.capacity_filled.sum()),
            "share_restricted_access": round(float(np.mean(restricted)), 4),
            "districts_with_pois_but_no_parking": int(((by_district.bike_parking_n == 0)
                                                       & (by_district.poi_n > 0)).sum()),
            "max_share_one_district": round(float(by_district.bike_parking_n.max()
                                                  / max(by_district.bike_parking_n.sum(), 1)), 4),
        },
        "moran": {k: {kk: round(v, 4) for kk, v in d.items()} for k, d in moran_rows.items()},
        "gap_cells": {k: int(gaps.get(k, 0)) for k in ("gap", "matched", "supply_only", "neither")},
        "gap_cells_by_area": {g: int(((inside.gap_class == "gap") & (inside.area_group == g)).sum())
                              for g in (CENTRE, OUTER)},
    }
    check = paths.ROOT / "research" / "parking_check_sample.csv"
    if check.exists():
        summary["bike_parking"]["manual_check"] = parking_check_estimates(
            pd.read_csv(check, dtype=str, keep_default_na=False), a["ci_level"])
    (paths.TABLES / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    summary = run()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Destinations per H3 cell by trip purpose, and the floor-area shares for the jobs proxy.

Purposes and tag rules: config/destinations.yaml. Kindergartens come from the city layer (not OSM),
social facilities from the city layer are added to services, bus stops from legacy_bus_stops (distinct
stop names per cell), rail stations from OSM.

Jobs: the plant's jobs are spread over the floor area of buildings inside the plant district, all other
jobs over the non-residential floor area elsewhere in the city. The shares are stored per cell; the job
counts are applied per Monte Carlo draw in bikezones.models.demand.

Output: data/processed/destinations_h3.parquet
"""

from __future__ import annotations

import sys
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from bikezones.data.layers import read_layer
from bikezones.data.osm_network import OSM_DIR
from bikezones.features import grid as hgrid
from bikezones.features.lts import numbers
from bikezones.utils import paths
from bikezones.utils.params import load_params, load_study_area, load_yaml

PURPOSES = ("education", "services", "retail", "leisure", "transit")


def classify_pois(pois: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    """Purpose of each POI (first match in config order), or NA."""
    out = pd.Series(pd.NA, index=pois.index, dtype="string")
    private = pois.get("access", pd.Series(pd.NA, index=pois.index)).isin(config["private_access"])
    for purpose, spec in config["purposes"].items():
        hit = pd.Series(False, index=pois.index)
        for key, values in spec.items():
            if key not in pois:
                continue
            col = pois[key]
            if values == "any":
                hit |= col.notna() & ~col.isin(config["shop_exclude"])
            else:
                hit |= col.isin(values)
        if purpose == "leisure":
            hit &= ~private
        out = out.mask(out.isna() & hit, purpose)
    return out


def floor_area(buildings: gpd.GeoDataFrame, config: dict[str, Any], residential_area) -> pd.DataFrame:
    """Non-residential floor area (m²) per building; footprint × levels (tagged or default by type)."""
    b = config["buildings"]
    kind = buildings["building"].astype("string")
    footprint = buildings.geometry.area
    levels = buildings.get("building:levels", pd.Series(pd.NA, index=buildings.index)).map(
        lambda v: max(numbers(v), default=np.nan) if pd.notna(v) else np.nan)
    default = kind.map(b["default_levels"]).fillna(b["default_levels"]["other"]).astype(float)
    levels = levels.where(levels.between(1, b["max_levels"]), default)
    in_residential = buildings.geometry.representative_point().within(residential_area)
    nonres = ~kind.isin(b["residential"]) & ~kind.isin(b["no_jobs"]) & ~(kind.isin(b["ambiguous"]) & in_residential)
    return pd.DataFrame({"floor_m2": (footprint * levels).where(nonres, 0.0), "nonres": nonres})


def count_per_cell(points: gpd.GeoSeries, cell_ids: pd.Series, res: int, weights=None) -> pd.Series:
    h = hgrid.point_cells(gpd.GeoDataFrame(geometry=points), res)
    s = (pd.Series(weights if weights is not None else 1.0, index=h.index).groupby(h).sum())
    return cell_ids.map(s).fillna(0.0)


def run() -> pd.DataFrame:
    area, params = load_study_area(), load_params()
    crs, res = area["crs_metric"], area["grid"]["h3_resolution"]
    config = load_yaml(paths.CONFIG / "destinations.yaml")
    grid = gpd.read_parquet(paths.PROCESSED / "grid_h3.parquet")
    out = pd.DataFrame({"id": grid.id, "h3": grid.h3})

    pois = gpd.read_parquet(OSM_DIR / "pois.parquet").to_crs(crs)
    pois["purpose"] = classify_pois(pois, config)
    pois = pois[pois.purpose.notna()]
    pts = pois.geometry.representative_point()
    for p in PURPOSES:
        out[f"n_{p}"] = count_per_cell(pts[pois.purpose == p], out.h3, res).to_numpy()

    kitas = read_layer("city_kitas").to_crs(crs)
    social = read_layer("city_social_facilities").to_crs(crs)
    out["n_education"] += count_per_cell(kitas.geometry, out.h3, res).to_numpy()
    out["n_services"] += count_per_cell(social.geometry, out.h3, res).to_numpy()
    stops = read_layer("legacy_bus_stops").to_crs(crs)
    stops["cell"] = hgrid.point_cells(stops, res)
    distinct = stops.dropna(subset=["name"]).drop_duplicates(["cell", "name"])
    out["n_transit"] += out.h3.map(distinct.cell.value_counts()).fillna(0).to_numpy()

    districts = read_layer("city_districts").to_crs(crs)
    city = districts.union_all()
    plant = districts[districts.name == params["jobs"]["plant_district"]].union_all()
    landuse = read_layer("legacy_landuse").to_crs(crs)
    residential = landuse[landuse.category == "residential"].geometry.make_valid().union_all()   # legacy layer has invalid rings
    buildings = gpd.read_parquet(OSM_DIR / "buildings.parquet").to_crs(crs)
    buildings = buildings[buildings.geom_type.isin(["Polygon", "MultiPolygon"])]
    fa = floor_area(buildings, config, residential)
    rep = buildings.geometry.representative_point()
    in_plant, in_city = rep.within(plant), rep.within(city)
    plant_fa = buildings.geometry.area.where(in_plant, 0.0)      # all plant buildings host plant jobs
    other_fa = fa.floor_m2.where(in_city & ~in_plant, 0.0)
    out["plant_share"] = (count_per_cell(rep, out.h3, res, plant_fa.to_numpy()) / plant_fa.sum()).to_numpy()
    out["other_job_share"] = (count_per_cell(rep, out.h3, res, other_fa.to_numpy()) / other_fa.sum()).to_numpy()

    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(paths.PROCESSED / "destinations_h3.parquet", index=False)
    return out


def main() -> int:
    out = run()
    print(out[[c for c in out.columns if c.startswith("n_")]].sum().round().to_string())
    print("plant cells:", int((out.plant_share > 0).sum()), " cells with other jobs:", int((out.other_job_share > 0).sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

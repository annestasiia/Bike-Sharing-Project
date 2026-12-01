"""H3 grid: cells over an area, points and line lengths aggregated to cells, cell neighbours."""

from __future__ import annotations

import geopandas as gpd
import h3
import pandas as pd
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from bikezones.data.layers import WGS84, read_layer


def city_boundary(crs: str) -> BaseGeometry:
    """Union of the official city districts."""
    return read_layer("city_districts").to_crs(crs).union_all()


def cell_polygon(cell: str) -> Polygon:
    return Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(cell)])


def cells_gdf(cells: list[str], crs: str) -> gpd.GeoDataFrame:
    cells = sorted(set(cells))
    gdf = gpd.GeoDataFrame({"h3": cells}, geometry=[cell_polygon(c) for c in cells], crs=WGS84)
    return gdf.to_crs(crs)


def cells_covering(area: BaseGeometry, crs: str, resolution: int) -> gpd.GeoDataFrame:
    """Every cell that overlaps `area` (given in `crs`), so the area is covered without gaps."""
    area_wgs84 = gpd.GeoSeries([area], crs=crs).to_crs(WGS84).iloc[0]
    shape = h3.geo_to_h3shape(area_wgs84.__geo_interface__)
    cells = h3.h3shape_to_cells_experimental(shape, resolution, contain="overlap")
    return cells_gdf(list(cells), crs)


def point_cells(points: gpd.GeoDataFrame, resolution: int) -> pd.Series:
    """H3 cell of each point (points in any CRS)."""
    pts = points.geometry.to_crs(WGS84)
    return pd.Series([h3.latlng_to_cell(p.y, p.x, resolution) for p in pts], index=points.index, name="h3")


def line_length_per_cell(lines: gpd.GeoDataFrame, cells: gpd.GeoDataFrame, by: str | None = None) -> pd.DataFrame:
    """Length (CRS units) of `lines` inside each cell, optionally split by column `by`.

    Lines and cells must share a metric CRS. Parts outside every cell are dropped.
    """
    if lines.crs != cells.crs:
        raise ValueError(f"CRS differ: lines {lines.crs}, cells {cells.crs}")
    keep = [by] if by else []
    parts = gpd.overlay(lines[keep + ["geometry"]], cells[["h3", "geometry"]], how="intersection",
                        keep_geom_type=True)
    parts["length_m"] = parts.geometry.length
    return parts.groupby(["h3"] + keep, as_index=False)["length_m"].sum()


def neighbours(cells: list[str]) -> dict[str, list[str]]:
    """Adjacent cells (H3 ring 1) restricted to `cells`."""
    present = set(cells)
    return {c: sorted(n for n in h3.grid_ring(c, 1) if n in present) for c in cells}

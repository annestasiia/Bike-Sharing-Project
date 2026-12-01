"""Areal interpolation: move counts from source polygons to target polygons by share of area.

P_h = sum_c P_c * area(c ∩ h) / area(c)

Counts of a source polygon that lies partly outside every target are lost in proportion to the area
outside; for sources fully covered by the targets the total is preserved exactly.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
from shapely.geometry import box


def squares(x: pd.Series, y: pd.Series, size: float, crs: str) -> gpd.GeoSeries:
    """Square cells of side `size` around centres (x, y) in `crs`."""
    h = size / 2
    return gpd.GeoSeries([box(a - h, b - h, a + h, b + h) for a, b in zip(x, y)], crs=crs)


def areal_interpolate(sources: gpd.GeoDataFrame, value: str, targets: gpd.GeoDataFrame, key: str) -> pd.Series:
    """Sum of `value` per target `key`, splitting each source by area share. Same CRS required."""
    if sources.crs != targets.crs:
        raise ValueError(f"CRS differ: sources {sources.crs}, targets {targets.crs}")
    src = sources[[value, "geometry"]].assign(_src_area=sources.geometry.area)
    parts = gpd.overlay(src, targets[[key, "geometry"]], how="intersection", keep_geom_type=True)
    parts["_part"] = parts[value] * parts.geometry.area / parts["_src_area"]
    out = parts.groupby(key)["_part"].sum()
    return targets[key].map(out).fillna(0.0).rename(value)

"""Stage 1 tests on toy inputs with known answers (offline, no data/raw needed)."""

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from bikezones.features import audit, grid

CRS = "EPSG:25832"
X0, Y0 = 620_000, 5_810_000  # central Wolfsburg in UTM 32N


def lines(*coords):
    return gpd.GeoDataFrame(geometry=[LineString(c) for c in coords], crs=CRS)


def test_parse_capacity_takes_leading_integer():
    out = audit.parse_capacity(pd.Series(["12", "8;4", " 6 ", "yes", None, np.nan]))
    assert out.tolist()[:3] == [12, 8, 6]
    assert out.iloc[3:].isna().all()


def test_fill_capacity_uses_median_of_same_type_then_overall():
    df = pd.DataFrame({"capacity": ["10", "20", None, "4", None, None],
                       "bicycle_parking": ["stands", "stands", "stands", "wall_loops", "wall_loops", "shed"]})
    out = audit.fill_capacity(df)
    assert out.capacity_filled.tolist() == [10, 20, 15, 4, 4, 10]  # shed has no known value -> overall median 10
    assert out.capacity_imputed.tolist() == [False, False, True, False, True, True]


def test_matched_length_counts_only_parts_within_buffer():
    a = lines([(0, 0), (100, 0)])
    near = lines([(0, 10), (50, 10)])   # parallel 10 m away over the first half
    far = lines([(0, 50), (100, 50)])   # 50 m away
    # 50 m alongside plus the round cap: sqrt(15^2 - 10^2) beyond the end of the reference line
    expected = 50 + np.sqrt(15**2 - 10**2)
    assert audit.matched_length(a.geometry, near.geometry, 15).iloc[0] == pytest.approx(expected, abs=0.5)
    assert audit.matched_length(a.geometry, far.geometry, 15).iloc[0] == 0


def test_completeness_table_shares_per_group():
    a = lines([(0, 0), (100, 0)], [(0, 100), (100, 100)]).assign(g=["x", "y"])
    ref = lines([(-20, 0), (120, 0)])
    t = audit.completeness_table(a, ref, 15, ["g"]).set_index("g")
    assert t.loc["x", "share"] == pytest.approx(1.0)
    assert t.loc["y", "share"] == pytest.approx(0.0)


def test_cells_cover_the_area_without_gaps():
    area = box(X0, Y0, X0 + 2000, Y0 + 1500)
    cells = grid.cells_covering(area, CRS, 9)
    assert cells.union_all().buffer(1).contains(area)
    assert cells.h3.is_unique


def test_point_cells_matches_h3():
    pts = gpd.GeoDataFrame(geometry=[Point(10.7865, 52.4227)], crs="EPSG:4326").to_crs(CRS)
    assert grid.point_cells(pts, 9).iloc[0] == h3.latlng_to_cell(52.4227, 10.7865, 9)


def test_line_length_per_cell_preserves_total_length():
    area = box(X0, Y0, X0 + 3000, Y0 + 3000)
    cells = grid.cells_covering(area, CRS, 9)
    ls = lines([(X0 + 100, Y0 + 100), (X0 + 2900, Y0 + 2500)], [(X0 + 500, Y0 + 2900), (X0 + 2500, Y0 + 300)])
    ls["kind"] = ["a", "b"]
    out = grid.line_length_per_cell(ls, cells, by="kind")
    assert out.length_m.sum() == pytest.approx(ls.length.sum(), rel=1e-9)
    assert out.groupby("kind").length_m.sum()["a"] == pytest.approx(ls.length.iloc[0], rel=1e-9)


def test_neighbours_are_symmetric_and_interior_cells_have_six():
    centre = h3.latlng_to_cell(52.42, 10.78, 9)
    cells = list(h3.grid_disk(centre, 2))
    nb = grid.neighbours(cells)
    assert len(nb[centre]) == 6
    assert all(c in nb[n] for c, ns in nb.items() for n in ns)


def disk_values(hot: set[str], cells: list[str]) -> np.ndarray:
    return np.array([10.0 if c in hot else 0.0 for c in cells])


def test_moran_positive_for_cluster_and_gi_star_finds_it():
    centre = h3.latlng_to_cell(52.42, 10.78, 9)
    cells = sorted(h3.grid_disk(centre, 6))
    hot = set(h3.grid_disk(centre, 1))
    y = disk_values(hot, cells)
    w = audit.weights(cells)
    assert audit.moran(y, w, 99, seed=1)["I"] > 0.3
    g = audit.gi_star(y, w, 99, seed=1)
    labels = audit.hotspot_label(g.z, g.p, 0.05)
    assert labels[cells.index(centre)] == "hot"


def test_moran_is_reproducible_with_seed():
    centre = h3.latlng_to_cell(52.42, 10.78, 9)
    cells = sorted(h3.grid_disk(centre, 4))
    y = np.random.default_rng(0).random(len(cells))
    w = audit.weights(cells)
    assert audit.moran(y, w, 99, seed=7) == audit.moran(y, w, 99, seed=7)


def test_tag_points_keeps_osm_tag_named_district():
    districts = gpd.GeoDataFrame({"district": ["A"], "area_group": ["centre"]},
                                 geometry=[box(0, 0, 10, 10)], crs=CRS)
    pts = gpd.GeoDataFrame({"district": ["osm value", None]}, geometry=[Point(5, 5), Point(50, 50)], crs=CRS)
    out = audit.tag_points(pts, districts)
    assert out.district.tolist()[0] == "A" and pd.isna(out.district.iloc[1])
    assert out.osm_district.tolist()[0] == "osm value"


def test_gap_class_crosses_hot_spots():
    d = pd.Series(["hot", "hot", "ns", "cold"])
    s = pd.Series(["ns", "hot", "hot", "ns"])
    assert audit.gap_class(d, s).tolist() == ["gap", "matched", "supply_only", "neither"]


def test_parking_check_estimates_read_as_strings_like_the_csv():
    sheet = pd.DataFrame({
        "kind": ["osm_parking"] * 4 + ["school", "shop", "stop", "school"],
        "city_layer_has_parking": ["yes", "Yes ", "no", "", "yes", "yes", "no", "unclear"],
        "osm_parking_within_radius": [""] * 4 + ["True", "False", "True", "True"],
    })
    r = audit.parking_check_estimates(sheet)
    assert r["precision"] == pytest.approx(2 / 3, abs=1e-4)   # 3 answered OSM rows, 2 confirmed
    assert r["recall"] == pytest.approx(1 / 2)                # 2 expected places with city parking, 1 in OSM
    assert r["unanswered_or_unclear"] == 2
    lo, hi = r["precision_ci"]
    assert 0 <= lo < 2 / 3 < hi <= 1


def test_wilson_interval_known_value():
    # 4 of 15 at 95%: textbook Wilson interval ~ (0.109, 0.520)
    lo, hi = audit.wilson_interval(4, 15, 0.95)
    assert lo == pytest.approx(0.109, abs=0.002) and hi == pytest.approx(0.520, abs=0.002)
    assert audit.wilson_interval(0, 0, 0.95) is None

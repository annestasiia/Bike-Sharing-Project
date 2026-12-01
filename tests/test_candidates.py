"""Stage 4 candidate tests on toy inputs with known answers (offline)."""

import geopandas as gpd
import numpy as np
import pytest
import pandas as pd
from shapely.geometry import Point

from bikezones.features import candidates as C
from bikezones.utils import paths
from bikezones.utils.params import load_params, load_yaml

CRS = "EPSG:25832"
PRIORITY = ["bike_parking", "bus_stop", "pedestrian", "car_parking_street", "car_parking", "cell_centre"]
ACCESS = {"public": ["yes", "permissive", "destination", "public"], "owner_consent": ["customers"]}


def toy(rows):
    df = pd.DataFrame(rows, columns=["source", "point_id", "access_class", "capacity", "dist_lts2_m", "x", "y"])
    return gpd.GeoDataFrame(df.drop(columns=["x", "y"]), geometry=[Point(x, y) for x, y in zip(df.x, df.y)], crs=CRS)


def test_config_access_values_are_strings():
    cfg = load_yaml(paths.CONFIG / "candidates.yaml")
    assert all(isinstance(v, str) for v in cfg["access"]["public"] + cfg["access"]["owner_consent"])
    assert list(cfg["sources"]) == PRIORITY
    pc = load_params()["candidates"]
    assert pc["merge_radius_m"] > 0 and pc["max_walk_snap_m"] > 0


def test_access_class():
    a = pd.Series([None, "yes", "customers", "private", "no", "permit"])
    assert C.access_class(a, ACCESS).tolist() == ["public", "public", "owner_consent", "excluded", "excluded", "excluded"]


def test_tag_filter_keep_and_exclude():
    df = pd.DataFrame({"parking": ["surface", "street_side", "underground", None]})
    assert C.tag_filter(df, {"keep": {"parking": ["street_side"]}}).tolist() == [False, True, False, False]
    assert C.tag_filter(df, {"exclude": {"parking": ["street_side", "underground"]}}).tolist() == [True, False, False, True]


def test_capacity_parsing():
    assert C.to_capacity(pd.Series(["8", None, "ca. 10", "20"])).tolist()[::3] == [8.0, 20.0]
    assert C.to_capacity(pd.Series(["ca. 10"])).isna().all()


def test_example_from_the_discussion():
    # bike parking A, bus stop B 30 m from A, cell centre C 45 m from B and 75 m from A -> A and C kept, B into A
    pts = toy([("bike_parking", "A", "public", 10, 5, 0, 0),
               ("bus_stop", "B", "public", np.nan, 5, 30, 0),
               ("cell_centre", "C", "public", np.nan, 5, 75, 0)])
    cands, origin = C.merge_points(pts, PRIORITY, 50)
    assert sorted(cands.point_id) == ["A", "C"]
    a = cands.set_index("point_id").loc["A"]
    assert a.sources == "bike_parking;bus_stop" and a.n_points == 2 and a.existing_capacity == 10
    assert origin.loc[1] == a.cand_id


def test_priority_wins_regardless_of_input_order():
    pts = toy([("cell_centre", "C", "public", np.nan, 5, 0, 0),
               ("bike_parking", "A", "public", 4, 5, 20, 0)])
    cands, _ = C.merge_points(pts, PRIORITY, 50)
    assert cands.point_id.tolist() == ["A"]


def test_tie_breaks_capacity_then_lts2_then_id():
    pts = toy([("bike_parking", "small", "public", 4, 1, 0, 0),
               ("bike_parking", "big", "public", 30, 90, 10, 0)])
    assert C.merge_points(pts, PRIORITY, 50)[0].point_id.tolist() == ["big"]
    pts = toy([("bus_stop", "far", "public", np.nan, 80, 0, 0),
               ("bus_stop", "near", "public", np.nan, 10, 10, 0)])
    assert C.merge_points(pts, PRIORITY, 50)[0].point_id.tolist() == ["near"]
    pts = toy([("bus_stop", "z", "public", np.nan, 10, 0, 0),
               ("bus_stop", "a", "public", np.nan, 10, 10, 0)])
    assert C.merge_points(pts, PRIORITY, 50)[0].point_id.tolist() == ["a"]


def test_owner_consent_never_absorbs_public():
    # supermarket car park has higher priority than a cell centre, but must not swallow it
    pts = toy([("car_parking", "shop", "owner_consent", np.nan, 5, 0, 0),
               ("cell_centre", "C", "public", np.nan, 5, 20, 0),
               ("car_parking", "shop2", "owner_consent", np.nan, 5, 200, 0)])
    cands, _ = C.merge_points(pts, PRIORITY, 50)
    got = cands.set_index("point_id").needs_owner_consent.to_dict()
    assert got == {"C": False, "shop2": True}


def test_kept_candidates_are_farther_apart_than_radius():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 500, (300, 2))
    src = rng.choice(PRIORITY, 300)
    pts = toy([(s, f"p{i}", "public", np.nan, 5, x, y) for i, (s, (x, y)) in enumerate(zip(src, xy))])
    cands, origin = C.merge_points(pts, PRIORITY, 50)
    assert C.min_pair_distance(cands) > 50
    assert cands.n_points.sum() == len(pts) and origin.notna().all()
    # every merged point lies within the radius of its candidate
    pos = cands.set_index("cand_id").geometry
    d = [pts.geometry.iloc[i].distance(pos.loc[c]) for i, c in origin.items()]
    assert max(d) <= 50


def test_exclusion_reason_first_failure():
    p = pd.DataFrame({"in_opt_area": [True, False, True, True, True], "in_plant": [False, True, False, False, False],
                      "access_class": ["public", "public", "excluded", "public", "public"],
                      "tag_ok": [True, True, True, True, True], "walk_snap_m": [10, 10, 10, 80, 10],
                      "dist_lts2_m": [10, 10, 10, 10, 150]})
    assert C.exclusion_reason(p, 50, 100).tolist() == ["", "outside_opt_area", "access", "no_walk_node", "far_from_lts2"]


def test_cell_centre_moves_to_nearest_node_inside_the_cell():
    nodes_h3 = pd.Series(["a", "a", "b"])
    node_xy = np.array([[10.0, 0], [3, 0], [1, 0]])     # the node at x=1 is closest but lies in cell b
    k = C.nearest_node_in_cell(pd.Series(["a", "c"]), np.array([[0.0, 0], [0, 0]]), nodes_h3, node_xy)
    assert k.tolist() == [1, -1]


def test_hexagon_mean_radius_matches_sampling():
    from shapely.geometry import Polygon
    R = 200.0
    hexagon = Polygon([(R * np.cos(a), R * np.sin(a)) for a in np.arange(6) * np.pi / 3])
    rng = np.random.default_rng(1)
    xy = rng.uniform(-R, R, (400_000, 2))
    from shapely import contains_xy
    xy = xy[contains_xy(hexagon, xy[:, 0], xy[:, 1])]
    assert C.cell_mean_radius(np.array([hexagon.area]))[0] == pytest.approx(np.hypot(*xy.T).mean(), rel=0.01)


def test_effective_distance_limits():
    d = C.effective_distance(np.array([0.0, 600.0]), np.array([115.0, 115.0]))
    assert d[0] == pytest.approx(115) and d[1] == pytest.approx(611, abs=1)


def test_cell_candidate_walk_on_a_line():
    # nodes 0-1-2-3 on a line, 100 m apart; cells at nodes 0 and 3, candidate at node 1 (+10 m link) and node 3
    from scipy.sparse import csr_matrix
    u, v = np.array([0, 1, 2]), np.array([1, 2, 3])
    mat = csr_matrix((np.full(3, 100.0), (u, v)), shape=(4, 4))
    out = C.cell_candidate_walk(mat, cell_node=np.array([0, 3, -1]), cell_id=np.array([10, 11, 12]),
                                cell_r=np.array([0.0, 0.0, 0.0]), cand_node=np.array([1, 3]),
                                cand_snap=np.array([10.0, 0.0]), cand_id=np.array(["a", "b"]), max_m=250)
    got = {(r.cell_id, r.cand_id): r.dist_net_m for r in out.itertuples()}
    # a: to cell 10 = 110, to cell 11 = 210; b: to cell 11 = 0, to cell 10 = 300 > 250 (dropped); cell 12 has no node
    assert got == {(10, "a"): 110, (11, "a"): 210, (11, "b"): 0}

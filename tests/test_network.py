"""Stage 2 tests on toy inputs with known answers (offline)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, box

from bikezones.features import lts as L
from bikezones.features import network as N
from bikezones.features.interpolation import areal_interpolate, squares

CRS = "EPSG:25832"
RULES = L.load_rules()


# ---------- interpolation ----------

def test_interpolation_preserves_total_when_targets_cover_sources():
    src = gpd.GeoDataFrame({"pop": [100.0, 40.0]}, geometry=squares(pd.Series([50, 150]), pd.Series([50, 50]),
                                                                     100, CRS).to_numpy(), crs=CRS)
    tgt = gpd.GeoDataFrame({"k": ["a", "b"]}, geometry=[box(0, 0, 120, 100), box(120, 0, 200, 100)], crs=CRS)
    out = areal_interpolate(src, "pop", tgt, "k")
    assert out.sum() == pytest.approx(140)
    assert out.tolist() == pytest.approx([100 + 40 * 0.2, 40 * 0.8])


def test_interpolation_drops_share_outside_targets():
    src = gpd.GeoDataFrame({"pop": [100.0]}, geometry=[box(0, 0, 100, 100)], crs=CRS)
    tgt = gpd.GeoDataFrame({"k": ["a"]}, geometry=[box(0, 0, 25, 100)], crs=CRS)
    assert areal_interpolate(src, "pop", tgt, "k").iloc[0] == pytest.approx(25)


# ---------- tags and LTS ----------

@pytest.mark.parametrize("raw, highway, expected", [
    ("30", "residential", (30, False)),
    ("DE:zone30", "residential", (30, False)),
    (["30", "50"], "tertiary", (50, False)),
    ("20 mph", "residential", (pytest.approx(32.2, abs=0.1), False)),
    (None, "residential", (30, True)),
    (None, "primary", (50, True)),
])
def test_speed_parsing_and_defaults(raw, highway, expected):
    assert L.speed_kmh(raw, highway, RULES) == expected


@pytest.mark.parametrize("tags, city, expected", [
    ({"highway": "residential", "maxspeed": "30"}, None, 1),
    ({"highway": "residential", "maxspeed": "50"}, None, 2),
    ({"highway": "primary", "maxspeed": "50", "lanes": "2"}, None, 3),
    ({"highway": "primary", "maxspeed": "50", "lanes": "4"}, None, 4),
    ({"highway": "primary", "maxspeed": "70"}, None, 4),
    ({"highway": "secondary", "maxspeed": "50", "lanes": "2", "cycleway:right": "lane"}, None, 2),
    ({"highway": "secondary", "maxspeed": "70", "cycleway": "lane"}, None, 4),
    ({"highway": "primary", "maxspeed": "50", "cycleway:right": "track"}, None, 1),
    ({"highway": "cycleway"}, None, 1),
    ({"highway": "residential", "maxspeed": "50", "bicycle_road": "yes"}, None, 1),
    ({"highway": "primary", "maxspeed": "50", "lanes": "4"}, "separated", 1),
    ({"highway": "primary", "maxspeed": "50", "lanes": "2"}, "painted", 2),
    ({"highway": "primary", "maxspeed": "50", "lanes": "2"}, "mixed_traffic", 3),
])
def test_lts_rules(tags, city, expected):
    assert L.lts(tags, RULES, city)[0] == expected


@pytest.mark.parametrize("tags, walk, bike", [
    ({"highway": "footway"}, True, False),
    ({"highway": "footway", "bicycle": "yes"}, True, True),
    ({"highway": "cycleway"}, False, True),
    ({"highway": "cycleway", "foot": "designated"}, True, True),
    ({"highway": "motorway"}, False, False),
    ({"highway": "trunk"}, False, False),
    ({"highway": "trunk", "bicycle": "yes"}, False, True),
    ({"highway": "service", "access": "private"}, False, False),
    ({"highway": "steps"}, True, False),
    ({"highway": "path", "bicycle": "no"}, True, False),
    ({"highway": ["residential", "service"]}, True, True),
])
def test_access_rules(tags, walk, bike):
    assert (L.walk_allowed(tags, RULES), L.bike_allowed(tags, RULES)) == (walk, bike)


@pytest.mark.parametrize("tags, city, expected", [
    ({"highway": "track"}, None, True),
    ({"highway": "track", "surface": "asphalt"}, None, False),
    ({"highway": "path", "surface": "gravel"}, None, True),
    ({"highway": "path", "bicycle": "designated"}, None, False),
    ({"highway": "cycleway"}, None, False),
    ({"highway": "residential", "surface": "gravel"}, None, False),   # streets keep their LTS
    ({"highway": "track"}, "separated", False),                        # city says cycle track
])
def test_rough_surface(tags, city, expected):
    assert L.rough(tags, RULES, city) is expected


def test_refresh_model_km_keeps_router_answers():
    sheet = pd.DataFrame({"o_h3": ["a"], "d_h3": ["b"], "model_km": [2.0], "router_km": ["2.5"]})
    cells = pd.DataFrame({"h3": ["a", "b"], "id": [0, 1]})
    od = pd.DataFrame({"o": [0], "d": [1], **{c: [500.0 if c == "len_lts1" else 0.0] for c in N.LEN_COLS}})
    out = N.refresh_model_km(sheet, od, cells)
    assert out.model_km.tolist() == [0.5] and out.model_km_first.tolist() == [2.0]
    assert out.router_km.tolist() == ["2.5"]


def test_contraflow():
    assert L.bike_contraflow({"oneway:bicycle": "no"}, RULES)
    assert L.bike_contraflow({"cycleway:left": "opposite_lane"}, RULES)
    assert not L.bike_contraflow({"highway": "residential"}, RULES)


# ---------- graph helpers ----------

def test_dedupe_keeps_cheapest_parallel_arc():
    a = N.dedupe_arcs(np.array([0, 0, 1]), np.array([1, 1, 2]), np.array([5.0, 3.0, 1.0]),
                      length=np.array([5.0, 3.0, 1.0]))
    assert a[["u", "v", "w"]].values.tolist() == [[0, 1, 3.0], [1, 2, 1.0]]


def test_tree_sums_match_brute_force():
    rng = np.random.default_rng(3)
    n = 200
    pred = np.array([-9999] + [rng.integers(0, i) for i in range(1, n)])   # node 0 is the root
    contrib = rng.random((1, n, 4)).astype(np.float32)
    contrib[0, 0] = 0
    got = N.tree_sums(pred[None, :], contrib)[0]
    for v in rng.choice(n, 20, replace=False):
        total, x = np.zeros(4), v
        while x != 0:
            total += contrib[0, x]
            x = pred[x]
        assert got[v] == pytest.approx(total, rel=1e-5)


def test_bike_od_composition_on_a_toy_graph():
    # 0 -> 1 -> 2 -> 3, lengths 100/200/300 in classes lts1/lts3/rough; a direct lts4 shortcut 0 -> 3 of 500 m
    k = np.array([1.0, 1.15, 1.5, 2.5, 1.6])
    u, v = np.array([0, 1, 2, 0]), np.array([1, 2, 3, 3])
    length, cls = np.array([100.0, 200, 300, 500]), np.array([0, 2, 4, 3])
    arcs = N.dedupe_arcs(u, v, length * k[cls], length=length, cls=cls)
    cells = pd.DataFrame({"id": [10, 11, 12], "bike_node": [0, 3, -1]})
    od = N.bike_od(arcs, 4, cells, max_plain_m=10_000, limit_w=1e9, batch=8)
    row = od[(od.o == 10) & (od.d == 11)].iloc[0]
    # weighted: chain 100 + 300 + 480 = 880 < shortcut 1250, so the chain is used
    assert row[N.LEN_COLS].tolist() == pytest.approx([100, 0, 200, 0, 300])
    assert not ((od.o == 11) & (od.d == 10)).any()   # one-way: no path back
    assert 12 not in set(od.o) | set(od.d)            # cell without node


def test_bike_od_respects_max_length():
    arcs = N.dedupe_arcs(np.array([0]), np.array([1]), np.array([800.0]), length=np.array([800.0]), cls=np.array([0]))
    cells = pd.DataFrame({"id": [0, 1], "bike_node": [0, 1]})
    assert N.bike_od(arcs, 2, cells, max_plain_m=500, limit_w=1e9, batch=8).empty


def test_walk_od_symmetric_and_self_pairs():
    arcs = N.dedupe_arcs(np.array([0, 1]), np.array([1, 0]), np.array([50.0, 50.0]), length=np.array([50.0, 50.0]))
    cells = pd.DataFrame({"id": [0, 1], "walk_node": [0, 1]})
    od = N.walk_od(arcs, 2, cells, 100).sort_values(["o", "d"])
    assert od[["o", "d", "dist_m"]].values.tolist() == [[0, 0, 0], [0, 1, 50], [1, 0, 50], [1, 1, 0]]


def test_match_city_needs_proximity_and_direction():
    city = gpd.GeoDataFrame({"infra_class": ["separated"]}, geometry=[LineString([(0, 0), (100, 0)])], crs=CRS)
    edges = gpd.GeoDataFrame(geometry=[LineString([(0, 5), (100, 5)]),      # parallel, 5 m
                                       LineString([(50, -40), (50, 40)]),    # perpendicular
                                       LineString([(0, 60), (100, 60)])],    # parallel, 60 m
                             crs=CRS)
    m = N.match_city(edges, city, 15, 30)
    assert m.to_dict() == {0: "separated"}


def test_share_with_parking_nearby():
    cells = pd.DataFrame({"id": [0, 1, 2], "h3": ["a", "b", "c"], "population": [100.0, 50.0, 50.0],
                          "in_city": [True, True, True], "area_group": ["centre", "outer", "outer"]})
    wod = pd.DataFrame({"o": [0, 1, 1, 2], "d": [0, 0, 1, 2], "dist_m": [0, 250, 0, 0]})
    s = N.share_with_parking_nearby(cells, wod, pd.Series({"a": 2}), 300)
    assert s == {"city": 0.75, "centre": 1.0, "outer": 0.5}


def test_route_check_result():
    sheet = pd.DataFrame({"model_km": [1.0, 2.0, 3.0], "router_km": ["1.1", "", "4.0"]})
    r = N.route_check_result(sheet, 0.2)
    assert r["pairs_checked"] == 2 and r["within_tolerance"] == 1
    assert N.route_check_result(sheet.assign(router_km=""), 0.2) is None

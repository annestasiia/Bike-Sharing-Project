"""Stage 3 tests on toy inputs with known answers (offline)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from bikezones.features import destinations as D
from bikezones.models import demand as M
from bikezones.utils.params import load_params


def test_latin_hypercube_stays_in_range_and_is_reproducible():
    triples = {"a": {"low": 1, "mode": 2, "high": 4}, "b": {"low": 5, "mode": 5, "high": 5}}
    x = M.latin_hypercube(triples, 200, seed=3)
    assert x.a.between(1, 4).all() and (x.b == 5).all()
    assert x.equals(M.latin_hypercube(triples, 200, seed=3))
    # stratified: each tenth of the CDF holds exactly 20 draws
    from scipy.stats import triang
    u = triang(0.5 / 1.5 * 1.0, loc=1, scale=3).cdf(x.a)
    assert np.histogram(u, bins=10, range=(0, 1))[0].tolist() == [20] * 10


def test_every_drawn_parameter_exists_in_params():
    params = load_params()
    for name, path in M.DRAWN.items():
        t = M.lookup(params, path)
        assert all(t[k] is not None for k in ("low", "mode", "high")), name


def test_gravity_conserves_origin_totals():
    o = np.array([0, 0, 0, 1, 1])
    d = np.array([1, 2, 3, 0, 2])
    t = np.array([5.0, 10.0, 40.0, 5.0, 8.0])
    attraction = np.array([1.0, 2.0, 3.0, 4.0])[d]
    origins = np.array([100.0, 50.0, 0.0, 0.0])
    reach = t <= 30
    trips, lost = M.gravity(o, origins, attraction, t, 0.1, reach, 4)
    assert np.bincount(o, weights=trips, minlength=4)[:2] == pytest.approx([100, 50])
    assert trips[2] == 0 and lost == 0
    # hand check for origin 0: weights 2e^-0.5 and 3e^-1
    w = np.array([2 * np.exp(-0.5), 3 * np.exp(-1.0)])
    assert trips[:2] == pytest.approx(100 * w / w.sum())


def test_gravity_reports_origins_without_destinations():
    trips, lost = M.gravity(np.array([0]), np.array([10.0, 0]), np.array([1.0]), np.array([50.0]), 0.1,
                            np.array([False]), 2)
    assert trips.sum() == 0 and lost == 10


def test_weighted_median():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert M.weighted_median(v, np.array([1, 1, 1, 10.0])) == 4.0
    assert M.weighted_median(v, np.array([10, 1, 1, 1.0])) == 1.0


def test_calibrate_d2_hits_target_median():
    d = np.linspace(0.1, 9, 2000)
    base = np.exp(-0.3 * d) * (1 - np.exp(-d / 0.8))
    d2, flag = M.calibrate_d2(d, base, 2.0)
    assert flag == "ok"
    assert M.weighted_median(d, base * np.exp(-d / d2)) == pytest.approx(2.0, abs=0.02)


def test_calibrate_d2_flags_unreachable_target():
    d = np.linspace(0.1, 3, 100)
    assert M.calibrate_d2(d, np.ones_like(d), 5.0)[1] == "median_above_reach"


def test_run_draw_hits_share_target_and_balances_cells():
    # three cells on a line, 1 km apart
    inp = M.Inputs(
        o=np.array([0, 0, 1, 1, 2, 2]), d=np.array([1, 2, 0, 2, 0, 1]),
        lengths=np.array([[1000, 0, 0, 0, 0], [2000, 0, 0, 0, 0], [1000, 0, 0, 0, 0],
                          [1000, 0, 0, 0, 0], [2000, 0, 0, 0, 0], [1000, 0, 0, 0, 0]], np.float32),
        d_km=np.array([1, 2, 1, 1, 2, 1.0]), order=np.argsort([1, 2, 1, 1, 2, 1], kind="stable"),
        population=np.array([1000.0, 500.0, 0.0]),
        counts={p: np.array([1.0, 1.0, 1.0]) for p in M.PURPOSES},
        plant_share=np.array([0.0, 0.0, 1.0]), other_share=np.array([0.5, 0.5, 0.0]),
        sv_jobs=1000.0, n_cells=3)
    params = load_params()
    p = M.mode_draw({k: M.lookup(params, v) for k, v in M.DRAWN.items()})
    p["plant_jobs"] = 400.0
    r = M.run_draw(inp, p, keep_od=True)
    assert r["total_trips"] == pytest.approx(p.target_share * p.tau * 1500)
    od = M.directed_od(r["od"], 0.0)
    dep = od.groupby("o").trips.sum().reindex(range(3), fill_value=0)
    arr = od.groupby("d").trips.sum().reindex(range(3), fill_value=0)
    assert dep.to_numpy() == pytest.approx(arr.to_numpy())          # daily balance per cell
    assert dep.to_numpy() == pytest.approx(r["departures"], rel=1e-5)
    assert (od.shift_out[od.d != 2] == 0).all() and (od.shift_out[od.d == 2] > 0).all()


def toy_inputs():
    return M.Inputs(
        o=np.array([0, 0, 1, 1, 2, 2]), d=np.array([1, 2, 0, 2, 0, 1]),
        lengths=np.array([[1000, 0, 0, 0, 0], [2000, 0, 0, 0, 0], [1000, 0, 0, 0, 0],
                          [1000, 0, 0, 0, 0], [2000, 0, 0, 0, 0], [1000, 0, 0, 0, 0]], np.float32),
        d_km=np.array([1, 2, 1, 1, 2, 1.0]), order=np.argsort([1, 2, 1, 1, 2, 1], kind="stable"),
        population=np.array([1000.0, 500.0, 0.0]),
        counts={p: np.array([1.0, 1.0, 1.0]) for p in M.PURPOSES},
        plant_share=np.array([0.0, 0.0, 1.0]), other_share=np.array([0.5, 0.5, 0.0]),
        sv_jobs=1000.0, n_cells=3)


def test_rail_commuters_go_to_jobs_outside_the_plant():
    inp = toy_inputs()
    # main station in cell 0, second station in cell 1; the plant is cell 2
    inp.rail = M.Rail(station=np.array([0, 0, 1, 1]), o=np.array([0, 0, 1, 1]), d=np.array([1, 2, 0, 2]),
                      lengths=np.array([[1000, 0, 0, 0, 0], [2000, 0, 0, 0, 0]] * 2, np.float32),
                      d_km=np.array([1, 2, 1, 2.0]), n_stations=2, in_commuters=10000.0)
    params = load_params()
    p = M.mode_draw({k: M.lookup(params, v) for k, v in M.DRAWN.items()})
    p["plant_jobs"] = 400.0
    k = np.array([p[f"k_{c}"] for c in M.CLASSES])
    out = M.rail_trips(inp, p, k, d2=3.0)
    other = M.other_jobs(inp, p).sum()
    total = 10000 * p.rail_share * p.rail_bs_share * other / (other + 400)
    assert out.sum() == pytest.approx(total)
    assert out[0] == pytest.approx(total * p.rail_main_share) and out[2] == pytest.approx(total * (1 - p.rail_main_share))
    assert out[1] == 0 and out[3] == 0                              # nobody rides to the plant cell
    r = M.run_draw(inp, p, keep_od=True)
    assert r["rail_trips"] == pytest.approx(2 * total)
    od = M.directed_od(r["od"], 0.0)
    dep = od.groupby("o").trips.sum().reindex(range(3), fill_value=0)
    arr = od.groupby("d").trips.sum().reindex(range(3), fill_value=0)
    assert dep.to_numpy() == pytest.approx(arr.to_numpy())
    assert dep.to_numpy() == pytest.approx(r["departures"], rel=1e-5)


def test_parts_equal_one_full_run():
    params = load_params()
    draws = M.latin_hypercube({k: M.lookup(params, v) for k, v in M.DRAWN.items()}, 10, seed=1)
    full_res, full_dep = M.compute(toy_inputs(), draws)
    split = [M.part_slice(10, k, 3) for k in (1, 2, 3)]
    assert np.concatenate(split).tolist() == list(range(10))
    parts = [M.compute(toy_inputs(), draws.iloc[idx]) for idx in split]
    pd.testing.assert_frame_equal(pd.concat([r for r, _ in parts]), full_res)
    assert np.array_equal(np.concatenate([d for _, d in parts]), full_dep)
    with pytest.raises(ValueError):
        M.part_slice(10, 4, 3)


def test_combine_refuses_missing_or_stale_parts(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(M, "PARTS_DIR", tmp_path)
    monkeypatch.setattr(M, "fingerprint", lambda draws: "current")
    draws = pd.DataFrame({"a": [1.0, 2.0]})
    for part, fp in ((1, "current"), (2, "old")):
        (tmp_path / f"part_{part}_of_3.json").write_text(json.dumps({"part": part, "of": 3, "fingerprint": fp}))
    with pytest.raises(RuntimeError, match="missing parts"):
        M.load_parts(draws)
    (tmp_path / "part_3_of_3.json").write_text(json.dumps({"part": 3, "of": 3, "fingerprint": "current"}))
    with pytest.raises(RuntimeError, match="other parameters"):
        M.load_parts(draws)


def test_scenario_windows_take_the_k_draws_nearest_each_quantile():
    totals = pd.Series(np.arange(101, dtype=float))
    assert M.scenario_windows(totals, {"P10": 0.1, "P50": 0.5}, 1) == {"P10": [10], "P50": [50]}
    w = M.scenario_windows(totals, {"P10": 0.1, "P90": 0.9}, 5)
    assert w == {"P10": [8, 9, 10, 11, 12], "P90": [88, 89, 90, 91, 92]}
    # ties at equal distance go to the lower draw number; the result is sorted by draw number
    assert M.scenario_windows(pd.Series([0.0, 1.0, 3.0, 4.0], index=[7, 3, 5, 1]), {"P50": 0.5}, 2) == {"P50": [3, 5]}
    with pytest.raises(ValueError):
        M.scenario_windows(totals, {"P50": 0.5}, 102)


def test_mean_od_of_one_draw_is_its_od_and_of_two_draws_their_mean():
    inp = toy_inputs()
    inp.rail = M.Rail(station=np.array([0, 0, 1, 1]), o=np.array([0, 0, 1, 1]), d=np.array([1, 2, 0, 2]),
                      lengths=np.array([[1000, 0, 0, 0, 0], [2000, 0, 0, 0, 0]] * 2, np.float32),
                      d_km=np.array([1, 2, 1, 2.0]), n_stations=2, in_commuters=10000.0)
    params = load_params()
    draws = M.latin_hypercube({k: M.lookup(params, v) for k, v in M.DRAWN.items()}, 2, seed=1)
    ods = [M.run_draw(inp, draws.iloc[k], keep_od=True)["od"] for k in range(2)]
    pd.testing.assert_frame_equal(M.mean_od(inp, draws.iloc[[0]]), ods[0])
    both = M.mean_od(inp, draws)
    cols = ["outbound", "shift_out"]
    assert both[cols].to_numpy() == pytest.approx((ods[0][cols].to_numpy() + ods[1][cols].to_numpy()) / 2)
    assert (both[["o", "d"]].to_numpy() == ods[0][["o", "d"]].to_numpy()).all()
    with pytest.raises(ValueError):
        M.mean_od(inp, draws.iloc[[]])


def test_top_share():
    assert M.top_share(np.array([10, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]), 0.1) == 1.0
    assert M.top_share(np.ones(10), 0.1) == pytest.approx(0.1)


def test_hourly_profile_sums_to_one():
    prof = M.hourly_profile([1.0] * 12 + [3.0] * 12, 0.25)
    assert prof.sum() == pytest.approx(1.0) and prof[0] < prof[-1]


# ---------- OSM extract tag selection ----------

def test_poi_tags_union_and_any():
    from bikezones.data.osm_extract import poi_tags, select
    tags = poi_tags(CONFIG)
    assert tags["shop"] is True
    assert tags["amenity"] == ["cafe", "school"]
    spec = {k: (True if v is True else set(v)) for k, v in tags.items()}
    rows = pd.DataFrame({"shop": ["bakery", None, None, None], "amenity": [None, "cafe", "parking", None],
                         "leisure": [None] * 4}, dtype="string")
    assert select(rows, spec).tolist() == [True, True, False, False]


def test_gdal_other_tags_become_columns():
    from bikezones.data.osm_extract import ids, tag_frame
    raw = pd.DataFrame({
        "osm_id": [None, "7"], "osm_way_id": ["42", None], "shop": ["bakery", None],
        "other_tags": ['"building:levels"=>"3","name"=>"Bäckerei \\"Süß\\""', None]})
    t = tag_frame(raw, ["shop", "building:levels", "name"])
    assert t["shop"].tolist()[0] == "bakery" and t["building:levels"].tolist()[0] == "3"
    assert t["name"].tolist()[0] == 'Bäckerei "Süß"' and t["name"].isna().tolist()[1]
    i = ids(raw, "multipolygons")
    assert i.element.tolist() == ["way", "relation"] and i.osmid.tolist() == [42, 7]


# ---------- destinations ----------

CONFIG = {
    "purposes": {"education": {"amenity": ["school"]}, "retail": {"shop": "any"},
                 "leisure": {"leisure": ["swimming_pool", "park"], "amenity": ["cafe"]}},
    "shop_exclude": ["no", "vacant"], "private_access": ["private"],
    "buildings": {"residential": ["house"], "no_jobs": ["garage"], "ambiguous": ["yes"],
                  "default_levels": {"office": 4, "other": 2}, "max_levels": 30},
}


def test_classify_pois_order_and_filters():
    pois = pd.DataFrame({"amenity": ["school", "cafe", None, None, None],
                         "shop": [None, "bakery", "no", "supermarket", None],
                         "leisure": [None, None, None, None, "swimming_pool"],
                         "access": [None, None, None, None, "private"]})
    out = D.classify_pois(pois, CONFIG)
    assert out.iloc[0] == "education" and out.iloc[1] == "retail" and out.iloc[3] == "retail"
    assert pd.isna(out.iloc[2]) and pd.isna(out.iloc[4])


def test_floor_area_rules():
    crs = "EPSG:25832"
    b = gpd.GeoDataFrame({"building": ["office", "house", "garage", "yes", "yes"],
                          "building:levels": ["2", None, None, None, "3"]},
                         geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10),
                                   box(60, 0, 70, 10), box(100, 0, 110, 10)], crs=crs)
    residential = box(55, -5, 75, 15)   # the first "yes" building lies in residential land use
    fa = D.floor_area(b, CONFIG, residential)
    assert fa.floor_m2.tolist() == [200, 0, 0, 0, 300]

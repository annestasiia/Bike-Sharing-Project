"""Stage 8: helpers of the map export and the key numbers."""

import importlib.util

import pandas as pd
import pytest

from bikezones.utils import paths
from bikezones.viz import export_maplibre as M


def test_matched_counts_by_hand():
    # N = 2: P10 zones in cells a, x; P50 in b, y; P90 in a, z. a-b adjacent, x/y/z isolated.
    nb = {"a": {"b"}, "b": {"a"}, "x": set(), "y": set(), "z": set()}
    plans = pd.DataFrame({"scenario": ["P10", "P10", "P50", "P50", "P90", "P90"], "n_zones": 2,
                          "cand_id": ["c1", "c2", "c3", "c4", "c5", "c6"]})
    cell_of = {"c1": "a", "c2": "x", "c3": "b", "c4": "y", "c5": "a", "c6": "z"}
    c = M.matched_counts(plans, cell_of, nb)
    assert c[("P10", 2, "c1")] == 3       # matched in P50 (b) and P90 (a), plus itself
    assert c[("P10", 2, "c2")] == 1       # x has no partner
    assert c[("P50", 2, "c3")] == 3
    assert c[("P90", 2, "c6")] == 1


def test_ramp_is_hex():
    r = M.ramp("cividis", 5)
    assert len(r) == 5 and all(x.startswith("#") and len(x) == 7 for x in r)


def test_vendor_checksum():
    if not (M.OUT / "vendor" / M.MAPLIBRE / "maplibre-gl.js").exists():
        pytest.skip("MapLibre not vendored in this checkout")
    M.check_vendor()


def test_key_numbers_fmt():
    spec = importlib.util.spec_from_file_location("key_numbers", paths.ROOT / "scripts" / "key_numbers.py")
    kn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kn)
    assert kn.fmt({"value": 2587, "unit": "trips/day"}) == "2,587"
    assert kn.fmt({"value": 41.94, "unit": "%"}) == "41.9"
    assert kn.fmt({"value": 0.046, "unit": ""}) == "0.046"
    assert kn.fmt({"value": 0.51, "unit": "ratio"}) == "0.51"
    assert kn.fmt({"value": "P50", "unit": ""}) == "P50"


# ---------------------------------------------------------------- stage 8 step 5a: map pages

META_FAKE = {"scenarios": ["P10", "P50", "P90"], "demand_max": 1.0, "width_max": 1.0, "balance_max": 1.0,
             "pairs_per_scenario": 5, "n_values": [5, 10], "recommended": {"5": "P50", "10": "P10"}, "hero_n": 10,
             "bounds": [[10.7, 52.4], [10.8, 52.5]], "parking_max": 10.0, "cycling_max": 100.0}


def test_page_texts_fill_and_unknown_key():
    spec = {"site": {"brand": "B", "credit": "c"}, "maps": {"index": {"title": "t", "lead": "l"},
            "pages": [{"id": "demand", "file": "demand.html", "status": "model", "title": "x",
                       "shows": "s", "lead": "{{ a.b }} trips"}]}}
    out = M.page_texts(spec, {"a.b": {"value": 2587, "unit": "trips/day"}})
    assert out["pages"][0]["lead"] == "2,587 trips"
    with pytest.raises(KeyError):
        M.page_texts(spec, {})


def test_write_pages(tmp_path):
    import re

    from bikezones.viz import map_pages as P
    texts = M.page_texts()
    files = M.write_pages(META_FAKE, texts, out=tmp_path)
    assert files[0] == "index.html" and len(files) == len(texts["pages"]) + 1
    assert {pg["id"] for pg in texts["pages"]} <= set(P.PAGES)
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    for pg in texts["pages"]:
        assert pg["status"] in P.STATUS_LABEL
        assert f'href="{pg["file"]}"' in index
        html = (tmp_path / pg["file"]).read_text(encoding="utf-8")
        assert not re.search(r"__[A-Z_]+__", html), pg["file"]            # every token filled
        assert "{{" not in html                                           # every number filled
        for data in re.findall(r'data: "data/([a-z_]+\.geojson)"', html):  # data files the page loads
            assert data in {"cells.geojson", "supply.geojson", "pairs.geojson", "zones.geojson",
                            "points.geojson", "outline.geojson", "city.geojson"}
        assert 'href="../slides/"' in html and f"vendor/{M.MAPLIBRE}/maplibre-gl.js" in html


def test_built_map_data_present():
    meta = M.OUT / "data" / "meta.json"
    if not meta.exists():
        pytest.skip("maps not built in this checkout (make maps)")
    import json
    m = json.loads(meta.read_text(encoding="utf-8"))
    assert set(META_FAKE) <= set(m)
    for name in ("cells", "supply", "pairs", "zones", "points", "outline", "city"):
        assert (M.OUT / "data" / f"{name}.geojson").exists()


def test_guide_balance_by_hand():
    # two cells, 25 hours: one gains 1 bike per hour until noon then returns them, the other mirrors it
    up = [min(h, 24 - h) for h in range(25)]
    opt = pd.DataFrame({f"s_{s}": [up, [-v for v in up]] for s in M.SC})
    g = M.guide_balance(opt)["P50"]
    assert g["gain"][12] == 12 and g["gain"][0] == 0 and g["gain"][24] == 0
    assert g["max"][12] == 12 and g["min"][12] == -12 and g["peak"] == 12

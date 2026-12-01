"""Open city data loader and licence guard; offline, a fake fetcher stands in for the WFS."""

import json
import sys
from pathlib import Path

import pytest

from bikezones.data.city_open import CityDataError, features_sha256, fetch_all, fetch_layer
from bikezones.data.layers import UnverifiedLicenceError, read_layer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import inventory_legacy

FEATURES = [{"type": "Feature", "properties": {"id": 1, "name": "Stadtmitte"},
             "geometry": {"type": "Point", "coordinates": [620000.0, 5810000.0]}}]


def response(stamp: str, features=FEATURES) -> bytes:
    return json.dumps({"type": "FeatureCollection", "timeStamp": stamp, "features": features}).encode()


def entry(sha=None):
    return {"city": {"wfs_url": "https://wfs/x", "file": "data/raw/city/x.geojson", "features_sha256": sha}}


def test_hash_ignores_request_timestamp():
    a, b = json.loads(response("2026-01-01")), json.loads(response("2026-10-21"))
    assert features_sha256(a) == features_sha256(b)


def test_fetch_writes_file_without_timestamp(tmp_path):
    row = fetch_layer("x", entry(), tmp_path, fetch=lambda url: response("t"))
    data = json.loads((tmp_path / "data/raw/city/x.geojson").read_text(encoding="utf-8"))
    assert "timeStamp" not in data and data["features"] == FEATURES
    assert row["features"] == 1


def test_changed_data_stops_unless_accepted(tmp_path):
    other = [dict(FEATURES[0], properties={"id": 1, "name": "renamed"})]
    with pytest.raises(CityDataError, match="changed"):
        fetch_layer("x", entry(features_sha256({"features": FEATURES})), tmp_path,
                    fetch=lambda url: response("t", other))
    row = fetch_layer("x", entry(features_sha256({"features": FEATURES})), tmp_path,
                      fetch=lambda url: response("t", other), accept_update=True)
    assert row["changed"]


def test_target_outside_raw_is_refused(tmp_path):
    bad = {"city": {"wfs_url": "u", "file": "../escape.geojson"}}
    with pytest.raises(CityDataError):
        fetch_layer("x", bad, tmp_path, fetch=lambda url: response("t"))


def test_manifest_written(tmp_path):
    fetch_all({"x": entry()}, tmp_path, fetch=lambda url: response("t"))
    manifest = json.loads((tmp_path / "data/raw/city/manifest.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in manifest["layers"]] == ["x"]


def test_read_layer_refuses_unverified_licence():
    catalog = {"x": {"name": "x", "licence_verified": False, "city": {"file": "nowhere.geojson"}}}
    with pytest.raises(UnverifiedLicenceError):
        read_layer("x", catalog=catalog)


def test_inventory_fills_catalog_lines(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text('name: x\ncoverage: ""   # todo\ncrs: ""\nfeatures: null\nfields: []\nnotes: "keep"\n',
                 encoding="utf-8")
    row = {"bbox": "52.3,10.6,52.5,10.9", "share_in_city": 0.5, "extent_share": None,
           "crs": "EPSG:4326 (GeoJSON default, no crs member)", "features": 3, "fields": ["a", "b"]}
    inventory_legacy.fill_catalog_lines(p, row)
    text = p.read_text(encoding="utf-8")
    assert 'crs: "EPSG:4326"' in text and "features: 3" in text and 'fields: ["a", "b"]' in text
    assert 'notes: "keep"' in text


def test_osm_id_share():
    feats = [{"properties": {"_id": 1}}, {"properties": {"id": "way/5"}}, {"properties": {"id": 7}}, {}]
    assert inventory_legacy.osm_id_share(feats) == 0.5

"""Loader tests run offline: a fake fetcher stands in for raw.githubusercontent.com."""

import hashlib
import json

import pytest

from bikezones.data.legacy import LegacyCopyError, copy_all, copy_layer, git_blob_sha, target_path

PIN = {"repo": "owner/repo", "commit": "abc123", "raw_url": "https://raw/{repo}/{commit}/{path}"}
CONTENT = b'{"type": "FeatureCollection", "features": []}'


def entry(path="public/layer.geojson", sha=None, commit="abc123"):
    return {"legacy": {"repo": "owner/repo", "commit": commit, "path": path,
                       "git_blob_sha": sha or git_blob_sha(CONTENT), "size_bytes": len(CONTENT)}}


class FakeFetch:
    def __init__(self, data=CONTENT):
        self.data, self.urls = data, []

    def __call__(self, url):
        self.urls.append(url)
        return self.data


def test_git_blob_sha_matches_git():
    # `git hash-object` of an empty file and of "hello\n"
    assert git_blob_sha(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert git_blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert git_blob_sha(b"x") != hashlib.sha1(b"x").hexdigest()


def test_copy_fetches_pinned_url_and_writes_file(tmp_path):
    fetch = FakeFetch()
    row = copy_layer("layer", entry(), PIN, tmp_path, fetch=fetch)
    assert fetch.urls == ["https://raw/owner/repo/abc123/public/layer.geojson"]
    assert (tmp_path / "public/layer.geojson").read_bytes() == CONTENT
    assert row["action"] == "copied"


def test_valid_existing_file_is_kept_without_fetching(tmp_path):
    copy_layer("layer", entry(), PIN, tmp_path, fetch=FakeFetch())
    fetch = FakeFetch()
    assert copy_layer("layer", entry(), PIN, tmp_path, fetch=fetch)["action"] == "kept"
    assert fetch.urls == []


def test_hash_mismatch_raises_and_writes_nothing(tmp_path):
    with pytest.raises(LegacyCopyError, match="hash mismatch"):
        copy_layer("layer", entry(), PIN, tmp_path, fetch=FakeFetch(b"tampered"))
    assert not (tmp_path / "public/layer.geojson").exists()


def test_commit_differing_from_pin_raises(tmp_path):
    with pytest.raises(LegacyCopyError, match="pins"):
        copy_layer("layer", entry(commit="other"), PIN, tmp_path, fetch=FakeFetch())


def test_path_cannot_escape_target_dir(tmp_path):
    with pytest.raises(LegacyCopyError):
        target_path(tmp_path, "../outside.geojson")


def test_manifest_lists_all_layers(tmp_path):
    copy_all({"a": entry("a.geojson"), "b": entry("sub/b.geojson")}, PIN, tmp_path, fetch=FakeFetch())
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["commit"] == "abc123"
    assert [r["name"] for r in manifest["layers"]] == ["a", "b"]


def test_partial_run_keeps_other_layers_in_manifest(tmp_path):
    copy_all({"a": entry("a.geojson"), "b": entry("b.geojson")}, PIN, tmp_path, fetch=FakeFetch())
    copy_all({"b": entry("b.geojson")}, PIN, tmp_path, fetch=FakeFetch())
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in manifest["layers"]] == ["a", "b"]


def test_manifest_of_another_commit_is_replaced(tmp_path):
    copy_all({"a": entry("a.geojson")}, PIN, tmp_path, fetch=FakeFetch())
    pin2, e = dict(PIN, commit="def456"), entry("b.geojson", commit="def456")
    copy_all({"b": e}, pin2, tmp_path, fetch=FakeFetch())
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in manifest["layers"]] == ["b"]

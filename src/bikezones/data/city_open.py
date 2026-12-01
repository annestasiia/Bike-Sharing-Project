"""Download open city geodata (Stadt Wolfsburg GeoServer, dl-de/by-2.0) into data/raw/city/.

Which layers to fetch comes from the catalog: every data/catalog/*.yaml entry with a `city:` block
(wfs_url, file, features_sha256). The WFS adds a request `timeStamp` to every response, so the file
bytes change on each call; the version is pinned by `features_sha256`, a SHA-256 of the features
alone (canonical JSON). A different hash means the city changed the data: the run stops and the
catalog must be updated on purpose (`--accept-update` prints the new hash).

Run:  python -m bikezones.data.city_open
      python -m bikezones.data.city_open --accept-update
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bikezones.data.legacy import http_fetch
from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog

Fetcher = Callable[[str], bytes]


class CityDataError(RuntimeError):
    pass


def city_entries(catalog: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    catalog = load_catalog() if catalog is None else catalog
    return {name: entry for name, entry in catalog.items() if entry.get("city")}


def features_sha256(collection: dict[str, Any]) -> str:
    canonical = json.dumps(collection["features"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def fetch_layer(
    name: str, entry: dict[str, Any], root: Path, fetch: Fetcher = http_fetch, accept_update: bool = False,
) -> dict[str, Any]:
    city = entry["city"]
    collection = json.loads(fetch(city["wfs_url"]))
    if collection.get("type") != "FeatureCollection":
        raise CityDataError(f"{name}: response is not a GeoJSON FeatureCollection")
    actual = features_sha256(collection)
    expected = city.get("features_sha256")
    if expected and actual != expected and not accept_update:
        raise CityDataError(
            f"{name}: features changed on the server (expected {expected[:12]}, got {actual[:12]}). "
            "Inspect the change, then rerun with --accept-update and update the catalog entry."
        )
    target = (root / city["file"]).resolve()
    if not target.is_relative_to((root / "data/raw").resolve()):
        raise CityDataError(f"{name}: target outside data/raw: {city['file']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    collection.pop("timeStamp", None)
    target.write_text(json.dumps(collection, ensure_ascii=False), encoding="utf-8")
    return {
        "name": name,
        "file": city["file"],
        "features": len(collection["features"]),
        "features_sha256": actual,
        "changed": bool(expected) and actual != expected,
    }


def fetch_all(
    entries: dict[str, dict[str, Any]], root: Path, fetch: Fetcher = http_fetch, accept_update: bool = False,
) -> list[dict[str, Any]]:
    rows = [fetch_layer(n, e, root, fetch=fetch, accept_update=accept_update) for n, e in entries.items()]
    manifest = {"written_at": datetime.now(UTC).isoformat(timespec="seconds"), "layers": rows}
    manifest_path = root / "data/raw/city/manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--accept-update", action="store_true", help="write data whose hash differs from the catalog")
    args = parser.parse_args(argv)
    try:
        rows = fetch_all(city_entries(), paths.ROOT, accept_update=args.accept_update)
    except CityDataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for r in rows:
        flag = "  CHANGED: update features_sha256 in the catalog" if r["changed"] else ""
        print(f"  {r['name']:24s} {r['features']:>6d} features  sha256 {r['features_sha256'][:12]}  {r['file']}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

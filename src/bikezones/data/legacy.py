"""Copy layers from the legacy repository at a pinned commit into data/raw/legacy/.

Which files to copy comes from the catalog: every data/catalog/*.yaml entry with a `legacy:` block
(repo, commit, path, git_blob_sha, size_bytes). The pinned commit is in config/legacy.yaml.

Each file is fetched from raw.githubusercontent.com at the commit SHA, so the URL is immutable.
Its git blob hash is recomputed and must equal `git_blob_sha` in the catalog (the hash GitHub
reports for that file at that commit). A mismatch stops the run and nothing is written for that layer.

Run:  python -m bikezones.data.legacy            (all layers; files already present and valid are kept)
      python -m bikezones.data.legacy --force    (re-download everything)
      python -m bikezones.data.legacy --only legacy_bike_parking
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bikezones.utils import paths
from bikezones.utils.catalog import legacy_entries, load_catalog
from bikezones.utils.params import load_yaml

Fetcher = Callable[[str], bytes]


class LegacyCopyError(RuntimeError):
    pass


def load_pin(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or paths.CONFIG / "legacy.yaml")


def git_blob_sha(data: bytes) -> str:
    """SHA-1 of the git blob object, as listed by `git ls-tree` and the GitHub trees API."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def http_fetch(url: str, timeout: float = 120) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def target_path(target_dir: Path, legacy_path: str) -> Path:
    """Keep the legacy repo's relative path under target_dir; refuse paths that escape it."""
    target = (target_dir / legacy_path).resolve()
    if not target.is_relative_to(target_dir.resolve()):
        raise LegacyCopyError(f"path escapes target directory: {legacy_path}")
    return target


def copy_layer(
    name: str, entry: dict[str, Any], pin: dict[str, Any], target_dir: Path,
    fetch: Fetcher = http_fetch, force: bool = False,
) -> dict[str, Any]:
    legacy = entry["legacy"]
    if legacy["repo"] != pin["repo"] or legacy["commit"] != pin["commit"]:
        raise LegacyCopyError(
            f"{name}: catalog pins {legacy['repo']}@{legacy['commit']}, "
            f"config/legacy.yaml pins {pin['repo']}@{pin['commit']}"
        )
    target = target_path(target_dir, legacy["path"])
    expected = legacy["git_blob_sha"]

    if not force and target.exists() and git_blob_sha(target.read_bytes()) == expected:
        action = "kept"
    else:
        url = pin["raw_url"].format(repo=pin["repo"], commit=pin["commit"], path=legacy["path"])
        data = fetch(url)
        actual = git_blob_sha(data)
        if actual != expected:
            raise LegacyCopyError(f"{name}: hash mismatch for {url}: expected {expected}, got {actual}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        action = "copied"

    return {
        "name": name,
        "path": target.relative_to(target_dir.resolve()).as_posix(),
        "legacy_path": legacy["path"],
        "git_blob_sha": expected,
        "size_bytes": target.stat().st_size,
        "action": action,
    }


def copy_all(
    entries: dict[str, dict[str, Any]], pin: dict[str, Any], target_dir: Path,
    fetch: Fetcher = http_fetch, force: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for name, entry in entries.items():
        row = copy_layer(name, entry, pin, target_dir, fetch=fetch, force=force)
        print(f"  {row['action']:7s} {name:32s} {row['size_bytes']:>10,d} B  {row['path']}")
        rows.append(row)

    # Merge with an existing manifest of the same commit, so a partial run (--only) keeps the other layers.
    manifest_path = target_dir / "manifest.json"
    layers = {}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("repo") == pin["repo"] and old.get("commit") == pin["commit"]:
            layers = {r["name"]: r for r in old.get("layers", [])}
    layers.update({r["name"]: r for r in rows})
    manifest = {
        "repo": pin["repo"],
        "commit": pin["commit"],
        "tag": pin.get("tag"),
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "layers": [layers[k] for k in sorted(layers)],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-download files that are already present")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="catalog names to copy")
    args = parser.parse_args(argv)

    pin = load_pin()
    entries = legacy_entries(load_catalog())
    if args.only:
        unknown = sorted(set(args.only) - set(entries))
        if unknown:
            parser.error(f"not legacy catalog entries: {', '.join(unknown)}")
        entries = {k: v for k, v in entries.items() if k in args.only}

    target_dir = paths.ROOT / pin["target_dir"]
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Legacy snapshot {pin['repo']}@{pin['commit'][:7]} -> {target_dir}")
    try:
        rows = copy_all(entries, pin, target_dir, force=args.force)
    except LegacyCopyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"{len(rows)} layers ready; manifest: {target_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Read and check data catalog entries in data/catalog/<name>.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bikezones.utils import paths
from bikezones.utils.params import load_yaml

REQUIRED_FIELDS = (
    "name", "title", "publisher", "source_url", "download", "accessed",
    "licence", "licence_url", "licence_verified", "attribution", "status", "commit_to_git",
)
STATUSES = ("observed", "proxy", "synthetic")
LEGACY_FIELDS = ("repo", "commit", "path", "git_blob_sha", "size_bytes")


def load_catalog(directory: Path | None = None) -> dict[str, dict[str, Any]]:
    """All entries keyed by file stem; files starting with '_' (templates) are skipped."""
    directory = directory or paths.CATALOG
    return {p.stem: load_yaml(p) for p in sorted(directory.glob("*.yaml")) if not p.name.startswith("_")}


def legacy_entries(catalog: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    catalog = load_catalog() if catalog is None else catalog
    return {name: entry for name, entry in catalog.items() if entry.get("legacy")}


def entry_problems(stem: str, entry: dict[str, Any]) -> list[str]:
    problems = [f"{stem}: missing field '{k}'" for k in REQUIRED_FIELDS if k not in entry]
    if entry.get("name") != stem:
        problems.append(f"{stem}: name '{entry.get('name')}' differs from file name")
    if entry.get("status") not in STATUSES:
        problems.append(f"{stem}: status '{entry.get('status')}' not in {STATUSES}")
    if not isinstance(entry.get("licence_verified"), bool):
        problems.append(f"{stem}: licence_verified must be true/false")
    if entry.get("licence_verified") and not str(entry.get("licence") or "").strip():
        problems.append(f"{stem}: licence_verified is true but licence is empty")
    if "legacy" in entry:
        legacy = entry["legacy"] or {}
        problems += [f"{stem}: legacy block missing '{k}'" for k in LEGACY_FIELDS if not legacy.get(k)]
    return problems


def usable_in_results(entry: dict[str, Any]) -> bool:
    """A dataset with an unverified licence must not be used in results."""
    return bool(entry.get("licence_verified"))

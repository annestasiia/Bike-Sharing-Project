"""Load config/params.yaml and check that every uncertain parameter is a {low, mode, high, source} triple."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from bikezones.utils import paths

TRIPLE_KEYS = ("low", "mode", "high", "source")


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_params(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or paths.CONFIG / "params.yaml")


def load_study_area(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or paths.CONFIG / "study_area.yaml")


def is_triple(node: Any) -> bool:
    """A parameter triple is any mapping that has at least one of low / mode / high."""
    return isinstance(node, dict) and any(k in node for k in ("low", "mode", "high"))


def iter_triples(node: Any, prefix: str = "") -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield (dotted.name, triple) for every parameter triple in the tree."""
    if is_triple(node):
        yield prefix, node
        return
    if isinstance(node, dict):
        for key, value in node.items():
            yield from iter_triples(value, f"{prefix}.{key}" if prefix else str(key))


def triple_problems(name: str, triple: dict[str, Any]) -> list[str]:
    """Structural problems of one triple. Unfilled values (null, source TODO) are allowed until stage 3."""
    problems = [f"{name}: missing '{k}'" for k in TRIPLE_KEYS if k not in triple]
    if not str(triple.get("source") or "").strip():
        problems.append(f"{name}: empty source")
    values = [triple.get(k) for k in ("low", "mode", "high")]
    if all(isinstance(v, (int, float)) for v in values) and not values[0] <= values[1] <= values[2]:
        problems.append(f"{name}: expected low <= mode <= high, got {values}")
    return problems


def unfilled(params: dict[str, Any]) -> list[str]:
    """Names of triples that still have a null value or a TODO source."""
    return [
        name
        for name, t in iter_triples(params)
        if any(t.get(k) is None for k in ("low", "mode", "high")) or "TODO" in str(t.get("source"))
    ]

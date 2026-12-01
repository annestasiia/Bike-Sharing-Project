"""Walk / bike access and Level of Traffic Stress per edge, from OSM tags and the city cycling layer.

All rules and defaults live in config/lts_rules.yaml. Functions work row-wise on a DataFrame of edge
tags (as produced by osmnx); simplified osmnx edges may carry lists of values, which are reduced first.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from bikezones.utils import paths
from bikezones.utils.params import load_yaml

TAGS = ("highway", "maxspeed", "lanes", "access", "foot", "bicycle", "cycleway", "cycleway:left",
        "cycleway:right", "cycleway:both", "oneway:bicycle", "bicycle_road", "cyclestreet", "surface")


def load_rules() -> dict[str, Any]:
    return load_yaml(paths.CONFIG / "lts_rules.yaml")


def missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value)) or str(value) == ""


def first(value: Any) -> str | None:
    """One tag value: lists (merged osmnx edges) give their first non-empty item."""
    if isinstance(value, (list, tuple)):
        value = next((v for v in value if not missing(v)), None)
    return None if missing(value) else str(value)


def numbers(value: Any) -> list[float]:
    values = value if isinstance(value, (list, tuple)) else [value]
    out = []
    for v in values:
        out += [] if missing(v) else [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(v))]
    return out


def speed_kmh(maxspeed: Any, highway: str | None, rules: dict[str, Any]) -> tuple[float, bool]:
    """Speed limit and whether it came from a default. Lists take the highest value."""
    words = rules["maxspeed_words"]
    raw = maxspeed if isinstance(maxspeed, (list, tuple)) else [maxspeed]
    found = []
    for v in raw:
        if missing(v):
            continue
        s = str(v).strip()
        if s in words:
            found.append(float(words[s]))
        elif "mph" in s:
            found += [x * 1.609 for x in numbers(s)]
        else:
            found += numbers(s)
    if found:
        return max(found), False
    defaults = rules["default_maxspeed_kmh"]
    return float(defaults.get(highway, defaults["other"])), True


def lanes_total(lanes: Any, highway: str | None, rules: dict[str, Any]) -> tuple[float, bool]:
    found = numbers(lanes)
    if found:
        return max(found), False
    defaults = rules["default_lanes"]
    return float(defaults.get(highway, defaults["other"])), True


def walk_allowed(tags: dict[str, Any], rules: dict[str, Any]) -> bool:
    w, permit = rules["walk"], rules["permit_values"]
    hw, foot, access = first(tags.get("highway")), first(tags.get("foot")), first(tags.get("access"))
    if hw in w["exclude_highways"] and foot not in permit:
        return False
    if foot in w["exclude_foot"]:
        return False
    if access in w["exclude_access"] and foot not in permit:
        return False
    return not (hw == "cycleway" and w["cycleway_needs_foot"] and foot not in permit)


def bike_allowed(tags: dict[str, Any], rules: dict[str, Any]) -> bool:
    b, permit = rules["bike"], rules["permit_values"]
    hw, bicycle, access = first(tags.get("highway")), first(tags.get("bicycle")), first(tags.get("access"))
    if hw in b["exclude_highways"]:
        return False
    if hw in ("trunk", "trunk_link") and b["trunk_needs_bicycle"] and bicycle not in permit:
        return False
    if bicycle in b["exclude_bicycle"]:
        return False
    if access in b["exclude_access"] and bicycle not in permit:
        return False
    return not (hw in ("footway", "pedestrian") and b["footway_needs_bicycle"] and bicycle not in permit)


def bike_contraflow(tags: dict[str, Any], rules: dict[str, Any]) -> bool:
    """Bikes may ride against a one-way street."""
    b = rules["bike"]
    if first(tags.get("oneway:bicycle")) in b["contraflow_oneway_bicycle"]:
        return True
    sides = [first(tags.get(k)) for k in ("cycleway", "cycleway:left", "cycleway:right", "cycleway:both")]
    return any(s in b["contraflow_cycleway"] for s in sides)


def rough(tags: dict[str, Any], rules: dict[str, Any], city_class: str | None = None) -> bool:
    """Off-road edge on a rough surface (gravel, dirt, grass, ...), or untagged track/path."""
    s = rules["surface"]
    hw, surface = first(tags.get("highway")), first(tags.get("surface"))
    if hw not in rules["off_road_highways"] or city_class in ("separated", "shared_path"):
        return False
    if surface is not None:
        return surface not in s["smooth"]
    return hw in s["rough_if_untagged"] and first(tags.get("bicycle")) != "designated"


def _rule_lts(rule_rows: list[dict[str, Any]], speed: float, lanes: float, highway: str | None) -> int:
    for r in rule_rows:
        hws = r.get("highways", "any")
        if speed <= r["max_speed"] and lanes <= r["max_lanes"] and (hws == "any" or highway in hws):
            return int(r["lts"])
    return 4


def lts(tags: dict[str, Any], rules: dict[str, Any], city_class: str | None = None) -> tuple[int, bool]:
    """LTS 1..4 of a bike edge and whether a default speed or lane count was used."""
    hw = first(tags.get("highway"))
    speed, sp_default = speed_kmh(tags.get("maxspeed"), hw, rules)
    n_lanes, ln_default = lanes_total(tags.get("lanes"), hw, rules)
    defaulted = sp_default or ln_default

    if city_class is not None:
        rule = rules["city_class_lts"].get(city_class, "road_rule")
        if isinstance(rule, int):
            return rule, False
        if rule == "lane_rule":
            return _rule_lts(rules["lane_rule"], speed, n_lanes, hw), defaulted
    if hw in rules["off_road_highways"]:
        return 1, False
    if any(first(tags.get(k)) == v for k, v in rules["cycle_street_tags"].items()):
        return 1, False
    sides = {first(tags.get(k)) for k in ("cycleway", "cycleway:left", "cycleway:right", "cycleway:both")}
    if sides & set(rules["separated_cycleway_values"]):
        return 1, False
    if sides & set(rules["painted_cycleway_values"]):
        return _rule_lts(rules["lane_rule"], speed, n_lanes, hw), defaulted
    return _rule_lts(rules["road_rule"], speed, n_lanes, hw), defaulted


def classify(edges: pd.DataFrame, rules: dict[str, Any], city_class: pd.Series | None = None) -> pd.DataFrame:
    """walk, bike, contraflow, lts, lts_default, rough for every edge (row-wise over the tag columns)."""
    cols = [c for c in TAGS if c in edges.columns]
    records = edges[cols].to_dict("records")
    cc = city_class.reindex(edges.index).tolist() if city_class is not None else [None] * len(edges)
    out = []
    for tags, c in zip(records, cc):
        c = None if missing(c) else c
        level, defaulted = lts(tags, rules, c)
        out.append((walk_allowed(tags, rules), bike_allowed(tags, rules), bike_contraflow(tags, rules),
                    level, defaulted, rough(tags, rules, c)))
    return pd.DataFrame(out, index=edges.index,
                        columns=["walk", "bike", "contraflow", "lts", "lts_default", "rough"])

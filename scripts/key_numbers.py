"""Key numbers for README, slides and the site, generated from the stored result tables.

Every entry: {"value": number or text, "unit": ..., "label": short English label, "source": table and key}.
Templates refer to an entry by its key, e.g. {{ demand.trips_P50 }}; `fmt(key)` gives the rounded text.
First version in stage 8; stage 9 extends it.

Run:  python scripts/key_numbers.py      (= first line of make report)
"""

from __future__ import annotations

import json
import sys
from typing import Any

import pandas as pd

from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog
from bikezones.utils.params import load_params

SC = ("P10", "P50", "P90")


def _load(name: str) -> Any:
    return json.loads((paths.TABLES / name).read_text(encoding="utf-8"))


def build() -> dict[str, dict[str, Any]]:
    params = load_params()
    hero = int(params["viz"]["hero_n"])
    dem, siting, scen = _load("demand_summary.json"), _load("siting_summary.json"), _load("scenarios_summary.json")
    comp, h6, fleet = _load("comparisons_summary.json"), _load("h6_summary.json"), _load("fleet_summary.json")
    cap, sens = _load("capacity_summary.json"), _load("sensitivity_summary.json")
    k: dict[str, dict[str, Any]] = {}

    def put(key, value, unit, label, source):
        k[key] = {"value": value, "unit": unit, "label": label, "source": source}

    cand = _load("candidates_summary.json")
    catalog = load_catalog()
    put("data.datasets_used", sum(1 for e in catalog.values() if e.get("licence_verified")), "datasets",
        "catalog entries with a verified open licence", "data/catalog/*.yaml licence_verified")
    put("data.datasets_observed", sum(1 for e in catalog.values() if e.get("licence_verified")
                                      and e.get("status") == "observed"), "datasets",
        "of them observed (not proxy or synthetic)", "data/catalog/*.yaml status")
    put("cand.n", cand["candidates_main"], "sites", "candidate zone sites", "candidates_summary.json candidates_main")
    put("cand.opt_cells", cand["opt_cells"], "cells", "H3 cells in the optimisation area",
        "candidates_summary.json opt_cells")
    put("viz.hero_n", hero, "zones", "number of zones in single-N figures", "config/params.yaml viz.hero_n")
    audit = _load("audit_summary.json")
    put("audit.gap_cells", audit["gap_cells"]["gap"], "cells",
        "cells in a destinations hot spot but not in a bike parking hot spot", "audit_summary.json gap_cells.gap")
    put("audit.matched_cells", audit["gap_cells"]["matched"], "cells",
        "cells in both a destinations and a bike parking hot spot", "audit_summary.json gap_cells.matched")
    for s in SC:
        put(f"demand.trips_{s}", round(dem["scenarios"][s]["total_trips"]), "trips/day",
            f"bike-share trips per day, scenario {s}", f"demand_summary.json scenarios.{s}.total_trips")
        put(f"demand.h1_{s}", round(100 * dem["h1_top_share"][s], 1), "%",
            f"share of departures in the busiest 10% of cells, {s}", f"demand_summary.json h1_top_share.{s}")
        curve = {r["n_zones"]: r for r in siting[s]["curve"]}
        for n in (hero, max(curve)):
            put(f"siting.dnet_{s}_N{n}", round(curve[n]["D_net"], 1), "trips/day",
                f"served trips per day, best plan with {n} zones, {s}", f"siting_summary.json {s}.curve[N={n}].D_net")
            put(f"siting.share_{s}_N{n}", round(100 * curve[n]["share_net_of_all"], 1), "%",
                f"served share of all trips, {n} zones, {s}", f"siting_summary.json {s}.curve[N={n}].share_net_of_all")
    put("siting.n_max", max(r["n_zones"] for r in siting["P50"]["curve"]), "zones", "largest N on the curve",
        "siting_summary.json P50.curve")
    per_n = {r["n_zones"]: r for r in scen["per_n"]}
    put("scen.core_zones_hero", per_n[hero]["core_zones"], "zones", f"robust core of the recommended plan, N = {hero}",
        "scenarios_summary.json per_n.core_zones")
    put("scen.core_share_hero", round(100 * per_n[hero]["core_share"]), "%", f"robust core share, N = {hero}",
        "scenarios_summary.json per_n.core_share")
    sizes = params["capacity"]["size_classes_spaces"]
    for cls, spaces in sizes.items():
        put(f"size.spaces_{cls}", int(spaces), "spaces", f"parking spaces of size class {cls}",
            "config/params.yaml capacity.size_classes_spaces")
    put("size.eps_mode", round(100 * float(params["capacity"]["overflow_probability_eps"]["mode"])), "%",
        "allowed probability that a zone is full at its busiest hour (mode)",
        "config/params.yaml capacity.overflow_probability_eps.mode")
    rec_s = per_n[hero]["recommended"]
    rec_row = {r["n_zones"]: r for r in siting[rec_s]["curve"]}[hero]
    for cls in sizes:
        put(f"size.{cls}_hero", int(rec_row["by_size"].get(cls, 0)), "zones",
            f"zones of class {cls} in the recommended plan, N = {hero}",
            f"siting_summary.json {rec_s}.curve[N={hero}].by_size.{cls}")
    put("size.spaces_hero", int(rec_row["spaces"]), "spaces", f"parking spaces of the recommended plan, N = {hero}",
        f"siting_summary.json {rec_s}.curve[N={hero}].spaces")
    put("size.area_hero", round(rec_row["area_m2"]["mode"]), "m2", f"area of the recommended plan, N = {hero}, mode",
        f"siting_summary.json {rec_s}.curve[N={hero}].area_m2.mode")
    put("size.area_hero_low", round(rec_row["area_m2"]["low"]), "m2", "same, low area per space",
        f"siting_summary.json {rec_s}.curve[N={hero}].area_m2.low")
    put("size.area_hero_high", round(rec_row["area_m2"]["high"]), "m2", "same, high area per space",
        f"siting_summary.json {rec_s}.curve[N={hero}].area_m2.high")
    put("scen.core_share_min", round(100 * min(r["core_share"] for r in scen["per_n"])), "%",
        "smallest robust core share over all N", "scenarios_summary.json per_n.core_share")
    put("scen.max_regret_rel_max", round(100 * max(r["max_regret_rel"] for r in scen["per_n"]), 1), "%",
        "largest maximum regret of the recommended plan over all N", "scenarios_summary.json per_n.max_regret_rel")
    over = [r["point"]["overstatement"] for s in SC for r in comp[s]["per_n"]]
    ovl = [r["point"]["overlap_with_pair_milp"] for s in SC for r in comp[s]["per_n"]]
    put("h2.overstatement_min", round(100 * min(over)), "%", "point model overstatement, smallest",
        "comparisons_summary.json per_n.point.overstatement")
    put("h2.overstatement_max", round(100 * max(over)), "%", "point model overstatement, largest",
        "comparisons_summary.json per_n.point.overstatement")
    put("h2.overlap_min", round(100 * min(ovl)), "%", "zones shared by point and pair plan, smallest",
        "comparisons_summary.json per_n.point.overlap_with_pair_milp")
    greedy_gap = [r["greedy"]["D_net_gap_to_final_rel"] for s in SC for r in comp[s]["per_n"] if r["n_zones"] >= 10]
    put("compare.greedy_gap_max", round(100 * max(greedy_gap), 1), "%", "greedy below the final plan, N >= 10, largest",
        "comparisons_summary.json per_n.greedy.D_net_gap_to_final_rel")
    ov6 = [r["overlap"] for s in SC for r in h6[s]["per_n"]]
    put("h6.overlap_min", round(100 * min(ov6), 1), "%", "plans with and without the LTS filter, smallest overlap",
        "h6_summary.json per_n.overlap")
    fr = {r["n_zones"]: r for r in fleet["per_n_recommended"]}[hero]
    put("fleet.hero_mode", round(fr["P50_demand"]["fleet"]["mode"]), "bikes", f"fleet, N = {hero}, P50, TBD mode",
        "fleet_summary.json per_n_recommended.P50_demand.fleet.mode")
    put("fleet.hero_low", round(fr["fleet_interval"]["low"]), "bikes", f"fleet interval low, N = {hero}",
        "fleet_summary.json per_n_recommended.fleet_interval.low")
    put("fleet.hero_high", round(fr["fleet_interval"]["high"]), "bikes", f"fleet interval high, N = {hero}",
        "fleet_summary.json per_n_recommended.fleet_interval.high")
    put("fleet.hero_night_stock", round(fr["P50_demand"]["night_stock"]), "bikes", f"night stock, N = {hero}, P50",
        "fleet_summary.json per_n_recommended.P50_demand.night_stock")
    put("h7.max_ratio_P50", round(cap["h7"]["max_inflow_ratio"]["P50"], 2), "ratio",
        "largest net peak inflow / zone capacity, busiest cells, P50", "capacity_summary.json h7.max_inflow_ratio.P50")
    tor = pd.DataFrame(sens["tornado"])
    top = tor.iloc[0]
    put("sens.top_parameter", top["path"], "", "parameter that costs most if wrong", "sensitivity_summary.json tornado")
    put("sens.top_cost", round(100 * float(top["cost_rel_max"]), 1), "%", "its cost of being wrong",
        "sensitivity_summary.json tornado.cost_rel_max")
    put("sens.params_small", int((tor.cost_rel_max <= 0.001).sum()), "parameters",
        "parameters that cost at most 0.1% if wrong", "sensitivity_summary.json tornado")
    put("sens.params_total", len(tor), "parameters", "parameters varied one at a time", "sensitivity_summary.json tornado")
    ext = sens["external_profile"]["label_is_end"]
    put("ext.ks", round(ext["ks"], 3), "", "largest gap of cumulative daily shares, model vs Hamburg",
        "sensitivity_summary.json external_profile.label_is_end.ks")
    put("ext.am_peak", ext["am_peak_hour"], "h", "Hamburg morning peak start hour",
        "sensitivity_summary.json external_profile.label_is_end.am_peak_hour")
    put("ext.pm_peak", ext["pm_peak_hour"], "h", "Hamburg afternoon peak start hour",
        "sensitivity_summary.json external_profile.label_is_end.pm_peak_hour")
    return k


def fmt(entry: dict[str, Any]) -> str:
    """The value as text without its unit: floats below 1 with three significant digits, below 100 with one
    decimal, thousands separated."""
    v = entry["value"]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, float) and abs(v) < 1:
        return f"{v:.3g}"
    if isinstance(v, float) and abs(v) < 100:
        return f"{v:,.1f}"
    return f"{v:,.0f}"


def main() -> int:
    k = build()
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    (paths.TABLES / "key_numbers.json").write_text(json.dumps(k, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(k)} key numbers -> {paths.TABLES / 'key_numbers.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

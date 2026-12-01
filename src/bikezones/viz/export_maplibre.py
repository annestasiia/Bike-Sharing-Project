"""Interactive maps (MapLibre GL JS, vendored) in docs/maps/. Built from the stored tables: one page per map
question (texts in config/site.yaml, HTML and JS in viz/map_pages.py), a maps index, and GeoJSON data files.

Pages: supply.html (observed); demand.html, pairs.html, balance.html (model); zones.html (optimisation).

  supply.geojson  city cells, stage 1 audit: Gi* gap class, bike parking sites and recorded spaces, cycling
                  infrastructure metres, points of interest, public transport stops
  city.geojson    city boundary: union of the 42 districts (Stadt Wolfsburg open data, catalog city_districts)
  points.geojson  point-model plans of the stage 6 comparison (comparison_plans.parquet, plan "point")

  cells.geojson   city cells: departures per day for P10 / P50 / P90 (stage 3 scenario OD), interval width, and
                  per scenario the accumulated balance S(h), h = 0..24, of the stage 5 hourly cell flows
  pairs.geojson   the viz.map_top_pairs largest directed pairs per scenario, as lines between cell centres
  zones.geojson   every final plan (scenario x N, plans.parquet): size, spaces, served arrivals per day, mean and
                  peak-hour parked bikes (the load that sets the size), trips via the zone and its
                  cannibalisation share (models/choice.py, own scenario), in how many scenario plans of the same N
                  it is matched (one-to-one, same or adjacent cell, as in H5), robust-core flag for the recommended
                  plan of the N
  outline.geojson optimisation-area outline
  meta.json       colour ranges, N values, recommended scenario per N, bounds (lets --pages-only skip the data)
Basemap: OpenFreeMap "positron" vector style (no key; CARTO raster tiles now need an API key).

Run:  python -m bikezones.viz.export_maplibre [--pages-only]     (= make maps)
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bikezones.utils import paths
from bikezones.viz import style as S

SC = ("P10", "P50", "P90")
MAPLIBRE = "maplibre-gl-4.7.1"
JOST = "jost-5.2.8"           # @fontsource-variable/jost 5.2.8, SIL OFL 1.1 (NOTICE)
JOST_SHA256 = {"jost-latin-wght-normal.woff2": "7726a5cd6f3c0e876c028ea2a643d45f7aad4b0f164b70966c669f4a4668f4b9"}
MAPLIBRE_SHA256 = {"maplibre-gl.js": "be9633c4d870e26fb37f1cfe5c5a77181667114003ea16207ac7850d8da8add1",
                   "maplibre-gl.css": "576b085fdd9487a65a19215328c1e086c07ce5bf6da09b666b3806d3d008dae9"}
OUT = paths.ROOT / "docs" / "maps"
SITE_YAML = paths.CONFIG / "site.yaml"
COORD_DECIMALS = 6          # about 0.1 m
CITY_SIMPLIFY_M = 5         # city boundary line simplified to 5 m (drawing only)


def check_vendor(folder=None) -> None:
    base = folder or OUT / "vendor"
    pinned = [(base / MAPLIBRE / n, sha) for n, sha in MAPLIBRE_SHA256.items()]
    pinned += [(base / JOST / n, sha) for n, sha in JOST_SHA256.items()]
    for path, sha in pinned:
        name = path.name
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != sha:
            raise RuntimeError(f"{name}: sha256 {got[:12]} differs from the pinned {sha[:12]} (see NOTICE)")


def ramp(cmap: str, n: int = 7) -> list[str]:
    """n evenly spaced colours of a matplotlib colormap as hex."""
    import matplotlib
    from matplotlib.colors import to_hex
    cm = matplotlib.colormaps[cmap]
    return [to_hex(cm(x)) for x in np.linspace(0, 1, n)]


def matched_counts(plans: pd.DataFrame, cell_of: Mapping[str, str], neighbours: Mapping[str, set[str]]
                   ) -> dict[tuple[str, int, str], int]:
    """(scenario, N, cand_id) -> number of scenario plans of the same N (own included) with a one-to-one partner in
    the same or an adjacent cell (H5 matching)."""
    from bikezones.optimize.scenarios import match_count
    out: dict[tuple[str, int, str], int] = {}
    for n, g in plans.groupby("n_zones"):
        by = {s: g[g.scenario == s].cand_id.tolist() for s in sorted(set(g.scenario))}
        for s, ids in by.items():
            cnt = np.ones(len(ids), int)
            for t, other in by.items():
                if t != s:
                    cnt += match_count([cell_of[c] for c in ids], [cell_of[c] for c in other], neighbours) >= 0
            out.update({(s, int(n), c): int(k) for c, k in zip(ids, cnt)})
    return out


def zone_stats(model, demand, plan: Sequence[str]) -> pd.DataFrame:
    """Trips via each zone and its cannibalisation share (stage 4 functions) for one plan."""
    from bikezones.models import choice as CH
    via = CH.evaluate(model, demand, plan)["via"]
    rows = []
    for c in plan:
        r = CH.cannibalisation(model, demand, plan, c)
        rows.append({"cand_id": c, "trips_via": float(via.loc[c]), "cannibalisation": float(r["share"])})
    return pd.DataFrame(rows)


def _round_geom(gdf):
    from shapely import set_precision
    out = gdf.copy()
    out["geometry"] = set_precision(out.geometry.values, 10 ** -COORD_DECIMALS)
    return out


def _write(gdf, name: str) -> None:
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    _round_geom(gdf.to_crs(4326)).to_file(OUT / "data" / name, driver="GeoJSON")


def _load_table(name: str) -> Any:
    return json.loads((paths.TABLES / name).read_text(encoding="utf-8"))


def guide_demand(opt: pd.DataFrame) -> dict[str, Any]:
    """Per scenario: trips a day (stage 3 summary), H1 share, busiest cell; interval width over the optimisation area."""
    dem = _load_table("demand_summary.json")
    out: dict[str, Any] = {s: {"trips": round(dem["scenarios"][s]["total_trips"]),
                               "h1": round(100 * dem["h1_top_share"][s], 1),
                               "max_cell": round(float(opt[f"d_{s}"].max()), 1)} for s in SC}
    w = opt.width.dropna()
    out["width_median"] = round(float(w.median()), 2)
    out["width_over_1"] = round(100 * float((w > 1).mean()))
    return out


def guide_balance(opt: pd.DataFrame) -> dict[str, Any]:
    """Per scenario and hour 0..24 over the optimisation area: bikes piled up in gaining cells, largest gain and loss,
    and the hour with the most bikes piled up."""
    out = {}
    for s in SC:
        b = np.asarray(opt[f"s_{s}"].tolist(), float)          # cells x 25
        out[s] = {"gain": np.round(np.clip(b, 0, None).sum(axis=0), 0).tolist(),
                  "max": np.round(b.max(axis=0), 1).tolist(), "min": np.round(b.min(axis=0), 1).tolist(),
                  "peak": int(np.clip(b, 0, None).sum(axis=0).argmax())}
    return out


def guide_supply(cells: pd.DataFrame) -> dict[str, Any]:
    """Stage 1 audit: gap classes, recorded parking, cycling infrastructure, over the city cells."""
    audit = _load_table("audit_summary.json")
    gc = cells.gc.value_counts()
    return {"gap": int(gc.get("gap", 0)), "matched": int(gc.get("matched", 0)),
            "supply_only": int(gc.get("supply_only", 0)),
            "spaces": int(cells.bp.sum()), "parking_cells": int((cells.bn > 0).sum()), "cells": len(cells),
            "capacity_missing": round(100 * audit["bike_parking"]["share_capacity_missing"]),
            "cycling_km": round(float(cells.cf.sum()) / 1000), "cycling_cells": int((cells.cf > 0).sum()),
            "h6_overlap_min": round(100 * min(r["overlap"] for sc in SC for r in _load_table("h6_summary.json")[sc]["per_n"]), 1)}


def guide_tables(hero: int) -> dict[str, Any]:
    """Pairs vs points at the hero N; served trips, spaces and worst regret of every plan; robust core per N."""
    siting, comp = _load_table("siting_summary.json"), _load_table("comparisons_summary.json")
    scen = _load_table("scenarios_summary.json")
    regret = pd.read_csv(paths.TABLES / "regret.csv")
    worst = regret.groupby(["plan_scenario", "n_zones"]).regret_rel.max()
    pairs, zones = {}, {}
    for s in SC:
        row = {r["n_zones"]: r for r in comp[s]["per_n"]}[hero]
        pt = row["point"]
        pairs[s] = {"claimed": round(pt["D_pt"]), "served_point": round(pt["D_net"]),
                    "served_pair": round(row["final"]["D_net"]), "over": round(100 * pt["overstatement"]),
                    "overlap": round(100 * pt["overlap_with_pair_milp"])}
        zones[s] = {str(r["n_zones"]): {"dnet": round(r["D_net"]), "share": round(100 * r["share_net_of_all"], 1),
                                        "spaces": int(r["spaces"]), "area": round(r["area_m2"]["mode"]),
                                        "sizes": {k: int(v) for k, v in r["by_size"].items() if k != "over"},
                                        "regret": round(100 * float(worst.get((s, r["n_zones"]), 0.0)), 1)}
                    for r in siting[s]["curve"]}
    core = {str(r["n_zones"]): {"zones": r["core_zones"], "share": round(100 * r["core_share"])} for r in scen["per_n"]}
    return {"pairs": pairs, "zones": zones, "core": core}


def build_data(params: Mapping[str, Any]) -> dict[str, Any]:
    import geopandas as gpd
    from shapely.geometry import LineString

    from bikezones.features.grid import neighbours as h3_neighbours
    from bikezones.models import choice as CH
    from bikezones.models.capacity import cumulative_balance
    cells_all, main, model, demands = CH.load_inputs(params)
    city = cells_all[cells_all.in_city].copy()
    od = pd.read_parquet(paths.INTERIM / "demand_od_scenarios.parquet", columns=["scenario", "o", "d", "trips"])
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    cells = city[["id", "h3", "in_opt_area", "width", "geometry"]].copy()
    meta: dict[str, Any] = {"scenarios": list(SC)}
    for s in SC:
        dep = od[od.scenario == s].groupby("o").trips.sum()
        cells[f"d_{s}"] = cells["id"].map(dep).fillna(0.0).round(2)
        o = occ[occ.scenario == s].sort_values(["cell", "hour"])
        n = o.cell.nunique()
        bal = cumulative_balance(o.arrivals.to_numpy(float).reshape(n, 24), o.departures.to_numpy(float).reshape(n, 24))
        sb = dict(zip(o.cell.to_numpy()[::24], np.round(bal, 2).tolist()))
        cells[f"s_{s}"] = [sb.get(i, [0.0] * 25) for i in cells["id"]]
    cells["width"] = cells.width.round(3)
    opt = cells[cells.in_opt_area]
    meta["demand_max"] = float(np.quantile(np.r_[[opt[f"d_{s}"] for s in SC]].ravel(), 0.99))
    meta["width_max"] = float(np.nanquantile(opt.width, 0.99))
    meta["balance_max"] = float(np.quantile(np.abs(np.r_[[np.asarray(opt[f"s_{s}"].tolist()) for s in SC]]), 0.99))
    _write(cells.drop(columns=["in_opt_area"]).assign(opt=cells.in_opt_area.astype(int)), "cells.geojson")
    meta["guide"] = {"demand": guide_demand(opt), "balance": guide_balance(opt)}
    _write(city[city.in_opt_area].dissolve()[["geometry"]].boundary.to_frame("geometry"), "outline.geojson")

    cen = city.set_index("id").geometry.centroid
    k = int(params["viz"]["map_top_pairs"])
    lines = []
    for s in SC:
        top = od[(od.scenario == s) & od.o.isin(cen.index) & od.d.isin(cen.index) & (od.o != od.d)].nlargest(k, "trips")
        lines += [{"sc": s, "trips": round(float(r.trips), 2), "geometry": LineString([cen[r.o], cen[r.d]])}
                  for r in top.itertuples()]
    _write(gpd.GeoDataFrame(lines, geometry="geometry", crs=city.crs), "pairs.geojson")
    meta["pairs_per_scenario"] = k

    plans = pd.read_parquet(paths.TABLES / "plans.parquet")
    plans = plans[plans.plan == "final"]
    scen = json.loads((paths.TABLES / "scenarios_summary.json").read_text(encoding="utf-8"))
    rec = {r["n_zones"]: r["recommended"] for r in scen["per_n"]}
    core = gpd.read_file(paths.TABLES / "robust_core.geojson")
    core_keys = set(zip(core.n_zones.astype(int), core.cand_id))
    cell_of = dict(zip(main.cand_id, main.h3))
    nb = {kk: set(v) for kk, v in h3_neighbours(sorted(set(cell_of.values()))).items()}
    counts = matched_counts(plans, cell_of, nb)
    spaces = params["capacity"]["size_classes_spaces"]
    big = max(spaces.values())
    geo = main.set_index("cand_id").geometry
    from bikezones.optimize.scenarios import evaluator_for, spaces_of
    evs = {s: evaluator_for(model, demands[s], occ, s) for s in SC}
    rows = []
    for (s, n), g in plans.groupby(["scenario", "n_zones"]):
        st = zone_stats(model, demands[s], g.cand_id.tolist()).set_index("cand_id")
        ev = evs[s].evaluate(list(model.cands.get_indexer(g.cand_id)), spaces_of(list(g["size"]), spaces))
        load = {c: (float(i), float(m), float(x)) for c, i, m, x in
                zip(g.cand_id, ev["into"], ev["load_mean"], ev["load_max"])}
        for r in g.itertuples():
            rows.append({"sc": s, "n": int(n), "cand": r.cand_id, "size": r.size,
                         "spaces": int(big if r.size == "over" else spaces[r.size]),
                         "via": round(float(st.loc[r.cand_id, "trips_via"]), 1),
                         "arr": round(load[r.cand_id][0], 1), "park": round(load[r.cand_id][1], 1),
                         "peak": round(load[r.cand_id][2], 1),
                         "cann": round(float(st.loc[r.cand_id, "cannibalisation"]), 3),
                         "nsc": counts[(s, int(n), r.cand_id)],
                         "core": int(rec.get(int(n)) == s and (int(n), r.cand_id) in core_keys),
                         "rec": int(rec.get(int(n)) == s), "geometry": geo[r.cand_id]})
    _write(gpd.GeoDataFrame(rows, geometry="geometry", crs=main.crs), "zones.geojson")
    meta["n_values"] = sorted(int(n) for n in plans.n_zones.unique())
    meta["size_spaces"] = {k: int(v) for k, v in spaces.items()}
    meta["recommended"] = {str(n): s for n, s in rec.items()}
    meta["hero_n"] = int(params["viz"]["hero_n"])
    x0, y0, x1, y1 = gpd.GeoSeries([city[city.in_opt_area].union_all()], crs=city.crs).to_crs(4326).total_bounds
    meta["bounds"] = [[round(x0, 5), round(y0, 5)], [round(x1, 5), round(y1, 5)]]
    return meta


def build_extra(params: Mapping[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """supply.geojson (stage 1 audit per city cell) and points.geojson (point-model plans of the stage 6 comparison)."""
    import geopandas as gpd

    from bikezones.models import choice as CH
    sup = gpd.read_parquet(paths.PROCESSED / "supply_h3.parquet")
    sup = sup[sup.in_city]
    out = gpd.GeoDataFrame({"gc": sup.gap_class.to_numpy(), "district": sup.district.fillna("").to_numpy(),
                            "bn": sup.bike_parking_n.astype(int).to_numpy(),
                            "bp": sup.bike_parking_capacity.round(0).astype(int).to_numpy(),
                            "cf": sup.cycle_m_facilities.round(0).to_numpy(), "poi": sup.poi_n.astype(int).to_numpy(),
                            "stops": sup.stops_n.astype(int).to_numpy()}, geometry=sup.geometry.values, crs=sup.crs)
    _write(out, "supply.geojson")
    meta["parking_max"] = float(np.quantile(out.bp[out.bp > 0], 0.95))
    meta["cycling_max"] = float(np.quantile(out.cf[out.cf > 0], 0.95))
    meta.setdefault("guide", {})["supply"] = guide_supply(out)

    districts = gpd.read_file(paths.ROOT / "data" / "raw" / "city" / "city_districts.geojson")
    city_line = districts.dissolve()[["geometry"]].boundary.simplify(CITY_SIMPLIFY_M).to_frame("geometry")
    _write(gpd.GeoDataFrame(city_line, geometry="geometry", crs=districts.crs), "city.geojson")

    _, main, _, _ = CH.load_inputs(params)
    geo = main.set_index("cand_id").geometry
    cmp_ = pd.read_parquet(paths.TABLES / "comparison_plans.parquet")
    pts = cmp_[cmp_.plan == "point"]
    _write(gpd.GeoDataFrame({"sc": pts.scenario.to_numpy(), "n": pts.n_zones.astype(int).to_numpy(),
                             "cand": pts.cand_id.to_numpy()}, geometry=geo.loc[pts.cand_id].values, crs=main.crs),
           "points.geojson")
    meta["guide"].update(guide_tables(int(params["viz"]["hero_n"])))
    return meta


def page_texts(spec: Mapping[str, Any] | None = None, numbers: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """config/site.yaml with every {{ key }} filled from key_numbers.json (an unknown key is an error)."""
    from bikezones.utils.params import load_yaml
    from bikezones.viz.slides import _fmt, fill
    spec = spec or load_yaml(SITE_YAML)
    if numbers is None:
        numbers = json.loads((paths.TABLES / "key_numbers.json").read_text(encoding="utf-8"))
    fmt = _fmt()

    def f(v):
        return fill(v, dict(numbers), {}, fmt) if isinstance(v, str) else v
    maps = spec["maps"]
    return {"site": {k: f(v) for k, v in spec["site"].items()},
            "index": {k: f(v) for k, v in maps["index"].items()},
            "pages": [{k: f(v) for k, v in pg.items()} for pg in maps["pages"]]}


def _sub(text: str, values: Mapping[str, str]) -> str:
    for key, val in values.items():
        text = text.replace(key, val)
    return text


def write_pages(meta: Mapping[str, Any], texts: Mapping[str, Any] | None = None, out: Path = OUT) -> list[str]:
    """One HTML page per map in config/site.yaml plus the maps index; returns the written file names."""
    import html

    from bikezones.viz import map_pages as P
    texts = texts or page_texts()
    e = html.escape
    tokens = {"__BG__": S.BACKGROUND, "__INK__": S.INK, "__MUTED__": S.MUTED, "__ACCENT__": S.ACCENT,
              "__FONT__": P.FONT_STACK,
              "__FONT_FACE__": P.FONT_FACE.replace("__FONT_URL__", f"vendor/{JOST}/jost-latin-wght-normal.woff2")}
    brand, credit = texts["site"]["brand"], texts["site"]["credit"]
    css = _sub(P.CSS, tokens)
    unknown = [pg["id"] for pg in texts["pages"] if pg["id"] not in P.PAGES]
    if unknown:
        raise KeyError(f"site.yaml: no map page template for {unknown}")
    written = []
    n_pages = len(texts["pages"])
    for i, pg in enumerate(texts["pages"], 1):
        tpl = P.PAGES[pg["id"]]
        tabs = "".join(_sub(P.TAB, {"__FILE__": other["file"], "__I__": f"{j:02d}", "__SHORT__": e(other["short"]),
                                    "__CURRENT__": ' aria-current="page"' if other is pg else ""})
                       for j, other in enumerate(texts["pages"], 1))
        common = _sub(P.COMMON_JS, {**tokens, "__META__": json.dumps(meta), "__SEQ__": json.dumps(ramp(S.SEQUENTIAL)),
                                    "__DIV__": json.dumps(ramp(S.DIVERGING)), "__GAP__": json.dumps(S.GAP_COLOURS),
                                    "__STYLE_URL__": S.MAP_STYLE_URL, "__TILES__": S.TILE_ATTRIBUTION})
        page = _sub(P.SHELL, {"__CSS__": css + _sub(P.MAP_CSS, tokens), "__TABS__": tabs,
                              "__CONTROLS__": tpl["controls"], "__COMMON_JS__": common, "__PAGE_JS__": tpl["js"],
                              "__MAPLIBRE__": MAPLIBRE, "__STATUS_LABEL__": P.STATUS_LABEL[pg["status"]],
                              "__NUM__": f"{i:02d} / {n_pages:02d}", "__STATUS__": pg["status"],
                              "__TITLE__": e(pg["title"]), "__BRAND__": e(brand), "__SHOWS__": e(pg["shows"]),
                              "__ON_MAP__": e(pg["on_map"]), "__FINDING__": e(pg["finding"]),
                              "__CREDIT__": e(pg.get("credit") or credit)})
        (out / pg["file"]).write_text(page, encoding="utf-8")
        written.append(pg["file"])
    cards = "\n".join(_sub(P.CARD, {"__FILE__": pg["file"], "__I__": f"{i:02d}",
                                    "__STATUS_LABEL__": P.STATUS_LABEL[pg["status"]], "__STATUS__": pg["status"],
                                    "__TITLE__": e(pg["title"]), "__SHOWS__": e(pg["shows"])})
                       for i, pg in enumerate(texts["pages"], 1))
    idx = texts["index"]
    index = _sub(P.INDEX, {"__CSS__": css + P.INDEX_CSS,
                           "__NAV__": _sub(P.BRANDROW, {"__BRAND__": e(brand), "__MAPS_CURRENT__": ' aria-current="page"'}),
                           "__COUNT__": str(len(texts["pages"])),
                           "__CARDS__": cards, "__TITLE__": e(idx["title"]), "__LEAD__": e(idx["lead"]),
                           "__BRAND__": e(brand), "__CREDIT__": e(credit)})
    (out / "index.html").write_text(index, encoding="utf-8")
    return ["index.html", *written]


def run(pages_only: bool = False) -> dict[str, Any]:
    """Data files and pages; `pages_only` rebuilds only the HTML from the stored data/meta.json."""
    from bikezones.utils.params import load_params
    check_vendor()
    meta_file = OUT / "data" / "meta.json"
    if pages_only:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    else:
        params = load_params()
        meta = build_extra(params, build_data(params))
        meta_file.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    files = write_pages(meta)
    print(json.dumps({"pages": files, **{k: v for k, v in meta.items() if k != "recommended"}}), flush=True)
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pages-only", action="store_true", help="rebuild the HTML from docs/maps/data/meta.json")
    run(ap.parse_args().pages_only)
    sys.exit(0)

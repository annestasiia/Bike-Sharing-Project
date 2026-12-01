"""Stage 2: H3 grid with population, walk and bike graphs with LTS, travel-distance matrices.

Run:  python -m bikezones.features.network      (= make network; needs make data)

Bike paths are found once, with the mode LTS penalties (weight = length * k(LTS)). For every pair of
cells the length of that path is stored per LTS class, so stage 3 gets the travel time of any Monte
Carlo draw as  t = sum_c L_c * k_c / v_bike  without searching the graph again. The path itself does
not change with the draw: an approximation.

Outputs
  data/processed/grid_h3.parquet       cells of the demand area: population, district, snapped nodes,
                                       distance to the nearest LTS<=2 edge (H6)
  data/interim/bike_od.parquet         o, d (grid ids), length (m) per cost class: len_lts1..len_lts4, len_rough
  data/interim/walk_od.parquet         o, d, dist_m for pairs within walking reach
  reports/tables/network_summary.json
  reports/figures/02_lts.png
  research/route_check_sample.csv      bike pairs to compare with a public router (manual check)
"""

from __future__ import annotations

import json
import sys
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from bikezones.data.layers import read_layer
from bikezones.features import grid as hgrid
from bikezones.features import lts as ltsmod
from bikezones.features.audit import STREET_HIGHWAYS, districts_with_group, tag_points
from bikezones.features.interpolation import areal_interpolate, squares
from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog
from bikezones.utils.params import load_params, load_study_area, load_yaml

CLASSES = ("lts1", "lts2", "lts3", "lts4", "rough")   # cost classes of bike edges
N_CLASSES = len(CLASSES)
STREETS = (*STREET_HIGHWAYS, "service")   # streets shared with motor traffic, for the LTS summary
ROUTE_SHEET = paths.ROOT / "research" / "route_check_sample.csv"
ROUTER = "https://www.openstreetmap.org/directions?engine=fossgis_osrm_bike&route={a:.6f}%2C{b:.6f}%3B{c:.6f}%2C{d:.6f}"


# ---------- graph ----------

def load_edges(crs: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    import osmnx as ox
    g = ox.load_graphml(paths.ROOT / load_catalog()["osm_network"]["osm"]["file"])
    nodes, edges = ox.graph_to_gdfs(g)
    return nodes.to_crs(crs), edges.reset_index().to_crs(crs)


def classified_edges(crs: str, rules: dict[str, Any] | None = None,
                     classes: dict[str, Any] | None = None) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Nodes and edges of the OSM graph; edges carry walk / bike access, LTS and the matched city class."""
    rules = ltsmod.load_rules() if rules is None else rules
    classes = load_yaml(paths.CONFIG / "cycling_types.yaml") if classes is None else classes
    nodes, edges = load_edges(crs)
    official = read_layer("legacy_cycling_official")
    official["infra_class"] = official["typ"].map(classes["typ_to_class"]).fillna("other")
    pre = ltsmod.classify(edges, rules)
    city_class = match_city(edges[pre.bike], official, rules["city_match_m"], rules["city_match_angle_deg"])
    edges = edges.join(ltsmod.classify(edges, rules, city_class))
    edges["city_class"] = city_class.reindex(edges.index)
    return nodes, edges


def bearing_mod180(lines: gpd.GeoSeries) -> np.ndarray:
    """Direction of each line from first to last point, folded to [0, 180)."""
    xy0 = np.array([ln.coords[0] for ln in lines])
    xy1 = np.array([ln.coords[-1] for ln in lines])
    return np.degrees(np.arctan2(xy1[:, 1] - xy0[:, 1], xy1[:, 0] - xy0[:, 0])) % 180


def angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a - b) % 180
    return np.minimum(d, 180 - d)


def match_city(edges: gpd.GeoDataFrame, city: gpd.GeoDataFrame, max_m: float, max_angle: float) -> pd.Series:
    """City infra_class of each edge whose midpoint lies within max_m of a parallel city segment."""
    segs = []
    for cls, geom in zip(city.infra_class, city.geometry):
        for part in getattr(geom, "geoms", [geom]):
            c = list(part.coords)
            segs += [(cls, LineString([c[i], c[i + 1]])) for i in range(len(c) - 1) if c[i] != c[i + 1]]
    seg = gpd.GeoDataFrame({"infra_class": [s[0] for s in segs]}, geometry=[s[1] for s in segs], crs=city.crs)
    seg["seg_bearing"] = bearing_mod180(seg.geometry)
    mid = gpd.GeoDataFrame({"edge": edges.index, "edge_bearing": bearing_mod180(edges.geometry)},
                           geometry=edges.geometry.interpolate(0.5, normalized=True), crs=edges.crs)
    j = gpd.sjoin_nearest(mid, seg, max_distance=max_m, how="inner")
    j = j[angle_diff(j.edge_bearing.to_numpy(), j.seg_bearing.to_numpy()) <= max_angle]
    j = j[~j.edge.duplicated()]
    return pd.Series(j.infra_class.to_numpy(), index=j.edge.to_numpy(), name="city_class")


def dedupe_arcs(u: np.ndarray, v: np.ndarray, weight: np.ndarray, **cols: np.ndarray) -> pd.DataFrame:
    """One arc per (u, v): the one with the smallest weight (parallel edges, both directions merged)."""
    df = pd.DataFrame({"u": u, "v": v, "w": weight, **cols}).sort_values("w", kind="stable")
    return df.drop_duplicates(["u", "v"]).sort_values(["u", "v"]).reset_index(drop=True)


def arcs_matrix(arcs: pd.DataFrame, n: int, value: str = "w") -> csr_matrix:
    return csr_matrix((arcs[value].to_numpy(), (arcs.u.to_numpy(), arcs.v.to_numpy())), shape=(n, n))


def largest_component(arcs: pd.DataFrame, n: int, directed: bool) -> np.ndarray:
    _, labels = connected_components(arcs_matrix(arcs, n), directed=directed, connection="strong")
    used = np.zeros(n, bool)
    used[arcs.u.to_numpy()] = used[arcs.v.to_numpy()] = True
    best = np.bincount(labels[used]).argmax()
    return labels == best


def snap(points: gpd.GeoSeries, node_xy: np.ndarray, allowed: np.ndarray, max_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Nearest allowed node per point; -1 if farther than max_m."""
    idx = np.flatnonzero(allowed)
    dist, k = cKDTree(node_xy[idx]).query(np.c_[points.x, points.y])
    node = np.where(dist <= max_m, idx[k], -1)
    return node, dist


# ---------- path composition ----------

def tree_sums(pred: np.ndarray, contrib: np.ndarray) -> np.ndarray:
    """Sum of per-node contributions along the shortest-path tree, from the source to every node.

    pred: (B, N) predecessor of each node (negative for the source and unreached nodes).
    contrib: (B, N, C) contribution of the arc pred -> node. Pointer doubling: O(N log depth).
    """
    b, n = pred.shape
    ar = np.arange(n)
    parent = np.where(pred < 0, ar[None, :], pred)
    total = contrib.copy()
    rows = np.arange(b)[:, None]
    while True:
        grand = parent[rows, parent]
        if np.array_equal(grand, parent):
            return total
        total = total + total[rows, parent]
        parent = grand


def arc_contrib(pred: np.ndarray, arcs: pd.DataFrame, n: int) -> np.ndarray:
    """(B, N, N_CLASSES) length of the tree arc into each node, in its cost-class column."""
    keys = arcs.u.to_numpy(np.int64) * n + arcs.v.to_numpy(np.int64)
    b = pred.shape[0]
    out = np.zeros((b, n, N_CLASSES), np.float32)
    rr, vv = np.nonzero(pred >= 0)
    pos = np.searchsorted(keys, pred[rr, vv].astype(np.int64) * n + vv)
    out[rr, vv, arcs.cls.to_numpy()[pos]] = arcs.length.to_numpy()[pos]
    return out


LEN_COLS = [f"len_{c}" for c in CLASSES]


def nodes_to_cells(pairs: pd.DataFrame, cells: pd.DataFrame, node_col: str) -> pd.DataFrame:
    """Expand node pairs (o_node, d_node) to cell pairs (o, d); several cells may share a node."""
    m = cells.loc[cells[node_col] >= 0, ["id", node_col]]
    out = (pairs.merge(m.rename(columns={"id": "o", node_col: "o_node"}), on="o_node")
           .merge(m.rename(columns={"id": "d", node_col: "d_node"}), on="d_node"))
    return out.drop(columns=["o_node", "d_node"])


def bike_od(arcs: pd.DataFrame, n: int, cells: pd.DataFrame, max_plain_m: float, limit_w: float,
            batch: int) -> pd.DataFrame:
    """Pairs of cells within max_plain_m along the LTS-weighted shortest path, with length per LTS.

    Cells snapped to the same node get no pair (network length 0)."""
    mat = arcs_matrix(arcs, n)
    nodes = np.unique(cells.loc[cells.bike_node >= 0, "bike_node"].to_numpy())
    parts = []
    for start in range(0, len(nodes), batch):
        s = nodes[start:start + batch]
        dist, pred = dijkstra(mat, directed=True, indices=s, return_predecessors=True, limit=limit_w)
        comp = tree_sums(pred, arc_contrib(pred, arcs, n))[:, nodes, :]
        reach = np.isfinite(dist[:, nodes]) & (comp.sum(-1) <= max_plain_m) & (s[:, None] != nodes[None, :])
        i, j = np.nonzero(reach)
        parts.append(pd.DataFrame({"o_node": s[i], "d_node": nodes[j],
                                   **{c: comp[i, j, k] for k, c in enumerate(LEN_COLS)}}))
    od = nodes_to_cells(pd.concat(parts, ignore_index=True), cells, "bike_node")
    return od[["o", "d", *LEN_COLS]].astype({"o": "int32", "d": "int32", **dict.fromkeys(LEN_COLS, "float32")})


def walk_od(arcs: pd.DataFrame, n: int, cells: pd.DataFrame, max_m: float) -> pd.DataFrame:
    """Pairs of cells within max_m of walking (including each cell with itself, distance 0)."""
    mat = arcs_matrix(arcs, n, "length")
    nodes = np.unique(cells.loc[cells.walk_node >= 0, "walk_node"].to_numpy())
    dist = dijkstra(mat, directed=False, indices=nodes, limit=max_m)[:, nodes]
    i, j = np.nonzero(np.isfinite(dist))
    od = nodes_to_cells(pd.DataFrame({"o_node": nodes[i], "d_node": nodes[j], "dist_m": dist[i, j]}),
                        cells, "walk_node")
    return od[["o", "d", "dist_m"]].astype({"o": "int32", "d": "int32", "dist_m": "float32"})


# ---------- run ----------

def build_grid(crs: str, res: int, demand_area, districts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    cells = hgrid.cells_covering(demand_area, crs, res).reset_index(drop=True)
    cells.insert(0, "id", np.arange(len(cells), dtype=np.int32))
    city = districts.union_all()
    cent = gpd.GeoDataFrame(cells[["h3"]], geometry=cells.geometry.centroid, crs=crs)
    tagged = tag_points(cent, districts)
    cells["district"] = tagged.district.to_numpy()
    cells["area_group"] = tagged.area_group.to_numpy()
    cells["in_city"] = cent.geometry.within(city).to_numpy()
    z = load_catalog()["zensus_population_100m"]["zip"]
    zc = pd.read_parquet(paths.INTERIM / "zensus_100m.parquet")
    sq = gpd.GeoDataFrame({"population": zc.population.to_numpy()},
                          geometry=squares(zc.x, zc.y, z["cell_size_m"], z["crs"]).to_numpy(), crs=z["crs"]).to_crs(crs)
    cells["population"] = areal_interpolate(sq, "population", cells, "h3").to_numpy()
    return cells


def route_check_sheet(od: pd.DataFrame, cells: gpd.GeoDataFrame, node_xy_wgs: np.ndarray, n_pairs: int,
                      seed: int) -> pd.DataFrame:
    """n_pairs bike pairs between populated city cells, spread over distance quantiles."""
    pop = cells.set_index("id")
    keep = od.o.map(pop.in_city) & od.d.map(pop.in_city) & (od.o.map(pop.population) > 0) & (od.d.map(pop.population) > 0)
    cand = od[keep].assign(model_m=od[keep][LEN_COLS].sum(axis=1))
    cand = cand[cand.model_m >= 500]
    rng = np.random.default_rng(seed)
    bands = pd.qcut(cand.model_m, n_pairs, labels=False, duplicates="drop")
    picks = [g.iloc[rng.integers(len(g))] for _, g in cand.groupby(bands)]
    rows = []
    for k, p in enumerate(picks, 1):
        a = node_xy_wgs[pop.loc[p.o, "bike_node"]]
        b = node_xy_wgs[pop.loc[p.d, "bike_node"]]
        rows.append({"row": k, "o_h3": pop.loc[p.o, "h3"], "d_h3": pop.loc[p.d, "h3"],
                     "o_lat": round(a[1], 6), "o_lon": round(a[0], 6), "d_lat": round(b[1], 6), "d_lon": round(b[0], 6),
                     "model_km": round(p.model_m / 1e3, 2),
                     "router_url": ROUTER.format(a=a[1], b=a[0], c=b[1], d=b[0]), "router_km": ""})
    return pd.DataFrame(rows)


def refresh_model_km(sheet: pd.DataFrame, od: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Recompute model_km of a filled sheet for the current network; the first value is kept once."""
    ids = cells.set_index("h3").id
    lookup = od.assign(model_m=od[LEN_COLS].sum(axis=1)).set_index(["o", "d"]).model_m
    keys = list(zip(sheet.o_h3.map(ids), sheet.d_h3.map(ids)))
    out = sheet.copy()
    if "model_km_first" not in out:
        out.insert(out.columns.get_loc("model_km"), "model_km_first", out.model_km)
    out["model_km"] = [round(float(lookup.get(k, np.nan)) / 1e3, 2) for k in keys]
    return out


def route_check_result(sheet: pd.DataFrame, tolerance: float, column: str = "router_km") -> dict[str, Any] | None:
    if column not in sheet:
        return None
    km = pd.to_numeric(sheet[column].astype(str).str.replace(",", "."), errors="coerce")
    done = km.notna()
    if not done.any():
        return None
    ratio = sheet.model_km[done] / km[done]
    return {"pairs_checked": int(done.sum()), "median_ratio": round(float(ratio.median()), 3),
            "within_tolerance": int(((ratio - 1).abs() <= tolerance).sum()), "tolerance": tolerance}


def share_with_parking_nearby(cells: pd.DataFrame, wod: pd.DataFrame, parking_by_h3: pd.Series,
                              max_m: float) -> dict[str, float]:
    """Share of residents whose cell reaches a cell with bike parking within max_m (cell centres, walk)."""
    has = cells.h3.map(parking_by_h3).fillna(0).gt(0).to_numpy()
    near = wod[(wod.dist_m <= max_m) & has[wod.d.to_numpy()]].o.unique()
    pop = cells.assign(near=cells.id.isin(near))
    out = {}
    for name, part in (("city", pop[pop.in_city]), ("centre", pop[pop.area_group == "centre"]),
                       ("outer", pop[pop.area_group == "outer"])):
        out[name] = round(float(part.population[part.near].sum() / part.population.sum()), 4)
    return out


def write_figure(edges: gpd.GeoDataFrame, districts: gpd.GeoDataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colours = {1: "#1a9850", 2: "#91cf60", 3: "#fc8d59", 4: "#d73027"}
    fig, ax = plt.subplots(figsize=(9, 9))
    districts.boundary.plot(ax=ax, color="#bbbbbb", linewidth=0.5)
    edges[edges.rough].plot(ax=ax, color="#c8b99a", linewidth=0.3)
    for level in (1, 2, 3, 4):
        part = edges[(edges.lts == level) & ~edges.rough]
        part.plot(ax=ax, color=colours[level], linewidth=0.35 if level < 3 else 0.7)
    handles = [Line2D([], [], color=colours[k], label=f"LTS {k}") for k in colours]
    handles.append(Line2D([], [], color="#c8b99a", label="rough off-road (unpaved)"))
    ax.legend(handles=handles, loc="lower left")
    ax.set_title("Level of Traffic Stress and rough surfaces of the bike network (city)", fontsize=10)
    ax.set_axis_off()
    fig.text(0.01, 0.01, "Data: © OpenStreetMap contributors (ODbL); Stadt Wolfsburg (2026) dl-de/by-2-0",
             fontsize=7, color="#555555")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run() -> dict[str, Any]:
    params, area = load_params(), load_study_area()
    crs, res, seed = area["crs_metric"], area["grid"]["h3_resolution"], params["seed"]
    net = params["network"]
    rules = ltsmod.load_rules()
    classes = load_yaml(paths.CONFIG / "cycling_types.yaml")

    districts = districts_with_group(crs)
    city = districts.union_all()
    demand_area = city.buffer(area["demand_area"]["buffer_m"])

    nodes, edges = classified_edges(crs, rules, classes)
    node_idx = pd.Series(np.arange(len(nodes)), index=nodes.index)
    node_xy = np.c_[nodes.geometry.x, nodes.geometry.y]
    node_xy_wgs = np.c_[nodes.to_crs("EPSG:4326").geometry.x, nodes.to_crs("EPSG:4326").geometry.y]
    n = len(nodes)

    u = node_idx.loc[edges.u].to_numpy()
    v = node_idx.loc[edges.v].to_numpy()
    length = edges.length.to_numpy(float)
    oneway = edges.get("oneway", pd.Series(False, index=edges.index)).astype(bool).to_numpy()

    w = edges.walk.to_numpy()
    walk_arcs = dedupe_arcs(np.r_[u[w], v[w]], np.r_[v[w], u[w]], np.r_[length[w], length[w]],
                            length=np.r_[length[w], length[w]])
    k = params["lts"]["penalty"]
    k_mode = np.array([k[c]["mode"] for c in CLASSES])
    b = edges.bike.to_numpy()
    back = b & oneway & edges.contraflow.to_numpy()
    bu, bv = np.r_[u[b], v[back]], np.r_[v[b], u[back]]
    blen = np.r_[length[b], length[back]]
    cls_e = np.where(edges.rough.to_numpy(), N_CLASSES - 1, edges.lts.to_numpy() - 1).astype(np.int64)
    bcls = np.r_[cls_e[b], cls_e[back]]
    bike_arcs = dedupe_arcs(bu, bv, blen * k_mode[bcls], length=blen, cls=bcls)

    walk_ok = largest_component(walk_arcs, n, directed=False)
    bike_ok = largest_component(bike_arcs, n, directed=True)

    cells = build_grid(crs, res, demand_area, districts)
    cent = cells.geometry.centroid
    cells["walk_node"], cells["walk_snap_m"] = snap(cent, node_xy, walk_ok, net["max_snap_m"])
    cells["bike_node"], cells["bike_snap_m"] = snap(cent, node_xy, bike_ok, net["max_snap_m"])
    low = edges[edges.bike & (edges.lts <= 2)]
    nearest = gpd.sjoin_nearest(gpd.GeoDataFrame(cells[["id"]], geometry=cent, crs=crs), low[["geometry"]],
                                distance_col="d")
    cells["dist_lts2_m"] = nearest[~nearest.index.duplicated()].d.reindex(cells.index).to_numpy()

    sp, tm = params["speeds_kmh"], params["distribution"]["max_bike_min"]
    max_plain = sp["bike"]["high"] * 1000 / 60 * tm["high"]
    bod = bike_od(bike_arcs, n, cells, max_plain, max_plain * k_mode.max(), net["od_batch"])
    wa = params["access"]["max_walk_min"]
    wod = walk_od(walk_arcs, n, cells, sp["walk"]["high"] * 1000 / 60 * wa["high"])

    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    paths.INTERIM.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(paths.PROCESSED / "grid_h3.parquet")
    bod.to_parquet(paths.INTERIM / "bike_od.parquet", index=False)
    wod.to_parquet(paths.INTERIM / "walk_od.parquet", index=False)

    city_edges = edges[edges.bike].clip(city)
    write_figure(city_edges, districts, paths.FIGURES / "02_lts.png")

    sheet_exists = ROUTE_SHEET.exists() and pd.read_csv(ROUTE_SHEET, dtype=str, keep_default_na=False
                                                        ).get("router_km", pd.Series(dtype=str)).ne("").any()
    if sheet_exists:
        refresh_model_km(pd.read_csv(ROUTE_SHEET, dtype=str, keep_default_na=False), bod, cells
                         ).to_csv(ROUTE_SHEET, index=False)
    else:
        route_check_sheet(bod, cells, node_xy_wgs, net["route_check_pairs"], seed).to_csv(ROUTE_SHEET, index=False)
    sheet = pd.read_csv(ROUTE_SHEET, dtype=str, keep_default_na=False).assign(
        model_km=lambda d: pd.to_numeric(d.model_km))
    check = {col: route_check_result(sheet, net["route_check_tolerance"], col)
             for col in ("router_km", "api_bike_km", "api_car_km")}

    in_city = cells[cells.in_city]
    city_edges = city_edges.assign(len_m=city_edges.geometry.length, hw=city_edges.highway.map(ltsmod.first))
    streets = city_edges[city_edges.hw.isin(STREETS)]
    street_default = streets.apply(lambda r: ltsmod.speed_kmh(r.get("maxspeed"), r.hw, rules)[1], axis=1)

    def lts_shares(df: pd.DataFrame) -> dict[str, float]:
        s = df.groupby("lts").len_m.sum()
        return {f"lts{int(i)}": round(float(v / s.sum()), 4) for i, v in s.items()}

    def in_component(arcs: pd.DataFrame, ok: np.ndarray) -> float:
        used = np.unique(np.r_[arcs.u.to_numpy(), arcs.v.to_numpy()])
        return round(float(ok[used].mean()), 4)

    zc = pd.read_parquet(paths.INTERIM / "zensus_100m.parquet")
    summary = {
        "graph": {"nodes": n, "edges": len(edges), "walk_arcs": len(walk_arcs),
                  "bike_arcs": len(bike_arcs),
                  "walk_nodes_in_largest_component": in_component(walk_arcs, walk_ok),
                  "bike_nodes_in_largest_component": in_component(bike_arcs, bike_ok)},
        "lts": {
            "share_of_city_bike_length": lts_shares(city_edges),
            "share_of_city_street_length": lts_shares(streets),
            "share_city_bike_length_rough": round(float(city_edges.len_m[city_edges.rough].sum()
                                                        / city_edges.len_m.sum()), 4),
            "share_bike_edges_city_matched": round(float(edges.loc[edges.bike, "city_class"].notna().mean()), 4),
            "share_street_length_default_speed": round(float((streets.len_m * street_default).sum()
                                                             / streets.len_m.sum()), 4),
        },
        "grid": {"cells_demand_area": len(cells), "cells_in_city": len(in_city),
                 "population_demand_area": round(float(cells.population.sum())),
                 "population_city": round(float(in_city.population.sum())),
                 "zensus_population_in_bbox": int(zc.population.sum()),
                 "cells_city_with_population": int((in_city.population > 0).sum()),
                 "cells_without_bike_node": int((cells.bike_node < 0).sum()),
                 "population_without_bike_node": round(float(cells.loc[cells.bike_node < 0, "population"].sum())),
                 "median_bike_snap_m_populated": round(float(cells.loc[cells.population > 0, "bike_snap_m"].median()), 1)},
        "od": {"bike_pairs": len(bod), "bike_max_plain_m": max_plain,
               "walk_pairs": len(wod), "walk_max_m": round(sp["walk"]["high"] * 1000 / 60 * wa["high"], 1)},
        "route_check": check,
        "residents_with_osm_bike_parking_within_walk": {
            "max_m": net["parking_walk_m"],
            **share_with_parking_nearby(cells, wod, gpd.read_parquet(paths.PROCESSED / "supply_h3.parquet")
                                        .set_index("h3").bike_parking_n, net["parking_walk_m"]),
        },
    }
    (paths.TABLES / "network_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    print(json.dumps(run(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Stage 4, step 2: candidate locations for parking zones.

Run:  python -m bikezones.features.candidates      (= make candidates; needs make network and make demand)

Points come from five sources (config/candidates.yaml, in merge priority): existing bike parking, bus stop
platforms, pedestrian streets, on-street and ground-level car parking, and the centre of every cell of the
optimisation area. A point is kept if it lies in the optimisation area, outside the plant site, within
`candidates.max_walk_snap_m` of the walk graph and within `lts.max_distance_to_lts2_m` (mode) of a bike edge
with LTS <= 2. Points with access=customers are kept apart (needs_owner_consent) for a stage 7 run.

Merge: greedy, in priority order. A point within `candidates.merge_radius_m` of an already kept point is merged
into the nearest kept point; otherwise it is kept. Public points come before owner-consent points, so an
owner-consent point never absorbs a public one. Kept candidates are therefore more than the radius apart.

Outputs
  data/processed/candidates.parquet        kept candidates (EPSG of the study area)
  data/interim/candidate_points.parquet    every source point: kept / merged / excluded and why
  reports/tables/candidates_summary.json
  reports/figures/04_candidates.png
"""

from __future__ import annotations

import json
import sys
from typing import Any, Mapping

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from bikezones.data.layers import read_layer
from bikezones.features import grid as hgrid
from bikezones.features import network as net
from bikezones.features.audit import districts_with_group
from bikezones.utils import paths
from bikezones.utils.params import load_params, load_study_area, load_yaml

POINT_COLS = ["source", "point_id", "access_class", "capacity", "geometry"]


# ---------- pure helpers (tested) ----------

def access_class(access: pd.Series, rules: dict[str, list[str]]) -> pd.Series:
    """'public' (missing or listed public), 'owner_consent', or 'excluded'."""
    a = access.astype("string")
    out = pd.Series("excluded", index=access.index, dtype=object)
    out[a.isna() | a.isin(rules["public"])] = "public"
    out[a.isin(rules["owner_consent"])] = "owner_consent"
    return out


def tag_filter(df: pd.DataFrame, rule: dict[str, Any]) -> pd.Series:
    """True for rows that pass the source's `keep` / `exclude` tag rules."""
    ok = pd.Series(True, index=df.index)
    for tag, values in (rule.get("keep") or {}).items():
        ok &= df.get(tag, pd.Series(pd.NA, index=df.index)).isin(values)
    for tag, values in (rule.get("exclude") or {}).items():
        ok &= ~df.get(tag, pd.Series(pd.NA, index=df.index)).isin(values)
    return ok


def to_capacity(values: pd.Series) -> pd.Series:
    """OSM capacity tag as a number; missing or non-numeric -> NaN."""
    return pd.to_numeric(values, errors="coerce")


def merge_order(points: pd.DataFrame, priority: list[str]) -> np.ndarray:
    """Row positions in merge order: public first, then source priority, larger capacity, closer to LTS<=2, id."""
    key = pd.DataFrame({
        "consent": (points.access_class == "owner_consent").to_numpy(),
        "prio": points.source.map({s: i for i, s in enumerate(priority)}).to_numpy(),
        "cap": -points.capacity.fillna(-1).to_numpy(float),
        "lts2": points.dist_lts2_m.to_numpy(float),
        "id": points.point_id.astype(str).to_numpy(),
    })
    return key.sort_values(["consent", "prio", "cap", "lts2", "id"], kind="stable").index.to_numpy()


def greedy_merge(xy: np.ndarray, radius: float) -> np.ndarray:
    """Points in priority order. Returns for each point the position of the kept point it belongs to (itself if kept)."""
    n = len(xy)
    head = np.full(n, -1)
    if n == 0:
        return head
    tree = cKDTree(xy)
    for i in range(n):
        near = [j for j in tree.query_ball_point(xy[i], radius) if j < i and head[j] == j]
        if near:
            d = np.hypot(*(xy[near] - xy[i]).T)
            head[i] = near[int(np.argmin(d))]
        else:
            head[i] = i
    return head


def merge_points(points: gpd.GeoDataFrame, priority: list[str], radius: float) -> tuple[gpd.GeoDataFrame, pd.Series]:
    """Merge eligible points. Returns kept candidates and, per input row, the candidate id it ends up in."""
    order = merge_order(points, priority)
    p = points.iloc[order].reset_index()
    head = greedy_merge(np.c_[p.geometry.x, p.geometry.y], radius)
    p["cand"] = head
    kept = p[p.cand == p.index].copy()
    kept["cand_id"] = [f"c{k:04d}" for k in range(len(kept))]
    cid = pd.Series(kept.cand_id.to_numpy(), index=kept.index)
    p["cand_id"] = cid.reindex(p.cand).to_numpy()

    public = p[p.access_class == "public"]
    bp = public[public.source == "bike_parking"]
    agg = pd.DataFrame({
        "sources": p.groupby("cand_id").source.agg(lambda s: ";".join(dict.fromkeys(s))),
        "n_points": p.groupby("cand_id").size(),
        "n_bike_parking": bp.groupby("cand_id").size(),
        "existing_capacity": bp.groupby("cand_id").capacity.sum(min_count=1),
        "n_bike_parking_capacity_missing": bp.capacity.isna().groupby(bp.cand_id).sum(),
    })
    out = kept.set_index("cand_id").drop(columns=["cand", "index"]).join(agg)
    for c in ("n_bike_parking", "n_bike_parking_capacity_missing"):
        out[c] = out[c].fillna(0).astype(int)
    out["needs_owner_consent"] = out.access_class == "owner_consent"
    out = gpd.GeoDataFrame(out.reset_index(), geometry="geometry", crs=points.crs)
    origin = pd.Series(p.cand_id.to_numpy(), index=p["index"].to_numpy())
    return out, origin


HEX_MEAN_RADIUS = 1 / 3 + np.log(3) / 4   # mean distance from the centre of a regular hexagon, in circumradii


def cell_mean_radius(area_m2: np.ndarray) -> np.ndarray:
    """Mean distance (m) from a random point of a regular hexagon of this area to its centre."""
    circumradius = np.sqrt(2 * np.asarray(area_m2, float) / (3 * np.sqrt(3)))
    return HEX_MEAN_RADIUS * circumradius


def effective_distance(d_net: np.ndarray, r_mean: np.ndarray) -> np.ndarray:
    """Walk distance from the people of a cell to a zone: network distance from the cell centre combined with the
    spread of people inside the cell. r_mean at d_net = 0, ~d_net when far."""
    return np.hypot(d_net, r_mean)


def cell_candidate_walk(mat, cell_node: np.ndarray, cell_id: np.ndarray, cell_r: np.ndarray, cand_node: np.ndarray,
                        cand_snap: np.ndarray, cand_id: np.ndarray, max_m: float, batch: int = 200) -> pd.DataFrame:
    """Pairs (cell, candidate) with network distance <= max_m: Dijkstra from each candidate node on the undirected
    walk graph `mat`, plus the straight link from the candidate point to its node."""
    has = cell_node >= 0
    targets = np.unique(cell_node[has])
    pos = pd.Series(np.arange(len(targets)), index=targets)
    src = np.unique(cand_node)
    parts = []
    for s0 in range(0, len(src), batch):
        s = src[s0:s0 + batch]
        dist = dijkstra(mat, directed=False, indices=s, limit=max_m)[:, targets]
        i, j = np.nonzero(np.isfinite(dist))
        parts.append(pd.DataFrame({"cand_node": s[i], "cell_node": targets[j], "d_node": dist[i, j]}))
    nd = pd.concat(parts, ignore_index=True)
    cands = pd.DataFrame({"cand_id": cand_id, "cand_node": cand_node, "cand_snap": cand_snap})
    cells = pd.DataFrame({"cell_id": cell_id[has], "cell_node": cell_node[has], "r": cell_r[has]})
    out = nd.merge(cands, on="cand_node").merge(cells, on="cell_node")
    out["dist_net_m"] = out.d_node + out.cand_snap
    out = out[out.dist_net_m <= max_m]
    out["dist_m"] = effective_distance(out.dist_net_m.to_numpy(), out.r.to_numpy())
    out = out[["cell_id", "cand_id", "dist_net_m", "dist_m"]].sort_values(["cell_id", "dist_m"], ignore_index=True)
    return out.astype({"cell_id": "int32", "dist_net_m": "float32", "dist_m": "float32"})


def min_pair_distance(gdf: gpd.GeoDataFrame) -> float:
    if len(gdf) < 2:
        return float("inf")
    d, _ = cKDTree(np.c_[gdf.geometry.x, gdf.geometry.y]).query(np.c_[gdf.geometry.x, gdf.geometry.y], k=2)
    return float(d[:, 1].min())


# ---------- inputs ----------

def layer_points(name: str, layer: str, rule: dict[str, Any], access_rules: dict[str, list[str]],
                 crs: str) -> gpd.GeoDataFrame:
    g = read_layer(layer).to_crs(crs)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    g["geometry"] = g.geometry.representative_point()
    out = gpd.GeoDataFrame({
        "source": name,
        "point_id": f"{name}:" + g["_id"].astype(str),
        "access_class": access_class(g.get("access", pd.Series(pd.NA, index=g.index)), access_rules),
        "capacity": to_capacity(g["capacity"]) if name == "bike_parking" and "capacity" in g else np.nan,
        "tag_ok": tag_filter(g, rule),
    }, geometry=g.geometry.to_numpy(), crs=crs)
    return out


def pedestrian_points(edges: gpd.GeoDataFrame, highways: list[str], crs: str) -> gpd.GeoDataFrame:
    hw = edges.highway.apply(lambda v: v if isinstance(v, list) else [v])
    e = edges[edges.walk & hw.apply(lambda v: any(h in highways for h in v))]
    key = [f"pedestrian:{min(a, b)}-{max(a, b)}" for a, b in zip(e.u, e.v)]
    e = e.assign(point_id=key).drop_duplicates("point_id")
    return gpd.GeoDataFrame({"source": "pedestrian", "point_id": e.point_id.to_numpy(), "access_class": "public",
                             "capacity": np.nan, "tag_ok": True},
                            geometry=e.geometry.interpolate(0.5, normalized=True).to_numpy(), crs=crs)


def nearest_node_in_cell(cell_h3: pd.Series, centre_xy: np.ndarray, node_h3: pd.Series,
                         node_xy: np.ndarray) -> np.ndarray:
    """Per cell, position of the node inside the same cell closest to the cell centre; -1 if the cell has none."""
    by_cell = pd.Series(np.arange(len(node_h3))).groupby(node_h3.to_numpy()).apply(np.asarray)
    out = np.full(len(cell_h3), -1)
    for k, (h, xy) in enumerate(zip(cell_h3, centre_xy)):
        idx = by_cell.get(h)
        if idx is not None and len(idx):
            out[k] = idx[np.argmin(np.hypot(*(node_xy[idx] - xy).T))]
    return out


def cell_points(cells: gpd.GeoDataFrame, node_h3: pd.Series, node_xy: np.ndarray, crs: str) -> gpd.GeoDataFrame:
    """Centre of every optimisation cell, moved to the closest walk node inside the cell."""
    c = cells[cells.in_opt_area]
    cen = c.geometry.centroid
    k = nearest_node_in_cell(c.h3, np.c_[cen.x, cen.y], node_h3, node_xy)
    has = k >= 0
    return gpd.GeoDataFrame({"source": "cell_centre", "point_id": "cell_centre:" + c["id"].astype(str)[has],
                             "access_class": "public", "capacity": np.nan, "tag_ok": True},
                            geometry=gpd.points_from_xy(node_xy[k[has], 0], node_xy[k[has], 1]), crs=crs)


# ---------- run ----------

def exclusion_reason(p: pd.DataFrame, snap_max: float, lts2_max: float) -> pd.Series:
    """First failed filter per point, '' if eligible."""
    checks = [
        ("outside_opt_area", ~p.in_opt_area),
        ("plant_site", p.in_plant),
        ("access", p.access_class == "excluded"),
        ("tag", ~p.tag_ok.astype(bool)),
        ("no_walk_node", p.walk_snap_m > snap_max),
        ("far_from_lts2", p.dist_lts2_m > lts2_max),
    ]
    reason = pd.Series("", index=p.index, dtype=object)
    for name, mask in reversed(checks):
        reason[mask.to_numpy()] = name
    return reason


def write_figure(cands: gpd.GeoDataFrame, districts: gpd.GeoDataFrame, opt_outline, priority: list[str], path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = dict(zip(priority, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#a6a6a6"]))
    fig, ax = plt.subplots(figsize=(9, 9))
    districts.boundary.plot(ax=ax, color="#dddddd", linewidth=0.5)
    gpd.GeoSeries([opt_outline], crs=districts.crs).boundary.plot(ax=ax, color="black", linewidth=0.6)
    main = cands[~cands.needs_owner_consent]
    for s in reversed(priority):
        part = main[main.source == s]
        part.plot(ax=ax, color=colours[s], markersize=4, label=f"{s} ({len(part)})")
    cons = cands[cands.needs_owner_consent]
    cons.plot(ax=ax, facecolor="none", edgecolor="black", markersize=10, linewidth=0.5,
              label=f"needs owner consent ({len(cons)}, not in main run)")
    ax.legend(loc="lower left", fontsize=8, markerscale=2)
    ax.set_title("Candidate zone locations by source (after merge), optimisation area outlined", fontsize=10)
    ax.set_axis_off()
    fig.text(0.01, 0.01, "Data: © OpenStreetMap contributors (ODbL); Stadt Wolfsburg (2026) dl-de/by-2-0",
             fontsize=7, color="#555555")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def walk_graph(crs):
    """Stage 2 edges and nodes, node coordinates, deduplicated undirected walk arcs and the largest walk component."""
    nodes, edges = net.classified_edges(crs)
    node_idx = pd.Series(np.arange(len(nodes)), index=nodes.index)
    node_xy = np.c_[nodes.geometry.x, nodes.geometry.y]
    u, v = node_idx.loc[edges.u].to_numpy(), node_idx.loc[edges.v].to_numpy()
    w = edges.walk.to_numpy()
    length = edges.length.to_numpy(float)
    walk_arcs = net.dedupe_arcs(np.r_[u[w], v[w]], np.r_[v[w], u[w]], np.r_[length[w], length[w]])
    walk_ok = net.largest_component(walk_arcs, len(nodes), directed=False)
    return nodes, edges, node_xy, walk_arcs, walk_ok


def cell_walk_setup(cells: gpd.GeoDataFrame, node_xy: np.ndarray, walk_ok: np.ndarray,
                    params: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    """Walk node of each cell centre, mean radius of each cell and the longest walk kept (high speed x high t_max)."""
    sp_high = params["speeds_kmh"]["walk"]["high"] * 1000 / 60
    walk_max_m = sp_high * params["access"]["max_walk_min"]["high"]
    cell_node, _ = net.snap(cells.geometry.centroid, node_xy, walk_ok, params["network"]["max_snap_m"])
    return cell_node, cell_mean_radius(cells.geometry.area.to_numpy()), walk_max_m


def run() -> dict[str, Any]:
    params, area = load_params(), load_study_area()
    crs, res = area["crs_metric"], area["grid"]["h3_resolution"]
    cfg = load_yaml(paths.CONFIG / "candidates.yaml")
    pc = params["candidates"]
    radius, snap_max = pc["merge_radius_m"], pc["max_walk_snap_m"]
    lts2_max = params["lts"]["max_distance_to_lts2_m"]["mode"]
    priority = list(cfg["sources"])

    cells = gpd.read_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet").to_crs(crs)
    districts = districts_with_group(crs)
    plant = districts[districts.district == params["jobs"]["plant_district"]].union_all()

    nodes, edges, node_xy, walk_arcs, walk_ok = walk_graph(crs)

    parts = []
    for name, rule in cfg["sources"].items():
        rule = rule or {}
        if "layer" in rule:
            parts.append(layer_points(name, rule["layer"], rule, cfg["access"], crs))
        elif "graph_highway" in rule:
            parts.append(pedestrian_points(edges, rule["graph_highway"], crs))
        else:
            ok = np.flatnonzero(walk_ok)
            node_h3 = hgrid.point_cells(nodes.iloc[ok], res).reset_index(drop=True)
            parts.append(cell_points(cells, node_h3, node_xy[ok], crs))
    pts = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=crs)

    pts["h3"] = hgrid.point_cells(pts, res)
    cell = cells.set_index("h3")
    pts["cell_id"] = cell["id"].reindex(pts.h3).to_numpy()
    pts["in_opt_area"] = cell["in_opt_area"].reindex(pts.h3).fillna(False).astype(bool).to_numpy()
    pts["in_plant"] = pts.geometry.within(plant)
    pts["walk_node"], pts["walk_snap_m"] = net.snap(pts.geometry, node_xy, walk_ok, np.inf)
    low = edges[edges.bike & (edges.lts <= 2)][["geometry"]]
    near = gpd.sjoin_nearest(pts[["geometry"]], low, distance_col="d")
    pts["dist_lts2_m"] = near[~near.index.duplicated()].d.reindex(pts.index).to_numpy()
    pts["excluded"] = exclusion_reason(pts, snap_max, lts2_max)

    eligible = pts[pts.excluded == ""]
    cands, origin = merge_points(eligible, priority, radius)
    pts["cand_id"] = origin.reindex(pts.index)
    pts["status"] = np.where(pts.excluded != "", "excluded",
                             np.where(pts.point_id.isin(cands.point_id), "kept", "merged"))
    cands = gpd.sjoin(cands, districts[["district", "area_group", "geometry"]], how="left", predicate="within")
    cands = cands.drop(columns="index_right").drop_duplicates("cand_id")
    cands = cands.drop(columns=["tag_ok", "in_opt_area", "in_plant", "excluded"], errors="ignore")

    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    paths.INTERIM.mkdir(parents=True, exist_ok=True)
    cands.to_parquet(paths.PROCESSED / "candidates.parquet")
    pts.to_parquet(paths.INTERIM / "candidate_points.parquet")
    opt_outline = cells[cells.in_opt_area].union_all()
    write_figure(cands, districts, opt_outline, priority, paths.FIGURES / "04_candidates.png")

    # walk distances cell -> candidate (all cells of the demand area: a trip end outside the city may use a zone inside)
    cell_node, cell_r, walk_max_m = cell_walk_setup(cells, node_xy, walk_ok, params)
    wcc = cell_candidate_walk(net.arcs_matrix(walk_arcs, len(nodes)), cell_node, cells["id"].to_numpy(), cell_r,
                              cands.walk_node.to_numpy(), cands.walk_snap_m.to_numpy(), cands.cand_id.to_numpy(),
                              walk_max_m)
    wcc.to_parquet(paths.INTERIM / "walk_cell_candidate.parquet", index=False)

    main = cands[~cands.needs_owner_consent]
    opt_ids = set(cells.id[cells.in_opt_area])
    wm = wcc[wcc.cand_id.isin(main.cand_id) & wcc.cell_id.isin(opt_ids)]
    t_mode = wm.groupby("cell_id").dist_m.min() / (params["speeds_kmh"]["walk"]["mode"] * 1000 / 60)
    t_mode = t_mode.reindex(sorted(opt_ids))
    summary = {
        "merge_radius_m": radius, "max_walk_snap_m": snap_max, "max_distance_to_lts2_m": lts2_max,
        # car parking is one layer split into two sources by tag, so count points after the tag split
        "points_by_source": pts[pts.tag_ok.astype(bool)].source.value_counts().reindex(priority).fillna(0).astype(int).to_dict(),
        "excluded_by_reason": pts.excluded[pts.tag_ok.astype(bool) & (pts.excluded != "")].value_counts().astype(int).to_dict(),
        "excluded_by_tag_rule": int(pts.assign(raw=pts.point_id.str.split(":", n=1).str[1], layer=pts.source.str[:11])
                                    .groupby(["layer", "raw"]).tag_ok.any().eq(False).sum()),
        "eligible_points": int(len(eligible)),
        "candidates_main": int(len(main)),
        "candidates_owner_consent": int(cands.needs_owner_consent.sum()),
        "candidates_main_by_source": main.source.value_counts().reindex(priority).fillna(0).astype(int).to_dict(),
        "candidates_main_by_area_group": main.area_group.value_counts().astype(int).to_dict(),
        "candidates_main_with_bike_parking": int((main.n_bike_parking > 0).sum()),
        "existing_capacity_in_main": float(main.existing_capacity.sum()),
        "opt_cells": int(cells.in_opt_area.sum()),
        "opt_cells_with_candidate": int(main.cell_id.nunique()),
        "min_distance_between_candidates_m": round(min_pair_distance(cands), 1),
        "median_walk_snap_m": round(float(main.walk_snap_m.median()), 1),
        "walk": {
            "max_network_m": round(walk_max_m, 1),
            "cell_mean_radius_m_median": round(float(np.median(cell_r)), 1),
            "pairs": int(len(wcc)),
            "cells_with_pairs": int(wcc.cell_id.nunique()),
            "opt_cells_nearest_candidate_min_mode_speed": {
                "median": round(float(t_mode.median()), 2),
                "p90": round(float(t_mode.quantile(0.9)), 2),
                "none_within_reach": int(t_mode.isna().sum()),
            },
            "candidates_per_opt_cell_within_max_median": float(wm.groupby("cell_id").size().median()),
        },
    }
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    (paths.TABLES / "candidates_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    print(json.dumps(run(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

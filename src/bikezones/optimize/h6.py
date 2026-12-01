"""Stage 6 step 5: H6, plans with and without the LTS candidate filter.

The LTS constraint of H6 is the stage 4 candidate filter: a candidate must lie within `lts.max_distance_to_lts2_m`
(mode) of a bike edge with LTS <= 2. Without it, the filter and the merge are rebuilt in memory with no LTS limit.
The main candidates must survive unchanged (same kept points, same members); the points the filter dropped become
extra candidates, appended after the main ones, with walk distances from the stage 4 function. Nothing in data/ is
written.

For each scenario and N, two plans built the same way: logit greedy + local search (optimize.logit_search, capacity
rule from params), on the main candidates ("lts") and on main + extra ("no_lts"). Measures:
  overlap   share of the zones of the "lts" plan matched one-to-one to a zone of the "no_lts" plan in the same or an
            adjacent H3 cell (the H5 matching);
  new       extra candidates in the "no_lts" plan;
  D, D_net  of both plans (full demand, zones sized by their own loads).
Rule: rejected if the overlap is >= 90% at every N in every scenario.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from bikezones.optimize.compare import _vals, overlap_share
from bikezones.optimize.logit_search import LogitSearch
from bikezones.optimize.scenarios import ScenarioEvaluator

SCENARIOS = ("P10", "P50", "P90")
H6_OVERLAP_MIN = 0.9   # H6 rule: rejected if the sets overlap at least this much
PLAN_LTS, PLAN_NO_LTS = "lts", "no_lts"


# --- candidates without the filter ---

def added_heads(old_head: Mapping[str, str], new_head: Mapping[str, str]) -> list[str]:
    """Kept points (heads) of the rebuilt merge that are new. `old_head` / `new_head`: point id -> point id of the
    candidate it ends up in, for every eligible point. Raises if a main candidate disappears or any point that was
    eligible before ends up in a different candidate (then the two candidate sets are not nested)."""
    moved = [p for p, h in old_head.items() if new_head.get(p) != h]
    if moved:
        raise RuntimeError(f"rebuilt merge changes {len(moved)} existing points, e.g. {moved[:5]}")
    old_kept = set(old_head.values())
    return sorted(h for h in set(new_head.values()) if h not in old_kept)


def extra_candidates(params: Mapping[str, Any]):
    """Candidates the LTS filter removed, as a frame like candidates.parquet (ids 'x0000', ...), with their walk
    distances to cells (like walk_cell_candidate.parquet)."""
    import geopandas as gpd

    from bikezones.features import candidates as FC
    from bikezones.features import network as net
    from bikezones.utils import paths
    from bikezones.utils.params import load_study_area, load_yaml
    area = load_study_area()
    crs = area["crs_metric"]
    pc = params["candidates"]
    priority = list(load_yaml(paths.CONFIG / "candidates.yaml")["sources"])
    pts = gpd.read_parquet(paths.INTERIM / "candidate_points.parquet").to_crs(crs)
    old = gpd.read_parquet(paths.PROCESSED / "candidates.parquet")
    head_of_cand = dict(zip(old.cand_id, old.point_id))
    was = pts[pts.excluded == ""]
    old_head = dict(zip(was.point_id, was.cand_id.map(head_of_cand)))

    reason = FC.exclusion_reason(pts, pc["max_walk_snap_m"], np.inf)
    elig = pts[(reason == "").to_numpy()].drop(columns=["cand_id", "status", "excluded"])
    cands, origin = FC.merge_points(elig, priority, pc["merge_radius_m"])
    head_new = dict(zip(cands.cand_id, cands.point_id))
    new_head = dict(zip(elig.point_id, origin.reindex(elig.index).map(head_new)))
    heads = added_heads(old_head, new_head)
    extra = cands[cands.point_id.isin(heads) & ~cands.needs_owner_consent].sort_values("point_id").copy()
    extra["cand_id"] = [f"x{k:04d}" for k in range(len(extra))]

    cells = gpd.read_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet").to_crs(crs)
    nodes, _, node_xy, walk_arcs, walk_ok = FC.walk_graph(crs)
    cell_node, cell_r, walk_max_m = FC.cell_walk_setup(cells, node_xy, walk_ok, params)
    wcc = FC.cell_candidate_walk(net.arcs_matrix(walk_arcs, len(nodes)), cell_node, cells["id"].to_numpy(), cell_r,
                                 extra.walk_node.to_numpy(), extra.walk_snap_m.to_numpy(), extra.cand_id.to_numpy(),
                                 walk_max_m) if len(extra) else None
    info = {"dropped_by_filter": int((pts.excluded == "far_from_lts2").sum()), "extra_candidates": len(extra),
            "extra": extra[["cand_id", "point_id", "source", "h3", "dist_lts2_m"]]
            .assign(dist_lts2_m=lambda d: d.dist_lts2_m.round(1)).to_dict("records")}
    return extra, wcc, info


# --- paired plans ---

def paired_plans(W: sparse.spmatrix, exp_v0: float, T: sparse.spmatrix, A: np.ndarray, R: np.ndarray,
                 m_star: Mapping[str, float], spaces: Mapping[str, int], n_base: int, zone_counts: Sequence[int],
                 rule: str = "loss", checked_moves: int = 5) -> dict[int, dict[str, list[int]]]:
    """Greedy + local search on the first n_base candidates (PLAN_LTS) and on all of them (PLAN_NO_LTS).
    Returns {N: {plan: open candidate indices (into W's columns)}}."""
    W = sparse.csr_matrix(W)
    out: dict[int, dict[str, list[int]]] = {int(n): {} for n in zone_counts}
    for plan, Wp in ((PLAN_LTS, W[:, :n_base]), (PLAN_NO_LTS, W)):
        ev = ScenarioEvaluator(Wp, exp_v0, T, A, R)
        search = LogitSearch(Wp, exp_v0, T, A, m_star, rule=rule, evaluator=ev, spaces=spaces,
                             checked_moves=checked_moves)
        order = search.greedy(max(out))
        for n, row in out.items():
            row[plan] = [int(s) for s in search.run(order[:n]).cands]
    return out


# --- run ---

def run_scenario(scenario: str, params: Mapping[str, Any], model, dem, occ: pd.DataFrame, n_base: int,
                 cell_of: Mapping[str, str], neighbours: Mapping[str, set[str]]) -> tuple[dict[str, Any], list[dict]]:
    import json

    from bikezones.optimize.scenarios import evaluator_for
    from bikezones.utils import paths
    opt, spaces = params["optimisation"], params["capacity"]["size_classes_spaces"]
    zone_counts = sorted(int(n) for n in opt["zone_counts"])
    summ_cap = json.loads((paths.TABLES / "capacity_summary.json").read_text(encoding="utf-8"))
    m_star = summ_cap["cases"][f"{scenario}/mode"]["m_star"]
    ev = evaluator_for(model, dem, occ, scenario)
    ids = np.asarray(model.cands)
    t0 = time.perf_counter()
    plans = paired_plans(model.W, model.p.exp_v0, dem.T, ev.occ, ev.arr, m_star, spaces, n_base, zone_counts,
                         rule=opt.get("capacity_rule", "hard"),
                         checked_moves=int(opt.get("search_loss_checked_moves", 5)))
    seconds = round(time.perf_counter() - t0, 1)
    per_n, rows = [], []
    for n in zone_counts:
        rec: dict[str, Any] = {"n_zones": n}
        cells = {}
        for plan, open_ in plans[n].items():
            r = ev.evaluate_sized(open_, m_star, spaces)
            rec[plan] = {**_vals({**r, "D_pt": float("nan")}, dem.total), "zones": len(open_)}
            rec[plan].pop("D_pt")
            cells[plan] = [cell_of[c] for c in ids[open_]]
            rows += [{"scenario": scenario, "n_zones": n, "plan": plan, "cand_id": c, "size": k,
                      "load_max_mean": float(v)} for c, k, v in zip(ids[open_], r["sizes"], r["load_max"])]
        ov = overlap_share(cells[PLAN_LTS], cells[PLAN_NO_LTS], neighbours)
        rec.update({"overlap": round(ov, 4), "identical": set(plans[n][PLAN_LTS]) == set(plans[n][PLAN_NO_LTS]),
                    "new_in_plan": int(sum(s >= n_base for s in plans[n][PLAN_NO_LTS])),
                    "D_diff_pp": round(100 * (rec[PLAN_NO_LTS]["D"] - rec[PLAN_LTS]["D"]) / dem.total, 3),
                    "D_net_diff": round(rec[PLAN_NO_LTS]["D_net"] - rec[PLAN_LTS]["D_net"], 3),
                    "overlap_at_least_90": bool(ov >= H6_OVERLAP_MIN)})
        per_n.append(rec)
        print(json.dumps({"scenario": scenario, "n_zones": n, "overlap": rec["overlap"],
                          "identical": rec["identical"], "new_in_plan": rec["new_in_plan"],
                          "D_diff_pp": rec["D_diff_pp"]}), flush=True)
    below = [r["n_zones"] for r in per_n if not r["overlap_at_least_90"]]
    return {"scenario": scenario, "total_trips": round(dem.total, 3), "seconds": seconds, "per_n": per_n,
            "n_below_90": below, "all_n_at_least_90": not below}, rows


def verdict(summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """H6 rule over the scenarios present: rejected only if every N of every scenario overlaps >= 90%."""
    below = {s: list(v["n_below_90"]) for s, v in summaries.items() if s in SCENARIOS and v["n_below_90"]}
    done = sorted(s for s in summaries if s in SCENARIOS)
    return {"scenarios": done, "complete": done == sorted(SCENARIOS), "below_90": below,
            "h6_rejected_by_rule": not below}


def write_outputs(folder, scenario: str, rows: pd.DataFrame, summary: Mapping[str, Any],
                  candidates_info: Mapping[str, Any]) -> None:
    """One scenario's plans and summary, keeping the other scenarios already in the files."""
    import json
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plans_path, summary_path = folder / "h6_plans.parquet", folder / "h6_summary.json"
    if plans_path.exists():
        old = pd.read_parquet(plans_path)
        rows = pd.concat([old[old["scenario"] != scenario], rows], ignore_index=True)
    rows.to_parquet(plans_path, index=False)
    alls: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    alls[scenario] = dict(summary)
    alls["candidates"] = dict(candidates_info)
    alls["verdict"] = verdict(alls)
    summary_path.write_text(json.dumps(alls, indent=2), encoding="utf-8")


def run(scenarios: Sequence[str] = SCENARIOS, write: bool = True) -> dict[str, Any]:
    import json

    from bikezones.features.grid import neighbours as h3_neighbours
    from bikezones.models import choice as CH
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    t0 = time.perf_counter()
    cells, main, base, demands = CH.load_inputs(params)
    extra, wcc, info = extra_candidates(params)
    walk = pd.read_parquet(paths.INTERIM / "walk_cell_candidate.parquet")
    if wcc is not None:
        walk = pd.concat([walk, wcc], ignore_index=True)
    model = CH.ChoiceModel(walk, cells["id"], list(main.cand_id) + list(extra.cand_id),
                           CH.AccessParams.from_params(params))
    n_base = len(main)
    if (model.W[:, :n_base] != base.W).nnz:
        raise RuntimeError("walk weights of the main candidates changed when the extra ones were added")
    for d in demands.values():                       # demand is indexed by the same cells
        if not d.T.shape[0] == model.W.shape[0]:
            raise RuntimeError("demand and choice model cells differ")
    cell_of = {**dict(zip(main.cand_id, main.h3)), **dict(zip(extra.cand_id, extra.h3))}
    nb = {k: set(v) for k, v in h3_neighbours(sorted(set(cell_of.values()))).items()}
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    print(json.dumps({"main": n_base, **{k: v for k, v in info.items()},
                      "setup_s": round(time.perf_counter() - t0, 1)}, default=str), flush=True)
    out: dict[str, Any] = {"candidates": info}
    for s in scenarios:
        summ, rows = run_scenario(s, params, model, demands[s], occ, n_base, cell_of, nb)
        out[s] = summ
        if write:
            write_outputs(paths.TABLES, s, pd.DataFrame(rows), summ, info)
    out["verdict"] = verdict(out)
    print(json.dumps({"verdict": out["verdict"]}), flush=True)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bikezones.optimize.h6")
    ap.add_argument("--scenario", action="append", choices=SCENARIOS, help="default: all three")
    ap.add_argument("--no-write", action="store_true", help="trial run, writes nothing")
    a = ap.parse_args(argv)
    run(a.scenario or SCENARIOS, write=not a.no_write)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

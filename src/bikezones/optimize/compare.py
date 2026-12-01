"""Stage 6 step 4: comparisons of the siting plans (greedy, point model, zones at
today's bike parking).

All plans are scored as the siting plans are (optimize/scenarios.py, full demand of the scenario, mu = 0):
  D      = sum_ij T_ij a_i a_j                    logit pair coverage, depends on the zone locations only
  D_net  = D - Erlang B losses                    zones sized by their own peak load (S / M / L / over)
  D_pt   = sum_i O_i a_i                          point coverage, O_i = departures of cell i

1. Greedy without capacity: optimize.logit_search.LogitSearch.greedy (largest gain in D, no capacity check, no
   local search; nested in N). Reported: D (its promise), D_net, and the gap to the final plan of the same N.
2. Point model (H2): MILP
       max sum_i O_i u_i   s.t.  u_i <= sum_s p_is x_s,  0 <= u_i <= 1,  sum_s x_s <= N,  x_s in {0, 1}
   with p_is the single-zone access of the pair MILP (optimize/facility.py), no pair block, no capacity. Start plan:
   point greedy (nested in N), completed with u = min(1, P x). MIP gap recorded ("optimal" only at gap 0).
   Compared with the pair MILP plan (like with like: the H2 test) and with the final pair plan. Measures: share of
   point zones matched one-to-one to a pair zone in the same or an adjacent H3 cell (the H5 matching), and the
   overstatement D_pt / D - 1 of the point plan. The H2 rejection rule: overlap >= 80% and
   overstatement < 10%.
3. Zones at today's bike parking (H3): the main-set candidates with OSM bike parking as a fixed plan vs our final
   plan with the same number of zones. Metric D (location only; the capacity of today's racks is not used, because
   the spaces free of private bikes are not known from open data). D_net with sizes from own loads is a check.
   Zone equivalent: the N on our final D curve with the same D (linear interpolation, (0, 0) as first point).
   H3 rejection rule: difference below 5 pp of all trips.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint

from bikezones.optimize.facility import GAP_ZERO, _highs
from bikezones.optimize.scenarios import ScenarioEvaluator, match_count

SCENARIOS = ("P10", "P50", "P90")
H2_OVERLAP_MAX = 0.8      # H2 rule: rejected if the zone sets overlap at least this much ...
H2_OVERSTATE_MIN = 0.10   # ... and the point model overstates D by less than this
H3_PP_MIN = 5.0           # H3 rule: rejected if the difference is below this, in pp of all trips


# --- point model ---

def point_greedy(P: sparse.spmatrix, O: np.ndarray, n_zones: int) -> list[int]:
    """Greedy on the linear point objective sum_i O_i min(1, sum_s p_is x_s). Candidates in the order opened
    (nested in N); stops early when no candidate gains. Ties: lowest index."""
    Pc = sparse.csc_matrix(P)
    C = Pc.tocoo()
    O = np.asarray(O, float)
    u = np.zeros(Pc.shape[0])
    chosen: list[int] = []
    is_open = np.zeros(Pc.shape[1], bool)
    while len(chosen) < n_zones:
        gain = O[C.row] * (np.minimum(1.0, u[C.row] + C.data) - u[C.row])
        g = np.bincount(C.col, weights=gain, minlength=Pc.shape[1])
        g[is_open] = -np.inf
        s = int(np.argmax(g))
        if not g[s] > 1e-12:
            break
        chosen.append(s)
        is_open[s] = True
        u = np.minimum(1.0, u + Pc[:, s].toarray().ravel())
    return chosen


def solve_point(P: sparse.spmatrix, O: np.ndarray, n_zones: int, time_limit: float | None = None,
                mip_rel_gap: float = 0.0, start: Sequence[int] | None = None) -> dict[str, Any]:
    """Point-coverage MILP (module docstring). Returns open candidates, objective, dual bound, gap, status."""
    P = sparse.csr_matrix(P)
    O = np.asarray(O, float)
    _, nc = P.shape
    cells = np.flatnonzero((O > 0) & (np.asarray(P.sum(axis=1)).ravel() > 0))   # other cells add nothing
    Pk = P[cells]
    m = len(cells)
    # columns: x (nc), u (m);  rows: u_i - sum_s p_is x_s <= 0 (m),  sum_s x_s <= N (1)
    rows = sparse.vstack([sparse.hstack([-Pk, sparse.identity(m)]),
                          sparse.hstack([sparse.csr_matrix(np.ones((1, nc))), sparse.csr_matrix((1, m))])]).tocsr()
    lb = np.full(m + 1, -np.inf)
    ub = np.r_[np.zeros(m), float(n_zones)]
    c = np.r_[np.zeros(nc), -O[cells]]
    integ = np.r_[np.ones(nc), np.zeros(m)]
    bounds = Bounds(np.zeros(nc + m), np.ones(nc + m))
    x0 = None
    start_obj = np.nan
    if start is not None:
        xs = np.zeros(nc)
        xs[list(start)] = 1.0
        if xs.sum() > n_zones + 0.5:
            raise ValueError("start plan opens more zones than n_zones")
        us = np.minimum(1.0, Pk @ xs)
        x0, start_obj = np.r_[xs, us], float(O[cells] @ us)
    t0 = time.perf_counter()
    res = _highs(c, LinearConstraint(rows, lb, ub), bounds, integ, mip_rel_gap, time_limit, x0)
    seconds = time.perf_counter() - t0
    if x0 is not None and (res.x is None or -res.objective < start_obj - 1e-9 * max(1.0, start_obj)):
        res.x, res.objective = x0, -start_obj            # never return less than the start plan
        res.mip_gap = ((res.dual_bound - res.objective) / max(abs(res.objective), 1e-12)
                       if np.isfinite(res.dual_bound) else np.inf)
    if res.x is None:
        raise RuntimeError(f"point MILP: no feasible solution ({res.message})")
    open_ = np.flatnonzero(res.x[:nc] > 0.5).tolist()
    return {"cands": open_, "objective": float(-res.objective), "dual_bound": float(-res.dual_bound),
            "mip_gap": float(res.mip_gap), "optimal": bool(res.status == 0 and res.mip_gap <= GAP_ZERO),
            "status": int(res.status), "seconds": round(seconds, 1), "start_objective": start_obj}


# --- scoring and measures ---

def score(ev: ScenarioEvaluator, O: np.ndarray, open_: Sequence[int], m_star: Mapping[str, float],
          spaces: Mapping[str, int]) -> dict[str, Any]:
    """D, D_net (zones sized by own load), lost, sizes, loads and the point coverage D_pt of a plan."""
    r = ev.evaluate_sized(list(open_), m_star, spaces)
    X = np.asarray(ev.W[:, list(open_)].sum(axis=1)).ravel() if len(open_) else np.zeros(ev.W.shape[0])
    a = X / (ev.c0 + X)
    return {"D": r["D"], "D_net": r["D_net"], "lost": r["lost"], "D_pt": float(np.asarray(O, float) @ a),
            "sizes": list(r["sizes"]), "load_max": np.asarray(r["load_max"], float)}


def overlap_share(cells_a: Sequence[str], cells_b: Sequence[str], neighbours: Mapping[str, set[str]]) -> float:
    """Share of the zones of plan a matched one-to-one to a zone of plan b in the same or an adjacent cell."""
    if not len(cells_a):
        return 0.0
    return float((match_count(list(cells_a), list(cells_b), neighbours) >= 0).mean())


def h2_rejected(overlap: float, overstatement: float) -> bool:
    """H2 rejection rule: zone sets overlap >= 80% AND the point model overstates D by < 10%."""
    return overlap >= H2_OVERLAP_MAX and overstatement < H2_OVERSTATE_MIN


def zone_equivalent(curve: Sequence[tuple[int, float]], target: float) -> float | None:
    """N at which the curve [(N, D), ...] reaches `target`, by linear interpolation from (0, 0); None if never."""
    pts = [(0, 0.0), *sorted(curve)]
    for (n0, d0), (n1, d1) in pairwise(pts):
        if d0 <= target <= d1 and d1 > d0:
            return n0 + (target - d0) / (d1 - d0) * (n1 - n0)
    return None


# --- run ---

def _rows(scenario: str, n: int, plan: str, ids: Sequence, r: Mapping[str, Any]) -> list[dict]:
    return [{"scenario": scenario, "n_zones": n, "plan": plan, "cand_id": c, "size": k, "load_max_mean": float(v)}
            for c, k, v in zip(ids, r["sizes"], r["load_max"])]


def _vals(r: Mapping[str, Any], total: float) -> dict[str, float]:
    return {"D": round(r["D"], 3), "D_net": round(r["D_net"], 3), "lost": round(r["lost"], 3),
            "D_pt": round(r["D_pt"], 3), "share_of_all": round(r["D"] / total, 5),
            "share_net_of_all": round(r["D_net"] / total, 5)}


def run_scenario(scenario: str, params: Mapping[str, Any], plans: pd.DataFrame, siting: Mapping[str, Any],
                 neighbours: Mapping[str, set[str]], reuse_point: Mapping[int, Any] | None = None
                 ) -> tuple[dict[str, Any], list[dict]]:
    """reuse_point: {N: (point plan cand_ids, stored point record)} to rescore stored point-model plans instead of
    solving the point MILP again (it has no capacity, so the plan does not depend on zone loads)."""
    import json

    from bikezones.optimize.facility import load_problem
    from bikezones.optimize.logit_search import LogitSearch
    from bikezones.optimize.scenarios import evaluator_for
    from bikezones.utils import paths
    opt, spaces = params["optimisation"], params["capacity"]["size_classes_spaces"]
    zone_counts = sorted(int(n) for n in opt["zone_counts"])
    pb, model, dem, main, _ = load_problem(scenario, params)
    m_star = dict(pb.m_star)
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    ev = evaluator_for(model, dem, occ, scenario)
    O, total = dem.O, dem.total
    ids = np.asarray(model.cands)
    cell_of = dict(zip(main.cand_id, main.h3))
    idx_of = {c: k for k, c in enumerate(ids)}
    mine = plans[plans.scenario == scenario]
    if mine.empty:
        raise RuntimeError(f"plans.parquet has no plans for {scenario}: run the siting curve first")

    # loss rule: the greedy step has no capacity check (the evaluator is only needed by the search, not used here)
    search = LogitSearch(model.W, model.p.exp_v0, dem.T, pb.A, m_star, rule="loss", evaluator=ev, spaces=spaces)
    t0 = time.perf_counter()
    greedy_order = search.greedy(max(zone_counts))
    point_order = point_greedy(pb.P, O, max(zone_counts))
    print(json.dumps({"scenario": scenario, "greedy_s": round(time.perf_counter() - t0, 1)}), flush=True)

    rows, per_n = [], []
    for n in zone_counts:
        g = mine[mine.n_zones == n]
        final_ids, milp_ids = g[g.plan == "final"].cand_id.tolist(), g[g.plan == "milp"].cand_id.tolist()
        final = score(ev, O, [idx_of[c] for c in final_ids], m_star, spaces)
        milp = score(ev, O, [idx_of[c] for c in milp_ids], m_star, spaces)
        gr_c = greedy_order[:n]
        gr = score(ev, O, gr_c, m_star, spaces)
        if reuse_point is not None:
            pids, old = reuse_point[n]
            sol = {"cands": [idx_of[c] for c in pids], "start_objective": old["start_objective"],
                   **{k: old[k] for k in ("objective", "dual_bound", "mip_gap", "optimal", "status", "seconds")}}
        else:
            sol = solve_point(pb.P, O, n, time_limit=opt["time_limit_s"], mip_rel_gap=opt["mip_rel_gap"],
                              start=point_order[:n])
        pt = score(ev, O, sol["cands"], m_star, spaces)
        pt_ids = ids[sol["cands"]].tolist()
        pt_cells = [cell_of[c] for c in pt_ids]
        over = pt["D_pt"] / pt["D"] - 1 if pt["D"] > 0 else float("inf")
        ov_milp = overlap_share(pt_cells, [cell_of[c] for c in milp_ids], neighbours)
        ov_final = overlap_share(pt_cells, [cell_of[c] for c in final_ids], neighbours)
        rec = {
            "n_zones": n,
            "final": _vals(final, total), "pair_milp": _vals(milp, total),
            "greedy": {**_vals(gr, total), "zones": len(gr_c),
                       "D_net_gap_to_final": round(final["D_net"] - gr["D_net"], 3),
                       "D_net_gap_to_final_rel": round((final["D_net"] - gr["D_net"]) / final["D_net"], 5)
                       if final["D_net"] else 0.0,
                       "promise_over_net": round(gr["D"] / gr["D_net"] - 1, 5) if gr["D_net"] else None},
            "point": {**_vals(pt, total), "zones": len(pt_ids),
                      **{k: sol[k] for k in ("objective", "dual_bound", "mip_gap", "optimal", "status", "seconds")},
                      "start_objective": round(sol["start_objective"], 3),
                      "overstatement": round(over, 5),
                      "overlap_with_pair_milp": round(ov_milp, 4), "overlap_with_final": round(ov_final, 4),
                      "D_net_loss_vs_final": round(final["D_net"] - pt["D_net"], 3),
                      "D_loss_vs_pair_milp": round(milp["D"] - pt["D"], 3),
                      "h2_rejected_by_rule": h2_rejected(ov_milp, over)},
        }
        per_n.append(rec)
        rows += _rows(scenario, n, "greedy", ids[gr_c].tolist(), gr) + _rows(scenario, n, "point", pt_ids, pt)
        print(json.dumps({"scenario": scenario, "n_zones": n, "greedy_D_net": rec["greedy"]["D_net"],
                          "final_D_net": rec["final"]["D_net"], "point_D": rec["point"]["D"],
                          "point_gap": sol["mip_gap"], "point_s": sol["seconds"],
                          "overlap_milp": rec["point"]["overlap_with_pair_milp"],
                          "overstatement": rec["point"]["overstatement"]}), flush=True)

    racks = main[main.n_bike_parking > 0].cand_id.tolist()
    n_r = len(racks)
    if n_r not in zone_counts:
        raise RuntimeError(f"{n_r} candidates at today's bike parking, but N = {n_r} is not in zone_counts")
    rk = score(ev, O, [idx_of[c] for c in racks], m_star, spaces)
    ours = next(r["final"] for r in per_n if r["n_zones"] == n_r)
    curve = [(int(c["n_zones"]), float(c["D_logit"])) for c in siting[scenario]["curve"]]
    diff_pp = 100 * (ours["D"] - rk["D"]) / total
    eq = zone_equivalent(curve, rk["D"])
    h3 = {"zones": n_r, "racks": _vals(rk, total), "ours": ours,
          "difference_pp": round(diff_pp, 3), "difference_net_pp": round(100 * (ours["D_net"] - rk["D_net"]) / total, 3),
          "ratio": round(ours["D"] / rk["D"], 4) if rk["D"] else None,
          "zone_equivalent": round(eq, 1) if eq is not None else None,
          "by_size": {k: rk["sizes"].count(k) for k in sorted(set(rk["sizes"]))},
          "h3_rejected_by_rule": bool(diff_pp < H3_PP_MIN)}
    rows += _rows(scenario, n_r, "racks", racks, rk)
    print(json.dumps({"scenario": scenario, "h3": {k: h3[k] for k in ("difference_pp", "zone_equivalent")},
                      "racks_D": h3["racks"]["D"], "ours_D": ours["D"]}), flush=True)
    return {"scenario": scenario, "total_trips": round(total, 3), "per_n": per_n, "h3": h3}, rows


def write_outputs(folder, scenario: str, rows: pd.DataFrame, summary: Mapping[str, Any]) -> None:
    """One scenario's plans and summary, keeping the other scenarios already in the files."""
    import json
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plans_path, summary_path = folder / "comparison_plans.parquet", folder / "comparisons_summary.json"
    if plans_path.exists():
        old = pd.read_parquet(plans_path)
        rows = pd.concat([old[old["scenario"] != scenario], rows], ignore_index=True)
    rows.to_parquet(plans_path, index=False)
    alls: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    alls[scenario] = dict(summary)
    summary_path.write_text(json.dumps(alls, indent=2), encoding="utf-8")


def run(scenarios: Sequence[str] = SCENARIOS, write: bool = True, reuse_point: bool = False) -> dict[str, Any]:
    import json

    from bikezones.features.grid import neighbours as h3_neighbours
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    plans = pd.read_parquet(paths.TABLES / "plans.parquet")
    siting = json.loads((paths.TABLES / "siting_summary.json").read_text(encoding="utf-8"))
    cands = pd.read_parquet(paths.PROCESSED / "candidates.parquet", columns=["h3"])
    nb = {k: set(v) for k, v in h3_neighbours(sorted(set(cands.h3))).items()}
    out = {}
    if reuse_point:
        old_plans = pd.read_parquet(paths.TABLES / "comparison_plans.parquet")
        old_summ = json.loads((paths.TABLES / "comparisons_summary.json").read_text(encoding="utf-8"))
    for s in scenarios:
        reuse = None
        if reuse_point:
            pt = old_plans[(old_plans.scenario == s) & (old_plans.plan == "point")]
            reuse = {r["n_zones"]: (pt[pt.n_zones == r["n_zones"]].cand_id.tolist(), r["point"])
                     for r in old_summ[s]["per_n"]}
        summ, rows = run_scenario(s, params, plans, siting, nb, reuse)
        out[s] = summ
        if write:
            write_outputs(paths.TABLES, s, pd.DataFrame(rows), summ)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bikezones.optimize.compare")
    ap.add_argument("--scenario", action="append", choices=SCENARIOS, help="default: all three")
    ap.add_argument("--no-write", action="store_true", help="trial run, writes nothing")
    ap.add_argument("--reuse-point", action="store_true", help="rescore the stored point-model plans, no new solve")
    a = ap.parse_args(argv)
    run(a.scenario or SCENARIOS, write=not a.no_write, reuse_point=a.reuse_point)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

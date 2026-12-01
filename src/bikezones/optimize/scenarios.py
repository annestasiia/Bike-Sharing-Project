"""Stage 6 step 3: cross-evaluation of the scenario plans, regret, robust core.

Every final plan (one per scenario and number of zones N, `plans.parquet`, plan = final) is scored under the demand
of every scenario, with the zone sizes of the plan kept fixed:

  gross    D = sum_ij T_ij a_i a_j                               (logit coverage, models/choice.py, mu = 0)
  load     L_s(h) = sum_j r_j A_j(h) P(s | j),  r_j = (T' a)_j / (T' 1)_j   served share of the trips ending in j:
           a trip parks only if it was made, i.e. had a zone at its start too
  blocking B_s(h) = ErlangB(c_s, L_s(h)), c_s = spaces of the zone's size class: share of riders arriving in hour h
           who find the zone full (Erlang loss, insensitive to the dwell distribution; each hour taken as stationary)
  lost     lost_s = (trips served into s per day) * sum_h w_s(h) B_s(h),  w_s(h) = hourly arrival shape of s
           (r_j arrivals_j(h) weighted by P(s | j)); trips served into s per day = sum_j (sum_i T_ij a_i) P(s | j)
  net      D_net = D - sum_s lost_s

Zone sizes: the smallest class whose m*_k holds the zone's peak load; a zone above the largest class gets the
largest class and is labelled "over"; "over"
counts as the spaces of the largest class everywhere (`spaces_of`).

A rider who finds the zone full counts as not served (no redirect to a neighbouring zone), so losses are an upper
estimate. Empty zones at the start of a trip are a fleet question (stage 6 step 6), not counted here.

Regret of plan p in scenario s: R(p, s) = OPT(s) - D_net(p, s), with OPT(s) the best D_net among the plans for this
N (best found, not a proven optimum). Recommended plan per N: smallest maximum regret (ties: P50 first).
Robust core per N: zones of the recommended plan matched one-to-one (maximum bipartite matching) to a zone of every
other scenario plan in the same or an adjacent H3 cell (H5).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import maximum_bipartite_matching

HOURS = 24
SCENARIO_ORDER = ("P50", "P10", "P90")          # tie order for the recommended plan
OVER = "over"                                   # size label of a zone above the largest class
LOAD_TOL = 1e-9


def size_of(load: float, m_star: Mapping[str, float]) -> str:
    """Smallest class whose m*_k holds the peak load; OVER if none does."""
    for k in sorted(m_star, key=m_star.get):
        if m_star[k] >= load - LOAD_TOL * max(1.0, load):
            return k
    return OVER


def spaces_of(sizes: Sequence[str], spaces_per_class: Mapping[str, int]) -> list[int]:
    """Spaces per zone; OVER zones have the largest class."""
    big = max(int(v) for v in spaces_per_class.values())
    return [big if k == OVER else int(spaces_per_class[k]) for k in sizes]


def erlang_b(c: int, load: np.ndarray) -> np.ndarray:
    """Erlang B blocking probability for c servers and offered load `load` (any shape), by the stable recursion
    B(0) = 1, B(k) = L B(k-1) / (k + L B(k-1))."""
    load = np.asarray(load, float)
    b = np.ones_like(load)
    for k in range(1, int(c) + 1):
        b = load * b / (k + load * b)
    return b


class ScenarioEvaluator:
    """Gross coverage, Erlang B losses and net coverage of fixed plans under one demand scenario.

    W: cells x candidates walk weights; exp_v0: exp(V_0); T: cells x cells trips per day (full demand);
    occupancy: cells x 24 mean occupancy contribution A_j(h); arrivals: cells x 24 trips ending in the cell."""

    def __init__(self, W: sparse.spmatrix, exp_v0: float, T: sparse.spmatrix, occupancy: np.ndarray,
                 arrivals: np.ndarray):
        self.W = sparse.csc_matrix(W)
        self.c0 = float(exp_v0)
        self.T = sparse.csr_matrix(T)
        self.occ = np.asarray(occupancy, float)
        self.arr = np.asarray(arrivals, float)
        n = self.W.shape[0]
        if self.T.shape != (n, n) or self.occ.shape != (n, HOURS) or self.arr.shape != (n, HOURS):
            raise ValueError("W must be cells x candidates, T cells x cells, occupancy and arrivals cells x 24")
        self.total = float(self.T.sum())
        self.arr_total = np.asarray(self.T.sum(axis=0)).ravel()     # trips ending in each cell per day

    def _plan(self, cols: Sequence[int]):
        """Access a, P(s | j) and the served share of the trips ending in each cell, r_j = (T' a)_j / (T' 1)_j:
        a trip i -> j is made only with a zone at both ends, so only that share of a cell's arrivals parks
."""
        Ws = self.W[:, list(cols)]
        X = np.asarray(Ws.sum(axis=1)).ravel()
        den = self.c0 + X
        a = X / den
        P = sparse.diags(1.0 / den) @ Ws                     # P(s | j), cells x zones
        served_in = self.T.T @ a
        r = np.divide(served_in, self.arr_total, out=np.zeros_like(served_in), where=self.arr_total > 0)
        return a, P, r, served_in

    def evaluate(self, open_: Sequence[int], spaces: Sequence[int]) -> dict[str, Any]:
        cols = list(open_)
        if len(cols) != len(spaces):
            raise ValueError("one number of spaces per open zone")
        if not cols:
            return {"D": 0.0, "lost": 0.0, "D_net": 0.0, "lost_by_zone": np.zeros(0), "load_max": np.zeros(0),
                    "load_mean": np.zeros(0), "into": np.zeros(0)}
        a, P, r, served_in = self._plan(cols)
        D = float(a @ (self.T @ a))
        load = np.asarray(P.T @ (self.occ * r[:, None]))      # zones x 24, served arrivals only
        shape = np.asarray(P.T @ (self.arr * r[:, None]))
        tot = shape.sum(axis=1, keepdims=True)
        w = np.divide(shape, tot, out=np.zeros_like(shape), where=tot > 0)
        into = P.T @ served_in                                # served trips ending in each zone per day
        block = np.vstack([erlang_b(c, row) for c, row in zip(spaces, load)])
        lost = into * (w * block).sum(axis=1)
        return {"D": D, "lost": float(lost.sum()), "D_net": D - float(lost.sum()), "lost_by_zone": lost,
                "load_max": load.max(axis=1), "load_mean": load.mean(axis=1), "into": np.asarray(into)}

    def loads(self, open_: Sequence[int]) -> np.ndarray:
        """L_s(h) per zone of `open_` x 24, from the served arrivals only."""
        cols = list(open_)
        if not cols:
            return np.zeros((0, self.occ.shape[1]))
        _, P, r, _ = self._plan(cols)
        return np.asarray(P.T @ (self.occ * r[:, None]))

    def loads_max(self, open_: Sequence[int]) -> np.ndarray:
        """max_h L_s(h) per zone of `open_` (the size of a zone follows its own plan's loads)."""
        cols = list(open_)
        return self.loads(cols).max(axis=1) if cols else np.zeros(0)

    def evaluate_sized(self, open_: Sequence[int], m_star: Mapping[str, float],
                       spaces_per_class: Mapping[str, int]) -> dict[str, Any]:
        """evaluate() with each zone sized by its own load in this scenario (the siting objective D_net)."""
        sizes = [size_of(v, m_star) for v in self.loads_max(open_)]
        r = self.evaluate(open_, spaces_of(sizes, spaces_per_class))
        r["sizes"] = sizes
        return r


def cross_evaluate(plans: pd.DataFrame, evaluators: Mapping[str, ScenarioEvaluator], cand_index: pd.Index,
                   spaces_per_class: Mapping[str, int]) -> pd.DataFrame:
    """Score every plan (rows: scenario, n_zones, cand_id, size) under every evaluator's scenario."""
    rows = []
    for (ps, n), g in plans.groupby(["scenario", "n_zones"], sort=True):
        idx = cand_index.get_indexer(g.cand_id)
        if (idx < 0).any():
            raise KeyError(f"plan {ps}/{n}: candidate not in the model")
        sp = spaces_of(list(g["size"]), spaces_per_class)
        for es, ev in evaluators.items():
            r = ev.evaluate(idx, sp)
            rows.append({"n_zones": int(n), "plan_scenario": ps, "eval_scenario": es, "D": r["D"],
                         "lost": r["lost"], "D_net": r["D_net"], "share_net": r["D_net"] / ev.total,
                         "lost_share": r["lost"] / r["D"] if r["D"] else 0.0})
    return pd.DataFrame(rows)


def regret(cross: pd.DataFrame) -> pd.DataFrame:
    """Adds OPT(s) (best D_net among the plans for this N under s), absolute and relative regret."""
    out = cross.copy()
    out["opt"] = out.groupby(["n_zones", "eval_scenario"])["D_net"].transform("max")
    out["regret"] = out["opt"] - out["D_net"]
    out["regret_rel"] = np.where(out["opt"] > 0, out["regret"] / out["opt"], 0.0)
    return out


def recommended(reg: pd.DataFrame) -> pd.DataFrame:
    """Per N: maximum regret of each plan and the plan with the smallest one (ties in SCENARIO_ORDER)."""
    worst = (reg.groupby(["n_zones", "plan_scenario"])
             .agg(max_regret=("regret", "max"), max_regret_rel=("regret_rel", "max")).reset_index())
    order = {s: k for k, s in enumerate(SCENARIO_ORDER)}
    worst["_o"] = worst.plan_scenario.map(order).fillna(len(order))
    best = worst.sort_values(["n_zones", "max_regret", "_o"]).groupby("n_zones").head(1)
    worst["recommended"] = worst.index.isin(best.index)
    return worst.drop(columns="_o")


def match_count(ref_cells: Sequence[str], other_cells: Sequence[str],
                neighbours: Mapping[str, set[str]]) -> np.ndarray:
    """One-to-one matching of reference zones to other zones in the same or an adjacent cell.
    Returns, per reference zone, the index of its partner in `other_cells` or -1."""
    if not len(ref_cells) or not len(other_cells):
        return -np.ones(len(ref_cells), int)
    r, c = [], []
    for i, a in enumerate(ref_cells):
        near = neighbours.get(a, set()) | {a}
        for j, b in enumerate(other_cells):
            if b in near:
                r.append(i)
                c.append(j)
    G = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(ref_cells), len(other_cells)))
    return np.asarray(maximum_bipartite_matching(G, perm_type="column"))


def robust_core(plans: pd.DataFrame, rec: pd.DataFrame, cell_of: Mapping[str, str],
                neighbours: Mapping[str, set[str]]) -> pd.DataFrame:
    """Zones of the recommended plan per N that are matched in every other scenario plan of the same N."""
    out = []
    for n, ref in rec[rec.recommended].set_index("n_zones").plan_scenario.items():
        g = plans[plans.n_zones == n]
        ref_ids = g[g.scenario == ref].cand_id.tolist()
        ref_cells = [cell_of[c] for c in ref_ids]
        in_all = np.ones(len(ref_ids), bool)
        for other in sorted(set(g.scenario) - {ref}):
            o_cells = [cell_of[c] for c in g[g.scenario == other].cand_id]
            in_all &= match_count(ref_cells, o_cells, neighbours) >= 0
        out += [{"n_zones": int(n), "ref_scenario": ref, "cand_id": c, "h3": h, "in_core": bool(k)}
                for c, h, k in zip(ref_ids, ref_cells, in_all)]
    return pd.DataFrame(out)


def h5_verdict(core_share: float) -> str:
    """research/hypotheses.md H5: supported at >= 1/2 of the plan, rejected below 1/3, otherwise inconclusive."""
    if core_share >= 0.5:
        return "supported"
    if core_share < 1 / 3:
        return "rejected"
    return "inconclusive"


def evaluator_for(model, dem, occ: pd.DataFrame, scenario: str) -> ScenarioEvaluator:
    """Evaluator of one scenario: full demand, stage 5 occupancy m and arrivals (occupancy_h3 rows)."""
    o = occ[occ.scenario == scenario]
    rows = model.cells.get_indexer(o.cell)
    if (rows < 0).any():
        raise KeyError("occupancy cell not in the stage 4 cell index")
    A = np.zeros((len(model.cells), HOURS))
    R = np.zeros_like(A)
    A[rows, o.hour.to_numpy()] = o.m.to_numpy(float)
    R[rows, o.hour.to_numpy()] = o.arrivals.to_numpy(float)
    return ScenarioEvaluator(model.W, model.p.exp_v0, dem.T, A, R)


def load_evaluators(params: Mapping[str, Any]):
    """Stage 4 model and one evaluator per scenario (full demand, stage 5 occupancy and arrivals)."""
    from bikezones.models import choice as CH
    from bikezones.utils import paths
    _, main, model, demands = CH.load_inputs(params)
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    return model, main, {s: evaluator_for(model, dem, occ, s) for s, dem in demands.items()}


def run(write: bool = True) -> dict[str, Any]:
    import json

    from bikezones.features.grid import neighbours as h3_neighbours
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    plans = pd.read_parquet(paths.TABLES / "plans.parquet")
    plans = plans[plans.plan == "final"]
    missing = set(SCENARIO_ORDER) - set(plans.scenario)
    if missing:
        raise RuntimeError(f"plans.parquet lacks scenarios {sorted(missing)}: run the siting curve for them first")
    model, main, evs = load_evaluators(params)
    cross = cross_evaluate(plans, evs, model.cands, params["capacity"]["size_classes_spaces"])
    reg = regret(cross)
    rec = recommended(reg)
    cell_of = dict(zip(main.cand_id, main.h3))
    nb = {k: set(v) for k, v in h3_neighbours(sorted(set(cell_of.values()))).items()}
    core = robust_core(plans, rec, cell_of, nb)
    per_n = []
    for n, g in core.groupby("n_zones"):
        share = float(g.in_core.mean())
        r = rec[(rec.n_zones == n) & rec.recommended].iloc[0]
        own = reg[(reg.n_zones == n) & (reg.plan_scenario == reg.eval_scenario)]
        per_n.append({"n_zones": int(n), "recommended": r.plan_scenario, "max_regret": round(float(r.max_regret), 3),
                      "max_regret_rel": round(float(r.max_regret_rel), 5), "core_zones": int(g.in_core.sum()),
                      "core_share": round(share, 4), "h5": h5_verdict(share),
                      "own_scenario_lost_share": {s: round(float(v), 5)
                                                  for s, v in zip(own.plan_scenario, own.lost_share)}})
    from bikezones.optimize.facility import diminishing_returns
    siting = json.loads((paths.TABLES / "siting_summary.json").read_text(encoding="utf-8"))
    thr = float(params["optimisation"]["h4_relative_gain_threshold"])
    h4 = {s: diminishing_returns(siting[s]["curve"], evs[s].total, thr) for s in SCENARIO_ORDER}
    summary = {"rule": "regret on D_net (Erlang B losses, plan sizes fixed); OPT = best plan found per N",
               "per_n": per_n, "h4": h4}
    if write:
        paths.TABLES.mkdir(parents=True, exist_ok=True)
        reg.round(5).to_csv(paths.TABLES / "regret.csv", index=False)
        geo = main.set_index("cand_id").geometry
        gdf = core[core.in_core].assign(geometry=lambda d: geo.loc[d.cand_id].to_numpy())
        import geopandas as gpd
        gpd.GeoDataFrame(gdf, geometry="geometry", crs=main.crs).to_file(
            paths.TABLES / "robust_core.geojson", driver="GeoJSON")
        (paths.TABLES / "scenarios_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(per_n, indent=1), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bikezones.optimize.scenarios")
    ap.add_argument("--no-write", action="store_true", help="trial run, writes nothing")
    a = ap.parse_args(argv)
    run(write=not a.no_write)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

"""Stage 6: siting MILP for parking zones (pair coverage with capacity). Step 1: the model and its solver.

Model (docs/method.md, stage 6):
  x_sk in {0,1}  zone of size class k at candidate s          u_i in [0,1]  share of departures of cell i with a zone
  z_js in [0,1]  share of arrivals in cell j parking at s     y_ij in [0,1] served share of pair (i, j)

  max  sum_ij T_ij y_ij
  s.t. y_ij <= u_i,   y_ij <= sum_s z_js                          a trip needs a zone at both ends
       u_i  <= sum_s p_is sum_k x_sk                              linear single-zone access (upper bound of the logit)
       z_js <= p_js sum_k x_sk,   sum_s z_js <= 1
       sum_j A_j(h) z_js <= sum_k m*_k x_sk     for all s, h       capacity (stage 5, M_t/M/inf mean <= m*_k)
       sum_k x_sk <= 1,   sum_sk x_sk <= N                         one size per candidate; at most N zones

  p_is = W_is / (exp(V_0) + W_is): access of cell i to zone s alone in the stage 4 logit (0 beyond t_max).
  A_j(h): mean parked bikes at hour h that the arrivals of cell j would produce (stage 5 occupancy, linear in inflow).
After solving, each zone is shrunk to the smallest class whose m*_k holds its assigned load (same z, same objective).
Capacity rule (params optimisation.capacity_rule):
under `loss` (default) the MILP start has no capacity rows and one size class (Problem.hard_capacity = False; sizes
come from the logit loads), and the final plans maximise D_net = D - Erlang B losses; `hard` is the rule above.
The exact value of a plan is re-computed with models.choice.evaluate (stage 4).
In run() each MILP plan and the logit greedy plan are improved by a local search on the exact logit coverage
(optimize/logit_search.py); the better of the two is the final plan of that N. The MILP plan and its gap are kept in the output.

Solver: HiGHS through highspy (the library behind scipy.optimize.milp, which cannot take a start plan); the MIP gap
is recorded for every solve ("optimal" only at gap 0). A start plan (greedy, or the previous N plus greedy zones) is
completed to a full feasible solution and handed to HiGHS, so a solve never returns less than its start.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import highspy
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint

HOURS = 24
LOAD_TOL = 1e-9
GAP_ZERO = 1e-12   # a reported gap this small is 0 up to floating point (primal = dual bound to ~16 digits)


def single_zone_access(model) -> sparse.csr_matrix:
    """p_is = W_is / (exp(V_0) + W_is): access of each cell to each candidate alone (models.choice.ChoiceModel, mu = 0).

    Summed over the zones of a plan it bounds the logit access a_i from above (the zones share one outside option)."""
    if model.p.mu != 0:
        raise ValueError("single-zone access needs mu = 0 (capacity does not enter the choice)")
    W = sparse.csr_matrix(model.W, copy=True)
    W.data = W.data / (model.p.exp_v0 + W.data)
    return W


@dataclass
class Problem:
    T: sparse.csr_matrix            # cells x cells, trips per day of the kept pairs
    P: sparse.csr_matrix            # cells x candidates, single-zone access p_is (0 = out of reach)
    A: np.ndarray                   # cells x hours, occupancy contribution A_j(h) of all arrivals of cell j
    m_star: Mapping[str, float]     # size class -> largest mean a zone of that class holds (stage 5)
    cand_ids: Sequence = ()
    hard_capacity: bool = True      # False: no capacity rows (loss rule); zones above the largest class are "over"
    sizes: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        self.T, self.P = sparse.csr_matrix(self.T), sparse.csr_matrix(self.P)
        n = self.T.shape[0]
        if self.T.shape != (n, n) or self.P.shape[0] != n or self.A.shape != (n, HOURS):
            raise ValueError("T must be cells x cells, P cells x candidates, A cells x 24")
        if (self.P.data < 0).any() or (self.P.data > 1).any():
            raise ValueError("access p_is must be in [0, 1]")
        self.sizes = tuple(sorted(self.m_star, key=self.m_star.get))
        if not len(self.cand_ids):
            self.cand_ids = np.arange(self.P.shape[1])

    @property
    def n_cand(self) -> int:
        return self.P.shape[1]


@dataclass
class Layout:
    """Variable blocks: x (cand x size), u (departure cells), v (arrival cells), z (P entries of arrival cells), y."""
    n_x: int
    u_cells: np.ndarray
    v_cells: np.ndarray
    z_cell: np.ndarray
    z_cand: np.ndarray
    z_p: np.ndarray
    y_i: np.ndarray
    y_j: np.ndarray
    y_t: np.ndarray

    @property
    def offsets(self) -> tuple[int, int, int, int, int]:
        ox = 0
        ou = ox + self.n_x
        ov = ou + len(self.u_cells)
        oz = ov + len(self.v_cells)
        oy = oz + len(self.z_cell)
        return ox, ou, ov, oz, oy

    @property
    def n_var(self) -> int:
        return self.offsets[4] + len(self.y_t)


def layout(pb: Problem) -> Layout:
    T = pb.T.tocoo()
    keep = T.data > 0
    i, j, t = T.row[keep], T.col[keep], T.data[keep]
    reach = np.asarray(pb.P.sum(axis=1)).ravel() > 0
    ok = reach[i] & reach[j]            # a pair with an end out of reach of every candidate cannot be served
    i, j, t = i[ok], j[ok], t[ok]
    u_cells = np.unique(i)
    v_cells = np.unique(j)
    Pc = pb.P[v_cells].tocoo()
    return Layout(n_x=pb.n_cand * len(pb.sizes), u_cells=u_cells, v_cells=v_cells, z_cell=v_cells[Pc.row],
                  z_cand=Pc.col, z_p=Pc.data, y_i=i, y_j=j, y_t=t)


def initial_hours(pb: Problem, lay: Layout) -> list[int]:
    """Hours at which some arrival cell has its largest occupancy contribution A_j(h): first capacity rows."""
    A = pb.A[lay.v_cells]
    A = A[A.max(axis=1) > 0]
    return sorted(set(np.argmax(A, axis=1).tolist())) or [0]


def build(pb: Problem, n_zones: int, lay: Layout | None = None, fixed_x: np.ndarray | None = None,
          hours: Sequence[int] | None = None) -> tuple[np.ndarray, LinearConstraint, Bounds, np.ndarray, Layout]:
    """Objective (minimise -sum T y), constraints, bounds, integrality. fixed_x (cand x size, 0/1) fixes the plan;
    hours = capacity rows to write (default all 24)."""
    lay = lay or layout(pb)
    hours = list(range(HOURS)) if hours is None else list(hours)
    K = len(pb.sizes)
    ox, ou, ov, oz, oy = lay.offsets
    n_var = lay.n_var
    xcol = lambda s, k: ox + s * K + k   # noqa: E731
    rows, cols, vals, ub = [], [], [], []
    r = 0

    def add(rr, cc, vv):
        rows.append(np.asarray(rr)); cols.append(np.asarray(cc)); vals.append(np.asarray(vv, float))

    ny, nu, nv, nz = len(lay.y_t), len(lay.u_cells), len(lay.v_cells), len(lay.z_cell)
    upos = np.searchsorted(lay.u_cells, lay.y_i)
    vpos_y = np.searchsorted(lay.v_cells, lay.y_j)
    vpos_z = np.searchsorted(lay.v_cells, lay.z_cell)
    # y_ij - u_i <= 0
    add(r + np.arange(ny), oy + np.arange(ny), np.ones(ny))
    add(r + np.arange(ny), ou + upos, -np.ones(ny))
    ub.append(np.zeros(ny)); r += ny
    # y_ij - v_j <= 0
    add(r + np.arange(ny), oy + np.arange(ny), np.ones(ny))
    add(r + np.arange(ny), ov + vpos_y, -np.ones(ny))
    ub.append(np.zeros(ny)); r += ny
    # v_j - sum_s z_js <= 0   (v_j <= 1 by its bound)
    add(r + np.arange(nv), ov + np.arange(nv), np.ones(nv))
    add(r + vpos_z, oz + np.arange(nz), -np.ones(nz))
    ub.append(np.zeros(nv)); r += nv
    # sum_s z_js <= 1
    add(r + vpos_z, oz + np.arange(nz), np.ones(nz))
    ub.append(np.ones(nv)); r += nv
    # u_i - sum_s p_is sum_k x_sk <= 0
    Pu = pb.P[lay.u_cells].tocoo()
    add(r + np.arange(nu), ou + np.arange(nu), np.ones(nu))
    for k in range(K):
        add(r + Pu.row, xcol(Pu.col, k), -Pu.data)
    ub.append(np.zeros(nu)); r += nu
    # z_js - p_js sum_k x_sk <= 0
    add(r + np.arange(nz), oz + np.arange(nz), np.ones(nz))
    for k in range(K):
        add(r + np.arange(nz), xcol(lay.z_cand, k), -lay.z_p)
    ub.append(np.zeros(nz)); r += nz
    # capacity: sum_j A_j(h) z_js - sum_k m*_k x_sk <= 0 for h in hours, rows only for candidates that can get load
    if not pb.hard_capacity:
        hours = []
    loaded = np.unique(lay.z_cand)
    zrow = np.searchsorted(loaded, lay.z_cand)
    Az = pb.A[lay.z_cell]                                   # nz x 24
    for n, h in enumerate(hours):
        base = r + n * len(loaded)
        nzh = Az[:, h] > 0
        add(base + zrow[nzh], oz + np.flatnonzero(nzh), Az[nzh, h])
        for k, size in enumerate(pb.sizes):
            add(base + np.arange(len(loaded)), xcol(loaded, k), -np.full(len(loaded), pb.m_star[size]))
    ub.append(np.zeros(len(hours) * len(loaded))); r += len(hours) * len(loaded)
    # one size per candidate
    for k in range(K):
        add(r + np.arange(pb.n_cand), xcol(np.arange(pb.n_cand), k), np.ones(pb.n_cand))
    ub.append(np.ones(pb.n_cand)); r += pb.n_cand
    # number of zones
    add(np.full(lay.n_x, r), ox + np.arange(lay.n_x), np.ones(lay.n_x))
    ub.append(np.array([float(n_zones)])); r += 1

    M = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, n_var))
    cons = LinearConstraint(M, -np.inf, np.concatenate(ub))
    c = np.zeros(n_var)
    c[oy:] = -lay.y_t
    lo, hi = np.zeros(n_var), np.ones(n_var)
    if fixed_x is not None:
        fx = np.asarray(fixed_x, float).reshape(pb.n_cand, K).ravel()
        lo[ox:ox + lay.n_x] = hi[ox:ox + lay.n_x] = fx
    integ = np.zeros(n_var)
    integ[ox:ox + lay.n_x] = 1
    return c, cons, Bounds(lo, hi), integ, lay


@dataclass
class Solution:
    status: int
    message: str
    objective: float               # sum T y of the MILP (linearised coverage), trips per day
    mip_gap: float                 # relative gap reported by HiGHS in the last round (0 for a proven optimum)
    dual_bound: float
    seconds: float
    x: np.ndarray                  # cand x size, 0/1 as solved
    sizes: np.ndarray              # size per candidate after shrinking ('' = closed)
    load: np.ndarray               # max_h assigned mean occupancy per candidate (all 24 hours)
    u: np.ndarray
    z: np.ndarray
    y: np.ndarray
    hours: list = field(default_factory=list)   # capacity hours written in the last round
    rounds: int = 1
    start_objective: float = float("nan")       # MILP objective of the completed start plan (nan = no start)

    @property
    def optimal(self) -> bool:
        return self.status == 0 and self.mip_gap <= GAP_ZERO

    def zones(self, cand_ids: Sequence) -> dict[Any, str]:
        return {cand_ids[s]: str(self.sizes[s]) for s in np.flatnonzero(self.sizes != "")}


def hourly_load(pb: Problem, lay: Layout, z: np.ndarray) -> np.ndarray:
    """sum_j A_j(h) z_js per candidate and hour."""
    Z = sparse.csr_matrix((z, (lay.z_cand, lay.z_cell)), shape=(pb.n_cand, pb.T.shape[0]))
    return np.asarray(Z @ pb.A)


def assigned_load(pb: Problem, lay: Layout, z: np.ndarray) -> np.ndarray:
    """max_h sum_j A_j(h) z_js per candidate."""
    return hourly_load(pb, lay, z).max(axis=1)


def shrink_sizes(pb: Problem, open_: np.ndarray, load: np.ndarray) -> np.ndarray:
    """Smallest size class whose m*_k holds the load of each open candidate ('' if closed)."""
    out = np.full(pb.n_cand, "", dtype=object)
    for s in np.flatnonzero(open_):
        fit = [k for k in pb.sizes if pb.m_star[k] >= load[s] - LOAD_TOL * max(1.0, load[s])]
        if not fit:
            if not pb.hard_capacity:
                out[s] = "over"
                continue
            raise ValueError(f"candidate {s}: load {load[s]:.3f} exceeds the largest class")
        out[s] = fit[0]
    return out


@dataclass
class _Result:
    status: int          # 0 = optimal, 1 = time limit (as scipy.optimize.milp), 2 = other
    message: str
    x: np.ndarray | None
    objective: float     # of the minimisation, i.e. -sum T y
    mip_gap: float
    dual_bound: float


def _highs(c: np.ndarray, cons: LinearConstraint, bounds: Bounds, integ: np.ndarray, mip_rel_gap: float,
           time_limit: float | None, start: np.ndarray | None = None) -> _Result:
    """min c x s.t. cons, bounds, integrality, with an optional complete feasible start solution."""
    A = sparse.csc_matrix(cons.A)
    A.sort_indices()
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = A.shape[1], A.shape[0]
    lp.col_cost_ = np.asarray(c, float)
    lp.col_lower_, lp.col_upper_ = np.asarray(bounds.lb, float), np.asarray(bounds.ub, float)
    inf = highspy.kHighsInf
    lp.row_lower_ = np.where(np.isinf(cons.lb), -inf, cons.lb).astype(float)
    lp.row_upper_ = np.where(np.isinf(cons.ub), inf, cons.ub).astype(float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = A.shape[1], A.shape[0]
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    is_mip = bool(np.any(integ))
    if is_mip:
        lp.integrality_ = [highspy.HighsVarType.kInteger if v else highspy.HighsVarType.kContinuous for v in integ]
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
    if time_limit is not None:
        h.setOptionValue("time_limit", float(time_limit))
    h.passModel(lp)
    if start is not None:
        sol = highspy.HighsSolution()
        sol.col_value = np.asarray(start, float)
        sol.value_valid = True
        h.setSolution(sol)
    h.run()
    st = h.getModelStatus()
    info = h.getInfo()
    status = 0 if st == highspy.HighsModelStatus.kOptimal else 1 if st == highspy.HighsModelStatus.kTimeLimit else 2
    has_x = info.primal_solution_status == highspy.kSolutionStatusFeasible
    x = np.asarray(h.getSolution().col_value, float) if has_x else None
    obj = float(info.objective_function_value) if has_x else np.nan
    if is_mip:
        return _Result(status, h.modelStatusToString(st), x, obj, float(info.mip_gap), float(info.mip_dual_bound))
    return _Result(status, h.modelStatusToString(st), x, obj, 0.0 if status == 0 else np.inf, obj)


def solve(pb: Problem, n_zones: int, time_limit: float | None = None, mip_rel_gap: float = 0.0,
          fixed_x: np.ndarray | None = None, lay: Layout | None = None, hours: Sequence[int] | None = None,
          start_x: np.ndarray | None = None) -> Solution:
    """Solve with capacity rows for a few hours, add every hour a solution violates, solve again (exact at the end).

    start_x (cand x size, 0/1, at most n_zones open): start plan. It is completed with its best continuous values
    (an LP with x fixed) and handed to HiGHS; if HiGHS returns less, the completed start is kept. Each later round
    starts from the plan of the round before."""
    lay = lay or layout(pb)
    hours = sorted(set(hours)) if hours is not None else initial_hours(pb, lay)
    if not pb.hard_capacity:
        hours = []                                   # loss rule: no capacity rows
    K = len(pb.sizes)
    ox, ou, ov, oz, oy = lay.offsets
    m = np.array([pb.m_star[k] for k in pb.sizes])
    t_start, rounds = time.perf_counter(), 0
    start_obj = np.nan
    while True:
        rounds += 1
        c, cons, bounds, integ, _ = build(pb, n_zones, lay, fixed_x, hours)
        start = None
        if start_x is not None and fixed_x is None:
            sx = np.asarray(start_x, float).reshape(pb.n_cand, K)
            if sx.sum() > n_zones + 0.5:
                raise ValueError("start plan opens more zones than n_zones")
            cf, consf, bf, integf, _ = build(pb, n_zones, lay, sx, hours)
            done = _highs(cf, consf, bf, np.zeros_like(integf), 0.0, None)
            if done.x is None:
                raise RuntimeError(f"start plan could not be completed: {done.message}")
            start, start_obj = done.x, -done.objective
        left = None if time_limit is None else max(1.0, float(time_limit) - (time.perf_counter() - t_start))
        res = _highs(c, cons, bounds, integ, mip_rel_gap, left, start)
        if start is not None and (res.x is None or -res.objective < start_obj - 1e-9 * max(1.0, start_obj)):
            res.x, res.objective = start, -start_obj   # never return less than the start plan
            res.mip_gap = (res.dual_bound - res.objective) / max(abs(res.objective), 1e-12) if np.isfinite(
                res.dual_bound) else np.inf
        if res.x is None:
            raise RuntimeError(f"no feasible solution: {res.message}")
        xv = np.round(res.x[ox:ox + lay.n_x]).reshape(pb.n_cand, K)
        z = res.x[oz:oy]
        L = hourly_load(pb, lay, z)
        cap = xv @ m
        viol = L > cap[:, None] + 1e-7 * np.maximum(1.0, cap[:, None])
        if not pb.hard_capacity or not viol.any():
            break
        new = set(np.flatnonzero(viol.any(axis=0)).tolist()) - set(hours)
        if not new:
            raise RuntimeError("capacity violated in hours already written")
        hours = sorted(set(hours) | new)
        start_x = xv
    load = L.max(axis=1)
    return Solution(status=res.status, message=res.message, objective=float(-res.objective), mip_gap=res.mip_gap,
                    dual_bound=float(-res.dual_bound), seconds=time.perf_counter() - t_start,
                    x=xv, sizes=shrink_sizes(pb, xv.sum(1) > 0.5, load), load=load,
                    u=res.x[ou:ov], z=z, y=res.x[oy:], hours=hours, rounds=rounds, start_objective=float(start_obj))


def greedy(pb: Problem, n_zones: int, lay: Layout | None = None, start: Sequence[int] = ()) -> list[int]:
    """Greedy plan without capacity.

    Starting from the candidates in `start`, add the candidate with the largest gain in sum_ij T_ij min(a_i, a_j),
    a_i = min(1, sum_s p_is) over open zones (the MILP objective when every zone is large enough), until n_zones
    are open or no candidate gains. Returns candidate indices in the order opened (start first). Pair coverage
    is not submodular, so greedy has no (1 - 1/e) guarantee here."""
    lay = lay or layout(pb)
    n_cells, nc, ny = pb.T.shape[0], pb.n_cand, len(lay.y_t)
    q = np.arange(ny)
    Mi = sparse.csr_matrix((np.ones(ny), (q, lay.y_i)), shape=(ny, n_cells))
    Mj = sparse.csr_matrix((np.ones(ny), (q, lay.y_j)), shape=(ny, n_cells))
    Pi, Pj = (Mi @ pb.P).tocoo(), (Mj @ pb.P).tocoo()     # access of each pair's ends to every candidate
    key_i = Pi.row.astype(np.int64) * nc + Pi.col
    key_j = Pj.row.astype(np.int64) * nc + Pj.col
    keys = np.union1d(key_i, key_j)
    pi = np.zeros(len(keys)); pi[np.searchsorted(keys, key_i)] = Pi.data
    pj = np.zeros(len(keys)); pj[np.searchsorted(keys, key_j)] = Pj.data
    pair, cand = keys // nc, keys % nc
    t, yi, yj = lay.y_t[pair], lay.y_i[pair], lay.y_j[pair]
    Pc = sparse.csc_matrix(pb.P)
    chosen = [int(s) for s in start]
    if len(set(chosen)) != len(chosen) or len(chosen) > n_zones:
        raise ValueError("start must hold distinct candidates, at most n_zones")
    a = np.zeros(n_cells)
    for s in chosen:
        a = np.minimum(1.0, a + Pc[:, s].toarray().ravel())
    is_open = np.zeros(nc, bool)
    is_open[chosen] = True
    while len(chosen) < n_zones:
        ai, aj = a[yi], a[yj]
        gain = t * (np.minimum(np.minimum(1.0, ai + pi), np.minimum(1.0, aj + pj)) - np.minimum(ai, aj))
        g = np.bincount(cand, weights=gain, minlength=nc)
        g[is_open] = -np.inf
        s = int(np.argmax(g))
        if not g[s] > 1e-12:
            break
        chosen.append(s)
        is_open[s] = True
        a = np.minimum(1.0, a + Pc[:, s].toarray().ravel())
    return chosen


def plan_x(pb: Problem, cands: Sequence[int], size: str | None = None) -> np.ndarray:
    """cand x size 0/1 matrix opening `cands` at one size class (default the largest)."""
    x = np.zeros((pb.n_cand, len(pb.sizes)))
    x[list(cands), pb.sizes.index(size or pb.sizes[-1])] = 1
    return x


# --- Step 2: real inputs, zones -> coverage curve, plans re-scored with the stage 4 logit ---

def keep_pairs(T: sparse.csr_matrix, reach: np.ndarray, share: float) -> tuple[sparse.csr_matrix, dict[str, float]]:
    """Largest servable pairs (both ends reachable) that together hold `share` of the servable trips."""
    C = sparse.coo_matrix(T)
    total = float(C.data.sum())
    ok = reach[C.row] & reach[C.col] & (C.data > 0)
    r, c, v = C.row[ok], C.col[ok], C.data[ok]
    order = np.argsort(-v, kind="stable")
    cum = np.cumsum(v[order])
    k = int(np.searchsorted(cum, share * cum[-1] - 1e-12)) + 1
    sel = order[:k]
    kept = sparse.csr_matrix((v[sel], (r[sel], c[sel])), shape=T.shape)
    servable = float(v.sum())
    return kept, {"trips_total": total, "trips_servable": servable, "servable_share": servable / total,
                  "pairs_servable": int(len(v)), "pairs_kept": int(k), "trips_kept": float(v[sel].sum()),
                  "kept_share_of_servable": float(v[sel].sum() / servable), "kept_share_of_total": float(v[sel].sum() / total)}


def load_problem(scenario: str, params: Mapping[str, Any] | None = None):
    """Problem of one demand scenario (mode TBD and eps for A and m*), with the stage 4 model and full demand."""
    import json

    import pandas as pd

    from bikezones.models import choice as CH
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = params or load_params()
    cells, main, model, demands = CH.load_inputs(params)
    dem = demands[scenario]
    P = single_zone_access(model)
    reach = np.asarray(P.sum(axis=1)).ravel() > 0
    T, pair_info = keep_pairs(dem.T, reach, float(params["optimisation"]["od_pairs_demand_share_kept"]))
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    occ = occ[occ.scenario == scenario]
    A = np.zeros((len(model.cells), HOURS))
    rows = model.cells.get_indexer(occ.cell)
    if (rows < 0).any():
        raise KeyError("occupancy cell not in the stage 4 cell index")
    A[rows, occ.hour.to_numpy()] = occ.m.to_numpy(float)
    summ = json.loads((paths.TABLES / "capacity_summary.json").read_text(encoding="utf-8"))
    m_star = summ["cases"][f"{scenario}/mode"]["m_star"]
    pb = Problem(T=T, P=P, A=A, m_star=m_star, cand_ids=np.asarray(model.cands))
    return pb, model, dem, main, pair_info


def plan_record(pb: Problem, sol: Solution, model, dem, params: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict]]:
    """MILP part of a curve point: solver result, logit coverage of the MILP plan, its zones (MILP sizes)."""
    from bikezones.models import choice as CH
    zones = sol.zones(pb.cand_ids)
    ev = CH.evaluate(model, dem, list(zones)) if zones else {"D": 0.0}
    rec = {"milp_zones": len(zones), "milp_objective": round(sol.objective, 3),
           "milp_dual_bound": round(sol.dual_bound, 3), "mip_gap": sol.mip_gap, "optimal": sol.optimal,
           "status": sol.status, "seconds": round(sol.seconds, 1), "D_logit_milp_plan": round(float(ev["D"]), 3)}
    idx = {c: n for n, c in enumerate(pb.cand_ids)}
    rows = [{"plan": "milp", "cand_id": c, "size": k, "load_max_mean": float(sol.load[idx[c]])}
            for c, k in zones.items()]
    return rec, rows


def final_record(pb: Problem, plans: Mapping[str, Any], model, dem, servable: float,
                 params: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict]]:
    """Logit part of a curve point. `plans`: start name -> LogitPlan after the local search.

    Loss rule (default): the plan with the largest D_net is the final plan (ties: the first start); zones above the
    largest class stay, sized "over" (= largest class spaces). Hard rule: the plan with the largest D among those
    with no zone above the largest class.
    Sizes and loads are the logit ones."""
    from bikezones.models import choice as CH
    from bikezones.optimize.scenarios import OVER, spaces_of
    loss = params["optimisation"].get("capacity_rule", "hard") == "loss"
    ok = list(plans) if loss else [k for k in plans if not plans[k].over_capacity]
    if not ok:
        raise RuntimeError("every start ends with a zone above the largest size class")
    won = max(ok, key=lambda k: plans[k].D_net if loss else plans[k].D)
    r = plans[won]
    ids = [pb.cand_ids[s] for s in r.cands]
    ev = CH.evaluate(model, dem, ids) if ids else {"D": 0.0, "D_pt": 0.0, "share": 0.0}
    spaces = sum(spaces_of(list(r.sizes), params["capacity"]["size_classes_spaces"]))
    area = params["capacity"]["area_m2_per_space"]
    rec = {"zones": len(ids), "start_won": won,
           **{f"over_capacity_{k}": p.over_capacity for k, p in plans.items()},
           **{f"D_{k}_start": round(p.D_start, 3) for k, p in plans.items()},
           **{f"D_{k}_searched": round(p.D, 3) for k, p in plans.items()},
           **{f"moves_{k}": p.moves for k, p in plans.items()},
           "D_logit": round(float(ev["D"]), 3), "share_of_all": round(float(ev["share"]), 5),
           "share_of_servable": round(float(ev["D"]) / servable, 5) if servable else 0.0,
           "D_point": round(float(ev["D_pt"]), 3),
           **({"D_net": round(r.D_net, 3), "lost": round(r.lost, 3),
               "share_net_of_all": round(r.D_net / float(dem.total), 5),
               **{f"D_net_{k}_searched": round(p.D_net, 3) for k, p in plans.items()}} if loss else {}),
           # all size classes from params: under the loss rule pb keeps only the largest class
           "by_size": {k: int((r.sizes == k).sum()) for k in (*params["capacity"]["size_classes_spaces"], OVER)},
           "spaces": int(spaces), "area_m2": {lv: round(spaces * float(area[lv]), 1) for lv in ("low", "mode", "high")}}
    rows = [{"plan": "final", "cand_id": c, "size": k, "load_max_mean": float(v)}
            for c, k, v in zip(ids, r.sizes, r.load)]
    return rec, rows


def diminishing_returns(curve: Sequence[dict], total: float, relative: float = 0.5,
                        key: str | None = None) -> dict[str, Any]:
    """H4: coverage gained per extra zone between consecutive zone counts, in percentage points of all trips.

    key: the coverage column; default D_net when every curve point has it (loss rule), else D_logit.

    N_star_registered: the pre-registered rule (first step below 1 pp per zone; 0 here, uninformative).
    N_star: the rule changed after the results: the start of the first step whose gain per
    zone is below `relative` x the largest gain per zone on the curve."""
    key = key or ("D_net" if curve and all("D_net" in c for c in curve) else "D_logit")
    pts = sorted((c["n_zones"], c[key]) for c in curve)
    steps = []
    for (n0, d0), (n1, d1) in zip([(0, 0.0), *pts[:-1]], pts):
        steps.append({"from": n0, "to": n1, "pp_per_zone": round(100 * (d1 - d0) / total / (n1 - n0), 4)})
    below = [s["from"] for s in steps if s["pp_per_zone"] < 1.0]
    top = max((s["pp_per_zone"] for s in steps), default=0.0)
    rel = [s["from"] for s in steps if s["pp_per_zone"] < relative * top]
    return {"coverage": key, "steps": steps, "max_pp_per_zone": top, "relative_threshold": relative,
            "N_star": rel[0] if rel else None, "N_star_registered": below[0] if below else None}


def run(scenario: str = "P50", zone_counts: Sequence[int] | None = None, write: bool = True) -> dict[str, Any]:
    import json

    import pandas as pd

    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    opt = params["optimisation"]
    zone_counts = list(zone_counts or opt["zone_counts"])
    pb, model, dem, main, pair_info = load_problem(scenario, params)
    rule = opt.get("capacity_rule", "hard")
    if rule not in ("hard", "loss"):
        raise ValueError(f"optimisation.capacity_rule {rule!r}: expected 'hard' or 'loss'")
    m_star_all = dict(pb.m_star)
    if rule == "loss":   # MILP start without capacity rows and with one size class (sizes from the logit loads)
        big = max(m_star_all, key=m_star_all.get)
        pb = Problem(T=pb.T, P=pb.P, A=pb.A, m_star={big: m_star_all[big]}, cand_ids=pb.cand_ids,
                     hard_capacity=False)
    lay = layout(pb)
    size = {"candidates": pb.n_cand, "binaries": lay.n_x, "u": len(lay.u_cells), "z": len(lay.z_cell),
            "y": len(lay.y_t)}
    print(json.dumps({"scenario": scenario, "pairs": pair_info, "size": size}, indent=1), flush=True)
    from bikezones.optimize.logit_search import LogitSearch
    from bikezones.optimize.scenarios import evaluator_for
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    search = LogitSearch(model.W, model.p.exp_v0, dem.T, pb.A, m_star_all, rule=rule,
                         evaluator=evaluator_for(model, dem, occ, scenario),
                         spaces=params["capacity"]["size_classes_spaces"],
                         checked_moves=int(opt.get("search_loss_checked_moves", 5)))
    t0 = time.perf_counter()
    logit_order = search.greedy(max(zone_counts))     # the logit greedy plan for N is the first N entries
    print(json.dumps({"logit_greedy_zones": len(logit_order), "seconds": round(time.perf_counter() - t0, 1)}),
          flush=True)
    curve, plan_rows = [], []
    prev: list[int] = []          # open candidates of the previous (smaller) N's MILP plan
    hours = None                  # capacity hours found so far are valid rows for every N
    for n in sorted(zone_counts):
        start = greedy(pb, n, lay, start=prev)
        print(json.dumps({"n_zones": n, "step": "milp started"}), flush=True)
        sol = solve(pb, n, time_limit=opt["time_limit_s"], mip_rel_gap=opt["mip_rel_gap"], lay=lay, hours=hours,
                    start_x=plan_x(pb, start))
        prev, hours = [int(s) for s in np.flatnonzero(sol.x.sum(1) > 0.5)], sol.hours
        rec, rows = plan_record(pb, sol, model, dem, params)
        t0 = time.perf_counter()
        searched = {"milp": search.run(prev), "logit_greedy": search.run(logit_order[:n])}
        frec, frows = final_record(pb, searched, model, dem, pair_info["trips_servable"], params)
        rec = {"scenario": scenario, "n_zones": n, "start_zones": len(start),
               "start_objective": round(sol.start_objective, 3), **rec, **frec,
               "search_seconds": round(time.perf_counter() - t0, 1)}
        curve.append(rec)
        plan_rows += [{"scenario": scenario, "n_zones": n, **r} for r in rows + frows]
        print(json.dumps(rec), flush=True)
    summary = {"scenario": scenario, "capacity_rule": rule, "pairs": pair_info, "size": size, "curve": curve,
               "h4": diminishing_returns(curve, dem.total, float(opt["h4_relative_gain_threshold"]))}
    if write:
        write_outputs(paths.TABLES, scenario, pd.DataFrame(plan_rows), summary)
    return summary


def refinal(scenario: str = "P50", write: bool = True) -> dict[str, Any]:
    """Repeat only the logit part of every curve point from the stored MILP plans (plan = milp): logit greedy start,
    local search on three starts (MILP plan, logit greedy, the final plan found before the correction), final
    record. Used after the zone-load correction; the MILP start does not depend on loads under the loss rule. The MILP fields
    of the curve are kept; the final fields and rows are replaced. Returns old and new D_net per N."""
    import json

    import pandas as pd

    from bikezones.optimize.logit_search import LogitSearch
    from bikezones.optimize.scenarios import evaluator_for
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    opt = params["optimisation"]
    pb, model, dem, main, pair_info = load_problem(scenario, params)
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    search = LogitSearch(model.W, model.p.exp_v0, dem.T, pb.A, dict(pb.m_star), rule=opt.get("capacity_rule", "hard"),
                         evaluator=evaluator_for(model, dem, occ, scenario),
                         spaces=params["capacity"]["size_classes_spaces"],
                         checked_moves=int(opt.get("search_loss_checked_moves", 5)))
    plans = pd.read_parquet(paths.TABLES / "plans.parquet")
    plans = plans[plans.scenario == scenario]
    siting = json.loads((paths.TABLES / "siting_summary.json").read_text(encoding="utf-8"))[scenario]
    curve = siting["curve"]
    order = search.greedy(max(r["n_zones"] for r in curve))
    idx = {c: k for k, c in enumerate(pb.cand_ids)}
    rows, change = [], []
    for rec in curve:
        n = rec["n_zones"]
        milp = plans[(plans.n_zones == n) & (plans.plan == "milp")]
        prev = sorted(idx[c] for c in milp.cand_id)
        before = sorted(idx[c] for c in plans[(plans.n_zones == n) & (plans.plan == "final")].cand_id)
        # third start: the final plan found before the correction (so the result is never below it)
        searched = {"milp": search.run(prev), "logit_greedy": search.run(order[:n]), "previous_final": search.run(before)}
        frec, frows = final_record(pb, searched, model, dem, pair_info["trips_servable"], params)
        old = {k: rec.get(k) for k in ("D_net", "spaces", "by_size")}
        rec.update(frec)
        change.append({"n_zones": n, "D_net_old": old["D_net"], "D_net_new": rec["D_net"],
                       "spaces_old": old["spaces"], "spaces_new": rec["spaces"], "by_size_new": rec["by_size"]})
        rows += [{"scenario": scenario, "n_zones": n, **r} for r in milp.drop(columns=["scenario", "n_zones"])
                 .to_dict("records") + frows]
        print(json.dumps(change[-1]), flush=True)
    siting["h4"] = diminishing_returns(curve, dem.total, float(opt["h4_relative_gain_threshold"]))
    siting["refinal"] = "2026-11-26: final step repeated with zone loads from served trips only"
    if write:
        write_outputs(paths.TABLES, scenario, pd.DataFrame(rows), siting)
    return {"scenario": scenario, "change": change}


def write_outputs(folder, scenario: str, plans, summary: Mapping[str, Any]) -> None:
    """Write one scenario's plans and summary, keeping the other scenarios already in the files.

    plans.parquet holds all scenarios (column `scenario`); siting_summary.json is {scenario: summary}.
    A summary file in the old single-scenario layout is read as {its scenario: it}.
    """
    import json
    from pathlib import Path

    import pandas as pd
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plans_path, summary_path = folder / "plans.parquet", folder / "siting_summary.json"
    if plans_path.exists():
        old = pd.read_parquet(plans_path)
        plans = pd.concat([old[old["scenario"] != scenario], plans], ignore_index=True)
    plans.to_parquet(plans_path, index=False)
    all_summaries: dict[str, Any] = {}
    if summary_path.exists():
        old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        all_summaries = {old_summary["scenario"]: old_summary} if "scenario" in old_summary else old_summary
    all_summaries[scenario] = dict(summary)
    summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bikezones.optimize.facility")
    ap.add_argument("--scenario", default="P50")
    ap.add_argument("--zones", type=lambda s: [int(x) for x in s.split(",")], help="e.g. 20 or 5,10,20")
    ap.add_argument("--no-write", action="store_true", help="trial run, writes nothing")
    ap.add_argument("--refinal", action="store_true", help="repeat only the logit part from the stored MILP plans")
    a = ap.parse_args(argv)
    if a.refinal:
        refinal(a.scenario, write=not a.no_write)
    else:
        run(a.scenario, a.zones, write=not a.no_write)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

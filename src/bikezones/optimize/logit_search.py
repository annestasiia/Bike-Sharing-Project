"""Stage 6: local search on the exact logit coverage, started from the MILP plan.

The MILP (optimize/facility.py) maximises a linear surrogate of the stage 4 coverage: access summed over zones
(u_i <= sum_s p_is) and min(u_i, v_j) for a pair. The coverage reported everywhere is the logit value
  D(S) = sum_ij T_ij a_i a_j,   a_i = X_i / (exp V_0 + X_i),   X_i = sum_{s in S} W_is      (models/choice.py, mu = 0)
which saturates when zones are close and takes the product of the two ends. Plans that are near-equal for the MILP
can rank differently under D. This search improves the MILP plan under D itself:

  move     close one open zone o and open a candidate n that shares at least one reachable cell with o
           (the number of zones stays N);
  value    exact change of D on full demand, computed on the cells whose access changes;
  capacity logit load of zone s at hour h: L_s(h) = sum_j r_j A_j(h) P(s | j),  P(s | j) = W_js / (exp V_0 + X_j),
           r_j = served share of the trips ending in j (only trips with a zone at both ends are made). Two rules (params optimisation.capacity_rule):
           loss (default) - any load is allowed; the objective is D_net = D - Erlang B losses
             (optimize/scenarios.py, zones sized by their own loads, "over" zones get the largest class). Swaps with
             exact dD > 0 are ranked by dD; the best `checked_moves` of them are scored by exact D_net and the best
             one that raises D_net is taken;
           hard - the old rule: a move is allowed if no zone it touches ends above m*_L, the largest class (or above
             its own load before the move, if it was already above); the objective is D;
  order    zones in candidate index order; for each, the best improving move over its neighbours is taken;
           passes repeat until a pass makes no move (a local optimum for this neighbourhood).
Sizes: each zone gets the smallest class whose m*_k holds max_h L_s(h) ("over" if none). With mu = 0 the size does
not enter the choice, so size changes never change D and need no move of their own.
The result is the best plan found under the logit, not a proven optimum.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from bikezones.optimize.scenarios import OVER, ScenarioEvaluator

LOAD_TOL = 1e-9


@dataclass
class LogitPlan:
    cands: np.ndarray        # open candidate indices, ascending
    sizes: np.ndarray        # size class per open candidate ('over' if the load exceeds the largest class)
    load: np.ndarray         # max_h logit load per open candidate
    D: float                 # logit coverage, trips per day
    D_start: float           # logit coverage of the start plan
    moves: int               # accepted moves
    passes: int              # passes over all zones (the last one makes no move)
    D_net: float = float("nan")        # D - Erlang B losses (nan without an evaluator)
    lost: float = float("nan")
    D_net_start: float = float("nan")

    @property
    def over_capacity(self) -> int:
        return int((self.sizes == OVER).sum())


class LogitSearch:
    """Logit coverage, logit loads and the swap search for one demand matrix.

    W: cells x candidates walk weights exp(-lambda t) (models.choice.ChoiceModel.W, mu = 0); exp_v0: exp(V_0);
    T: cells x cells trips per day (full demand); A: cells x 24 occupancy contribution A_j(h); m_star: size -> m*_k."""

    def __init__(self, W: sparse.spmatrix, exp_v0: float, T: sparse.spmatrix, A: np.ndarray,
                 m_star: Mapping[str, float], rule: str = "hard", evaluator: ScenarioEvaluator | None = None,
                 spaces: Mapping[str, int] | None = None, checked_moves: int = 5):
        self.W = sparse.csr_matrix(W)
        self.Wc = sparse.csc_matrix(W)
        self.c0 = float(exp_v0)
        self.T = sparse.csr_matrix(T)
        self.Tt = sparse.csr_matrix(self.T.T)
        self.arr_total = np.asarray(self.T.sum(axis=0)).ravel()   # trips ending in each cell per day
        self.A = np.asarray(A, float)
        n = self.W.shape[0]
        if self.T.shape != (n, n) or self.A.shape[0] != n:
            raise ValueError("W must be cells x candidates, T cells x cells, A cells x hours")
        self.sizes = tuple(sorted(m_star, key=m_star.get))
        self.m_star = dict(m_star)
        self.cap_max = self.m_star[self.sizes[-1]]
        if rule not in ("hard", "loss"):
            raise ValueError(f"capacity rule {rule!r}: expected 'hard' or 'loss'")
        if rule == "loss" and (evaluator is None or spaces is None):
            raise ValueError("the loss rule needs an evaluator and the spaces per class")
        if checked_moves < 1:
            raise ValueError("checked_moves must be at least 1")
        self.rule, self.ev, self.spaces, self.checked_moves = rule, evaluator, spaces, int(checked_moves)
        B = sparse.csr_matrix(self.W, copy=True)
        B.data[:] = 1.0
        self.neighbours = sparse.csr_matrix(B.T @ B)       # candidates sharing at least one reachable cell

    # --- exact evaluation (used for start, end and tests) ---
    def access(self, open_: Sequence[int]) -> np.ndarray:
        z = np.zeros(self.W.shape[1])
        z[list(open_)] = 1.0
        x = self.W @ z
        return x / (self.c0 + x)

    def value(self, open_: Sequence[int]) -> float:
        a = self.access(open_)
        return float(a @ (self.T @ a))

    def loads(self, open_: Sequence[int]) -> np.ndarray:
        """L_s(h) for the zones in `open_` (in that order) x 24, from served arrivals only:
        L_s(h) = sum_j r_j A_j(h) P(s | j), r_j = (T' a)_j / (T' 1)_j. The hard rule's incremental checks in `greedy` and `_try` still use r_j = 1 (all arrivals), an
        upper bound kept for that comparison rule only."""
        cols = list(open_)
        if not cols:
            return np.zeros((0, self.A.shape[1]))
        x = self.W[:, cols] @ np.ones(len(cols))
        a = x / (self.c0 + x)
        served_in = self.Tt @ a
        r = np.divide(served_in, self.arr_total, out=np.zeros_like(served_in), where=self.arr_total > 0)
        return np.asarray(self.W[:, cols].T @ (self.A * (r / (self.c0 + x))[:, None]))

    def size_of(self, load: float) -> str:
        for k in self.sizes:
            if self.m_star[k] >= load - LOAD_TOL * max(1.0, load):
                return k
        return OVER

    def net(self, open_: Sequence[int]) -> dict:
        """Exact D, losses and D_net of a plan, zones sized by their own loads (loss rule)."""
        return self.ev.evaluate_sized(list(open_), self.m_star, self.spaces)

    # --- greedy start ---
    def greedy(self, n_zones: int) -> list[int]:
        """Logit greedy: add the candidate with the largest gain in D (hard rule: whose own logit load fits the
        largest class; adding a zone only lowers the loads of the others), until n_zones are open or no candidate
        gains. Under the loss rule there is no capacity check (the search then works on D_net).
        Returns candidates in the order opened, so the plan for any smaller N is a prefix. Ties: lowest index."""
        nc = self.W.shape[1]
        X = np.zeros(self.W.shape[0])
        a = np.zeros_like(X)
        g = np.zeros_like(X)
        cols = [self._col(s) for s in range(nc)]
        Tcc = [self.T[r][:, r].toarray() for r, _ in cols]
        chosen: list[int] = []
        is_open = np.zeros(nc, bool)
        while len(chosen) < n_zones:
            best, best_s = 0.0, -1
            for s in range(nc):
                r, w = cols[s]
                if is_open[s] or not len(r):
                    continue
                Xc = X[r] + w
                da = Xc / (self.c0 + Xc) - a[r]
                dD = float(da @ g[r] + da @ (Tcc[s] @ da))
                if dD > best * (1 + 1e-12) + 1e-15 and (
                        self.rule == "loss"
                        or (w @ (self.A[r] / (self.c0 + Xc)[:, None])).max() <= self.cap_max * (1 + LOAD_TOL)):
                    best, best_s = dD, s
            if best_s < 0:
                break
            r, w = cols[best_s]
            X[r] += w
            da = X[r] / (self.c0 + X[r]) - a[r]
            a[r] += da
            dav = np.zeros_like(X)
            dav[r] = da
            g += self.T @ dav + self.Tt @ dav
            chosen.append(best_s)
            is_open[best_s] = True
        return chosen

    # --- search ---
    def _col(self, s: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.Wc.indptr[s], self.Wc.indptr[s + 1]
        return self.Wc.indices[lo:hi], self.Wc.data[lo:hi]

    def run(self, start: Sequence[int], max_passes: int | None = None) -> LogitPlan:
        nc = self.W.shape[1]
        is_open = np.zeros(nc, bool)
        is_open[list(start)] = True
        if is_open.sum() != len(set(start)):
            raise ValueError("start holds repeated candidates")
        X = self.W @ is_open.astype(float)
        den = self.c0 + X
        a = X / den
        g = self.T @ a + self.Tt @ a                       # dD/da
        D = float(a @ (self.T @ a))
        D_start = D
        L = {int(s): row for s, row in zip(np.flatnonzero(is_open), self.loads(np.flatnonzero(is_open)))}
        loss = self.rule == "loss"
        net = net_start = self.net(np.flatnonzero(is_open))["D_net"] if loss else float("nan")
        moves = passes = 0
        while max_passes is None or passes < max_passes:
            passes += 1
            moved = False
            for o in np.flatnonzero(is_open):
                if not is_open[o]:
                    continue
                best = None
                lo, hi = self.neighbours.indptr[o], self.neighbours.indptr[o + 1]
                tried = []
                for n in self.neighbours.indices[lo:hi]:
                    if is_open[n]:
                        continue
                    res = self._try(int(o), int(n), X, den, a, g, is_open, L)
                    if res is not None:
                        tried.append(res)
                        if best is None or res[0] > best[0]:
                            best = res
                if loss:
                    best, best_net = None, float("-inf")
                    base = set(np.flatnonzero(is_open).tolist()) - {int(o)}
                    tried.sort(key=lambda r: (-r[0], r[1]))
                    for res in tried[:self.checked_moves]:
                        if res[0] <= 1e-9 * max(1.0, D):
                            break
                        v = self.net(sorted(base | {res[1]}))["D_net"]
                        if v > net + 1e-9 * max(1.0, abs(net)) and (best is None or v > best_net):
                            best, best_net = res, v
                    if best is not None:
                        net = best_net
                if best is not None and best[0] > 1e-9 * max(1.0, D):
                    dD, n, C, Xc, newL = best
                    da = Xc / (self.c0 + Xc) - a[C]
                    X[C], den[C], a[C] = Xc, self.c0 + Xc, a[C] + da
                    dav = np.zeros(len(a))
                    dav[C] = da
                    g += self.T @ dav + self.Tt @ dav
                    D += dD
                    is_open[o], is_open[n] = False, True
                    L.pop(int(o), None)
                    L.update(newL)
                    moves += 1
                    moved = True
            if not moved:
                break
        cands = np.flatnonzero(is_open)
        D_exact = self.value(cands)
        if not np.isclose(D, D_exact, rtol=1e-6, atol=1e-6):
            raise RuntimeError(f"incremental coverage drifted: {D} vs {D_exact}")
        load = self.loads(cands).max(axis=1) if len(cands) else np.zeros(0)
        ev = self.net(cands) if self.ev is not None else None
        if loss and not np.isclose(ev["D_net"], net, rtol=1e-9, atol=1e-9):
            raise RuntimeError(f"D_net of the final plan {ev['D_net']} != tracked {net}")
        return LogitPlan(cands=cands, sizes=np.array([self.size_of(v) for v in load], dtype=object), load=load,
                         D=D_exact, D_start=D_start, moves=moves, passes=passes,
                         D_net=float(ev["D_net"]) if ev else float("nan"), lost=float(ev["lost"]) if ev else float("nan"),
                         D_net_start=float(net_start) if loss else float("nan"))

    def _try(self, o, n, X, den, a, g, is_open, L):
        """Change of D for closing o and opening n, and the new loads of the zones it touches; None if it does not
        raise D or (hard rule) overfills a zone. Under the loss rule loads are not tracked (D_net is exact)."""
        ro, wo = self._col(o)
        rn, wn = self._col(n)
        C = np.union1d(ro, rn)
        dX = np.zeros(len(C))
        dX[np.searchsorted(C, ro)] -= wo
        dX[np.searchsorted(C, rn)] += wn
        Xc = X[C] + dX
        Xc[np.abs(Xc) < 1e-15] = 0.0
        da = Xc / (self.c0 + Xc) - a[C]
        dD = float(da @ g[C] + da @ (self.T[C][:, C] @ da))
        if dD <= 0:
            return None
        if self.rule == "loss":
            return dD, n, C, Xc, {}
        # loads of open zones (after the move) that reach a changed cell
        inv_new, inv_old = 1.0 / (self.c0 + Xc), 1.0 / den[C]
        Wsub = self.W[C]
        touched = np.unique(Wsub.indices)
        touched = touched[is_open[touched] & (touched != o)]
        newL = {}
        if len(touched):
            dl = np.asarray(Wsub[:, touched].T @ (self.A[C] * (inv_new - inv_old)[:, None]))
            for k, s in enumerate(touched):
                row = L[int(s)] + dl[k]
                if row.max() > max(self.cap_max, L[int(s)].max()) * (1 + LOAD_TOL):
                    return None
                newL[int(s)] = row
        pos = np.searchsorted(C, rn)
        rown = wn @ (self.A[rn] * inv_new[pos][:, None])
        if rown.max() > self.cap_max * (1 + LOAD_TOL):
            return None
        newL[n] = rown
        return dD, n, C, Xc, newL

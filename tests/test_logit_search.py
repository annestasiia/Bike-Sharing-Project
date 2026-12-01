import itertools

import numpy as np
import pytest
from scipy import sparse

from bikezones.optimize import scenarios as SC
from bikezones.optimize.logit_search import LogitSearch
from bikezones.utils.params import load_params

M_STAR = {"S": 6.169, "M": 14.072, "L": 31.0661}     # stage 5 m*_k at eps 0.05
EXP_V0 = float(np.exp(-0.77 * 2.5))                  # access params at their mode (lambda, t50)


def toy(seed_offset=0, n_cells=8, n_cand=7, a_scale=4.0):
    """Cells x candidates walk weights exp(-lambda t), OD trips, occupancy contributions."""
    rng = np.random.default_rng(load_params()["seed"] + seed_offset)
    t = rng.uniform(0, 8, (n_cells, n_cand))
    W = np.exp(-0.77 * t) * (rng.random((n_cells, n_cand)) < 0.5)
    W[-1, :] = 0                                      # a cell no candidate reaches
    T = rng.uniform(0, 10, (n_cells, n_cells)) * (rng.random((n_cells, n_cells)) < 0.6)
    np.fill_diagonal(T, 0)
    A = rng.uniform(0, a_scale, (n_cells, 1)) * rng.uniform(0.5, 1.5, (n_cells, 24))
    return sparse.csr_matrix(W), sparse.csr_matrix(T), A


def search(seed_offset=0, m_star=M_STAR, **kw):
    W, T, A = toy(seed_offset, **kw)
    return LogitSearch(W, EXP_V0, T, A, m_star)


def feasible(ls, plan):
    return len(plan) == 0 or ls.loads(plan).max() <= ls.cap_max * (1 + 1e-9)


def test_value_and_loads_follow_the_stage4_formulas():
    ls = search(0)
    plan = [1, 4]
    W, T, A = ls.W.toarray(), ls.T.toarray(), ls.A
    X = W[:, plan].sum(1)
    a = X / (EXP_V0 + X)
    assert ls.value(plan) == pytest.approx(a @ T @ a)
    P = W[:, plan] / (EXP_V0 + X)[:, None]            # P(s | j)
    r = (T.T @ a) / T.sum(0)                           # served share of the trips ending in each cell
    assert ls.loads(plan) == pytest.approx(P.T @ (A * r[:, None]))
    assert ls.value([]) == 0.0


@pytest.mark.parametrize("seed_offset", [0, 1, 2, 3])
def test_search_never_loses_keeps_n_and_ends_in_a_local_optimum(seed_offset):
    ls = search(seed_offset)
    start = [0, 2, 5]
    r = ls.run(start)
    assert r.D >= r.D_start - 1e-12
    assert r.D_start == pytest.approx(ls.value(start))
    assert r.D == pytest.approx(ls.value(r.cands))
    assert len(r.cands) == len(start)
    assert feasible(ls, r.cands)
    # no single feasible swap with a neighbour improves the result
    nb = ls.neighbours.toarray() > 0
    plan = set(r.cands.tolist())
    for o in plan:
        for n in np.flatnonzero(nb[o]):
            if n in plan:
                continue
            new = sorted(plan - {o} | {int(n)})
            if feasible(ls, new):
                assert ls.value(new) <= r.D + 1e-9 * max(1.0, r.D)


def test_capacity_blocks_moves_that_overfill_a_zone():
    # only class S: a zone can hold 6.169 bikes; heavy arrivals make most plans infeasible
    ls = search(0, m_star={"S": M_STAR["S"]}, a_scale=12.0)
    for start in itertools.combinations(range(ls.W.shape[1]), 2):
        if feasible(ls, list(start)):
            r = ls.run(list(start))
            assert feasible(ls, r.cands)
            assert r.over_capacity == 0


def test_zone_sizes_are_the_smallest_class_holding_the_logit_load():
    ls = search(1)
    r = ls.run([0, 3])
    for s, k, load in zip(r.cands, r.sizes, r.load):
        assert ls.m_star[k] >= load - 1e-9
        smaller = [c for c in ls.sizes if ls.m_star[c] < ls.m_star[k]]
        assert all(ls.m_star[c] < load for c in smaller)
        assert load == pytest.approx(ls.loads([*r.cands]).max(1)[list(r.cands).index(s)])


def test_moves_only_go_to_candidates_sharing_a_cell():
    # two candidates with disjoint reach: no move between them, the plan stays
    W = sparse.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))
    T = sparse.csr_matrix(([5.0, 50.0], ([0, 1], [0, 1])), shape=(3, 3))   # the second candidate serves more
    ls = LogitSearch(W, EXP_V0, T, np.zeros((3, 24)), M_STAR)
    r = ls.run([0])
    assert list(r.cands) == [0] and r.moves == 0
    W2 = sparse.csr_matrix(np.array([[1.0, 0.5], [0.0, 1.0], [0.0, 0.0]]))  # now they share cell 0
    r2 = LogitSearch(W2, EXP_V0, T, np.zeros((3, 24)), M_STAR).run([0])
    assert list(r2.cands) == [1] and r2.moves == 1


@pytest.mark.parametrize("seed_offset", [0, 1, 2])
def test_greedy_takes_the_best_feasible_step_each_time(seed_offset):
    ls = search(seed_offset)
    order = ls.greedy(4)
    assert len(set(order)) == len(order) <= 4
    for k, s in enumerate(order):
        before = order[:k]
        gains = {c: ls.value(before + [c]) - ls.value(before) for c in range(ls.W.shape[1])
                 if c not in before and feasible(ls, [c, *before])}
        assert ls.value(before + [s]) - ls.value(before) == pytest.approx(max(gains.values()))
    assert feasible(ls, order)


def test_greedy_skips_a_zone_that_would_overfill():
    # cell 1 sends heavy arrivals to candidate 0 only; with class S alone candidate 0 cannot be opened
    W = sparse.csr_matrix(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    T = sparse.csr_matrix(([50.0, 1.0], ([0, 2], [1, 2])), shape=(3, 3))
    A = np.zeros((3, 24)); A[1] = 20.0
    ls = LogitSearch(W, EXP_V0, T, A, {"S": M_STAR["S"]})
    assert ls.greedy(2) == [1]


@pytest.mark.parametrize("seed_offset,n_zones", [(0, 2), (1, 2), (2, 3), (3, 3)])
def test_search_against_full_enumeration(seed_offset, n_zones):
    """Local search from every feasible start never ends below its start, and from the best start it stays there;
    the share of starts that reach the enumerated optimum is reported, not asserted (a local method)."""
    ls = search(seed_offset)
    plans = [list(c) for c in itertools.combinations(range(ls.W.shape[1]), n_zones) if feasible(ls, list(c))]
    values = {tuple(p): ls.value(p) for p in plans}
    best = max(values.values())
    hits = 0
    for p in plans:
        r = ls.run(p)
        assert r.D >= values[tuple(p)] - 1e-12 and r.D <= best + 1e-9
        hits += r.D >= best - 1e-9
    top = max(plans, key=lambda p: values[tuple(p)])
    assert ls.run(top).D == pytest.approx(best)
    print(f"seed {seed_offset}, N {n_zones}: {hits}/{len(plans)} starts reach the optimum")


SPACES = {"S": 10, "M": 20, "L": 40}


def loss_search(seed_offset=0, m_star=M_STAR, a_scale=4.0, checked=5):
    W, T, A = toy(seed_offset, a_scale=a_scale)
    arr = A / A.sum() * T.sum()                          # any non-negative arrival shape works for the toy
    ev = SC.ScenarioEvaluator(W, EXP_V0, T, A, arr)
    return LogitSearch(W, EXP_V0, T, A, m_star, rule="loss", evaluator=ev, spaces=SPACES, checked_moves=checked), ev


def net_of(ev, plan, m_star=M_STAR):
    return ev.evaluate_sized(list(plan), m_star, SPACES)["D_net"]


@pytest.mark.parametrize("seed_offset", [0, 1, 2, 3])
def test_loss_rule_search_raises_net_coverage_and_reports_it_exactly(seed_offset):
    ls, ev = loss_search(seed_offset, a_scale=12.0)
    start = [0, 2, 5]
    r = ls.run(start)
    assert r.D_net_start == pytest.approx(net_of(ev, start))
    assert r.D_net >= r.D_net_start - 1e-12
    assert r.D_net == pytest.approx(net_of(ev, r.cands)) and r.D == pytest.approx(ls.value(r.cands))
    assert r.lost == pytest.approx(r.D - r.D_net) and r.lost >= 0
    assert len(r.cands) == len(start)


def test_loss_rule_allows_zones_above_the_largest_class():
    # only class S and heavy arrivals: the hard rule cannot open candidate 0, the loss rule can
    W = sparse.csr_matrix(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    T = sparse.csr_matrix(([50.0, 1.0], ([0, 2], [1, 2])), shape=(3, 3))
    A = np.zeros((3, 24)); A[1] = 20.0
    ev = SC.ScenarioEvaluator(W, EXP_V0, T, A, np.full((3, 24), 1.0))
    soft = LogitSearch(W, EXP_V0, T, A, {"S": M_STAR["S"]}, rule="loss", evaluator=ev, spaces={"S": 10})
    assert soft.greedy(2)[0] == 0
    r = soft.run([0])
    assert list(r.sizes) == [SC.OVER] and r.over_capacity == 1 and 0 < r.lost < r.D


def test_loss_rule_takes_the_swap_with_the_best_net_among_the_checked_ones():
    """No checked swap that raises D_net is left untaken at the end (local optimum among the checked moves)."""
    ls, ev = loss_search(1, a_scale=12.0, checked=50)
    r = ls.run([0, 2])
    nb = ls.neighbours.toarray() > 0
    plan = set(r.cands.tolist())
    for o in plan:
        for n in np.flatnonzero(nb[o]):
            if n in plan:
                continue
            new = sorted(plan - {o} | {int(n)})
            if ls.value(new) > r.D + 1e-9 * max(1.0, r.D):
                assert net_of(ev, new) <= r.D_net + 1e-9 * max(1.0, r.D_net)


def test_loss_rule_needs_an_evaluator_and_a_known_rule():
    W, T, A = toy(0)
    with pytest.raises(ValueError):
        LogitSearch(W, EXP_V0, T, A, M_STAR, rule="loss")
    with pytest.raises(ValueError):
        LogitSearch(W, EXP_V0, T, A, M_STAR, rule="soft")

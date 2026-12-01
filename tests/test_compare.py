from itertools import combinations

import numpy as np
import pytest
from scipy import sparse

from bikezones.optimize import compare as CP
from bikezones.optimize import scenarios as SC
from bikezones.optimize.logit_search import LogitSearch
from bikezones.utils.params import load_params

EXP_V0 = float(np.exp(-0.77 * 2.5))


def toy_point(seed_offset=0, n_cells=9, n_cand=7):
    rng = np.random.default_rng(load_params()["seed"] + seed_offset)
    P = rng.uniform(0.05, 0.7, (n_cells, n_cand)) * (rng.random((n_cells, n_cand)) < 0.45)
    O = rng.uniform(0, 10, n_cells) * (rng.random(n_cells) < 0.85)
    return sparse.csr_matrix(P), O


def point_value(P, O, open_):
    x = np.zeros(P.shape[1])
    x[list(open_)] = 1
    return float(O @ np.minimum(1.0, P @ x))


def brute_point(P, O, n):
    return max(point_value(P, O, c) for k in range(n + 1) for c in combinations(range(P.shape[1]), k))


@pytest.mark.parametrize("seed_offset,n", [(0, 1), (0, 2), (1, 3), (2, 2), (3, 4)])
def test_point_milp_matches_full_enumeration(seed_offset, n):
    P, O = toy_point(seed_offset)
    r = CP.solve_point(P, O, n)
    assert r["optimal"]
    assert len(r["cands"]) <= n
    assert r["objective"] == pytest.approx(brute_point(P, O, n), rel=1e-9)
    assert point_value(P, O, r["cands"]) == pytest.approx(r["objective"], rel=1e-9)


def test_point_milp_never_returns_less_than_its_start():
    P, O = toy_point(4)
    start = CP.point_greedy(P, O, 3)
    r = CP.solve_point(P, O, 3, start=start)
    assert r["start_objective"] == pytest.approx(point_value(P, O, start))
    assert r["objective"] >= r["start_objective"] - 1e-9
    with pytest.raises(ValueError):
        CP.solve_point(P, O, 1, start=[0, 1])


def test_point_greedy_is_nested_and_takes_the_best_gain_first():
    P, O = toy_point(5)
    long, short = CP.point_greedy(P, O, 5), CP.point_greedy(P, O, 2)
    assert long[:2] == short
    first = max(range(P.shape[1]), key=lambda s: (point_value(P, O, [s]), -s))
    assert long[0] == first


def evaluator(seed_offset=0, n_cells=8, n_cand=7):
    rng = np.random.default_rng(load_params()["seed"] + 10 + seed_offset)
    t = rng.uniform(0, 8, (n_cells, n_cand))
    W = sparse.csr_matrix(np.exp(-0.77 * t) * (rng.random((n_cells, n_cand)) < 0.5))
    T = sparse.csr_matrix(rng.uniform(0, 10, (n_cells, n_cells)) * (rng.random((n_cells, n_cells)) < 0.6))
    occ = rng.uniform(0, 6, (n_cells, 1)) * rng.uniform(0.5, 1.5, (n_cells, 24))
    arr = rng.uniform(0, 2, (n_cells, 24))
    return SC.ScenarioEvaluator(W, EXP_V0, T, occ, arr), W, T, occ


M_STAR = {"S": 6.0, "M": 14.0, "L": 31.0}
SPACES = {"S": 10, "M": 20, "L": 40}


def test_score_matches_the_evaluator_and_point_coverage_bounds_pair_coverage():
    ev, W, T, _ = evaluator(0)
    O = np.asarray(T.sum(axis=1)).ravel()
    plan = [0, 2, 5]
    r = CP.score(ev, O, plan, M_STAR, SPACES)
    ref = ev.evaluate_sized(plan, M_STAR, SPACES)
    assert r["D"] == pytest.approx(ref["D"]) and r["D_net"] == pytest.approx(ref["D_net"])
    x = np.asarray(W[:, plan].sum(axis=1)).ravel()
    assert r["D_pt"] == pytest.approx(O @ (x / (EXP_V0 + x)))
    assert r["D_pt"] >= r["D"] - 1e-12           # a_j <= 1 at the other end
    assert r["D_net"] <= r["D"] + 1e-12


def test_greedy_under_the_loss_rule_ignores_capacity():
    ev, W, T, occ = evaluator(1)
    tiny = {"S": 1e-6, "M": 2e-6, "L": 3e-6}       # no zone fits: the hard rule would open nothing
    hard = LogitSearch(W, EXP_V0, T, occ, tiny)
    loss = LogitSearch(W, EXP_V0, T, occ, tiny, rule="loss", evaluator=ev, spaces=SPACES)
    assert hard.greedy(3) == []
    assert len(loss.greedy(3)) == 3


def test_overlap_share_and_h2_rule():
    nb = {"a": {"b"}, "b": {"a", "c"}, "c": {"b"}, "d": set()}
    assert CP.overlap_share(["a", "a", "d"], ["b", "d"], nb) == pytest.approx(2 / 3)
    assert CP.overlap_share([], ["a"], nb) == 0.0
    assert CP.h2_rejected(0.8, 0.099)
    assert not CP.h2_rejected(0.79, 0.0)       # sets differ enough
    assert not CP.h2_rejected(1.0, 0.10)       # overstatement large enough


def test_zone_equivalent_interpolates_from_zero():
    curve = [(5, 10.0), (10, 30.0), (20, 50.0)]
    assert CP.zone_equivalent(curve, 5.0) == pytest.approx(2.5)
    assert CP.zone_equivalent(curve, 20.0) == pytest.approx(7.5)
    assert CP.zone_equivalent(curve, 50.0) == pytest.approx(20.0)
    assert CP.zone_equivalent(curve, 60.0) is None

import numpy as np
import pytest
from scipy import sparse

from bikezones.optimize import h6 as H6
from bikezones.optimize.logit_search import LogitSearch
from bikezones.optimize.scenarios import ScenarioEvaluator
from bikezones.utils.params import load_params

EXP_V0 = float(np.exp(-0.77 * 2.5))
M_STAR = {"S": 6.0, "M": 14.0, "L": 31.0}
SPACES = {"S": 10, "M": 20, "L": 40}


def toy(seed_offset=0, n_cells=10, n_base=7, extra_weight=None):
    """Toy problem; the last column is the extra candidate, with walk weight `extra_weight` to every cell."""
    rng = np.random.default_rng(load_params()["seed"] + 20 + seed_offset)
    t = rng.uniform(0, 8, (n_cells, n_base))
    Wb = np.exp(-0.77 * t) * (rng.random((n_cells, n_base)) < 0.5)
    col = np.full((n_cells, 1), extra_weight if extra_weight is not None else 0.0)
    W = sparse.csr_matrix(np.hstack([Wb, col]))
    T = sparse.csr_matrix(rng.uniform(0, 10, (n_cells, n_cells)) * (rng.random((n_cells, n_cells)) < 0.6))
    A = rng.uniform(0, 6, (n_cells, 1)) * rng.uniform(0.5, 1.5, (n_cells, 24))
    R = rng.uniform(0, 2, (n_cells, 24))
    return W, T, A, R, n_base


def test_added_heads_returns_only_new_kept_points():
    old = {"a": "a", "b": "a", "c": "c"}
    new = {"a": "a", "b": "a", "c": "c", "d": "d", "e": "d"}
    assert H6.added_heads(old, new) == ["d"]


def test_added_heads_stops_when_an_existing_point_moves():
    old = {"a": "a", "b": "a", "c": "c"}
    with pytest.raises(RuntimeError):
        H6.added_heads(old, {"a": "a", "b": "d", "c": "c", "d": "d"})
    with pytest.raises(RuntimeError):
        H6.added_heads(old, {"a": "a", "b": "a"})          # a main candidate's member disappears


def test_useless_extra_candidate_gives_identical_plans():
    W, T, A, R, nb = toy(0, extra_weight=0.0)
    plans = H6.paired_plans(W, EXP_V0, T, A, R, M_STAR, SPACES, nb, [1, 2, 3])
    for n, p in plans.items():
        assert set(p[H6.PLAN_LTS]) == set(p[H6.PLAN_NO_LTS])
        assert len(p[H6.PLAN_LTS]) <= n and max(p[H6.PLAN_NO_LTS]) < nb


def test_dominant_extra_candidate_enters_the_plan():
    W, T, A, R, nb = toy(1, extra_weight=50.0)
    plans = H6.paired_plans(W, EXP_V0, T, A, R, M_STAR, SPACES, nb, [1, 2])
    assert all(nb in p[H6.PLAN_NO_LTS] for p in plans.values())
    assert all(nb not in p[H6.PLAN_LTS] for p in plans.values())


def test_lts_plan_is_the_greedy_search_plan_on_the_main_candidates_alone():
    W, T, A, R, nb = toy(2, extra_weight=3.0)
    n = 3
    plans = H6.paired_plans(W, EXP_V0, T, A, R, M_STAR, SPACES, nb, [n])
    Wb = W[:, :nb]
    ev = ScenarioEvaluator(Wb, EXP_V0, T, A, R)
    s = LogitSearch(Wb, EXP_V0, T, A, M_STAR, rule="loss", evaluator=ev, spaces=SPACES)
    assert sorted(plans[n][H6.PLAN_LTS]) == sorted(int(c) for c in s.run(s.greedy(n)).cands)


def test_verdict_rejects_only_when_every_n_of_every_scenario_overlaps_enough():
    ok = {"n_below_90": []}
    assert H6.verdict({"P10": ok, "P50": ok, "P90": ok}) == {
        "scenarios": ["P10", "P50", "P90"], "complete": True, "below_90": {}, "h6_rejected_by_rule": True}
    v = H6.verdict({"P10": ok, "P50": {"n_below_90": [5]}, "candidates": {}})
    assert not v["h6_rejected_by_rule"] and v["below_90"] == {"P50": [5]} and not v["complete"]

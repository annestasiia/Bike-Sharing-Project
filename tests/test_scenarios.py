import math

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from bikezones.optimize import scenarios as SC
from bikezones.optimize.logit_search import LogitSearch
from bikezones.utils.params import load_params

EXP_V0 = float(np.exp(-0.77 * 2.5))


def toy(seed_offset=0, n_cells=8, n_cand=7):
    rng = np.random.default_rng(load_params()["seed"] + seed_offset)
    t = rng.uniform(0, 8, (n_cells, n_cand))
    W = np.exp(-0.77 * t) * (rng.random((n_cells, n_cand)) < 0.5)
    T = rng.uniform(0, 10, (n_cells, n_cells)) * (rng.random((n_cells, n_cells)) < 0.6)
    occ = rng.uniform(0, 6, (n_cells, 1)) * rng.uniform(0.5, 1.5, (n_cells, 24))
    arr = rng.uniform(0, 2, (n_cells, 24))
    return sparse.csr_matrix(W), sparse.csr_matrix(T), occ, arr


def evaluator(seed_offset=0):
    W, T, occ, arr = toy(seed_offset)
    return SC.ScenarioEvaluator(W, EXP_V0, T, occ, arr), (W, T, occ, arr)


@pytest.mark.parametrize("c,L", [(1, 0.7), (2, 1.0), (5, 3.2), (10, 14.0), (40, 31.0)])
def test_erlang_b_matches_the_closed_form(c, L):
    closed = (L ** c / math.factorial(c)) / sum(L ** k / math.factorial(k) for k in range(c + 1))
    assert SC.erlang_b(c, np.array([L]))[0] == pytest.approx(closed, rel=1e-12)


def test_erlang_b_edges_and_monotonicity():
    assert SC.erlang_b(0, np.array([2.0]))[0] == 1.0
    assert SC.erlang_b(5, np.array([0.0]))[0] == 0.0
    loads = np.linspace(0, 30, 31)
    assert np.all(np.diff(SC.erlang_b(10, loads)) >= 0)                       # more load, more blocking
    assert np.all(SC.erlang_b(20, loads) <= SC.erlang_b(10, loads) + 1e-15)   # more spaces, less blocking


def test_gross_coverage_and_loads_are_those_of_the_logit_search():
    ev, (W, T, occ, _) = evaluator(1)
    ls = LogitSearch(W, EXP_V0, T, occ, {"S": 6.0, "M": 14.0, "L": 31.0})
    plan = [0, 3, 5]
    r = ev.evaluate(plan, [10, 10, 10])
    assert r["D"] == pytest.approx(ls.value(plan), rel=1e-12)
    assert r["load_max"] == pytest.approx(ls.loads(plan).max(axis=1), rel=1e-12)


def test_no_spaces_lose_every_served_trip_and_many_spaces_lose_none():
    ev, _ = evaluator(2)
    plan = [1, 2, 4]
    none = ev.evaluate(plan, [0, 0, 0])
    assert none["lost"] == pytest.approx(none["D"], rel=1e-12) and none["D_net"] == pytest.approx(0, abs=1e-9)
    big = ev.evaluate(plan, [500, 500, 500])
    assert big["lost"] == pytest.approx(0, abs=1e-9) and big["D_net"] == pytest.approx(big["D"])


def test_fewer_spaces_never_serve_more():
    ev, _ = evaluator(3)
    plan = [0, 2, 6]
    nets = [ev.evaluate(plan, [c] * 3)["D_net"] for c in (1, 3, 10, 20, 40)]
    assert np.all(np.diff(nets) >= -1e-12)


def test_empty_plan_and_mismatched_sizes():
    ev, _ = evaluator(0)
    assert ev.evaluate([], [])["D_net"] == 0.0
    with pytest.raises(ValueError):
        ev.evaluate([0, 1], [10])


def test_regret_and_recommended_plan_by_hand():
    cross = pd.DataFrame({
        "n_zones": [5] * 6,
        "plan_scenario": ["P10", "P10", "P50", "P50", "P90", "P90"],
        "eval_scenario": ["P10", "P90", "P10", "P90", "P10", "P90"],
        "D_net": [10.0, 30.0, 9.0, 38.0, 6.0, 40.0]})
    reg = SC.regret(cross)
    got = reg.set_index(["plan_scenario", "eval_scenario"]).regret
    assert got[("P10", "P90")] == 10.0 and got[("P50", "P10")] == 1.0 and got[("P90", "P10")] == 4.0
    assert (reg.regret >= 0).all()
    rec = SC.recommended(reg)
    assert rec[rec.recommended].plan_scenario.tolist() == ["P50"]        # max regrets 10 / 2 / 4


def test_recommended_ties_go_to_p50():
    cross = pd.DataFrame({"n_zones": [5] * 4, "plan_scenario": ["P10", "P10", "P50", "P50"],
                          "eval_scenario": ["P10", "P50", "P10", "P50"], "D_net": [5.0, 5.0, 5.0, 5.0]})
    rec = SC.recommended(SC.regret(cross))
    assert rec[rec.recommended].plan_scenario.tolist() == ["P50"]


def test_matching_is_one_to_one_within_ring_one():
    nb = {"a": {"b"}, "b": {"a", "c"}, "c": {"b"}, "d": set()}
    # two reference zones in cell a, one other zone in the adjacent cell b: only one can be matched
    m = SC.match_count(["a", "a"], ["b"], nb)
    assert sorted(m.tolist()) == [-1, 0]
    assert SC.match_count(["a", "d"], ["c", "d"], nb).tolist() == [-1, 1]    # c is two steps from a


def test_robust_core_needs_a_partner_in_every_other_plan():
    plans = pd.DataFrame({"scenario": ["P50", "P50", "P10", "P10", "P90", "P90"], "n_zones": [2] * 6,
                          "cand_id": ["x1", "x2", "y1", "y2", "z1", "z2"]})
    cell_of = {"x1": "a", "x2": "d", "y1": "b", "y2": "d", "z1": "a", "z2": "c"}
    nb = {"a": {"b"}, "b": {"a", "c"}, "c": {"b"}, "d": set()}
    rec = pd.DataFrame({"n_zones": [2], "plan_scenario": ["P50"], "recommended": [True]})
    core = SC.robust_core(plans, rec, cell_of, nb)
    assert core.set_index("cand_id").in_core.to_dict() == {"x1": True, "x2": False}    # d has no partner in P90


@pytest.mark.parametrize("share,verdict", [(0.5, "supported"), (0.49, "inconclusive"), (1 / 3, "inconclusive"),
                                           (0.33, "rejected")])
def test_h5_thresholds(share, verdict):
    assert SC.h5_verdict(share) == verdict


def test_size_of_and_spaces_of():
    m = {"S": 6.0, "M": 14.0, "L": 31.0}
    assert [SC.size_of(v, m) for v in (0.0, 6.0, 6.1, 31.0, 31.5)] == ["S", "S", "M", "L", SC.OVER]
    assert SC.spaces_of(["S", SC.OVER, "M"], {"S": 10, "M": 20, "L": 40}) == [10, 40, 20]


def test_evaluate_sized_uses_each_zone_s_own_load():
    ev, _ = evaluator(0)
    m = {"S": 6.0, "M": 14.0, "L": 31.0}
    plan = [0, 3]
    r = ev.evaluate_sized(plan, m, {"S": 10, "M": 20, "L": 40})
    loads = ev.evaluate(plan, [40, 40])["load_max"]
    assert r["sizes"] == [SC.size_of(v, m) for v in loads]
    assert ev.loads_max(plan) == pytest.approx(loads)
    again = ev.evaluate(plan, SC.spaces_of(r["sizes"], {"S": 10, "M": 20, "L": 40}))
    assert r["D_net"] == pytest.approx(again["D_net"])


def test_load_counts_served_trips_only():
    """Two cells, trips 0 -> 1 and 1 -> 0. A zone reaching only cell 1 serves no trip (no zone at the other end),
    so nothing parks there: load 0, losses 0. With a second zone at cell 0 the served share of arrivals in each cell
    is a_other, and the load is P(s | j) a_other A_j."""
    import numpy as np
    from scipy import sparse

    from bikezones.optimize.scenarios import ScenarioEvaluator
    W = sparse.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))     # cand 0 reaches cell 1, cand 1 reaches cell 0
    T = sparse.csr_matrix(np.array([[0.0, 4.0], [4.0, 0.0]]))
    occ = np.ones((2, 24))
    ev = ScenarioEvaluator(W, 1.0, T, occ, occ)
    assert ev.loads([0]).max() == pytest.approx(0.0)
    assert ev.evaluate([0], [10])["lost"] == pytest.approx(0.0)
    # both zones: a = 1/2 in both cells, P(s | j) = 1/2, r_j = a_other = 1/2 -> load 1/4 per hour
    assert ev.loads([0, 1]) == pytest.approx(np.full((2, 24), 0.25))
    r = ev.evaluate([0, 1], [10, 10])
    assert r["into"] == pytest.approx([1.0, 1.0])               # 4 trips x 1/2 x 1/2 ending in each zone

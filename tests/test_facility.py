import itertools

import numpy as np
import pytest
from scipy import sparse

from bikezones.optimize import facility as F
from bikezones.utils.params import load_params

M_STAR = {"S": 6.169, "M": 14.072, "L": 31.0661}     # stage 5 m*_k at eps 0.05


def flat(a_per_hour):
    return np.tile(np.asarray(a_per_hour, float)[:, None], (1, 24))


def test_hand_case_access_limits_the_pair():
    # cells 0 -> 1, 10 trips; one candidate reaches both cells with p = 0.8; no capacity pressure
    pb = F.Problem(T=sparse.csr_matrix(([10.0], ([0], [1])), shape=(2, 2)),
                   P=sparse.csr_matrix([[0.8], [0.8]]), A=flat([0.0, 1.0]), m_star=M_STAR)
    sol = F.solve(pb, n_zones=1)
    assert sol.objective == pytest.approx(8.0)
    assert sol.optimal and list(sol.sizes) == ["S"]


def test_hand_case_capacity_limits_the_pair():
    # arrivals of cell 1 would put 20 bikes in the zone; only class S exists: z <= 6.169 / 20
    pb = F.Problem(T=sparse.csr_matrix(([10.0], ([0], [1])), shape=(2, 2)),
                   P=sparse.csr_matrix([[0.8], [0.8]]), A=flat([0.0, 20.0]), m_star={"S": M_STAR["S"]})
    sol = F.solve(pb, n_zones=1)
    assert sol.objective == pytest.approx(10 * M_STAR["S"] / 20)
    assert sol.load[0] == pytest.approx(M_STAR["S"])
    # with all classes the zone grows to L and access limits again; it is shrunk to the smallest class holding 16
    pb.m_star = M_STAR; pb.__post_init__()
    sol = F.solve(pb, n_zones=1)
    assert sol.objective == pytest.approx(8.0) and list(sol.sizes) == ["L"]


def toy(seed_offset=0):
    """6 cells, 5 candidates; capacity binds for some plans."""
    rng = np.random.default_rng(load_params()["seed"] + seed_offset)
    T = rng.uniform(0, 10, (6, 6)) * (rng.random((6, 6)) < 0.6)
    np.fill_diagonal(T, 0)
    P = rng.uniform(0.2, 0.9, (6, 5)) * (rng.random((6, 5)) < 0.45)
    P[5, :] = 0                                        # a cell no candidate reaches
    A = rng.uniform(0, 12, (6, 1)) * rng.uniform(0.5, 1.5, (6, 24))
    return F.Problem(T=sparse.csr_matrix(T), P=sparse.csr_matrix(P), A=A, m_star=M_STAR)


def brute_force(pb, n_zones):
    lay = F.layout(pb)
    best, best_x = -1.0, None
    K = len(pb.sizes)
    for combo in itertools.product(range(K + 1), repeat=pb.n_cand):     # 0 = closed, k = size k-1
        if sum(c > 0 for c in combo) > n_zones:
            continue
        x = np.zeros((pb.n_cand, K))
        for s, c in enumerate(combo):
            if c:
                x[s, c - 1] = 1
        v = F.solve(pb, n_zones, fixed_x=x, lay=lay).objective
        if v > best + 1e-9:
            best, best_x = v, x
    return best, best_x


@pytest.mark.parametrize("seed_offset,n_zones", [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)])
def test_milp_matches_full_enumeration(seed_offset, n_zones):
    """Done criterion of stage 6: 5 candidates, 6 cells, solver = full enumeration."""
    pb = toy(seed_offset)
    best, _ = brute_force(pb, n_zones)
    sol = F.solve(pb, n_zones)
    assert sol.objective == pytest.approx(best, rel=1e-7, abs=1e-7)
    assert sol.optimal
    assert (sol.sizes != "").sum() <= n_zones


def test_capacity_binds_in_the_toy():
    pb = toy(0)
    small = F.Problem(T=pb.T, P=pb.P, A=pb.A, m_star={"S": M_STAR["S"]})
    assert F.solve(small, 3).objective < F.solve(pb, 3).objective - 1e-6


def test_shrunk_plan_keeps_the_objective():
    pb = toy(1)
    sol = F.solve(pb, 3)
    K = len(pb.sizes)
    x = np.zeros((pb.n_cand, K))
    for s, size in enumerate(sol.sizes):
        if size:
            x[s, pb.sizes.index(size)] = 1
    assert F.solve(pb, 3, fixed_x=x).objective == pytest.approx(sol.objective, rel=1e-7)
    assert all(pb.m_star[size] >= sol.load[s] - 1e-6 for s, size in enumerate(sol.sizes) if size)


def test_unreachable_cell_is_never_served():
    pb = toy(0)
    lay = F.layout(pb)
    assert 5 not in lay.y_i and 5 not in lay.y_j and 5 not in lay.u_cells


def test_zero_zones_serve_nothing_and_more_zones_never_hurt():
    pb = toy(2)
    vals = [F.solve(pb, n).objective for n in range(0, 6)]
    assert vals[0] == pytest.approx(0.0)
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def test_single_zone_access_is_the_stage4_access_of_a_one_zone_plan():
    import pandas as pd
    from bikezones.models import choice as C
    p = C.AccessParams(lam=0.77, t50=2.5, mu=0.0, walk_m_per_min=75.0, t_max=8.0, cap_ref=20.0)
    walk = pd.DataFrame({"cell_id": [0, 1, 1, 2], "cand_id": ["A", "A", "B", "B"], "dist_m": [50.0, 200.0, 90.0, 700.0]})
    model = C.ChoiceModel(walk, [0, 1, 2], ["A", "B"], p)
    P = F.single_zone_access(model).toarray()
    for s, cid in enumerate(["A", "B"]):
        a, _ = model.access(model.zone_vector([cid]))
        assert P[:, s] == pytest.approx(a)
    both, _ = model.access(model.zone_vector(["A", "B"]))
    assert (np.minimum(P.sum(1), 1) >= both - 1e-12).all()      # the linear access bounds the logit from above


@pytest.mark.parametrize("seed_offset,n_zones", [(0, 2), (1, 3), (2, 3)])
def test_adding_violated_hours_gives_the_all_hours_answer(seed_offset, n_zones):
    pb = toy(seed_offset)
    pb.A = pb.A * np.linspace(0.3, 1.7, 24)[None, :] ** np.arange(6)[:, None] % 9   # peaks at different hours
    lazy = F.solve(pb, n_zones, hours=[0])
    full = F.solve(pb, n_zones, hours=range(24))
    assert lazy.objective == pytest.approx(full.objective, rel=1e-7, abs=1e-7)
    assert lazy.optimal and full.optimal
    assert all(pb.m_star[s] >= lazy.load[i] - 1e-6 for i, s in enumerate(lazy.sizes) if s)


def test_initial_hours_are_the_peak_hours_of_arrival_cells():
    pb = toy(0)
    lay = F.layout(pb)
    assert F.initial_hours(pb, lay) == sorted(set(np.argmax(pb.A[lay.v_cells], axis=1).tolist()))


# --- start plans ---

def uncapacitated_value(pb, cands):
    """sum_ij T_ij min(a_i, a_j), a_i = min(1, sum_s p_is) over cands: the greedy objective."""
    a = np.minimum(1.0, np.asarray(pb.P[:, list(cands)].sum(axis=1)).ravel()) if cands else np.zeros(pb.T.shape[0])
    T = pb.T.tocoo()
    return float((T.data * np.minimum(a[T.row], a[T.col])).sum())


@pytest.mark.parametrize("seed_offset", [0, 1, 2])
def test_greedy_takes_the_best_single_step(seed_offset):
    pb = toy(seed_offset)
    for n in (1, 2, 3):
        plan = F.greedy(pb, n)
        assert len(plan) <= n and len(set(plan)) == len(plan)
        prefix = plan[:-1]
        best = max(uncapacitated_value(pb, prefix + [s]) for s in range(pb.n_cand) if s not in prefix)
        assert uncapacitated_value(pb, plan) == pytest.approx(best)


def test_greedy_keeps_the_start_and_stops_without_gain():
    pb = toy(0)
    plan = F.greedy(pb, 3, start=[4])
    assert plan[0] == 4 and len(plan) <= 3
    full = F.greedy(pb, pb.n_cand)
    assert uncapacitated_value(pb, full) == pytest.approx(uncapacitated_value(pb, range(pb.n_cand)))


@pytest.mark.parametrize("seed_offset,n_zones", [(0, 2), (1, 3), (2, 3)])
def test_start_plan_gives_the_same_optimum_and_never_less(seed_offset, n_zones):
    pb = toy(seed_offset)
    opt = F.solve(pb, n_zones)
    for cands in ([], F.greedy(pb, n_zones), [0], list(range(n_zones))):
        sol = F.solve(pb, n_zones, start_x=F.plan_x(pb, cands))
        assert sol.optimal and sol.objective == pytest.approx(opt.objective, rel=1e-7)
        assert sol.objective >= sol.start_objective - 1e-9
    # a time limit too short to search still returns at least the start plan
    start = F.plan_x(pb, F.greedy(pb, n_zones))
    fixed = F.solve(pb, n_zones, fixed_x=start).objective
    sol = F.solve(pb, n_zones, start_x=start, time_limit=1e-3)
    assert sol.objective >= fixed - 1e-7 and sol.start_objective == pytest.approx(fixed, rel=1e-9)


def test_start_plan_with_too_many_zones_is_refused():
    pb = toy(0)
    with pytest.raises(ValueError):
        F.solve(pb, 1, start_x=F.plan_x(pb, [0, 1]))


def test_writing_one_scenario_keeps_the_others(tmp_path):
    import json

    import pandas as pd
    old = {"scenario": "P50", "curve": [1]}           # old single-scenario layout
    (tmp_path / "siting_summary.json").write_text(json.dumps(old), encoding="utf-8")
    F.write_outputs(tmp_path, "P50", pd.DataFrame({"scenario": ["P50"] * 2, "n_zones": [5, 10]}), old)
    F.write_outputs(tmp_path, "P10", pd.DataFrame({"scenario": ["P10"], "n_zones": [5]}), {"scenario": "P10"})
    F.write_outputs(tmp_path, "P10", pd.DataFrame({"scenario": ["P10"], "n_zones": [10]}), {"scenario": "P10"})
    plans = pd.read_parquet(tmp_path / "plans.parquet")
    assert sorted(map(tuple, plans[["scenario", "n_zones"]].values.tolist())) == [
        ("P10", 10), ("P50", 5), ("P50", 10)]
    summ = json.loads((tmp_path / "siting_summary.json").read_text(encoding="utf-8"))
    assert set(summ) == {"P10", "P50"} and summ["P50"]["curve"] == [1]


def _final_plan(D, sizes, D_net=float("nan")):
    from bikezones.optimize.logit_search import LogitPlan
    return LogitPlan(cands=np.arange(len(sizes)), sizes=np.array(sizes, dtype=object), load=np.ones(len(sizes)),
                     D=D, D_start=D, moves=0, passes=1, D_net=D_net, lost=D - D_net, D_net_start=D_net)


def test_final_plan_under_the_loss_rule_takes_the_best_net_and_keeps_over_zones(monkeypatch):
    from types import SimpleNamespace

    from bikezones.models import choice as CH
    monkeypatch.setattr(CH, "evaluate", lambda model, dem, ids: {"D": 9.0, "D_pt": 9.0, "share": 0.1})
    pb = SimpleNamespace(cand_ids=np.array(["a", "b"]), sizes=("S", "M", "L"))
    params = load_params()
    params["optimisation"]["capacity_rule"] = "loss"
    dem = SimpleNamespace(total=100.0)
    # the MILP start has more gross coverage but loses more at its overfull zone
    rec, rows = F.final_record(pb, {"milp": _final_plan(9.5, ["L", "over"], 7.0),
                                    "logit_greedy": _final_plan(9.0, ["L", "M"], 8.5)}, None, dem, 10.0, params)
    assert rec["start_won"] == "logit_greedy" and rec["D_net"] == pytest.approx(8.5)
    assert rec["share_net_of_all"] == pytest.approx(0.085)
    rec, rows = F.final_record(pb, {"milp": _final_plan(9.5, ["L", "over"], 9.2),
                                    "logit_greedy": _final_plan(9.0, ["L", "M"], 8.5)}, None, dem, 10.0, params)
    assert rec["start_won"] == "milp" and [r["size"] for r in rows] == ["L", "over"]
    big = max(params["capacity"]["size_classes_spaces"].values())
    assert rec["spaces"] == 2 * big and rec["by_size"]["over"] == 1


def test_final_plan_skips_a_start_with_a_zone_above_the_largest_class(monkeypatch):
    from types import SimpleNamespace

    from bikezones.models import choice as CH
    monkeypatch.setattr(CH, "evaluate", lambda model, dem, ids: {"D": 1.0, "D_pt": 1.0, "share": 0.1})
    plan = _final_plan
    pb = SimpleNamespace(cand_ids=np.array(["a", "b"]), sizes=("S", "M", "L"))
    params = load_params()
    params["optimisation"]["capacity_rule"] = "hard"
    rec, rows = F.final_record(pb, {"milp": plan(9.0, ["L", "over"]), "logit_greedy": plan(5.0, ["L", "M"])},
                               None, None, 10.0, params)
    assert rec["start_won"] == "logit_greedy" and rec["over_capacity_milp"] == 1
    assert [r["size"] for r in rows] == ["L", "M"]
    with pytest.raises(RuntimeError):
        F.final_record(pb, {"milp": plan(9.0, ["over", "S"])}, None, None, 10.0, params)


def test_without_hard_capacity_the_milp_ignores_loads_and_marks_over_zones():
    pb = toy(0)
    soft = F.Problem(T=pb.T, P=pb.P, A=pb.A * 50, m_star={"L": pb.m_star["L"]}, cand_ids=pb.cand_ids,
                     hard_capacity=False)
    free = F.Problem(T=pb.T, P=pb.P, A=np.zeros_like(pb.A), m_star={"L": pb.m_star["L"]}, cand_ids=pb.cand_ids)
    a, b = F.solve(soft, 2), F.solve(free, 2)
    assert a.objective == pytest.approx(b.objective)          # same coverage as with no load at all
    assert a.hours == [] and (a.sizes[a.sizes != ""] == "over").any()

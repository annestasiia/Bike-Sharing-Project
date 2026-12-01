"""Stage 4 tests: zone choice, pair coverage and cannibalisation on a toy case computed by hand (offline).

Toy case: cells 0, 1, 2 and zones A, B. Walk speed 1 m/min so metres = minutes; lambda = 1 per min; t50 = 0, so
exp(V_0) = 1; mu = 0. Zone A: 0 min from cell 0, 1 min from cell 1. Zone B: 0 min from cell 2, 1 min from cell 1.
Trips per day: 0 -> 1: 10, 1 -> 2: 20, 0 -> 2: 30.
"""

import numpy as np
import pandas as pd
import pytest

from bikezones.models import choice as M
from bikezones.utils.params import load_params

E = np.exp(-1.0)
P = M.AccessParams(lam=1.0, t50=0.0, mu=0.0, walk_m_per_min=1.0, t_max=10.0, cap_ref=20.0)
WALK = pd.DataFrame({"cell_id": [0, 1, 2, 1], "cand_id": ["A", "A", "B", "B"], "dist_m": [0.0, 1.0, 0.0, 1.0]})
OD = pd.DataFrame({"o": [0, 1, 0], "d": [1, 2, 2], "trips": [10.0, 20.0, 30.0]})


@pytest.fixture
def toy():
    model = M.ChoiceModel(WALK, [0, 1, 2], ["A", "B"], P)
    return model, M.Demand(OD, model.cells)


def test_access_by_hand(toy):
    model, _ = toy
    a, _ = model.access(model.zone_vector(["A"]))
    assert a == pytest.approx([1 / 2, E / (1 + E), 0])
    a, _ = model.access(model.zone_vector(["A", "B"]))
    assert a == pytest.approx([1 / 2, 2 * E / (1 + 2 * E), 1 / 2])


def test_served_demand_by_hand(toy):
    model, dem = toy
    a1 = 2 * E / (1 + 2 * E)
    r = M.evaluate(model, dem, ["A", "B"])
    assert r["D"] == pytest.approx(10 * 0.5 * a1 + 20 * a1 * 0.5 + 30 * 0.5 * 0.5)
    assert r["D_pt"] == pytest.approx(10 * 0.5 + 30 * 0.5 + 20 * a1)      # O_0 = 40, O_1 = 20
    r = M.evaluate(model, dem, ["A"])
    assert r["D"] == pytest.approx(10 * 0.5 * E / (1 + E))                 # cell 2 has no zone: 1->2, 0->2 lost


def test_trips_via_and_cannibalisation_by_hand(toy):
    model, dem = toy
    a1 = 2 * E / (1 + 2 * E)
    pb1 = E / (1 + 2 * E)                                                  # P(B | cell 1) with A and B
    via_b = 10 * (0.5 * pb1) + 20 * (pb1 * 0.5 + a1 * 0.5 - pb1 * 0.5) + 30 * (0.5 * 0.5)
    r = M.evaluate(model, dem, ["A", "B"])
    assert r["via"].loc["B"] == pytest.approx(via_b)
    c = M.cannibalisation(model, dem, ["A"], "B")
    new = r["D"] - 10 * 0.5 * E / (1 + E)
    assert c["new_trips"] == pytest.approx(new)
    assert c["share"] == pytest.approx(1 - new / via_b)
    assert 0 < c["share"] < 0.05                                           # B takes a little of cell 1 from A


def test_single_zone_has_no_cannibalisation(toy):
    model, dem = toy
    assert M.cannibalisation(model, dem, [], "A")["share"] == pytest.approx(0)


def test_t50_is_half_access_and_t_max_cuts():
    p = M.AccessParams(lam=0.8, t50=2.5, mu=0.0, walk_m_per_min=80.0, t_max=4.0, cap_ref=20.0)
    walk = pd.DataFrame({"cell_id": [0, 1], "cand_id": ["A", "A"], "dist_m": [2.5 * 80, 4.5 * 80]})
    model = M.ChoiceModel(walk, [0, 1], ["A"], p)
    a, _ = model.access(model.zone_vector(["A"]))
    assert a == pytest.approx([0.5, 0.0])


def test_capacity_enters_only_with_mu():
    walk = pd.DataFrame({"cell_id": [0], "cand_id": ["A"], "dist_m": [0.0]})
    for mu, expect in [(0.0, 0.5), (1.0, 2 / 3)]:
        p = M.AccessParams(lam=1.0, t50=0.0, mu=mu, walk_m_per_min=1.0, t_max=10.0, cap_ref=20.0)
        model = M.ChoiceModel(walk, [0], ["A"], p)
        assert model.access(model.zone_vector({"A": 40}))[0][0] == pytest.approx(expect)


def test_properties_on_random_case():
    rng = np.random.default_rng(3)
    n_cells, n_cands = 30, 12
    walk = pd.DataFrame([(i, f"z{k}", rng.uniform(0, 600)) for i in range(n_cells) for k in range(n_cands)
                         if rng.random() < 0.4], columns=["cell_id", "cand_id", "dist_m"])
    od = pd.DataFrame([(i, j, rng.uniform(0, 5)) for i in range(n_cells) for j in range(n_cells) if i != j],
                      columns=["o", "d", "trips"])
    model = M.ChoiceModel(walk, range(n_cells), [f"z{k}" for k in range(n_cands)],
                          M.AccessParams.from_params(load_params()))
    dem = M.Demand(od, model.cells)
    prev = 0.0
    for k in range(n_cands):                         # adding a zone never lowers D
        r = M.evaluate(model, dem, [f"z{m}" for m in range(k + 1)])
        assert r["D"] >= prev - 1e-12
        assert r["D"] <= r["D_pt"] + 1e-12 <= dem.total + 1e-9
        assert r["via"].sum() >= r["D"] - 1e-9       # every served trip uses at least one zone
        prev = r["D"]
    assert prev <= M.servable(model, dem) + 1e-9


def test_unknown_zone_is_an_error(toy):
    model, _ = toy
    with pytest.raises(KeyError):
        model.zone_vector(["nope"])

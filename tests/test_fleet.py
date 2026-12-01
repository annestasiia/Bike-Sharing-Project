"""Stage 6 step 6: fleet and rebalancing on plan zones (models/fleet.py)."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from bikezones.models import fleet as F
from bikezones.models.capacity import expected_surplus
from bikezones.models.choice import served

H = 24
TBD = {"low": 1.0, "mode": 2.0, "high": 3.5}


def toy():
    """Two cells, one zone in each (walk weight 1, exp V_0 = 1): a = 1/2, P(s | i) = 1/2 for the own zone.
    4 trips 0 -> 1 start at 8 h, 4 trips 1 -> 0 start at 17 h (ride time ignored: arrival hour = start hour)."""
    W = sparse.identity(2, format="csr")
    T = sparse.csr_matrix(np.array([[0.0, 4.0], [4.0, 0.0]]))
    arr, dep = np.zeros((2, H)), np.zeros((2, H))
    dep[0, 8] = arr[1, 8] = 4.0
    dep[1, 17] = arr[0, 17] = 4.0
    return W, T, arr, dep


def test_toy_by_hand():
    W, T, arr, dep = toy()
    zf = F.zone_flows(W, 1.0, T, arr, dep, [0, 1])
    # T a = (2, 2); departures of zone 0 = P(0 | 0) (T a)_0 = 1/2 x 2 = 1; D = a' T a = 2
    assert zf.D == pytest.approx(2.0)
    assert zf.dep[0, 8] == pytest.approx(1.0) and zf.dep[1, 17] == pytest.approx(1.0)
    assert zf.arr[1, 8] == pytest.approx(1.0) and zf.arr[0, 17] == pytest.approx(1.0)
    assert zf.dep.sum() == pytest.approx(2.0) and zf.arr.sum() == pytest.approx(2.0)
    res = F.plan_fleet(zf, d_net=2.0, ride_h=0.0 + 1e-9, tbd=TBD, spaces=[10, 10])
    # zone 0 loses its bike at 8 h and gets it back at 17 h: start stock 1; zone 1 gains first: start stock 0
    assert res["night_stock"] == pytest.approx(1.0)
    assert res["fleet_mode"] == pytest.approx(1.0)
    assert res["zones_swing_over_spaces"] == 0
    # each zone: A, D ~ Poisson(1) per day -> E[(A - D)+] = Skellam mean surplus
    assert res["moves_upper"] == pytest.approx(2 * expected_surplus(np.array([1.0]), np.array([1.0]))[0])
    assert res["moves_lower"] == 0.0


def test_shared_zone_pools_drift():
    """One zone reachable from both cells takes both ends: its daily in and out are the same trips, and its
    Skellam bound is below the per-cell bound of the same served flows."""
    W = sparse.csr_matrix(np.array([[1.0], [1.0]]))
    T = sparse.csr_matrix(np.array([[0.0, 6.0], [6.0, 0.0]]))
    arr, dep = np.zeros((2, H)), np.zeros((2, H))
    dep[0, 8] = arr[1, 8] = 6.0
    dep[1, 17] = arr[0, 17] = 6.0
    zf = F.zone_flows(W, 1.0, T, arr, dep, [0])
    res = F.plan_fleet(zf, zf.D, 0.1, TBD)
    assert zf.arr.sum(1) == pytest.approx(zf.dep.sum(1))
    assert res["moves_upper"] < res["moves_upper_cells"]
    assert res["pooling_ratio"] < 1.0
    # in and out at the same zone at 8 h and 17 h: no net change, no night stock
    assert res["night_stock"] == pytest.approx(0.0, abs=1e-12)


def random_instance(seed=0, n=12, m=5):
    rng = np.random.default_rng(seed)
    W = sparse.random(n, m, density=0.5, random_state=seed, format="csr")
    W.data = rng.uniform(0.2, 1.0, W.nnz)
    U = rng.uniform(0, 3, (n, n)) * (rng.uniform(size=(n, n)) < 0.4)
    np.fill_diagonal(U, 0)
    T = U + U.T                                       # outbound + return: symmetric
    prof_o, prof_d = rng.dirichlet(np.ones(H), n), rng.dirichlet(np.ones(H), n)
    dep = T.sum(1)[:, None] * prof_o
    arr = T.sum(0)[:, None] * prof_d
    return W, sparse.csr_matrix(T), arr, dep


def test_sums_match_logit_coverage():
    W, T, arr, dep = random_instance()
    open_ = [0, 2, 4]
    zf = F.zone_flows(W, 0.7, T, arr, dep, open_)
    X = np.asarray(W[:, open_].sum(1)).ravel()
    a = X / (0.7 + X)
    assert zf.D == pytest.approx(served(T, a))
    assert zf.arr.sum() == pytest.approx(zf.D) and zf.dep.sum() == pytest.approx(zf.D)
    assert zf.cell_arr.sum() == pytest.approx(zf.D) and zf.cell_dep.sum() == pytest.approx(zf.D)
    # symmetric T: each zone's arrivals equal its departures over the day
    assert zf.arr.sum(1) == pytest.approx(zf.dep.sum(1))


def test_little_and_fleet_levels():
    W, T, arr, dep = random_instance(seed=3)
    zf = F.zone_flows(W, 1.0, T, arr, dep, [1, 3])
    res = F.plan_fleet(zf, 0.99 * zf.D, 0.15, TBD)
    for k in F.TBD_LEVELS:
        assert abs(res[f"little_{k}"]) < 1e-6 * max(1.0, zf.D)
        assert res[f"fleet_{k}"] == pytest.approx(0.99 * zf.D / TBD[k])
    assert res["fleet_low"] > res["fleet_mode"] > res["fleet_high"]
    assert res["night_stock"] >= 0


def test_shape_check():
    W, T, arr, dep = random_instance()
    with pytest.raises(ValueError):
        F.zone_flows(W, 1.0, T, arr[:, :23], dep, [0])


def test_interval_and_recommended():
    rows = pd.DataFrame([
        {"eval_scenario": s, "fleet_low": f * 2, "fleet_mode": f, "fleet_high": f / 1.75}
        for s, f in (("P10", 20.0), ("P50", 30.0), ("P90", 40.0))])
    iv = F.interval(rows)
    assert iv == {"low": pytest.approx(20 / 1.75), "mode_P50": 30.0, "high": 80.0}
    assert F.recommended_plans({"per_n": [{"n_zones": 5, "recommended": "P50"}]}) == {5: "P50"}

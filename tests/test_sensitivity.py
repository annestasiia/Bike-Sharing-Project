"""Stage 7: one-at-a-time sensitivity helpers (optimize/sensitivity.py)."""

import math

import numpy as np
import pandas as pd
import pytest

from bikezones.optimize import sensitivity as S
from bikezones.utils.params import load_params

NB = {"a": {"b"}, "b": {"a", "c"}, "c": {"b"}, "x": set(), "y": set()}


def test_jaccard_by_hand():
    # A = {a, x}, B = {b, y}: a-b adjacent -> one match; J = 1 / (2 + 2 - 1) = 1/3
    assert S.jaccard_tolerant(["a", "x"], ["b", "y"], NB) == pytest.approx(1 / 3)
    assert S.jaccard_tolerant(["a", "c"], ["a", "c"], NB) == 1.0
    # one-to-one: two zones in a, one in b -> one match only; J = 1 / (2 + 1 - 1)
    assert S.jaccard_tolerant(["a", "a"], ["b"], NB) == pytest.approx(0.5)
    assert S.jaccard_tolerant([], [], NB) == 1.0
    assert S.jaccard_tolerant(["x"], ["y"], NB) == 0.0


def test_kendall_common():
    tau, n = S.kendall_common([1, 2, 3, 4], [1, 2, 3, 4])
    assert tau == pytest.approx(1.0) and n == 4
    tau, n = S.kendall_common([1, 2, 3, 4], [4, 3, 2, 1, 9])
    assert tau == pytest.approx(-1.0) and n == 4
    # common items only: 5 and 6 are ignored
    tau, n = S.kendall_common([1, 5, 2, 3], [1, 2, 6, 3])
    assert tau == pytest.approx(1.0) and n == 3
    tau, n = S.kendall_common([1, 2], [2, 1])
    assert math.isnan(tau) and n == 2


def test_with_level_copies():
    params = load_params()
    p = S.with_level(params, "distribution.gamma_per_min", "low")
    assert p["distribution"]["gamma_per_min"]["mode"] == params["distribution"]["gamma_per_min"]["low"]
    assert params["distribution"]["gamma_per_min"]["mode"] != p["distribution"]["gamma_per_min"]["mode"]


def test_variant_lists():
    params = load_params()
    oat, skipped = S.oat_variants(params)
    names = {v.name for v in oat}
    assert "access.logit_mu:high" in names and "access.logit_mu:low" in skipped    # low == mode
    assert not any(v.path in S.NOT_VARIED for v in oat)
    assert all(v.level in ("low", "high") for v in oat)
    st = {v.name: v for v in S.structural_variants(params)}
    assert set(st) == set(S.STRUCTURAL)
    p, spec = S.apply_variant(params, st["size_xl"])
    assert p["capacity"]["size_classes_spaces"]["XL"] == params["sensitivity"]["xl_spaces"]
    assert "XL" not in params["capacity"]["size_classes_spaces"]
    p, spec = S.apply_variant(params, st["lts_high"])
    assert spec.lts_max_m == params["lts"]["max_distance_to_lts2_m"]["high"]
    assert spec.merge_radius_m == params["candidates"]["merge_radius_m"]
    p, _ = S.apply_variant(params, st["share_2030_2050"])
    assert (p["bikeshare_share"]["target_share_of_trips"]["mode"]
            == params["bikeshare_share"]["target_share_scenario_2030_2050"]["mode"])
    p, _ = S.apply_variant(params, st["capacity_hard"])
    assert p["optimisation"]["capacity_rule"] == "hard"


def test_size_factor():
    assert S.size_factor([20, 80], 20, 0.5) == pytest.approx(np.array([1.0, 2.0]))
    assert S.size_factor([10, 40], 20, 0.0) == pytest.approx(np.ones(2))


def test_tornado_orders_by_cost():
    rows = pd.DataFrame([
        {"n_zones": 60, "kind": "oat", "path": "a", "group": "demand", "level": "low", "jaccard": 0.9, "cost_rel": 0.01},
        {"n_zones": 60, "kind": "oat", "path": "a", "group": "demand", "level": "high", "jaccard": 0.8, "cost_rel": 0.02},
        {"n_zones": 60, "kind": "oat", "path": "b", "group": "choice", "level": "high", "jaccard": 0.5, "cost_rel": 0.1},
        {"n_zones": 20, "kind": "oat", "path": "c", "group": "choice", "level": "high", "jaccard": 0.1, "cost_rel": 0.9},
    ])
    t = S.tornado(rows, 60)
    assert list(t.path) == ["b", "a"]
    assert t.set_index("path").loc["a", "jaccard_min"] == 0.8


# --- stage 7 external profile check (optimize/external_check.py) ---

def test_observed_profile_shift_and_weekdays():
    from bikezones.optimize import external_check as X
    # Monday 2014-01-06: 3 bookings at label 08:00, 1 at label 17:00; Saturday 2014-01-11: 100 at 08:00 (ignored)
    idx = pd.to_datetime(["2014-01-06 08:00", "2014-01-06 17:00", "2014-01-11 08:00"])
    s = pd.Series([3.0, 1.0, 100.0], index=idx)
    p0 = X.observed_profile(s, 0)
    assert p0[8] == pytest.approx(0.75) and p0[17] == pytest.approx(0.25) and p0.sum() == pytest.approx(1.0)
    p1 = X.observed_profile(s, 1)      # label = end of hour -> start hours 7 and 16
    assert p1[7] == pytest.approx(0.75) and p1[16] == pytest.approx(0.25)


def test_ks_and_peaks_by_hand():
    from bikezones.optimize import external_check as X
    a = np.zeros(24); a[8] = 1.0
    b = np.zeros(24); b[9] = 1.0
    assert X.ks_distance(a, b) == pytest.approx(1.0)
    assert X.ks_distance(a, a) == 0.0
    c = np.zeros(24); c[[7, 17]] = [0.6, 0.4]
    assert X.peaks(c) == {"am_peak_hour": 7, "pm_peak_hour": 17}
    assert X.window_shares(c, {"am": [7, 9], "pm": [15, 18]}) == {"am": pytest.approx(0.6), "pm": pytest.approx(0.4)}

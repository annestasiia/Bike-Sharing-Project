import json

import numpy as np
import pandas as pd
import pytest

from bikezones.models import capacity as C
from bikezones.models import demand as M
from bikezones.utils import paths
from bikezones.utils.params import load_params

VARIANTS = ("all_modes", "nonmotorized")


def toy_with_rail():
    """Three cells on a line; main station in cell 0, second station in cell 1, plant in cell 2."""
    inp = M.Inputs(
        o=np.array([0, 0, 1, 1, 2, 2]), d=np.array([1, 2, 0, 2, 0, 1]),
        lengths=np.array([[1000, 0, 0, 0, 0], [2000, 0, 0, 0, 0], [1000, 0, 0, 0, 0],
                          [1000, 0, 0, 0, 0], [2000, 0, 0, 0, 0], [1000, 0, 0, 0, 0]], np.float32),
        d_km=np.array([1, 2, 1, 1, 2, 1.0]), order=np.argsort([1, 2, 1, 1, 2, 1], kind="stable"),
        population=np.array([1000.0, 500.0, 0.0]),
        counts={p: np.array([1.0, 1.0, 1.0]) for p in M.PURPOSES},
        plant_share=np.array([0.0, 0.0, 1.0]), other_share=np.array([0.5, 0.5, 0.0]),
        sv_jobs=1000.0, n_cells=3)
    inp.rail = M.Rail(station=np.array([0, 0, 1, 1]), o=np.array([0, 0, 1, 1]), d=np.array([1, 2, 0, 2]),
                      lengths=np.array([[1000, 0, 0, 0, 0], [2000, 0, 0, 0, 0]] * 2, np.float32),
                      d_km=np.array([1, 2, 1, 2.0]), n_stations=2, in_commuters=10000.0)
    params = load_params()
    p = M.mode_draw({k: M.lookup(params, v) for k, v in M.DRAWN.items()})
    p["plant_jobs"] = 400.0
    return inp, p, params


def toy_profiles():
    inp, p, params = toy_with_rail()
    od = M.directed_od(M.run_draw(inp, p, keep_od=True)["od"], 0.0)
    pt = M.pair_trips(inp, p)
    w = C.work_share(pt, p)
    return C.direction_profiles(od, C.split_pairs(inp, pt), w, C.table_profiles(params)), w


@pytest.mark.parametrize("variant", VARIANTS)
def test_table_columns_match_the_published_check_rows(variant):
    dp = load_params()["direction_profile"]
    for name in C.COLUMNS:
        v = np.asarray(dp[variant][name])
        chk = {row: vals[name] for row, vals in dp["published_checks"][variant].items()}
        assert v.sum() == pytest.approx(chk["total"], abs=0.25)          # 24 values rounded to 0.1
        assert v[7:9].sum() == pytest.approx(chk["7_9_am"], abs=0.15)     # hours ending 8, 9 AM
        assert v[15:18].sum() == pytest.approx(chk["3_6_pm"], abs=0.15)   # hours ending 4, 5, 6 PM


def test_hour_ending_8am_is_start_hour_7():
    params = load_params()
    raw = np.asarray(params["direction_profile"]["all_modes"]["hbw_from_home"])
    prof = C.table_profiles(params, "all_modes")["hbw_from_home"]
    assert raw[7] == 14.3                                    # row 'hour ending 8:00 AM' of Table C.11
    assert prof[7] == pytest.approx(14.3 / raw.sum())        # -> start hour 7
    assert int(np.argmax(prof)) == 7
    assert prof[23] == pytest.approx(raw[23] / raw.sum())    # 'hour ending Midnight' -> start hour 23


@pytest.mark.parametrize("variant", VARIANTS)
def test_table_profiles_sum_to_one_and_are_not_negative(variant):
    for v in C.table_profiles(load_params(), variant).values():
        assert v.shape == (24,) and v.sum() == pytest.approx(1.0) and (v >= 0).all()


def test_pair_profiles_sum_to_one_and_are_not_negative():
    dp, _ = toy_profiles()
    for arr in (dp.out, dp.ret):
        assert arr.shape == (len(dp.pairs), 24)
        assert arr.sum(1) == pytest.approx(np.ones(len(dp.pairs)), abs=1e-6)
        assert (arr >= 0).all()


def test_work_share_one_gives_exactly_the_hbw_columns():
    prof = C.table_profiles(load_params())
    od = pd.DataFrame({"o": [0, 1], "d": [1, 0], "outbound": [3.0, 2.0], "ret": [2.0, 3.0]})
    split = pd.DataFrame({"o": [0, 1], "d": [1, 0], "hb": [3.0, 2.0], "rail": [0.0, 0.0]})
    w = np.array([1.0, 1.0])
    dp = C.direction_profiles(od, split, w, prof)
    assert dp.out == pytest.approx(np.tile(prof["hbw_from_home"], (2, 1)))
    assert dp.ret == pytest.approx(np.tile(prof["hbw_to_home"], (2, 1)))
    w0 = C.direction_profiles(od, split, np.zeros(2), prof)               # w = 0: only nonwork
    assert w0.out == pytest.approx(np.tile(prof["hbnw_from_home"], (2, 1)))


def test_rail_rows_use_hbw_only_and_mixed_rows_are_trip_weighted():
    prof = C.table_profiles(load_params())
    od = pd.DataFrame({"o": [0], "d": [1], "outbound": [4.0], "ret": [0.0]})
    split = pd.DataFrame({"o": [0], "d": [1], "hb": [1.0], "rail": [3.0]})
    w = np.array([0.0, 0.2])
    dp = C.direction_profiles(od, split, w, prof)
    home = 0.2 * prof["hbw_from_home"] + 0.8 * prof["hbnw_from_home"]
    assert dp.out[0] == pytest.approx(0.25 * home + 0.75 * prof["hbw_from_home"])


def test_work_share_is_the_work_part_of_attraction():
    inp, p, _ = toy_with_rail()
    pt = M.pair_trips(inp, p)
    w = C.work_share(pt, p)
    assert ((w >= 0) & (w <= 1)).all()
    weights = np.array([p[f"w_{k}"] for k in ("work", *M.PURPOSES)])
    assert (w * pt.attraction).sum() == pytest.approx(weights[0] / weights.sum())   # sum_j w_j A_j = w_work


def test_recomputed_split_matches_stored_od_toy():
    dp, _ = toy_profiles()
    pr = dp.pairs
    assert (pr.hb_out + pr.rail_out).to_numpy() == pytest.approx(pr.outbound.to_numpy(), rel=1e-5)
    assert (pr.hb_ret + pr.rail_ret).to_numpy() == pytest.approx(pr.ret.to_numpy(), rel=1e-5)
    assert pr.rail_out.sum() > 0 and pr.rail_ret.sum() > 0


def test_check_split_rejects_a_mismatch():
    prof = C.table_profiles(load_params())
    od = pd.DataFrame({"o": [0], "d": [1], "outbound": [4.0], "ret": [0.0]})
    split = pd.DataFrame({"o": [0], "d": [1], "hb": [1.0], "rail": [1.0]})
    with pytest.raises(ValueError):
        C.direction_profiles(od, split, np.zeros(2), prof)


STAGE3_FILES = (paths.INTERIM / "demand_od_scenarios.parquet", paths.PROCESSED / "demand_draws.parquet",
                paths.PROCESSED / "demand_scenarios.json", paths.INTERIM / "bike_od.parquet")


def window_meta_ok() -> bool:
    if not all(f.exists() for f in STAGE3_FILES):
        return False
    meta = json.loads((paths.PROCESSED / "demand_scenarios.json").read_text(encoding="utf-8"))
    return all("draws" in meta.get(s, {}) for s in C.SCENARIOS)


@pytest.mark.skipif(not window_meta_ok(), reason="needs make demand with scenario windows")
def test_draw_flows_of_stored_window_draws_add_up():
    """First two draws of each stored scenario window: split check passes, flows add up to the draw's trips."""
    params = load_params()
    inp = M.load_inputs()[0]
    prof = C.table_profiles(params)
    for rows in C.scenario_draws().values():
        assert len(rows) == params["monte_carlo"]["scenario_window_draws"]
        for _, p in rows.iloc[:2].iterrows():
            f = C.draw_flows(inp, p, prof, float(params["monte_carlo"]["od_min_trips"]))
            assert f.max_abs_diff < 1e-4 and f.rail_out > 0
            assert f.arr.sum() == pytest.approx(f.trips, rel=1e-6) and f.dep.sum() == pytest.approx(f.trips, rel=1e-6)


def toy_draw_flows(scale, ride_h, trips):
    arr = np.full((2, 24), scale)
    return C.DrawFlows(arr=arr, dep=arr * 2, ride_h=ride_h, trips=trips, outbound=trips / 2, rail_out=trips / 10,
                       hb_out=trips / 2 - trips / 10, hb_out_work=0.1 * trips, start_out=np.eye(24)[7] * trips / 2,
                       start_ret=np.eye(24)[17] * trips / 2, max_abs_diff=0.0)


def test_mean_flows_average_the_draws_and_weight_ride_time_by_trips():
    parts = [toy_draw_flows(1.0, 0.1, 100.0), toy_draw_flows(3.0, 0.2, 300.0)]
    m = C.mean_flows(parts, stored_trips=200.0)
    assert m.arr == pytest.approx(np.full((2, 24), 2.0)) and m.dep == pytest.approx(np.full((2, 24), 4.0))
    assert m.ride_h == pytest.approx((100 * 0.1 + 300 * 0.2) / 400)
    assert m.trips == pytest.approx(200.0)
    assert m.checks["rail_share_of_outbound"] == pytest.approx(0.2)
    assert m.checks["peak_start_hour_outbound"] == 7 and m.checks["peak_start_hour_return"] == 17
    with pytest.raises(ValueError, match="stored scenario OD"):
        C.mean_flows(parts, stored_trips=250.0)
    with pytest.raises(ValueError):
        C.mean_flows([])


def test_draw_flows_toy_match_the_step_by_step_profiles():
    inp, p, params = toy_with_rail()
    prof = C.table_profiles(params)
    f = C.draw_flows(inp, p, prof, 0.0)
    dp, _ = toy_profiles()
    ride = C.mean_ride_hours(dp, inp, float(p.v_bike))
    arr, dep = C.cell_flows(dp, inp.n_cells, ride)
    assert f.ride_h == pytest.approx(ride) and f.arr == pytest.approx(arr) and f.dep == pytest.approx(dep)


def test_draw_flows_restricted_to_stored_pairs_ignore_the_threshold():
    """With pairs given, only those pairs count and min_trips is not applied (stage 3 thresholds after averaging)."""
    inp, p, params = toy_with_rail()
    prof = C.table_profiles(params)
    full = C.draw_flows(inp, p, prof, 0.0)
    pt = M.pair_trips(inp, p)
    od = M.directed_od(M.od_frame(inp, pt.out_bs, pt.out_bs * (p.shift_share * pt.plant_frac)[inp.d], pt.out_rail), 0.0)
    keep = od.nsmallest(2, "trips")          # the smallest pairs: a threshold would drop them
    f = C.draw_flows(inp, p, prof, 1e9, pairs=keep)
    assert f.trips == pytest.approx(float(keep.trips.sum()), rel=1e-6)
    assert f.arr.sum() == pytest.approx(f.trips, rel=1e-6) and f.trips < full.trips


# --- Step 2: occupancy M_t/M/inf ---

EPS = 0.05
DAY = np.array([0.3, 0.2, 0.2, 0.2, 0.3, 0.6, 2.0, 6.0, 7.0, 4.0, 3.0, 3.0,
                4.0, 3.5, 3.5, 4.5, 6.5, 7.0, 5.0, 3.0, 2.0, 1.2, 0.8, 0.5])   # trips per hour, two peaks


def test_constant_inflow_gives_the_stationary_m_m_inf_mean():
    m = C.periodic_occupancy(np.full(24, 3.0), 11.9)
    assert m == pytest.approx(np.full(24, 3.0 * 11.9), rel=1e-12)


def test_occupancy_is_periodic_and_decays_without_inflow():
    w = 6.0
    m = C.periodic_occupancy(DAY, w)
    a = np.exp(-1 / w)
    m24 = a * m[23] + w * (1 - a) * DAY[23]          # one more hour closes the day
    assert m24 == pytest.approx(m[0], rel=1e-12)
    lam = np.zeros(24)
    lam[0] = 10.0
    m = C.periodic_occupancy(lam, w)
    assert m[2:] / m[1:-1] == pytest.approx(np.full(22, a), rel=1e-12)


def test_occupancy_works_on_many_cells_at_once():
    lam = np.vstack([DAY, 2 * DAY, np.zeros(24)])
    m = C.periodic_occupancy(lam, 8.0)
    assert m[1] == pytest.approx(2 * m[0]) and (m[2] == 0).all()


def simulate_parked(lam, w, days, rng):
    """Poisson arrivals with rate lam[h] in hour h, exponential dwell; parked bikes at every hour start."""
    hours = np.arange(days * 24)
    n = rng.poisson(np.tile(lam, days))
    t_in = np.repeat(hours, n) + rng.random(n.sum())
    t_out = np.sort(t_in + rng.exponential(w, n.sum()))
    return (np.searchsorted(t_in, hours) - np.searchsorted(t_out, hours)).reshape(days, 24)


def test_formula_matches_direct_simulation_within_one_space():
    w = 6.0
    rng = np.random.default_rng(load_params()["seed"])
    counts = simulate_parked(DAY, w, 3000, rng)[10:]   # drop the warm-up days
    m = C.periodic_occupancy(DAY, w)
    assert counts.mean(0) == pytest.approx(m, rel=0.03)
    sim_cap = np.quantile(counts[:, m.argmax()], 1 - EPS, method="higher")
    assert abs(sim_cap - C.capacity_for(m.max(), EPS)) <= 1


def test_capacity_is_the_smallest_c_with_overflow_at_most_eps():
    from scipy.stats import poisson
    for m in (0.5, 3.0, 12.0, 30.0):
        c = int(C.capacity_for(m, EPS))
        assert poisson.sf(c, m) <= EPS < poisson.sf(c - 1, m)
    assert C.capacity_for(0.0, EPS) == 0


def test_max_mean_is_the_inverse_of_capacity():
    for cap in (10, 20, 40):
        m_star = C.max_mean_for(cap, EPS)
        assert C.capacity_for(m_star * (1 - 1e-6), EPS) <= cap
        assert C.capacity_for(m_star * (1 + 1e-4), EPS) > cap


def test_size_class_takes_the_smallest_class_that_holds_the_capacity():
    cls = C.size_class(np.array([0, 10, 11, 20, 40, 41]), {"S": 10, "M": 20, "L": 40})
    assert cls.tolist() == ["S", "S", "M", "M", "L", "over_L"]


def test_arrival_profile_keeps_trips_and_moves_the_ride_share_to_the_next_hour():
    start = np.zeros(24)
    start[7] = 10.0
    arr = C.arrival_profile(start, 0.15)
    assert arr.sum() == pytest.approx(10.0)
    assert arr[7] == pytest.approx(8.5) and arr[8] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        C.arrival_profile(start, 1.2)


def test_dwell_is_a_day_per_trip_minus_the_ride():
    assert C.dwell_hours(2.0, 0.14) == pytest.approx(11.86)
    with pytest.raises(ValueError):
        C.dwell_hours(30.0, 0.9)


def test_cell_flows_toy_add_up_and_go_to_the_trip_ends():
    dp, _ = toy_profiles()
    arr, dep = C.cell_flows(dp, 3, 0.15)
    pr = dp.pairs
    total = (pr.outbound + pr.ret).sum()
    assert arr.sum() == pytest.approx(total) and dep.sum() == pytest.approx(total)
    into_0 = (pr.outbound + pr.ret)[pr.d == 0].sum()
    assert arr[0].sum() == pytest.approx(into_0)


STAGE5_FILES = [paths.PROCESSED / "capacity_h3.parquet", paths.PROCESSED / "occupancy_h3.parquet"]


@pytest.mark.skipif(not all(f.exists() for f in STAGE5_FILES), reason="needs make capacity")
def test_stored_capacity_matches_stored_occupancy():
    params = load_params()
    cap = pd.read_parquet(STAGE5_FILES[0])
    occ = pd.read_parquet(STAGE5_FILES[1])
    mode = cap[cap.case == "mode"]
    peak = occ.groupby(["scenario", "cell"]).m.max()
    m_max = mode.set_index(["scenario", "cell"]).m_max
    assert peak.reindex(m_max.index).to_numpy() == pytest.approx(m_max.to_numpy(), rel=1e-5)
    for case in C.CASES:
        rows = cap[cap.case == case]
        _, eps = C.case_params(params, case)
        assert (C.capacity_for(rows.m_max.to_numpy(), eps) == rows.capacity.to_numpy()).all()


# --- step 3: hourly balance and H7 ---

def test_peak_windows_are_the_published_summary_rows():
    dp = load_params()["direction_profile"]
    for variant in VARIANTS:
        for w, (a, b) in dp["peak_windows"].items():
            for name in C.COLUMNS:
                v = np.asarray(dp[variant][name])
                assert v[a:b].sum() == pytest.approx(dp["published_checks"][variant][w][name], abs=0.15)


def test_balance_toy_start_stock_and_swing():
    arr = np.zeros(24); dep = np.zeros(24)
    dep[7], arr[17] = 5.0, 5.0            # 5 bikes leave at 7 h, 5 come back at 17 h
    arr[9], dep[12] = 2.0, 2.0            # 2 arrive at 9 h, leave at 12 h
    s = C.cumulative_balance(arr, dep)
    assert s.shape == (25,) and s[0] == 0 and s[-1] == pytest.approx(0)
    assert s[8] == -5 and s[10] == -3 and s[13] == -5 and s[18] == 0
    st = C.balance_stats(arr, dep)
    assert st["start_stock"] == 5 and st["swing"] == 5 and st["net_day"] == pytest.approx(0)
    stock = st["start_stock"] + s                      # B(h)
    assert stock.min() == 0 and stock.max() == st["swing"]


def test_balance_works_on_many_cells_and_net_day_is_zero_when_in_equals_out():
    rng = np.random.default_rng(load_params()["seed"])
    arr = rng.random((4, 24)); dep = rng.permutation(arr.T).T   # same daily totals, other hours
    st = C.balance_stats(arr, dep)
    assert np.allclose(st["net_day"], 0)
    for i in range(4):
        one = C.balance_stats(arr[i], dep[i])
        assert one["swing"] == pytest.approx(st["swing"][i]) and one["start_stock"] == pytest.approx(st["start_stock"][i])


def test_window_net_sums_the_window_hours_only():
    arr = np.arange(24.0); dep = np.ones(24)
    assert C.window_net(arr, dep, (7, 9)) == pytest.approx(7 + 8 - 2)
    assert C.window_net(arr, dep, (15, 18)) == pytest.approx(15 + 16 + 17 - 3)


def test_top_cells_give_the_h1_share():
    rng = np.random.default_rng(load_params()["seed"])
    v = rng.lognormal(size=200); mask = rng.random(200) < 0.7
    top = C.top_cells(v, mask, 0.1)
    assert len(top) == int(np.ceil(0.1 * mask.sum())) and mask[top].all()
    assert v[top].sum() / v[mask].sum() == pytest.approx(M.top_share(v[mask], 0.1))


def test_h7_verdict_follows_the_preregistered_rule():
    assert C.h7_verdict({"P10": 0.2, "P50": 1.0, "P90": 0.3}) == "supported"
    assert C.h7_verdict({"P10": 0.9, "P50": 0.5, "P90": 0.99}) == "rejected"
    assert C.h7_verdict({"P10": 0.5, "P50": 0.5, "P90": 1.2}).startswith("not supported")


BALANCE = paths.PROCESSED / "balance_h3.parquet"
SUMMARY = paths.TABLES / "capacity_summary.json"


@pytest.mark.skipif(not (BALANCE.exists() and SUMMARY.exists()), reason="needs make capacity")
def test_h7_top_cells_hold_the_stored_h1_share():
    import json
    h1 = json.loads((paths.TABLES / "demand_summary.json").read_text(encoding="utf-8"))["h1_top_share"]
    h7 = json.loads(SUMMARY.read_text(encoding="utf-8"))["h7"]["by_scenario"]
    bal = pd.read_parquet(BALANCE)
    for s in C.SCENARIOS:
        assert h7[s]["top_share_of_departures"] == pytest.approx(h1[s], abs=1e-4)
        assert bal[(bal.scenario == s)].top10.sum() == h7[s]["top_cells"]


@pytest.mark.skipif(not all(f.exists() for f in [BALANCE, *STAGE5_FILES]), reason="needs make capacity")
def test_stored_balance_matches_the_step2_flows():
    windows = load_params()["direction_profile"]["peak_windows"]
    bal = pd.read_parquet(BALANCE).set_index(["scenario", "cell"]).sort_index()
    occ = pd.read_parquet(STAGE5_FILES[1]).sort_values(["scenario", "cell", "hour"])
    cap = pd.read_parquet(STAGE5_FILES[0])
    cap = cap[cap.case == "mode"].set_index(["scenario", "cell"]).capacity
    assert (bal.capacity == cap.reindex(bal.index)).all()
    assert bal.net_day.abs().max() < 1e-4
    for (s, cell), g in occ.groupby(["scenario", "cell"]):
        arr, dep = g.arrivals.to_numpy(float), g.departures.to_numpy(float)
        row = bal.loc[(s, cell)]
        st = C.balance_stats(arr, dep)
        assert st["swing"] == pytest.approx(row.swing, abs=1e-3)
        for w, hrs in windows.items():
            assert C.window_net(arr, dep, tuple(hrs)) == pytest.approx(row[f"net_{w}"], abs=1e-3)


# --- step 4: fleet and rebalancing ---

def test_fleet_is_trips_over_trips_per_bike():
    assert C.fleet_size(2582.0, 2.0) == pytest.approx(1291.0)


def test_little_law_parked_plus_riding_is_the_fleet():
    lam = np.full(24, 100.0)                       # 2400 trips a day
    ride_h = 0.15
    w = C.dwell_hours(2.0, ride_h)
    m = C.periodic_occupancy(lam, w)
    assert m.mean() + lam.sum() * ride_h / 24 == pytest.approx(C.fleet_size(lam.sum(), 2.0))


def test_expected_surplus_matches_simulation():
    rng = np.random.default_rng(load_params()["seed"])
    mu_in, mu_out = np.array([0.3, 2.0, 8.0, 40.0, 3.0, 0.0]), np.array([0.3, 2.0, 8.0, 40.0, 0.0, 2.0])
    sim = np.maximum(rng.poisson(mu_in, (200_000, 6)) - rng.poisson(mu_out, (200_000, 6)), 0).mean(0)
    assert C.expected_surplus(mu_in, mu_out) == pytest.approx(sim, rel=0.02, abs=2e-3)


def test_expected_surplus_grows_like_sqrt_for_equal_means():
    big = C.expected_surplus(np.array([400.0, 1600.0]), np.array([400.0, 1600.0]))
    assert big[1] / big[0] == pytest.approx(2.0, rel=0.01)
    assert big[0] == pytest.approx(np.sqrt(400 / np.pi), rel=0.01)   # A - D ~ N(0, 2 mu): E[X+] = sqrt(mu / pi)


@pytest.mark.skipif(not (BALANCE.exists() and SUMMARY.exists()), reason="needs make capacity")
def test_stored_fleet_block_is_consistent():
    import json
    params = load_params()
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    bal = pd.read_parquet(BALANCE)
    occ = pd.read_parquet(STAGE5_FILES[1])
    for s in C.SCENARIOS:
        f = summ["fleet"][s]
        trips = float(occ[occ.scenario == s].arrivals.sum())
        assert f["trips_day"] == pytest.approx(trips, abs=0.1)
        for level in ("low", "mode", "high"):
            tbd = params["capacity"]["trips_per_bike_day"][level]
            row = f["fleet"][f"tbd_{level}"]
            assert row["fleet"] == pytest.approx(trips / tbd, abs=0.1)
            assert row["covers_night_stock_and_transit"] == (row["fleet"] >= f["night_stock_all_cells"] + f["transit_max"] - 0.1)
        assert all(abs(v) < 0.2 for v in f["little_check_parked_plus_riding_minus_fleet"].values())   # rounding
        b = bal[bal.scenario == s]
        assert f["night_stock_all_cells"] == pytest.approx(b.start_stock.sum(), abs=0.1)
        assert f["rebalancing_moves_per_day"]["upper_skellam_all_cells"] == pytest.approx(
            b.daily_surplus_expected.sum(), abs=0.1)
        assert f["rebalancing_moves_per_day"]["lower_expected_flows"] < 1e-3


def test_window_label():
    assert C.window_label("7_9_am") == "7\u20139 AM" and C.window_label("3_6_pm") == "3\u20136 PM"


@pytest.mark.skipif(not SUMMARY.exists(), reason="needs make capacity")
def test_stage5_figures_exist():
    for name in C.FIGURES:
        f = paths.FIGURES / name
        assert f.exists() and f.stat().st_size > 10_000, name

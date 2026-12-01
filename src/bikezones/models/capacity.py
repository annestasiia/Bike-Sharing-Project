"""Stage 5: zone capacity, fleet and rebalancing. Step 1: hourly profiles by trip direction. Step 2: occupancy.

Profiles (params.yaml direction_profile, NCHRP Report 716 Table C.11, each column normalised to sum 1,
index = start hour 0..23):
  rail in-commuters   station -> job: HBW_from,  job -> station: HBW_to
  home-based          home i -> activity j: w_j HBW_from + (1 - w_j) HBNW_from
                      activity j -> home i: w_j HBW_to   + (1 - w_j) HBNW_to
  w_j = w_work J_j / sum J / A_j    work share of the stage 3 attraction (weights renormalised to sum 1); in the
                                    production-constrained gravity model this is the share of trips to j made for work
In demand_od_scenarios.parquet a row (o, d) holds outbound B_od (home o -> activity d, plus rail if o is a station)
and ret = outbound of (d, o) (activity o -> home d). So `outbound` mixes with w_d, `ret` with w_o. A row that has
both home-based and rail trips gets the trip-weighted mix of the two profiles.

The rail / home-based split is not stored by stage 3; it is recomputed per draw from its parameters
(demand_draws.parquet) with demand.pair_trips. A scenario is the mean of K draws: profiles, ride time and hourly flows are computed per draw
(split, work share and ride time differ between draws and do not average linearly into the profiles) and the hourly
flows are averaged; the mean trips per pair must equal the stored scenario OD.
daily_profile.flat_mix is not applied here (it varied the expert-guess stage 3 profile; the NCHRP
nonmotorized variant is the stage 7 sensitivity run instead).

Step 2, occupancy:
  arrivals per cell and hour  trips ending in the cell, by start hour shifted by the mean ride time
  W = 24 / TBD - mean ride    dwell of a bike in a zone (capacity.trips_per_bike_day)
  m(h) periodic M_t/M/inf     Poisson mean of parked bikes; capacity = smallest c with P(N > c) <= eps at max_h m(h)
  m*_k                        largest Poisson mean that a zone of size class k holds with P(N > cap_k) <= eps (stage 6)
  A cell is treated as if one zone took all its trips (upper bound); stage 6 assigns the served share.

Step 3, hourly balance without rebalancing:
  S(h) = sum_{h' < h} (arrivals - departures) of the expected flows; S(24) = 0. Start stock -min S keeps the zone
  from running empty (B(h) >= 0); swing max S - min S is compared with the step 2 capacity. H7: net inflow over
  the NCHRP peak windows / capacity in the busiest 10% of optimisation-area cells, selected as in H1.

Step 4, fleet and rebalancing:
  F = N_day / TBD (all trips of the scenario: upper bound); night stock = sum of start stocks (one-off, S(24) = 0);
  daily moves between 0 (paired trips) and sum E[(A - D)+] per cell with independent Poisson A, D (Skellam).

Run:  python -m bikezones.models.capacity     (= make capacity; needs make demand)
      Writes data/processed/occupancy_h3.parquet, capacity_h3.parquet, balance_h3.parquet,
      reports/tables/capacity_summary.json.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from bikezones.models import demand as dm
from bikezones.utils import paths
from bikezones.utils.params import load_params

SCENARIOS = ("P10", "P50", "P90")
COLUMNS = ("hbw_from_home", "hbw_to_home", "hbnw_from_home", "hbnw_to_home")
HOURS = 24
SPLIT_RTOL, SPLIT_ATOL = 1e-4, 1e-6   # stored OD is float32


def table_profiles(params: Mapping[str, Any], variant: str | None = None) -> dict[str, np.ndarray]:
    """Table C.11 columns as start-hour profiles 0..23, each normalised to sum 1."""
    dp = params["direction_profile"]
    table = dp[variant or dp["variant"]]
    shift = 1 - int(dp["hour_ending_offset"])   # list index k-1 holds hour ending k -> start hour k - offset
    out = {}
    for name in COLUMNS:
        v = np.asarray(table[name], float)
        if v.shape != (HOURS,) or (v < 0).any() or v.sum() <= 0:
            raise ValueError(f"direction_profile.{variant}.{name}: need 24 non-negative values")
        out[name] = np.roll(v / v.sum(), shift)
    return out


def work_share(pt: dm.PairTrips, p: pd.Series) -> np.ndarray:
    """w_j = w_work J_j / sum J / A_j per cell, with the attraction weights renormalised as in stage 3."""
    weights = np.array([p[f"w_{k}"] for k in ("work", *dm.PURPOSES)], float)
    work_part = weights[0] / weights.sum() * pt.job / pt.job.sum()
    return np.divide(work_part, pt.attraction, out=np.zeros_like(work_part), where=pt.attraction > 0)


def split_pairs(inp: dm.Inputs, pt: dm.PairTrips) -> pd.DataFrame:
    """Outbound trips per (o, d) with home-based and rail parts in separate columns."""
    hb = pd.DataFrame({"o": inp.o, "d": inp.d, "hb": pt.out_bs, "rail": 0.0})
    parts = [hb]
    if inp.rail is not None:
        parts.append(pd.DataFrame({"o": inp.rail.o, "d": inp.rail.d, "hb": 0.0, "rail": pt.out_rail}))
    return pd.concat(parts).groupby(["o", "d"], as_index=False)[["hb", "rail"]].sum()


@dataclass
class DirectionProfiles:
    pairs: pd.DataFrame      # o, d, outbound, ret, hb_out, rail_out, hb_ret, rail_ret, w_o, w_d (row order of od)
    out: np.ndarray          # (pairs, 24) profile of the outbound trips of each row, sums to 1
    ret: np.ndarray          # (pairs, 24) profile of the return trips of each row, sums to 1


def _mix(hb: np.ndarray, rail: np.ndarray, w: np.ndarray, hbw: np.ndarray, hbnw: np.ndarray) -> np.ndarray:
    """Trip-weighted mix; a row with no trips in this direction gets the home-based profile."""
    total = hb + rail
    f_hb = np.divide(hb, total, out=np.ones_like(total), where=total > 0)
    home = w[:, None] * hbw + (1 - w[:, None]) * hbnw
    return (f_hb[:, None] * home + (1 - f_hb)[:, None] * hbw).astype(np.float32)


def check_split(pairs: pd.DataFrame) -> dict[str, float]:
    """Home-based + rail must equal the stored outbound and ret of every row."""
    out_err = (pairs.hb_out + pairs.rail_out - pairs.outbound).abs()
    ret_err = (pairs.hb_ret + pairs.rail_ret - pairs.ret).abs()
    tol_out = SPLIT_ATOL + SPLIT_RTOL * pairs.outbound.abs()
    tol_ret = SPLIT_ATOL + SPLIT_RTOL * pairs.ret.abs()
    bad = int((out_err > tol_out).sum() + (ret_err > tol_ret).sum())
    if bad:
        raise ValueError(f"recomputed home-based + rail differ from stored OD in {bad} values "
                         f"(max {max(out_err.max(), ret_err.max()):.3g} trips)")
    return {"max_abs_diff": float(max(out_err.max(), ret_err.max()))}


def direction_profiles(od: pd.DataFrame, split: pd.DataFrame, w: np.ndarray,
                       prof: Mapping[str, np.ndarray]) -> DirectionProfiles:
    """Hourly outbound and return profiles per OD row of one scenario (od: o, d, outbound, ret)."""
    pairs = od[["o", "d", "outbound", "ret"]].reset_index(drop=True)
    fwd = split.rename(columns={"hb": "hb_out", "rail": "rail_out"})
    back = split.rename(columns={"o": "d", "d": "o", "hb": "hb_ret", "rail": "rail_ret"})
    pairs = (pairs.merge(fwd, on=["o", "d"], how="left").merge(back, on=["o", "d"], how="left")
             .fillna({"hb_out": 0.0, "rail_out": 0.0, "hb_ret": 0.0, "rail_ret": 0.0}))
    check_split(pairs)
    o, d = pairs.o.to_numpy(), pairs.d.to_numpy()
    pairs["w_o"], pairs["w_d"] = w[o], w[d]
    out = _mix(pairs.hb_out.to_numpy(float), pairs.rail_out.to_numpy(float), w[d],
               prof["hbw_from_home"], prof["hbnw_from_home"])
    ret = _mix(pairs.hb_ret.to_numpy(float), pairs.rail_ret.to_numpy(float), w[o],
               prof["hbw_to_home"], prof["hbnw_to_home"])
    return DirectionProfiles(pairs=pairs, out=out, ret=ret)


def scenario_draws() -> dict[str, pd.DataFrame]:
    """Parameter rows (with stored results) of the draws behind each scenario."""
    meta = json.loads((paths.PROCESSED / "demand_scenarios.json").read_text(encoding="utf-8"))
    draws = pd.read_parquet(paths.PROCESSED / "demand_draws.parquet")
    if any("draws" not in meta[s] for s in SCENARIOS):
        raise RuntimeError("demand_scenarios.json holds single-draw scenarios; run make demand (--scenarios-only)")
    return {s: draws.loc[meta[s]["draws"]] for s in SCENARIOS}


@dataclass
class DrawFlows:
    """Hourly flows of one draw and the sums the scenario checks need."""
    arr: np.ndarray          # cells x 24 arrivals by arrival hour
    dep: np.ndarray          # cells x 24 departures by start hour
    ride_h: float            # trip-weighted mean ride time of the draw
    trips: float             # all trips (outbound + ret) of the stored OD rows
    outbound: float
    rail_out: float
    hb_out: float
    hb_out_work: float       # sum hb_out x w_d
    start_out: np.ndarray    # 24, outbound trips by start hour
    start_ret: np.ndarray    # 24, return trips by start hour
    max_abs_diff: float      # split check


def draw_flows(inp: dm.Inputs, p: pd.Series, prof: Mapping[str, np.ndarray], min_trips: float,
               pairs: pd.DataFrame | None = None) -> DrawFlows:
    """Stage 3 OD of one draw, its direction profiles, ride time and hourly cell flows.

    pairs: (o, d) of the stored scenario OD. Stage 3 averages the window's draws first and drops small pairs
    after (demand.mean_od, directed_od), so each draw is restricted to exactly these pairs (min_trips not
    applied); the mean of the draws then equals the stored scenario OD. Without pairs: the storage threshold
    min_trips on this draw alone."""
    pt = dm.pair_trips(inp, p)
    total = 2 * (pt.out_bs.sum() + pt.out_rail.sum())
    if "total_trips" in p and not np.isclose(total, p.total_trips, rtol=1e-6):
        raise ValueError(f"draw {p.name}: recomputed total {total:.3f} != stored {p.total_trips:.3f}")
    od = dm.directed_od(dm.od_frame(inp, pt.out_bs, pt.out_bs * (p.shift_share * pt.plant_frac)[inp.d],
                                    pt.out_rail), 0.0 if pairs is not None else min_trips)
    if pairs is not None:
        od = od.merge(pairs[["o", "d"]].astype({"o": "int32", "d": "int32"}), on=["o", "d"], how="inner")
    dp = direction_profiles(od, split_pairs(inp, pt), work_share(pt, p), prof)
    ride_h = mean_ride_hours(dp, inp, float(p.v_bike))
    arr, dep = cell_flows(dp, inp.n_cells, ride_h)
    pr = dp.pairs
    return DrawFlows(arr=arr, dep=dep, ride_h=ride_h, trips=float((pr.outbound + pr.ret).sum()),
                     outbound=float(pr.outbound.sum()), rail_out=float(pr.rail_out.sum()),
                     hb_out=float(pr.hb_out.sum()), hb_out_work=float((pr.hb_out * pr.w_d).sum()),
                     start_out=pr.outbound.to_numpy(float) @ dp.out, start_ret=pr.ret.to_numpy(float) @ dp.ret,
                     max_abs_diff=check_split(pr)["max_abs_diff"])


@dataclass
class ScenarioFlows:
    arr: np.ndarray          # cells x 24, mean over the draws
    dep: np.ndarray
    ride_h: float            # trip-weighted mean ride time over the draws
    trips: float             # mean trips per day over the draws
    checks: dict


def mean_flows(parts: Sequence[DrawFlows], stored_trips: float | None = None) -> ScenarioFlows:
    """Mean hourly flows of a scenario's draws; ride time weighted by trips. stored_trips: trips of the stored
    scenario OD (mean of the draws, stage 3), which the mean of the draws must reproduce."""
    k = len(parts)
    if not k:
        raise ValueError("no draws")
    trips = np.array([f.trips for f in parts])
    arr = sum(f.arr for f in parts) / k
    dep = sum(f.dep for f in parts) / k
    ride = float(sum(f.trips * f.ride_h for f in parts) / trips.sum())
    mean_trips = float(trips.mean())
    if stored_trips is not None and not np.isclose(mean_trips, stored_trips, rtol=1e-3):
        raise ValueError(f"mean trips of the draws {mean_trips:.3f} != stored scenario OD {stored_trips:.3f}")
    out = sum(f.outbound for f in parts)
    hb = sum(f.hb_out for f in parts)
    checks = {"draws": k, "max_abs_diff": float(max(f.max_abs_diff for f in parts)),
              "trips_mean": round(mean_trips, 1),
              "trips_min_max": [round(float(trips.min()), 1), round(float(trips.max()), 1)],
              "outbound": round(out / k, 1),
              "rail_share_of_outbound": round(float(sum(f.rail_out for f in parts) / out), 4),
              "work_share_trip_weighted": round(float(sum(f.hb_out_work for f in parts) / hb), 4),
              "peak_start_hour_outbound": int(np.argmax(sum(f.start_out for f in parts))),
              "peak_start_hour_return": int(np.argmax(sum(f.start_ret for f in parts))),
              "ride_min_range": [round(min(f.ride_h for f in parts) * 60, 2),
                                 round(max(f.ride_h for f in parts) * 60, 2)]}
    return ScenarioFlows(arr=arr, dep=dep, ride_h=ride, trips=mean_trips, checks=checks)


def scenario_flows(variant: str | None = None, inp: dm.Inputs | None = None) -> dict[str, ScenarioFlows]:
    """Mean hourly flows of the three demand scenarios, with the recomputation checks."""
    params = load_params()
    prof = table_profiles(params, variant)
    inp = inp if inp is not None else dm.load_inputs()[0]
    od = pd.read_parquet(paths.INTERIM / "demand_od_scenarios.parquet")
    min_trips = float(params["monte_carlo"]["od_min_trips"])
    out = {}
    for s, rows in scenario_draws().items():
        o = od[od.scenario == s]
        parts = [draw_flows(inp, p, prof, min_trips, pairs=o) for _, p in rows.iterrows()]
        out[s] = mean_flows(parts, float((o.outbound + o.ret).sum()))
        print(f"  {s}: {len(parts)} draws, flows averaged", flush=True)
    return out


# --- Step 2: occupancy M_t/M/inf hour by hour, capacity per cell, size-class limits for stage 6 ---

CASES = ("mode", "tbd_low", "tbd_high", "eps_low", "eps_high")   # parameter cases; all but "mode" only for P50


def arrival_profile(start: np.ndarray, ride_h: float) -> np.ndarray:
    """Start-hour trips -> arrival-hour trips (last axis = hour 0..23, periodic).

    Starts are uniform within the hour and the ride takes ride_h < 1 hour, so a share ride_h of the trips
    started in hour h arrives in hour h + 1."""
    if not 0.0 <= ride_h < 1.0:
        raise ValueError(f"ride time {ride_h:.3f} h: need 0 <= ride < 1 hour")
    return (1.0 - ride_h) * start + ride_h * np.roll(start, 1, axis=-1)


def dwell_hours(trips_per_bike_day: float, ride_h: float) -> float:
    """W = 24 / TBD - mean ride time (params.yaml capacity.trips_per_bike_day)."""
    w = HOURS / trips_per_bike_day - ride_h
    if w <= 0:
        raise ValueError(f"dwell W = {w:.3f} h is not positive")
    return w


def periodic_occupancy(lam: np.ndarray, w: float) -> np.ndarray:
    """Poisson mean m(h) of parked bikes at the start of each hour 0..23 (last axis), periodic steady state.

    M_t/M/inf (Eick, Massey & Whitt 1993) with inflow lam_h constant within hour h and exponential dwell of mean
    w hours: m(h+1) = a m(h) + w (1 - a) lam_h with a = exp(-1/w), solved exactly. The day repeats, so
    m(0) = m(24) gives m(0) = sum_h a^(23-h) w (1 - a) lam_h / (1 - a^24). Within an hour m moves monotonically
    towards lam_h w, so the daily maximum of m is at an hour boundary, i.e. among these 24 values."""
    lam = np.asarray(lam, float)
    a = np.exp(-1.0 / w)
    g = w * (1.0 - a)
    m = np.empty_like(lam)
    m[..., 0] = (lam * g * a ** np.arange(HOURS - 1, -1, -1)).sum(-1) / (1.0 - a ** HOURS)
    for h in range(1, HOURS):
        m[..., h] = a * m[..., h - 1] + g * lam[..., h - 1]
    return m


def capacity_for(m: np.ndarray, eps: float) -> np.ndarray:
    """Smallest c with P(N > c) <= eps, N ~ Poisson(m)."""
    from scipy.stats import poisson
    m = np.asarray(m, float)
    c = poisson.ppf(1.0 - eps, np.maximum(m, 1e-12))
    return np.where(m > 0, c, 0).astype(np.int64)


def max_mean_for(cap: int, eps: float) -> float:
    """m*_k: largest Poisson mean with P(N > cap) <= eps (P(N > cap) grows with the mean)."""
    from scipy.optimize import brentq
    from scipy.stats import poisson
    f = lambda m: poisson.sf(cap, m) - eps
    hi = cap + 1.0
    while f(hi) <= 0:
        hi *= 2.0
    return float(brentq(f, 1e-12, hi, xtol=1e-10))


def size_class(cap: np.ndarray, classes: Mapping[str, int]) -> np.ndarray:
    """Smallest class whose spaces hold cap; 'over_L' (more than the largest class) otherwise."""
    names = sorted(classes, key=classes.get)
    out = np.full(np.shape(cap), "over_" + names[-1], dtype=object)
    for name in reversed(names):
        out[np.asarray(cap) <= classes[name]] = name
    return out


def cell_flows(dp: DirectionProfiles, n_cells: int, ride_h: float) -> tuple[np.ndarray, np.ndarray]:
    """Trips per cell and hour: arrivals (by arrival hour) at the trip end, departures (by start hour) at its start.

    Both `outbound` and `ret` of a row (o, d) travel from o to d (see the module docstring)."""
    pr = dp.pairs
    start = (pr.outbound.to_numpy(float)[:, None] * dp.out + pr.ret.to_numpy(float)[:, None] * dp.ret)
    dep = np.zeros((n_cells, HOURS))
    arr = np.zeros((n_cells, HOURS))
    np.add.at(dep, pr.o.to_numpy(), start)
    np.add.at(arr, pr.d.to_numpy(), start)
    return arrival_profile(arr, ride_h), dep


def mean_ride_hours(dp: DirectionProfiles, inp: dm.Inputs, v_bike_kmh: float) -> float:
    """Trip-weighted mean ride time: plain path length / bike speed of the scenario draw."""
    keys = [pd.Series(inp.d_km, index=inp.o * inp.n_cells + inp.d)]
    if inp.rail is not None:
        keys.append(pd.Series(inp.rail.d_km, index=inp.rail.o * inp.n_cells + inp.rail.d))
    km = pd.concat(keys)
    km = km[~km.index.duplicated()]
    pr = dp.pairs
    trips = (pr.outbound + pr.ret).to_numpy(float)
    o, d = pr.o.to_numpy().astype(np.int64), pr.d.to_numpy().astype(np.int64)
    d_km = km.reindex(o * inp.n_cells + d).to_numpy()
    # A return row (o, d) exists because the outbound pair (d, o) is in the demand set; the pair o -> d itself may
    # not be. Its length is taken from d -> o (bike paths are close to symmetric).
    back = km.reindex(d * inp.n_cells + o).to_numpy()
    d_km = np.where(np.isnan(d_km), back, d_km)
    if np.isnan(d_km[trips > 0]).any():
        raise ValueError("an OD row with trips has no path length")
    return float(np.nansum(trips * d_km) / trips.sum() / v_bike_kmh)


def case_params(params: Mapping[str, Any], case: str) -> tuple[float, float]:
    """(trips per bike per day, eps) of a parameter case."""
    cap = params["capacity"]
    tbd, eps = cap["trips_per_bike_day"], cap["overflow_probability_eps"]
    t = {"tbd_low": tbd["low"], "tbd_high": tbd["high"]}.get(case, tbd["mode"])
    e = {"eps_low": eps["low"], "eps_high": eps["high"]}.get(case, eps["mode"])
    return float(t), float(e)


# --- Step 3: hourly balance without rebalancing, H7 ---

def cumulative_balance(arr: np.ndarray, dep: np.ndarray) -> np.ndarray:
    """S(h) = sum over hours < h of (arrivals - departures), h = 0..24 (last axis); S(0) = 0, S(24) = net day."""
    net = np.asarray(arr, float) - np.asarray(dep, float)
    return np.concatenate([np.zeros(net.shape[:-1] + (1,)), np.cumsum(net, -1)], -1)


def balance_stats(arr: np.ndarray, dep: np.ndarray) -> dict[str, np.ndarray]:
    """Expected-flow balance of a zone that takes all trips of its cell, without rebalancing.

    start_stock = -min S: bikes needed at midnight so that the zone never runs empty (B(h) >= 0);
    swing = max S - min S: starting from start_stock, the stock reaches swing at its daily maximum, so a zone
    with fewer spaces than the swing overflows or runs empty without rebalancing.
    Arrivals equal departures over the day in every cell, so S(24) = 0 and the day repeats."""
    s = cumulative_balance(arr, dep)
    lo, hi = s.min(-1), s.max(-1)
    return {"min_S": lo, "max_S": hi, "start_stock": -lo, "swing": hi - lo, "net_day": s[..., -1]}


def window_net(arr: np.ndarray, dep: np.ndarray, hours: tuple[int, int]) -> np.ndarray:
    """Net inflow (arrivals - departures) summed over start hours [from, to) of a window."""
    a, b = hours
    return (np.asarray(arr, float) - np.asarray(dep, float))[..., a:b].sum(-1)


def top_cells(values: np.ndarray, mask: np.ndarray, fraction: float) -> np.ndarray:
    """Cell ids of the busiest ceil(fraction x n) cells among `mask`, as in H1 (demand.top_share)."""
    idx = np.flatnonzero(mask)
    k = max(1, int(np.ceil(fraction * len(idx))))
    return idx[np.argsort(-np.asarray(values, float)[idx], kind="stable")[:k]]


def h7_verdict(max_ratio: Mapping[str, float]) -> str:
    """research/hypotheses.md H7: supported if the P50 ratio >= 1 in at least one top cell; rejected if < 1 in
    every top cell in all scenarios; otherwise (only P10 or P90 reach 1) not supported at P50."""
    if max_ratio["P50"] >= 1.0:
        return "supported"
    if all(v < 1.0 for v in max_ratio.values()):
        return "rejected"
    return "not supported at P50 (reached only in another scenario)"


def balance_run(flows: Mapping[str, tuple[np.ndarray, np.ndarray]], capacity: pd.DataFrame,
                cells: pd.DataFrame, params: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Step 3: balance per active cell and scenario, H7 ratios in the busiest 10% of the optimisation area."""
    windows = {k: tuple(v) for k, v in params["direction_profile"]["peak_windows"].items()}
    frac = params["demand_checks"]["h1_top_fraction"]
    dep3 = np.load(paths.INTERIM / "demand_departures_draws.npy")   # H1 selects on these (stage 3)
    meta = json.loads((paths.PROCESSED / "demand_scenarios.json").read_text(encoding="utf-8"))
    opt = cells.in_opt_area.to_numpy()
    rows, h7 = [], {}
    for s, (arr, dep) in flows.items():
        cap = capacity[capacity.scenario == s].set_index(["case", "cell"]).capacity
        draws_all = pd.read_parquet(paths.PROCESSED / "demand_draws.parquet", columns=["total_trips"])
        dep_h1 = dep3[draws_all.index.get_indexer(meta[s]["draws"])].mean(0)   # H1 selection on the mean draw
        top = top_cells(dep_h1, opt, frac)
        active = np.flatnonzero(arr.sum(1) + dep.sum(1) > 0)
        st = balance_stats(arr[active], dep[active])
        c = cap.loc["mode"].reindex(active).to_numpy(float)
        c_pos = np.where(c > 0, c, np.nan)   # capacity 0 (well under one bike expected): ratios undefined
        df = pd.DataFrame({"cell": active, "h3": cells.h3.to_numpy()[active], "in_opt_area": opt[active],
                           "scenario": s, "top10": np.isin(active, top), **st, "capacity": c,
                           "swing_over_capacity": st["swing"] / c_pos})
        for w, hrs in windows.items():
            net = window_net(arr[active], dep[active], hrs)
            df[f"net_{w}"] = net
            df[f"ratio_{w}"] = net / c_pos      # > 0 inflow (overflow side), < 0 outflow (zone runs empty)
        rows.append(df)
        t = df[df.top10]
        ratio_cols = [f"ratio_{w}" for w in windows]
        best = t[ratio_cols].max(axis=1)
        h7[s] = {
            "top_cells": len(top),
            "top_share_of_departures": round(float(dep_h1[top].sum() / dep_h1[opt].sum()), 4),
            "max_inflow_ratio": {w: round(float(t[f"ratio_{w}"].max()), 4) for w in windows},
            "max_outflow_ratio": {w: round(float(-t[f"ratio_{w}"].min()), 4) for w in windows},
            "top_cells_with_ratio_ge_1": int((best >= 1.0).sum()),
            "top_cells_with_swing_gt_capacity": int((t.swing > t.capacity).sum()),
            "max_cell": {"h3": t.h3.iloc[int(np.argmax(best.to_numpy()))],
                         "window": str(t[ratio_cols].max().idxmax()).removeprefix("ratio_")},
            "opt_area_cells_with_swing_gt_capacity": int((df.in_opt_area & (df.swing_over_capacity > 1)).sum()),
            "opt_area_cells_with_capacity_0": int((df.in_opt_area & (df.capacity == 0)).sum()),
            "max_swing_opt_area_capacity_0": round(float(df.swing[df.in_opt_area & (df.capacity == 0)].max()), 3)
            if (df.in_opt_area & (df.capacity == 0)).any() else 0.0,
            "start_stock_opt_area": round(float(df.start_stock[df.in_opt_area].sum()), 1),
        }
        if s == "P50":   # capacity cases at P50: the same flows against the other capacities (information only)
            h7[s]["max_inflow_ratio_by_case"] = {}
            tc = t.cell.to_numpy()
            for case in CASES:
                cc = cap.loc[case].reindex(tc).to_numpy(float)
                h7[s]["max_inflow_ratio_by_case"][case] = round(float(max(
                    (t[f"net_{w}"].to_numpy() / cc).max() for w in windows)), 4)
    balance = pd.concat(rows, ignore_index=True)
    max_ratio = {s: max(v["max_inflow_ratio"].values()) for s, v in h7.items()}
    summary = {"windows_start_hours": {k: list(v) for k, v in windows.items()}, "top_fraction": frac,
               "by_scenario": h7, "max_inflow_ratio": max_ratio, "verdict": h7_verdict(max_ratio)}
    return balance, summary


# --- Step 4: fleet and rebalancing ---

def fleet_size(trips_day: float, trips_per_bike_day: float) -> float:
    """F = N_day / TBD; no reserve for repair or charging."""
    return trips_day / trips_per_bike_day


def expected_surplus(mu_in: np.ndarray, mu_out: np.ndarray) -> np.ndarray:
    """E[(A - D)+] for independent A ~ Poisson(mu_in), D ~ Poisson(mu_out) (Skellam), per cell.

    Day-to-day drift of a zone's stock: bikes to take away (surplus) after one day; by symmetry of the sum over
    cells with equal daily means, the bikes to bring equal the bikes to take away."""
    from scipy.stats import skellam
    mu_in, mu_out = np.atleast_1d(np.asarray(mu_in, float)), np.atleast_1d(np.asarray(mu_out, float))
    out = np.zeros(np.broadcast(mu_in, mu_out).shape)
    both = (mu_in > 0) & (mu_out > 0)
    out[(mu_in > 0) & ~both] = mu_in[(mu_in > 0) & ~both]          # no departures: every arrival is surplus
    if both.any():
        a, b = mu_in[both], mu_out[both]
        kmax = int(np.ceil(a.max() + 12 * np.sqrt(a.max() + b.max()) + 20))
        k = np.arange(1, kmax + 1)
        out[both] = (k * skellam.pmf(k[None, :], a[:, None], b[:, None])).sum(1)
    return out


def fleet_run(flows: Mapping[str, tuple[np.ndarray, np.ndarray]], rides: Mapping[str, float],
              balance: pd.DataFrame, summary_cases: Mapping[str, Any], params: Mapping[str, Any]
              ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Step 4: fleet per scenario and TBD, Little's-law check, night stock, daily rebalancing bounds."""
    tbd = params["capacity"]["trips_per_bike_day"]
    out, parts = {}, []
    for s, (arr, dep) in flows.items():
        n_day, ride_h = float(arr.sum()), rides[s]
        transit_max = float((dep.sum(0) * ride_h).max())    # mean bikes riding during the busiest start hour
        bal = balance[balance.scenario == s]
        night = float(bal.start_stock.sum())
        surplus = expected_surplus(arr.sum(1), dep.sum(1))
        b = bal[["scenario", "cell"]].copy()
        b["daily_surplus_expected"] = surplus[bal.cell.to_numpy()]
        parts.append(b)
        opt = bal.in_opt_area.to_numpy()
        fleet = {}
        for level in ("low", "mode", "high"):
            f = fleet_size(n_day, float(tbd[level]))
            fleet[f"tbd_{level}"] = {"trips_per_bike_day": float(tbd[level]), "fleet": round(f, 1),
                                     "night_stock_share": round(night / f, 4),
                                     "covers_night_stock_and_transit": bool(f >= night + transit_max)}
        little = {}
        for case, key in (("mode", "tbd_mode"), ("tbd_low", "tbd_low"), ("tbd_high", "tbd_high")):
            c = summary_cases.get(f"{s}/{case}")
            if c is not None:   # parked mean (step 2, all cells) + riding mean = F
                little[key] = round(c["parked_bikes_mean_all_cells"] + n_day * ride_h / HOURS
                                    - fleet[key]["fleet"], 2)
        out[s] = {"trips_day": round(n_day, 1), "ride_min": round(ride_h * 60, 2), "fleet": fleet,
                  "little_check_parked_plus_riding_minus_fleet": little,
                  "night_stock_all_cells": round(night, 1),
                  "night_stock_opt_area": round(float(bal.start_stock[opt].sum()), 1),
                  "transit_max": round(transit_max, 1),
                  "rebalancing_moves_per_day": {
                      "lower_expected_flows": round(float(bal.net_day.abs().sum()) / 2, 4),
                      "upper_skellam_all_cells": round(float(surplus[bal.cell.to_numpy()].sum()), 1),
                      "upper_skellam_opt_area": round(float(surplus[bal.cell.to_numpy()[opt]].sum()), 1),
                      # per cell, i.e. as if every cell were its own zone; drift grows like sqrt(trips), so pooling
                      # cells into stage 6 zones lowers it. Busiest 10% cells for scale:
                      "upper_skellam_top10_cells": round(float(surplus[bal.cell.to_numpy()[bal.top10.to_numpy()]]
                                                               .sum()), 1),
                      "arrivals_top10_cells": round(float(arr.sum(1)[bal.cell.to_numpy()[bal.top10.to_numpy()]]
                                                          .sum()), 1)}}
    return pd.concat(parts, ignore_index=True), out


def occupancy_run(write: bool = True) -> dict[str, Any]:
    """Step 2: hourly flows and occupancy per cell, capacity per cell and case, m*_k per size class."""
    params = load_params()
    classes = {k: int(v) for k, v in params["capacity"]["size_classes_spaces"].items()}
    inp = dm.load_inputs()[0]
    sflows = scenario_flows(inp=inp)
    step1 = {s: f.checks for s, f in sflows.items()}
    cells = pd.read_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet", columns=["id", "h3", "in_opt_area"])
    if not (cells.id.to_numpy() == np.arange(inp.n_cells)).all():
        raise ValueError("demand_h3_quantiles.parquet is not in cell index order")
    opt = cells.in_opt_area.to_numpy()

    occ_rows, cap_rows, summary_cases, checks, flows, rides = [], [], {}, {}, {}, {}
    for s in SCENARIOS:
        sf = sflows[s]
        arr, dep, ride_h = sf.arr, sf.dep, sf.ride_h
        flows[s], rides[s] = (arr, dep), ride_h
        total = sf.trips
        checks[s] = {"ride_min": round(ride_h * 60, 2),
                     "arrivals_minus_trips": float(arr.sum() - total),
                     "departures_minus_trips": float(dep.sum() - total)}
        if not (np.isclose(arr.sum(), total, rtol=1e-6) and np.isclose(dep.sum(), total, rtol=1e-6)):
            raise ValueError(f"{s}: hourly flows do not add up to the trips of the scenario")
        active = np.flatnonzero(arr.sum(1) + dep.sum(1) > 0)
        for case in CASES if s == "P50" else ("mode",):
            tbd, eps = case_params(params, case)
            w = dwell_hours(tbd, ride_h)
            m = periodic_occupancy(arr, w)
            m_max, peak = m.max(1), m.argmax(1)
            cap = capacity_for(m_max, eps)
            cls = size_class(cap, classes)
            m_star = {k: round(max_mean_for(v, eps), 4) for k, v in classes.items()}
            summary_cases[f"{s}/{case}"] = {
                "trips_per_bike_day": tbd, "eps": eps, "dwell_W_h": round(w, 3), "m_star": m_star,
                "parked_bikes_mean_all_cells": round(float(m.mean(1).sum()), 1),
                "opt_area_cells_by_class": {k: int(((cls == k) & opt).sum())
                                            for k in [*classes, "over_" + max(classes, key=classes.get)]},
                "opt_area_cells_with_arrivals": int(((arr.sum(1) > 0) & opt).sum()),
                "max_capacity_opt_area": int(cap[opt].max()),
            }
            cap_rows.append(pd.DataFrame({
                "cell": active, "h3": cells.h3.to_numpy()[active], "in_opt_area": opt[active],
                "scenario": s, "case": case, "arrivals_day": arr[active].sum(1), "departures_day": dep[active].sum(1),
                "m_mean": m[active].mean(1), "m_max": m_max[active], "peak_hour": peak[active],
                "capacity": cap[active], "size_class": cls[active].astype(str)}))
            if case == "mode":
                occ_rows.append(pd.DataFrame({
                    "cell": np.repeat(active, HOURS), "scenario": s, "hour": np.tile(np.arange(HOURS), len(active)),
                    "arrivals": arr[active].ravel(), "departures": dep[active].ravel(),
                    "m": m[active].ravel()}).astype({"arrivals": "float32", "departures": "float32", "m": "float32"}))

    capacity = pd.concat(cap_rows, ignore_index=True)
    occupancy = pd.concat(occ_rows, ignore_index=True)
    p50 = capacity[(capacity.scenario == "P50") & (capacity.case == "mode") & capacity.in_opt_area]
    top = p50.nlargest(5, "m_max")[["h3", "arrivals_day", "departures_day", "m_max", "peak_hour", "capacity",
                                    "size_class"]].round(2)
    summary = {"step1_checks": step1, "flow_checks": checks, "cases": summary_cases,
               "size_classes_spaces": classes, "top5_cells_P50_mode": top.to_dict(orient="records")}
    balance, summary["h7"] = balance_run(flows, capacity, cells, params)
    drift, summary["fleet"] = fleet_run(flows, rides, balance, summary_cases, params)
    balance = balance.merge(drift, on=["scenario", "cell"], how="left")
    if write:
        paths.PROCESSED.mkdir(parents=True, exist_ok=True)
        balance.to_parquet(paths.PROCESSED / "balance_h3.parquet", index=False)
        occupancy.to_parquet(paths.PROCESSED / "occupancy_h3.parquet", index=False)
        capacity.to_parquet(paths.PROCESSED / "capacity_h3.parquet", index=False)
        paths.TABLES.mkdir(parents=True, exist_ok=True)
        (paths.TABLES / "capacity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_figures()
    return summary


# --- Figures (from the stored outputs; colours checked with a CVD validator) ---

FIGURES = ("05_size_classes.png", "05_imbalance_hours.png", "05_station_balance.png", "05_h7_ratios.png")
IN_COLOUR, OUT_COLOUR = "#c46a0c", "#6a4fb0"     # arrivals / net inflow, departures / net outflow
MAP_HOURS = (6, 9, 12, 15, 18, 21)                # hour boundaries shown on the imbalance map
CREDIT = ("Model output. Inputs: © Statistische Ämter des Bundes und der Länder 2024; © OpenStreetMap "
          "contributors; Stadt Wolfsburg (2026) dl-de/by-2-0; Statistik der BA")


def window_label(key: str) -> str:
    """'7_9_am' -> '7–9 AM'."""
    a, b, ap = key.split("_")
    return f"{a}–{b} {ap.upper()}"


def write_figures(scenario: str = "P50") -> None:
    """Stage 5 figures from occupancy_h3, capacity_h3, balance_h3 and the cell grid."""
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm

    cells = gpd.read_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet",
                             columns=["id", "h3", "in_city", "in_opt_area", "geometry"])
    city = cells[cells.in_city]
    opt_outline = city[city.in_opt_area].dissolve().boundary
    x0, y0, x1, y1 = city[city.in_opt_area].total_bounds
    pad = 300
    cap = pd.read_parquet(paths.PROCESSED / "capacity_h3.parquet")
    cap = cap[(cap.scenario == scenario) & (cap.case == "mode")]
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    occ = occ[occ.scenario == scenario].sort_values(["cell", "hour"])
    bal = pd.read_parquet(paths.PROCESSED / "balance_h3.parquet")
    summ = json.loads((paths.TABLES / "capacity_summary.json").read_text(encoding="utf-8"))
    paths.FIGURES.mkdir(parents=True, exist_ok=True)

    def frame(ax):
        opt_outline.plot(ax=ax, color="black", linewidth=0.6)
        ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_axis_off()

    # 1. size class per cell
    order = list(summ["size_classes_spaces"]) + ["over_" + list(summ["size_classes_spaces"])[-1]]
    cls = city.merge(cap[["cell", "size_class"]], left_on="id", right_on="cell", how="left")
    cls["k"] = cls.size_class.map({c: i for i, c in enumerate(order)})
    cmap = ListedColormap(plt.get_cmap("cividis")(np.linspace(0.15, 0.95, len(order))))
    fig, ax = plt.subplots(figsize=(8, 8))
    cls[cls.k.isna()].plot(ax=ax, color="#eeeeee", linewidth=0)
    cls[cls.k.notna()].plot(ax=ax, column="k", cmap=cmap, norm=BoundaryNorm(np.arange(len(order) + 1) - 0.5, len(order)),
                            linewidth=0)
    sizes = summ["size_classes_spaces"]
    labels = [f"{c} (<= {sizes[c]} spaces)" if c in sizes else f"over {order[-2]} (> {max(sizes.values())})" for c in order]
    for i, lab in enumerate(labels):
        ax.scatter([], [], color=cmap(i), marker="s", s=60, label=lab)
    ax.legend(title="size class", loc="lower left", fontsize=8, frameon=False)
    frame(ax)
    ax.set_title(f"Zone size class per cell if one zone took all its trips ({scenario}, mode TBD and eps)\n"
                 "black line: optimisation area; grey: no arrivals", fontsize=10)
    fig.text(0.01, 0.01, CREDIT, fontsize=6, color="#555555")
    fig.savefig(paths.FIGURES / FIGURES[0], dpi=150, bbox_inches="tight"); plt.close(fig)

    # 2. accumulated balance S(h) at selected hour boundaries
    n = occ.cell.nunique()
    net = (occ.arrivals - occ.departures).to_numpy(float).reshape(n, HOURS)
    s = cumulative_balance(net, np.zeros_like(net))
    ids = occ.cell.to_numpy()[::HOURS]
    in_opt = cells.in_opt_area.to_numpy()[ids]
    vmax = float(np.quantile(np.abs(s[in_opt][:, list(MAP_HOURS)]), 0.99))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.5))
    for ax, h in zip(axes.ravel(), MAP_HOURS):
        g = city.merge(pd.DataFrame({"cell": ids, "S": s[:, h]}), left_on="id", right_on="cell", how="left")
        g[g.S.isna()].plot(ax=ax, color="#eeeeee", linewidth=0)
        g[g.S.notna()].plot(ax=ax, column="S", cmap="PuOr_r", norm=norm, linewidth=0)
        frame(ax)
        ax.set_title(f"{h:02d}:00", fontsize=10)
    sm = plt.cm.ScalarMappable(norm=norm, cmap="PuOr_r")
    cb = fig.colorbar(sm, ax=axes, shrink=0.6, extend="both")
    cb.set_label("bikes gained (+) or lost (-) since midnight, S(h)")
    fig.suptitle(f"Hourly imbalance without rebalancing, expected flows ({scenario}); "
                 f"scale clipped at the 99th percentile ({vmax:.0f} bikes)", fontsize=11)
    fig.text(0.01, 0.01, CREDIT, fontsize=6, color="#555555")
    fig.savefig(paths.FIGURES / FIGURES[1], dpi=150, bbox_inches="tight"); plt.close(fig)

    # 3. main station: flows, stock B(h), occupancy mean m(h), capacity
    st_h3 = summ["h7"]["by_scenario"][scenario]["max_cell"]["h3"]
    row = bal[(bal.scenario == scenario) & (bal.h3 == st_h3)].iloc[0]
    o = occ[occ.cell == row.cell]
    arr, dep = o.arrivals.to_numpy(float), o.departures.to_numpy(float)
    stock = row.start_stock + cumulative_balance(arr, dep)
    hrs = np.arange(HOURS)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    a1.bar(hrs + 0.5, arr, width=0.8, color=IN_COLOUR, label="arrivals")
    a1.bar(hrs + 0.5, -dep, width=0.8, color=OUT_COLOUR, label="departures (shown below 0)")
    a1.axhline(0, color="#999999", linewidth=0.8)
    for w, (a, b) in summ["h7"]["windows_start_hours"].items():
        a1.axvspan(a, b, color="#dddddd", zorder=0)
    a1.set_ylabel("bikes per hour"); a1.legend(fontsize=8, frameon=False, loc="upper left")
    a1.set_title(f"Main station cell {st_h3} ({scenario}); grey bands: NCHRP peak windows", fontsize=10)
    a2.plot(np.arange(HOURS + 1), stock, color="#222222", linewidth=2, label="stock B(h), expected flows")
    a2.plot(hrs, o.m.to_numpy(float), color="#888888", linewidth=2, linestyle=":",
            label="mean parked m(h), M_t/M/inf")
    a2.axhline(row.capacity, color="#222222", linewidth=1, linestyle="--")
    a2.text(0.3, row.capacity + 1, f"capacity {row.capacity:.0f}", fontsize=8, color="#222222")
    a2.set_ylim(0, row.capacity * 1.12)
    a2.set_xlabel("hour"); a2.set_ylabel("bikes in the zone")
    a2.set_xticks(range(0, HOURS + 1, 3)); a2.legend(fontsize=8, frameon=False, loc="lower left")
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, -0.01, CREDIT, fontsize=6, color="#555555")
    fig.savefig(paths.FIGURES / FIGURES[2], dpi=150, bbox_inches="tight"); plt.close(fig)

    # 4. H7: net window inflow / capacity in the busiest 10% cells
    windows = list(summ["h7"]["windows_start_hours"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rng = np.random.default_rng(load_params()["seed"])
    ticks, labels = [], []
    for i, sc in enumerate(SCENARIOS):
        t = bal[(bal.scenario == sc) & bal.top10]
        for j, w in enumerate(windows):
            x = i * 3 + j
            v = t[f"ratio_{w}"].to_numpy(float)
            ax.scatter(x + rng.uniform(-0.25, 0.25, len(v)), v, s=14, color=np.where(v >= 0, IN_COLOUR, OUT_COLOUR),
                       alpha=0.8, linewidths=0)
            ticks.append(x); labels.append(f"{sc}\n{window_label(w)}")
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1)
    ax.text(len(SCENARIOS) * 3 - 1.2, 1.02, "H7 threshold: inflow = capacity", fontsize=8, ha="right")
    ax.axhline(0.0, color="#999999", linewidth=0.8)
    ax.set_xticks(ticks, labels, fontsize=8); ax.set_ylim(-0.6, 1.15)
    ax.set_ylabel("net inflow over the window / capacity")
    ax.set_title(f"H7: busiest 10% cells, net peak-window flow against zone capacity (verdict: "
                 f"{summ['h7']['verdict']})\norange: net inflow; purple: net outflow (zone empties)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, -0.02, CREDIT, fontsize=6, color="#555555")
    fig.savefig(paths.FIGURES / FIGURES[3], dpi=150, bbox_inches="tight"); plt.close(fig)


def main() -> int:
    summary = occupancy_run()
    print(json.dumps({k: v for k, v in summary.items() if k != "step1_checks"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

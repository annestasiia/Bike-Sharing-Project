"""Stage 3: bike-share demand between H3 cells with Monte Carlo uncertainty.

Per draw:
  O_i  = (τ/2) R_i                                   home-based outbound trips
  A_j  = Σ_k w_k N_kj / Σ N_k + w_work J_j / Σ J        attraction, weights renormalised to sum 1
  t_ij = Σ_c L_ij,c k_c / v_bike                      bike time from the stage 2 path composition
  T_ij = O_i A_j e^{-γ t_ij} / Σ_l A_l e^{-γ t_il}    over pairs with t_ij <= max_bike_min
  s(d) = s_max (1 - e^{-d/d1}) e^{-d/d2}              d2 and s_max calibrated to the drawn targets
  B_ij = s(d_ij) T_ij  outbound; returns are B_ji; demand i -> j = B_ij + B_ji
Rail in-commuters, outbound from station s to cell j, returns as above:
  R    = in_commuters · rail_share · rail_bs_share · J_other / J      (plant workers walk to the gate)
  R_sj = R · m_s · W_sj / Σ_l W_sl,  W_sj = J_other,j e^{-γ t_sj} (1 - e^{-d/d1}) e^{-d/d2}, t_sj <= max_bike_min
  m_s  = main_station_share at the main station, the rest split evenly over the other stations

Run:  python -m bikezones.models.demand      (= make demand; needs make network and destinations)
      ... --draws 20         trial run with 20 draws instead of monte_carlo.n_draws
      ... --part 2/4         only the second quarter of the draws, saved to data/interim/demand_parts/
      ... --combine          merge all saved parts and write the outputs below
      ... --scenarios-only   rebuild the scenarios from the stored draws (demand_draws.parquet and
                             demand_departures_draws.npy), without recomputing the draws
Scenario P10 / P50 / P90 = mean of the monte_carlo.scenario_window_draws draws whose total demand is closest to that
quantile of total demand.
The draws are fixed by the seed, so parts give exactly the result of one full run. --combine stops if a
part is missing or was computed with other parameters or inputs.

Outputs
  data/processed/demand_h3_quantiles.parquet   daily departures per cell: P10/P50/P90, interval width
  data/processed/demand_draws.parquet          one row per draw: parameters, calibration, totals
  data/processed/demand_scenarios.json         draws behind each scenario (K nearest each quantile), hourly profile
  data/interim/demand_od_scenarios.parquet     OD demand of the three scenarios (mean of their draws)
  data/interim/demand_departures_draws.npy     daily departures per draw and cell (grid id order)
  reports/tables/demand_summary.json, reports/figures/03_*.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import qmc, triang

from bikezones.data.osm_network import OSM_DIR
from bikezones.features import grid as hgrid
from bikezones.features.network import CLASSES, LEN_COLS
from bikezones.utils import paths
from bikezones.utils.params import load_params, load_study_area

PURPOSES = ("education", "services", "retail", "leisure", "transit")
# drawn parameter -> dotted path in params.yaml
DRAWN = {
    "tau": "trip_generation.trips_per_resident_day",
    **{f"w_{p}": f"attraction_weights.{p}" for p in ("work", *PURPOSES)},
    "gamma": "distribution.gamma_per_min",
    "max_bike_min": "distribution.max_bike_min",
    "target_share": "bikeshare_share.target_share_of_trips",
    "target_median_km": "bikeshare_share.target_median_trip_km",
    "d1_km": "bikeshare_share.d1_km",
    "v_bike": "speeds_kmh.bike",
    **{f"k_{c}": f"lts.penalty.{c}" for c in CLASSES},
    "non_sv_factor": "jobs.non_sv_factor",
    "plant_jobs": "jobs.plant_jobs",
    "shift_share": "jobs.plant_shift_share",
    "shift_start_h": "jobs.shift_start_h",
    "shift_end_h": "jobs.shift_end_h",
    "flat_mix": "daily_profile.flat_mix",
    "rail_share": "rail_commuters.rail_share",
    "rail_bs_share": "rail_commuters.bikeshare_share",
    "rail_main_share": "rail_commuters.main_station_share",
}
D2_RANGE_KM = (0.1, 100.0)   # search interval of the calibrated d2; the bound is reported if hit
PARTS_DIR = paths.INTERIM / "demand_parts"
INPUT_FILES = (paths.PROCESSED / "grid_h3.parquet", paths.PROCESSED / "destinations_h3.parquet",
               paths.INTERIM / "bike_od.parquet", paths.INTERIM / "jobs_total.json", OSM_DIR / "pois.parquet")


def lookup(params: dict[str, Any], dotted: str) -> dict[str, Any]:
    node: Any = params
    for part in dotted.split("."):
        node = node[part]
    return node


def latin_hypercube(triples: dict[str, dict[str, Any]], n: int, seed: int) -> pd.DataFrame:
    """n draws, triangular(low, mode, high) per parameter, stratified by a Latin hypercube."""
    names = list(triples)
    u = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    cols = {}
    for k, name in enumerate(names):
        lo, mo, hi = (float(triples[name][x]) for x in ("low", "mode", "high"))
        cols[name] = np.full(n, mo) if hi == lo else triang((mo - lo) / (hi - lo), loc=lo, scale=hi - lo).ppf(u[:, k])
    return pd.DataFrame(cols)


def mode_draw(triples: dict[str, dict[str, Any]]) -> pd.Series:
    return pd.Series({k: float(v["mode"]) for k, v in triples.items()})


def gravity(o: np.ndarray, origins: np.ndarray, attraction_d: np.ndarray, t: np.ndarray, gamma: float,
            reach: np.ndarray, n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Production-constrained gravity: T over pairs, and the outbound total of origins with no destination."""
    a = attraction_d * np.exp(-gamma * t) * reach
    denom = np.bincount(o, weights=a, minlength=n_cells)
    ok = denom[o] > 0
    trips = np.zeros_like(a)
    trips[ok] = origins[o[ok]] * a[ok] / denom[o[ok]]
    lost = origins[(denom == 0) & (origins > 0)].sum()
    return trips, lost


def weighted_median(sorted_values: np.ndarray, weights_in_order: np.ndarray) -> float:
    cum = np.cumsum(weights_in_order)
    if cum[-1] <= 0:
        return float("nan")
    return float(sorted_values[np.searchsorted(cum, cum[-1] / 2)])


def calibrate_d2(d_sorted: np.ndarray, base_sorted: np.ndarray, target_km: float,
                 lo: float = D2_RANGE_KM[0], hi: float = D2_RANGE_KM[1], iters: int = 40) -> tuple[float, str]:
    """d2 whose weighted median of d (weights base·e^{-d/d2}) equals target_km; the median grows with d2."""
    def med(d2: float) -> float:
        return weighted_median(d_sorted, base_sorted * np.exp(-d_sorted / d2))
    if med(hi) < target_km:
        return hi, "median_above_reach"
    if med(lo) > target_km:
        return lo, "median_below_reach"
    a, b = np.log(lo), np.log(hi)
    for _ in range(iters):
        m = (a + b) / 2
        if med(np.exp(m)) < target_km:
            a = m
        else:
            b = m
    return float(np.exp((a + b) / 2)), "ok"


def hourly_profile(base: list[float], flat_mix: float) -> np.ndarray:
    b = np.asarray(base, float)
    return (1 - flat_mix) * b / b.sum() + flat_mix / 24


@dataclass
class Rail:
    station: np.ndarray      # station number per pair (0 = main station)
    o: np.ndarray            # station cell index per pair
    d: np.ndarray            # destination cell index per pair
    lengths: np.ndarray      # (pairs, classes) metres
    d_km: np.ndarray
    n_stations: int
    in_commuters: float


@dataclass
class Inputs:
    o: np.ndarray            # origin cell index per pair
    d: np.ndarray            # destination cell index per pair
    lengths: np.ndarray      # (pairs, classes) metres
    d_km: np.ndarray         # plain path length per pair
    order: np.ndarray        # pairs sorted by d_km
    population: np.ndarray   # per cell
    counts: dict[str, np.ndarray]
    plant_share: np.ndarray
    other_share: np.ndarray
    sv_jobs: float
    n_cells: int
    rail: Rail | None = None


def station_cells(grid: gpd.GeoDataFrame, names: list[str]) -> list[int]:
    """Grid index of each named OSM rail station, in the order of names."""
    pois = gpd.read_parquet(OSM_DIR / "pois.parquet")
    st = pois[pois.railway.isin(["station", "halt"]) & pois.name.isin(names)].drop_duplicates("name")
    missing = sorted(set(names) - set(st.name))
    if missing:
        raise RuntimeError(f"rail stations not found in pois.parquet: {missing}")
    st = st.set_index("name").loc[names]
    cells = hgrid.point_cells(gpd.GeoDataFrame(geometry=st.geometry.representative_point()),
                              load_study_area()["grid"]["h3_resolution"])
    index = pd.Series(grid.index, index=grid.h3)
    return [int(index[h]) for h in cells]


def load_inputs() -> tuple[Inputs, gpd.GeoDataFrame]:
    grid = gpd.read_parquet(paths.PROCESSED / "grid_h3.parquet").sort_values("id").reset_index(drop=True)
    dest = pd.read_parquet(paths.PROCESSED / "destinations_h3.parquet").set_index("id").reindex(grid.id)
    od_all = pd.read_parquet(paths.INTERIM / "bike_od.parquet")
    pop = grid.population.to_numpy(float)
    od = od_all[pop[od_all.o.to_numpy()] > 0].reset_index(drop=True)        # only origins with residents
    lengths = od[LEN_COLS].to_numpy(np.float32)
    d_km = lengths.sum(1) / 1000.0
    totals = json.loads((paths.INTERIM / "jobs_total.json").read_text(encoding="utf-8"))
    stations = station_cells(grid, load_params()["rail_commuters"]["stations"])
    rp = od_all[od_all.o.isin(stations)].reset_index(drop=True)
    rail_len = rp[LEN_COLS].to_numpy(np.float32)
    rail = Rail(station=rp.o.map({c: k for k, c in enumerate(stations)}).to_numpy(np.int64),
                o=rp.o.to_numpy(np.int64), d=rp.d.to_numpy(np.int64), lengths=rail_len,
                d_km=rail_len.sum(1) / 1000.0, n_stations=len(stations),
                in_commuters=float(totals["in_commuters"]))
    inp = Inputs(o=od.o.to_numpy(np.int64), d=od.d.to_numpy(np.int64), lengths=lengths, d_km=d_km,
                 order=np.argsort(d_km, kind="stable"), population=pop,
                 counts={p: dest[f"n_{p}"].to_numpy(float) for p in PURPOSES},
                 plant_share=dest.plant_share.to_numpy(float), other_share=dest.other_job_share.to_numpy(float),
                 sv_jobs=float(totals["workplace"]), n_cells=len(grid), rail=rail)
    return inp, grid


def other_jobs(inp: Inputs, p: pd.Series) -> np.ndarray:
    """Jobs outside the plant per cell."""
    return max(inp.sv_jobs - p.plant_jobs, 0.0) * p.non_sv_factor * inp.other_share


def jobs(inp: Inputs, p: pd.Series) -> np.ndarray:
    return p.plant_jobs * inp.plant_share + other_jobs(inp, p)


def rail_trips(inp: Inputs, p: pd.Series, k: np.ndarray, d2: float) -> np.ndarray:
    """Outbound bike-share trips of rail in-commuters per station pair (formula in the module docstring)."""
    r = inp.rail
    other = other_jobs(inp, p)
    total = r.in_commuters * p.rail_share * p.rail_bs_share * other.sum() / jobs(inp, p).sum()
    t = r.lengths @ k / (p.v_bike * 1000 / 60)
    w = (other[r.d] * np.exp(-p.gamma * t) * (t <= p.max_bike_min)
         * (1 - np.exp(-r.d_km / p.d1_km)) * np.exp(-r.d_km / d2))
    share = np.full(r.n_stations, (1 - p.rail_main_share) / max(r.n_stations - 1, 1))
    share[0] = p.rail_main_share if r.n_stations > 1 else 1.0
    denom = np.bincount(r.station, weights=w, minlength=r.n_stations)
    ok = denom[r.station] > 0
    out = np.zeros_like(w)
    out[ok] = total * share[r.station[ok]] * w[ok] / denom[r.station[ok]]
    return out


def attraction(inp: Inputs, p: pd.Series, job: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A_j and the share of A_j that comes from plant jobs (for shift timing)."""
    w = np.array([p[f"w_{k}"] for k in ("work", *PURPOSES)], float)
    w = w / w.sum()
    a = w[0] * job / job.sum()
    for k, name in enumerate(PURPOSES, start=1):
        total = inp.counts[name].sum()
        a = a + (w[k] * inp.counts[name] / total if total > 0 else 0.0)
    plant_part = w[0] * p.plant_jobs * inp.plant_share / job.sum()
    return a, np.divide(plant_part, a, out=np.zeros_like(a), where=a > 0)


@dataclass
class PairTrips:
    """Outbound trips of one draw, home-based (pairs of Inputs) and rail (pairs of Inputs.rail) kept apart."""
    out_bs: np.ndarray       # home-based outbound bike-share trips per pair (home -> activity)
    out_rail: np.ndarray     # rail in-commuter outbound trips per station pair (station -> job)
    job: np.ndarray          # J_j per cell
    attraction: np.ndarray   # A_j per cell
    plant_frac: np.ndarray   # share of A_j from plant jobs per cell
    origins: np.ndarray      # O_i per cell
    trips: np.ndarray        # all-mode gravity trips T_ij per pair
    lost: float
    s_max: float
    d2: float
    flag: str
    all_trips: float


def pair_trips(inp: Inputs, p: pd.Series) -> PairTrips:
    """Formulas of the module docstring for one draw (stage 5 reuses this to keep rail and home-based apart)."""
    k = np.array([p[f"k_{c}"] for c in CLASSES])
    t = inp.lengths @ k / (p.v_bike * 1000 / 60)
    reach = t <= p.max_bike_min
    job = jobs(inp, p)
    a, plant_frac = attraction(inp, p, job)
    origins = p.tau / 2 * inp.population
    trips, lost = gravity(inp.o, origins, a[inp.d], t, p.gamma, reach, inp.n_cells)

    shape = trips * (1 - np.exp(-inp.d_km / p.d1_km))
    d2, flag = calibrate_d2(inp.d_km[inp.order], shape[inp.order], p.target_median_km)
    g = shape * np.exp(-inp.d_km / d2)
    all_trips = p.tau * inp.population.sum()                 # both directions, all residents
    s_max = p.target_share * all_trips / (2 * g.sum())
    out_bs = s_max * g                                       # outbound bike-share trips per pair
    out_rail = rail_trips(inp, p, k, d2) if inp.rail is not None else np.zeros(0)
    return PairTrips(out_bs=out_bs, out_rail=out_rail, job=job, attraction=a, plant_frac=plant_frac,
                     origins=origins, trips=trips, lost=float(lost), s_max=float(s_max), d2=float(d2),
                     flag=flag, all_trips=float(all_trips))


def run_draw(inp: Inputs, p: pd.Series, keep_od: bool = False) -> dict[str, Any]:
    pt = pair_trips(inp, p)
    out_bs, out_rail, s_max, d2, flag = pt.out_bs, pt.out_rail, pt.s_max, pt.d2, pt.flag
    trips, lost, origins, job, all_trips, plant_frac = pt.trips, pt.lost, pt.origins, pt.job, pt.all_trips, pt.plant_frac
    dep = (np.bincount(inp.o, weights=out_bs, minlength=inp.n_cells)
           + np.bincount(inp.d, weights=out_bs, minlength=inp.n_cells))   # departures = arrivals per cell
    if inp.rail is not None:
        dep += (np.bincount(inp.rail.o, weights=out_rail, minlength=inp.n_cells)
                + np.bincount(inp.rail.d, weights=out_rail, minlength=inp.n_cells))
    res = {
        "s_max": s_max, "d2_km": d2, "calibration": flag if s_max <= 1 else f"{flag};s_max_above_1",
        "total_trips": 2 * (out_bs.sum() + out_rail.sum()), "rail_trips": 2 * out_rail.sum(),
        "all_trips": all_trips,
        "median_km": weighted_median(inp.d_km[inp.order], out_bs[inp.order]),
        "mean_km": float((out_bs * inp.d_km).sum() / out_bs.sum()),
        "lost_outbound_share": float(lost / origins.sum()),
        "unreached_trip_share": float(1 - trips.sum() / origins.sum()),
        "departures": dep.astype(np.float32),
        "jobs_total": float(job.sum()),
    }
    if keep_od:
        res["od"] = od_frame(inp, out_bs, out_bs * (p.shift_share * plant_frac)[inp.d], out_rail)
    return res


def od_frame(inp: Inputs, out_bs: np.ndarray, shift_bs: np.ndarray, out_rail: np.ndarray) -> pd.DataFrame:
    """Outbound trips per (o, d): home-based pairs plus rail pairs (rail goes to jobs outside the plant: no shift)."""
    od = pd.DataFrame({"o": inp.o, "d": inp.d, "outbound": out_bs, "shift_out": shift_bs})
    if inp.rail is not None:
        rail = pd.DataFrame({"o": inp.rail.o, "d": inp.rail.d, "outbound": out_rail, "shift_out": 0.0})
        od = pd.concat([od, rail]).groupby(["o", "d"], as_index=False).sum()
    return od


def mean_od(inp: Inputs, draws: pd.DataFrame) -> pd.DataFrame:
    """Mean over the given draws of the outbound (and shift) trips per pair: the OD of a scenario window.

    Every draw has the same pairs (home-based and rail), so the mean is taken pair by pair."""
    if not len(draws):
        raise ValueError("no draws to average")
    out_bs = shift_bs = out_rail = 0.0
    for _, p in draws.iterrows():
        pt = pair_trips(inp, p)
        out_bs = out_bs + pt.out_bs
        shift_bs = shift_bs + pt.out_bs * (p.shift_share * pt.plant_frac)[inp.d]
        out_rail = out_rail + pt.out_rail
    k = float(len(draws))
    return od_frame(inp, out_bs / k, shift_bs / k, np.asarray(out_rail) / k)


def directed_od(od: pd.DataFrame, min_trips: float) -> pd.DataFrame:
    """Demand i -> j = outbound B_ij + return of B_ji; shift parts kept for hourly profiles in stage 5."""
    fwd = od[["o", "d", "outbound", "shift_out"]]
    ret = od.rename(columns={"o": "d", "d": "o", "outbound": "ret", "shift_out": "shift_ret"})[
        ["o", "d", "ret", "shift_ret"]]
    m = fwd.merge(ret, on=["o", "d"], how="outer").fillna(0.0)
    m["trips"] = m.outbound + m.ret
    m = m[m.trips >= min_trips]
    return m[["o", "d", "trips", "outbound", "ret", "shift_out", "shift_ret"]].astype(
        {"o": "int32", "d": "int32", **dict.fromkeys(["trips", "outbound", "ret", "shift_out", "shift_ret"], "float32")})


def scenario_windows(totals: pd.Series, quantiles: dict[str, float], k: int) -> dict[str, list[int]]:
    """For each quantile of total demand, the k draws whose total is closest to it (ties: lower draw number),
    sorted by draw number. The scenario is the mean of these draws, not a map of cell quantiles."""
    if not 1 <= k <= len(totals):
        raise ValueError(f"window of {k} draws: need 1 <= k <= {len(totals)}")
    out = {}
    for name, q in quantiles.items():
        dist = (totals - totals.quantile(q)).abs()
        order = np.lexsort((totals.index.to_numpy(), dist.to_numpy()))
        out[name] = sorted(int(i) for i in totals.index.to_numpy()[order[:k]])
    return out


def top_share(values: np.ndarray, fraction: float) -> float:
    v = np.sort(np.asarray(values, float))[::-1]
    k = max(1, int(np.ceil(fraction * len(v))))
    return float(v[:k].sum() / v.sum()) if v.sum() > 0 else float("nan")


# ---------- run ----------

def write_figures(cells: gpd.GeoDataFrame, profile: np.ndarray, top: np.ndarray, fraction: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    credit = ("Model output. Inputs: © Statistische Ämter des Bundes und der Länder 2024; © OpenStreetMap "
              "contributors; Stadt Wolfsburg (2026) dl-de/by-2-0; Statistik der BA")
    city = cells[cells.in_city]
    for col, title, cmap, name in (
        ("dep_p50", "Bike-share departures per day, P50 (H3 res 9)", "cividis", "03_demand_p50.png"),
        ("width", "Interval width (P90 - P10) / P50", "magma", "03_demand_width.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 8))
        city.plot(ax=ax, column=col, cmap=cmap, linewidth=0, legend=True, legend_kwds={"shrink": 0.6},
                  missing_kwds={"color": "#eeeeee"})
        city[city.in_opt_area].dissolve().boundary.plot(ax=ax, color="black", linewidth=0.6)
        ax.set_title(title + "\nblack line: optimisation area", fontsize=10)
        ax.set_axis_off()
        fig.text(0.01, 0.01, credit, fontsize=6, color="#555555")
        fig.savefig(paths.FIGURES / name, dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(24), profile * 100, color="#555555")
    ax.set_xlabel("start hour"); ax.set_ylabel("% of daily trips")
    ax.set_title("Daily profile at mode parameters (plant shift peaks added in stage 5)", fontsize=9)
    fig.savefig(paths.FIGURES / "03_daily_profile.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    v = np.sort(top)[::-1]
    ax.plot(np.arange(1, len(v) + 1) / len(v), np.cumsum(v) / v.sum(), color="#333333")
    ax.axvline(fraction, color="#d95f02", linestyle="--", linewidth=1)
    ax.set_xlabel("share of cells (busiest first)"); ax.set_ylabel("share of P50 departures")
    ax.set_title("Concentration of demand (optimisation area)", fontsize=9)
    fig.savefig(paths.FIGURES / "03_lorenz_demand.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def setup(n_draws: int | None = None) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    params = load_params()
    triples = {name: lookup(params, path) for name, path in DRAWN.items()}
    draws = latin_hypercube(triples, n_draws or params["monte_carlo"]["n_draws"], params["seed"])
    draws.index.name = "draw"
    return params, triples, draws


def compute(inp: Inputs, draws: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Run the given draws; results keep the draw numbers as index."""
    rows, dep = [], np.zeros((len(draws), inp.n_cells), np.float32)
    t0 = time.time()
    for k, (_, p) in enumerate(draws.iterrows()):
        r = run_draw(inp, p)
        dep[k] = r.pop("departures")
        rows.append(r)
        if k == 0 or (k + 1) % 50 == 0:
            print(f"  draw {k + 1}/{len(draws)}, {(time.time() - t0) / (k + 1):.1f} s per draw", flush=True)
    return pd.concat([draws, pd.DataFrame(rows, index=draws.index)], axis=1), dep


def fingerprint(draws: pd.DataFrame) -> str:
    """Hash of all draws and of the input files: parts may only be combined if it matches."""
    h = hashlib.sha256(pd.util.hash_pandas_object(draws, index=True).to_numpy().tobytes())
    for f in INPUT_FILES:
        h.update(f.read_bytes())
    return h.hexdigest()


def part_slice(n: int, part: int, of: int) -> np.ndarray:
    if not 1 <= part <= of:
        raise ValueError(f"part {part}/{of}: expected 1 <= part <= of")
    return np.array_split(np.arange(n), of)[part - 1]


def run_part(part: int, of: int) -> None:
    _, _, draws = setup()
    idx = part_slice(len(draws), part, of)
    inp, _ = load_inputs()
    res, dep = compute(inp, draws.iloc[idx])
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = PARTS_DIR / f"part_{part}_of_{of}"
    res.to_parquet(stem.with_suffix(".parquet"))
    np.save(stem.with_suffix(".npy"), dep)
    meta = {"part": part, "of": of, "draws": [int(idx[0]), int(idx[-1])], "n_draws": len(draws),
            "fingerprint": fingerprint(draws)}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  part {part}/{of}: draws {idx[0]}..{idx[-1]} saved to {stem.name}.*")


def load_parts(draws: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    metas = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(PARTS_DIR.glob("part_*_of_*.json"))]
    if not metas:
        raise RuntimeError(f"no parts in {PARTS_DIR}")
    of = {m["of"] for m in metas}
    if len(of) != 1:
        raise RuntimeError(f"parts of different splits in {PARTS_DIR}: {sorted(of)}; delete the old ones")
    of = of.pop()
    missing = sorted(set(range(1, of + 1)) - {m["part"] for m in metas})
    if missing:
        raise RuntimeError(f"missing parts {missing} of {of}")
    current = fingerprint(draws)
    stale = [m["part"] for m in metas if m["fingerprint"] != current]
    if stale:
        raise RuntimeError(f"parts {stale} were computed with other parameters or inputs; run them again")
    res, dep = [], []
    for part in range(1, of + 1):
        stem = PARTS_DIR / f"part_{part}_of_{of}"
        res.append(pd.read_parquet(stem.with_suffix(".parquet")))
        dep.append(np.load(stem.with_suffix(".npy")))
    return pd.concat(res), np.concatenate(dep)


def run(n_draws: int | None = None, combine: bool = False, scenarios_only: bool = False) -> dict[str, Any]:
    params, triples, draws = setup(n_draws)
    inp, grid = load_inputs()
    if scenarios_only:
        res, dep = load_stored(draws)
    else:
        res, dep = load_parts(draws) if combine else compute(inp, draws)
    return finish(params, triples, draws, res, dep, inp, grid)


def load_stored(draws: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Results of a previous full run, checked against the current draws (same parameters and seed)."""
    res = pd.read_parquet(paths.PROCESSED / "demand_draws.parquet")
    dep = np.load(paths.INTERIM / "demand_departures_draws.npy")
    if len(res) != len(draws) or dep.shape[0] != len(res) or not res.index.equals(draws.index):
        raise RuntimeError("stored draws do not match the current number of draws; run make demand")
    if not np.allclose(res[draws.columns].to_numpy(float), draws.to_numpy(float), rtol=1e-12, atol=0):
        raise RuntimeError("stored draws were made with other parameters; run make demand")
    return res, dep


def finish(params: dict[str, Any], triples: dict[str, Any], draws: pd.DataFrame, res: pd.DataFrame,
           dep: np.ndarray, inp: Inputs, grid: gpd.GeoDataFrame) -> dict[str, Any]:
    mc = params["monte_carlo"]
    q = mc["scenario_quantiles"]
    scen = scenario_windows(res.total_trips, q, int(mc["scenario_window_draws"]))
    ods, scen_meta = [], {}
    for name, idx in scen.items():
        ods.append(directed_od(mean_od(inp, draws.loc[idx]), mc["od_min_trips"]).assign(scenario=name))
        tot = res.total_trips.loc[idx]
        prof = np.mean([hourly_profile(params["daily_profile"]["base"], f) for f in draws.loc[idx, "flat_mix"]], 0)
        scen_meta[name] = {"draws": idx, "quantile": q[name],
                           "quantile_total_trips": float(res.total_trips.quantile(q[name])),
                           "total_trips": float(tot.mean()), "total_trips_min": float(tot.min()),
                           "total_trips_max": float(tot.max()), "rail_trips": float(res.rail_trips.loc[idx].mean()),
                           "hourly_profile": prof.round(6).tolist()}

    mode = run_draw(inp, mode_draw(triples))
    jobs_mode = jobs(inp, mode_draw(triples))
    cells = grid[["id", "h3", "district", "area_group", "in_city", "population", "geometry"]].copy()
    cells["jobs_mode"] = jobs_mode
    thr = params["study_area"]["min_residents_plus_jobs_per_cell"]["mode"]
    cells["in_opt_area"] = cells.in_city & (cells.population + cells.jobs_mode >= thr)
    pct = np.percentile(dep, [10, 50, 90], axis=0)
    cells["dep_p10"], cells["dep_p50"], cells["dep_p90"] = pct
    cells["dep_mean"] = dep.mean(0)
    cells["dep_mode_params"] = mode["departures"]
    cells["width"] = np.where(cells.dep_p50 > 0, (cells.dep_p90 - cells.dep_p10) / cells.dep_p50, np.nan)

    h1_frac = params["demand_checks"]["h1_top_fraction"]
    opt = cells.in_opt_area.to_numpy()
    rows_of = {name: res.index.get_indexer(idx) for name, idx in scen.items()}   # dep rows follow res
    h1 = {name: top_share(dep[r].mean(0)[opt], h1_frac) for name, r in rows_of.items()}
    pop_city = float(cells.population[cells.in_city].sum())
    summary = {
        "draws": len(draws),
        "total_trips_per_day": {k: round(float(res.total_trips.quantile(v)), 1) for k, v in q.items()},
        "rail_commuter_trips_per_day": {k: round(float(res.rail_trips.quantile(v)), 1) for k, v in q.items()},
        "trips_per_1000_residents_per_day": {k: round(float(res.total_trips.quantile(v) / cells.population.sum() * 1000), 2)
                                             for k, v in q.items()},
        "s_max": res.s_max.describe(percentiles=[.1, .5, .9]).round(4).to_dict(),
        "d2_km": res.d2_km.describe(percentiles=[.1, .5, .9]).round(3).to_dict(),
        "median_trip_km_achieved": res.median_km.describe(percentiles=[.1, .5, .9]).round(3).to_dict(),
        "calibration_flags": res.calibration.value_counts().to_dict(),
        "unreached_trip_share": res.unreached_trip_share.describe(percentiles=[.5]).round(4).to_dict(),
        "jobs_total_mode": round(float(jobs_mode.sum())),
        "opt_area": {"cells": int(opt.sum()), "population": round(float(cells.population[opt].sum())),
                     "population_share_of_city": round(float(cells.population[opt].sum() / pop_city), 4)},
        "h1_top_share": {"fraction_of_cells": h1_frac, **{k: round(v, 4) for k, v in h1.items()}},
        "scenarios": {k: {kk: vv for kk, vv in v.items() if kk != "draws"} for k, v in scen_meta.items()},
    }

    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    paths.INTERIM.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet")
    res.to_parquet(paths.PROCESSED / "demand_draws.parquet")
    np.save(paths.INTERIM / "demand_departures_draws.npy", dep)   # (draws, cells), cells in grid id order
    pd.concat(ods, ignore_index=True).to_parquet(paths.INTERIM / "demand_od_scenarios.parquet", index=False)
    (paths.PROCESSED / "demand_scenarios.json").write_text(json.dumps(scen_meta, indent=2), encoding="utf-8")
    (paths.TABLES / "demand_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_figures(cells, hourly_profile(params["daily_profile"]["base"], triples["flat_mix"]["mode"]),
                  cells.dep_p50.to_numpy()[opt], h1_frac)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bikezones.models.demand")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--draws", type=int, help="trial run with this many draws")
    group.add_argument("--part", help="compute only part k of n, e.g. 2/4")
    group.add_argument("--combine", action="store_true", help="merge saved parts and write the outputs")
    group.add_argument("--scenarios-only", action="store_true",
                       help="rebuild the scenarios from the stored draws, without recomputing them")
    args = ap.parse_args(argv)
    if args.part:
        part, of = (int(x) for x in args.part.split("/"))
        run_part(part, of)
        return 0
    print(json.dumps(run(n_draws=args.draws, combine=args.combine, scenarios_only=args.scenarios_only),
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Stage 6 step 6: fleet and rebalancing bounds on the zones of the final plans.

Trips reach zones by the stage 4 logit shares, the rule of D (models/choice.py, mu = 0):
  a_i = X_i / (exp(V_0) + X_i),  P(s | i) = W_is / (exp(V_0) + X_i),  sum_s P(s | i) = a_i
  a served trip i -> j (rate T_ij a_i a_j) starts at zone s with P(s | i) / a_i and ends at t with P(t | j) / a_j:
  departures_s = sum_i P(s | i) (T a)_i,   arrivals_t = sum_j P(t | j) (T' a)_j    (per day; sums = D)
Hourly: stage 5 cell flows scaled by the served share of the cell's trips,
  dep_s(h) = sum_i P(s | i) dep_i(h) (T a)_i / (T 1)_i,   arr_t(h) = sum_j P(t | j) arr_j(h) (T' a)_j / (T' 1)_j
T is symmetric (row = outbound + return), so a zone's arrivals equal its departures over the day.

Per plan and demand scenario (every final plan under every scenario, plan sizes fixed, as in the cross-evaluation):
fleet F = D_net / TBD (TBD low / mode / high); night stock = sum_s -min S_s(h); daily moves between 0 and
sum_s E[(A_s - D_s)+] (Skellam), compared with the same served flows where every cell is its own zone (pooling).
Headline per N: the recommended plan (smallest maximum regret) under P50 demand, TBD mode; interval over the three
demand scenarios and TBD low / high.

Run:  python -m bikezones.models.fleet   (= make fleet; needs make siting, make scenarios)
      Writes reports/tables/fleet_plans.csv, fleet_summary.json and the stage 6 figures.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from bikezones.models.capacity import (
    HOURS,
    balance_stats,
    dwell_hours,
    expected_surplus,
    fleet_size,
    periodic_occupancy,
)

TBD_LEVELS = ("low", "mode", "high")


@dataclass
class ZoneFlows:
    arr: np.ndarray          # zones x 24, served arrivals by arrival hour
    dep: np.ndarray          # zones x 24, served departures by start hour
    D: float                 # served trips per day (logit coverage)
    cell_arr: np.ndarray     # cells x 24, served arrivals per cell (for the pooling check)
    cell_dep: np.ndarray     # cells x 24


def _served_share(served: np.ndarray, total: np.ndarray) -> np.ndarray:
    return np.divide(served, total, out=np.zeros_like(served), where=total > 0)


def zone_flows(W: sparse.spmatrix, exp_v0: float, T: sparse.spmatrix, arr: np.ndarray, dep: np.ndarray,
               open_: Sequence[int]) -> ZoneFlows:
    """Served hourly arrivals and departures per zone of `open_` (column indices of W).

    W: cells x candidates walk weights; T: cells x cells trips per day; arr / dep: cells x 24 stage 5 flows whose
    row sums equal the column / row sums of T."""
    W, T = sparse.csc_matrix(W), sparse.csr_matrix(T)
    arr, dep = np.asarray(arr, float), np.asarray(dep, float)
    n = W.shape[0]
    if T.shape != (n, n) or arr.shape != (n, HOURS) or dep.shape != (n, HOURS):
        raise ValueError("W must be cells x candidates, T cells x cells, arr and dep cells x 24")
    cols = list(open_)
    Ws = W[:, cols]
    den = exp_v0 + np.asarray(Ws.sum(axis=1)).ravel()
    a = 1.0 - exp_v0 / den
    P = sparse.diags(1.0 / den) @ Ws                                   # P(s | i), cells x zones
    out_served, in_served = T @ a, T.T @ a                             # (T a)_i, (T' a)_j
    r_out = _served_share(out_served, np.asarray(T.sum(axis=1)).ravel())
    r_in = _served_share(in_served, np.asarray(T.sum(axis=0)).ravel())
    cell_dep, cell_arr = dep * r_out[:, None], arr * r_in[:, None]   # rows sum to (T a)_i, (T' a)_j
    # trips served from cell i: a_i (T a)_i; a share P(s | i) / a_i of them starts at s -> P(s | i) (T a)_i
    z_dep = np.asarray(P.T @ cell_dep)
    z_arr = np.asarray(P.T @ cell_arr)
    D = float(a @ out_served)
    return ZoneFlows(arr=z_arr, dep=z_dep, D=D, cell_arr=cell_arr * a[:, None], cell_dep=cell_dep * a[:, None])


def plan_fleet(zf: ZoneFlows, d_net: float, ride_h: float, tbd: Mapping[str, float],
               spaces: Sequence[int] | None = None) -> dict[str, Any]:
    """Fleet, night stock, Little's-law check and daily rebalancing bounds of one plan."""
    st = balance_stats(zf.arr, zf.dep)
    night = float(st["start_stock"].sum())
    transit_max = float((zf.dep.sum(0) * ride_h).max())
    surplus = expected_surplus(zf.arr.sum(1), zf.dep.sum(1))
    active = (zf.cell_arr.sum(1) + zf.cell_dep.sum(1)) > 0
    cell_surplus = expected_surplus(zf.cell_arr.sum(1)[active], zf.cell_dep.sum(1)[active])
    out: dict[str, Any] = {
        "D": zf.D, "D_net": d_net, "ride_min": ride_h * 60,
        "night_stock": night, "transit_max": transit_max,
        "net_day_abs_max": float(np.abs(st["net_day"]).max()) if len(st["net_day"]) else 0.0,
        "moves_lower": 0.0, "moves_upper": float(surplus.sum()),
        "moves_upper_cells": float(cell_surplus.sum()),
        "pooling_ratio": float(surplus.sum() / cell_surplus.sum()) if cell_surplus.sum() > 0 else float("nan"),
        "max_zone_swing": float(st["swing"].max()) if len(st["swing"]) else 0.0,
    }
    if spaces is not None:
        out["zones_swing_over_spaces"] = int((st["swing"] > np.asarray(spaces, float)).sum())
    for level in TBD_LEVELS:
        t = float(tbd[level])
        f = fleet_size(d_net, t)
        w = dwell_hours(t, ride_h)
        parked = float(periodic_occupancy(zf.arr, w).mean(1).sum()) if len(zf.arr) else 0.0
        out[f"fleet_{level}"] = f
        out[f"covers_{level}"] = bool(f >= night + transit_max)
        # Little: parked in zones + riding = D (ride + W) / 24 = D / TBD; checked on D (flows), fleet on D_net
        out[f"little_{level}"] = parked + zf.D * ride_h / HOURS - fleet_size(zf.D, t)
    return out


def recommended_plans(scen_summary: Mapping[str, Any]) -> dict[int, str]:
    """{N: scenario of the recommended plan} from scenarios_summary.json."""
    return {int(r["n_zones"]): r["recommended"] for r in scen_summary["per_n"]}


def interval(rows: pd.DataFrame) -> dict[str, float]:
    """Fleet range of one plan over the demand scenarios (rows: eval_scenario) and TBD low / high; mode at P50."""
    g = rows.set_index("eval_scenario")
    return {"low": float(g[[f"fleet_{k}" for k in TBD_LEVELS]].min().min()),
            "mode_P50": float(g.loc["P50", "fleet_mode"]),
            "high": float(g[[f"fleet_{k}" for k in TBD_LEVELS]].max().max())}


def cell_flows_of(occ: pd.DataFrame, cells: pd.Index, scenario: str) -> tuple[np.ndarray, np.ndarray]:
    """Stage 5 hourly arrivals and departures (occupancy_h3 rows) as cells x 24 arrays in model cell order."""
    o = occ[occ.scenario == scenario]
    r = cells.get_indexer(o.cell)
    if (r < 0).any():
        raise KeyError("occupancy cell not in the stage 4 cell index")
    arr, dep = np.zeros((len(cells), HOURS)), np.zeros((len(cells), HOURS))
    arr[r, o.hour.to_numpy()] = o.arrivals.to_numpy(float)
    dep[r, o.hour.to_numpy()] = o.departures.to_numpy(float)
    return arr, dep


def run(write: bool = True) -> dict[str, Any]:
    from bikezones.optimize.scenarios import load_evaluators, spaces_of
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    tbd = {k: float(params["capacity"]["trips_per_bike_day"][k]) for k in TBD_LEVELS}
    spc = params["capacity"]["size_classes_spaces"]
    plans = pd.read_parquet(paths.TABLES / "plans.parquet")
    plans = plans[plans.plan == "final"]
    cap = json.loads((paths.TABLES / "capacity_summary.json").read_text(encoding="utf-8"))
    scen = json.loads((paths.TABLES / "scenarios_summary.json").read_text(encoding="utf-8"))
    rec = recommended_plans(scen)
    model, _, evs = load_evaluators(params)
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    flows = {s: cell_flows_of(occ, model.cells, s) for s in evs}
    rows = []
    for (ps, n), g in plans.groupby(["scenario", "n_zones"], sort=True):
        idx = model.cands.get_indexer(g.cand_id)
        if (idx < 0).any():
            raise KeyError(f"plan {ps}/{n}: candidate not in the model")
        spaces = spaces_of(list(g["size"]), spc)       # plan sizes kept fixed under every demand (cross-evaluation)
        for es, ev_s in evs.items():
            ev = ev_s.evaluate(idx, spaces)
            zf = zone_flows(model.W, model.p.exp_v0, ev_s.T, *flows[es], idx)
            if not np.isclose(zf.D, ev["D"], rtol=1e-9):
                raise ValueError(f"plan {ps}/{n} under {es}: zone flows D {zf.D:.6f} != evaluator D {ev['D']:.6f}")
            for name, x in (("arrivals", zf.arr), ("departures", zf.dep)):
                if not np.isclose(x.sum(), zf.D, rtol=1e-6):
                    raise ValueError(f"plan {ps}/{n} under {es}: zone {name} {x.sum():.4f} != D {zf.D:.4f}")
            res = plan_fleet(zf, ev["D_net"], cap["flow_checks"][es]["ride_min"] / 60, tbd, spaces)
            rows.append({"plan_scenario": ps, "eval_scenario": es, "n_zones": int(n),
                         "recommended": rec.get(int(n)) == ps, "spaces": int(sum(spaces)), **res})
    table = pd.DataFrame(rows)
    worst_little = float(table[[f"little_{k}" for k in TBD_LEVELS]].abs().max().max())
    per_n = []
    for n in sorted(table.n_zones.unique()):
        g = table[(table.n_zones == n) & table.recommended]
        r = g[g.eval_scenario == "P50"].iloc[0]
        per_n.append({"n_zones": int(n), "recommended": r.plan_scenario,
                      "P50_demand": {"D_net": round(r.D_net, 1),
                                     "fleet": {k: round(float(r[f"fleet_{k}"]), 1) for k in TBD_LEVELS},
                                     "night_stock": round(r.night_stock, 1),
                                     "transit_max": round(r.transit_max, 1),
                                     "moves_upper": round(r.moves_upper, 1),
                                     "moves_upper_cells": round(r.moves_upper_cells, 1),
                                     "pooling_ratio": round(r.pooling_ratio, 3),
                                     "zones_swing_over_spaces": int(r.zones_swing_over_spaces)},
                      "fleet_interval": {k: round(v, 1) for k, v in interval(g).items()},
                      "night_stock_range": [round(float(g.night_stock.min()), 1), round(float(g.night_stock.max()), 1)],
                      "moves_upper_range": [round(float(g.moves_upper.min()), 1),
                                            round(float(g.moves_upper.max()), 1)]})
    summary = {"rule": "trips to zones by logit shares; fleet = D_net / TBD; night stock and Skellam bound on zones; "
                       "every final plan under every demand scenario, plan sizes fixed; headline = recommended plan "
                       "under P50 demand, TBD mode",
               "trips_per_bike_day": tbd,
               "stage5_all_trips": {s: {"fleet_mode": cap["fleet"][s]["fleet"]["tbd_mode"]["fleet"],
                                        "night_stock_opt_area": cap["fleet"][s]["night_stock_opt_area"],
                                        "upper_skellam_opt_area":
                                            cap["fleet"][s]["rebalancing_moves_per_day"]["upper_skellam_opt_area"]}
                                    for s in cap["fleet"]},
               "checks": {"max_abs_little": worst_little,
                          "all_plans_cover_night_stock_and_transit": {
                              k: bool(table[f"covers_{k}"].all()) for k in TBD_LEVELS},
                          "max_abs_net_day_per_zone": float(table.net_day_abs_max.max())},
               "per_n_recommended": per_n}
    if write:
        paths.TABLES.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(paths.TABLES / "fleet_plans.csv", index=False)
        (paths.TABLES / "fleet_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        from bikezones.optimize import figures
        figures.write_all()
    print(json.dumps(per_n, indent=1), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bikezones.models.fleet")
    ap.add_argument("--no-write", action="store_true", help="trial run, writes nothing")
    a = ap.parse_args(argv)
    run(write=not a.no_write)
    return 0


if __name__ == "__main__":
    sys.exit(main())

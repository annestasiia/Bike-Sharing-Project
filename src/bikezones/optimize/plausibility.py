"""Stage 7: plausibility numbers of the base run and H1 under the one-at-a-time demand variants.

Base run = every parameter at its mode (`demand.mode_draw`). Reported, each with its kind:
  input echo   a number the model is calibrated to (bike-share share of all trips, median trip length): shows the
               calibration hit its target, not that the target is right
  derived      trips per 1,000 residents per day, rail in-commuter share of trips, mean trip length, share of the
               stage 3 demand under the storage threshold `monte_carlo.od_min_trips`
H1 = share of departures in the top `demand_checks.h1_top_fraction` of optimisation-area cells (as in stage 3), for
the base run and for every demand parameter at its low and high (optimize/sensitivity.OAT_DEMAND).

Run:  python -m bikezones.optimize.plausibility   (part of make validate)
      Writes blocks `plausibility` and `h1_variants` of reports/tables/sensitivity_summary.json and
      reports/tables/h1_variants.csv.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from bikezones.optimize.sensitivity import OAT_DEMAND, lookup, with_level


def run_params(inp, params: Mapping[str, Any]) -> dict[str, Any]:
    from bikezones.models import demand as dm
    p = dm.mode_draw({name: dm.lookup(params, path) for name, path in dm.DRAWN.items()})
    r = dm.run_draw(inp, p, keep_od=True)
    od = dm.directed_od(r["od"], 0.0)
    kept = od[od.trips >= float(params["monte_carlo"]["od_min_trips"])]
    return {**r, "below_threshold_share": float(1 - kept.trips.sum() / od.trips.sum())}


def h1_share(departures: np.ndarray, opt: np.ndarray, fraction: float) -> float:
    from bikezones.models.demand import top_share
    return top_share(np.asarray(departures, float)[opt], fraction)


def run(write: bool = True) -> dict[str, Any]:

    from bikezones.models import demand as dm
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    inp = dm.load_inputs()[0]
    cells = pd.read_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet", columns=["id", "in_opt_area"])
    opt = cells.in_opt_area.to_numpy()
    frac = float(params["demand_checks"]["h1_top_fraction"])
    base = run_params(inp, params)
    pop = float(inp.population.sum())
    plaus = {
        "input_echo": {
            "bikeshare_share_of_all_trips": {"model": round(base["total_trips"] / base["all_trips"], 6),
                                             "target": params["bikeshare_share"]["target_share_of_trips"]["mode"]},
            "median_trip_km": {"model": round(base["median_km"], 3),
                               "target": params["bikeshare_share"]["target_median_trip_km"]["mode"]},
        },
        "derived": {
            "trips_per_day": round(base["total_trips"], 1),
            "trips_per_1000_residents_per_day": round(base["total_trips"] / pop * 1000, 2),
            "rail_share_of_trips": round(base["rail_trips"] / base["total_trips"], 4),
            "mean_trip_km": round(base["mean_km"], 3),
            "below_storage_threshold_share": round(base["below_threshold_share"], 5),
            "calibration": base["calibration"],
        },
    }
    rows = [{"variant": "base", "path": "", "level": "", "value": None,
             "h1": h1_share(base["departures"], opt, frac), "total_trips": base["total_trips"],
             "rail_share": base["rail_trips"] / base["total_trips"]}]
    for path in OAT_DEMAND:
        node = lookup(params, path)
        for level in ("low", "high"):
            if float(node[level]) == float(node["mode"]):
                continue
            r = run_params(inp, with_level(params, path, level))
            rows.append({"variant": f"{path}:{level}", "path": path, "level": level, "value": node[level],
                         "h1": h1_share(r["departures"], opt, frac), "total_trips": r["total_trips"],
                         "rail_share": r["rail_trips"] / r["total_trips"]})
    h1 = pd.DataFrame(rows)
    thr_support = float(params["demand_checks"]["h1_supported_share"])
    thr_reject = float(params["demand_checks"]["h1_rejected_share"])
    summary_h1 = {"fraction": frac, "base": round(float(h1.h1.iloc[0]), 4),
                  "min": round(float(h1.h1.min()), 4), "max": round(float(h1.h1.max()), 4),
                  "min_variant": h1.variant.iloc[int(h1.h1.idxmin())],
                  "max_variant": h1.variant.iloc[int(h1.h1.idxmax())],
                  "variants_below_support_threshold": h1[h1.h1 < thr_support].variant.tolist(),
                  "variants_below_reject_threshold": h1[h1.h1 < thr_reject].variant.tolist()}
    if write:
        h1.round(5).to_csv(paths.TABLES / "h1_variants.csv", index=False)
        sp = paths.TABLES / "sensitivity_summary.json"
        s = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        s["plausibility"], s["h1_variants"] = plaus, summary_h1
        sp.write_text(json.dumps(s, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"plausibility": plaus, "h1": summary_h1}, indent=1, default=float), flush=True)
    return {"plausibility": plaus, "h1_variants": summary_h1}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bikezones.optimize.plausibility")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    run(write=not a.no_write)
    return 0


if __name__ == "__main__":
    sys.exit(main())

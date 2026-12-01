"""Stage 7 external check: weekday hourly departure profile, model vs Call a Bike Hamburg 2014.

  observed  bookings over all stations per hour, Monday-Friday, shares of the weekday total; the hour label read as
            the start of the hour (shift 0) and as its end (shift 1: label - 1 h, as in NCHRP tables)
  model     departures by start hour of the stage 7 base run (all parameters at mode), shares of the day
  measures  KS = max_h |cumulative share difference|; morning (before 12 h) and afternoon peak hour; share of the
            day in each `direction_profile.peak_windows` window

Run:  python -m bikezones.optimize.external_check    (part of make validate)
      Writes reports/tables/external_profile.csv, block `external_profile` of sensitivity_summary.json and
      reports/figures/07_profile_hamburg.png.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

HOURS = 24
SHIFTS = {"label_is_start": 0, "label_is_end": 1}
COLOUR = {"model": "#2a78d6", "label_is_start": "#eb6834", "label_is_end": "#1baf7a"}


def observed_profile(hourly: pd.Series, shift_h: int) -> np.ndarray:
    """Weekday hourly shares from a time-indexed series of counts; timestamps moved back by shift_h hours first."""
    t = pd.DatetimeIndex(hourly.index) - pd.Timedelta(hours=shift_h)
    keep = t.dayofweek < 5
    prof = np.bincount(t.hour[keep], weights=np.asarray(hourly, float)[keep], minlength=HOURS)
    return prof / prof.sum()


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Largest absolute difference of the cumulative daily shares (KS statistic of two hourly distributions)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(np.cumsum(a / a.sum()) - np.cumsum(b / b.sum())).max())


def peaks(p: np.ndarray) -> dict[str, int]:
    p = np.asarray(p, float)
    return {"am_peak_hour": int(np.argmax(p[:12])), "pm_peak_hour": int(12 + np.argmax(p[12:]))}


def window_shares(p: np.ndarray, windows: Mapping[str, Any]) -> dict[str, float]:
    return {k: float(np.asarray(p, float)[a:b].sum()) for k, (a, b) in windows.items()}


def model_profile(params: Mapping[str, Any]) -> np.ndarray:
    """Departures by start hour of the base run (all parameters at mode), shares of the day."""
    from bikezones.models import capacity as C
    from bikezones.models import demand as dm
    inp = dm.load_inputs()[0]
    p = dm.mode_draw({name: dm.lookup(params, path) for name, path in dm.DRAWN.items()})
    pt = dm.pair_trips(inp, p)
    min_trips = float(params["monte_carlo"]["od_min_trips"])
    od = dm.directed_od(dm.od_frame(inp, pt.out_bs, pt.out_bs * (p.shift_share * pt.plant_frac)[inp.d],
                                    pt.out_rail), min_trips)
    fl = C.draw_flows(inp, p, C.table_profiles(params), min_trips, pairs=od)
    dep = fl.dep.sum(0)
    return dep / dep.sum()


def compare(model: np.ndarray, hourly: pd.Series, windows: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    table = pd.DataFrame({"hour": np.arange(HOURS), "model": model})
    out: dict[str, Any] = {"model": {**peaks(model), "windows": window_shares(model, windows)}}
    for name, shift in SHIFTS.items():
        obs = observed_profile(hourly, shift)
        table[name] = obs
        out[name] = {"ks": ks_distance(model, obs), **peaks(obs), "windows": window_shares(obs, windows)}
    t = pd.DatetimeIndex(hourly.index)
    out["data"] = {"first": str(t.min()), "last": str(t.max()), "weekdays": int(pd.Index(t[t.dayofweek < 5].date)
                                                                               .nunique()),
                   "weekday_bookings": int(np.asarray(hourly)[t.dayofweek < 5].sum())}
    return table, out


def write_figure(table: pd.DataFrame, summary: Mapping[str, Any], path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = table.hour.to_numpy() + 0.5
    labels = {"model": "model, base run (NCHRP 716 profiles)",
              "label_is_start": f"Hamburg 2014, hour label = start (KS {summary['label_is_start']['ks']:.3f})",
              "label_is_end": f"Hamburg 2014, hour label = end (KS {summary['label_is_end']['ks']:.3f})"}
    for k, style in (("model", "-"), ("label_is_start", "--"), ("label_is_end", ":")):
        ax.plot(x, 100 * table[k], style, color=COLOUR[k], linewidth=2, label=labels[k])
    ax.set_xticks(range(0, HOURS + 1, 3)); ax.set_xlim(0, HOURS)
    ax.set_xlabel("start hour (weekdays)"); ax.set_ylabel("share of daily departures, %")
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    d = summary["data"]
    ax.set_title(f"Weekday departure profile: model vs Call a Bike Hamburg ({d['first'][:10]} to {d['last'][:10]}, "
                 f"{d['weekdays']} weekdays)\nKS = largest gap of the cumulative daily shares", fontsize=9)
    fig.text(0.01, -0.04, "Model output; Hamburg: Roussel, Rolwes & Böhm (2025), Zenodo doi:10.5281/zenodo.14711388, "
             "CC BY 4.0, raw data Deutsche Bahn Connect (Call a Bike)", fontsize=6, color="#52514e")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(write: bool = True) -> dict[str, Any]:
    from bikezones.data.call_a_bike import hourly_totals
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    windows = params["direction_profile"]["peak_windows"]
    table, summary = compare(model_profile(params), hourly_totals(), windows)
    if write:
        paths.TABLES.mkdir(parents=True, exist_ok=True)
        table.round(6).to_csv(paths.TABLES / "external_profile.csv", index=False)
        sp = paths.TABLES / "sensitivity_summary.json"
        s = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        s["external_profile"] = summary
        sp.write_text(json.dumps(s, indent=2, default=float), encoding="utf-8")
        paths.FIGURES.mkdir(parents=True, exist_ok=True)
        write_figure(table, summary, paths.FIGURES / "07_profile_hamburg.png")
    print(json.dumps(summary, indent=1, default=float), flush=True)
    return summary


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bikezones.optimize.external_check")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    run(write=not a.no_write)
    return 0


if __name__ == "__main__":
    sys.exit(main())

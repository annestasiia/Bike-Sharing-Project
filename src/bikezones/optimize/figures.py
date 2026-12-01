"""Stage 6 figures from the stored tables (plans, scenarios, comparisons, fleet). No numbers are typed here.

Colours from viz/style.py. Scenario colours: the first three slots of the reference categorical palette (validated all-pairs, light surface;
the aqua slot is below 3:1 contrast, so every line is labelled directly and has its own marker).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from bikezones.utils import paths
from bikezones.viz.style import ACCENT, CREDIT, GRID, INK, MUTED, OTHER
from bikezones.viz.style import SCENARIO_COLOUR as COLOUR
from bikezones.viz.style import SCENARIO_MARKER as MARKER

SCENARIOS = ("P10", "P50", "P90")
FIGURES = ("06_curve.png", "06_gain_per_zone.png", "06_point_model.png", "06_robust_core.png", "06_fleet.png")
CORE_MAP_N = (20, 60, 146)        # small multiples of the robust core: a small, a middle and the largest plan


def _load(name: str):
    return json.loads((paths.TABLES / name).read_text(encoding="utf-8"))


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _line(ax, x, y, s, label_end=True, **kw):
    ax.plot(x, y, color=COLOUR[s], linewidth=2, marker=MARKER[s], markersize=5, **kw)
    if label_end:
        ax.annotate(s, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                    color=INK)


def _legend(ax, loc="upper left"):
    for s in SCENARIOS:
        ax.plot([], [], color=COLOUR[s], marker=MARKER[s], linewidth=2, label=s)
    ax.legend(title="scenario", fontsize=8, title_fontsize=8, frameon=False, loc=loc)


def _save(fig, name, plt, credit_y=-0.02):
    fig.text(0.01, credit_y, CREDIT, fontsize=6, color=MUTED)
    fig.savefig(paths.FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_all() -> list[str]:
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    scen = _load("scenarios_summary.json")
    comp = _load("comparisons_summary.json")
    allrows = pd.read_csv(paths.TABLES / "fleet_plans.csv")
    fleet = allrows[allrows.plan_scenario == allrows.eval_scenario].rename(columns={"plan_scenario": "scenario"})
    rec = allrows[allrows.recommended].rename(columns={"eval_scenario": "scenario"})
    fsum = _load("fleet_summary.json")

    # 1. zones -> served trips per day (D_net of the final plan, own scenario)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for s in SCENARIOS:
        g = fleet[fleet.scenario == s].sort_values("n_zones")
        _line(ax, g.n_zones.to_numpy(), g.D_net.to_numpy(), s)
    _legend(ax)
    ax.set_xlabel("number of zones N"); ax.set_ylabel("served trips per day (D_net)")
    ax.set_ylim(bottom=0); ax.set_xlim(0, fleet.n_zones.max() * 1.07)
    ax.set_title("Zones -> served trips per day, best plan found per scenario\n"
                 "trips need a zone at both ends; Erlang B losses at full zones subtracted", fontsize=10)
    _style(ax); _save(fig, FIGURES[0], plt)

    # 2. H4: gain per extra zone (pp of the scenario's trips)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    falls = []
    for s in SCENARIOS:
        st = scen["h4"][s]["steps"]
        x = np.array([(r["from"] + r["to"]) / 2 for r in st])
        y = np.array([r["pp_per_zone"] for r in st])
        falls.append(y.max() / y[-1])
        _line(ax, x, y, s, label_end=False)
    _legend(ax, "upper right")
    ax.set_xlabel("number of zones N (middle of the step)")
    ax.set_ylabel("gain per extra zone, pp of all trips")
    ax.set_ylim(bottom=0); ax.set_xlim(0, fleet.n_zones.max() * 1.07)
    ax.set_title(f"H4: from its largest value to the last step the gain per zone falls {min(falls):.1f}-"
                 f"{max(falls):.1f}x, with no clear knee\npre-registered threshold 1 pp per zone is above the "
                 "whole plot (uninformative test)", fontsize=10)
    _style(ax); _save(fig, FIGURES[1], plt)

    # 3. H2: point model, overstatement and overlap (two panels, two scales)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    over = []
    for s in SCENARIOS:
        pn = comp[s]["per_n"]
        n = np.array([r["n_zones"] for r in pn])
        o = np.array([r["point"]["overstatement"] for r in pn])
        over.append(o)
        _line(a1, n, 100 * o, s, label_end=False)
        _line(a2, n, 100 * np.array([r["point"]["overlap_with_pair_milp"] for r in pn]), s, label_end=False)
    a1.axhline(10, color=INK, linestyle="--", linewidth=1)
    a1.text(2, 10, "H2 rule: < 10%", fontsize=8, ha="left", va="bottom")
    a2.axhline(80, color=INK, linestyle="--", linewidth=1)
    a2.text(2, 82, "H2 rule: >= 80%", fontsize=8, ha="left", va="bottom")
    a1.set_ylabel("overstatement of the point model, %"); a2.set_ylabel("zones shared with the pair plan, %")
    a2.set_ylim(0, 105)
    for ax in (a1, a2):
        ax.set_xlabel("number of zones N"); ax.set_ylim(bottom=0); _style(ax)
        ax.set_xlim(0, fleet.n_zones.max() * 1.1)
    _legend(a1, "upper right")
    lo, hi = 1 + min(o.min() for o in over), 1 + max(o.max() for o in over)
    fig.suptitle(f"H2: planning by points promises {lo:.1f}-{hi:.1f}x the trips its plan serves by pairs, "
                 "and picks other places", fontsize=10)
    _save(fig, FIGURES[2], plt)

    # 5. robust core (H5) for three plan sizes
    cells = gpd.read_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet",
                             columns=["in_city", "in_opt_area", "geometry"])
    opt = cells[cells.in_city & cells.in_opt_area]
    outline = opt.dissolve().boundary
    cands = gpd.read_parquet(paths.PROCESSED / "candidates.parquet", columns=["cand_id", "geometry"])
    plans = pd.read_parquet(paths.TABLES / "plans.parquet")
    core = gpd.read_file(paths.TABLES / "robust_core.geojson")
    per_n = {r["n_zones"]: r for r in scen["per_n"]}
    fig, axes = plt.subplots(1, len(CORE_MAP_N), figsize=(13, 5))
    shown = plans[(plans.plan == "final") & plans.n_zones.isin(CORE_MAP_N)].cand_id
    x0, y0, x1, y1 = cands[cands.cand_id.isin(shown)].total_bounds   # same extent in every panel
    for ax, n in zip(axes, CORE_MAP_N):
        ref = per_n[n]["recommended"]
        ids = plans[(plans.plan == "final") & (plans.scenario == ref) & (plans.n_zones == n)].cand_id
        pts = cands[cands.cand_id.isin(ids)].copy()
        pts["core"] = pts.cand_id.isin(core[core.n_zones == n].cand_id)
        outline.plot(ax=ax, color=MUTED, linewidth=0.6)
        pts[~pts.core].plot(ax=ax, color=OTHER, markersize=14, edgecolor="white", linewidth=0.5)
        pts[pts.core].plot(ax=ax, color=ACCENT, markersize=14, edgecolor="white", linewidth=0.5)
        ax.set_xlim(x0 - 400, x1 + 400); ax.set_ylim(y0 - 400, y1 + 400); ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"N = {n}, plan {ref}: core {per_n[n]['core_zones']} of {n} "
                     f"({100 * per_n[n]['core_share']:.0f}%)", fontsize=9)
    axes[0].scatter([], [], color=ACCENT, s=20, label="in every scenario plan (same or adjacent cell)")
    axes[0].scatter([], [], color=OTHER, s=20, label="not in every scenario plan")
    fig.suptitle("H5: robust core of the recommended plan (smallest maximum regret); line: optimisation area",
                 fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.95))
    fig.subplots_adjust(top=0.86, bottom=0.02, left=0.01, right=0.99, wspace=0.03)
    _save(fig, FIGURES[3], plt)

    # 6. fleet and rebalancing on the zones of the recommended plan, under each demand scenario
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for s in SCENARIOS:
        g = rec[rec.scenario == s].sort_values("n_zones")
        n = g.n_zones.to_numpy()
        a1.fill_between(n, g.fleet_high, g.fleet_low, color=COLOUR[s], alpha=0.12, linewidth=0)
        _line(a1, n, g.fleet_mode.to_numpy(), s)
        _line(a2, n, g.moves_upper.to_numpy(), s)
        a2.plot(n, g.night_stock.to_numpy(), color=COLOUR[s], linewidth=1.2, linestyle=":")
    a1.set_ylabel("fleet, bikes (line: TBD mode; band: TBD low-high)")
    a2.set_ylabel("bikes")
    a2.plot([], [], color=MUTED, linewidth=2, label="daily moves, upper bound (Skellam)")
    a2.plot([], [], color=MUTED, linewidth=1.2, linestyle=":", label="night stock (one-off)")
    a2.legend(fontsize=8, frameon=False, loc="upper left")
    _legend(a1)
    a1.get_legend().set_title("demand scenario")
    for ax in (a1, a2):
        ax.set_xlabel("number of zones N"); ax.set_ylim(bottom=0); _style(ax)
        ax.set_xlim(0, fleet.n_zones.max() * 1.1)
    tbd = fsum["trips_per_bike_day"]
    fig.suptitle(f"Recommended plan of each N under each demand scenario: fleet = served trips / trips per bike "
                 f"per day (TBD {tbd['low']:g} / {tbd['mode']:g} / {tbd['high']:g});\nrebalancing between 0 and "
                 "the Skellam bound; night stock placed once", fontsize=10)
    _save(fig, FIGURES[4], plt)
    return [str(paths.FIGURES / f) for f in FIGURES]


LABEL = {
    "bikeshare_share.target_share_of_trips": "bike-share share of all trips",
    "rail_commuters.bikeshare_share": "bike-share share of rail in-commuters",
    "rail_commuters.rail_share": "rail share of in-commuters",
    "rail_commuters.main_station_share": "main station share of rail arrivals",
    "access.half_access_walk_min": "walk time to half access t50",
    "access.logit_lambda": "walk sensitivity lambda",
    "access.max_walk_min": "max walk time",
    "access.logit_mu": "zone size weight mu",
    "speeds_kmh.walk": "walk speed", "speeds_kmh.bike": "bike speed",
    "bikeshare_share.target_median_trip_km": "median trip length",
    "bikeshare_share.d1_km": "short-trip distance d1",
    "distribution.gamma_per_min": "gravity decay gamma", "distribution.max_bike_min": "max bike time",
    "capacity.overflow_probability_eps": "overflow probability eps",
    "capacity.trips_per_bike_day": "trips per bike per day",
    "trip_generation.trips_per_resident_day": "trips per resident",
}
GROUP_COLOUR = {"demand": "#2a78d6", "choice": "#eb6834", "capacity": "#1baf7a"}
STAGE7 = ("07_tornado.png", "07_structural.png")
TORNADO_SHOWN = 12     # parameters drawn; the rest is summarised in the title


def write_stage7() -> list[str]:
    """Stage 7 tornado (one at a time, N = sensitivity.tornado_n) and structural variants, from sensitivity.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from bikezones.optimize.sensitivity import tornado
    from bikezones.utils.params import load_params
    n = int(load_params()["sensitivity"]["tornado_n"])
    rows = pd.read_csv(paths.TABLES / "sensitivity.csv")
    tor = tornado(rows, n)
    shown, rest = tor.head(TORNADO_SHOWN), tor.iloc[TORNADO_SHOWN:]
    labels = [LABEL.get(p, (p.split(".")[-1].replace("_", " ") + " attraction weight") if p.startswith(
        "attraction_weights.") else p.split(".")[-1].replace("_", " ")) for p in shown.path]
    y = np.arange(len(shown))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, col, scale, origin, xlabel in ((a1, "cost_rel", 100, 0.0, "cost of being wrong, % of served trips"),
                                           (a2, "jaccard", 1, 1.0, "Jaccard index of zone sets (1 = same places)")):
        for yy, (_, r) in zip(y, shown.iterrows()):
            c = GROUP_COLOUR[r.group]
            for level, mk in (("low", "v"), ("high", "^")):
                v = r.get(f"{col}_{level}")
                if pd.notna(v):
                    ax.plot([origin, scale * v], [yy, yy], color=c, linewidth=2)
                    ax.plot(scale * v, yy, marker=mk, color=c, markersize=8, markeredgecolor="white")
        ax.set_xlabel(xlabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8)
    a1.set_xlim(left=0); a2.set_xlim(right=1.02)
    a1.set_yticks(y, labels, fontsize=8)
    handles = [Line2D([], [], color=MUTED, marker="v", linestyle="", label="parameter at low"),
               Line2D([], [], color=MUTED, marker="^", linestyle="", label="parameter at high"),
               *[Line2D([], [], color=c, linewidth=2, label=g) for g, c in GROUP_COLOUR.items()
                 if g in set(shown.group)]]
    # legend between the title and the panels, never on the data
    fig.legend(handles=handles, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.86),
               ncol=len(handles))
    fig.subplots_adjust(top=0.84)
    small = 100 * float(rest.cost_rel_max.max()) if len(rest) else 0.0
    fig.suptitle(f"One at a time, N = {n}: the {len(shown)} parameters that cost most if wrong; the other "
                 f"{len(rest)} cost at most {small:.2f}%\ncost = trips the base plan loses when the parameter is at "
                 "low / high (plans by logit greedy + search; base = all parameters at mode)", fontsize=10)
    _save(fig, STAGE7[0], plt)

    st = rows[(rows.kind == "structural") & (rows.n_zones == n)].sort_values("cost_rel")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    yy = np.arange(len(st))
    a1.barh(yy, 100 * st.cost_rel, color=ACCENT, height=0.6)
    a2.barh(yy, st.jaccard, color=OTHER, height=0.6)
    a1.set_yticks(yy, st["value"], fontsize=8)
    a1.set_xlabel("cost of being wrong, % of served trips"); a2.set_xlabel("Jaccard index (1 = same places)")
    a2.set_xlim(0, 1.02)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    fig.suptitle(f"Structural variants, N = {n}, against the base plan", fontsize=10)
    _save(fig, STAGE7[1], plt)
    return [str(paths.FIGURES / f) for f in STAGE7]


if __name__ == "__main__":
    import sys
    print("\n".join(write_stage7() if "--stage7" in sys.argv else write_all()))

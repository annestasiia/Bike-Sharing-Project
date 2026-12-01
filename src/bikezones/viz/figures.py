"""Report figures fig00-fig09 in one style.

All from stored tables; no number typed here. Static maps have no tile basemap (outlines from project data).
  fig00  hero: P50 departures, interval width, recommended plan at viz.hero_n with its robust core
  fig01  bike parking vs destinations (stage 1 Gi* gap classes)
  fig02  concentration of demand, Lorenz curves P10 / P50 / P90 (H1)
  fig03  weekday departure profile, model vs Call a Bike Hamburg 2014
  fig04  pairs vs points: pair MILP plan and point MILP plan at viz.hero_n, P50 (H2)
  fig05  zones -> served trips, P50 with the P10-P90 band (H4)
  fig06  regret matrix at viz.hero_n and maximum regret by N
  fig08  tornado (stage 7)
  fig09  hourly balance of the main station cell (H7)
fig07 (baseline vs optimum) was dropped with H3.

Run:  python -m bikezones.viz.figures     (= make figures)
"""

from __future__ import annotations

import json
import shutil
import sys

import numpy as np
import pandas as pd

from bikezones.utils import paths
from bikezones.viz import style as S

SC = ("P10", "P50", "P90")
FIGURES = ("fig00_hero.png", "fig01_infrastructure_gaps.png", "fig02_lorenz.png", "fig03_daily_profile.png",
           "fig04_pairs_vs_points.png", "fig05_zones_coverage.png", "fig06_regret.png", "fig08_tornado.png",
           "fig09_station_balance.png")
PAD_M = 400


def _load(name: str):
    return json.loads((paths.TABLES / name).read_text(encoding="utf-8"))


def _save(fig, name: str, plt, credit: str = S.CREDIT) -> str:
    fig.text(0.01, -0.01, credit, fontsize=6, color=S.MUTED, va="top")
    out = paths.FIGURES / name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out)


LEGEND_ROW_PT = 15         # height of one legend row at fontsize 8, in points (title padding above a legend)


def legend_above(ax, ncol: int = 1, rows: int | None = None, **kw) -> None:
    """Legend outside the data, between the axes and their title."""
    handles, labels = kw.pop("handles", None), None
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    else:
        labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=ncol, borderaxespad=0,
              frameon=False, fontsize=8, **kw)
    rows = rows or -(-len(labels) // ncol)
    title = ax.get_title()
    if title:
        ax.set_title(title, fontsize=10, pad=10 + LEGEND_ROW_PT * rows)


def legend_below_map(ax, handles=None) -> None:
    """Legend under a map frame (axes off), never on the map."""
    if handles is None:
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0), borderaxespad=0, frameon=False, fontsize=8)
    else:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 0), borderaxespad=0, frameon=False, fontsize=8)


class Base:
    """Cells, outlines and the extent of the optimisation area, read once."""

    def __init__(self):
        import geopandas as gpd
        self.cells = gpd.read_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet")
        city = self.cells[self.cells.in_city]
        self.city = city
        self.districts = city.dissolve("district").boundary
        self.opt_outline = city[city.in_opt_area].dissolve().boundary
        self.extent = city[city.in_opt_area].total_bounds
        self.cands = gpd.read_parquet(paths.PROCESSED / "candidates.parquet")

    def frame(self, ax, extent=None):
        x0, y0, x1, y1 = self.extent if extent is None else extent
        self.districts.plot(ax=ax, color=S.DISTRICT, linewidth=0.4)
        self.opt_outline.plot(ax=ax, color=S.OUTLINE, linewidth=0.8)
        ax.set_xlim(x0 - PAD_M, x1 + PAD_M); ax.set_ylim(y0 - PAD_M, y1 + PAD_M)
        ax.set_aspect("equal"); ax.set_axis_off()

    def points(self, cand_ids):
        return self.cands[self.cands.cand_id.isin(list(cand_ids))]


def departures(scenario: str) -> pd.Series:
    od = pd.read_parquet(paths.INTERIM / "demand_od_scenarios.parquet", columns=["scenario", "o", "trips"])
    return od[od.scenario == scenario].groupby("o").trips.sum()


def fig00(b: Base, plt, hero: int) -> str:
    from matplotlib.colors import Normalize
    scen = _load("scenarios_summary.json")
    rec = {r["n_zones"]: r for r in scen["per_n"]}[hero]
    plans = pd.read_parquet(paths.TABLES / "plans.parquet")
    ids = plans[(plans.plan == "final") & (plans.scenario == rec["recommended"]) & (plans.n_zones == hero)].cand_id
    import geopandas as gpd
    core = gpd.read_file(paths.TABLES / "robust_core.geojson")
    core_ids = set(core[core.n_zones == hero].cand_id)
    c = b.city.copy()
    c["dep"] = c["id"].map(departures("P50")).fillna(0.0)
    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.045], hspace=0.08, wspace=0.04)
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
    keys = [fig.add_subplot(gs[1, k]) for k in range(3)]
    vmax = float(np.quantile(c.dep[c.in_opt_area & (c.dep > 0)], 0.99))
    for ax, cax, col, label, vm in ((axes[0], keys[0], "dep", "bike-share departures per day, P50", vmax),
                                    (axes[1], keys[1], "width", "interval width (P90 - P10) / P50", None)):
        norm = Normalize(0, vm if vm else float(np.nanquantile(c[col][c.in_opt_area], 0.99)))
        c[c[col].notna()].plot(ax=ax, column=col, cmap=S.SEQUENTIAL, norm=norm, linewidth=0)
        b.frame(ax)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.SEQUENTIAL), cax=cax, orientation="horizontal",
                          extend="max")
        cb.set_label(label, fontsize=8); cb.ax.tick_params(labelsize=7)
    ax = axes[2]
    c[c.in_opt_area].plot(ax=ax, color="#eeede9", linewidth=0)
    pts = b.points(ids).assign(core=lambda d: d.cand_id.isin(core_ids))
    pts[~pts.core].plot(ax=ax, color=S.OTHER, markersize=16, edgecolor="white", linewidth=0.5)
    pts[pts.core].plot(ax=ax, color=S.ACCENT, markersize=16, edgecolor="white", linewidth=0.5)
    b.frame(ax)
    keys[2].set_axis_off()
    keys[2].scatter([], [], color=S.ACCENT, s=20, label="robust core (in every scenario plan)")
    keys[2].scatter([], [], color=S.OTHER, s=20, label="other zones of the plan")
    keys[2].legend(loc="center", ncol=2, fontsize=8)
    axes[0].set_title("Where trips start", fontsize=10)
    axes[1].set_title("How uncertain", fontsize=10)
    ax.set_title(f"{hero} zones, recommended plan ({rec['recommended']}): core {rec['core_zones']} of {hero}",
                 fontsize=10)
    fig.suptitle("Shared-bike parking zones in central Wolfsburg: demand, its uncertainty and the plan; "
                 "line: optimisation area", fontsize=11)
    return _save(fig, FIGURES[0], plt)


def fig01(b: Base, plt) -> str:
    import geopandas as gpd
    from matplotlib.patches import Patch
    sup = gpd.read_parquet(paths.PROCESSED / "supply_h3.parquet")
    sup = sup[sup.in_city]
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    sup.plot(ax=ax, color=sup.gap_class.map(S.GAP_COLOURS), edgecolor="white", linewidth=0.2)
    b.frame(ax, extent=sup.total_bounds)
    labels = {"gap": "many destinations, little bike parking", "matched": "destinations and parking",
              "supply_only": "parking without a destination cluster", "neither": "no cluster"}
    legend_below_map(ax, [Patch(color=S.GAP_COLOURS[k], label=v) for k, v in labels.items()])
    ax.set_title("Bike parking vs destinations: Gi* hot spots on H3 cells (stage 1)\n"
                 "dark line: optimisation area; grey lines: districts", fontsize=10)
    return _save(fig, FIGURES[1], plt, "Data: © OpenStreetMap contributors (ODbL); Stadt Wolfsburg (2026) dl-de/by-2-0")


def fig02(b: Base, plt) -> str:
    frac = float(__import__("bikezones.utils.params", fromlist=["load_params"]).load_params()
                 ["demand_checks"]["h1_top_fraction"])
    opt_ids = b.cells[b.cells.in_opt_area]["id"]
    dem = _load("demand_summary.json")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for s in SC:
        v = np.sort(departures(s).reindex(opt_ids).fillna(0.0).to_numpy())[::-1]
        x = np.arange(1, len(v) + 1) / len(v)
        ax.plot(x, np.cumsum(v) / v.sum(), color=S.SCENARIO_COLOUR[s],
                label=f"{s}: top {frac:.0%} of cells hold {dem['h1_top_share'][s]:.0%}")
    ax.plot([0, 1], [0, 1], color=S.GRID, linewidth=1)
    ax.axvline(frac, color=S.MUTED, linestyle="--", linewidth=1)
    ax.set_xlabel("share of cells, busiest first (optimisation area)"); ax.set_ylabel("share of departures")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(axis="y")
    ax.set_title("H1: demand is concentrated in few cells", fontsize=10)
    legend_above(ax)
    return _save(fig, FIGURES[2], plt)


def fig03(plt) -> str:
    t = pd.read_csv(paths.TABLES / "external_profile.csv")
    ext = _load("sensitivity_summary.json")["external_profile"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = t.hour.to_numpy() + 0.5
    ax.plot(x, 100 * t.model, color=S.ACCENT, label="model, base run (NCHRP 716 profiles)")
    ax.plot(x, 100 * t.label_is_end, color=S.SCENARIO_COLOUR["P90"], linestyle="--",
            label=f"Call a Bike Hamburg 2014, weekdays (KS {ext['label_is_end']['ks']:.3f})")
    ax.plot(x, 100 * t.label_is_start, color=S.OTHER, linestyle=":", linewidth=1.5,
            label=f"same, hour label read as start of hour (KS {ext['label_is_start']['ks']:.3f})")
    ax.set_xticks(range(0, 25, 3)); ax.set_xlim(0, 24); ax.set_ylim(bottom=0)
    ax.set_xlabel("start hour (weekdays)"); ax.set_ylabel("share of daily departures, %")
    ax.grid(axis="y")
    ax.set_title("Daily profile: model against observed bike-share bookings", fontsize=10)
    legend_above(ax)
    return _save(fig, FIGURES[3], plt, S.CREDIT + "\n" + S.CREDIT_HAMBURG)


def fig04(b: Base, plt, hero: int) -> str:
    plans = pd.read_parquet(paths.TABLES / "plans.parquet")
    cmp = pd.read_parquet(paths.TABLES / "comparison_plans.parquet")
    pair = plans[(plans.plan == "milp") & (plans.scenario == "P50") & (plans.n_zones == hero)].cand_id
    point = cmp[(cmp.plan == "point") & (cmp.scenario == "P50") & (cmp.n_zones == hero)].cand_id
    r = {x["n_zones"]: x for x in _load("comparisons_summary.json")["P50"]["per_n"]}[hero]["point"]
    both = set(pair) & set(point)
    fig, ax = plt.subplots(figsize=(8, 7))
    b.frame(ax)
    b.points(set(point) - both).plot(ax=ax, color=S.SCENARIO_COLOUR["P90"], marker="^", markersize=30,
                                     edgecolor="white", linewidth=0.5)
    b.points(set(pair) - both).plot(ax=ax, color=S.ACCENT, marker="o", markersize=26, edgecolor="white", linewidth=0.5)
    b.points(both).plot(ax=ax, color=S.MUTED, marker="D", markersize=18, edgecolor="white", linewidth=0.5)
    for c, m, lab in ((S.ACCENT, "o", "pair coverage only (trip needs a zone at both ends)"),
                      (S.SCENARIO_COLOUR["P90"], "^", "point coverage only (origins)"),
                      (S.MUTED, "D", "same candidate in both")):
        ax.scatter([], [], color=c, marker=m, s=30, label=lab)
    legend_below_map(ax)
    ax.set_title(f"H2: pairs vs points, {hero} zones, P50 (MILP plans)\nthe point plan promises "
                 f"{100 * r['overstatement']:.0f}% more trips than it serves; {100 * r['overlap_with_pair_milp']:.0f}% "
                 "of its zones are in the same or an adjacent cell as a pair zone", fontsize=10)
    return _save(fig, FIGURES[4], plt)


def fig05(plt) -> str:
    siting = _load("siting_summary.json")
    c = {s: pd.DataFrame(siting[s]["curve"]).sort_values("n_zones") for s in SC}
    n = c["P50"].n_zones.to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.fill_between(n, c["P10"].D_net, c["P90"].D_net, color=S.SCENARIO_COLOUR["P50"], alpha=0.15, linewidth=0,
                    label="P10-P90 demand scenarios")
    for s, ls in (("P10", ":"), ("P90", ":")):
        ax.plot(c[s].n_zones, c[s].D_net, color=S.SCENARIO_COLOUR[s], linestyle=ls, linewidth=1.5,
                marker=S.SCENARIO_MARKER[s], markersize=4, label=s)
    ax.plot(n, c["P50"].D_net, color=S.SCENARIO_COLOUR["P50"], marker="o", markersize=5, markeredgecolor="white",
            label="P50")
    ax.set_xlabel("number of zones N"); ax.set_ylabel("served trips per day (D_net)")
    ax.set_xlim(0, n.max() * 1.05); ax.set_ylim(bottom=0)
    ax.grid(axis="y")
    ax.set_title("H4: each extra zone adds less, but there is no clear knee", fontsize=10)
    legend_above(ax, ncol=4)
    return _save(fig, FIGURES[5], plt)


def fig06(plt, hero: int) -> str:
    reg = pd.read_csv(paths.TABLES / "regret.csv")
    m = reg[reg.n_zones == hero].pivot(index="plan_scenario", columns="eval_scenario", values="regret_rel")
    m = m.reindex(index=list(SC), columns=list(SC))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.3]})
    im = a1.imshow(100 * m.to_numpy(), cmap=S.SEQUENTIAL + "_r", vmin=0)
    for i in range(3):
        for j in range(3):
            v = 100 * m.iloc[i, j]
            a1.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.6 * 100 * np.nanmax(m.to_numpy()) else S.INK)
    a1.set_xticks(range(3), SC); a1.set_yticks(range(3), SC)
    a1.set_xlabel("demand that happens"); a1.set_ylabel("plan built for")
    a1.spines[:].set_visible(False)
    a1.set_title(f"Regret, {hero} zones (% of the best plan)", fontsize=10)
    fig.colorbar(im, ax=a1, shrink=0.8).set_label("regret, %", fontsize=8)
    w = reg.groupby(["n_zones", "plan_scenario"]).regret_rel.max().unstack()
    for s in SC:
        a2.plot(w.index, 100 * w[s], color=S.SCENARIO_COLOUR[s], marker=S.SCENARIO_MARKER[s], markersize=4,
                markeredgecolor="white", label=f"plan built for {s}")
    a2.set_xlabel("number of zones N"); a2.set_ylabel("maximum regret over scenarios, %")
    a2.set_ylim(bottom=0); a2.grid(axis="y")
    a2.set_title("Worst case of each plan", fontsize=10)
    legend_above(a2, ncol=3)
    fig.suptitle("Plans built for one demand scenario, scored under the others (zone sizes fixed)", fontsize=11,
                 y=1.06)
    return _save(fig, FIGURES[6], plt)


def fig08(plt) -> str:
    from bikezones.optimize.figures import write_stage7
    write_stage7()
    out = paths.FIGURES / FIGURES[7]
    shutil.copyfile(paths.FIGURES / "07_tornado.png", out)
    return str(out)


def fig09(plt) -> str:
    from bikezones.models.capacity import cumulative_balance
    summ = _load("capacity_summary.json")
    st_h3 = summ["h7"]["by_scenario"]["P50"]["max_cell"]["h3"]
    bal = pd.read_parquet(paths.PROCESSED / "balance_h3.parquet")
    row = bal[(bal.scenario == "P50") & (bal.h3 == st_h3)].iloc[0]
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    o = occ[(occ.scenario == "P50") & (occ.cell == row.cell)].sort_values("hour")
    arr, dep = o.arrivals.to_numpy(float), o.departures.to_numpy(float)
    stock = row.start_stock + cumulative_balance(arr, dep)
    hrs = np.arange(24)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.2], "hspace": 0.3})
    a1.bar(hrs + 0.5, arr, width=0.8, color=S.ARRIVALS, label="arrivals")
    a1.bar(hrs + 0.5, -dep, width=0.8, color=S.DEPARTURES, label="departures (below 0)")
    a1.axhline(0, color=S.MUTED, linewidth=0.8)
    for a, z in summ["h7"]["windows_start_hours"].values():
        a1.axvspan(a, z, color="#ecebe6", zorder=0)
    a1.set_ylabel("bikes per hour")
    a1.set_title("Main station cell, P50: trips by hour (grey: peak windows) and bikes in the zone", fontsize=10)
    legend_above(a1, ncol=2)
    a2.plot(np.arange(25), stock, color=S.INK, label="stock without rebalancing, expected flows")
    a2.plot(hrs, o.m.to_numpy(float), color=S.MUTED, linestyle=":", label="mean parked bikes, M_t/M/inf")
    a2.axhline(row.capacity, color=S.INK, linewidth=1, linestyle="--")
    a2.text(0.3, row.capacity * 1.02, f"zone capacity {row.capacity:.0f}", fontsize=8, color=S.INK)
    a2.set_ylim(0, row.capacity * 1.15); a2.set_xticks(range(0, 25, 3))
    a2.set_xlabel("hour"); a2.set_ylabel("bikes in the zone"); a2.grid(axis="y")
    legend_above(a2, ncol=2)
    fig.suptitle(f"H7 rejected: net inflow over a peak window is at most {summ['h7']['max_inflow_ratio']['P50']:.0%} "
                 "of zone capacity; the imbalance shows as night stock", fontsize=11)
    return _save(fig, FIGURES[8], plt)


def write_all() -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bikezones.utils.params import load_params
    S.apply(plt)
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    hero = int(load_params()["viz"]["hero_n"])
    b = Base()
    return [fig00(b, plt, hero), fig01(b, plt), fig02(b, plt), fig03(plt), fig04(b, plt, hero), fig05(plt),
            fig06(plt, hero), fig08(plt), fig09(plt)]


if __name__ == "__main__":
    print("\n".join(write_all()))
    sys.exit(0)

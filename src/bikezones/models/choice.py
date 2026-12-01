"""Stage 4: zone choice on foot, pair coverage and cannibalisation. The evaluation function of the project.

Zone choice (multinomial logit with an outside option):
  V_is = -lambda t_is + mu ln(cap_s / cap_ref),   V_0 = -lambda t50,   zones with t_is > t_max are ignored
  X_i  = sum_{s in S} exp(V_is)
  P(s | i) = exp(V_is) / (exp(V_0) + X_i),        a_i = X_i / (exp(V_0) + X_i)   (access of cell i)
  t_is = d_is / v_walk,  d_is = sqrt(d_net^2 + r_i^2)   (features/candidates.py)
Served demand (a zone is needed at both ends; choices at the two ends independent, see the model card):
  D(S)    = sum_ij T_ij a_i a_j
  D_pt(S) = sum_i O_i a_i,  O_i = sum_j T_ij       (point version, hypothesis H2)
Trips via zone n (n chosen at at least one end) and cannibalisation of n added to S:
  via_n   = sum_ij T_ij [P(n|i) a_j + a_i P(n|j) - P(n|i) P(n|j)]
  share   = 1 - (D(S + n) - D(S)) / via_n(S + n)
Access parameters are taken at their mode in stages 4-6; their ranges are run in stage 7.

Run:  python -m bikezones.models.choice     (= make choice; needs make candidates and make demand)

Outputs
  data/processed/access_baseline.parquet    a_i per cell for today's bike parking (P50 trips per cell)
  reports/tables/choice_summary.json
  reports/figures/04_access_baseline.png
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import sparse

from bikezones.utils import paths
from bikezones.utils.params import load_params

SCENARIOS = ("P10", "P50", "P90")


@dataclass(frozen=True)
class AccessParams:
    lam: float              # per walking minute
    t50: float              # min: access to one reference zone is 0.5
    mu: float               # weight of ln(capacity / cap_ref)
    walk_m_per_min: float
    t_max: float            # min
    cap_ref: float

    @property
    def exp_v0(self) -> float:
        return float(np.exp(-self.lam * self.t50))

    @classmethod
    def from_params(cls, params: Mapping[str, Any], level: str = "mode") -> AccessParams:
        a = params["access"]
        return cls(lam=a["logit_lambda"][level], t50=a["half_access_walk_min"][level], mu=a["logit_mu"][level],
                   walk_m_per_min=params["speeds_kmh"]["walk"][level] * 1000 / 60,
                   t_max=a["max_walk_min"][level], cap_ref=a["capacity_ref_spaces"])


class ChoiceModel:
    """Walk weights exp(-lambda t) of every (cell, candidate) pair within t_max, as a sparse matrix."""

    def __init__(self, walk: pd.DataFrame, cell_ids: Iterable, cand_ids: Iterable, p: AccessParams):
        self.p = p
        self.cells = pd.Index(cell_ids, name="cell_id")
        self.cands = pd.Index(cand_ids, name="cand_id")
        w = walk[walk.cand_id.isin(self.cands) & walk.cell_id.isin(self.cells)]
        t = w.dist_m.to_numpy(float) / p.walk_m_per_min
        keep = t <= p.t_max
        rows = self.cells.get_indexer(w.cell_id[keep])
        cols = self.cands.get_indexer(w.cand_id[keep])
        self.W = sparse.csr_matrix((np.exp(-p.lam * t[keep]), (rows, cols)), shape=(len(self.cells), len(self.cands)))

    def zone_vector(self, zones: Iterable | Mapping) -> np.ndarray:
        """Size factor (cap / cap_ref)^mu per candidate, 0 if not in the plan. `zones`: ids, or {id: capacity}."""
        z = np.zeros(len(self.cands))
        caps = zones if isinstance(zones, Mapping) else dict.fromkeys(zones, self.p.cap_ref)
        idx = self.cands.get_indexer(list(caps))
        if (idx < 0).any():
            raise KeyError(f"unknown candidates: {[k for k, i in zip(caps, idx) if i < 0][:5]}")
        cap = np.array([self.p.cap_ref if v is None or pd.isna(v) else float(v) for v in caps.values()])
        z[idx] = (np.maximum(cap, 1e-9) / self.p.cap_ref) ** self.p.mu
        return z

    def access(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """a_i and the denominator exp(V_0) + X_i."""
        x = self.W @ z
        den = self.p.exp_v0 + x
        return x / den, den

    def zone_probabilities(self, z: np.ndarray) -> sparse.csr_matrix:
        """P(s | i) for every cell and zone of the plan (cells x candidates, zero outside the plan)."""
        _, den = self.access(z)
        return sparse.diags(1 / den) @ self.W @ sparse.diags(z)


class Demand:
    """OD trips per day of one scenario as a sparse cells x cells matrix in the order of `cells`."""

    def __init__(self, od: pd.DataFrame, cells: pd.Index, value: str = "trips"):
        i, j = cells.get_indexer(od.o), cells.get_indexer(od.d)
        if (i < 0).any() or (j < 0).any():
            raise KeyError("OD cell not in the cell index")
        self.T = sparse.csr_matrix((od[value].to_numpy(float), (i, j)), shape=(len(cells), len(cells)))
        self.O = np.asarray(self.T.sum(axis=1)).ravel()
        self.total = float(self.T.sum())


def served(T: sparse.csr_matrix, a: np.ndarray) -> float:
    return float(a @ (T @ a))


def trips_via(T: sparse.csr_matrix, a: np.ndarray, P: sparse.csr_matrix) -> np.ndarray:
    """Trips per zone that use the zone at at least one end (inclusion-exclusion over the two ends)."""
    ta, tta = T @ a, T.T @ a
    both = np.asarray((T @ P).multiply(P).sum(axis=0)).ravel()
    return P.T @ ta + P.T @ tta - both


def evaluate(model: ChoiceModel, demand: Demand, zones: Iterable | Mapping) -> dict[str, Any]:
    """Served demand of a plan. Returns D, D_pt, totals, a_i per cell and trips via each zone of the plan."""
    z = model.zone_vector(zones)
    a, _ = model.access(z)
    P = model.zone_probabilities(z)
    in_plan = np.flatnonzero(z)
    via = trips_via(demand.T, a, P)[in_plan]
    d, d_pt = served(demand.T, a), float(demand.O @ a)
    return {"D": d, "D_pt": d_pt, "total": demand.total, "share": d / demand.total,
            "a": pd.Series(a, index=model.cells, name="access"),
            "via": pd.Series(via, index=model.cands[in_plan], name="trips_via")}


def servable(model: ChoiceModel, demand: Demand, zones: Iterable | None = None) -> float:
    """Trips with at least one zone of `zones` (default: every candidate) within reach of both ends: the ceiling of D."""
    z = model.zone_vector(model.cands if zones is None else zones)
    reach = (model.W @ z) > 0
    return float(reach.astype(float) @ (demand.T @ reach.astype(float)))


def cannibalisation(model: ChoiceModel, demand: Demand, plan: Iterable, new: str) -> dict[str, float]:
    """New trips and cannibalisation share when zone `new` is added to `plan`."""
    plan = [c for c in plan if c != new]
    before = served(demand.T, model.access(model.zone_vector(plan))[0])
    after = evaluate(model, demand, [*plan, new])
    new_trips = after["D"] - before
    via = float(after["via"].loc[new])
    return {"new_trips": new_trips, "trips_via": via, "share": 1 - new_trips / via if via > 0 else float("nan")}


# ---------- run: first results with today's bike parking ----------

def load_inputs(params: Mapping[str, Any]) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, ChoiceModel, dict[str, Demand]]:
    cells = gpd.read_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet")
    cands = gpd.read_parquet(paths.PROCESSED / "candidates.parquet")
    walk = pd.read_parquet(paths.INTERIM / "walk_cell_candidate.parquet")
    od = pd.read_parquet(paths.INTERIM / "demand_od_scenarios.parquet")
    main = cands[~cands.needs_owner_consent]
    model = ChoiceModel(walk, cells["id"], main.cand_id, AccessParams.from_params(params))
    demands = {s: Demand(od[od.scenario == s], model.cells) for s in SCENARIOS}
    return cells, main, model, demands


def write_figure(cells: gpd.GeoDataFrame, a: pd.Series, zones: gpd.GeoDataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = cells[cells.in_city].assign(access=a.reindex(cells.loc[cells.in_city, "id"]).to_numpy())
    fig, ax = plt.subplots(figsize=(9, 9))
    c.plot(ax=ax, column="access", cmap="cividis", vmin=0, vmax=1, legend=True,
           legend_kwds={"label": "access a_i (share of potential users who reach a zone)", "shrink": 0.6})
    c[c.in_opt_area].dissolve().boundary.plot(ax=ax, color="black", linewidth=0.6)
    zones.plot(ax=ax, color="white", edgecolor="black", markersize=6, linewidth=0.3)
    ax.set_title("Access to today's bike parking (OSM) as zones, mode access parameters", fontsize=10)
    ax.set_axis_off()
    fig.text(0.01, 0.01, "Data: © OpenStreetMap contributors (ODbL); Zensus 2022 (dl-de/by-2-0)", fontsize=7,
             color="#555555")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run() -> dict[str, Any]:
    params = load_params()
    cells, main, model, demands = load_inputs(params)
    p = model.p

    base = main[main.n_bike_parking > 0]
    base_caps = dict(zip(base.cand_id, base.existing_capacity))
    out: dict[str, Any] = {
        "access_params_mode": {"lambda": p.lam, "t50_min": p.t50, "mu": p.mu, "walk_m_per_min": round(p.walk_m_per_min, 2),
                               "t_max_min": p.t_max},
        "candidates_main": len(model.cands),
        "baseline_zones": len(base),
        "baseline_capacity_known": float(base.existing_capacity.sum()),
        "scenarios": {},
    }
    for s, dem in demands.items():
        ceiling = servable(model, dem)
        b = evaluate(model, dem, base_caps)
        allc = evaluate(model, dem, model.cands)
        out["scenarios"][s] = {
            "total_trips": round(dem.total, 1),
            "servable_trips": round(ceiling, 1),
            "servable_share": round(ceiling / dem.total, 4),
            "baseline": {"D": round(b["D"], 1), "D_pt": round(b["D_pt"], 1), "share_total": round(b["share"], 4),
                         "share_servable": round(b["D"] / ceiling, 4), "point_over_pair": round(b["D_pt"] / b["D"], 3)},
            "all_candidates": {"D": round(allc["D"], 1), "share_total": round(allc["share"], 4),
                               "share_servable": round(allc["D"] / ceiling, 4),
                               "point_over_pair": round(allc["D_pt"] / allc["D"], 3)},
        }
        if s == "P50":
            a50, via50 = b["a"], b["via"]

    # cannibalisation of each of today's parking zones within today's network (P50)
    dem = demands["P50"]
    ids = list(base_caps)
    full = served(dem.T, model.access(model.zone_vector(base_caps))[0])
    shares, news = [], []
    for n in ids:
        rest = {k: v for k, v in base_caps.items() if k != n}
        new = full - served(dem.T, model.access(model.zone_vector(rest))[0])
        via = float(via50.loc[n])
        if via > 1e-9:
            shares.append(1 - new / via)
            news.append(new)
    shares = np.array(shares)
    out["baseline_cannibalisation_P50"] = {
        "zones": len(shares),
        "share_median": round(float(np.median(shares)), 3),
        "share_p10": round(float(np.quantile(shares, 0.1)), 3),
        "share_p90": round(float(np.quantile(shares, 0.9)), 3),
        "trip_weighted_share": round(float(1 - np.sum(news) / via50.sum()), 3),
    }

    opt = cells.in_opt_area.to_numpy()
    w = cells.dep_p50.to_numpy()
    a_vals = a50.reindex(cells["id"]).to_numpy()
    out["baseline_access_P50"] = {
        "opt_area_departure_weighted_mean": round(float(np.average(a_vals[opt], weights=w[opt])), 4),
        "opt_area_population_weighted_mean": round(float(np.average(a_vals[opt], weights=cells.population.to_numpy()[opt])), 4),
        "opt_cells_with_access_below_0.1": int((a_vals[opt] < 0.1).sum()),
    }

    acc = cells[["id", "h3", "in_opt_area", "population", "dep_p50"]].assign(access_baseline=a_vals)
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    acc.to_parquet(paths.PROCESSED / "access_baseline.parquet", index=False)
    write_figure(cells, a50, base, paths.FIGURES / "04_access_baseline.png")
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    (paths.TABLES / "choice_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> int:
    print(json.dumps(run(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

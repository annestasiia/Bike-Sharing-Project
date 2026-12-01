"""Stage 7: one-at-a-time sensitivity and structural variants.

Every run, the base and each variant, goes through the same chain with one parameter set:
  stage 3  pair trips of one deterministic draw (`demand.mode_draw` of the parameter set), OD with the storage
           threshold `monte_carlo.od_min_trips`
  stage 5  hourly cell flows (`capacity.draw_flows`), dwell W = 24 / TBD - ride time, M_t/M/inf occupancy A_j(h),
           m*_k per size class from eps
  stage 4  choice model (walk weights of the candidate set)
  stage 6  logit greedy up to max N, then the local search per N (`LogitSearch`, capacity rule from params)
A variant is the base parameter set with one change: a ranged parameter at its low or high ("oat"), or a structural
change ("structural": size class XL, hard capacity rule, owner-consent candidates, merge radius, LTS filter, NCHRP
nonmotorized profile, 2030/2050 bike-share share).

Measures per variant and N, against the base:
  jaccard     m / (|A| + |B| - m), m = one-to-one matching of zones in the same or an adjacent H3 cell (H5 rule)
  d_share_pp  coverage share (D_net / all trips) of the variant minus that of the base, in pp
  cost        max(0, D_net(variant plan) - D_net(base plan)), both under the variant's demand and inputs; the base
              plan's zones are resized to the variant's loads; base zones lost to a rebuilt candidate set are
              replaced by the next candidates of the variant's greedy order up to N. "Cost of being wrong": trips
              per day lost by building the base plan if the variant is true (a negative raw value, `cost_raw`, means
              the search found a worse plan than the base plan; a planner would keep the better one).
              cost_rel = cost / the better of the two D_net
  kendall     Kendall tau between the greedy orders up to max N, over the candidates in both orders
Candidates are matched across runs by their head point (`point_id`), so rebuilt candidate sets can be compared.

Run:  python -m bikezones.optimize.sensitivity            (= make validate)
      ... --only <name> [--only <name>]   selected variants (names as in sensitivity.csv), e.g. trials
      ... --resume                          keep variants already in sensitivity.csv
      ... --no-write                        trial run, writes nothing
      ... --xl-only                         only the size class XL check on the stage 6 P50 / P90 demand
After the variants, `xl_check` adds size class XL on the stage 6 P50 and P90 demand.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import kendalltau

from bikezones.optimize.scenarios import match_count

BASE = "base"
# ranged parameters varied one at a time, by the stage they enter
OAT_DEMAND = (
    "trip_generation.trips_per_resident_day",
    *(f"attraction_weights.{k}" for k in ("work", "education", "retail", "services", "leisure", "transit")),
    "distribution.gamma_per_min", "distribution.max_bike_min",
    "bikeshare_share.target_share_of_trips", "bikeshare_share.target_median_trip_km", "bikeshare_share.d1_km",
    "speeds_kmh.bike", "lts.penalty.lts2", "lts.penalty.lts3", "lts.penalty.lts4", "lts.penalty.rough",
    "jobs.non_sv_factor", "jobs.plant_jobs",
    "rail_commuters.rail_share", "rail_commuters.bikeshare_share", "rail_commuters.main_station_share",
)
OAT_CHOICE = ("access.logit_lambda", "access.half_access_walk_min", "access.max_walk_min", "speeds_kmh.walk",
              "access.logit_mu")
OAT_CAPACITY = ("capacity.overflow_probability_eps", "capacity.trips_per_bike_day")
GROUP = {**dict.fromkeys(OAT_DEMAND, "demand"), **dict.fromkeys(OAT_CHOICE, "choice"),
         **dict.fromkeys(OAT_CAPACITY, "capacity")}
# no effect on trips or hourly flows (shift peaks dropped) or on the plan
NOT_VARIED = ("jobs.plant_shift_share", "jobs.shift_start_h", "jobs.shift_end_h", "daily_profile.flat_mix",
              "lts.penalty.lts1")
STRUCTURAL = ("size_xl", "capacity_hard", "owner_consent", "merge_low", "merge_high", "lts_low", "lts_high",
              "profile_nonmotorized", "share_2030_2050")


def lookup(tree: Mapping[str, Any], dotted: str) -> Any:
    node: Any = tree
    for part in dotted.split("."):
        node = node[part]
    return node


@dataclass(frozen=True)
class Variant:
    name: str
    kind: str                 # base / oat / structural
    group: str                # demand / choice / capacity / structural / base
    path: str = ""            # dotted parameter path (oat)
    level: str = ""           # low / high (oat)
    value: Any = None         # parameter value used (oat), or a short description


def oat_variants(params: Mapping[str, Any]) -> tuple[list[Variant], list[str]]:
    """Low and high of every varied parameter; a level equal to the mode is skipped (listed in the second value)."""
    out, skipped = [], []
    for path in (*OAT_DEMAND, *OAT_CHOICE, *OAT_CAPACITY):
        node = lookup(params, path)
        for level in ("low", "high"):
            if float(node[level]) == float(node["mode"]):
                skipped.append(f"{path}:{level}")
                continue
            out.append(Variant(f"{path}:{level}", "oat", GROUP[path], path, level, node[level]))
    return out, skipped


def structural_variants(params: Mapping[str, Any]) -> list[Variant]:
    s, lts = params["sensitivity"], params["lts"]["max_distance_to_lts2_m"]
    lo, hi = s["merge_radius_m_variants"]
    desc = {"size_xl": f"size class XL = {s['xl_spaces']} spaces", "capacity_hard": "hard capacity rule",
            "owner_consent": "owner-consent candidates included", "merge_low": f"merge radius {lo} m",
            "merge_high": f"merge radius {hi} m", "lts_low": f"LTS filter {lts['low']} m",
            "lts_high": f"LTS filter {lts['high']} m", "profile_nonmotorized": "NCHRP nonmotorized profile",
            "share_2030_2050": "bike-share share 2030/2050 scenario"}
    return [Variant(k, "structural", "structural", value=desc[k]) for k in STRUCTURAL]


def with_level(params: Mapping[str, Any], path: str, level: str) -> dict[str, Any]:
    """Copy of params with the mode of `path` replaced by its `level` (everything downstream reads the mode)."""
    p = copy.deepcopy(dict(params))
    node = lookup(p, path)
    node["mode"] = node[level]
    return p


@dataclass(frozen=True)
class CandidateSpec:
    owner_consent: bool = False
    merge_radius_m: float | None = None     # None = stored candidates
    lts_max_m: float | None = None


def apply_variant(params: Mapping[str, Any], v: Variant) -> tuple[dict[str, Any], CandidateSpec]:
    """Parameter set and candidate set of a variant."""
    if v.kind == "oat":
        return with_level(params, v.path, v.level), CandidateSpec()
    p = copy.deepcopy(dict(params))
    spec = CandidateSpec()
    if v.kind == BASE:
        return p, spec
    s = p["sensitivity"]
    lts = p["lts"]["max_distance_to_lts2_m"]
    radius = p["candidates"]["merge_radius_m"]
    if v.name == "size_xl":
        p["capacity"]["size_classes_spaces"] = {**p["capacity"]["size_classes_spaces"], "XL": int(s["xl_spaces"])}
    elif v.name == "capacity_hard":
        p["optimisation"]["capacity_rule"] = "hard"
    elif v.name == "owner_consent":
        spec = CandidateSpec(owner_consent=True)
    elif v.name in ("merge_low", "merge_high"):
        spec = CandidateSpec(merge_radius_m=float(s["merge_radius_m_variants"][v.name == "merge_high"]),
                             lts_max_m=float(lts["mode"]))
    elif v.name in ("lts_low", "lts_high"):
        spec = CandidateSpec(merge_radius_m=float(radius), lts_max_m=float(lts["low" if v.name == "lts_low"
                                                                                else "high"]))
    elif v.name == "profile_nonmotorized":
        p["direction_profile"]["variant"] = "nonmotorized"
    elif v.name == "share_2030_2050":
        p["bikeshare_share"]["target_share_of_trips"]["mode"] = \
            p["bikeshare_share"]["target_share_scenario_2030_2050"]["mode"]
    else:
        raise KeyError(f"unknown variant {v.name}")
    return p, spec


# --- measures ---

def jaccard_tolerant(cells_a: Sequence[str], cells_b: Sequence[str], neighbours: Mapping[str, set[str]]) -> float:
    """m / (|A| + |B| - m) with m = one-to-one matches in the same or an adjacent cell."""
    if not len(cells_a) and not len(cells_b):
        return 1.0
    m = int((match_count(list(cells_a), list(cells_b), neighbours) >= 0).sum())
    return m / (len(cells_a) + len(cells_b) - m)


def kendall_common(order_a: Sequence[Any], order_b: Sequence[Any]) -> tuple[float, int]:
    """Kendall tau between two priority orders over the items in both; (nan, n) with fewer than 3 common items."""
    rank_b = {k: i for i, k in enumerate(order_b)}
    common = [k for k in order_a if k in rank_b]
    if len(common) < 3:
        return float("nan"), len(common)
    tau = kendalltau(np.arange(len(common)), [rank_b[k] for k in common]).statistic
    return float(tau), len(common)


# --- one run ---

@dataclass
class RunResult:
    total: float                                  # all bike-share trips per day of the run
    order: list[Any]                              # greedy order, candidate keys (point_id)
    plans: dict[int, list[Any]]                   # N -> keys of the plan
    cells: dict[int, list[str]]                   # N -> H3 cell of each zone
    values: dict[int, dict[str, Any]]             # N -> D, D_net, lost, sizes
    evaluate: Any = field(repr=False, default=None)   # keys -> evaluate_sized result under this run, or None
    info: dict[str, Any] = field(default_factory=dict)


def size_factor(spaces: Sequence[int], cap_ref: float, mu: float) -> np.ndarray:
    """(cap / cap_ref)^mu per zone (models/choice.py zone_vector)."""
    return (np.maximum(np.asarray(spaces, float), 1e-9) / cap_ref) ** mu


class Context:
    """Inputs read once: stage 3 inputs, cells, stored candidates and walks, H3 neighbours; walk graph on demand."""

    def __init__(self, params: Mapping[str, Any]):
        import geopandas as gpd

        from bikezones.features.grid import neighbours as h3_neighbours
        from bikezones.models import demand as dm
        from bikezones.utils import paths
        self.params = params
        self.inp = dm.load_inputs()[0]
        self.cells = gpd.read_parquet(paths.PROCESSED / "demand_h3_quantiles.parquet")
        if not (self.cells["id"].to_numpy() == np.arange(self.inp.n_cells)).all():
            raise ValueError("demand_h3_quantiles.parquet is not in cell index order")
        self.cands = gpd.read_parquet(paths.PROCESSED / "candidates.parquet")
        self.walk = pd.read_parquet(paths.INTERIM / "walk_cell_candidate.parquet")
        self.neighbours = {k: set(v) for k, v in h3_neighbours(sorted(set(self.cells.h3))).items()}
        self._graph = None
        self._points = None

    def graph(self):
        if self._graph is None:
            from bikezones.features import candidates as FC
            from bikezones.features import network as net
            from bikezones.utils.params import load_study_area
            crs = load_study_area()["crs_metric"]
            nodes, _, node_xy, walk_arcs, walk_ok = FC.walk_graph(crs)
            cells = self.cells.to_crs(crs)
            cell_node, cell_r, walk_max_m = FC.cell_walk_setup(cells, node_xy, walk_ok, self.params)
            self._graph = (net.arcs_matrix(walk_arcs, len(nodes)), cell_node, cells["id"].to_numpy(), cell_r,
                           walk_max_m)
        return self._graph

    def candidates(self, spec: CandidateSpec) -> tuple[pd.DataFrame, pd.DataFrame, dict[Any, Any]]:
        """(candidates with cand_id, point_id, h3; walk rows; point_id of any member point -> head point_id)."""
        if spec.merge_radius_m is None:
            c = self.cands if spec.owner_consent else self.cands[~self.cands.needs_owner_consent]
            walk = self.walk[self.walk.cand_id.isin(c.cand_id)]
            return c[["cand_id", "point_id", "h3"]].reset_index(drop=True), walk, {}
        return self._rebuilt(spec)

    def _rebuilt(self, spec: CandidateSpec):
        import geopandas as gpd

        from bikezones.features import candidates as FC
        from bikezones.utils import paths
        from bikezones.utils.params import load_study_area, load_yaml
        crs = load_study_area()["crs_metric"]
        if self._points is None:
            self._points = gpd.read_parquet(paths.INTERIM / "candidate_points.parquet").to_crs(crs)
        pts = self._points
        pc = self.params["candidates"]
        priority = list(load_yaml(paths.CONFIG / "candidates.yaml")["sources"])
        reason = FC.exclusion_reason(pts, pc["max_walk_snap_m"], spec.lts_max_m)
        elig = pts[(reason == "").to_numpy()].drop(columns=["cand_id", "status", "excluded"])
        cands, origin = FC.merge_points(elig, priority, spec.merge_radius_m)
        head_of = dict(zip(cands.cand_id, cands.point_id))
        member_head = dict(zip(elig.point_id, origin.reindex(elig.index).map(head_of)))
        if not spec.owner_consent:
            cands = cands[~cands.needs_owner_consent]
        old = dict(zip(self.cands.point_id, self.cands.cand_id))
        reuse = cands[cands.point_id.isin(old)]
        new = cands[~cands.point_id.isin(old)]
        ren = dict(zip(reuse.point_id.map(old), reuse.cand_id))
        walk = self.walk[self.walk.cand_id.isin(ren)].assign(cand_id=lambda d: d.cand_id.map(ren))
        if len(new):
            mat, cell_node, cell_id, cell_r, walk_max_m = self.graph()
            extra = FC.cell_candidate_walk(mat, cell_node, cell_id, cell_r, new.walk_node.to_numpy(),
                                           new.walk_snap_m.to_numpy(), new.cand_id.to_numpy(), walk_max_m)
            walk = pd.concat([walk, extra], ignore_index=True)
        return cands[["cand_id", "point_id", "h3"]].reset_index(drop=True), walk, member_head


def run_chain(ctx: Context, params: Mapping[str, Any], spec: CandidateSpec, n_zones: Sequence[int]) -> RunResult:
    """Stage 3 -> 5 -> 4 -> 6 for one parameter set and candidate set."""
    from bikezones.models import capacity as C
    from bikezones.models import choice as CH
    from bikezones.models import demand as dm
    from bikezones.optimize.logit_search import LogitSearch
    from bikezones.optimize.scenarios import ScenarioEvaluator, spaces_of
    t0 = time.perf_counter()
    triples = {name: dm.lookup(params, path) for name, path in dm.DRAWN.items()}
    p = dm.mode_draw(triples)
    inp = ctx.inp
    pt = dm.pair_trips(inp, p)
    min_trips = float(params["monte_carlo"]["od_min_trips"])
    od = dm.directed_od(dm.od_frame(inp, pt.out_bs, pt.out_bs * (p.shift_share * pt.plant_frac)[inp.d],
                                    pt.out_rail), min_trips)
    prof = C.table_profiles(params)
    fl = C.draw_flows(inp, p, prof, min_trips, pairs=od)
    tbd, eps = C.case_params(params, "mode")
    occ = C.periodic_occupancy(fl.arr, C.dwell_hours(tbd, fl.ride_h))
    classes = {k: int(v) for k, v in params["capacity"]["size_classes_spaces"].items()}
    m_star = {k: C.max_mean_for(v, eps) for k, v in classes.items()}

    cands, walk, member_head = ctx.candidates(spec)
    ap = CH.AccessParams.from_params(params)
    model = CH.ChoiceModel(walk, ctx.cells["id"], cands.cand_id, ap)
    dem = CH.Demand(od, model.cells)
    key = cands.point_id.to_numpy()
    idx_of = {k: i for i, k in enumerate(key)}
    cell_of = cands.h3.to_numpy()
    opt = params["optimisation"]
    rule = opt.get("capacity_rule", "hard")
    checked = int(opt.get("search_loss_checked_moves", 5))
    n_max = max(n_zones)

    def search_for(W):
        ev = ScenarioEvaluator(W, ap.exp_v0, dem.T, occ, fl.arr)
        return ev, LogitSearch(W, ap.exp_v0, dem.T, occ, m_star, rule=rule, evaluator=ev, spaces=classes,
                               checked_moves=checked)

    ev0, s0 = search_for(model.W)
    max_passes = int(params["sensitivity"]["mu_max_passes"])

    def scaled(idx: Sequence[int]):
        """Evaluator whose walk weights carry the size factors of the plan `idx` (fixed point of sizes <-> loads
        when mu > 0; the evaluator of the plain weights otherwise). Returns (evaluator, search, result, passes)."""
        if ap.mu <= 0 or not len(idx):
            return ev0, s0, ev0.evaluate_sized(list(idx), m_star, classes), 1
        ev, se, sizes = ev0, s0, None
        for k in range(1, max_passes + 1):
            r = ev.evaluate_sized(list(idx), m_star, classes)
            if r["sizes"] == sizes:
                return ev, se, r, k
            sizes = r["sizes"]
            z = np.ones(model.W.shape[1])
            z[list(idx)] = size_factor(spaces_of(sizes, classes), ap.cap_ref, ap.mu)
            ev, se = search_for(model.W @ sparse.diags(z))
        return ev, se, ev.evaluate_sized(list(idx), m_star, classes), max_passes

    order = s0.greedy(n_max)
    plans, values = {}, {}
    for n in n_zones:
        open_ = [int(c) for c in s0.run(order[:n]).cands]
        passes = 1
        if ap.mu > 0:     # search again with the size factors of the current plan
            for passes in range(1, max_passes + 1):
                _, se, _, _ = scaled(open_)
                new = [int(c) for c in se.run(open_).cands]
                if set(new) == set(open_):
                    break
                open_ = new
        r = scaled(open_)[2]
        plans[n] = [key[i] for i in open_]
        values[n] = {"D": r["D"], "D_net": r["D_net"], "lost": r["lost"], "sizes": list(r["sizes"]),
                     "mu_passes": passes}

    def evaluate(keys: Sequence[Any]) -> dict[str, Any]:
        """A plan given by head points under this run: points mapped to the candidate that holds them now."""
        keys = list(keys)
        idx, missing = [], 0
        for k in keys:
            k2 = k if k in idx_of else member_head.get(k)
            if k2 in idx_of:
                idx.append(idx_of[k2])
            else:
                missing += 1
        idx = list(dict.fromkeys(idx))
        short = len(keys) - len(idx)          # zones lost to a rebuilt candidate set (dropped or merged)
        for c in order:                       # completed to N with this run's greedy order
            if len(idx) >= len(keys):
                break
            if int(c) not in idx:
                idx.append(int(c))
        r = scaled(idx)[2]            # same evaluation as the run's own plans (sizes <-> attraction if mu > 0)
        return {**r, "missing": missing, "merged": short - missing}

    return RunResult(total=float(dem.total), order=[key[i] for i in order], plans=plans,
                     cells={n: [cell_of[idx_of[k]] for k in ks] for n, ks in plans.items()}, values=values,
                     evaluate=evaluate,
                     info={"seconds": round(time.perf_counter() - t0, 1), "ride_min": round(fl.ride_h * 60, 2),
                           "candidates": len(cands), "m_star": {k: round(v, 3) for k, v in m_star.items()}})


def compare(base: RunResult, var: RunResult, v: Variant, neighbours: Mapping[str, set[str]],
            classes: Iterable[str]) -> list[dict[str, Any]]:
    tau, n_common = kendall_common(base.order, var.order)
    rows = []
    for n, keys in var.plans.items():
        vb = base.values[n]
        vv = var.values[n]
        b_under_v = var.evaluate(base.plans[n])
        raw = vv["D_net"] - b_under_v["D_net"]
        cost = max(0.0, raw)      # a planner who knows the variant keeps the better of the two plans
        rows.append({
            "variant": v.name, "kind": v.kind, "group": v.group, "path": v.path, "level": v.level,
            "value": v.value, "n_zones": int(n), "total": var.total, "D": vv["D"], "D_net": vv["D_net"],
            "share_net": vv["D_net"] / var.total,
            "d_share_pp": 100 * (vv["D_net"] / var.total - vb["D_net"] / base.total),
            "jaccard": jaccard_tolerant(base.cells[n], var.cells[n], neighbours),
            "identical": set(keys) == set(base.plans[n]),
            "cost": cost, "cost_rel": cost / max(vv["D_net"], b_under_v["D_net"]) if cost > 0 else 0.0,
            "cost_raw": raw,
            "base_zones_missing": b_under_v["missing"], "base_zones_merged": b_under_v["merged"],
            "kendall": tau, "kendall_common": n_common,
            "over_zones": sum(s == "over" for s in vv["sizes"]),
            **{f"zones_{k}": sum(s == k for s in vv["sizes"]) for k in classes},
            "mu_passes": vv["mu_passes"], "seconds": var.info["seconds"],
        })
    return rows


def tornado(rows: pd.DataFrame, n: int) -> pd.DataFrame:
    """Per varied parameter at N = n: Jaccard and relative cost at low and high, sorted by the larger cost."""
    t = rows[(rows.n_zones == n) & (rows.kind == "oat")]
    out = t.pivot_table(index=["path", "group"], columns="level", values=["jaccard", "cost_rel"], aggfunc="first")
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    cost_cols = [c for c in out.columns if c.startswith("cost_rel")]
    out["cost_rel_max"] = out[cost_cols].max(axis=1)
    out["jaccard_min"] = out[[c for c in out.columns if c.startswith("jaccard")]].min(axis=1)
    return out.reset_index().sort_values("cost_rel_max", ascending=False)


def run(only: Sequence[str] = (), resume: bool = False, write: bool = True) -> dict[str, Any]:
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    n_zones = [int(n) for n in params["sensitivity"]["n_zones"]]
    oat, skipped = oat_variants(params)
    variants = [*oat, *structural_variants(params)]
    if only:
        unknown = set(only) - {v.name for v in variants}
        if unknown:
            raise KeyError(f"unknown variants: {sorted(unknown)}")
        variants = [v for v in variants if v.name in only]
    out_csv = paths.TABLES / "sensitivity.csv"
    done = pd.read_csv(out_csv) if resume and out_csv.exists() else pd.DataFrame()
    if len(done):
        variants = [v for v in variants if v.name not in set(done.variant)]
    t0 = time.perf_counter()
    ctx = Context(params)
    base_v = Variant(BASE, BASE, BASE)
    base = run_chain(ctx, params, CandidateSpec(), n_zones)
    print(json.dumps({"base": {n: round(v["D_net"], 2) for n, v in base.values.items()}, "total": round(base.total, 1),
                      **base.info, "setup_s": round(time.perf_counter() - t0, 1)}), flush=True)
    classes = list(params["capacity"]["size_classes_spaces"]) + ["XL"]
    rows = compare(base, base, base_v, ctx.neighbours, classes)
    frames = [done] if len(done) else []
    for k, v in enumerate(variants):
        p, spec = apply_variant(params, v)
        res = run_chain(ctx, p, spec, n_zones)
        rows += compare(base, res, v, ctx.neighbours, classes)
        r = [x for x in rows if x["variant"] == v.name and x["n_zones"] == params["sensitivity"]["tornado_n"]]
        print(json.dumps({"k": f"{k + 1}/{len(variants)}", "variant": v.name, "s": res.info["seconds"],
                          **{x: round(r[0][x], 4) for x in ("jaccard", "cost_rel", "d_share_pp")}} if r else
                         {"variant": v.name}), flush=True)
        if write:
            table = pd.concat([*frames, pd.DataFrame(rows)], ignore_index=True)
            table = table.drop_duplicates(["variant", "n_zones"], keep="last")
            paths.TABLES.mkdir(parents=True, exist_ok=True)
            table.to_csv(out_csv, index=False)
    table = pd.concat([*frames, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(["variant", "n_zones"],
                                                                                        keep="last")
    summary = summarise(table, base, params, skipped)
    if write:
        table.to_csv(out_csv, index=False)
        (paths.TABLES / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2, default=float),
                                                               encoding="utf-8")
    return summary


def summarise(table: pd.DataFrame, base: RunResult, params: Mapping[str, Any], skipped: Sequence[str]
              ) -> dict[str, Any]:
    from bikezones.utils import paths
    n_t = int(params["sensitivity"]["tornado_n"])
    siting = json.loads((paths.TABLES / "siting_summary.json").read_text(encoding="utf-8"))
    p50 = {r["n_zones"]: r["D_net"] for r in siting["P50"]["curve"]}
    tor = tornado(table, n_t)
    st = table[(table.kind == "structural") & (table.n_zones == n_t)]
    return {
        "base": {"total_trips": round(base.total, 2), "D_net": {n: round(v["D_net"], 2) for n, v in base.values.items()},
                 "P50_D_net_final": {n: p50.get(n) for n in base.values}, **base.info},
        "not_varied": list(NOT_VARIED), "skipped_equal_to_mode": list(skipped),
        "tornado_n": n_t,
        "tornado": tor.round(4).to_dict(orient="records"),
        "structural": st[["variant", "value", "jaccard", "cost_rel", "d_share_pp"]].round(4).to_dict("records"),
        "variants_run": int(table.variant.nunique() - 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bikezones.optimize.sensitivity")
    ap.add_argument("--only", action="append", default=[], help="variant name; repeat for several")
    ap.add_argument("--resume", action="store_true", help="keep variants already in sensitivity.csv")
    ap.add_argument("--no-write", action="store_true", help="trial run, writes nothing")
    ap.add_argument("--xl-only", action="store_true", help="only the size class XL check on P50 / P90")
    a = ap.parse_args(argv)
    if not a.xl_only:
        run(a.only, a.resume, write=not a.no_write)
    xl_check(write=not a.no_write)
    return 0



# --- size class XL on the stage 6 scenarios ---

def xl_check(scenarios: Sequence[str] = ("P50", "P90"), write: bool = True) -> dict[str, Any]:
    """Plans with S/M/L and with S/M/L/XL (logit greedy + search, capacity rule from params) on the stage 6 demand
    and occupancy of each scenario, at sensitivity.n_zones. Measures as above (Jaccard, cost of being wrong with the
    S/M/L plan resized under S/M/L/XL, change of D_net), plus zones that get XL."""
    from bikezones.models import capacity as C
    from bikezones.models import choice as CH
    from bikezones.optimize.logit_search import LogitSearch
    from bikezones.optimize.scenarios import evaluator_for
    from bikezones.utils import paths
    from bikezones.utils.params import load_params
    params = load_params()
    n_zones = [int(n) for n in params["sensitivity"]["n_zones"]]
    _cells, main, model, demands = CH.load_inputs(params)
    occ = pd.read_parquet(paths.PROCESSED / "occupancy_h3.parquet")
    cap = json.loads((paths.TABLES / "capacity_summary.json").read_text(encoding="utf-8"))
    from bikezones.features.grid import neighbours as h3_neighbours
    cell_of = np.asarray(main.set_index("cand_id").h3.reindex(model.cands))
    nb = {k: set(v) for k, v in h3_neighbours(sorted(set(cell_of))).items()}
    opt = params["optimisation"]
    out = {}
    for s in scenarios:
        ev = evaluator_for(model, demands[s], occ, s)
        case = cap["cases"][f"{s}/mode"]
        classes = {k: int(v) for k, v in params["capacity"]["size_classes_spaces"].items()}
        variants = {"SML": (case["m_star"], classes)}
        xl = int(params["sensitivity"]["xl_spaces"])
        variants["SMLXL"] = ({**case["m_star"], "XL": C.max_mean_for(xl, float(case["eps"]))}, {**classes, "XL": xl})
        plans = {}
        for name, (m_star, spaces) in variants.items():
            se = LogitSearch(model.W, model.p.exp_v0, demands[s].T, ev.occ, m_star,
                             rule=opt.get("capacity_rule", "hard"), evaluator=ev, spaces=spaces,
                             checked_moves=int(opt.get("search_loss_checked_moves", 5)))
            order = se.greedy(max(n_zones))
            plans[name] = {n: [int(c) for c in se.run(order[:n]).cands] for n in n_zones}
        res = []
        for n in n_zones:
            m_xl, sp_xl = variants["SMLXL"]
            r_xl = ev.evaluate_sized(plans["SMLXL"][n], m_xl, sp_xl)
            r_sml_xl = ev.evaluate_sized(plans["SML"][n], m_xl, sp_xl)
            r_sml = ev.evaluate_sized(plans["SML"][n], *variants["SML"])
            raw = r_xl["D_net"] - r_sml_xl["D_net"]
            res.append({"n_zones": n,
                        "jaccard": round(jaccard_tolerant(list(cell_of[plans["SML"][n]]),
                                                          list(cell_of[plans["SMLXL"][n]]), nb), 4),
                        "D_net_SML": round(r_sml["D_net"], 3), "D_net_SMLXL": round(r_xl["D_net"], 3),
                        "d_share_pp": round(100 * (r_xl["D_net"] - r_sml["D_net"]) / demands[s].total, 4),
                        "cost_rel": round(max(0.0, raw) / max(r_xl["D_net"], r_sml_xl["D_net"]), 5),
                        "zones_XL": sum(k == "XL" for k in r_xl["sizes"]),
                        "over_SML": sum(k == "over" for k in r_sml["sizes"])})
        out[s] = res
        print(json.dumps({s: res}), flush=True)
    if write:
        sp = paths.TABLES / "sensitivity_summary.json"
        summ = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        summ["xl_check"] = out
        sp.write_text(json.dumps(summ, indent=2, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    sys.exit(main())

# Method

This document describes the model as it is implemented. Every uncertain parameter is set in
[`config/params.yaml`](../config/params.yaml) as `{low, mode, high, source}`; keys are given in `code` below.
Results are in [`reports/tables`](../reports/tables) and the notebooks; sources and licences of the data are in
[`data.md`](data.md).

The pipeline has seven stages. Each stage reads only the stored outputs of the previous ones and is run by one
`make` target.

| Stage | Question | Module | `make` | Notebook |
| --- | --- | --- | --- | --- |
| 1 | What bike infrastructure exists today, and where are the gaps? | `features/audit.py` | `audit` | `01_audit` |
| 2 | How long does it take to walk and to cycle between places? | `features/network.py` | `network` | `02_grid_network` |
| 3 | How many shared-bike trips run between which cells, with what uncertainty? | `models/demand.py` | `demand` | `03_demand` |
| 4 | Which trips does a given set of zones serve? | `models/choice.py` | `choice` | `04_choice_coverage` |
| 5 | How many spaces does a zone need, and how many bikes does the system need? | `models/capacity.py` | `capacity` | `05_capacity_fleet` |
| 6 | Where should N zones go, and how stable is that choice? | `optimize/` | `siting scenarios compare h6 fleet` | `06_siting` |
| 7 | Which inputs move the answer? | `optimize/sensitivity.py` | `validate` | `07_validation` |

## Study area and grid

- **Demand area:** the city of Wolfsburg with a 2 km buffer (`config/study_area.yaml`), so trips that cross the
  city boundary are not cut.
- **Optimisation area:** the built-up cells of the city, cells with at least
  `study_area.min_residents_plus_jobs_per_cell` residents plus jobs. Zones are placed only here; demand is
  computed on the whole demand area.
- **Grid:** H3 resolution 9 (cell area about 0.1 km², edge about 175 m, roughly one minute on foot).

## Stage 1. Audit of today's infrastructure

- Bike parking (OSM) and the cycling network (city layer and OSM) are counted per H3 cell.
- **Completeness of the cycling network:** share of length of one source with a counterpart in the other within
  `audit.match_buffer_m`, in both directions, by infrastructure class.
- **Bike parking:** a manual sample of OSM points and expected places is compared with the city geoviewer
  ([`research/parking_check_sample.csv`](../research/parking_check_sample.csv)); agreement is reported with Wilson
  intervals.
- **Clustering:** global Moran's I with row-standardised ring-1 weights and local Getis–Ord Gi\* (999
  permutations, p ≤ 0.05):

$$
I = \frac{n}{W}\,\frac{\sum_i\sum_j w_{ij}(x_i-\bar x)(x_j-\bar x)}{\sum_i (x_i-\bar x)^2}
$$

- **Gap class** of a cell: destinations hot spot crossed with bike parking hot spot.

## Stage 2. Grid, population and travel times

- **Population:** Zensus 2022 100 m cells moved to H3 by area share,
  $P_h = \sum_c P_c\,\text{area}(c\cap h)/\text{area}(c)$.
- **Networks:** one OSM snapshot of the demand area gives a walk graph and a bike graph
  ([`config/lts_rules.yaml`](../config/lts_rules.yaml)); the bike graph respects one-way streets unless contraflow
  is tagged.
- **Level of traffic stress (LTS):** every bike edge gets a level 1–4 after a simplified Mekuria, Furth & Nixon
  (2012) scheme: road type, speed limit, lanes and cycle facility. Where a city cycling segment runs within 15 m,
  its official facility type decides. Unpaved off-road edges form an extra class `rough`.
- **Bike time:** $t = \sum_c L_c\,k_c / v_\text{bike}$, with $L_c$ the path length in LTS class $c$ and $k_c$ the
  stress penalty (`lts.penalty`). Shortest paths are searched once at the mode penalties; the length by class is
  stored per cell pair, so every Monte Carlo draw recomputes times with its own $k_c$ and $v_\text{bike}$.
- **Walk time:** network distance between cell centres and to candidate points over $v_\text{walk}$
  (`speeds_kmh.walk`).
- **Check:** ten bike routes against a public bike router
  ([`research/route_check_sample.csv`](../research/route_check_sample.csv)), tolerance 20 %.

## Stage 3. Demand with intervals

A trip-based model per draw: generation, attraction, gravity distribution, a bike-share share by distance and an
hourly profile.

**Generation.** Half of each resident's weekday trips start at home; the other half are their returns:

$$
O_i = \tfrac{\tau}{2}\,R_i
$$

with $R_i$ residents (Zensus) and $\tau$ trips per resident and day (`trip_generation.trips_per_resident_day`).

**Attraction.** By trip purpose $k$ (work, education, retail, services, leisure, transit), with OSM destinations
$N_{kj}$ ([`config/destinations.yaml`](../config/destinations.yaml)) and jobs $J_j$, each category normalised to
sum 1 and weighted by its purpose share (`attraction_weights`):

$$
A_j = \sum_k w_k \frac{N_{kj}}{\sum N_k} + w_\text{work}\frac{J_j}{\sum J}
$$

Jobs per cell are a proxy: plant jobs on the plant site (`jobs.plant_jobs`), all other jobs (official total,
`jobs.non_sv_factor`) spread over non-residential building floor area.

**Distribution** (production-constrained gravity model, pairs within `distribution.max_bike_min`):

$$
T_{ij} = O_i\,\frac{A_j\,e^{-\gamma t_{ij}}}{\sum_l A_l\,e^{-\gamma t_{il}}}
$$

**Bike-share share** by trip length $d$:

$$
s(d) = s_\text{max}\left(1-e^{-d/d_1}\right)e^{-d/d_2}
$$

In every draw $s_\text{max}$ and $d_2$ are solved so that the bike-share share of all trips equals
`bikeshare_share.target_share_of_trips` and the median trip length equals `target_median_trip_km`. Outbound trips
are $B_{ij} = s(d_{ij})\,T_{ij}$; demand from $i$ to $j$ is $B_{ij} + B_{ji}$.

**Rail in-commuters.** In-commuters arriving by train who work outside the plant ride from the stations
(`rail_commuters`): $R = \text{in-commuters}\cdot\text{rail share}\cdot\text{bike-share share}\cdot J_\text{other}/J$,
split over the stations and distributed to jobs with the same time decay and distance curve; returns as above.

**Monte Carlo.** 1,000 draws (`monte_carlo.n_draws`) by Latin hypercube sampling from triangular distributions
`(low, mode, high)`, fixed seed. Per cell the P10, P50 and P90 of daily departures and the interval width
(P90 − P10)/P50 are stored. A **scenario** P10 / P50 / P90 is the mean OD matrix of the 100 draws
(`monte_carlo.scenario_window_draws`) whose total demand is closest to that quantile of total demand. Cell
quantiles are used for maps only; optimisation uses whole scenarios.

**Hourly profile.** Hourly shares by trip purpose and direction (to and from home, work and non-work) from NCHRP
Report 716, Table C.11 (`direction_profile`); the work share of each destination sets its mix of the two purposes.

## Stage 4. Zone choice and pair coverage

**Candidates** ([`config/candidates.yaml`](../config/candidates.yaml)): existing bike parking, bus stop platforms,
pedestrian streets, on-street and ground-level car parking, and the centre of every optimisation-area cell. A
point is kept if it lies in the optimisation area, outside the plant site, within `candidates.max_walk_snap_m` of
the walk graph and within `lts.max_distance_to_lts2_m` of an LTS ≤ 2 bike edge. Points closer than
`candidates.merge_radius_m` are merged in priority order.

**Zone choice on foot** (multinomial logit with an outside option). With walk time $t_{is}$ from cell $i$ to zone
$s$, zones beyond $t_\text{max}$ (`access.max_walk_min`) ignored:

$$
V_{is} = -\lambda\,t_{is} + \mu\ln\frac{\text{cap}_s}{\text{cap}_\text{ref}},\qquad V_0 = -\lambda\,t_{50}
$$

$$
P(s\mid i) = \frac{e^{V_{is}}}{e^{V_0}+\sum_{s'\in S}e^{V_{is'}}},\qquad a_i = 1 - P(0\mid i)
$$

$t_{50}$ is the walk time at which half of the people still use a single zone. $\lambda$ and $t_{50}$ come from a
fit to the walking disutility estimated by Kabra, Belavina & Girotra (2020); $\mu = 0$ in the main run
(`access`).

**Pair coverage.** A trip needs a zone at both ends. The trips served by a set of zones $S$ are

$$
D(S) = \sum_{i,j} T_{ij}\,a_i(S)\,a_j(S)
$$

The point version, as if only the start mattered, is $D_\text{pt}(S) = \sum_i O_i\,a_i(S)$ (hypothesis H2).

**Cannibalisation** of a zone $n$ added to $S$: $1 - \big(D(S\cup\{n\}) - D(S)\big)/\text{trips via } n$.

## Stage 5. Zone capacity, balance and fleet

**Dwell.** A bike stands in a zone for $W = 24/\text{TBD} - \bar t_\text{ride}$ hours, with TBD the trips per bike
per day (`capacity.trips_per_bike_day`) and $\bar t_\text{ride}$ the mean ride time of the model.

**Occupancy** (time-varying M<sub>t</sub>/M/∞, Eick, Massey & Whitt 1993). With hourly arrivals $\lambda_s(t)$ the
number of parked bikes is Poisson with mean

$$
m_s(t) = \int_0^\infty \lambda_s(t-u)\,e^{-u/W}\,du
$$

computed over the repeating daily profile. The capacity is the smallest $c$ with
$P\big(\text{Poisson}(\max_t m_s(t)) > c\big) \le \varepsilon$ (`capacity.overflow_probability_eps`).

**Size classes.** S, M, L with 10, 20 and 40 spaces (`capacity.size_classes_spaces`). For each class

$$
m^*_k = \max\{m : P(\text{Poisson}(m) > \text{cap}_k) \le \varepsilon\}
$$

and a zone gets the smallest class whose $m^*_k$ holds its peak mean. Zone area = spaces ×
`capacity.area_m2_per_space`.

**Hourly balance without rebalancing:** $S(h) = \sum_{h'<h}(\text{arrivals} - \text{departures})$. Over a day
$S(24) = 0$; the start stock $-\min_h S(h)$ keeps a zone from running empty, and the sum over zones is the night
stock.

**Fleet:** $F = D_\text{net}/\text{TBD}$, checked against Little's law (bikes riding plus bikes parked).
**Daily rebalancing** lies between 0 and $\sum_s E[(A_s - D_s)^+]$ with independent Poisson daily arrivals and
departures (Skellam).

## Stage 6. Siting

For every number of zones $N$ in `optimisation.zone_counts` and every demand scenario:

**1. MILP start plan.** A linear surrogate of the coverage, solved with HiGHS (`highspy`):

$$
\begin{aligned}
\max\;& \textstyle\sum_{i,j} T_{ij}\,y_{ij}\\
\text{s.t.}\;& y_{ij}\le u_i,\quad y_{ij}\le \textstyle\sum_s z_{js}\\
& u_i \le \textstyle\sum_s p_{is}\sum_k x_{sk},\quad z_{js}\le p_{js}\sum_k x_{sk},\quad \sum_s z_{js}\le 1\\
& \textstyle\sum_k x_{sk}\le 1,\quad \sum_{s,k}x_{sk}\le N,\quad x_{sk}\in\{0,1\}
\end{aligned}
$$

$p_{is}$ is the logit access of cell $i$ to zone $s$ alone. Pairs holding `optimisation.od_pairs_demand_share_kept`
of the servable trips enter the MILP; every plan is scored on full demand. The MIP gap of every solve is stored;
a plan is called optimal only at gap 0 (time limit `optimisation.time_limit_s`).

**2. Logit greedy start plan:** zones added one by one by the largest gain in $D$.

**3. Local search** on the exact objective from both starts: close one zone and open a candidate that shares a
reachable cell with it, keeping the move with the largest gain in

$$
D_\text{net} = D - \text{losses}
$$

Each zone gets its size class from its peak load $L_s(h) = \sum_j r_j\,A_j(h)\,P(s\mid j)$, where $r_j$ is the
served share of trips ending in $j$ and $A_j(h)$ the occupancy that the arrivals in $j$ would produce. A zone above
L keeps size L. Riders who find a zone full are lost by the Erlang B formula $B(c_s, L_s(h))$ for every hour. The
better of the two final plans is kept; it is the best plan found, not a proven optimum.

**Cross-evaluation and regret.** Every final plan is scored under every scenario with its sizes fixed. Regret
$R(p,s) = \text{OPT}(s) - D_\text{net}(p,s)$, with OPT(s) the best $D_\text{net}$ found for that scenario and
$N$. The **recommended plan** of each $N$ has the smallest maximum regret.

**Robust core** (H5): zones of the recommended plan matched one to one (maximum bipartite matching) to a zone of
every other scenario plan in the same or an adjacent H3 cell.

**Comparisons.**
- Greedy without capacity and without local search.
- Point model (H2): the MILP with $\max\sum_i O_i u_i$ and no pair block; its plan is scored with the pair
  metric, and its zones are matched to the pair MILP plan as in the robust core.
- Safe-network rule (H6): the same search with only candidates within reach of an LTS ≤ 2 edge versus all
  candidates.

**Fleet and rebalancing on the plans.** Trips reach zones by the logit shares: a served trip $i\to j$ starts at
zone $s$ with probability $P(s\mid i)/a_i$ and ends at $t$ with $P(t\mid j)/a_j$. Stage 5 measures are then
computed per zone.

## Stage 7. Sensitivity and checks

- **One at a time:** every ranged parameter at its low and its high, the others at mode; demand, capacity, choice
  and siting rerun. Measures against the base plan at $N$ in `sensitivity.n_zones`: Jaccard index of zone sets
  with the same-or-adjacent-cell matching, change of coverage in percentage points, cost of building the base plan
  if the variant is true, and Kendall's τ between greedy orders.
- **Structural variants:** size class XL (`sensitivity.xl_spaces`), the hard capacity rule (no zone above L),
  candidates that need owner consent, merge radius (`sensitivity.merge_radius_m_variants`), LTS filter distance,
  the NCHRP non-motorised profile, and the higher bike-share level of a 2030/2050 scenario.
- **External profile:** the model's weekday hourly departures against bookings of a public bike-share system in
  Hamburg, 2014 (see [`data.md`](data.md)): Kolmogorov–Smirnov distance of the cumulative daily shares and the
  peak hours.
- **Plausibility:** trips per 1,000 residents per day against published European benchmarks; H1 over all demand
  variants.

## Related work

Each part of the method is standard; the combination is specific to this study.

| Part | Known as | Works |
| --- | --- | --- |
| Choose N sites to cover most demand | maximal covering location problem | Church & ReVelle 1974 |
| Cover origin–destination pairs, not points | flow covering models | Hodgson 1990; Kuby & Lim 2005; closest: the Flow Termini Coverage Model, Liu, Tong & Kuby 2024 (a station needed at both ends, binary coverage) |
| Covering models for bike-share stations | MCLP for bike sharing | Frade & Ribeiro 2015; Lin & Yang 2011 |
| Probabilistic choice of a zone (logit) | maximum capture with random utilities | Benati & Hansen 2002; Ljubić & Moreno 2018 |
| Scenarios, regret, minimax-regret plan | robust discrete optimisation | Kouvelis & Yu 1997; Snyder 2006 |
| Occupancy with time-varying arrivals | M<sub>t</sub>/G/∞ queue | Eick, Massey & Whitt 1993 |

Pair coverage with logit access at both ends, hourly capacity and demand scenarios are combined here. The MILP
on a linear surrogate followed by a local search on the exact logit objective gives a best plan found, not an
optimum; exact methods for logit access (Ljubić & Moreno 2018) do not combine directly with pair coverage. A
stricter treatment of uncertainty would optimise one plan over all draws (sample average approximation, Kleywegt,
Shapiro & Homem-de-Mello 2002); here the recommended plan is chosen among three scenario plans.

## Hypotheses

Seven hypotheses were written down with a rejection rule before the stage that tests them. Six were tested; one
(H3) was dropped because its comparison was not valid. Rules, results and statuses are in
[`research/hypotheses.md`](../research/hypotheses.md).

## Main assumptions

- Demand is modelled, not observed: no open trip data exist for Wolfsburg.
- Zone choices at the two ends of a trip are independent.
- Logit coefficients come from one study (Paris), not from Wolfsburg.
- Car in-commuters and visitors make no bike-share trips; jobs per cell are a floor-area proxy.
- One weekday, averaged over the year; no seasons, weather or events.
- A rider who finds a zone full is lost (no redirect), so losses are an upper estimate.
- Fleet reserve for repair and charging is not modelled.

## References

Full list with links: [`research/references.md`](../research/references.md).

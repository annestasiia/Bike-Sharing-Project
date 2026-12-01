# Bike parking zones in central Wolfsburg

Where should designated parking zones for free-floating shared bikes go in Wolfsburg, how large should each be,
and how far can the answer be trusted when demand and behaviour are uncertain?

An open, reproducible siting study. Every input is open data, every uncertain parameter has a range and a source,
and every number below is generated from the result tables.

**[Project page](https://annestasiia.github.io/Bike-Sharing-Project/)** ·
**[Interactive maps](https://annestasiia.github.io/Bike-Sharing-Project/maps/)** ·
**[Slides](https://annestasiia.github.io/Bike-Sharing-Project/slides/)** ([PDF](docs/slides/slides.pdf), [PPTX](docs/slides/slides.pptx)) ·
**[Method](docs/method.md)** · **[Data](docs/data.md)** · **[Hypotheses](research/hypotheses.md)** ·
**[Notebooks](notebooks)**

![Demand P50, interval width and the recommended plan with its robust core](reports/figures/fig00_hero.png)

## The idea

A shared-bike trip needs a parking zone at **both** ends. So the model covers origin–destination pairs of cells,
not demand points, and a trip counts as served only if a zone is within walking reach at its start and at its
end. Zone size comes from an occupancy model of parked bikes, not from a rule of thumb.

## Main results

All numbers are per weekday; P10 / P50 / P90 are demand scenarios from 1,000 Monte Carlo draws.

| Question | Answer |
| --- | --- |
| How many shared-bike trips? | {{ demand.trips_P50 }} trips per day at P50 (P10 {{ demand.trips_P10 }}, P90 {{ demand.trips_P90 }}). Modelled, not observed. |
| Where is demand? | Concentrated: the busiest 10% of cells hold {{ demand.h1_P50 }}% of P50 departures (P10 {{ demand.h1_P10 }}%, P90 {{ demand.h1_P90 }}%). |
| What do {{ viz.hero_n }} zones serve? | {{ siting.dnet_P50_N60 }} trips per day at P50, {{ siting.share_P50_N60 }}% of all trips (P10 {{ siting.share_P10_N60 }}%, P90 {{ siting.share_P90_N60 }}%). With {{ siting.n_max }} zones: {{ siting.share_P50_N146 }}% at P50. |
| Does it matter that a trip needs two ends? | Yes. A point model that ignores the destination overstates served trips by {{ h2.overstatement_min }}% to {{ h2.overstatement_max }}% and picks different places (as few as {{ h2.overlap_min }}% shared zones). |
| How stable is the plan? | {{ scen.core_zones_hero }} of the {{ viz.hero_n }} zones ({{ scen.core_share_hero }}%) are chosen under every demand scenario: the build-first list. Over all N the core is at least {{ scen.core_share_min }}% of the plan; the worst-case regret of the recommended plan is at most {{ scen.max_regret_rel_max }}%. |
| How large are the zones? | Mostly small: {{ size.S_hero }} zones of {{ size.spaces_S }} spaces and {{ size.M_hero }} of {{ size.spaces_M }} at N = {{ viz.hero_n }}; {{ size.spaces_hero }} spaces, about {{ size.area_hero }} m² ({{ size.area_hero_low }} to {{ size.area_hero_high }}). |
| How many bikes? | {{ fleet.hero_mode }} at N = {{ viz.hero_n }}, P50 (interval {{ fleet.hero_low }} to {{ fleet.hero_high }}); {{ fleet.hero_night_stock }} bikes are placed each night to cover the daily imbalance (night stock). |
| Does a safe-route rule change the places? | No. Plans with and without the LTS ≤ 2 filter share at least {{ h6.overlap_min }}% of their zones. |
| Does the peak overflow zones? | No. Net peak inflow reaches at most {{ h7.max_ratio_P50 }} of zone capacity in the busiest cells (P50); the imbalance is solved by night stock. |
| What matters most if it is wrong? | The bike-share share of all trips: building the base plan when its low or high is true costs up to {{ sens.top_cost }}% of served trips. {{ sens.params_small }} of {{ sens.params_total }} parameters cost at most 0.1%. |

Hypotheses were written down with rejection rules before the stages that test them: H1, H2 and H5 supported,
H4 supported in part, H6 and H7 rejected, H3 dropped. Details: [research/hypotheses.md](research/hypotheses.md).

## How it works

| Stage | What | Notebook |
| --- | --- | --- |
| 1 | Audit of today's bike parking and cycling network; hot spots and gaps | [01_audit](notebooks/01_audit.ipynb) |
| 2 | H3 grid (res 9), population, walk and bike graphs with level of traffic stress | [02_grid_network](notebooks/02_grid_network.ipynb) |
| 3 | Demand: trip generation, gravity distribution, bike-share share by distance, Monte Carlo | [03_demand](notebooks/03_demand.ipynb) |
| 4 | Zone choice on foot (logit) and pair coverage: the evaluation function | [04_choice_coverage](notebooks/04_choice_coverage.ipynb) |
| 5 | Zone capacity (M<sub>t</sub>/M/∞ occupancy), hourly balance, fleet | [05_capacity_fleet](notebooks/05_capacity_fleet.ipynb) |
| 6 | Siting: MILP start plans and logit local search for N zones; scenarios, regret, robust core | [06_siting](notebooks/06_siting.ipynb) |
| 7 | One-at-a-time sensitivity, structural variants, external hourly profile | [07_validation](notebooks/07_validation.ipynb) |

Formulas and assumptions: [docs/method.md](docs/method.md). Plans from the MILP record their MIP gap; final plans
come from a local search on the exact objective and are reported as the best found, not as optimal.

## Data

{{ data.datasets_used }} open datasets: Zensus 2022 population, employment statistics of the Bundesagentur für
Arbeit, layers of the Stadt Wolfsburg geoportal and OpenStreetMap. One observed bike-share dataset (Hamburg) is used
only to check the hourly profile. Sources, licences and status: [docs/data.md](docs/data.md).

## How the model can be wrong

- **Demand is modelled.** There is no open trip data for Wolfsburg. The level of demand follows the bike-share
  share of all trips, set from European benchmarks; it moves the plan more than any other input.
- **The station is an expert guess.** The share of rail in-commuters who ride a shared bike from the station sets
  the balance between station trips and trips from homes.
- **Walking access comes from Paris.** The walk time at which half of the people still use a zone and the walk
  speed are taken from one study, not from Wolfsburg. If zones far from the main flows stay empty, revisit them.
- **Zone size hardly moves the places.** Overflow probability, trips per bike per day, a larger size class and a
  hard capacity rule leave the places unchanged; they change the fleet and the space per zone.
- **The hourly profile is borrowed.** It comes from US travel tables. Against bookings in Hamburg the largest gap of
  cumulative daily shares is {{ ext.ks }}, with peaks at {{ ext.am_peak }} h and {{ ext.pm_peak }} h in both. It
  affects night stock and rebalancing, not the places.
- **What to check if a system starts.** The robust-core zones should be among the busiest, the station zone should
  carry the morning inflow, and the fleet should follow served trips divided by trips per bike per day. If not, the
  two bike-share shares and the walking parameters are the first suspects.

## Reproduce

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e ".[all]"
make test                         # tests on toy cases with known answers
```

**From the stored tables** (minutes): `make report figures maps slides site` rebuilds the key numbers, README,
figures, maps, slides and the project page from `reports/tables` and `data/processed`.

**From the sources** (hours): `make all` downloads the open data at pinned versions and runs every stage. The
siting curves take about two hours per demand scenario. The random seed and all library versions are fixed.

## Repository

```
config/         parameters with ranges and sources, study area, rules, page texts
src/bikezones/  data loaders, features, models, optimisation, visualisation
scripts/        key numbers, README, project page
notebooks/      one notebook per stage, executed
data/           catalog of every dataset; compact processed tables
reports/        figures and result tables, key_numbers.json
research/       hypotheses, references, manual check samples
docs/           method, data, project page, maps, slides
tests/          tests on toy cases
```

## Inspiration

The way of working (demand with intervals, plans per scenario, a robust core, generated numbers, a data catalog
with status labels) is inspired by [ChargeScape London](https://m-erts.github.io/chargescape-london/). The model
is built for a different problem, and no code is reused.

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Data: see [data/LICENSE-DATA.md](data/LICENSE-DATA.md). Third-party software:
[NOTICE](NOTICE). To cite this work, see [CITATION.cff](CITATION.cff).

Author: Anastasiia Mulyndina.

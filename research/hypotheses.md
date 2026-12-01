# Hypotheses

Each hypothesis was written down with its test and rejection rule before the stage that tests it. Status:
`supported`, `supported in part`, `rejected`, or `dropped` (the comparison turned out not to be valid). Where a
rule was changed after the results, the row says so. Numbers come from the tables named in each row; the method is
in [`docs/method.md`](../docs/method.md).

| # | Hypothesis | Test | Rejected if | Stage | Status |
| --- | --- | --- | --- | --- | --- |
| H1 | Demand is concentrated in a few nodes: the busiest 10% of cells in the optimisation area hold ≥ 40% of P50 demand | share of the top 10% of cells, per scenario | share < 25% at P50 | 3, 7 | supported |
| H2 | Pair coverage chooses different places than point coverage, and the point model overstates served demand | solve both; score the point plan with the pair metric; match zone sets | overlap ≥ 80% and overstatement < 10% | 4, 6 | supported |
| H3 | At the same number of zones the optimised plan serves clearly more trips than zones at today's bike parking sites | today's bike parking (OSM) as a fixed plan, location only | difference < 5 pp | 6 | dropped |
| H4 | Diminishing returns: after some N\* each extra zone adds < 1 pp of coverage | zones → coverage curve, gain per zone | curve almost linear over the whole range of N | 6 | supported in part |
| H5 | A robust core exists: ≥ half of the zones are chosen in every scenario (same or adjacent cell) | plans for P10 / P50 / P90, cross-evaluation, one-to-one matching | core < one third of the plan | 6, 7 | supported |
| H6 | Requiring a link to a safe cycle route (LTS ≤ 2) clearly changes the placement | solve with and without the candidate filter | zone sets overlap ≥ 90% | 6, 7 | rejected |
| H7 | Direction of travel forces rebalancing: in the 7–9 h or 15–18 h peak, the net inflow over the window exceeds zone capacity in at least one of the busiest 10% of cells | per cell: (arrivals − departures) over each peak window (NCHRP 716, Table C.11) divided by the M<sub>t</sub>/M/∞ capacity | ratio < 1 in every top-10% cell in all scenarios | 5 | rejected |

## Results

**H1 — supported.** Top 10% of cells hold 41.9% of P50 demand (P10 45.3%, P90 40.4%). Without rail in-commuters
the P50 share is 38.5%, so the result depends on their bike-share share, an expert guess. Over the 44
one-at-a-time demand variants of stage 7 the share ranges from 38.9% to 63.5% (base at modes 41.5%); it falls
below 40% in three variants (bike-share share of all trips high, rail share low, rail bike-share share low) and
never below 25%.
Tables: `demand_summary.json`, `h1_variants.csv`. Figure: `reports/figures/03_lorenz_demand.png`.

**H2 — supported.** The rule is met at no N in no scenario. Point plans overstate served demand by +108% to +927%
(falling with N) and share 50–100% of their zones with the pair plan (≥ 80% only at N = 5 and 146).
Table: `comparisons_summary.json`. Figure: `reports/figures/06_point_model.png`.

**H3 — dropped.** Private bike parking is placed at facilities for trips with one end there; shared-bike zones
are needed at both ends of a trip. Scoring rack sites with the shared-bike model compares places chosen for
another purpose, so the comparison is not reported.

**H4 — supported in part: returns diminish, there is no N\*.** The gain per extra zone falls 1.6–3.5 times from
its largest value to the last step (0.11 pp per zone from N = 100 to 146 in all scenarios), without a knee. The
pre-registered 1 pp rule gives N\* = 0, because a single zone adds at most 0.38 pp; it is reported as an
uninformative test. A relative rule (half of the largest gain per zone), set after the results, is used only as a
description. Table: `siting_summary.json`. Figures: `06_curve.png`, `06_gain_per_zone.png`.

**H5 — supported.** The robust core is 67–100% of the recommended plan at every N (P50, N = 20: 85%;
N = 146: 90%); the maximum regret is 0.04–5.5%. In stage 7 the places also hold one parameter at a time: the
Jaccard index of zone sets has a median of 0.97 at N = 60 (minimum 0.56, bike-share share of all trips at its low).
Tables: `scenarios_summary.json`, `regret.csv`, `sensitivity.csv`. Figures: `06_robust_core.png`, `07_tornado.png`.

**H6 — rejected.** Plans with and without the LTS filter are identical for N ≤ 100 in all scenarios; at N = 146
they overlap 97.9–98.6%, and coverage without the filter is higher by at most 0.05 pp. With the filter distance at
50 m and 200 m the plans are identical at N = 20 and 60 (Jaccard 0.99 at N = 146).
Tables: `h6_summary.json`, `sensitivity.csv`. Figure: `07_structural.png`.

**H7 — rejected.** The largest ratio is 0.51 at P50 (P10 0.51, P90 0.50), in the main station cell, 15–18 h; over
the P50 capacity cases it ranges from 0.33 to 0.67. No optimisation-area cell has a daily swing above its
capacity. The imbalance shows up as night stock, not as overflow.
Table: `capacity_summary.json` (block `h7`). Figures: `05_h7_ratios.png`, `05_station_balance.png`.

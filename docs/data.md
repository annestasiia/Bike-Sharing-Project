# Data

All inputs are open data with a downloadable file or service and an open licence. Every dataset has an entry in
[`data/catalog/`](../data/catalog) with source URL, access date, licence, attribution and status. Raw and
intermediate files are not part of the repository; `make data` downloads or copies them again, pinned by commit or
checksum. Compact derived tables are in [`data/processed/`](../data/processed) and
[`reports/tables/`](../reports/tables).

**Status** of each input: *observed* (measured or mapped), *proxy* (an observed quantity standing in for a missing
one), *synthetic* (produced by a model).

## Inputs

| Data | Publisher | Licence | Status | Used for (stage) | Catalog |
| --- | --- | --- | --- | --- | --- |
| Population, Zensus 2022, 100 m grid | Statistische Ämter des Bundes und der Länder | dl-de/by-2-0 | observed | residents per cell (2, 3) | `zensus_population_100m` |
| Employees by place of work and residence, 30.06.2025 | Statistik der Bundesagentur für Arbeit | free use with source | observed | total jobs, in-commuters (3) | `ba_employment` |
| District boundaries | Stadt Wolfsburg, Geoportal | dl-de/by-2-0 | observed | study area, districts (1, 2, 3, 6) | `city_districts`, `legacy_all_districts` |
| Cycling network, layer `radwege` | Stadt Wolfsburg, Geoportal | dl-de/by-2-0 | observed | audit, LTS (1, 2) | `legacy_cycling_official` |
| Childcare sites; public social facilities | Stadt Wolfsburg, Geoportal | dl-de/by-2-0 | observed | destinations (3) | `city_kitas`, `city_social_facilities` |
| Street and path network | OpenStreetMap contributors | ODbL-1.0 | observed | walk and bike graphs (2, 4) | `osm_network` |
| Points of interest and buildings, Niedersachsen extract | OpenStreetMap contributors, Geofabrik | ODbL-1.0 | observed | destinations, jobs proxy (3) | `osm_extract` |
| Bike parking, cycling network, bus stops and routes, transit, car parking, facilities, land use, parks, roads, footways | OpenStreetMap contributors | ODbL-1.0 | observed | audit, candidates, destinations (1–4) | `legacy_*` |
| Rental bike bookings per station and hour, Hamburg 2014 | Roussel, Rolwes & Böhm (2025), Zenodo; raw data Deutsche Bahn Connect GmbH, Call a Bike open data | CC BY 4.0 | observed | external check of the hourly profile (7) | `call_a_bike_hamburg` |

The OSM and city layers marked `legacy_*` are read as snapshots from the repository
[annestasiia/wolfsburg-activity-map](https://github.com/annestasiia/wolfsburg-activity-map) at a pinned commit
(`config/legacy.yaml`), checked by git blob hash.

## Derived data

| Data | Status | How |
| --- | --- | --- |
| Jobs per cell | proxy | plant jobs on the plant site; all other jobs spread over non-residential floor area (stage 3) |
| Bike-share trips per cell pair and hour, P10 / P50 / P90 | synthetic | demand model with 1,000 Monte Carlo draws (stage 3) |
| Zone capacity, plans, fleet | synthetic | stages 5 and 6 |

Model parameters taken from publications (trip rates, purpose shares, time decay, walking disutility, service
levels, bike-share benchmarks, hourly profiles) are listed with their sources in
[`config/params.yaml`](../config/params.yaml) and [`research/references.md`](../research/references.md).

## Maps

Basemap: [OpenFreeMap](https://openfreemap.org) Positron style, © OpenMapTiles, data © OpenStreetMap contributors.

## Attribution

- © OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)
- Stadt Wolfsburg (2026), Datenlizenz Deutschland – Namensnennung – Version 2.0 (www.govdata.de/dl-de/by-2-0)
- © Statistische Ämter des Bundes und der Länder, 2024, Datenlizenz Deutschland – Namensnennung – Version 2.0
- Statistik der Bundesagentur für Arbeit, Gemeindedaten der sozialversicherungspflichtig Beschäftigten nach Wohn-
  und Arbeitsort, Nürnberg, Stichtag 30.6.2025 (own calculations)
- Roussel, C., Rolwes, A., Böhm, K. (2025): Rental bike data with geospatial features in Hamburg, Germany. Zenodo,
  doi:10.5281/zenodo.14711388, CC BY 4.0; raw data: Deutsche Bahn Connect GmbH, Call a Bike open data

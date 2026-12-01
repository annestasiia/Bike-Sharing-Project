# Data licences

The code is under the MIT licence ([LICENSE](../LICENSE)). The data in this repository are not; they follow the
licences of their sources.

## What is in the repository

Raw and intermediate data are not included; `make data` downloads them again from their sources. The repository
holds only derived tables, figures and maps:

- `data/processed/` and `reports/tables/`: tables per H3 cell, zone or plan;
- `reports/figures/`, `docs/img/`, `docs/slides/`: figures and slides;
- `docs/maps/data/`: GeoJSON for the interactive maps.

They are derived from the sources below and are released under the same terms.

## Licences

| Source | Licence | Applies to |
| --- | --- | --- |
| OpenStreetMap contributors | [Open Database Licence (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/) | street network, bike parking, cycling infrastructure, destinations, buildings, and every table and map derived from them |
| Stadt Wolfsburg, Geoportal | [Datenlizenz Deutschland – Namensnennung – 2.0](https://www.govdata.de/dl-de/by-2-0) | district boundaries, city cycling network, childcare and social facilities |
| Statistische Ämter des Bundes und der Länder, Zensus 2022 | [Datenlizenz Deutschland – Namensnennung – 2.0](https://www.govdata.de/dl-de/by-2-0) | population per grid cell |
| Statistik der Bundesagentur für Arbeit | free use with source statement | employees by place of work and residence |
| Roussel, Rolwes & Böhm (2025), Zenodo; raw data Deutsche Bahn Connect GmbH | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | hourly profile of the external check |

Derived databases that contain OpenStreetMap data (the cell, zone and map tables) are made available under the
ODbL 1.0. Modelled values (demand, plans, capacity, fleet) are results of this study, not observations.

## Attribution

- © OpenStreetMap contributors (https://www.openstreetmap.org/copyright)
- Stadt Wolfsburg (2026), Datenlizenz Deutschland – Namensnennung – Version 2.0 (www.govdata.de/dl-de/by-2-0)
- © Statistische Ämter des Bundes und der Länder, 2024, Datenlizenz Deutschland – Namensnennung – Version 2.0
  (www.govdata.de/dl-de/by-2-0)
- Statistik der Bundesagentur für Arbeit, Gemeindedaten der sozialversicherungspflichtig Beschäftigten nach Wohn-
  und Arbeitsort, Nürnberg, Stichtag 30.6.2025 (own calculations)
- Roussel, C., Rolwes, A., Böhm, K. (2025): Rental bike data with geospatial features in Hamburg, Germany. Zenodo,
  doi:10.5281/zenodo.14711388, CC BY 4.0; raw data: Deutsche Bahn Connect GmbH, Call a Bike open data
- Basemap of the interactive maps: OpenFreeMap, © OpenMapTiles, data © OpenStreetMap contributors

Sources, access dates and versions of every dataset: [docs/data.md](../docs/data.md) and [data/catalog/](catalog).

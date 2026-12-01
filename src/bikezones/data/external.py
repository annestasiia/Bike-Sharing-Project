"""Download inputs that the legacy repository does not have (docs/data.md).

Wired in so far: open city geodata (`bikezones.data.city_open`). Zensus 2022 population grid follows
in stage 2, jobs total and trip parameters in stage 3, each as its own module in this package.
"""

from __future__ import annotations

import sys

from bikezones.data import call_a_bike, city_open, jobs, osm_extract, osm_network, zensus

PLANNED: dict[str, str] = {}


def main() -> int:
    print("Open city data (Stadt Wolfsburg, dl-de/by-2.0):")
    status = city_open.main([])
    print("OSM network snapshot (demand area):")
    status = status or osm_network.main([])
    print("OSM points of interest and buildings (Geofabrik extract, demand area):")
    status = status or osm_extract.main()
    print("Zensus 2022 population, 100 m grid:")
    status = status or zensus.main()
    print("Employees at place of work (Statistik der BA):")
    status = status or jobs.main()
    print("Call a Bike Hamburg 2014, bookings per station and hour (Zenodo, CC BY 4.0; stage 7 check):")
    status = status or call_a_bike.main()
    print("Not wired in yet:")
    for name, stage in PLANNED.items():
        print(f"  {name:24s} {stage}")
    return status


if __name__ == "__main__":
    sys.exit(main())

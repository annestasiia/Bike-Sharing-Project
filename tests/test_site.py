"""Stage 8 step 5b: project home page (viz/site.py) and links across the built site."""

import re

import pytest

from bikezones.utils import paths
from bikezones.viz import site as SITE

NUMBERS = {k: {"value": v, "unit": ""} for k, v in {
    "demand.trips_P10": 1, "demand.trips_P50": 2, "demand.trips_P90": 3, "scen.core_zones_hero": 4, "viz.hero_n": 5,
    "h2.overstatement_min": 6, "h2.overstatement_max": 7, "scen.max_regret_rel_max": 8.5, "data.datasets_used": 9,
    "cand.n": 10, "sens.params_total": 11, "h2.overlap_min": 12, "audit.gap_cells": 13, "audit.matched_cells": 14,
    "demand.h1_P50": 15.5, "siting.n_max": 16, "siting.share_P50_N146": 17.5, "siting.dnet_P50_N146": 18.5,
    "scen.core_share_min": 19, "h7.max_ratio_P50": 0.5, "fleet.hero_night_stock": 21}.items()}

CATALOG = {
    "osm_a": {"licence_verified": True, "attribution": "© OSM", "licence": "ODbL-1.0", "licence_url": "u"},
    "legacy_b": {"licence_verified": True, "attribution": "© OSM", "licence": "ODbL-1.0", "licence_url": "u"},
    "city_c": {"licence_verified": True, "attribution": "City <x>", "licence": "dl-de/by-2-0"},
    "legacy_d": {"licence_verified": False, "attribution": "derived", "licence": "inherits"},
}


def test_data_groups_merge_by_attribution_and_skip_unverified():
    g = SITE.data_groups(CATALOG)
    assert [x["attribution"] for x in g] == ["© OSM", "City <x>"]
    assert g[0]["layers"] == ["osm a", "b"] and g[1]["layers"] == ["c"]


def test_build_page_fills_everything():
    page = SITE.build_page(numbers=NUMBERS, catalog=CATALOG, nbs=[("notebooks/01_a.ipynb", "01 A")])
    assert "{{" not in page and not re.search(r"__[A-Z_]+__", page)
    assert "City &lt;x&gt;" in page                       # attribution escaped, shown
    assert "derived" not in page                           # unverified entry left out
    assert 'href="maps/supply.html"' in page and 'href="slides/slides.pdf"' in page
    assert "nbviewer.org/github/annestasiia/Bike-Sharing-Project/blob/main/notebooks/01_a.ipynb" in page


def test_built_site_links_resolve():
    index = paths.ROOT / "docs" / "index.html"
    if not index.exists():
        pytest.skip("site not built in this checkout (make site)")
    pages = [index, *sorted((paths.ROOT / "docs" / "maps").glob("*.html")), paths.ROOT / "docs" / "slides" / "index.html"]
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for ref in re.findall(r'(?:href|src)="([^"#]+)"', text):
            if re.match(r"[a-z]+:", ref):                 # absolute URL (licences, sources)
                continue
            target = (page.parent / ref.split("?")[0]).resolve()
            if ref.endswith("/"):
                target = target / "index.html"
            assert target.exists(), f"{page.name}: {ref}"


def test_operator_named_only_as_data_source():
    """Open-data naming: the only operator named on the home page is the licensor of the Hamburg
    open data, inside the "Data and licences" block."""
    index = paths.ROOT / "docs" / "index.html"
    if not index.exists():
        pytest.skip("site not built in this checkout (make site)")
    text = index.read_text(encoding="utf-8")
    data_block = text[text.index('<section id="data">'):]
    assert text.count("Call a Bike") == data_block.count("Call a Bike")

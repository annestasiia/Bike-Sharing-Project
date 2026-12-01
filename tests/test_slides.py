"""Slides (stage 8 step 4): every placeholder resolves from key_numbers.json, every figure exists, layouts fit."""

from __future__ import annotations

import json

import pytest

from bikezones.utils import paths
from bikezones.utils.params import load_yaml
from bikezones.viz import slides as sl

SPEC = load_yaml(sl.SLIDES_YAML)


def _texts(spec):
    for s in spec["slides"]:
        yield from [s["title"], s.get("lead", ""), s.get("notes", ""), *s.get("bullets", [])]


def test_fill_replaces_numbers_and_names():
    numbers = {"a.n": {"value": 2587, "unit": "trips/day"}, "a.p": {"value": "x.y", "unit": ""}}
    fmt = sl._fmt()
    assert sl.fill("{{ a.n }} trips, {{a.p|name}}", numbers, {"x.y": "readable"}, fmt) == "2,587 trips, readable"


def test_fill_rejects_unknown_key_and_name():
    fmt = sl._fmt()
    with pytest.raises(KeyError):
        sl.fill("{{ missing.key }}", {}, {}, fmt)
    with pytest.raises(KeyError):
        sl.fill("{{ a.p|name }}", {"a.p": {"value": "x.y"}}, {}, fmt)


def test_no_digits_outside_placeholders_except_rules():
    """No hand-typed results: digits only inside placeholders, hypothesis labels, the
    pre-registered thresholds, figure files and the fixed names below."""
    allowed = ("H1", "H2", "H3", "H4", "H5", "H6", "H7", "P10", "P50", "P90", "H3 cells", "M/M/inf",
               "at least 40%", "10% of cells", "0.1%", "stage 1", "Phase 1")
    for text in _texts(SPEC):
        stripped = sl.PLACEHOLDER.sub("", text)
        for token in allowed:
            stripped = stripped.replace(token, "")
        assert not any(c.isdigit() for c in stripped), text


def test_layout_boxes_inside_slide():
    for layout_fig, aspect in ((None, None), ("f.png", 2.1), ("f.png", 1.2)):
        s = sl.Slide(title="t", lead="l", bullets=["a", "b", "c"], figure=layout_fig, aspect=aspect)
        for x, y, w, h in sl.boxes(s).values():
            assert x >= 0 and y >= 0 and x + w <= sl.W + 1e-9 and y + h <= sl.H + 1e-9
        if layout_fig:
            fx, fy, fw, fh = sl.fit(aspect, sl.boxes(s)["figure"])
            assert fw / fh == pytest.approx(aspect)


def test_titles_fit_one_line():
    for s in SPEC["slides"]:
        assert len(sl._wrap(s["title"], sl.W - 2 * sl.MARGIN, sl.PT["title"])) == 1, s["title"]


@pytest.mark.skipif(not (paths.TABLES / "key_numbers.json").exists(), reason="needs make report")
def test_deck_builds_from_stored_numbers():
    numbers = json.loads((paths.TABLES / "key_numbers.json").read_text(encoding="utf-8"))
    for text in _texts(SPEC):
        for key, _ in sl.placeholders(text):
            assert key in numbers, key
    deck, slides = sl.build_deck()
    assert 10 <= len(slides) <= 12          # PDF and PPTX
    assert all("{{" not in t for s in slides for t in [s.title, s.lead, *s.bullets])
    assert all((paths.FIGURES / s.figure).exists() for s in slides if s.figure)



# ---------------------------------------------------------------- web deck (stage 8 step 5c, config/web_deck.yaml)

WEB = load_yaml(paths.CONFIG / "web_deck.yaml")


def test_web_deck_no_digits_outside_placeholders():
    """Rule 2 for the web deck: digits only in placeholders, hypothesis and scenario labels, written-out rules and
    the names of datasets."""
    from bikezones.viz import web_slides as ws
    allowed = ("H1", "H2", "H3", "H4", "H5", "H6", "H7", "P10", "P50", "P90", "H3 cells", "10% of cells",
               "0.1%", "100 m grid", "Zensus 2022", "CC BY 4.0", "M/M/∞", "m²")
    for text in ws.texts(WEB):
        stripped = sl.PLACEHOLDER.sub("", text)
        for token in allowed:
            stripped = stripped.replace(token, "")
        assert not any(c.isdigit() for c in stripped), text


def test_web_deck_refers_to_existing_maps_figures_tables():
    from bikezones.viz import web_slides as ws
    from bikezones.viz.export_maplibre import page_texts
    files = {pg["file"] for pg in page_texts()["pages"]}
    for s in WEB["slides"]:
        assert s["layout"] in ("title", "split", "stack"), s["title"]
        if "map" in s:
            assert s["map"]["page"] in files, s["title"]
            assert set(s["map"].get("query") or {}) <= ws.MAP_QUERY_KEYS, s["title"]
        if "figure" in s:
            assert (paths.FIGURES / s["figure"]["file"]).exists() or not paths.FIGURES.exists(), s["title"]
        tables = [s.get("table")] + [r.get("table") for r in s.get("rows", [])]
        for t in filter(None, tables):
            assert "name" not in t or t["name"] in ws.TABLES, s["title"]
            assert "name" in t or all(len(r) == len(t["head"]) for r in t["rows"]), s["title"]


@pytest.mark.skipif(not (paths.TABLES / "key_numbers.json").exists(), reason="needs make report")
def test_web_tables_build():
    from bikezones.viz import web_slides as ws
    for name, make in ws.TABLES.items():
        head, rows = make()
        assert rows and all(len(r) == len(head) for r in rows), name


@pytest.mark.skipif(not (paths.TABLES / "key_numbers.json").exists(), reason="needs make report")
def test_web_deck_page():
    from bikezones.viz import web_slides as ws
    page, figures = ws.build()
    assert page.count('<section class="slide') == len(WEB["slides"])
    assert page.count("<iframe") == sum(1 for s in WEB["slides"] if "map" in s)
    assert "{{" not in page and 'id="prev"' in page and 'id="next"' in page
    assert all((paths.FIGURES / f).exists() for f in figures)

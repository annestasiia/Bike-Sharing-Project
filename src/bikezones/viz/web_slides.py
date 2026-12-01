"""Web slide deck docs/slides/index.html.

A short story of the project for the screen, from its own source config/web_deck.yaml: task, approach, data,
method and results, limits. Not a copy of the PDF/PPTX figure deck (viz/slides.py).

Mechanics: a fixed 16:9 stage scaled to the window, one slide
at a time, horizontal navigation with the arrow keys, buttons, swipe and the URL hash (#1, #2 ...), a counter, full
screen with `f`. Below 768 px wide the slides are shown one under the other as a document. Each slide is a header
(claim and lead) over a grid of cells separated by hairlines: key-number cells, notes, tables, a live map or a
figure. Live maps are the map pages in `embed=1` mode (map, legend and a small control panel only); they load when
their slide is shown, and arrow keys pressed inside a map still move the deck.

No number is typed by hand: texts take {{ key }} from key_numbers.json, generated tables come from the stored tables.
"""

from __future__ import annotations

import html
import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from bikezones.utils import paths
from bikezones.utils.params import load_yaml
from bikezones.viz import style as S

DECK_YAML = paths.CONFIG / "web_deck.yaml"
OUT = paths.ROOT / "docs" / "slides"
SC = ("P10", "P50", "P90")
SENSITIVITY_ROWS = 6          # parameters shown in the sensitivity table (the tornado figure shows more)
MAP_QUERY_KEYS = {"sc", "layer", "plan", "n", "h", "core"}


def _load(name: str) -> Any:
    return json.loads((paths.TABLES / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ generated tables


def table_zones() -> tuple[list[str], list[list[str]]]:
    """Per number of zones: served trips a day of each scenario's own plan, robust core and worst-case regret of the
    recommended plan (siting_summary.json, scenarios_summary.json)."""
    siting, scen = _load("siting_summary.json"), _load("scenarios_summary.json")
    curve = {s: {r["n_zones"]: r for r in siting[s]["curve"]} for s in SC}
    rows = [[str(r["n_zones"]), *[f"{curve[s][r['n_zones']]['D_net']:,.0f}" for s in SC],
             f"{r['core_zones']} ({100 * r['core_share']:.0f}%)", f"{100 * r['max_regret_rel']:.1f}%"]
            for r in sorted(scen["per_n"], key=lambda x: x["n_zones"])]
    return ["Zones", "Trips a day, P10", "P50", "P90", "Robust core", "Worst regret"], rows


def table_sensitivity() -> tuple[list[str], list[list[str]]]:
    """The parameters that cost most if wrong (sensitivity_summary.json tornado, one at a time)."""
    from bikezones.optimize.figures import LABEL
    tor = pd.DataFrame(_load("sensitivity_summary.json")["tornado"]).head(SENSITIVITY_ROWS)
    rows = [[LABEL.get(r.path, r.path.split(".")[-1].replace("_", " ")),
             f"{100 * r.cost_rel_low:.1f}%", f"{100 * r.cost_rel_high:.1f}%", f"{r.jaccard_min:.2f}"]
            for r in tor.itertuples()]
    return ["Parameter one at a time", "Cost if low", "Cost if high", "Zones kept"], rows


def table_sizes() -> tuple[list[str], list[list[str]]]:
    """Size mix of the recommended plan at every number of zones: zones per class, spaces, area at the mode area per
    space (siting_summary.json of the recommended scenario, scenarios_summary.json)."""
    from bikezones.utils.params import load_params
    classes = list(load_params()["capacity"]["size_classes_spaces"])
    siting, scen = _load("siting_summary.json"), _load("scenarios_summary.json")
    rows = []
    for r in sorted(scen["per_n"], key=lambda x: x["n_zones"]):
        z = {c["n_zones"]: c for c in siting[r["recommended"]]["curve"]}[r["n_zones"]]
        rows.append([str(r["n_zones"]), *[str(int(z["by_size"].get(c, 0))) for c in classes], f"{z['spaces']:,}",
                     f"{z['area_m2']['mode']:,.0f}"])
    return ["Zones", *classes, "Spaces", "Area, m²"], rows


TABLES: dict[str, Callable[[], tuple[list[str], list[list[str]]]]] = {
    "zones": table_zones, "sizes": table_sizes, "sensitivity": table_sensitivity}


# ------------------------------------------------------------------ texts


def fill_all(obj: Any, numbers: Mapping[str, Any], names: Mapping[str, str]) -> Any:
    from bikezones.viz.slides import _fmt, fill
    fmt = _fmt()

    def go(v):
        if isinstance(v, str):
            return fill(v, dict(numbers), dict(names), fmt)
        if isinstance(v, list):
            return [go(x) for x in v]
        if isinstance(v, dict):
            return {k: go(x) for k, x in v.items()}
        return v
    return go(obj)


def texts(spec: Mapping[str, Any]) -> list[str]:
    """Every free text of the deck (for the rule-2 test): titles, leads, cells, table rows given in the config."""
    out: list[str] = []

    def go(v, key=""):
        if key in ("page", "file", "href", "name", "layout"):
            return
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, list):
            for x in v:
                go(x)
        elif isinstance(v, dict):
            for k, x in v.items():
                go(x, k)
    go(spec["slides"])
    return out


# ------------------------------------------------------------------ HTML

CSS = """
__FONT_FACE__
:root { --bg: #ffffff; --ink: __INK__; --muted: __MUTED__; --accent: __ACCENT__; --line: rgba(0,0,0,.14);
  --font: __FONT__; --u: min(1vw, 1.7778vh); }
@supports (height: 1dvh) { :root { --u: min(1dvw, 1.7778dvh); } }
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: var(--bg); color: var(--ink); font-family: var(--font);
  -webkit-font-smoothing: antialiased; }
body { overflow: hidden; }
h1, h2, h3, p, ul, ol, figure { margin: 0; }
ul, ol { padding: 0; list-style: none; }
a { color: inherit; text-underline-offset: .2em; }
.deck { position: fixed; inset: 0; display: grid; place-items: center; }
.stage { width: calc(var(--u) * 100); height: calc(var(--u) * 56.25); display: grid;
  grid-template-rows: calc(var(--u) * 3.4) minmax(0, 1fr); border: 1px solid var(--ink);
  font-size: calc(var(--u) * 1.12); line-height: 1.5; }
.topbar { display: flex; border-bottom: 1px solid var(--ink); font-size: calc(var(--u) * .9); }
.topbar .brand { display: flex; align-items: center; padding: 0 calc(var(--u) * 3); margin-right: auto; text-decoration: none;
  font-weight: 600; letter-spacing: .14em; text-transform: uppercase; font-size: calc(var(--u) * .8); }
.tools { display: flex; }
.tools > * { border-left: 1px solid var(--line); display: flex; align-items: center; justify-content: center; }
.tools a { padding: 0 calc(var(--u) * 1.4); text-decoration: none; color: var(--muted); }
.tools a:hover { color: var(--ink); }
.counter { padding: 0 calc(var(--u) * 1.4); color: var(--muted); font-variant-numeric: tabular-nums; }
.tools button { appearance: none; border-top: 0; border-right: 0; border-bottom: 0; background: var(--bg); color: var(--ink);
  font: inherit; line-height: 1; min-width: calc(var(--u) * 3.4); padding: 0 calc(var(--u) * 1.2); cursor: pointer; }
.tools button:disabled { color: rgba(0,0,0,.2); cursor: default; }
.tools button[aria-pressed="true"] { background: var(--ink); color: var(--bg); }
main { display: grid; grid-template-rows: minmax(0, 1fr); min-height: 0; min-width: 0; }
.slide { display: grid; grid-template-rows: auto minmax(0, 1fr); min-height: 0; }
.slide[hidden] { display: none; }
.head { padding: calc(var(--u) * 2.2) calc(var(--u) * 3) calc(var(--u) * 1.8); border-bottom: 1px solid var(--ink); }
h2 { font-size: calc(var(--u) * 2.6); line-height: 1.08; letter-spacing: -.025em; font-weight: 500; max-width: 46ch; }
.lead { margin-top: calc(var(--u) * .9); color: var(--muted); font-size: calc(var(--u) * 1.15); max-width: 90ch; }
.body, .side, .strip, .pair, .row4, .row6 { display: grid; gap: 1px; background: var(--line); min-height: 0; min-width: 0; }
.body.split { grid-template-columns: 62fr 38fr; }
.body.stack { grid-auto-rows: auto; align-content: stretch; }
.body.stack > :last-child { align-self: stretch; }
.side { grid-auto-rows: auto; align-content: stretch; }
.side > :last-child { height: 100%; }
.cell { background: var(--bg); padding: calc(var(--u) * 1.6) calc(var(--u) * 2.4); min-width: 0; min-height: 0; }
.cell.flush { padding: 0; display: grid; grid-template-rows: minmax(0, 1fr) auto; }
.strip { grid-auto-flow: column; grid-auto-columns: 1fr; }
.pair { grid-template-columns: 1fr 1fr; }
.row4 { grid-template-columns: repeat(4, 1fr); }
.row6 { grid-template-columns: repeat(6, 1fr); }
.k { font-size: calc(var(--u) * .78); font-weight: 500; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }
.v { font-size: calc(var(--u) * 2.5); line-height: 1.05; letter-spacing: -.02em; margin-top: calc(var(--u) * .6);
  font-variant-numeric: tabular-nums; }
.d { font-size: calc(var(--u) * .95); color: var(--muted); margin-top: calc(var(--u) * .5); line-height: 1.4; }
.note p { font-size: calc(var(--u) * 1.02); line-height: 1.5; }
h3 { font-size: calc(var(--u) * 1.2); font-weight: 500; letter-spacing: -.01em; margin-bottom: calc(var(--u) * .5); }
.prose p, .callout p { font-size: calc(var(--u) * 1.08); color: var(--ink); line-height: 1.5; }
.callout p, .step p { color: var(--muted); }
.step .n { font-size: calc(var(--u) * 2); font-weight: 300; line-height: 1; font-variant-numeric: tabular-nums; }
.step h3 { margin: calc(var(--u) * .9) 0 calc(var(--u) * .3); font-size: calc(var(--u) * 1.1); }
.step p { font-size: calc(var(--u) * .95); }
.list li { font-size: calc(var(--u) * 1.05); padding: calc(var(--u) * .6) 0 calc(var(--u) * .6) calc(var(--u) * 1.6);
  border-top: 1px solid var(--line); position: relative; }
.list li::before { content: "—"; position: absolute; left: 0; }
.links { display: flex; gap: calc(var(--u) * 3); align-items: center; font-size: calc(var(--u) * 1.05); }
figure.map { position: relative; }
figure.map iframe { width: 100%; height: 100%; border: 0; display: block; }
figcaption { padding: calc(var(--u) * .7) calc(var(--u) * 2.4); border-top: 1px solid var(--line); font-size: calc(var(--u) * .85);
  color: var(--muted); display: flex; justify-content: space-between; gap: calc(var(--u) * 2); }
figure.fig img { width: 100%; height: 100%; object-fit: contain; min-height: 0; padding: calc(var(--u) * 1.2); }
.tbl { overflow: hidden; }
table { width: 100%; border-collapse: collapse; font-size: calc(var(--u) * .98); font-variant-numeric: tabular-nums; }
th { text-align: left; font-weight: 500; font-size: calc(var(--u) * .74); letter-spacing: .14em; text-transform: uppercase;
  color: var(--muted); padding: 0 calc(var(--u) * 1) calc(var(--u) * .7) 0; border-bottom: 1px solid var(--ink); vertical-align: bottom; }
td { padding: calc(var(--u) * .55) calc(var(--u) * 1) calc(var(--u) * .55) 0; border-bottom: 1px solid var(--line); vertical-align: top; }
th.num, td.num { text-align: right; }
td.key { font-weight: 500; white-space: nowrap; }
.title .body { grid-template-columns: 42fr 58fr; grid-template-rows: minmax(0, 1fr) auto; }
.title .intro { display: flex; flex-direction: column; justify-content: center; gap: calc(var(--u) * 1.6);
  padding: calc(var(--u) * 3); }
.title h1 { font-size: calc(var(--u) * 3.6); line-height: 1.02; letter-spacing: -.03em; font-weight: 500; }
.title .sub { font-size: calc(var(--u) * 1.15); color: var(--muted); max-width: 52ch; }
.title .q { font-size: calc(var(--u) * 1.3); max-width: 44ch; }
.title .by { font-size: calc(var(--u) * .78); letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }
.title .strip { grid-column: 1 / -1; }
.stack .cell { padding: calc(var(--u) * 2.2) calc(var(--u) * 3); }
.stack .metric { display: flex; flex-direction: column; justify-content: flex-end; }
.stack .v { font-size: calc(var(--u) * 3.6); }
.stack .d { font-size: calc(var(--u) * 1.05); }
.stack h3 { font-size: calc(var(--u) * 1.5); margin-bottom: calc(var(--u) * .8); }
.stack .prose p { font-size: calc(var(--u) * 1.45); max-width: 46ch; }
.stack .callout p { font-size: calc(var(--u) * 1.2); }
.stack .step { display: flex; flex-direction: column; }
.stack .step .n { font-size: calc(var(--u) * 3.2); }
.stack .step h3 { font-size: calc(var(--u) * 1.35); margin-top: auto; }
.stack .step p { font-size: calc(var(--u) * 1.1); }
.stack .list li { font-size: calc(var(--u) * 1.25); }
.stack table { font-size: calc(var(--u) * 1.12); }
.stack td { padding: calc(var(--u) * .8) calc(var(--u) * 1.2) calc(var(--u) * .8) 0; }
@media (max-width: 767px) {
  html, body { height: auto; }
  body { overflow: auto; }
  :root { --u: 3.2px; }
  .deck { position: static; display: block; }
  .stage { width: auto; height: auto; border: 0; display: block; font-size: 15px; }
  .topbar { position: sticky; top: 0; background: var(--bg); z-index: 5; height: 44px; font-size: 13px; }
  .tools button, .counter { display: none; }
  .slide, .slide[hidden] { display: block; border-bottom: 1px solid var(--ink); }
  .head { display: block; padding: 24px 16px 16px; }
  h2 { font-size: 24px; } .lead { font-size: 15px; }
  .body.split, .pair, .row4, .row6, .title .body { display: grid; grid-template-columns: 1fr; }
  .strip { grid-auto-flow: row; }
  .cell { padding: 16px; }
  .k { font-size: 11px; } .v { font-size: 28px; } .d, .note p, .prose p, .callout p, .step p, .list li { font-size: 14px; }
  figure.map { height: 72vh; } figure.fig img { height: auto; }
  table { font-size: 13px; } th { font-size: 10px; } .tbl { overflow-x: auto; }
  .title h1 { font-size: 34px; } .title .sub, .title .q { font-size: 16px; }
  .links { flex-wrap: wrap; font-size: 15px; }
}
"""

JS = """
const slides = [...document.querySelectorAll(".slide")];
const counter = document.getElementById("counter"), prev = document.getElementById("prev"), next = document.getElementById("next");
const fsBtn = document.getElementById("fs");
const isDoc = () => matchMedia("(max-width: 767px)").matches;
const pad = v => String(v).padStart(2, "0");
let i = 0;
function loadMaps(scope) { scope.querySelectorAll("iframe[data-src]").forEach(f => { if (!f.src) f.src = f.dataset.src; }); }
function go(k) {
  i = Math.max(0, Math.min(slides.length - 1, k));
  if (!isDoc()) slides.forEach((s, j) => { s.hidden = j !== i; });
  loadMaps(slides[i]);
  counter.textContent = pad(i + 1) + " / " + pad(slides.length);
  prev.disabled = i === 0; next.disabled = i === slides.length - 1;
  history.replaceState(null, "", "#" + (i + 1));
}
function fullscreen() { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen?.(); }
function key(k) {
  if (k === "ArrowRight" || k === "PageDown" || k === " ") go(i + 1);
  else if (k === "ArrowLeft" || k === "PageUp") go(i - 1);
  else if (k === "Home") go(0);
  else if (k === "End") go(slides.length - 1);
  else if (k === "f" || k === "F") fullscreen();
  else return false;
  return true;
}
prev.addEventListener("click", () => go(i - 1));
next.addEventListener("click", () => go(i + 1));
fsBtn.addEventListener("click", fullscreen);
document.addEventListener("fullscreenchange", () => fsBtn.setAttribute("aria-pressed", String(!!document.fullscreenElement)));
addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey || isDoc()) return;
  if ((e.key === " " || e.key === "Enter") && e.target.closest && e.target.closest("a, button")) return;
  if (key(e.key)) e.preventDefault();
});
addEventListener("message", e => { if (e.origin === location.origin && e.data && e.data.deck_key && !isDoc()) key(e.data.deck_key); });
addEventListener("hashchange", () => { const k = parseInt(location.hash.slice(1), 10); if (!isNaN(k) && k - 1 !== i) go(k - 1); });
let x0 = null;
addEventListener("touchstart", e => { x0 = e.touches[0].clientX; }, { passive: true });
addEventListener("touchend", e => { if (x0 === null || isDoc()) return; const dx = e.changedTouches[0].clientX - x0;
  if (Math.abs(dx) > 60 && !e.target.closest("iframe")) go(i + (dx < 0 ? 1 : -1)); x0 = null; }, { passive: true });
addEventListener("resize", () => { if (isDoc()) { slides.forEach(s => { s.hidden = false; }); slides.forEach(loadMaps); } else go(i); });
if (isDoc()) slides.forEach(loadMaps);
go((parseInt(location.hash.slice(1), 10) || 1) - 1);
"""

E = html.escape


def _metric(m: Mapping[str, str]) -> str:
    return (f'<div class="cell metric"><p class="k">{E(m["k"])}</p><p class="v">{E(m["v"])}</p>'
            + (f'<p class="d">{E(m["d"])}</p>' if m.get("d") else "") + "</div>")


def _table(head: list[str], rows: list[list[str]], key_first: bool = False) -> str:
    num = [bool(rows) and all(any(c.isdigit() for c in r[j]) and len(r[j]) < 14 for r in rows) for j in range(len(head))]
    th = "".join(f'<th class="num">{E(h)}</th>' if num[j] else f"<th>{E(h)}</th>" for j, h in enumerate(head))
    trs = "".join("<tr>" + "".join(
        f'<td class="{"key" if key_first and j == 0 else "num" if num[j] else ""}">{E(c)}</td>' for j, c in enumerate(r))
        + "</tr>" for r in rows)
    return f'<div class="cell tbl"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def _table_block(t: Mapping[str, Any]) -> str:
    if "name" in t:
        head, rows = TABLES[t["name"]]()
        return _table(head, rows)
    return _table(t["head"], t["rows"], key_first=True)


def _side_cell(c: Mapping[str, Any]) -> str:
    if "metric" in c:
        return _metric(c["metric"])
    if "note" in c:
        return f'<div class="cell note"><p>{E(c["note"])}</p></div>'
    raise KeyError(f"web_deck.yaml: unknown side cell {sorted(c)}")


def _visual(s: Mapping[str, Any]) -> str:
    if "map" in s:
        m = s["map"]
        query = "&".join(f"{k}={v}" for k, v in (m.get("query") or {}).items())
        src = f"../maps/{m['page']}?embed=1" + (f"&{query}" if query else "")
        full = f"../maps/{m['page']}" + (f"?{query}" if query else "")
        return (f'<figure class="cell flush map"><iframe data-src="{E(src)}" title="{E(s["title"])}"></iframe>'
                f'<figcaption><span>{E(m.get("caption", ""))}</span><a href="{E(full)}">Open the full map</a></figcaption>'
                "</figure>")
    if "figure" in s:
        f = s["figure"]
        return (f'<figure class="cell flush fig"><img src="img/{E(f["file"])}" alt="{E(s["title"])}">'
                + (f'<figcaption><span>{E(f["caption"])}</span></figcaption>' if f.get("caption") else "") + "</figure>")
    if "table" in s:
        return _table_block(s["table"])
    raise KeyError(f"web_deck.yaml: split slide '{s['title']}' has no map, figure or table")


def _row(r: Mapping[str, Any]) -> str:
    (kind, val), = r.items()
    if kind == "metrics":
        return '<div class="strip">' + "".join(_metric(m) for m in val) + "</div>"
    if kind == "prose":
        return '<div class="pair">' + "".join(f'<div class="cell prose"><h3>{E(p["h"])}</h3><p>{E(p["text"])}</p></div>'
                                              for p in val) + "</div>"
    if kind == "callouts":
        return '<div class="row4">' + "".join(f'<div class="cell callout"><h3>{E(c["h"])}</h3><p>{E(c["text"])}</p></div>'
                                              for c in val) + "</div>"
    if kind == "steps":
        return '<div class="row6">' + "".join(
            f'<div class="cell step"><p class="n">{j:02d}</p><h3>{E(c["h"])}</h3><p>{E(c["text"])}</p></div>'
            for j, c in enumerate(val, 1)) + "</div>"
    if kind == "table":
        return _table_block(val)
    if kind == "lists":
        return '<div class="pair">' + "".join(
            f'<div class="cell list"><h3>{E(lst["h"])}</h3><ul>' + "".join(f"<li>{E(x)}</li>" for x in lst["items"])
            + "</ul></div>" for lst in val) + "</div>"
    if kind == "links":
        return ('<div class="cell links">' + "".join(f'<a href="{E(x["href"])}">{E(x["text"])} →</a>' for x in val)
                + "</div>")
    raise KeyError(f"web_deck.yaml: unknown row '{kind}'")


def render_slide(s: Mapping[str, Any], i: int, n: int) -> str:
    label = E(s["title"])
    if s["layout"] == "title":
        f = s["figure"]
        return (f'<section class="slide title" aria-label="{label}" hidden><div></div><div class="body">'
                f'<div class="cell intro"><p class="by">{E(s.get("by", ""))}</p><h1>{label}</h1>'
                f'<p class="sub">{E(s["sub"])}</p><p class="q">{E(s["question"])}</p></div>'
                f'<figure class="cell flush fig"><img src="img/{E(f["file"])}" alt="{label}">'
                f'<figcaption><span>{E(f.get("caption", ""))}</span></figcaption></figure>'
                '<div class="strip">' + "".join(_metric(m) for m in s["metrics"]) + "</div></div></section>")
    head = (f'<header class="head"><div><h2>{label}</h2>' + (f'<p class="lead">{E(s["lead"])}</p>' if s.get("lead") else "")
            + "</div></header>")
    if s["layout"] == "split":
        body = (f'<div class="body split">{_visual(s)}<div class="side">'
                + "".join(_side_cell(c) for c in s["side"]) + "</div></div>")
    elif s["layout"] == "stack":
        body = '<div class="body stack">' + "".join(_row(r) for r in s["rows"]) + "</div>"
    else:
        raise KeyError(f"web_deck.yaml: unknown layout '{s['layout']}'")
    return f'<section class="slide" aria-label="{label}" hidden>{head}{body}</section>'


def build(spec: Mapping[str, Any] | None = None, numbers: Mapping[str, Any] | None = None) -> tuple[str, list[str]]:
    """The page and the figure files it needs."""
    from bikezones.viz.export_maplibre import JOST
    from bikezones.viz.map_pages import FONT_STACK
    spec = spec or load_yaml(DECK_YAML)
    if numbers is None:
        numbers = json.loads((paths.TABLES / "key_numbers.json").read_text(encoding="utf-8"))
    names = load_yaml(paths.CONFIG / "slides.yaml").get("names", {})
    deck = fill_all(spec["deck"], numbers, names)
    slides = fill_all(spec["slides"], numbers, names)
    for s in slides:
        if "map" in s and not set(s["map"].get("query") or {}) <= MAP_QUERY_KEYS:
            raise KeyError(f"web_deck.yaml: unknown map parameter in '{s['title']}'")
    figures = sorted({s["figure"]["file"] for s in slides if "figure" in s})
    n = len(slides)
    body = "\n".join(render_slide(s, i, n) for i, s in enumerate(slides, 1))
    css = CSS
    for k, v in {"__FONT_FACE__": f'@font-face {{ font-family: "Jost"; font-style: normal; font-weight: 100 900; '
                                  f'font-display: swap; src: url("../maps/vendor/{JOST}/jost-latin-wght-normal.woff2") '
                                  f'format("woff2"); }}',
                 "__INK__": S.INK, "__MUTED__": S.MUTED, "__ACCENT__": S.ACCENT, "__FONT__": FONT_STACK}.items():
        css = css.replace(k, v)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Slides | {E(deck["title"])}</title>
<meta name="description" content="{E(deck["title"])}: the project in short, as slides with live maps.">
<style>{css}</style>
</head>
<body>
<div class="deck"><div class="stage">
<header class="topbar"><a class="brand" href="../index.html">{E(deck["brand"])}</a>
<div class="tools"><a href="../maps/">Maps</a><a href="slides.pdf">PDF</a><span class="counter" id="counter"></span>
<button type="button" id="prev" aria-label="Previous slide">←</button><button type="button" id="next" aria-label="Next slide">→</button>
<button type="button" id="fs" aria-pressed="false" aria-label="Full screen">Full screen</button></div></header>
<main>
{body}
</main>
</div></div>
<script>{JS}</script>
</body>
</html>
"""
    return page, figures


def write_all(out_dir: Path = OUT) -> list[str]:
    page, figures = build()
    (out_dir / "img").mkdir(parents=True, exist_ok=True)
    for f in figures:
        shutil.copyfile(paths.FIGURES / f, out_dir / "img" / f)
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    return [str(out_dir / "index.html")]

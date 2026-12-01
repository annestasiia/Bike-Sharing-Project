"""HTML and JavaScript of the interactive map pages. Filled by `export_maplibre.write_pages`; no data and no numbers here.

Layout (minimal Swiss grid, Bauhaus type): a sidebar on the left, 30 % of the width, holds the
status and page number, the question as title, the controls stacked, and two short texts ("On the map", "What it
shows"); the map fills the rest under a toolbar with the brand, a tab for every map and a link to the slides. The
legend and the credit sit on the map. Below 680 px the map comes first and the sidebar follows. URL parameters set
the start state (sc, layer, plan, n, h, core) and `embed=1` keeps only the map, its legend keys and a small floating
panel of controls (the slide around it carries the text), and passes arrow keys to the deck; so a
slide can show the page in an iframe.
"""

from __future__ import annotations

STATUS_LABEL = {"observed": "Observed", "model": "Model on observed inputs", "optimisation": "Optimisation"}

FONT_STACK = '"Jost", "Futura", "Helvetica Neue", Helvetica, Arial, sans-serif'

# Jost (SIL OFL 1.1), vendored next to MapLibre; geometric sans in the Bauhaus line
FONT_FACE = """@font-face { font-family: "Jost"; font-style: normal; font-weight: 100 900; font-display: swap;
  src: url("__FONT_URL__") format("woff2"); }"""

CSS = """
__FONT_FACE__
:root { --bg: #ffffff; --ink: __INK__; --muted: __MUTED__; --accent: __ACCENT__; --line: rgba(0,0,0,.14);
  --font: __FONT__; --air: clamp(14px, 3.2vh, 36px); }
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--font); font-size: 14px;
  font-weight: 400; line-height: 1.5; -webkit-font-smoothing: antialiased; }
a { color: inherit; }
.brandrow { display: flex; align-items: baseline; gap: 20px; font-size: 13px; letter-spacing: .02em; }
.brandrow .brand { font-weight: 600; text-decoration: none; margin-right: auto; text-transform: uppercase;
  letter-spacing: .14em; font-size: 12px; }
.brandrow nav a { text-decoration: none; color: var(--muted); margin-left: 18px; }
.brandrow nav a:hover, .brandrow nav a[aria-current] { color: var(--ink); }
.eyebrow { font-size: 11px; font-weight: 500; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }
.eyebrow.optimisation { color: var(--accent); }
.credit { font-size: 10.5px; color: var(--muted); line-height: 1.5; letter-spacing: .01em; }
.credit a { color: var(--muted); }
"""

MAP_CSS = """
body { display: grid; grid-template-columns: minmax(300px, 30%) 1fr; height: 100vh; height: 100dvh; overflow: hidden; }
aside.side { display: flex; flex-direction: column; gap: var(--air); padding: var(--air) clamp(24px, 3vw, 48px);
  overflow-y: auto; border-right: 1px solid var(--ink); }
.head { border-top: 2px solid var(--ink); padding-top: 14px; }
.head .eyebrow { display: flex; justify-content: space-between; }
.head h1 { font-size: clamp(24px, 3.8vh, 36px); font-weight: 500; line-height: 1.04; letter-spacing: -.02em;
  margin: clamp(8px, 1.6vh, 16px) 0 0; }
.controls { display: flex; flex-direction: column; gap: clamp(12px, 2.2vh, 22px); }
.controls:empty { display: none; }
.ctl-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px;
  font-size: 10.5px; font-weight: 500; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }
.ctl-head b { font-size: 14px; font-weight: 500; letter-spacing: 0; text-transform: none; color: var(--ink);
  font-variant-numeric: tabular-nums; }
.seg { display: flex; gap: 6px; }
.seg button { flex: 1; font: inherit; font-size: 13px; font-weight: 400; letter-spacing: .02em; border: 1px solid var(--line);
  border-radius: 0; background: transparent; color: var(--muted); padding: 5px 6px; min-height: 32px; cursor: pointer;
  white-space: nowrap; }
.seg button:hover { color: var(--ink); }
.seg button[aria-pressed="true"] { border-color: var(--ink); color: var(--ink); }
.seg button:disabled { color: rgba(0,0,0,.22); border-color: rgba(0,0,0,.07); cursor: default; }
.slider { display: flex; align-items: center; gap: 12px; }
input[type=range] { -webkit-appearance: none; appearance: none; flex: 1; width: 100%; height: 22px; margin: 0;
  background: transparent; cursor: pointer; }
input[type=range]::-webkit-slider-runnable-track { height: 1px; background: var(--ink); }
input[type=range]::-moz-range-track { height: 1px; background: var(--ink); }
input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 14px; height: 14px; margin-top: -7px;
  border-radius: 50%; border: 1px solid var(--ink); background: var(--bg); }
input[type=range]::-moz-range-thumb { width: 14px; height: 14px; border-radius: 50%; border: 1px solid var(--ink);
  background: var(--bg); }
.play { font: inherit; font-size: 10px; width: 30px; height: 30px; border-radius: 50%; border: 1px solid var(--ink);
  background: transparent; color: var(--ink); cursor: pointer; flex: none; }
.switch { display: flex; align-items: center; justify-content: space-between; gap: 12px; font-size: 14px; cursor: pointer; }
.switch input { appearance: none; -webkit-appearance: none; width: 36px; height: 20px; border-radius: 10px; margin: 0;
  border: 1px solid var(--line); background: transparent; position: relative; cursor: pointer; flex: none; }
.switch input::after { content: ""; position: absolute; top: 3px; left: 3px; width: 12px; height: 12px; border-radius: 50%;
  border: 1px solid var(--muted); box-sizing: border-box; transition: transform .15s; }
.switch input:checked { border-color: var(--ink); }
.switch input:checked::after { transform: translateX(16px); border-color: var(--ink); }
.switch input:disabled { opacity: .35; cursor: default; }
.guide { border-left: 2px solid var(--ink); padding: 2px 0 2px 14px; }
.guide .label { font-size: 10.5px; font-weight: 500; letter-spacing: .16em; text-transform: uppercase; color: var(--muted);
  margin-bottom: 4px; }
.guide p { margin: 0; font-size: 15px; line-height: 1.5; max-width: 46ch; }
.guide p b { font-weight: 600; font-variant-numeric: tabular-nums; }
.text { display: flex; flex-direction: column; gap: clamp(10px, 2vh, 20px); border-top: 1px solid var(--line);
  padding-top: clamp(12px, 2vh, 20px); }
.text .label { font-size: 10.5px; font-weight: 500; letter-spacing: .16em; text-transform: uppercase; color: var(--muted);
  margin-bottom: 4px; }
.text p { margin: 0; font-size: 15px; line-height: 1.5; max-width: 46ch; }
.back { margin-top: auto; align-self: flex-start; display: inline-flex; align-items: center; gap: 10px;
  font-size: 13px; letter-spacing: .02em; text-decoration: none; color: var(--ink); border: 1px solid var(--ink);
  padding: 7px 14px; }
.back:hover { background: var(--ink); color: var(--bg); }
#wrap { position: relative; min-height: 0; }
.mapbar { position: absolute; top: 0; left: 0; right: 0; height: 48px; z-index: 4; display: flex; align-items: center;
  gap: 24px; padding: 0 20px; background: var(--bg); border-bottom: 1px solid var(--ink); }
.mapbar a { text-decoration: none; }
.mapbar .brand { font-size: 11.5px; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; white-space: nowrap; }
.mapbar .tabs { display: flex; gap: 6px; margin: 0 auto; overflow-x: auto; scrollbar-width: none; }
.mapbar .tabs a { display: flex; align-items: baseline; gap: 6px; font-size: 13px; color: var(--muted); white-space: nowrap;
  padding: 5px 10px; border: 1px solid transparent; }
.mapbar .tabs a span { font-size: 10.5px; letter-spacing: .08em; font-variant-numeric: tabular-nums; }
.mapbar .tabs a:hover { color: var(--ink); }
.mapbar .tabs a[aria-current] { color: var(--ink); border-color: var(--ink); }
.mapbar .out { font-size: 13px; color: var(--muted); white-space: nowrap; }
.mapbar .out:hover { color: var(--ink); }
#map { position: absolute; top: 48px; left: 0; right: 0; bottom: 0; background: var(--bg); }
#legend { position: absolute; left: 20px; bottom: 36px; z-index: 2; background: var(--bg); border: 1px solid var(--ink);
  padding: 14px 16px 12px; font-size: 12.5px; width: 290px; max-width: calc(100% - 40px); }
#legend .title { font-size: 10.5px; font-weight: 500; letter-spacing: .16em; text-transform: uppercase; color: var(--muted);
  margin-bottom: 10px; }
#legend .bar { height: 6px; }
#legend .ticks { display: flex; justify-content: space-between; color: var(--muted); font-size: 11px; margin: 4px 0 8px;
  font-variant-numeric: tabular-nums; }
#legend .row { display: flex; gap: 10px; align-items: center; margin: 4px 0; }
#legend .sw { width: 11px; height: 11px; flex: none; }
#legend .dot { width: 10px; height: 10px; border-radius: 50%; flex: none; }
#legend .line { width: 18px; height: 1px; flex: none; }
#legend .read { margin: 0 0 12px; line-height: 1.5; }
#legend #keys { border-top: 1px solid var(--line); padding-top: 10px; }
#legend .hint { color: var(--muted); margin-top: 8px; font-size: 11.5px; }
#credit { position: absolute; left: 20px; bottom: 8px; z-index: 2; max-width: calc(100% - 430px); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; background: rgba(255,255,255,.85); padding: 1px 4px; }
#fallback { position: absolute; top: 64px; left: 50%; transform: translateX(-50%); z-index: 3; background: var(--bg);
  border: 1px solid var(--ink); padding: 5px 12px; color: var(--muted); font-size: 12px; }
.maplibregl-popup-content { font-family: var(--font); font-size: 12.5px; line-height: 1.5; border-radius: 0;
  padding: 12px 14px; border: 1px solid var(--ink); box-shadow: none; }
.maplibregl-popup-tip { display: none; }
.maplibregl-ctrl-group { border-radius: 0 !important; box-shadow: none !important; border: 1px solid var(--ink); }
.maplibregl-ctrl-group button + button { border-top: 1px solid var(--line) !important; }
body.embed .head, body.embed .back, body.embed .text, body.embed .guide, body.embed .mapbar, body.embed #credit,
body.embed #legend > .title, body.embed #legend .read { display: none; }
body.embed { display: block; height: 100vh; overflow: hidden; }
body.embed #wrap { position: fixed; inset: 0; height: auto; }
body.embed #map { top: 0; }
body.embed aside.side { position: absolute; top: 10px; left: 10px; z-index: 6; width: auto; max-width: min(320px, 60%);
  height: auto; padding: 10px 12px; gap: 10px; border: 1px solid var(--ink); background: var(--bg); overflow: visible; }
body.embed .controls { gap: 8px; }
body.embed .ctl-head { margin-bottom: 4px; font-size: 9.5px; }
body.embed .seg button { min-height: 26px; font-size: 12px; padding: 3px 6px; }
body.embed .switch { font-size: 12.5px; }
body.embed #legend { left: 10px; bottom: 26px; width: 250px; padding: 10px 12px 8px; font-size: 11.5px; }
body.embed #legend #keys { border-top: 0; padding-top: 0; }
body.embed .controls:empty, body.embed aside.side:has(.controls:empty) { display: none; }
@media (max-width: 680px) {
  body { display: flex; flex-direction: column-reverse; height: auto; overflow: auto; }
  aside.side { border-right: 0; border-top: 1px solid var(--ink); padding: 20px 16px; gap: 20px; }
  #wrap { height: 78vh; flex: none; }
  .mapbar { padding: 0 12px; gap: 12px; }
  .mapbar .brand, .mapbar .out { display: none; }
  .mapbar .tabs { margin: 0; }
  #legend { left: 10px; bottom: 30px; padding: 10px 12px; width: 240px; }
  #credit { left: 10px; max-width: calc(100% - 20px); }
}
"""

INDEX_CSS = """
.page { max-width: 1120px; margin: 0 auto; padding: 36px 32px 56px; }
.hero { padding: clamp(56px, 12vh, 120px) 0 clamp(40px, 8vh, 80px); display: grid;
  grid-template-columns: 1fr 1fr; gap: 32px; align-items: end; border-bottom: 2px solid var(--ink); }
.hero h1 { font-size: clamp(44px, 7vw, 84px); font-weight: 500; line-height: .95; letter-spacing: -.035em; margin: 14px 0 0; }
.hero p { font-size: 15px; color: var(--muted); margin: 0; max-width: 46ch; }
ol.maps { list-style: none; margin: 0; padding: 0; }
ol.maps li a { display: grid; grid-template-columns: 96px 1fr 240px; gap: 24px; align-items: baseline;
  padding: 30px 0; border-bottom: 1px solid var(--line); text-decoration: none; }
ol.maps .n { font-size: 32px; font-weight: 300; line-height: 1; font-variant-numeric: tabular-nums; }
ol.maps h2 { font-size: 22px; font-weight: 500; letter-spacing: -.01em; margin: 0 0 6px; }
ol.maps p { margin: 0; color: var(--muted); }
ol.maps .eyebrow { text-align: right; }
ol.maps li a:hover h2 { text-decoration: underline; text-underline-offset: 4px; text-decoration-thickness: 1px; }
.page > .credit { margin-top: 36px; }
@media (max-width: 680px) {
  .page { padding: 20px 16px 32px; }
  .hero { grid-template-columns: 1fr; padding: 48px 0 32px; }
  ol.maps li a { grid-template-columns: 48px 1fr; padding: 22px 0; }
  ol.maps .n { font-size: 22px; }
  ol.maps .eyebrow { grid-column: 2; text-align: left; }
}
"""

BRANDROW = """<div class="brandrow"><a class="brand" href="../index.html">__BRAND__</a>
<nav><a href="../slides/">Slides</a><a href="index.html"__MAPS_CURRENT__>Maps</a></nav></div>"""

SHELL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ | __BRAND__</title>
<meta name="description" content="__SHOWS__">
<link rel="stylesheet" href="vendor/__MAPLIBRE__/maplibre-gl.css">
<script src="vendor/__MAPLIBRE__/maplibre-gl.js"></script>
<style>__CSS__</style>
</head>
<body>
<script>if (new URLSearchParams(location.search).get("embed")) document.body.classList.add("embed");</script>
<aside class="side">
<div class="head">
<div class="eyebrow __STATUS__"><span>__STATUS_LABEL__</span><span>__NUM__</span></div>
<h1>__TITLE__</h1>
</div>
<div class="controls">__CONTROLS__</div>
<div class="guide"><div class="label">Selected</div><p id="guide"></p></div>
<div class="text">
<div><div class="label">What it shows</div><p>__FINDING__</p></div>
</div>
<a class="back" href="index.html"><span aria-hidden="true">&larr;</span> Back to maps</a>
</aside>
<main id="wrap">
<nav class="mapbar" aria-label="Maps"><a class="brand" href="../index.html">__BRAND__</a>
<div class="tabs">__TABS__</div><a class="out" href="../slides/">Slides</a></nav>
<div id="map"></div><div id="legend"><div class="title">On the map</div><p class="read">__ON_MAP__</p><div id="keys"></div></div>
<div id="fallback" hidden>Basemap unavailable. Data are drawn on a plain background.</div>
<div class="credit" id="credit">__CREDIT__ · <a href="index.html">All maps</a></div>
</main>
<script>
__COMMON_JS__
__PAGE_JS__
</script>
</body>
</html>
"""

INDEX = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Maps | __BRAND__</title>
<meta name="description" content="__LEAD__">
<style>__CSS__</style>
</head>
<body>
<div class="page">
__NAV__
<header class="hero">
<div><div class="eyebrow">__COUNT__ maps</div><h1>__TITLE__</h1></div>
<p>__LEAD__</p>
</header>
<ol class="maps">
__CARDS__
</ol>
<div class="credit">__CREDIT__</div>
</div>
</body>
</html>
"""

TAB = """<a href="__FILE__"__CURRENT__><span>__I__</span>__SHORT__</a>"""

CARD = """<li><a href="__FILE__"><span class="n">__I__</span><div><h2>__TITLE__</h2><p>__SHOWS__</p></div>
<span class="eyebrow __STATUS__">__STATUS_LABEL__</span></a></li>"""

COMMON_JS = """
const META = __META__;
const SEQ = __SEQ__, DIV = __DIV__;
const C = { bg: "#ffffff", ink: "__INK__", muted: "__MUTED__", accent: "__ACCENT__", gap: __GAP__ };
const Q = new URLSearchParams(location.search);
const $ = id => document.getElementById(id);
const BLANK = { version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": C.bg } }] };
const map = new maplibregl.Map({ container: "map", style: "__STYLE_URL__", bounds: META.bounds,
  fitBoundsOptions: { padding: 24 }, attributionControl: { compact: true } });  // style attribution: __TILES__
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
if (Q.get("embed")) {           // inside the slide deck: arrow keys move the deck, not the map
  map.keyboard.disable();
  addEventListener("keydown", e => {
    if (["ArrowLeft", "ArrowRight", "PageUp", "PageDown", "Home", "End", "f", "F"].includes(e.key) &&
        !(e.target.matches && e.target.matches("input[type=range]")))
      parent.postMessage({ deck_key: e.key }, location.origin);
  });
}
let styleLoaded = false, fellBack = false, handlersOn = false;
function fallBack() {
  if (styleLoaded || fellBack) return;
  fellBack = true; $("fallback").hidden = false; map.setStyle(BLANK);
}
map.on("error", () => { if (!styleLoaded) fallBack(); });
setTimeout(fallBack, 10000);
function onReady(init, handlers) {
  map.on("style.load", () => {
    styleLoaded = true;
    init();
    if (!handlersOn) { handlersOn = true; handlers(); }
    update();
  });
}
function seg(id, fallback) {
  const el = $(id), buttons = [...el.querySelectorAll("button")];
  const set = v => { buttons.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v === v))); el.dataset.v = v; };
  const start = Q.get(id);
  set(buttons.some(b => b.dataset.v === start) ? start : fallback);
  el.addEventListener("click", e => {
    const b = e.target.closest("button");
    if (!b || b.disabled) return;
    set(b.dataset.v); if (styleLoaded) update();
  });
  return () => el.dataset.v;
}
function stops(arr, lo, hi) { const out = []; arr.forEach((c, i) => out.push(lo + (hi - lo) * i / (arr.length - 1), c)); return out; }
function num(v) { return v === 0 ? "0" : Math.abs(v) >= 100 ? Math.round(v).toLocaleString("en") : Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(1); }
function bar(title, cols, lo, mid, hi, loLabel, hiLabel) {
  return `<div class="title">${title}</div><div class="bar" style="background:linear-gradient(90deg,${cols.join(",")})"></div>` +
    `<div class="ticks"><span>${loLabel || num(lo)}</span><span>${mid === null ? "" : num(mid)}</span>` +
    `<span>${hiLabel || num(hi) + "+"}</span></div>`;
}
function row(kind, style, label) { return `<div class="row"><span class="${kind}" style="${style}"></span>${label}</div>`; }
const G = META.guide;
function say(html) { $("guide").innerHTML = html; }
function f0(v) { return Number(v).toLocaleString("en", { maximumFractionDigits: 1 }); }
function hint(text) { return `<div class="hint">${text}</div>`; }
function hover(layer) {
  map.on("mouseenter", layer, () => map.getCanvas().style.cursor = "pointer");
  map.on("mouseleave", layer, () => map.getCanvas().style.cursor = "");
}
function popup(layer, html) {
  map.on("click", layer, e => new maplibregl.Popup().setLngLat(e.lngLat).setHTML(html(e.features[0].properties)).addTo(map));
  hover(layer);
}
function addOutline() {
  map.addSource("city", { type: "geojson", data: "data/city.geojson" });
  map.addSource("outline", { type: "geojson", data: "data/outline.geojson" });
  map.addLayer({ id: "city", type: "line", source: "city", paint: { "line-color": C.ink, "line-width": 1.8, "line-opacity": 0.8 } });
  map.addLayer({ id: "outline", type: "line", source: "outline", paint: { "line-color": C.muted, "line-width": 1.2 } });
}
function frame() {
  return row("line", `background:${C.ink};height:2px`, "city boundary") +
    row("line", `background:${C.muted}`, "optimisation area");
}
"""

# ------------------------------------------------------------------ pages: controls (HTML) and script (JS)


def ctl(label: str, body: str, value_id: str | None = None) -> str:
    value = f"<b id=\"{value_id}\"></b>" if value_id else ""
    return f'<div class="ctl"><div class="ctl-head"><span>{label}</span>{value}</div>{body}</div>'


def seg(id_: str, label: str, options: list[tuple[str, str]]) -> str:
    buttons = "".join(f'<button type="button" data-v="{v}">{t}</button>' for v, t in options)
    return ctl(label, f'<div class="seg" id="{id_}" role="group" aria-label="{label}">{buttons}</div>')


def switch(id_: str, label: str) -> str:
    return f'<label class="switch"><span>{label}</span><input id="{id_}" type="checkbox" role="switch"></label>'


SCENARIOS = [("P10", "P10"), ("P50", "P50"), ("P90", "P90")]

PAGES: dict[str, dict[str, str]] = {}

PAGES["supply"] = {
    "controls": seg("layer", "Layer", [("gap", "Gaps"), ("parking", "Parking"), ("cycling", "Cycling")]),
    "js": """
const layer = seg("layer", "gap");
const GAP_LABEL = { gap: "many destinations, no parking cluster", matched: "destinations and parking",
  supply_only: "parking without a destination cluster", neither: "no cluster" };
onReady(() => {
  map.addSource("supply", { type: "geojson", data: "data/supply.geojson" });
  map.addLayer({ id: "supply", type: "fill", source: "supply", paint: { "fill-outline-color": "rgba(0,0,0,0)" } });
  addOutline();
}, () => popup("supply", p =>
  `<b>${p.district || "cell"}</b><br>bike parking: ${p.bn} sites, ${p.bp} spaces recorded<br>` +
  `points of interest: ${p.poi}; public transport stops: ${p.stops}<br>` +
  `cycling infrastructure: ${Math.round(p.cf)} m<br>class: ${GAP_LABEL[p.gc]}`));
function update() {
  const l = layer();
  let colour, opacity, legend;
  if (l === "gap") {
    colour = ["match", ["get", "gc"], "gap", C.gap.gap, "matched", C.gap.matched, "supply_only", C.gap.supply_only, C.bg];
    opacity = ["match", ["get", "gc"], "neither", 0, 0.8];
    legend = `<div class="title">Hot spots (Gi*) of destinations and of bike parking</div>` +
      ["gap", "matched", "supply_only"].map(k => row("sw", `background:${C.gap[k]}`, GAP_LABEL[k])).join("");
  } else {
    const key = l === "parking" ? "bp" : "cf", max = l === "parking" ? META.parking_max : META.cycling_max;
    colour = ["interpolate", ["linear"], ["get", key], ...stops(SEQ, 0, max)];
    opacity = ["case", [">", ["get", key], 0], 0.8, 0];
    legend = bar(l === "parking" ? "Bike parking spaces recorded per cell" : "Cycling infrastructure per cell, m",
      SEQ, 0, max / 2, max);
  }
  map.setPaintProperty("supply", "fill-color", colour);
  map.setPaintProperty("supply", "fill-opacity", opacity);
  $("keys").innerHTML = legend + frame() + hint("Click a cell for its counts.");
  const g = G.supply;
  say(l === "gap" ? `Orange: <b>${g.gap}</b> cells where people go but bike parking does not cluster, the first places ` +
        `to look for zones. Green: <b>${g.matched}</b> cells that have both. Purple: ${g.supply_only} cells with parking ` +
        `but no cluster of destinations.`
    : l === "parking" ? `<b>${f0(g.spaces)}</b> parking spaces are recorded in <b>${g.parking_cells}</b> of ${f0(g.cells)} cells. ` +
        `Open data miss the capacity of ${g.capacity_missing}% of the parking sites, so empty cells are not always empty.`
    : `<b>${f0(g.cycling_km)}</b> km of cycling infrastructure run through <b>${g.cycling_cells}</b> cells. ` +
        `Filtering candidate zones by cycling comfort keeps at least ${g.h6_overlap_min}% of the plan (H6 rejected).`);
}
""",
}

PAGES["demand"] = {
    "controls": seg("sc", "Scenario", SCENARIOS) + seg("layer", "Show", [("dep", "Departures"), ("width", "Uncertainty")]),
    "js": """
const sc = seg("sc", "P50"), layer = seg("layer", "dep");
onReady(() => {
  map.addSource("cells", { type: "geojson", data: "data/cells.geojson" });
  map.addLayer({ id: "cells", type: "fill", source: "cells", paint: { "fill-outline-color": "rgba(0,0,0,0)" } });
  addOutline();
}, () => popup("cells", p =>
  `<b>Departures per day</b><br>P10 ${num(p.d_P10)} · P50 ${num(p.d_P50)} · P90 ${num(p.d_P90)}` +
  (typeof p.width === "number" ? `<br>interval width (P90 - P10) / P50: ${p.width.toFixed(2)}` : "")));
function update() {
  const s = sc(), l = layer();
  $("sc").querySelectorAll("button").forEach(b => b.disabled = l === "width");
  if (l === "dep") {
    map.setPaintProperty("cells", "fill-color", ["interpolate", ["linear"], ["get", "d_" + s], ...stops(SEQ, 0, META.demand_max)]);
    map.setPaintProperty("cells", "fill-opacity", ["interpolate", ["linear"], ["get", "d_" + s], 0, 0, 0.5, 0.25, META.demand_max, 0.85]);
    $("keys").innerHTML = bar(`Departures per cell and day, ${s}`, SEQ, 0, META.demand_max / 2, META.demand_max) + frame();
    const g = G.demand[s];
    say(`<b>${s}</b>: <b>${f0(g.trips)}</b> trips a day. The busiest 10% of cells send <b>${g.h1}%</b> of them; ` +
      `the darkest cell alone sends ${f0(g.max_cell)} a day. Switch scenarios to see how level and concentration change.`);
  } else {
    map.setPaintProperty("cells", "fill-color", ["case", ["==", ["typeof", ["get", "width"]], "number"],
      ["interpolate", ["linear"], ["get", "width"], ...stops(SEQ, 0, META.width_max)], "rgba(0,0,0,0)"]);
    map.setPaintProperty("cells", "fill-opacity", ["case", ["==", ["get", "opt"], 1], 0.7, 0]);
    $("keys").innerHTML = bar("Interval width (P90 - P10) / P50", SEQ, 0, META.width_max / 2, META.width_max) + frame();
    say(`In the median cell the P10 to P90 range is <b>${G.demand.width_median}</b> times its P50 value; in ` +
      `<b>${G.demand.width_over_1}%</b> of cells it is wider than P50 itself. Bright cells rest most on uncertain assumptions.`);
  }
}
""",
}

PAGES["pairs"] = {
    "controls": seg("sc", "Scenario", SCENARIOS) + seg("plan", "Plan", [("pair", "Pairs"), ("point", "Points"),
                                                                        ("both", "Both")]),
    "js": """
const sc = seg("sc", "P50"), plan = seg("plan", "both");
onReady(() => {
  map.addSource("pairs", { type: "geojson", data: "data/pairs.geojson" });
  map.addSource("zones", { type: "geojson", data: "data/zones.geojson" });
  map.addSource("points", { type: "geojson", data: "data/points.geojson" });
  addOutline();
  map.addLayer({ id: "pairs", type: "line", source: "pairs", paint: { "line-color": C.ink, "line-opacity": 0.4,
    "line-width": ["interpolate", ["linear"], ["get", "trips"], 0, 0.5, 20, 4] } });
  map.addLayer({ id: "point", type: "circle", source: "points", paint: { "circle-radius": 7, "circle-color": "rgba(0,0,0,0)",
    "circle-stroke-color": C.ink, "circle-stroke-width": 1.5 } });
  map.addLayer({ id: "pair", type: "circle", source: "zones", paint: { "circle-radius": 4.5, "circle-color": C.accent,
    "circle-stroke-color": "#ffffff", "circle-stroke-width": 1 } });
}, () => {
  popup("pairs", p => `<b>${num(p.trips)} trips per day</b> between these two cells (${p.sc})`);
  popup("pair", p => `<b>Zone ${p.cand}</b> in the plan built on pairs`);
  popup("point", p => `<b>Zone ${p.cand}</b> in the plan built on demand points`);
});
function update() {
  const s = sc(), p = plan(), n = META.hero_n;
  map.setFilter("pairs", ["==", ["get", "sc"], s]);
  map.setFilter("pair", ["all", ["==", ["get", "sc"], s], ["==", ["get", "n"], n]]);
  map.setFilter("point", ["all", ["==", ["get", "sc"], s], ["==", ["get", "n"], n]]);
  map.setLayoutProperty("pair", "visibility", p === "point" ? "none" : "visible");
  map.setLayoutProperty("point", "visibility", p === "pair" ? "none" : "visible");
  $("keys").innerHTML = `<div class="title">${n} zones, demand ${s}</div>` +
    row("line", `background:${C.ink};opacity:.5;height:3px`, `the ${META.pairs_per_scenario} largest trip pairs (width = trips)`) +
    row("dot", `background:${C.accent}`, "plan built on pairs") +
    row("dot", `border:1.5px solid ${C.ink}`, "plan built on demand points") + frame();
  const g = G.pairs[s];
  say(`At <b>${n}</b> zones and <b>${s}</b> the point plan claims <b>${f0(g.claimed)}</b> trips a day but serves ` +
    `<b>${f0(g.served_point)}</b> once both ends are checked; the pair plan serves <b>${f0(g.served_pair)}</b>. ` +
    `The two plans share ${g.overlap}% of their zones.`);
}
""",
}

PAGES["zones"] = {
    "controls": (ctl("Number of zones", '<div class="slider"><input id="n" type="range" min="0" step="1" '
                     'aria-label="Number of zones"></div>', "nval")
                 + seg("plan", "Plan", [("rec", "Recommended"), *SCENARIOS])
                 + switch("core", "Robust core only")),
    "js": """
const plan = seg("plan", "rec");
const nEl = $("n"); nEl.max = META.n_values.length - 1;
const nStart = Number(Q.get("n")) || META.hero_n;
nEl.value = Math.max(0, META.n_values.indexOf(META.n_values.includes(nStart) ? nStart : META.hero_n));
$("core").checked = Q.get("core") === "1";
onReady(() => {
  map.addSource("zones", { type: "geojson", data: "data/zones.geojson" });
  addOutline();
  map.addLayer({ id: "zones", type: "circle", source: "zones", paint: {
    "circle-color": C.accent, "circle-opacity": 0.9,
    "circle-radius": ["interpolate", ["linear"], ["get", "spaces"], 10, 4, 40, 9],
    "circle-stroke-color": ["case", ["==", ["get", "core"], 1], C.ink, "#ffffff"],
    "circle-stroke-width": ["case", ["==", ["get", "core"], 1], 2, 1] } });
}, () => {
  popup("zones", p => `<b>Zone ${p.cand}</b><br>size ${p.size} (${p.spaces} spaces)<br>` +
    `bikes arriving: ${p.arr} per day<br>bikes parked: ${p.park} on average, ${p.peak} at the peak hour<br>` +
    `trips using the zone at either end: ${p.via} per day<br>cannibalisation: ` +
    `${(100 * p.cann).toFixed(0)}% of them would also be served without it<br>` +
    `matched in ${p.nsc} of 3 scenario plans` + (p.core == 1 ? "<br><b>robust core</b>" : ""));
  ["n", "core"].forEach(id => $(id).addEventListener("input", update));
});
function sizes(z) {
  return Object.keys(META.size_spaces).map(k => `<b>${z.sizes[k] || 0}</b> ${k}`).join(", ");
}
function update() {
  const n = META.n_values[Number(nEl.value)], p = plan(), rec = META.recommended[String(n)];
  const s = p === "rec" ? rec : p;
  $("nval").textContent = n;
  $("core").disabled = p !== "rec";
  const f = ["all", ["==", ["get", "sc"], s], ["==", ["get", "n"], n]];
  if (p === "rec" && $("core").checked) f.push(["==", ["get", "core"], 1]);
  map.setFilter("zones", f);
  const z = G.zones[s][String(n)], core = G.core[String(n)];
  if (p === "rec" && $("core").checked)
    say(`Only the robust core: <b>${core.zones}</b> of ${n} zones (${core.share}%) that every scenario plan also picks. ` +
      `They stay right whatever the demand: a safe first phase.`);
  else if (p === "rec")
    say(`<b>${n}</b> zones, recommended plan (built for ${rec}): <b>${f0(z.dnet)}</b> trips a day, <b>${z.share}%</b> of all ` +
      `trips. Sizes: ${sizes(z)}, ${f0(z.spaces)} spaces on about ${f0(z.area)} m². If demand turns out differently ` +
      `it loses at most ${z.regret}%; ${core.zones} zones form the robust core.`);
  else
    say(`<b>${n}</b> zones built for <b>${s}</b>: <b>${f0(z.dnet)}</b> trips a day under its own demand, ${z.share}% of all ` +
      `trips; sizes ${sizes(z)}. Under another scenario it serves up to <b>${z.regret}%</b> less than the best plan for that demand` +
      (s === rec ? "; it is also the recommended plan." : `; the recommended plan for ${n} zones is ${rec}.`));
  $("keys").innerHTML = `<div class="title">Plan built for ${s}${p === "rec" ? " (recommended)" : ""}, ${n} zones</div>` +
    Object.entries(META.size_spaces).map(([k, sp]) => {
      const d = 2 * (4 + 5 * (Math.min(Math.max(sp, 10), 40) - 10) / 30);
      return row("dot", `background:${C.accent};width:${d}px;height:${d}px`, `${k}: ${sp} parking spaces`); }).join("") +
    (p === "rec" ? row("dot", `background:${C.accent};box-shadow:0 0 0 2px ${C.ink}`, "robust core") : "") + frame() +
    hint("Click a zone for its load and use.");
}
""",
}

PAGES["balance"] = {
    "controls": (seg("sc", "Scenario", SCENARIOS)
                 + ctl("Hour", '<div class="slider"><button class="play" id="play" type="button" aria-label="Play">'
                       '&#9654;</button><input id="hour" type="range" min="0" max="24" step="1" aria-label="Hour"></div>',
                       "hval")),
    "js": """
const sc = seg("sc", "P50");
const hEl = $("hour"); hEl.value = Q.has("h") ? Math.min(24, Math.max(0, Number(Q.get("h")) || 0)) : 18;
let timer = null;
$("play").addEventListener("click", () => {
  if (timer) { clearInterval(timer); timer = null; $("play").innerHTML = "&#9654;"; return; }
  $("play").innerHTML = "&#10073;&#10073;";
  timer = setInterval(() => { hEl.value = (Number(hEl.value) + 1) % 25; if (styleLoaded) update(); }, 700);
});
onReady(() => {
  map.addSource("cells", { type: "geojson", data: "data/cells.geojson" });
  map.addLayer({ id: "cells", type: "fill", source: "cells", paint: { "fill-outline-color": "rgba(0,0,0,0)" } });
  addOutline();
}, () => {
  popup("cells", p => {
    const raw = p["s_" + sc()], s = typeof raw === "string" ? JSON.parse(raw) : raw;
    const v = s[Number(hEl.value)];
    return `<b>${hEl.value}:00, ${sc()}</b><br>${v >= 0 ? "gained" : "lost"} ${num(Math.abs(v))} bikes since midnight`;
  });
  hEl.addEventListener("input", update);
});
function update() {
  const s = sc(), h = Number(hEl.value), m = META.balance_max;
  $("hval").textContent = h + ":00";
  map.setPaintProperty("cells", "fill-color", ["interpolate", ["linear"], ["at", h, ["get", "s_" + s]], ...stops(DIV, -m, m)]);
  map.setPaintProperty("cells", "fill-opacity", ["interpolate", ["linear"], ["abs", ["at", h, ["get", "s_" + s]]], 0, 0, 0.2, 0.3, m, 0.85]);
  $("keys").innerHTML = bar(`Bikes gained or lost since midnight, ${h}:00, ${s}`, DIV, -m, 0, m,
    "-" + num(m) + " lost", num(m) + "+ gained") + frame();
  const g = G.balance[s];
  say(h === 0 ? `Midnight: every cell starts from zero. Press play to run the day.`
    : h === 24 ? `Midnight again: over the whole day arrivals and departures even out in every cell. The imbalance ` +
      `lives inside the day, so cells that lose bikes early need a stock standing there overnight.`
    : `By <b>${h}:00</b> (${s}) <b>${f0(g.gain[h])}</b> bikes have piled up in cells that gain more than they lose; ` +
      `one cell is up ${f0(g.max[h])}, another down ${f0(Math.abs(g.min[h]))}.` +
      (h === g.peak ? ` This is the hour of the largest imbalance.` : ` The imbalance is largest at ${g.peak}:00 (${f0(g.gain[g.peak])} bikes).`));
}
""",
}

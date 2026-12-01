"""Project home page docs/index.html.

Texts: config/site.yaml `home` with {{ key }} placeholders from reports/tables/key_numbers.json.
Blocks: hero (question and idea), four key numbers, the hero figure, the method in six steps, the maps (from the
same config as the map pages), the slides, notebooks and documents, and "Data and licences" built from the catalog
entries with a verified licence, grouped by attribution. Style: the map pages' tokens and typeface.

While `home.repo` is null the site is built locally: notebooks and documents are listed by path without links.
Once set ("owner/name"), notebooks link to nbviewer and documents to GitHub.

Run:  python scripts/build_site.py      (= make site; needs make report, figures, maps and slides first)
"""

from __future__ import annotations

import html
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from bikezones.utils import paths
from bikezones.utils.catalog import load_catalog
from bikezones.utils.params import load_yaml
from bikezones.viz import export_maplibre as EM
from bikezones.viz import map_pages as P
from bikezones.viz import style as S

OUT = paths.ROOT / "docs"
HERO_FIGURE = "fig00_hero.png"
LAYER_PREFIXES = ("legacy_", "city_")

HOME_CSS = """
.page { max-width: 1120px; margin: 0 auto; padding: 36px 32px 56px; }
section { padding: clamp(48px, 9vh, 96px) 0 0; }
section > .eyebrow { display: block; border-top: 2px solid var(--ink); padding-top: 14px; margin-bottom: 28px; }
.hero { padding: clamp(64px, 14vh, 140px) 0 clamp(40px, 7vh, 72px); }
.hero h1 { font-size: clamp(40px, 6.4vw, 80px); font-weight: 500; line-height: .98; letter-spacing: -.035em;
  margin: 14px 0 28px; max-width: 15ch; }
.hero .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 32px; }
.hero p { margin: 0; font-size: 17px; line-height: 1.5; max-width: 46ch; }
.hero p.idea { color: var(--muted); }
.cta { display: flex; gap: 10px; margin-top: 32px; }
.cta a { text-decoration: none; border: 1px solid var(--ink); padding: 9px 18px; font-size: 14px; letter-spacing: .02em; }
.cta a.quiet { border-color: var(--line); color: var(--muted); }
.cta a:hover { border-color: var(--ink); color: var(--ink); }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid var(--ink); }
.kpi { padding: 22px 24px 4px 0; }
.kpi + .kpi { border-left: 1px solid var(--line); padding-left: 24px; }
.kpi .v { font-size: clamp(30px, 3.4vw, 44px); font-weight: 400; letter-spacing: -.02em; line-height: 1.05;
  font-variant-numeric: tabular-nums; }
.kpi .l { font-size: 14px; margin-top: 10px; line-height: 1.4; }
.kpi .s { font-size: 12px; color: var(--muted); margin-top: 6px; }
figure { margin: 0; }
figure img { width: 100%; height: auto; display: block; border: 1px solid var(--line); }
figcaption { font-size: 12.5px; color: var(--muted); margin-top: 10px; max-width: 80ch; }
ol.steps { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(3, 1fr);
  gap: 32px 32px; }
ol.steps li { border-top: 1px solid var(--line); padding-top: 14px; }
ol.steps .n { font-size: 32px; font-weight: 300; line-height: 1; font-variant-numeric: tabular-nums; }
ol.steps h3 { font-size: 18px; font-weight: 500; margin: 14px 0 6px; }
ol.steps p { margin: 0; color: var(--muted); font-size: 14px; }
ol.maps { list-style: none; margin: 0; padding: 0; }
ol.maps li a { display: grid; grid-template-columns: 96px 1fr 240px; gap: 24px; align-items: baseline;
  padding: 24px 0; border-bottom: 1px solid var(--line); text-decoration: none; }
ol.maps li:first-child a { border-top: 1px solid var(--line); }
ol.maps .n { font-size: 28px; font-weight: 300; line-height: 1; font-variant-numeric: tabular-nums; }
ol.maps h3 { font-size: 20px; font-weight: 500; letter-spacing: -.01em; margin: 0 0 4px; }
ol.maps p { margin: 0; color: var(--muted); }
ol.maps .eyebrow { text-align: right; }
ol.maps li a:hover h3 { text-decoration: underline; text-underline-offset: 4px; text-decoration-thickness: 1px; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 48px; }
ul.plain { list-style: none; margin: 0; padding: 0; }
ul.plain li { display: flex; justify-content: space-between; gap: 16px; padding: 12px 0; border-bottom: 1px solid var(--line);
  font-size: 14px; }
ul.plain li:first-child { border-top: 1px solid var(--line); }
ul.plain li span:last-child { color: var(--muted); text-align: right; }
ul.plain a { text-decoration: none; }
ul.plain a:hover { text-decoration: underline; }
.note { font-size: 12.5px; color: var(--muted); margin-top: 12px; }
table.data { width: 100%; border-collapse: collapse; font-size: 13px; }
table.data th { text-align: left; font-weight: 500; font-size: 10.5px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--muted); padding: 0 16px 10px 0; border-bottom: 1px solid var(--ink); }
table.data td { padding: 12px 16px 12px 0; border-bottom: 1px solid var(--line); vertical-align: top; }
table.data td.layers { color: var(--muted); }
footer.page-end { margin-top: clamp(48px, 9vh, 96px); border-top: 1px solid var(--ink); padding-top: 14px; }
@media (max-width: 860px) {
  .kpis { grid-template-columns: 1fr 1fr; }
  .kpi:nth-child(3) { border-left: 0; padding-left: 0; }
  ol.steps { grid-template-columns: 1fr 1fr; }
  .two, .hero .cols { grid-template-columns: 1fr; }
}
@media (max-width: 560px) {
  .page { padding: 20px 16px 32px; }
  .kpis, ol.steps { grid-template-columns: 1fr; }
  .kpi + .kpi { border-left: 0; padding-left: 0; border-top: 1px solid var(--line); }
  ol.maps li a { grid-template-columns: 44px 1fr; }
  ol.maps .n { font-size: 20px; }
  ol.maps .eyebrow { grid-column: 2; text-align: left; }
  table.data td.layers { display: none; }
}
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__BRAND__</title>
<meta name="description" content="__QUESTION__">
<style>__CSS__</style>
</head>
<body>
<div class="page">
<div class="brandrow"><a class="brand" href="index.html">__BRAND__</a></div>

<header class="hero">
<div class="eyebrow">An open, reproducible siting study</div>
<h1>__TITLE__</h1>
<div class="cols"><p>__QUESTION__</p><p class="idea">__IDEA__</p></div>
<div class="cta"><a href="maps/">Interactive maps</a><a href="slides/">Slides</a><a class="quiet" href="#data">Data and licences</a></div>
</header>

<div class="kpis">
__KPIS__
</div>

<section>
<figure><img src="img/__HERO__" alt="__HERO_ALT__"><figcaption>__HERO_CAPTION__</figcaption></figure>
</section>

<section>
<span class="eyebrow">How it works</span>
<ol class="steps">
__STEPS__
</ol>
</section>

<section>
<span class="eyebrow">Maps</span>
<ol class="maps">
__MAPS__
</ol>
</section>

<section class="two">
<div><span class="eyebrow" style="display:block;border-top:2px solid var(--ink);padding-top:14px;margin-bottom:28px">Slides</span>
<ul class="plain">
<li><a href="slides/">Web slides</a><span>arrow keys, n for notes</span></li>
<li><a href="slides/slides.pdf">PDF</a><span>for print and sharing</span></li>
<li><a href="slides/slides.pptx">PowerPoint</a><span>editable, with speaker notes</span></li>
</ul></div>
<div><span class="eyebrow" style="display:block;border-top:2px solid var(--ink);padding-top:14px;margin-bottom:28px">Notebooks and documents</span>
<ul class="plain">
__DOCS__
</ul>
__DOCS_NOTE__</div>
</section>

<section id="data">
<span class="eyebrow">Data and licences</span>
<table class="data">
<thead><tr><th>Source and attribution</th><th>Licence</th><th>Layers</th></tr></thead>
<tbody>
__DATA__
</tbody>
</table>
<p class="note">__DATA_NOTE__</p>
</section>

<footer class="page-end credit">__CREDIT__ __CREDIT_EXTRA__</footer>
</div>
</body>
</html>
"""


def _fill_all(obj: Any, numbers: Mapping[str, Any]) -> Any:
    from bikezones.viz.slides import _fmt, fill
    fmt = _fmt()

    def go(v):
        if isinstance(v, str):
            return fill(v, dict(numbers), {}, fmt)
        if isinstance(v, list):
            return [go(x) for x in v]
        if isinstance(v, dict):
            return {k: go(x) for k, x in v.items()}
        return v
    return go(obj)


def layer_name(stem: str) -> str:
    for p in LAYER_PREFIXES:
        stem = stem.removeprefix(p)
    return stem.replace("_", " ")


def data_groups(catalog: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Catalog entries with a verified licence, grouped by (attribution, licence); synthetic or unverified entries are
    not used in results and are left out."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for stem, e in catalog.items():
        if not e.get("licence_verified"):
            continue
        key = (str(e["attribution"]).strip(), str(e["licence"]).strip())
        g = groups.setdefault(key, {"attribution": key[0], "licence": key[1], "licence_url": e.get("licence_url"),
                                    "layers": []})
        g["layers"].append(layer_name(stem))
    return sorted(groups.values(), key=lambda g: (-len(g["layers"]), g["attribution"]))


def notebooks(root: Path = paths.ROOT) -> list[tuple[str, str]]:
    """(path, readable title) of the stage notebooks."""
    out = []
    for p in sorted((root / "notebooks").glob("[0-9][0-9]_*.ipynb")):
        num, rest = p.stem.split("_", 1)
        out.append((f"notebooks/{p.name}", f"{num} {rest.replace('_', ' ').capitalize()}"))
    return out


def build_page(spec: Mapping[str, Any] | None = None, numbers: Mapping[str, Any] | None = None,
               catalog: Mapping[str, Any] | None = None, nbs: list[tuple[str, str]] | None = None) -> str:
    spec = spec or load_yaml(EM.SITE_YAML)
    if numbers is None:
        numbers = json.loads((paths.TABLES / "key_numbers.json").read_text(encoding="utf-8"))
    catalog = load_catalog() if catalog is None else catalog
    nbs = notebooks() if nbs is None else nbs
    e = html.escape
    home = _fill_all(spec["home"], numbers)
    texts = EM.page_texts(spec, numbers)
    brand, credit = texts["site"]["brand"], texts["site"]["credit"]

    kpis = "\n".join(f'<div class="kpi"><div class="v">{e(k["value"])}</div><div class="l">{e(k["label"])}</div>'
                     f'<div class="s">{e(k["sub"])}</div></div>' for k in home["kpis"])
    steps = "\n".join(f'<li><span class="n">{i:02d}</span><h3>{e(s["title"])}</h3><p>{e(s["text"])}</p></li>'
                      for i, s in enumerate(home["steps"], 1))
    maps = "\n".join(f'<li><a href="maps/{e(pg["file"])}"><span class="n">{i:02d}</span><div><h3>{e(pg["title"])}</h3>'
                     f'<p>{e(pg["shows"])}</p></div><span class="eyebrow {pg["status"]}">'
                     f'{P.STATUS_LABEL[pg["status"]]}</span></a></li>' for i, pg in enumerate(texts["pages"], 1))
    repo = home.get("repo")
    items = [(path, title, f"https://nbviewer.org/github/{repo}/blob/main/{path}" if repo else None) for path, title in nbs]
    items += [(d["path"], d["title"], f"https://github.com/{repo}/blob/main/{d['path']}" if repo else None)
              for d in home["documents"]]
    docs = "\n".join((f'<li><a href="{e(url)}">{e(title)}</a><span>{e(path)}</span></li>' if url else
                      f'<li><span>{e(title)}</span><span>{e(path)}</span></li>') for path, title, url in items)
    docs_note = ("" if repo else '<p class="note">Built locally: notebooks and documents get links when the repository '
                 "is published; until then they are in the folders shown.</p>")
    groups = data_groups(catalog)
    rows = "\n".join(
        f'<tr><td>{e(g["attribution"])}</td><td>'
        + (f'<a href="{e(g["licence_url"])}">{e(g["licence"])}</a>' if g.get("licence_url") else e(g["licence"]))
        + f'</td><td class="layers">{e(", ".join(g["layers"]))}</td></tr>' for g in groups)
    n_used = sum(len(g["layers"]) for g in groups)
    data_note = (f"{n_used} catalog entries with a verified open licence, one row per attribution. Full entries with "
                 "source URL and access date: data/catalog/. Basemap: OpenFreeMap © OpenMapTiles, data © OpenStreetMap "
                 "contributors. Typeface Jost, SIL Open Font License; MapLibre GL JS, BSD-3-Clause (NOTICE).")
    css = EM._sub(P.CSS, {"__INK__": S.INK, "__MUTED__": S.MUTED, "__ACCENT__": S.ACCENT, "__FONT__": P.FONT_STACK,
                          "__FONT_FACE__": P.FONT_FACE.replace(
                              "__FONT_URL__", f"maps/vendor/{EM.JOST}/jost-latin-wght-normal.woff2")}) + HOME_CSS
    return EM._sub(PAGE, {
        "__CSS__": css, "__KPIS__": kpis, "__STEPS__": steps, "__MAPS__": maps, "__DOCS__": docs,
        "__DOCS_NOTE__": docs_note, "__DATA__": rows, "__DATA_NOTE__": e(data_note),
        "__HERO__": HERO_FIGURE, "__HERO_ALT__": e(home["title"]), "__HERO_CAPTION__": e(home["hero_caption"]),
        "__TITLE__": e(home["title"]), "__QUESTION__": e(home["question"]), "__IDEA__": e(home["idea"]),
        "__BRAND__": e(brand), "__CREDIT__": e(credit), "__CREDIT_EXTRA__": e(home.get("credit_extra", ""))})


def run(out: Path = OUT) -> list[str]:
    (out / "img").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(paths.FIGURES / HERO_FIGURE, out / "img" / HERO_FIGURE)
    (out / "index.html").write_text(build_page(), encoding="utf-8")
    return [str(out / "index.html"), str(out / "img" / HERO_FIGURE)]

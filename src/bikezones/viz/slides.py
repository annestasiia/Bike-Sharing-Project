"""Slides from one source in three formats.

Texts: config/slides.yaml with {{ key }} placeholders filled from reports/tables/key_numbers.json. Figures: the report figures in reports/figures, copied to docs/slides/img.
One layout in inches is shared by the PDF (matplotlib) and the PPTX (python-pptx); the HTML page uses the same
three layouts in CSS:
  wide   figure aspect >= WIDE_ASPECT: text on top, figure below over the full width
  side   other figures: text column on the left, figure on the right
  text   no figure: text only, larger type
Outputs: docs/slides/index.html, docs/slides/slides.pdf, docs/slides/slides.pptx, docs/slides/img/*.png.
The web deck docs/slides/index.html is a separate story with its own source (config/web_deck.yaml,
viz/web_slides.py, stage 8 step 5c); this module writes only the PDF and PPTX.

Run:  python -m bikezones.viz.slides     (= make slides; needs make report and make figures first)
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bikezones.utils import paths
from bikezones.utils.params import load_yaml
from bikezones.viz import style as S

SLIDES_YAML = paths.CONFIG / "slides.yaml"
OUT = paths.ROOT / "docs" / "slides"
W, H = 13.333, 7.5                  # 16:9 in inches
MARGIN = 0.6
WIDE_ASPECT = 1.9                   # only the three-panel and two-panel figures (fig00, fig06, fig08)
PT = {"title": 26, "lead": 16, "bullet": 14, "footer": 9, "text_lead": 20, "text_bullet": 17}
LINE = 1.3                          # line height as a multiple of the font size
CHAR_EM = 0.55                      # mean character width of the sans font, in em (for wrapping in the PDF)
PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.]+)\s*(?:\|\s*(name))?\s*\}\}")


@dataclass
class Slide:
    title: str
    lead: str
    bullets: list[str] = field(default_factory=list)
    figure: str | None = None
    notes: str = ""
    aspect: float | None = None     # figure width / height

    @property
    def layout(self) -> str:
        if not self.figure:
            return "text"
        return "wide" if (self.aspect or 0) >= WIDE_ASPECT else "side"


# --------------------------------------------------------------------------- texts


def _fmt():
    spec = importlib.util.spec_from_file_location("key_numbers", paths.ROOT / "scripts" / "key_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fmt


def placeholders(text: str) -> list[tuple[str, str | None]]:
    """(key, filter) for every {{ key }} / {{ key|name }} in a text."""
    return [(m.group(1), m.group(2)) for m in PLACEHOLDER.finditer(text)]


def fill(text: str, numbers: dict[str, dict[str, Any]], names: dict[str, str], fmt) -> str:
    """Replace the placeholders; an unknown key or name is an error, never left in the text."""
    def sub(m):
        key, flt = m.group(1), m.group(2)
        if key not in numbers:
            raise KeyError(f"slides.yaml: '{key}' is not in key_numbers.json")
        if flt == "name":
            value = str(numbers[key]["value"])
            if value not in names:
                raise KeyError(f"slides.yaml: no readable name for '{value}' (key {key}) in `names`")
            return names[value]
        return fmt(numbers[key])
    return PLACEHOLDER.sub(sub, text)


def build_deck(spec: dict | None = None, numbers: dict | None = None,
               figures_dir: Path | None = None) -> tuple[dict, list[Slide]]:
    from PIL import Image
    spec = spec or load_yaml(SLIDES_YAML)
    if numbers is None:
        numbers = json.loads((paths.TABLES / "key_numbers.json").read_text(encoding="utf-8"))
    figures_dir = figures_dir or paths.FIGURES
    names, fmt = spec.get("names", {}), _fmt()
    slides = []
    for raw in spec["slides"]:
        s = Slide(title=fill(raw["title"], numbers, names, fmt), lead=fill(raw.get("lead", ""), numbers, names, fmt),
                  bullets=[fill(b, numbers, names, fmt) for b in raw.get("bullets", [])],
                  figure=raw.get("figure"), notes=fill(raw.get("notes", ""), numbers, names, fmt))
        if s.figure:
            with Image.open(figures_dir / s.figure) as im:
                s.aspect = im.width / im.height
        slides.append(s)
    return spec["deck"], slides


# --------------------------------------------------------------------------- layout (inches, top-left origin)


def boxes(slide: Slide) -> dict[str, tuple[float, float, float, float]]:
    """x, y, width, height of the text column and the figure box."""
    top, bottom = 1.45, H - 0.55
    if slide.layout == "text":
        return {"text": (MARGIN, top, W - 2 * MARGIN, bottom - top)}
    if slide.layout == "wide":
        text_h = 0.75 + 0.42 * len(slide.bullets)
        fig_y = top + text_h + 0.1
        return {"text": (MARGIN, top, W - 2 * MARGIN, text_h), "figure": (MARGIN, fig_y, W - 2 * MARGIN, bottom - fig_y)}
    col = 4.9
    return {"text": (MARGIN, top, col, bottom - top),
            "figure": (MARGIN + col + 0.3, top - 0.25, W - 2 * MARGIN - col - 0.3, bottom - top + 0.25)}


def fit(aspect: float, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Largest image of this aspect inside the box, centred horizontally, at the top."""
    x, y, w, h = box
    iw, ih = (w, w / aspect) if w / aspect <= h else (h * aspect, h)
    return x + (w - iw) / 2, y, iw, ih


def sizes(slide: Slide) -> tuple[int, int]:
    return (PT["text_lead"], PT["text_bullet"]) if slide.layout == "text" else (PT["lead"], PT["bullet"])


# --------------------------------------------------------------------------- PDF


def _wrap(text: str, width_in: float, pt: float, indent: str = "") -> list[str]:
    chars = max(20, int(width_in * 72 / (pt * CHAR_EM)))
    return textwrap.wrap(text, chars, subsequent_indent=indent) or [""]


def write_pdf(deck: dict, slides: list[Slide], out: Path, figures_dir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    S.apply(plt)
    with PdfPages(out, metadata={"Title": deck["title"], "Subject": deck["subtitle"]}) as pdf:
        for i, s in enumerate(slides, 1):
            fig = plt.figure(figsize=(W, H))
            fig.patch.set_facecolor(S.BACKGROUND)

            def put(x, y, text, pt, colour=S.INK, weight="normal", fig=fig):
                fig.text(x / W, 1 - y / H, text, fontsize=pt, color=colour, weight=weight, va="top", ha="left")

            y = 0.55
            for line in _wrap(s.title, W - 2 * MARGIN, PT["title"]):
                put(MARGIN, y, line, PT["title"], weight="bold")
                y += PT["title"] * LINE / 72
            b = boxes(s)
            x, y, w, _ = b["text"]
            y = max(y, 1.45)
            lead_pt, bullet_pt = sizes(s)
            for line in _wrap(s.lead, w, lead_pt):
                put(x, y, line, lead_pt)
                y += lead_pt * LINE / 72
            y += 0.12
            for bullet in s.bullets:
                for j, line in enumerate(_wrap(bullet, w - 0.25, bullet_pt)):
                    if j == 0:
                        put(x, y, "•", bullet_pt, colour=S.ACCENT)
                    put(x + 0.25, y, line, bullet_pt, colour=S.MUTED)
                    y += bullet_pt * LINE / 72
                y += 0.08
            if s.figure:
                fx, fy, fw, fh = fit(s.aspect, b["figure"])
                ax = fig.add_axes((fx / W, 1 - (fy + fh) / H, fw / W, fh / H))
                ax.imshow(mpimg.imread(figures_dir / s.figure))
                ax.axis("off")
            put(MARGIN, H - 0.35, deck["footer"], PT["footer"], colour=S.MUTED)
            fig.text(1 - MARGIN / W, 0.35 / H, f"{i} / {len(slides)}", fontsize=PT["footer"], color=S.MUTED,
                     ha="right", va="top")
            pdf.savefig(fig)
            plt.close(fig)
    return out


# --------------------------------------------------------------------------- PPTX


def write_pptx(deck: dict, slides: list[Slide], out: Path, figures_dir: Path) -> Path:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    def rgb(hex_colour: str) -> RGBColor:
        return RGBColor.from_string(hex_colour.lstrip("#").upper())

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    prs.core_properties.title = deck["title"]
    prs.core_properties.subject = deck["subtitle"]
    blank = prs.slide_layouts[6]

    def textbox(sl, x, y, w, h):
        tf = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        return tf

    def run(paragraph, text, pt, colour, bold=False):
        r = paragraph.add_run()
        r.text = text
        r.font.size, r.font.bold, r.font.name = Pt(pt), bold, S.FONT
        r.font.color.rgb = rgb(colour)

    for i, s in enumerate(slides, 1):
        sl = prs.slides.add_slide(blank)
        sl.background.fill.solid()
        sl.background.fill.fore_color.rgb = rgb(S.BACKGROUND)
        run(textbox(sl, MARGIN, 0.5, W - 2 * MARGIN, 0.9).paragraphs[0], s.title, PT["title"], S.INK, bold=True)
        b = boxes(s)
        lead_pt, bullet_pt = sizes(s)
        tf = textbox(sl, *b["text"])
        run(tf.paragraphs[0], s.lead, lead_pt, S.INK)
        for bullet in s.bullets:
            p = tf.add_paragraph()
            p.space_before = Pt(8)
            run(p, "•  ", bullet_pt, S.ACCENT)
            run(p, bullet, bullet_pt, S.MUTED)
        if s.figure:
            fx, fy, fw, fh = fit(s.aspect, b["figure"])
            sl.shapes.add_picture(str(figures_dir / s.figure), Inches(fx), Inches(fy), Inches(fw), Inches(fh))
        run(textbox(sl, MARGIN, H - 0.38, 9, 0.3).paragraphs[0], deck["footer"], PT["footer"], S.MUTED)
        num = textbox(sl, W - MARGIN - 1.5, H - 0.38, 1.5, 0.3).paragraphs[0]
        num.alignment = 3  # right
        run(num, f"{i} / {len(slides)}", PT["footer"], S.MUTED)
        if s.notes:
            sl.notes_slide.notes_text_frame.text = s.notes
    prs.save(out)
    return out


# --------------------------------------------------------------------------- HTML

# --------------------------------------------------------------------------- all


def write_all(out_dir: Path = OUT) -> list[str]:
    deck, slides = build_deck()
    img = out_dir / "img"
    img.mkdir(parents=True, exist_ok=True)
    for old in img.glob("*.png"):
        old.unlink()
    for s in slides:
        if s.figure:
            shutil.copyfile(paths.FIGURES / s.figure, img / s.figure)
    from bikezones.viz import web_slides
    return [*web_slides.write_all(out_dir),
            str(write_pdf(deck, slides, out_dir / "slides.pdf", paths.FIGURES)),
            str(write_pptx(deck, slides, out_dir / "slides.pptx", paths.FIGURES))]


if __name__ == "__main__":
    print("\n".join(write_all()))
    sys.exit(0)

"""Design tokens for figures, maps, slides and the site."""

from __future__ import annotations

FONT = "DejaVu Sans"
BACKGROUND = "#ffffff"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#dddddd"
OUTLINE = "#52514e"
DISTRICT = "#c8c7c1"
ACCENT = "#2a78d6"
OTHER = "#b5b4ae"
SCENARIO_COLOUR = {"P10": "#1baf7a", "P50": "#2a78d6", "P90": "#eb6834"}
SCENARIO_MARKER = {"P10": "s", "P50": "o", "P90": "^"}
SEQUENTIAL = "cividis"
DIVERGING = "PuOr_r"           # positive (gain) orange, negative (loss) purple, grey zero
ARRIVALS, DEPARTURES = "#c46a0c", "#6a4fb0"
GAP_COLOURS = {"gap": "#d95f02", "matched": "#1b9e77", "supply_only": "#7570b3", "neither": "#f2f2f2"}
CREDIT = ("Model output. Inputs: © Statistische Ämter des Bundes und der Länder 2024; © OpenStreetMap "
          "contributors; Stadt Wolfsburg (2026) dl-de/by-2-0; Statistik der BA")
CREDIT_HAMBURG = ("Hamburg: Roussel, Rolwes & Böhm (2025), Zenodo doi:10.5281/zenodo.14711388, CC BY 4.0; "
                  "raw data Deutsche Bahn Connect (Call a Bike)")
# interactive maps: OpenFreeMap vector style, no API key
MAP_STYLE_URL = "https://tiles.openfreemap.org/styles/positron"
TILE_ATTRIBUTION = ("<a href='https://openfreemap.org'>OpenFreeMap</a> © OpenMapTiles, data © OpenStreetMap "
                    "contributors")


def apply(plt) -> None:
    """Matplotlib defaults from the tokens."""
    plt.rcParams.update({
        "font.family": FONT, "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND,
        "savefig.facecolor": BACKGROUND, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2, "legend.frameon": False,
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8,
    })

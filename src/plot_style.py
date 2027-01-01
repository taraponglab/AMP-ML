"""One figure style for every plot in this repository, and a check that each
saved figure meets print standards.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import FIGURES_DIR

FIGDIR = FIGURES_DIR

DPI = 400
MAX_WIDTH_IN = 7.2
MAX_HEIGHT_IN = 9.5
MIN_POINT_SIZE = 6.0

ACTIVE = "#3B6E9E"
INACTIVE = "#D98880"
BLUE, RED, GREEN, GREY = "#2C5F9E", "#C0504D", "#1BA87E", "#5A5A5A"

BI = {"fontweight": "bold", "fontstyle": "italic"}

PATHOGENS = [("klebsiella", "KP"), ("ecoli", "EC"), ("pseudomonas", "PS")]
SPECIES = {"klebsiella": "K. pneumoniae", "ecoli": "E. coli",
           "pseudomonas": "P. aeruginosa"}


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "savefig.dpi": DPI,
        "figure.dpi": DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, filename, smallest_pt, figdir=None, also_pdf=True, quiet=False):
    figdir = figdir or FIGDIR
    os.makedirs(figdir, exist_ok=True)
    path = os.path.join(figdir, filename)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    if also_pdf:
        fig.savefig(os.path.splitext(path)[0] + ".pdf", bbox_inches="tight")
    plt.close(fig)

    width, height = (d / DPI for d in Image.open(path).size)
    scale = min(1.0, MAX_WIDTH_IN / width)
    effective_pt = smallest_pt * scale

    checks = [
        (width <= MAX_WIDTH_IN + 1e-9,
         f"width {width:.2f} in (limit {MAX_WIDTH_IN})"),
        (height <= MAX_HEIGHT_IN + 1e-9,
         f"height {height:.2f} in (limit {MAX_HEIGHT_IN})"),
        (effective_pt >= MIN_POINT_SIZE - 1e-9,
         f"smallest text {smallest_pt:.1f} pt -> {effective_pt:.1f} pt as "
         f"placed (limit {MIN_POINT_SIZE})"),
    ]
    ok = all(passed for passed, _ in checks)
    if quiet and ok:
        return ok
    print(f"  {filename}")
    for passed, detail in checks:
        print(f"    [{'PASS' if passed else 'FAIL'}] {detail}")
    return ok

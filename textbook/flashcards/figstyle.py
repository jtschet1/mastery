"""Shared look for flashcard figures.

Each chapter's figures/make_figures.py starts with:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "flashcards"))
    from figstyle import plt, save, COLORS

then draws with matplotlib and calls save(fig, "name") for each figure, which
writes figures/name.svg next to the script. Run it from anywhere with the repo's
.venv: .venv/bin/python textbook/hands_on_ml/<chapter>/figures/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colour-blind-safe palette (Okabe-Ito), readable on the white figure background.
COLORS = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
          "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "gray": "#6B7280",
          "ink": "#1F2933"}

plt.rcParams.update({
    "figure.figsize": (6.4, 3.6), "figure.dpi": 100, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#E5E7EB", "grid.linewidth": 0.8, "lines.linewidth": 2,
    "axes.edgecolor": "#9CA3AF", "text.color": COLORS["ink"], "axes.labelcolor": COLORS["ink"],
    "xtick.color": "#4B5563", "ytick.color": "#4B5563", "legend.frameon": False,
    "axes.prop_cycle": plt.cycler(color=[COLORS[c] for c in ("blue", "orange", "green", "red", "purple", "sky")]),
    "svg.fonttype": "none", "font.family": "DejaVu Sans",
})


def save(fig, name):
    """Write figures/<name>.svg beside the calling script and close the figure."""
    out = Path(sys.argv[0]).resolve().parent / f"{name}.svg"
    fig.savefig(out, format="svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", out.name)

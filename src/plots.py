"""One shared plotting style so every figure looks the same on the slides."""
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

from . import config

# Validated categorical palette (fixed order: use slot 1 first, then slot 2, ...).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
GREY = "#898781"
INK = "#0b0b0b"
INK_2 = "#52514e"

# Fixed colour per model, used in every figure.
MODEL_COLORS = {"Prior": GREY, "LogReg": BLUE, "NN": ORANGE}

SLIDE_SIZE = (10, 5.6)  # 16:9-ish, readable when placed on a slide


def use_style():
    plt.rcParams.update({
        "figure.figsize": SLIDE_SIZE,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": INK_2,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "legend.frameon": False,
        "font.size": 12,
    })


def save(fig, name):
    """Save a figure as figures/<name>.png and close it."""
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


use_style()

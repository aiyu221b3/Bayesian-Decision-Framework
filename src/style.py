"""Self-contained plotting palette and Matplotlib helpers."""

from pathlib import Path
import matplotlib.pyplot as plt

COL = {
    "M0": "#7f8c8d",
    "M1": "#2980b9",
    "M2": "#27ae60",
    "M3": "#e67e22",
    "MT": "#8e44ad",
}
RULE = {
    "myopic": "#2980b9",
    "dp": "#27ae60",
    "fixed": "#e67e22",
    "immediate": "#7f8c8d",
}
ACC = "#c0392b"
DARK = "#2c3e50"
GRID = "#bdc3c7"
BG = "#ffffff"


def use():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": DARK,
        "axes.labelcolor": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "grid.color": GRID,
        "grid.alpha": 0.4,
    })


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color=GRID)


def save(fig, path):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


__all__ = [
    "COL",
    "RULE",
    "ACC",
    "DARK",
    "GRID",
    "BG",
    "use",
    "clean",
    "save",
]

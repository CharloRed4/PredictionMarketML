"""Shared figure style: every figure of the poster goes through this module."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (the backend must be chosen before pyplot loads)

from polymarket_ml import config  # noqa: E402

MARKET_COLOR = "#1f4e79"
REFERENCE_COLOR = "#888888"
# Several series on one figure (strategies, models): the model of interest takes the first color.
SERIES_COLORS = ("#c55a11", MARKET_COLOR, "#548235", "#7030a0", "#c00000", "#00838f")

plt.rcParams.update(
    {
        "figure.figsize": (6, 4.5),
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


def save_figure(figure: plt.Figure, name: str) -> None:
    config.FIGURES_DIR.mkdir(exist_ok=True)
    figure.savefig(config.FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)

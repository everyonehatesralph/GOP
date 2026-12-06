"""Shared chart styling (light theme, sized for slides)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render to files; no window needed
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"

# Sentiment is polarity, so it gets a diverging pair (red <-> blue) with a gray middle.
SENTIMENT_COLORS = {"negative": "#e34948", "neutral": "#a3a29c", "positive": "#2a78d6"}

# Categorical slots, used in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

# Sequential blue for magnitude (confusion-matrix counts).
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "text.color": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def ink_on(rgba) -> str:
    """Dark or white text depending on the fill's lightness."""
    r, g, b = rgba[:3]
    return TEXT if (0.299 * r + 0.587 * g + 0.114 * b) > 0.55 else "#ffffff"

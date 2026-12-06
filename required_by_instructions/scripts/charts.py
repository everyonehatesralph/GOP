"""Colors and style shared by all our charts, so they look the same in the slides."""
import matplotlib

matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BACKGROUND = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_LIGHT = "#52514e"
GRID = "#e4e3df"

# One color per sentiment: red = negative, gray = neutral, blue = positive.
SENTIMENT_COLORS = {"negative": "#e34948", "neutral": "#a3a29c", "positive": "#2a78d6"}

# Colors for groups that are not sentiments, used in this order.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

# Light-to-dark blue, used in the confusion matrix (darker = more comments).
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def setup():
    """Apply our chart style. Call this once before drawing any chart."""
    plt.rcParams.update({
        "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND,
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_LIGHT, "text.color": TEXT,
        "xtick.color": TEXT_LIGHT, "ytick.color": TEXT_LIGHT, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def text_color_on(fill_color):
    """Pick dark text for a light fill and white text for a dark fill, so labels stay readable."""
    red, green, blue = fill_color[:3]
    brightness = 0.299 * red + 0.587 * green + 0.114 * blue
    if brightness > 0.55:
        return TEXT
    return "#ffffff"

"""Shared Matplotlib style for all figures of the report.

The figures are printed at the full text width (6.5 in) of the report, so the
figure sizes below are the physical sizes on paper and the font sizes are the
printed font sizes.

Colors: a fixed categorical order (blue, orange, aqua, yellow, magenta) that was
checked for separation under color-vision deficiency.  Because a printed report
may be read in grayscale, every series also gets its own marker and line style,
and every plot with two or more series has a legend.
"""

import logging

import matplotlib

matplotlib.use("Agg")  # no display needed; figures are written to PDF files
import matplotlib.pyplot as plt

# The font subsetter used by the PDF backend logs harmless notes about font
# time stamps for every saved figure; only show its real errors.
logging.getLogger("fontTools").setLevel(logging.ERROR)

# Categorical colors, always assigned in this order (never cycled).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
# Secondary encodings so that series remain distinguishable without color.
MARKERS = ["o", "s", "^", "D", "v"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]

INK = "#0b0b0b"        # primary text and reference lines
INK_MUTED = "#52514e"  # secondary text, theory curves
GRID = "#e4e3df"       # recessive hairline grid

TEXT_WIDTH = 6.5       # width of the text block of the report, in inches


def apply_style():
    """Set the Matplotlib rcParams used by every figure.

    Returns
    -------
    None.  The global ``matplotlib.rcParams`` are modified in place.
    """
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.size": 8,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "lines.markeredgecolor": "white",   # thin white ring keeps markers legible
        "lines.markeredgewidth": 0.5,
        "legend.fontsize": 7,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": GRID,
        "legend.borderpad": 0.3,
        "legend.handlelength": 2.4,
        "legend.labelspacing": 0.25,
        "pdf.fonttype": 42,                 # embed TrueType fonts (text stays text)
    })


def get_series_style(i):
    """Return the plotting keyword arguments of the i-th series.

    Parameters
    ----------
    i : int
        Index of the series (0-based); must be smaller than ``len(COLORS)``.

    Returns
    -------
    dict
        Keyword arguments ``color``, ``marker`` and ``linestyle`` for
        ``Axes.plot``.
    """
    return {"color": COLORS[i], "marker": MARKERS[i], "linestyle": LINESTYLES[i]}


def set_panel_title(ax, label, text):
    """Set a left-aligned title that starts with a bold panel label such as "(a)".

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to title.
    label : str
        Panel label, e.g. "(a)".
    text : str
        Title text that follows the label.

    Returns
    -------
    None.
    """
    ax.set_title(rf"$\mathbf{{{label}}}$ {text}", loc="left")


def save_figure(fig, path):
    """Save a figure as a vector PDF file and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to save.
    path : str
        Output file name (should end in ``.pdf``).

    Returns
    -------
    None.
    """
    fig.savefig(path)
    plt.close(fig)

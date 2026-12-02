"""Publication Matplotlib styling and Okabe-Ito colorblind-safe palette."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

OKABE_ITO_PALETTE: dict[str, str] = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "forest": "#117733",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "indigo": "#332288",
    "olive": "#999933",
    "maroon": "#661100",
    "grey": "#8F8F8F",
}


def apply_publication_style(use_agg: bool = True) -> None:
    """Configure Matplotlib rcParams for crisp AAAI camera-ready vector figures."""
    if use_agg:
        matplotlib.use("Agg")
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    })

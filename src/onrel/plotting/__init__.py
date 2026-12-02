"""Publication plotting helpers and colorblind-safe styles."""

from onrel.plotting.figures import plot_eprocess_trajectories, plot_safety_gain_frontier
from onrel.plotting.style import OKABE_ITO_PALETTE, apply_publication_style

__all__ = [
    "OKABE_ITO_PALETTE",
    "apply_publication_style",
    "plot_eprocess_trajectories",
    "plot_safety_gain_frontier",
]

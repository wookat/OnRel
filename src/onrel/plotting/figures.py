"""Reusable figure-generation routines for safety-gain frontiers and monitors."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from onrel.plotting.style import OKABE_ITO_PALETTE, apply_publication_style


def plot_safety_gain_frontier(
    method_points: list[tuple[str, tuple[float, float, float], str, str, tuple[int, int] | None]],
    output_path: str | Path,
) -> Path:
    """Render the main safety-gain frontier with zoom inset (Figure 3 of the paper).

    Args:
        method_points: List of ``(label, (clean_ratio, mean_worst_ratio, global_worst_ratio),
            hex_color, marker, main_label_offset)`` entries.
        output_path: Target PDF/PNG path.
    """
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.axhspan(0.9, 1.0, color=OKABE_ITO_PALETTE["green"], alpha=0.07, zorder=0)
    ax.axhline(1.0, color="black", lw=0.7, ls="--", zorder=1)
    ax.text(1.098, 0.998, "endogenous reference", fontsize=6.4, color="0.3", ha="right", va="top")

    for name, (clean_r, worst_r, global_w), color, marker, offset in method_points:
        ax.scatter(clean_r, worst_r, s=26, color=color, marker=marker, zorder=3, edgecolor="white", linewidth=0.5)
        if offset is not None:
            dx, dy = offset
            ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
            ax.annotate(name, (clean_r, worst_r), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=color, ha=ha)
            if global_w > 1.35:
                gdy = dy + 8 if dy >= 0 else dy - 7
                ax.annotate(
                    f"global worst {global_w:.2f}$\\times$",
                    (clean_r, worst_r),
                    xytext=(dx, gdy),
                    textcoords="offset points",
                    fontsize=6.2,
                    color=color,
                    ha=ha,
                )

    ax.set_xlim(0.80, 1.105)
    ax.set_ylim(0.925, 1.34)
    ax.grid(True, ls=":", lw=0.4, color="0.8", zorder=0)

    x0, x1, y0, y1 = 0.852, 0.912, 0.978, 1.012
    inset = ax.inset_axes([0.40, 0.42, 0.50, 0.55])
    inset.axhspan(y0, 1.0, color=OKABE_ITO_PALETTE["green"], alpha=0.07, zorder=0)
    inset.axhline(1.0, color="black", lw=0.6, ls="--", zorder=1)
    inset_offsets = {
        "Fixed-Share": (4, 3, "left"),
        "OneNet-EGD": (1, 16, "left"),
        "Imp-gate": (4, 3, "left"),
        "Ratio": (7, 6, "left"),
        "Projected-OGD": (-4, -17, "left"),
        "Instance": (9, 7, "left"),
        "Hybrid": (27, -6, "left"),
    }
    for name, (clean_r, worst_r, _), color, marker, _ in method_points:
        if not (x0 < clean_r < x1 and y0 < worst_r < y1):
            continue
        inset.scatter(clean_r, worst_r, s=22, color=color, marker=marker, zorder=3, edgecolor="white", linewidth=0.5)
        dx, dy, ha = inset_offsets.get(name, (5, 5, "left"))
        inset.annotate(
            name,
            (clean_r, worst_r),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.8,
            color=color,
            ha=ha,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.35, "shrinkA": 0, "shrinkB": 2},
        )

    inset.set_xlim(x0, x1)
    inset.set_ylim(y0, y1)
    inset.tick_params(labelsize=5.4, width=0.4, length=1.5, pad=1)
    inset.grid(True, ls=":", lw=0.3, color="0.85", zorder=0)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_color("0.4")
    ax.indicate_inset_zoom(inset, edgecolor="0.4", lw=0.5, alpha=0.8)
    ax.text(0.872, 0.955, "safe & gains retained", fontsize=6.4, color=OKABE_ITO_PALETTE["green"], ha="center", va="center", style="italic")
    ax.set_xlabel("Clean MSE / endogenous reference  (lower = more gain)")
    ax.set_ylabel("Mean worst-case MSE / reference\n(lower = safer)")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_eprocess_trajectories(
    trajectories: dict[str, np.ndarray],
    alpha: float,
    output_path: str | Path,
) -> Path:
    """Plot log e-value trajectories against the Ville rejection threshold log(1/alpha)."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    threshold = float(np.log(1.0 / alpha))
    ax.axhline(threshold, color=OKABE_ITO_PALETTE["vermilion"], ls="--", lw=0.8, label=f"$\\log(1/\\alpha)$, $\\alpha={alpha}$")
    for label, log_e in trajectories.items():
        ax.plot(np.arange(len(log_e)), log_e, lw=1.0, label=label)
    ax.set_xlabel("Matured forecast origin")
    ax.set_ylabel("Log mixture e-value $\\log E_t$")
    ax.legend(frameon=False)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out

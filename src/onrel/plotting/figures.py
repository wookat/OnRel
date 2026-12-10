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
    colwidth_in = (7.0 - 0.375) / 2.0  # 3.3125 in (exact AAAI column width)
    fig, ax = plt.subplots(figsize=(colwidth_in, 2.50))
    fig.subplots_adjust(left=0.188, right=0.978, bottom=0.182, top=0.982)
    ax.axhspan(0.920, 1.0, color=OKABE_ITO_PALETTE["green"], alpha=0.075, zorder=0)
    ax.axhline(1.0, color="#111111", lw=1.0, ls="--", zorder=2)
    ax.text(1.106, 0.991, "endogenous reference", fontsize=7.6, color="#222222", ha="right", va="top")

    for name, (clean_r, worst_r, global_w), color, marker, offset in method_points:
        ax.scatter(clean_r, worst_r, s=32, color=color, marker=marker, zorder=4, edgecolor="#111111", linewidth=0.65)
        if offset is not None:
            dx, dy = offset
            ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
            label_text = f"{name}\nglobal worst {global_w:.2f}\u00d7" if global_w > 1.35 else name
            ax.annotate(label_text, (clean_r, worst_r), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color="#111111", ha=ha)

    ax.set_xlim(0.785, 1.112)
    ax.set_ylim(0.925, 1.348)
    ax.grid(True, ls=":", lw=0.5, color="0.78", zorder=0)

    x0, x1, y0, y1 = 0.852, 0.910, 0.977, 1.011
    inset = ax.inset_axes([0.502, 0.518, 0.483, 0.468])
    inset.set_facecolor("white")
    inset.axhspan(y0, 1.0, color=OKABE_ITO_PALETTE["green"], alpha=0.075, zorder=0)
    inset.axhline(1.0, color="#111111", lw=0.85, ls="--", zorder=2)
    inset_coords = {
        "Fixed-Share": ((0.8696, 1.0052), "left", "center", False),
        "OneNet-EGD": ((0.8534, 0.9958), "left", "bottom", True),
        "Instance": ((0.8682, 0.9930), "left", "center", True),
        "Imp-gate": ((0.8958, 0.9962), "center", "bottom", False),
        "Projected-OGD": ((0.8534, 0.9798), "left", "center", True),
        "Hybrid": ((0.8748, 0.9882), "left", "center", True),
        "Ratio": ((0.8902, 0.9840), "left", "center", True),
    }
    for name, (clean_r, worst_r, _), color, marker, _ in method_points:
        if not (x0 < clean_r < x1 and y0 < worst_r < y1):
            continue
        inset.scatter(clean_r, worst_r, s=30, color=color, marker=marker, zorder=4, edgecolor="#111111", linewidth=0.65)
        txy, ha, va, leader = inset_coords.get(name, ((clean_r + 0.002, worst_r + 0.001), "left", "bottom", False))
        arrow = {"arrowstyle": "-", "color": "#333333", "lw": 0.55, "shrinkA": 1.2, "shrinkB": 2.8} if leader else None
        inset.annotate(
            name,
            (clean_r, worst_r),
            xytext=txy,
            textcoords="data",
            fontsize=7.6,
            color="#111111",
            ha=ha,
            va=va,
            arrowprops=arrow,
            zorder=6,
        )

    inset.set_xlim(x0, x1)
    inset.set_ylim(y0, y1)
    inset.set_xticks([0.86, 0.88, 0.90])
    inset.set_yticks([0.98, 0.99, 1.00, 1.01])
    inset.tick_params(labelsize=7.6, width=0.6, length=2.2, pad=1.8, colors="#111111")
    inset.grid(True, ls=":", lw=0.4, color="0.82", zorder=0)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.75)
        spine.set_color("#333333")
    ax.indicate_inset_zoom(inset, edgecolor="#555555", lw=0.60, alpha=0.80)
    ax.text(0.858, 0.946, "safe & gains retained", fontsize=7.6, color="#0B5D3B", ha="center", va="center", style="italic")
    ax.set_xlabel("Clean MSE / endogenous reference (lower = more gain)", fontsize=7.9, x=0.44)
    ax.set_ylabel("Mean worst-case MSE / reference\n(lower = safer)", fontsize=8.1)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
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

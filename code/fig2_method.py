"""Build Figure 2 with TikZ structure and measured Matplotlib traces.

The figure deliberately separates:

* schematic structure, typography, arrows, and formulas (TikZ); and
* measured time-series traces from the DE mechanism experiment (Matplotlib).

The input panel uses the complete 168-step target history and both 24-step
clean/corrupted covariate channels stored in ``DE_example_window.json``.
The feedback panel overlays the measured scalar-gate trace with its frozen
500-step moving average from ``DE_mlp_gate_trace.json``.

Run from any directory:

    python paper-a/paper/fig2_method.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "results_mech"
if not DATA_DIR.is_dir():
    DATA_DIR = HERE / "fig2_data"
EXAMPLE_PATH = DATA_DIR / "DE_example_window.json"
TRACE_PATH = DATA_DIR / "DE_mlp_gate_trace.json"

NAVY = "#2F477A"
BLUE = "#4F6FA3"
GREEN = "#4C8064"
ORANGE = "#B85C24"
GRAY = "#8A8F98"
AXIS = "#4B4F55"
EXPECTED_HISTORY = 168
EXPECTED_HORIZON = 24
EXPECTED_CHANNELS = 2


def configure_matplotlib() -> None:
    """Use the same NewTX/Times typography as the TikZ master."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "TeX Gyre Termes",
                "Times New Roman",
                "Nimbus Roman",
                "Liberation Serif",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": r"\usepackage{newtxtext,newtxmath}",
            "font.size": 7.0,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.50,
            "xtick.major.size": 2.1,
            "ytick.major.width": 0.50,
            "ytick.major.size": 2.1,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.transparent": True,
        }
    )


def style_trace_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.tick_params(
        axis="both",
        colors=AXIS,
        labelsize=6.8,
        pad=1.2,
        direction="out",
    )
    ax.set_yticks([])
    ax.margins(x=0.0, y=0.10)


def validate_evidence(
    example: dict[str, object], trace: dict[str, object]
) -> None:
    """Fail loudly if the frozen evidence no longer matches Figure 2."""
    history = np.asarray(example["hist"], dtype=float)
    clean = np.asarray(example["cov_clean"], dtype=float)
    corrupted = np.asarray(example["cov_corr"], dtype=float)
    gate = np.asarray(trace["gate"], dtype=float)
    regimes = np.asarray(trace["corrupted"], dtype=int)

    if history.shape != (EXPECTED_HISTORY,):
        raise ValueError(f"expected 168 history points, got {history.shape}")
    expected_cov_shape = (EXPECTED_HORIZON, EXPECTED_CHANNELS)
    if clean.shape != expected_cov_shape or corrupted.shape != expected_cov_shape:
        raise ValueError(
            "expected clean/corrupted covariates with shape "
            f"{expected_cov_shape}, got {clean.shape} and {corrupted.shape}"
        )
    if gate.ndim != 1 or gate.shape != regimes.shape:
        raise ValueError(
            f"gate/regime lengths differ: {gate.shape} versus {regimes.shape}"
        )
    for name, values in {
        "history": history,
        "clean covariates": clean,
        "corrupted covariates": corrupted,
        "gate": gate,
    }.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite values")
    if not (np.any(regimes == 0) and np.any(regimes == 1)):
        raise ValueError("gate trace must contain clean and corrupted regimes")


def save_input_panel(example: dict[str, object]) -> None:
    """Render the complete measured input window, without invented waves."""
    history = np.asarray(example["hist"], dtype=float)
    clean = np.asarray(example["cov_clean"], dtype=float)
    corrupted = np.asarray(example["cov_corr"], dtype=float)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(3.25, 2.18),
        gridspec_kw={"height_ratios": [1.0, 0.78, 0.78], "hspace": 0.34},
    )

    hx = np.arange(-history.size + 1, 1)
    axes[0].plot(hx, history, color=BLUE, linewidth=1.05)
    axes[0].set_xlim(hx[0], hx[-1])
    axes[0].set_xticks([hx[0], hx[-1]])
    axes[0].set_xticklabels([r"$t-L+1$", r"$t$"])
    axes[0].set_ylabel(r"$y$", rotation=0, labelpad=5.0, color=AXIS)
    style_trace_axis(axes[0])

    horizon = np.arange(1, clean.shape[0] + 1)
    for channel, ax in enumerate(axes[1:]):
        ax.plot(
            horizon,
            clean[:, channel],
            color=GREEN,
            linewidth=0.85,
            marker="o",
            markersize=2.1,
            markerfacecolor="white",
            markeredgecolor=GREEN,
            markeredgewidth=0.55,
        )
        ax.plot(
            horizon,
            corrupted[:, channel],
            color=ORANGE,
            linewidth=0.85,
            marker="x",
            markersize=2.4,
            markeredgewidth=0.55,
        )
        ax.set_xlim(1, clean.shape[0])
        ax.set_ylabel(
            rf"$c_{channel + 1}$",
            rotation=0,
            labelpad=5.0,
            color=AXIS,
        )
        style_trace_axis(ax)

    axes[1].set_xticks([])
    axes[2].set_xticks([1, clean.shape[0]])
    axes[2].set_xticklabels([r"$1$", r"$H$"])
    axes[2].set_xlabel("forecast step", fontsize=6.8, color=AXIS, labelpad=-1)

    fig.subplots_adjust(left=0.10, right=0.995, top=0.995, bottom=0.12)
    fig.savefig(HERE / "fig2_inputs.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def measured_gate_trace(
    trace: dict[str, object], window: int = 500
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    gate = np.asarray(trace["gate"], dtype=float)
    corrupted = np.asarray(trace["corrupted"], dtype=int)
    kernel = np.ones(window, dtype=float) / window
    smoothed = np.convolve(gate, kernel, mode="same")

    # Drop convolution edge regions; no experimental samples are fabricated.
    raw = gate[window:-window]
    smoothed = smoothed[window:-window]
    corrupted = corrupted[window:-window]
    onset = int(corrupted.argmax())
    end = len(corrupted) - 1 - int(corrupted[::-1].argmax())
    return raw, smoothed, corrupted, onset, end


def save_gate_trace(
    trace: dict[str, object],
) -> tuple[float, float]:
    raw, smoothed, _, onset, end = measured_gate_trace(trace)
    x = np.linspace(0.0, 1.0, raw.size)
    raw_keep = np.unique(
        np.linspace(0, raw.size - 1, 700).round().astype(int)
    )
    smooth_keep = np.unique(
        np.linspace(0, smoothed.size - 1, 420).round().astype(int)
    )

    fig, ax = plt.subplots(figsize=(6.08, 1.55))
    ax.plot(
        x[raw_keep],
        raw[raw_keep],
        color=GRAY,
        linewidth=0.55,
        alpha=0.78,
    )
    ax.plot(
        x[smooth_keep],
        smoothed[smooth_keep],
        color=NAVY,
        linewidth=1.35,
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(HERE / "fig2_gate_trace.pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)

    denominator = raw.size - 1
    return onset / denominator, end / denominator


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_tikz_macros(onset: float, end: float) -> None:
    body = (
        "% Generated from frozen DE mechanism evidence by fig2_method.py.\n"
        f"\\def\\FigCorrStart{{{onset:.6f}}}\n"
        f"\\def\\FigCorrEnd{{{end:.6f}}}\n"
        f"\\def\\FigInputHash{{{sha256(EXAMPLE_PATH)[:12]}}}\n"
        f"\\def\\FigGateHash{{{sha256(TRACE_PATH)[:12]}}}\n"
    )
    (HERE / "fig2_data_macros.tex").write_text(body, encoding="utf-8")


def build_tikz_pdf() -> None:
    subprocess.run(
        [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-jobname=fig_method",
            "fig_method_tikz.tex",
        ],
        cwd=HERE,
        check=True,
    )
    subprocess.run(
        [
            "pdftocairo",
            "-svg",
            str(HERE / "fig_method.pdf"),
            str(HERE / "fig_method.svg"),
        ],
        cwd=HERE,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the measured-data TikZ Figure 2."
    )
    parser.add_argument(
        "--assets-only",
        action="store_true",
        help="generate measured vector traces without compiling TikZ",
    )
    args = parser.parse_args()

    configure_matplotlib()
    example = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    trace = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    validate_evidence(example, trace)
    save_input_panel(example)
    onset, end = save_gate_trace(trace)
    write_tikz_macros(onset, end)

    if not args.assets_only:
        build_tikz_pdf()
        print(f"wrote {HERE / 'fig_method.pdf'}")
        print(f"wrote {HERE / 'fig_method.svg'}")


if __name__ == "__main__":
    main()

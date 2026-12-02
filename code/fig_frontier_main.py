"""Safety-gain frontier for the main paper: all full-grid defenses."""
import json, glob
import numpy as np
from collections import defaultdict
import style_fonts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def stats(dirn, methods):
    agg = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(dirn + "/*.json"):
        if int(f.split("_s")[-1].split(".")[0]) > 2:
            continue
        d = json.load(open(f))
        for c, v in d["grid"].items():
            agg[(d["market"], d["backbone"])][c].append(v)
    out = {}
    for m in methods:
        cg, wc = [], []
        for cell, gr in agg.items():
            cg.append(np.mean([x[m] / x["endo"] for x in gr["none_0.0"]]))
            wc.append(max(np.mean([x[m] / x["endo"] for x in v])
                          for c, v in gr.items() if c != "none_0.0"))
        out[m] = (float(np.mean(cg)), float(np.mean(wc)), float(max(wc)))
    return out


s2 = stats("results2", ["exodrop", "r1", "r2v2", "r5"])
s7 = stats("results7", ["tafas", "proceed"])
s12 = stats("results12", ["fs", "imp_gate", "imp_ff"])
son = stats("results_onenet", ["onenet"]); sog = stats("results_ogd", ["ogd"])

# (name, stats, color, marker, main-axes label offset or None -> inset only)
pts = [
    ("ExoDrop",      s2["exodrop"],  "#0072B2", "o", (-7, 2)),
    ("TAFAS-lite",   s7["tafas"],    "#56B4E9", "s", (7, 3)),
    ("PROCEED-lite", s7["proceed"],  "#8f8f8f", "D", (0, -11)),
    ("Fixed-Share",  s12["fs"],      "#CC79A7", "P", None),
    ("OneNet-EGD",   son["onenet"],  "#332288", "d", None),
    ("Projected-OGD", sog["ogd"], "#117733", "h", (7, -5)),
    ("Imp-gate",     s12["imp_gate"],"#999933", "X", None),
    ("Imp-FF",       s12["imp_ff"],  "#661100", "*", (0, -10)),
    ("Ratio", s2["r1"],    "#E69F00", "o", None),
    ("Instance", s2["r2v2"],  "#009E73", "^", None),
    ("Hybrid", s2["r5"],    "#D55E00", "v", None),
]

fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.axhspan(0.9, 1.0, color="#009E73", alpha=0.07, zorder=0)
ax.axhline(1.0, color="k", lw=0.7, ls="--", zorder=1)
ax.text(1.098, 0.998, "endogenous reference", fontsize=6.4, color="0.3",
        ha="right", va="top")
for name, (cg, wc, gw), col, mk, off in pts:
    ax.scatter(cg, wc, s=26, color=col, marker=mk, zorder=3,
               edgecolor="white", linewidth=0.5)
    if off is not None:
        dx, dy = off
        ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
        ax.annotate(name, (cg, wc), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.8, color=col, ha=ha)
        if gw > 1.35:
            gdy = dy + 8 if dy >= 0 else dy - 7
            ax.annotate(f"global worst {gw:.2f}$\\times$", (cg, wc),
                        xytext=(dx, gdy), textcoords="offset points",
                        fontsize=6.2, color=col, ha=ha)
ax.set_xlim(0.80, 1.105)
ax.set_ylim(0.925, 1.34)
ax.grid(True, ls=":", lw=0.4, color="0.8", zorder=0)

# zoom inset for the crowded near-floor cluster
X0, X1, Y0, Y1 = 0.852, 0.912, 0.978, 1.012
axi = ax.inset_axes([0.40, 0.42, 0.50, 0.55])
axi.axhspan(Y0, 1.0, color="#009E73", alpha=0.07, zorder=0)
axi.axhline(1.0, color="k", lw=0.6, ls="--", zorder=1)
lab = {
    "Fixed-Share":     (2, 4, "left"),
    "OneNet-EGD":      (-4, 9, "right"),
    "Imp-gate":        (4, 3, "left"),
    "Ratio": (8, 7, "left"),
    "Projected-OGD": (5, -10, "left"),
    "Instance": (8, 11, "left"),
    "Hybrid": (-5, -11, "right"),
}
for name, (cg, wc, gw), col, mk, off in pts:
    if not (X0 < cg < X1 and Y0 < wc < Y1):
        continue
    axi.scatter(cg, wc, s=22, color=col, marker=mk, zorder=3,
                edgecolor="white", linewidth=0.5)
    dx, dy, ha = lab[name]
    axi.annotate(name, (cg, wc), xytext=(dx, dy),
                 textcoords="offset points", fontsize=5.8, color=col, ha=ha,
                 arrowprops={"arrowstyle": "-", "color": col, "lw": 0.35,
                             "shrinkA": 0, "shrinkB": 2})
axi.set_xlim(X0, X1)
axi.set_ylim(Y0, Y1)
axi.tick_params(labelsize=5.4, width=0.4, length=1.5, pad=1)
axi.grid(True, ls=":", lw=0.3, color="0.85", zorder=0)
for sp in axi.spines.values():
    sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("0.4")
ax.indicate_inset_zoom(axi, edgecolor="0.4", lw=0.5, alpha=0.8)
ax.text(0.872, 0.955, "safe & gains retained", fontsize=6.4,
        color="#009E73", ha="center", va="center", style="italic")
ax.set_xlabel("Clean MSE / endogenous reference  (lower = more gain)")
ax.set_ylabel("Mean worst-case MSE / floor\n(lower = safer)")
fig.savefig("paper/fig_frontier_main.pdf", bbox_inches="tight")
fig.savefig("figs/fig_frontier_main.pdf", bbox_inches="tight")
print("ok", {k: tuple(round(x, 3) for x in v)
             for k, v in {**s2, **s7, **s12, **son}.items()})

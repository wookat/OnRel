"""Restyled safety-gain frontier for the technical appendix."""
import json, glob
import numpy as np
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "legend.fontsize": 6,
    "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

def stats(dirn, methods):
    agg = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(dirn + "/*.json"):
        d = json.load(open(f))
        for c, v in d["grid"].items():
            agg[(d["market"], d["backbone"])][c].append(v)
    out = {}
    for m in methods:
        cg, wc = [], []
        for cell, gr in agg.items():
            endo = {c: np.mean([x["endo"] for x in v]) for c, v in gr.items()}
            cg.append(np.mean([x[m] for x in gr["none_0.0"]]) / endo["none_0.0"])
            wc.append(max(np.mean([x[m] for x in v]) / endo[c]
                          for c, v in gr.items() if c != "none_0.0"))
        out[m] = (float(np.mean(cg)), float(np.mean(wc)), float(max(wc)))
    return out

s2 = stats("results2", ["exodrop", "r1", "r2v2", "r5"])
s7 = stats("results7", ["tafas", "proceed"])

pts = [
    ("ExoDropout",   s2["exodrop"], "#0072B2", "o", (8, 4)),
    ("TAFAS-lite",   s7["tafas"],   "#56B4E9", "s", (8, 4)),
    ("PROCEED-lite", s7["proceed"], "#8f8f8f", "D", (8, 4)),
    ("Ours (safe)",     s2["r1"],   "#E69F00", "o", (10, 3)),
    ("Ours (gain)",     s2["r2v2"], "#009E73", "^", (-6, 7)),
    ("Ours (balanced)", s2["r5"],   "#D55E00", "v", (-10, -11)),
]

fig, ax = plt.subplots(figsize=(3.4, 2.3))
ax.axhspan(0.9, 1.0, color="#009E73", alpha=0.07, zorder=0)
ax.axhline(1.0, color="k", lw=0.7, ls="--", zorder=1)
ax.text(1.005, 0.995, "endogenous reference", fontsize=5.6, color="0.3",
        ha="right", va="top")
ax.text(0.955, 0.955, "safe & gains retained", fontsize=5.6,
        color="#009E73", ha="center", va="center", style="italic")
for name, (cg, wc, gw), col, mk, (dx, dy) in pts:
    ax.scatter(cg, wc, s=26, color=col, marker=mk, zorder=3,
               edgecolor="white", linewidth=0.5)
    ha = "left" if dx > 0 else "right"
    ax.annotate(name, (cg, wc), xytext=(dx, dy),
                textcoords="offset points", fontsize=6, color=col, ha=ha)
    if gw > 1.35:  # off-scale global worst for dropout
        ax.annotate(f"global worst {gw:.2f}$\\times$", (cg, wc),
                    xytext=(dx, dy + 8), textcoords="offset points",
                    fontsize=5.4, color=col, ha=ha)
ax.set_xlim(0.82, 1.005)
ax.set_ylim(0.94, 1.34)
ax.grid(True, ls=":", lw=0.4, color="0.8", zorder=0)
ax.set_xlabel("Clean MSE / endogenous reference  (lower = more gain)")
ax.set_ylabel("Mean worst-case MSE / floor\n(lower = safer)")
fig.savefig("paper/fig_frontier.pdf", bbox_inches="tight")
fig.savefig("figs/fig_frontier.pdf", bbox_inches="tight")
print("ok", {k: tuple(round(x, 3) for x in v) for k, v in {**s2, **s7}.items()})

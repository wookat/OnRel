"""Restyled forecast-error replay severity sweep for the technical appendix."""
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

agg = defaultdict(lambda: defaultdict(list))
for f in glob.glob("results3/*.json"):
    d = json.load(open(f))
    for c, v in d["grid"].items():
        agg[(d["market"], d["backbone"])][c].append(v)

sev = [0.0, 0.5, 1.0, 2.0]
keys = ["none_0.0", "fcerr_0.5", "fcerr_1.0", "fcerr_2.0"]
STY = {
    "exodrop": ("ExoDropout", "#0072B2", "o", 1.0),
    "r1":      ("Ratio-Hard", "#E69F00", "o", 1.3),
    "r2v2":    ("Instance-Gate", "#009E73", "^", 1.0),
    "r5":      ("Hybrid-Hard", "#D55E00", "v", 1.0),
}

fig, ax = plt.subplots(figsize=(3.4, 2.2))
for m, (lbl, col, mk, lw) in STY.items():
    ys = []
    for kk in keys:
        num = np.mean([np.mean([x[m] for x in agg[cell][kk]]) for cell in agg])
        den = np.mean([np.mean([x["endo"] for x in agg[cell][kk]]) for cell in agg])
        ys.append(num / den)
    ax.plot(sev, ys, marker=mk, ms=3.2, lw=lw, color=col, label=lbl,
            markeredgecolor="white", markeredgewidth=0.4)
ax.axhline(1.0, color="k", lw=0.7, ls="--")
ax.text(0.02, 1.006, "endogenous reference", fontsize=5.6, color="0.3", va="bottom")
ax.grid(True, ls=":", lw=0.4, color="0.8")
ax.set_xticks(sev)
ax.set_xlabel("forecast-error replay severity")
ax.set_ylabel("MSE / endogenous reference")
ax.legend(frameon=False, loc="upper left", handlelength=1.6)
fig.savefig("paper/fig_fcerr.pdf", bbox_inches="tight")
fig.savefig("figs/fig_fcerr.pdf", bbox_inches="tight")
print("ok")

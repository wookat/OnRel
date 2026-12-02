"""Chronos-floor experiment: per-market clean/worst bars for the appendix."""
import json, glob
import numpy as np
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.2, "legend.fontsize": 6,
    "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

d = defaultdict(lambda: defaultdict(list))
for fp in sorted(glob.glob("results_chronos_a/*_chronos_s*.json")):
    mk = fp.split("/")[-1].split("_")[0]
    r = json.load(open(fp))
    for corr, v in r.items():
        d[mk][corr].append((v["exodrop"] / v["endo"], v["r1"] / v["endo"]))

markets = ["NP", "PJM", "BE", "FR", "DE"]
drop_clean, drop_worst, ours_clean, ours_worst = [], [], [], []
for mk in markets:
    means = {c: np.array(v).mean(0) for c, v in d[mk].items()}
    drop_clean.append(means["none_0.0"][0])
    ours_clean.append(means["none_0.0"][1])
    drop_worst.append(max(a[0] for c, a in means.items() if c != "none_0.0"))
    ours_worst.append(max(a[1] for c, a in means.items() if c != "none_0.0"))

x = np.arange(len(markets))
w = 0.2
fig, ax = plt.subplots(figsize=(3.4, 2.0))
ax.bar(x - 1.5 * w, drop_clean, w, color="#9ecae1", label="ExoDrop clean")
ax.bar(x - 0.5 * w, drop_worst, w, color="#0072B2", label="ExoDrop worst")
ax.bar(x + 0.5 * w, ours_clean, w, color="#fdd49e", label="Ratio-Hard clean")
ax.bar(x + 1.5 * w, ours_worst, w, color="#E69F00", label="Ratio-Hard worst")
ax.axhline(1.0, color="k", lw=0.7, ls="--", zorder=4)
ax.text(4.45, 1.03, "Chronos floor", fontsize=5.6, color="0.3", ha="right")
ax.set_xticks(x)
ax.set_xticklabels(markets)
ax.set_ylabel("MSE / Chronos floor")
ax.set_ylim(0, 2.8)
ax.annotate(f"{drop_worst[1]:.2f}", (x[1] - 0.3 * w, drop_worst[1] - 0.12),
            ha="left", fontsize=5.6, color="#0072B2")
ax.grid(True, axis="y", ls=":", lw=0.4, color="0.8", zorder=0)
ax.legend(ncol=2, frameon=False, loc="upper left", handlelength=1.2,
          columnspacing=0.9)
fig.savefig("paper/fig_chronos.pdf", bbox_inches="tight")
fig.savefig("figs/fig_chronos.pdf", bbox_inches="tight")
print("ok", [round(v, 3) for v in drop_worst], [round(v, 3) for v in ours_worst])

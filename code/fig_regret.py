"""Figure: cumulative regret of the idealized interleaved delayed-EWA gate,
normalized by the Proposition bound 8 B^2 (D+1) ln(M+1). One line per
corruption regime (median over the 5 EPF markets, shaded min-max band)."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"none_0.0": "#009E73", "noise_1.0": "#0072B2",
       "stale_1.0": "#D55E00", "stale_0.5": "#E69F00"}
LAB = {"none_0.0": "clean", "noise_1.0": "noise $1.0$",
       "stale_1.0": "stale $1.0$", "stale_0.5": "stale $0.5$"}

recs = [json.load(open(f)) for f in sorted(glob.glob("results_regret/*.json"))]
bound = recs[0]["bound"]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for key in ["none_0.0", "noise_1.0", "stale_1.0", "stale_0.5"]:
    ys = np.array([r["regret_curve"] for r in recs
                   if f'{r["mode"]}_{r["strength"]}' == key]) / bound
    x = np.arange(ys.shape[1]) * 10
    ax.fill_between(x, ys.min(0), ys.max(0), color=COL[key], alpha=0.18, lw=0)
    ax.plot(x, np.median(ys, 0), color=COL[key], lw=1.6, label=LAB[key])
ax.axhline(1.0, color="k", ls="--", lw=1.2)
ax.text(200, 1.035, "theoretical bound", fontsize=8)
ax.set_xlabel("round $t$")
ax.set_ylabel("cum. regret / bound")
ax.set_xlim(0, 10461)
ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.legend(fontsize=8, frameon=False, loc="center left", handlelength=1.4)
fig.tight_layout(pad=0.3)
fig.savefig("fig_regret.pdf", bbox_inches="tight")
mx = max(r["final_regret"] for r in recs)
print("max final regret = %.1f%% of bound" % (100 * mx / bound))

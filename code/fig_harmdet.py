"""Harm vs. detectability scatter (appendix): x = detector flag rate
(results10), y = clean-trained covariate-branch harm ratio (results/, 'cov'),
one point per (market, corruption), MLP, seeds averaged."""
import glob, json
import numpy as np
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

flag = defaultdict(list)
for f in glob.glob("results10/*_mlp_s*.json"):
    d = json.load(open(f))
    for c, v in d["grid"].items():
        flag[(d["market"], c)].append(v["flag_rate"])

harm = defaultdict(list)
for f in glob.glob("results/*_mlp_s*.json"):
    d = json.load(open(f))
    for c, v in d["grid"].items():
        harm[(d["market"], c)].append(v["cov"] / v["endo"])

FAM = {"missing": ("#0072B2", "o"), "noise": ("#E69F00", "s"),
       "stale": ("#D55E00", "^"), "lag": ("#009E73", "D"),
       "none": ("0.55", "x")}

fig, ax = plt.subplots(figsize=(3.3, 2.2))
seen = set()
for key in sorted(flag):
    if key not in harm:
        continue
    fam = key[1].split("_")[0]
    col, mk = FAM[fam]
    lb = None
    if fam not in seen:
        seen.add(fam); lb = fam if fam != "none" else "clean"
    ax.scatter(np.mean(flag[key]), np.mean(harm[key]), s=16, color=col,
               marker=mk, label=lb, zorder=3,
               edgecolor="white", linewidth=0.4)
ax.axhline(1.0, color="k", lw=0.6, ls="--")
ax.set_xlabel("detector flag rate (detectability)")
ax.set_ylabel("cov.-branch MSE / floor (harm)")
ax.legend(fontsize=6, frameon=False, ncol=2, handletextpad=0.2,
          columnspacing=0.8, loc="upper left")
ax.grid(True, ls=":", lw=0.4, color="0.85", zorder=0)
fig.savefig("paper/fig_harmdet.pdf", bbox_inches="tight")
fig.savefig("figs/fig_harmdet.pdf", bbox_inches="tight")
xs = [(k, round(np.mean(flag[k]), 2), round(np.mean(harm[k]), 2))
      for k in flag if k in harm]
lo_hi = [t for t in xs if t[1] < 0.5 and t[2] > 1.1]
print("low-detect high-harm points:", lo_hi[:8])

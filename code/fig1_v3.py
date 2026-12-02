"""Fig 1 v3: three-panel worst-case heatmap adding the clean-trained covariate
branch (key 'cov', from results/, identical endo/exodrop lineage as results2/)."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
MK = ["NP", "PJM", "BE", "FR", "DE"]
BB = ["linear", "mlp", "tide"]
BBL = ["Lin", "MLP", "TiDE"]

def load(d):
    agg = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(d + "/*.json"):
        r = json.load(open(f))
        for c, e in r["grid"].items():
            agg[(r["market"], r["backbone"])][c].append(e)
    return agg

agg1, agg2 = load("results"), load("results2")

def worst(agg, cell, m):
    endo = {c: np.mean([x["endo"] for x in v]) for c, v in agg[cell].items()}
    return max(np.mean([x[m] for x in v]) / endo[c]
               for c, v in agg[cell].items() if c != "none_0.0")

M = {}
M["cov"] = np.array([[worst(agg1, (mk, bb), "cov") for bb in BB] for mk in MK])
M["exodrop"] = np.array([[worst(agg2, (mk, bb), "exodrop") for bb in BB] for mk in MK])
M["r1"] = np.array([[worst(agg2, (mk, bb), "r1") for bb in BB] for mk in MK])
print({m: round(M[m].max(), 3) for m in M})

fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.72))
vmin, vmax = 0.9, max(M["cov"].max(), M["exodrop"].max())
titles = ["Cov. branch (clean)", "ExoDropout", "Ours-S (gate)"]
for i, (ax, m, title) in enumerate(zip(axes, ["cov", "exodrop", "r1"], titles)):
    im = ax.imshow(M[m], cmap="RdYlBu_r", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(BBL, fontsize=6)
    ax.set_yticks(range(5))
    ax.set_yticklabels(MK if i == 0 else [""] * 5, fontsize=6)
    ax.set_title(title, fontsize=5.9)
    for r in range(5):
        for c in range(3):
            v = M[m][r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                    color="white" if (v > 1.8 or v < 1.05) else "black")
cb = fig.colorbar(im, ax=axes, fraction=0.045, pad=0.03)
cb.set_label("worst corrupted-cell MSE / endo floor", fontsize=5.6)
cb.ax.tick_params(labelsize=5.6)
fig.savefig("fig_worstcase.pdf", bbox_inches="tight")
print("ok")

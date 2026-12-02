"""Fig 1 v2: paired heatmaps of worst-case seed-averaged degradation (no clipping, self-explanatory)."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
MK = ["NP", "PJM", "BE", "FR", "DE"]
BB = ["linear", "mlp", "tide"]
BBL = ["Linear", "MLP", "TiDE"]

agg = defaultdict(lambda: defaultdict(list))
for f in glob.glob("results2/*.json"):
    r = json.load(open(f))
    for c, e in r["grid"].items():
        agg[(r["market"], r["backbone"])][c].append(e)

def worst(cell, m):
    endo = {c: np.mean([x["endo"] for x in v]) for c, v in agg[cell].items()}
    return max(np.mean([x[m] for x in v]) / endo[c]
               for c, v in agg[cell].items() if c != "none_0.0")

M = {m: np.array([[worst((mk, bb), m) for bb in BB] for mk in MK])
     for m in ["exodrop", "r1", "r2v2", "r5"]}
print({m: round(M[m].max(), 3) for m in M})

fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.05))
vmin, vmax = 0.9, M["exodrop"].max()
for ax, m, title in zip(axes, ["exodrop", "r1"],
                        ["ExoDropout (training-time)", "Ours-S (test-time gate)"]):
    im = ax.imshow(M[m], cmap="RdYlGn_r", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(BBL, fontsize=6.5)
    ax.set_yticks(range(5))
    ax.set_yticklabels(MK if m == "exodrop" else [""] * 5, fontsize=6.5)
    ax.set_title(title, fontsize=6.8)
    for i in range(5):
        for j in range(3):
            v = M[m][i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.2,
                    color="white" if v > 1.55 else "black")
cb = fig.colorbar(im, ax=axes, fraction=0.045, pad=0.03)
cb.set_label("worst corrupted-cell MSE / endo floor", fontsize=6.2)
cb.ax.tick_params(labelsize=6)
fig.savefig("fig_worstcase.pdf", bbox_inches="tight")
print("ok")

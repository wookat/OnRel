"""Two-panel fig_detector: bars (MSE ratio) on top, flag rate below (no dual axis)."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})

CORRS = ["none_0.0", "missing_0.5", "missing_1.0", "noise_0.5", "noise_1.0",
         "stale_0.5", "stale_1.0", "lag_6", "lag_24"]
LBL = ["clean", "miss .5", "miss 1", "noise .5", "noise 1",
       "stale .5", "stale 1", "lag 6h", "lag 24h"]
METHODS = ["exodrop", "ddswitch", "ddmask", "r1"]
MLBL = {"exodrop": "ExoDrop", "ddswitch": "DD-switch",
        "ddmask": "DD-mask", "r1": "Ratio-Hard"}
COL = {"exodrop": "#b0b0b0", "ddswitch": "#E69F00", "ddmask": "#CC79A7",
       "r1": "#2b6ca3"}
HAT = {"exodrop": "", "ddswitch": "///", "ddmask": "xx", "r1": ""}

cells = {}
for f in glob.glob("results10/*_mlp_s*.json"):
    d = json.load(open(f))
    for c, v in d["grid"].items():
        cells.setdefault((d["market"], c), []).append(v)

ratio = {m: [] for m in METHODS}
flag = []
for c in CORRS:
    per = {m: [] for m in METHODS}
    fl = []
    for (mk, cc), vs in cells.items():
        if cc != c:
            continue
        endo = np.mean([v["endo"] for v in vs])
        for m in METHODS:
            per[m].append(np.mean([v[m] for v in vs]) / endo)
        fl.append(np.mean([v["flag_rate"] for v in vs]))
    for m in METHODS:
        ratio[m].append(np.mean(per[m]))
    flag.append(np.mean(fl))

fig, (ax, axf) = plt.subplots(2, 1, figsize=(3.5, 1.95), sharex=True,
                              gridspec_kw={"height_ratios": [2.4, 1.0]})
x = np.arange(len(CORRS))
w = 0.2
for i, m in enumerate(METHODS):
    ax.bar(x + (i - 1.5) * w, ratio[m], w, label=MLBL[m], color=COL[m],
           hatch=HAT[m], edgecolor="white", linewidth=0.3)
ax.axhline(1.0, color="k", lw=0.6, ls="--")
ax.annotate("endogenous reference", xy=(0.02, 1.005), xycoords=("axes fraction", "data"), fontsize=5.2, color="0.25", va="bottom")
ax.set_ylabel("MSE / endo floor")
ax.set_ylim(0.6, 1.25)
ax.legend(fontsize=5.2, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02),
          frameon=False, columnspacing=0.7, handlelength=1.1, handletextpad=0.3)
axf.plot(x, flag, "k.-", ms=4, lw=0.8)
axf.set_ylim(0, 1.05)
axf.set_ylabel("flag rate")
axf.set_xticks(x)
axf.set_xticklabels(LBL, rotation=30, ha="right")
fig.tight_layout(pad=0.3)
fig.savefig("fig_detector.pdf", bbox_inches="tight")
print("ok flag", [round(v,2) for v in flag])

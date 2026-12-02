"""Paper figures. Run in paper-a/. Outputs PDF+PNG to figs/."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg"); matplotlib.rcParams["pdf.fonttype"]=42
import matplotlib.pyplot as plt
from collections import defaultdict

os.makedirs("figs", exist_ok=True)
LBL = {"endo": "Endo-only", "cov": "Cov (clean-trained)", "exodrop": "ExoDropout",
       "r1": "Ours (safe)", "r2v2": "Ours (gain)", "r5": "Ours (balanced)", "oracle": "Oracle"}

def load(d):
    recs = [json.load(open(f)) for f in glob.glob(f"{d}/*.json")]
    agg = defaultdict(lambda: defaultdict(list))
    for r in recs:
        key = (r["market"], r["backbone"])
        for c, e in r["grid"].items():
            agg[key][c].append(e)
    return agg

# Fig 1: worst-case degradation ratio per market/backbone (results2)
agg = load("results2")
cells = sorted(agg)
methods = ["exodrop", "r1", "r2v2", "r5"]
worst = {m: [] for m in methods}
for cell in cells:
    endo = {c: np.mean([x["endo"] for x in v]) for c, v in agg[cell].items()}
    for m in methods:
        worst[m].append(max(np.mean([x[m] for x in v]) / endo[c]
                            for c, v in agg[cell].items() if c != "none_0.0"))
x = np.arange(len(cells)); w = 0.2
fig, ax = plt.subplots(figsize=(11, 3.2))
for i, m in enumerate(methods):
    ax.bar(x + (i - 1.5) * w, worst[m], w, label=LBL[m])
ax.axhline(1.0, color="k", lw=0.8, ls="--")
ax.set_xticks(x); ax.set_xticklabels([f"{mk}\n{bb}" for mk, bb in cells], fontsize=7)
ax.set_ylabel("Worst-case MSE / Endo-only")
ax.legend(ncol=4, fontsize=8); fig.tight_layout()
fig.savefig("figs/fig_worstcase.pdf"); fig.savefig("figs/fig_worstcase.png", dpi=150)

# Fig 2: mechanism gate trace (DE)
tr = json.load(open("results_mech/DE_mlp_gate_trace.json"))
g = np.array(tr["gate"]); c = np.array(tr["corrupted"])
k = 168
gs = np.convolve(g, np.ones(k) / k, "same")
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.plot(gs, lw=1.2, label="gate weight (7-day MA)")
ax.fill_between(np.arange(len(c)), 0, 1, where=c > 0, alpha=0.15, color="red",
                label="covariates corrupted", transform=ax.get_xaxis_transform())
ax.set_xlabel("test step (hours)"); ax.set_ylabel("gate $g_t$")
ax.legend(fontsize=8, loc="lower left"); fig.tight_layout()
fig.savefig("figs/fig_mech.pdf"); fig.savefig("figs/fig_mech.png", dpi=150)

# Fig 3: fcerr severity sweep (results3, mean over cells)
agg3 = load("results3")
sev = [0.0, 0.5, 1.0, 2.0]
keys = ["none_0.0", "fcerr_0.5", "fcerr_1.0", "fcerr_2.0"]
fig, ax = plt.subplots(figsize=(4.2, 3))
for m in ["exodrop", "r1", "r2v2", "r5"]:
    ys = []
    for kk in keys:
        num = np.mean([np.mean([x[m] for x in agg3[cell][kk]]) for cell in agg3])
        den = np.mean([np.mean([x["endo"] for x in agg3[cell][kk]]) for cell in agg3])
        ys.append(num / den)
    ax.plot(sev, ys, marker="o", label=LBL[m])
ax.axhline(1.0, color="k", lw=0.8, ls="--")
ax.set_xlabel("forecast-error severity"); ax.set_ylabel("MSE / Endo-only")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig("figs/fig_fcerr.pdf"); fig.savefig("figs/fig_fcerr.png", dpi=150)

# Fig 4: safety-gain trade-off frontier (results2)
fig, ax = plt.subplots(figsize=(4.2, 3))
for m in ["exodrop", "r1", "r2v2", "r5"]:
    cg, wc = [], []
    for cell in cells:
        endo = {c2: np.mean([x["endo"] for x in v]) for c2, v in agg[cell].items()}
        cg.append(np.mean([x[m] for x in agg[cell]["none_0.0"]]) / endo["none_0.0"])
        wc.append(max(np.mean([x[m] for x in v]) / endo[c2]
                      for c2, v in agg[cell].items() if c2 != "none_0.0"))
    ax.scatter(np.mean(cg), np.mean(wc), s=60, label=LBL[m])
ax.axhline(1.0, color="k", lw=0.8, ls="--"); ax.axvline(1.0, color="k", lw=0.8, ls="--")
ax.set_xlabel("Clean MSE / Endo (lower = more gain)")
ax.set_ylabel("Worst-case MSE / Endo (lower = safer)")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig("figs/fig_frontier.pdf"); fig.savefig("figs/fig_frontier.png", dpi=150)
print("figs written:", os.listdir("figs"))

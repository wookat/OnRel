"""Publication-style regeneration of the four matplotlib figures for paper A.

Style: Okabe-Ito colorblind-safe palette, despined axes, subtle dotted grids,
consistent 7pt typography, direct annotation where useful. Data pipelines are
identical to fig1_v3.py / fig_detector_split.py / fig_new_polish.py /
fig_polish.py; only presentation changes.
Run from paper-a/. Overwrites fig_worstcase/fig_detector/fig_eproc/
fig_mech in cwd.
"""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "legend.fontsize": 6,
    "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": True, "legend.framealpha": 0.9,
    "legend.edgecolor": "0.85", "legend.borderpad": 0.35,
    "legend.handlelength": 1.5, "legend.handletextpad": 0.5,
    "legend.columnspacing": 0.9, "legend.labelspacing": 0.3,
})
# Okabe-Ito
C_GRAY, C_ORANGE, C_VERM, C_BLUE, C_GREEN = \
    "#8f8f8f", "#E69F00", "#D55E00", "#0072B2", "#009E73"

# ============ fig_worstcase (heatmap triptych) ============
MK = ["NP", "PJM", "BE", "FR", "DE"]
BB = ["linear", "mlp", "tide"]
BBL = ["Lin", "MLP", "TiDE"]

def load(d):
    agg = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(d + "/*.json"):
        if int(f.split("_s")[-1].split(".")[0]) > 2:
            continue
        r = json.load(open(f))
        for c, e in r["grid"].items():
            agg[(r["market"], r["backbone"])][c].append(e)
    return agg

agg1, agg2 = load("results"), load("results2")

def worst(agg, cell, m):
    return max(np.mean([x[m] / x["endo"] for x in v])
               for c, v in agg[cell].items() if c != "none_0.0")

M = {}
M["cov"] = np.array([[worst(agg1, (mk, bb), "cov") for bb in BB] for mk in MK])
M["exodrop"] = np.array([[worst(agg2, (mk, bb), "exodrop") for bb in BB] for mk in MK])
M["r1"] = np.array([[worst(agg2, (mk, bb), "r1") for bb in BB] for mk in MK])

fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.78))
vmin, vmax = 0.9, max(M["cov"].max(), M["exodrop"].max())
titles = ["Cov. branch (clean)", "ExoDrop", "Ratio-Hard"]
for i, (ax, m, title) in enumerate(zip(axes, ["cov", "exodrop", "r1"], titles)):
    im = ax.imshow(M[m], cmap="RdYlGn_r", vmin=vmin, vmax=vmax, aspect="auto")
    # white cell separators
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, 5), minor=True)
    ax.grid(which="minor", color="white", lw=0.7)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(BBL)
    ax.set_yticks(range(5))
    ax.set_yticklabels(MK if i == 0 else [""] * 5)
    ax.set_title(title, fontsize=6.2, pad=2.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for r in range(5):
        for c in range(3):
            v = M[m][r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if v > 1.55 else "black",
                    fontweight="bold" if (m == "r1" and v <= 1.0) else "normal")
cb = fig.colorbar(im, ax=axes, fraction=0.045, pad=0.03)
cb.set_label("worst corrupted-cell MSE / endo floor", fontsize=5.8)
cb.ax.tick_params(labelsize=5.8, width=0.5, length=2)
cb.outline.set_linewidth(0.5)
fig.savefig("fig_worstcase.pdf", bbox_inches="tight")
plt.close(fig)
print("worstcase ok", {m: round(M[m].max(), 3) for m in M})

# ============ fig_detector (two-panel bars + flag rate) ============
CORRS = ["none_0.0", "missing_0.5", "missing_1.0", "noise_0.5", "noise_1.0",
         "stale_0.5", "stale_1.0", "lag_6", "lag_24"]
LBL = ["clean", "miss .5", "miss 1", "noise .5", "noise 1",
       "stale .5", "stale 1", "lag 6h", "lag 24h"]
METHODS = ["exodrop", "ddswitch", "ddmask", "r1"]
MLBL = {"exodrop": "Exo-dropout", "ddswitch": "DD-switch",
        "ddmask": "DD-mask", "r1": "Ratio-Hard"}
COL = {"exodrop": C_GRAY, "ddswitch": C_ORANGE, "ddmask": C_VERM, "r1": C_BLUE}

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

fig, (ax, axf) = plt.subplots(2, 1, figsize=(3.5, 2.1), sharex=True,
                              gridspec_kw={"height_ratios": [2.4, 1.0],
                                           "hspace": 0.12})
x = np.arange(len(CORRS))
w = 0.2
for i, m in enumerate(METHODS):
    ax.bar(x + (i - 1.5) * w, ratio[m], w, label=MLBL[m], color=COL[m],
           edgecolor="white", linewidth=0.4, zorder=3)
ax.axhline(1.0, color="k", lw=0.7, ls="--", zorder=4)
ax.text(x[-1] + 0.55, 1.0, "floor", fontsize=5.5, va="center", color="k")
ax.set_ylabel("MSE / endo floor")
ax.set_ylim(0.6, 1.25)
ax.set_yticks([0.6, 0.8, 1.0, 1.2])
ax.grid(axis="y", ls=":", lw=0.5, color="0.8", zorder=0)
ax.legend(ncol=2, loc="upper left")
axf.plot(x, flag, "-", color="0.15", lw=0.9, marker="o", ms=2.6,
         mfc="white", mew=0.8, zorder=3)
axf.set_ylim(-0.06, 1.1)
axf.set_yticks([0, 0.5, 1])
axf.set_ylabel("flag rate")
axf.grid(axis="y", ls=":", lw=0.5, color="0.8", zorder=0)
axf.set_xticks(x)
axf.set_xticklabels(LBL, rotation=30, ha="right")
fig.tight_layout(pad=0.3)
fig.savefig("fig_detector.pdf", bbox_inches="tight")
plt.close(fig)
print("detector ok")

# ============ fig_eproc (e-process trajectories) ============
LAMBDAS = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
C, ALPHA = 0.5, 0.05

def loge_traj(v):
    v = np.clip(v, -C, C)
    le = np.outer(v, LAMBDAS) - (LAMBDAS ** 2) * C ** 2 / 2.0
    cs = np.cumsum(le, axis=0)
    m = cs.max(axis=1)
    return m + np.log(np.exp(cs - m[:, None]).mean(axis=1))

fig, ax = plt.subplots(figsize=(3.5, 1.7))
for s in [0, 1, 2]:
    z = np.load(f"results10/PJM_mlp_s{s}_stale_0.5.npz")
    endo = z["endo"]
    ax.plot(loge_traj(z["exodrop"] - endo), color=C_GRAY, lw=1.0,
            label="Exo-dropout" if s == 0 else None)
    ax.plot(loge_traj(z["ddmask"] - endo), color=C_VERM, lw=1.0,
            label="DD-mask" if s == 0 else None)
    ax.plot(loge_traj(z["r1"] - endo), color=C_BLUE, lw=1.2,
            label="Ratio-Hard" if s == 0 else None)
thr = np.log(1 / ALPHA)
ax.axhline(thr, color="k", ls="--", lw=0.8)
ax.axhspan(thr, 48, color="#D55E00", alpha=0.05, zorder=0)
ax.text(200, thr + 1.2, r"alarm fires at $1/\alpha$ ($\alpha{=}0.05$)",
        fontsize=6)
ax.set_xlabel("matured windows")
ax.set_ylabel(r"$\log E_t$")
ax.set_ylim(-6, 48)
ax.grid(axis="y", ls=":", lw=0.5, color="0.85", zorder=0)
ax.legend(loc="upper left")
fig.tight_layout(pad=0.3)
fig.savefig("fig_eproc.pdf")
plt.close(fig)
print("eproc ok")

# ============ fig_mech (gate trace under regime switch) ============
tr = json.load(open("results_mech/DE_mlp_gate_trace.json"))
g = np.array(tr["gate"]); c = np.array(tr["corrupted"])
k = 168
gs = np.convolve(g, np.ones(k) / k, "same")
n = len(c)
lo = int(np.argmax(c > 0)); hi = n - int(np.argmax(c[::-1] > 0))
fig, ax = plt.subplots(figsize=(3.5, 1.75))
ax.axvspan(lo, hi, color="#D55E00", alpha=0.12, zorder=0, lw=0)
ax.plot(gs, lw=1.5, color=C_BLUE, zorder=3)
# segment means as guides
for a, b in [(0, lo), (lo, hi), (hi, n)]:
    ax.hlines(gs[a:b].mean(), a, b, color="0.25", lw=0.8, ls=":", zorder=4)
ax.text((lo + hi) / 2, 0.965, "covariates corrupted", ha="center",
        va="top", fontsize=8, color="#8a3d00",
        transform=ax.get_xaxis_transform())
ax.text(lo / 2, 0.965, "clean", ha="center", va="top", fontsize=8,
        color="0.35", transform=ax.get_xaxis_transform())
ax.text((hi + n) / 2, 0.965, "clean", ha="center", va="top", fontsize=8,
        color="0.35", transform=ax.get_xaxis_transform())
ax.set_xlabel("test step (hours)")
ax.set_ylabel(r"gate $g_t$ (7-day MA)")
ax.set_xlim(0, n)
ax.grid(axis="y", ls=":", lw=0.5, color="0.85", zorder=0)
fig.tight_layout(pad=0.3)
fig.savefig("fig_mech.pdf")
plt.close(fig)
print("mech ok  seg means:", gs[:lo].mean(), gs[lo:hi].mean(), gs[hi:].mean())

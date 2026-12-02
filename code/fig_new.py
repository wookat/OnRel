"""Generate fig_detector.pdf and fig_eproc.pdf from results10."""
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
MLBL = {"exodrop": "Exo-dropout", "ddswitch": "DD-switch",
        "ddmask": "DD-mask", "r1": "Ours (matured gate)"}
COL = {"exodrop": "#b0b0b0", "ddswitch": "#e8a25c", "ddmask": "#d1642f",
       "r1": "#2b6ca3"}

# ---- fig_detector: seed-mean ratio per corruption + flag rate ----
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

fig, ax = plt.subplots(figsize=(3.5, 1.65))
x = np.arange(len(CORRS))
w = 0.2
for i, m in enumerate(METHODS):
    ax.bar(x + (i - 1.5) * w, ratio[m], w, label=MLBL[m], color=COL[m])
ax.axhline(1.0, color="k", lw=0.6, ls="--")
ax2 = ax.twinx()
ax2.plot(x, flag, "k.-", ms=4, lw=0.8, label="detector flag rate")
ax2.set_ylim(0, 1.05)
ax2.set_ylabel("flag rate")
ax.set_xticks(x)
ax.set_xticklabels(LBL, rotation=30, ha="right")
ax.set_ylabel("MSE / endogenous reference")
ax.set_ylim(0.6, 1.25)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=5.5, ncol=2, loc="upper left",
          framealpha=0.9)
fig.tight_layout(pad=0.3)
fig.savefig("fig_detector.pdf")
print("ratios r1", [round(v, 3) for v in ratio["r1"]])

# ---- fig_eproc: e-value trajectories on PJM stale_0.5 ----
LAMBDAS = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
C, ALPHA = 0.5, 0.05

def loge_traj(x):
    x = np.clip(x, -C, C)
    le = np.outer(x, LAMBDAS) - (LAMBDAS ** 2) * C ** 2 / 2.0
    cs = np.cumsum(le, axis=0)
    m = cs.max(axis=1)
    return m + np.log(np.exp(cs - m[:, None]).mean(axis=1))

fig, ax = plt.subplots(figsize=(3.5, 1.65))
for s in [0, 1, 2]:
    z = np.load(f"results10/PJM_mlp_s{s}_stale_0.5.npz")
    endo = z["endo"]
    ax.plot(loge_traj(z["exodrop"] - endo), color="#b0b0b0", lw=0.9,
            label="Exo-dropout" if s == 0 else None)
    ax.plot(loge_traj(z["ddmask"] - endo), color="#d1642f", lw=0.9,
            label="DD-mask" if s == 0 else None)
    ax.plot(loge_traj(z["r1"] - endo), color="#2b6ca3", lw=0.9,
            label="Ours (matured gate)" if s == 0 else None)
ax.axhline(np.log(1 / ALPHA), color="k", ls="--", lw=0.8)
ax.text(200, np.log(1 / ALPHA) + 0.6, r"reject at $1/\alpha$ ($\alpha$=0.05)",
        fontsize=6)
ax.set_xlabel("matured windows")
ax.set_ylabel(r"$\log E_t$")
ax.legend(fontsize=6, loc="upper left")
fig.tight_layout(pad=0.3)
fig.savefig("fig_eproc.pdf")
print("done")

"""Redraw the three single-column main-text figures at their ON-PAGE physical
size, so LaTeX no longer downscales them and the embedded type renders at the
size it was authored at.

Before: canvases were 3.45-3.5in wide but rendered at 1.66-2.32in, i.e. scale
0.36-0.66, which pushed 5.4-8pt type down to 1.8-5.2pt on the page (AAAI's own
\tiny floor is 6pt).

Here every figsize equals the width the figure is given in main.tex, so the
scale factor is ~1.0 and nothing shrinks. Data pipelines are copied verbatim
from fig_restyle.py / fig_frontier_main.py -- presentation only.

Run from paper-a/:
    python fig_resize.py
Writes paper/fig_worstcase.pdf, paper/fig_mech.pdf, paper/fig_frontier_main.pdf
"""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

# ---- AAAI geometry -----------------------------------------------------
COLWIDTH_IN = (7.0 - 0.375) / 2          # \columnwidth = 3.3125in

# Width is FREE here: these are single-column floats, so only the figure's
# height consumes page budget. Use the full column for all three -- it is the
# most legible option at zero vertical cost.
W_WORST = 1.00 * COLWIDTH_IN             # 3.3125in, main.tex: width=\linewidth
W_MECH = 1.00 * COLWIDTH_IN              # 3.3125in, main.tex: width=\linewidth
W_FRONT = 1.00 * COLWIDTH_IN             # 3.3125in, main.tex: width=\linewidth

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.4, "ytick.labelsize": 6.4, "legend.fontsize": 6.4,
    "pdf.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": True, "legend.framealpha": 0.9,
    "legend.edgecolor": "0.85", "legend.borderpad": 0.35,
    "legend.handlelength": 1.5, "legend.handletextpad": 0.5,
    "legend.columnspacing": 0.9, "legend.labelspacing": 0.3,
})
C_GRAY, C_ORANGE, C_VERM, C_BLUE, C_GREEN = \
    "#8f8f8f", "#E69F00", "#D55E00", "#0072B2", "#009E73"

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


def worst(agg, cell, m):
    return max(np.mean([x[m] / x["endo"] for x in v])
               for c, v in agg[cell].items() if c != "none_0.0")


# ======================= Fig 1: worst-case triptych =====================
agg1, agg2 = load("results"), load("results2")
M = {}
M["cov"] = np.array([[worst(agg1, (mk, bb), "cov") for bb in BB] for mk in MK])
M["exodrop"] = np.array([[worst(agg2, (mk, bb), "exodrop") for bb in BB] for mk in MK])
M["r1"] = np.array([[worst(agg2, (mk, bb), "r1") for bb in BB] for mk in MK])

fig, axes = plt.subplots(1, 3, figsize=(W_WORST, 1.10), layout="constrained")
fig.get_layout_engine().set(w_pad=0.005, h_pad=0.005, wspace=0.02, hspace=0.0)
vmin, vmax = 0.9, max(M["cov"].max(), M["exodrop"].max())
titles = ["Cov. branch (clean)", "ExoDrop", "Ratio-Hard"]
for i, (ax, m, title) in enumerate(zip(axes, ["cov", "exodrop", "r1"], titles)):
    im = ax.imshow(M[m], cmap="RdYlGn_r", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, 5), minor=True)
    ax.grid(which="minor", color="white", lw=0.7)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(BBL, fontsize=6.3)
    ax.set_yticks(range(5))
    ax.set_yticklabels(MK if i == 0 else [""] * 5, fontsize=6.3)
    ax.set_title(title, fontsize=6.3, pad=2.0)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for r in range(5):
        for c in range(3):
            v = M[m][r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.2,
                    color="white" if v > 1.55 else "black",
                    fontweight="bold" if (m == "r1" and v <= 1.0) else "normal")
cb = fig.colorbar(im, ax=axes, fraction=0.045, pad=0.03)
# shortened: the long form did not fit the shorter colorbar at >=6pt
cb.set_label("worst cell / floor", fontsize=6.2)
cb.ax.tick_params(labelsize=6.2, width=0.5, length=2)
cb.outline.set_linewidth(0.5)
# NOTE: no bbox_inches="tight" -- the emitted PDF must be exactly figsize so
# that the \includegraphics width in main.tex gives a scale factor of 1.0.
fig.savefig("paper/fig_worstcase.pdf")
plt.close(fig)
print("worstcase ok", {m: round(M[m].max(), 3) for m in M})

# ======================= Fig 4: gate trace ==============================
tr = json.load(open("results_mech/DE_mlp_gate_trace.json"))
g = np.array(tr["gate"]); c = np.array(tr["corrupted"])
k = 168
gs = np.convolve(g, np.ones(k) / k, "same")
n = len(c)
lo = int(np.argmax(c > 0)); hi = n - int(np.argmax(c[::-1] > 0))

fig, ax = plt.subplots(figsize=(W_MECH, 0.80))
ax.axvspan(lo, hi, color="#D55E00", alpha=0.12, zorder=0, lw=0)
ax.plot(gs, lw=1.4, color=C_BLUE, zorder=3)
for a, b in [(0, lo), (lo, hi), (hi, n)]:
    ax.hlines(gs[a:b].mean(), a, b, color="0.25", lw=0.8, ls=":", zorder=4)
ax.text((lo + hi) / 2, 0.965, "covariates corrupted", ha="center",
        va="top", fontsize=6.4, color="#8a3d00",
        transform=ax.get_xaxis_transform())
ax.text(lo / 2, 0.965, "clean", ha="center", va="top", fontsize=6.4,
        color="0.35", transform=ax.get_xaxis_transform())
ax.text((hi + n) / 2, 0.965, "clean", ha="center", va="top", fontsize=6.4,
        color="0.35", transform=ax.get_xaxis_transform())
ax.set_xlabel("test step (hours)", fontsize=6.8, labelpad=1.5)
# "(7-day MA)" moved to the caption: the full label does not fit the
# shorter canvas at >=6pt when rotated
ax.set_ylabel(r"gate $g_t$", fontsize=6.8, labelpad=1.5)
ax.set_xlim(0, n)
ax.grid(axis="y", ls=":", lw=0.5, color="0.85", zorder=0)
fig.tight_layout(pad=0.25)
fig.savefig("paper/fig_mech.pdf")
plt.close(fig)
print("mech ok  seg means:", gs[:lo].mean(), gs[lo:hi].mean(), gs[hi:].mean())

# ======================= Fig 3: safety-gain frontier ====================
def stats(dirn, methods):
    agg = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(dirn + "/*.json"):
        if int(f.split("_s")[-1].split(".")[0]) > 2:
            continue
        d = json.load(open(f))
        for c, v in d["grid"].items():
            agg[(d["market"], d["backbone"])][c].append(v)
    out = {}
    for m in methods:
        cg, wc = [], []
        for cell, gr in agg.items():
            cg.append(np.mean([x[m] / x["endo"] for x in gr["none_0.0"]]))
            wc.append(max(np.mean([x[m] / x["endo"] for x in v])
                          for c, v in gr.items() if c != "none_0.0"))
        out[m] = (float(np.mean(cg)), float(np.mean(wc)), float(max(wc)))
    return out


s2 = stats("results2", ["exodrop", "r1", "r2v2", "r5"])
s7 = stats("results7", ["tafas", "proceed"])
s12 = stats("results12", ["fs", "imp_gate", "imp_ff"])
son = stats("results_onenet", ["onenet"]); sog = stats("results_ogd", ["ogd"])

pts = [
    ("ExoDrop",       s2["exodrop"],   "#0072B2", "o", (-6, 2)),
    ("TAFAS-lite",    s7["tafas"],     "#56B4E9", "s", (6, 3)),
    ("PROCEED-lite",  s7["proceed"],   "#8f8f8f", "D", (0, -10)),
    ("Fixed-Share",   s12["fs"],       "#CC79A7", "P", None),
    ("OneNet-EGD",    son["onenet"],   "#332288", "d", None),
    # labelled in the inset only: at this aspect its main-axes label collided
    # with the near-floor cluster it sits in
    ("Projected-OGD", sog["ogd"],      "#117733", "h", None),
    ("Imp-gate",      s12["imp_gate"], "#999933", "X", None),
    ("Imp-FF",        s12["imp_ff"],   "#661100", "*", (0, -9)),
    ("Ratio-Hard",    s2["r1"],        "#E69F00", "o", None),
    ("Instance-Gate", s2["r2v2"],      "#009E73", "^", None),
    ("Hybrid-Hard",   s2["r5"],        "#D55E00", "v", None),
]

fig, ax = plt.subplots(figsize=(W_FRONT, 1.62))
ax.axhspan(0.9, 1.0, color="#009E73", alpha=0.07, zorder=0)
ax.axhline(1.0, color="k", lw=0.7, ls="--", zorder=1)
ax.text(1.098, 0.998, "endogenous reference", fontsize=6.2, color="0.3",
        ha="right", va="top")
for name, (cg, wc, gw), col, mk, off in pts:
    ax.scatter(cg, wc, s=22, color=col, marker=mk, zorder=3,
               edgecolor="white", linewidth=0.5)
    if off is not None:
        dx, dy = off
        ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
        ax.annotate(name, (cg, wc), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.4, color=col, ha=ha)
        if gw > 1.35:
            gdy = dy + 7.5 if dy >= 0 else dy - 6.5
            ax.annotate(f"worst {gw:.2f}$\\times$", (cg, wc),
                        xytext=(dx, gdy), textcoords="offset points",
                        fontsize=6.2, color=col, ha=ha)
ax.set_xlim(0.80, 1.105)
ax.set_ylim(0.925, 1.34)
ax.grid(True, ls=":", lw=0.4, color="0.8", zorder=0)

X0, X1, Y0, Y1 = 0.852, 0.912, 0.978, 1.012
axi = ax.inset_axes([0.42, 0.40, 0.50, 0.58])
axi.axhspan(Y0, 1.0, color="#009E73", alpha=0.07, zorder=0)
axi.axhline(1.0, color="k", lw=0.6, ls="--", zorder=1)
# OneNet-EGD (0.861,0.988), Projected-OGD (0.864,0.988) and Instance-Gate
# (0.865,0.989) fall within 0.004 of each other on x -- about 0.11in of the
# inset. Full names cannot be placed there without overlapping, so the inset
# uses short keys and the caption spells them out.
SHORT = {"Fixed-Share": "FS", "OneNet-EGD": "EGD", "Imp-gate": "Imp-g",
         "Ratio-Hard": "Ratio", "Projected-OGD": "OGD",
         "Instance-Gate": "Instance", "Hybrid-Hard": "Hybrid"}
lab = {
    "Fixed-Share":   (3, 2.0, "left"),
    "OneNet-EGD":    (-3, 1.5, "right"),
    "Imp-gate":      (3, 1.5, "left"),
    "Ratio-Hard":       (3, 1.5, "left"),
    "Projected-OGD": (0, -7.5, "center"),
    "Instance-Gate": (3, 2.0, "left"),
    "Hybrid-Hard":   (0, -7.5, "center"),
}
for name, (cg, wc, gw), col, mk, off in pts:
    if not (X0 < cg < X1 and Y0 < wc < Y1):
        continue
    axi.scatter(cg, wc, s=18, color=col, marker=mk, zorder=3,
                edgecolor="white", linewidth=0.5)
    dx, dy, ha = lab[name]
    axi.annotate(SHORT[name], (cg, wc), xytext=(dx, dy),
                 textcoords="offset points", fontsize=6.2, color=col, ha=ha)
axi.set_xlim(X0, X1)
axi.set_ylim(Y0, Y1)
axi.tick_params(labelsize=6.2, width=0.4, length=1.5, pad=1)
axi.grid(True, ls=":", lw=0.3, color="0.85", zorder=0)
for sp in axi.spines.values():
    sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("0.4")
ax.indicate_inset_zoom(axi, edgecolor="0.4", lw=0.5, alpha=0.8)
ax.text(0.868, 0.945, "safe & gains retained", fontsize=6.2,
        color="#009E73", ha="center", va="center", style="italic")
ax.set_xlabel("Clean MSE / floor  (lower = more gain)", fontsize=6.8, labelpad=1.5)
ax.set_ylabel("Mean worst-case MSE / floor\n(lower = safer)", fontsize=6.8, labelpad=1.5)
fig.tight_layout(pad=0.25)
fig.savefig("paper/fig_frontier_main.pdf")
plt.close(fig)
print("frontier ok", {k: tuple(round(x, 3) for x in v)
                      for k, v in {**s2, **s7, **s12, **son, **sog}.items()})

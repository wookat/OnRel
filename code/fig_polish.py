"""Polish pass: regenerate fig_detector.pdf (shorter ylabel, no clipping) and
fig_mech.pdf (column-width sizing, legible fonts)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})

# fig_mech at column size
tr = json.load(open("results_mech/DE_mlp_gate_trace.json"))
g = np.array(tr["gate"]); c = np.array(tr["corrupted"])
k = 168
gs = np.convolve(g, np.ones(k) / k, "same")
fig, ax = plt.subplots(figsize=(3.5, 1.6))
ax.plot(gs, lw=1.0, label="gate weight (7-day MA)", color="#2b6ca3")
ax.fill_between(np.arange(len(c)), 0, 1, where=c > 0, alpha=0.15, color="red",
                label="covariates corrupted", transform=ax.get_xaxis_transform())
ax.set_xlabel("test step (hours)"); ax.set_ylabel(r"gate $g_t$")
ax.legend(fontsize=6, loc="lower left", framealpha=0.9)
fig.tight_layout(pad=0.3)
fig.savefig("figs/fig_mech.pdf")
print("mech done")

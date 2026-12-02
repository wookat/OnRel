"""Generate LaTeX tables from results dirs. Run in paper-a/. Output paper/tables.tex."""
import glob, json
import numpy as np
from collections import defaultdict

def load(d):
    agg = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(f"{d}/*.json"):
        r = json.load(open(f))
        for c, e in r["grid"].items():
            agg[(r["market"], r["backbone"])][c].append(e)
    return agg

out = []

# Table 1: EPF main — per market (mean over backbones/seeds), ratio vs endo
agg = load("results2")
methods = ["exodrop", "r1", "r2v2", "r5", "oracle"]
# NOTE: with H=24, stale_1.0 and lag_24 freeze the whole window identically -> report lag_6.
corrs = ["none_0.0", "missing_1.0", "noise_1.0", "stale_1.0", "lag_6"]
names = {"none_0.0": "clean", "missing_1.0": "missing", "noise_1.0": "noise",
         "stale_1.0": "stale", "lag_6": "lag"}
markets = sorted({mk for mk, _ in agg})
out.append("% Table 1: EPF, MSE ratio vs endo-only (mean over 3 backbones x 3 seeds)")
out.append(r"\begin{tabular}{ll" + "r" * len(methods) + "}")
out.append(r"\toprule Market & Corr. & " + " & ".join(
    ["ExoDrop", "Ours-S", "Ours-G", "Ours-B", "Oracle"]) + r" \\ \midrule")
for mk in markets:
    for c in corrs:
        vals = defaultdict(list)
        for (m2, bb), g in agg.items():
            if m2 != mk: continue
            endo = np.mean([x["endo"] for x in g[c]])
            for m in methods:
                vals[m].append(np.mean([x[m] for x in g[c]]) / endo)
        row = [f"{np.mean(vals[m]):.3f}" for m in methods]
        out.append(f"{mk if c==corrs[0] else ''} & {names[c]} & " + " & ".join(row) + r" \\")
    out.append(r"\midrule" if mk != markets[-1] else r"\bottomrule")
out.append(r"\end{tabular}")
out.append("")

# Table 2: second domain
agg5 = load("results5")
out.append("% Table 2: second domain (ETTh1, weather)")
out.append(r"\begin{tabular}{ll" + "r" * len(methods) + "}")
out.append(r"\toprule Dataset & Corr. & " + " & ".join(
    ["ExoDrop", "Ours-S", "Ours-G", "Ours-B", "Oracle"]) + r" \\ \midrule")
for ds in ["ETTh1", "weather"]:
    for c in corrs:
        vals = defaultdict(list)
        for (m2, bb), g in agg5.items():
            if m2 != ds or c not in g: continue
            endo = np.mean([x["endo"] for x in g[c]])
            for m in methods:
                vals[m].append(np.mean([x[m] for x in g[c]]) / endo)
        row = [f"{np.mean(vals[m]):.3f}" for m in methods]
        out.append(f"{ds if c==corrs[0] else ''} & {names[c]} & " + " & ".join(row) + r" \\")
    out.append(r"\midrule" if ds == "ETTh1" else r"\bottomrule")
out.append(r"\end{tabular}")
out.append("")

# Table 3: delay ablation
agg4 = load("results4")
out.append("% Table 3: feedback-delay ablation (extra delay hours; mean over 5 markets x 3 seeds, mlp)")
out.append(r"\begin{tabular}{llrrr}")
out.append(r"\toprule Corr. & Method & +0h & +24h & +144h \\ \midrule")
for base in ["none_0.0", "noise_1.0", "stale_1.0"]:
    for m in ["r1", "r2v2"]:
        row = []
        for d in [0, 24, 144]:
            c = f"{base}_d{d}"
            num = np.mean([np.mean([x[m] for x in g[c]]) for g in agg4.values()])
            den = np.mean([np.mean([x["endo"] for x in g[c]]) for g in agg4.values()])
            row.append(f"{num/den:.3f}")
        out.append(f"{names.get(base, base)} & {m} & " + " & ".join(row) + r" \\")
out.append(r"\bottomrule")
out.append(r"\end{tabular}")

with open("paper/tables.tex", "w") as f:
    f.write("\n".join(out) + "\n")
print("wrote paper/tables.tex,", len(out), "lines")

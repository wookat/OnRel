import glob, json, os
import numpy as np
from collections import defaultdict

res = defaultdict(dict)   # (mk,seed) -> grid
for fp in sorted(glob.glob(os.path.expanduser("./seedext_results/results_rev/*.json"))):
    d = json.load(open(fp))
    res[(d["market"], d["seed"])] = d["grid"]

mks = sorted(set(k[0] for k in res))
methods = ["exodrop","fix50","r1","r1_clean","imp_clim"]
conds = sorted(set(k for g in res.values() for k in g))
print("markets:", mks)
print("conds:", conds)

# seed-averaged cell ratios: cell = (mk, cond)
cell = defaultdict(dict)
for mk in mks:
    for cond in conds:
        for m in methods:
            vals=[res[(mk,s)][cond][m]/res[(mk,s)][cond]["endo"] for s in [0,1,2] if (mk,s) in res and cond in res[(mk,s)]]
            if vals: cell[m][(mk,cond)] = np.mean(vals)

corr = [c for c in conds if c != "none_0.0" and not c.startswith("none")]
for m in methods:
    vals=[v for (mk,c),v in cell[m].items() if c in corr]
    clean=[v for (mk,c),v in cell[m].items() if c not in corr]
    w=max(cell[m].items(), key=lambda kv: kv[1] if kv[0][1] in corr else -1)
    print(f"{m:9s} corrupted mean {np.mean(vals):.3f} worst {max(vals):.3f} @{w[0]}  clean mean {np.mean(clean):.3f}")

# compens condition specifically
print("\ncompens_1.0 per market (ratio to endo):")
for m in methods:
    vals=[cell[m][(mk,"compens_1.0")] for mk in mks if (mk,"compens_1.0") in cell[m]]
    print(f"  {m:9s} mean {np.mean(vals):.3f} worst {max(vals):.3f}")

# r1_clean vs r1 comparison over corrupted conds
d=[cell["r1_clean"][k]-cell["r1"][k] for k in cell["r1"] if k[1] in corr]
print(f"\nr1_clean - r1 over corrupted cells: mean {np.mean(d):+.4f} max {max(d):+.4f} min {min(d):+.4f}")
dc=[cell["r1_clean"][k]-cell["r1"][k] for k in cell["r1"] if k[1] not in corr]
print(f"r1_clean - r1 clean cells: mean {np.mean(dc):+.4f}")

# mask partial fraction
mp=[res[(mk,s)][c]["mask_partial_frac"] for (mk,s) in res for c in res[(mk,s)]]
print(f"\nmask_partial_frac overall mean {np.mean(mp):.3f} max {max(mp):.3f}")
mpc=defaultdict(list)
for (mk,s) in res:
    for c in res[(mk,s)]:
        mpc[c].append(res[(mk,s)][c]["mask_partial_frac"])
for c in conds:
    print(f"  {c:14s} {np.mean(mpc[c]):.3f}")

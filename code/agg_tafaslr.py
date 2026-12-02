import glob, json, os
import numpy as np
from collections import defaultdict

res = defaultdict(dict)
for fp in sorted(glob.glob(os.path.expanduser("./seedext_results/results_tafas_lr/*.json"))):
    d = json.load(open(fp))
    res[(d["market"], d["seed"], d["lr"])] = d["grid"]

lrs = sorted(set(k[2] for k in res))
mks = sorted(set(k[0] for k in res))
conds = sorted(set(c for g in res.values() for c in g))
corr = [c for c in conds if not c.startswith("none")]
print("lrs:", lrs, "markets:", mks)
for lr in lrs:
    for meth in ["tafas", "proceed"]:
        cells = {}
        for mk in mks:
            for c in conds:
                vals=[res[(mk,s,lr)][c][meth]/res[(mk,s,lr)][c]["endo"] for s in [0,1,2] if (mk,s,lr) in res and c in res[(mk,s,lr)]]
                if vals: cells[(mk,c)] = np.mean(vals)
        cv=[v for (mk,c),v in cells.items() if c in corr]
        cl=[v for (mk,c),v in cells.items() if c not in corr]
        w=max((kv for kv in cells.items() if kv[0][1] in corr), key=lambda kv: kv[1])
        allv=list(cells.values())
        print(f"lr={lr:<7} {meth:8s} mean(all) {np.mean(allv):.3f}  corrupted worst {max(cv):.3f} @{w[0]}  clean mean {np.mean(cl):.3f}")

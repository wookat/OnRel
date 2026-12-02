"""Aggregate results_tafas_replay/: TAFAS-lite & PROCEED-lite under real replay.
Reports per-scale mean / worst seed-averaged cell / worst single-seed ratios to endo."""
import glob, json, os
import numpy as np
from collections import defaultdict

res = {}
for fp in sorted(glob.glob(os.path.expanduser(
        "./results_tafas_replay/*.json"))):
    d = json.load(open(fp))
    res[(d["market"], d["seed"])] = d["grid"]

conds = ["none_0.0", "real_0.5", "real_1.0", "real_2.0"]
mks = sorted(set(k[0] for k in res))
seeds = sorted(set(k[1] for k in res))
print("markets:", mks, "seeds:", seeds)
for cond in conds:
    print(f"\n== {cond}")
    for meth in ["exodrop", "tafas", "proceed"]:
        cells, singles = {}, []
        for mk in mks:
            vals = [res[(mk, s)][cond][meth] / res[(mk, s)][cond]["endo"]
                    for s in seeds if (mk, s) in res and cond in res[(mk, s)]]
            if vals:
                cells[mk] = np.mean(vals)
                singles += vals
        if not cells:
            continue
        w = max(cells.items(), key=lambda kv: kv[1])
        print(f"  {meth:8s} mean {np.mean(list(cells.values())):.3f}  "
              f"worst cell {w[1]:.3f} @{w[0]}  worst seed {max(singles):.3f}")

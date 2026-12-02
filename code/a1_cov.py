"""Verify Paper A claim: clean-trained covariate branch degrades to up to
1.9x (seed-averaged) / 2.6x (single-seed) the endogenous reference on the EPF grid.
Source: results/ (cov key). Also per-(market,backbone) worst seed-mean matrix
for a potential third Figure-1 panel."""
import glob, json
import numpy as np
from collections import defaultdict

agg = defaultdict(lambda: defaultdict(list))
for f in glob.glob("results/*.json"):
    r = json.load(open(f))
    for c, e in r["grid"].items():
        agg[(r["market"], r["backbone"])][c].append(e)

MK = ["NP", "PJM", "BE", "FR", "DE"]; BB = ["linear", "mlp", "tide"]
worst_sm, worst_ss = 0, 0
wcell_sm, wcell_ss = None, None
print(f"{'cell':14s} worst-seedmean(cond)      worst-singleseed(cond)")
for mk in MK:
    for bb in BB:
        cells = agg[(mk, bb)]
        endo = {c: np.mean([x["endo"] for x in v]) for c, v in cells.items()}
        sm = {c: np.mean([x["cov"] for x in v])/endo[c]
              for c, v in cells.items() if c != "none_0.0"}
        ss = {}
        for c, v in cells.items():
            if c == "none_0.0": continue
            for x in v:
                ss[c] = max(ss.get(c, 0), x["cov"]/x["endo"])
        bc_sm = max(sm, key=sm.get); bc_ss = max(ss, key=ss.get)
        print(f"{mk}-{bb:8s} {sm[bc_sm]:6.3f} ({bc_sm:12s})  {ss[bc_ss]:6.3f} ({bc_ss})")
        if sm[bc_sm] > worst_sm: worst_sm, wcell_sm = sm[bc_sm], (mk, bb, bc_sm)
        if ss[bc_ss] > worst_ss: worst_ss, wcell_ss = ss[bc_ss], (mk, bb, bc_ss)
print(f"\nGLOBAL worst seed-mean : {worst_sm:.3f} at {wcell_sm}")
print(f"GLOBAL worst single-seed: {worst_ss:.3f} at {wcell_ss}")
# also exodrop for reference
we = max(max(np.mean([x["exodrop"] for x in v])/np.mean([x["endo"] for x in v])
             for c, v in agg[(mk,bb)].items() if c != "none_0.0")
         for mk in MK for bb in BB)
print(f"exodrop worst seed-mean (results/): {we:.3f}")

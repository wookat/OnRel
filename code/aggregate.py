"""Aggregate results/*.json into summary tables (mean over seeds; worst-case degradation)."""
import glob, json, os, sys
import numpy as np
from collections import defaultdict

def main(res_dir="results"):
    recs = [json.load(open(f)) for f in glob.glob(os.path.join(res_dir, "*_s*.json"))]
    if not recs:
        print("no results"); return
    methods = [m for m in ["endo", "cov", "exodrop", "impute_ff", "r0", "r1", "r2",
                           "r3", "r2v2", "r5", "oracle"] if m in recs[0]["grid"][next(iter(recs[0]["grid"]))]]
    # mean over seeds per (market, backbone, corruption)
    agg = defaultdict(list)
    for r in recs:
        for corr, e in r["grid"].items():
            agg[(r["market"], r["backbone"], corr)].append(e)
    print(f"{'market':6} {'bb':6} {'corr':12}" + "".join(f"{m:>10}" for m in methods))
    tbl = {}
    for k in sorted(agg):
        e = {m: float(np.mean([x[m] for x in agg[k]])) for m in methods}
        tbl[k] = e
        print(f"{k[0]:6} {k[1]:6} {k[2]:12}" + "".join(f"{e[m]:10.4f}" for m in methods))
    # robustness summary: worst-case MSE ratio vs endo across corruptions (excl. none)
    print("\n== worst-case MSE ratio vs endo (lower better; <=1 means never worse than endo) ==")
    wc = defaultdict(lambda: defaultdict(float))
    cl = defaultdict(dict)
    for (mk, bb, corr), e in tbl.items():
        for m in methods:
            if corr == "none_0.0":
                cl[(mk, bb)][m] = e[m] / e["endo"]
            else:
                wc[(mk, bb)][m] = max(wc[(mk, bb)][m], e[m] / e["endo"])
    print(f"{'market':6} {'bb':6} {'metric':8}" + "".join(f"{m:>10}" for m in methods))
    for k in sorted(wc):
        print(f"{k[0]:6} {k[1]:6} {'worst':8}" + "".join(f"{wc[k][m]:10.3f}" for m in methods))
        print(f"{k[0]:6} {k[1]:6} {'clean':8}" + "".join(f"{cl[k].get(m, float('nan')):10.3f}" for m in methods))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")

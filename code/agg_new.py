"""Aggregate the Day 2-3 supplementary runs (paper A):
  results_onenet/  -> OneNet-style EGD two-branch combiner baseline
  results_mae/     -> MAE recomputation of the main grid (mlp)
  results_alt/     -> alternating clean/corrupt regimes (24h / 720h)
Ratios vs endo within same (market, seed, corruption). Reports:
mean ratio, worst seed-mean cell, worst single seed, per-method.
"""
import glob, json, sys
import numpy as np
from collections import defaultdict

def agg(res_dir, methods, drop=("none_0.0",), metric=None):
    recs = [json.load(open(f)) for f in glob.glob(f"{res_dir}/*.json")]
    if not recs:
        print(f"[{res_dir}] no results"); return
    corrs = sorted({c for r in recs for c in r["grid"]})
    use = [c for c in corrs if c not in drop]
    print(f"[{res_dir}] n_recs={len(recs)} corruptions={use}")
    for m in methods:
        cell = defaultdict(list)   # (market,corr) -> per-seed ratios
        allr = []
        clean = []
        for r in recs:
            for c in r["grid"]:
                g = r["grid"][c][metric] if metric else r["grid"][c]
                if m not in g:
                    continue
                ratio = g[m] / g["endo"]
                if c in drop:
                    clean.append(ratio); continue
                cell[(r["market"], c)].append(ratio)
                allr.append(ratio)
        if not allr:
            print(f"  {m:10} (absent)"); continue
        seedmean = {k: np.mean(v) for k, v in cell.items()}
        wc = max(seedmean, key=seedmean.get)
        ws = max(allr)
        print(f"  {m:10} mean={np.mean(allr):.3f} worstcell={seedmean[wc]:.3f} ({wc[0]},{wc[1]}) "
              f"worstseed={ws:.3f} clean_mean={np.mean(clean) if clean else float('nan'):.3f}")

if __name__ == "__main__":
    agg("results_onenet", ["exodrop", "onenet"])
    for met in ("mse", "mae"):
        print(f"--- results_mae metric={met}")
        agg("results_mae", ["exodrop", "r1", "r3", "r2v2", "r5", "oracle"], metric=met)
    agg("results_alt", ["exodrop", "r1", "r5"])

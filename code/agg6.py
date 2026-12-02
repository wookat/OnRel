"""Aggregate run6: (a) r_ewa vs r1 consistency on the main corruption grid,
(b) burst (intermittent corruption) sweep. All numbers relative to endo floor."""
import glob, json
from collections import defaultdict
import numpy as np

recs = [json.load(open(fp)) for fp in glob.glob("results6/*.json")]
print(f"{len(recs)} configs\n== main grid: MSE relative to endo (mean over markets/seeds; worst cell) ==")
for sec in ["grid", "burst"]:
    keys = sorted(recs[0][sec])
    print(f"\n-- {sec} --")
    print(f"{'corruption':22s}{'exodrop':>9s}{'r1':>9s}{'r_ewa':>9s}")
    worst = defaultdict(float)
    for key in keys:
        rel = {m: [] for m in ["exodrop", "r1", "r_ewa"]}
        for r in recs:
            e = r[sec][key]["endo"]
            for m in rel:
                rel[m].append(r[sec][key][m] / e)
        print(f"{key:22s}" + "".join(f"{np.mean(rel[m]):9.3f}" for m in rel))
        for m in rel:
            worst[m] = max(worst[m], max(rel[m]))
    print("worst single cell:     " + "".join(f"{worst[m]:9.3f}" for m in ["exodrop", "r1", "r_ewa"]))
print("\n== r_ewa vs r1 agreement on grid (per-cell ratio r_ewa/r1) ==")
ratios = [r["grid"][k]["r_ewa"] / r["grid"][k]["r1"] for r in recs for k in r["grid"]]
print(f"mean {np.mean(ratios):.4f}  median {np.median(ratios):.4f}  max {np.max(ratios):.4f}  min {np.min(ratios):.4f}")

"""Dataset-cluster-level bootstrap CIs (reviewer request): resample the 7
dataset clusters (5 EPF markets + ETTh1 + weather) with replacement and
report 95% percentile CIs for the corrupted-cell mean ratio of OnRel-S/G/B
and ExoDrop (vs endo) and the mean paired improvement of OnRel-S over
ExoDrop, using seed-averaged (backbone x corruption) blocks within cluster.
Reads results2/ (EPF, seeds 0-2) and results5/ (ETTh1/weather)."""
import glob, json, re
import numpy as np
from collections import defaultdict

USE = ["lag_6", "missing_0.5", "missing_1.0", "noise_0.5", "noise_1.0",
       "stale_0.5", "stale_1.0"]
seeds = {"0", "1", "2"}

clusters = defaultdict(lambda: defaultdict(list))   # cluster -> (backbone) -> recs
for f in glob.glob("results2/*_s*.json") + glob.glob("results5/*_s*.json"):
    if re.search(r"_s(\d+)\.json", f).group(1) not in seeds:
        continue
    r = json.load(open(f))
    clusters[r["market"]][r["backbone"]].append(r)

METHODS = ["r1", "r3", "r5", "exodrop"]
def cluster_blocks(cl):
    """Return dict method -> array of seed-mean corrupted ratios (vs endo),
    one entry per (backbone, corruption) block in this cluster."""
    out = {m: [] for m in METHODS}
    for bb, rs in clusters[cl].items():
        for c in USE:
            if not all(c in r["grid"] for r in rs):
                continue
            for m in METHODS:
                out[m].append(np.mean([r["grid"][c][m] / r["grid"][c]["endo"]
                                       for r in rs]))
    return {m: np.array(v) for m, v in out.items()}

names = sorted(clusters)
print("clusters:", names)
blocks = {cl: cluster_blocks(cl) for cl in names}
for cl in names:
    print(cl, {m: round(float(blocks[cl][m].mean()), 4) for m in METHODS},
          "n_blocks", len(blocks[cl]["r1"]))

rng = np.random.default_rng(0)
B = 10000
stats = {m: [] for m in METHODS}
imp = []
for _ in range(B):
    pick = rng.choice(names, size=len(names), replace=True)
    for m in METHODS:
        stats[m].append(np.mean([blocks[cl][m].mean() for cl in pick]))
    imp.append(np.mean([np.mean(1 - blocks[cl]["r1"] / blocks[cl]["exodrop"])
                        for cl in pick]))

def ci(a):
    a = np.array(a)
    return float(np.mean(a)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

for m in METHODS:
    mu, lo, hi = ci(stats[m])
    print(f"{m:8} corrupted mean ratio: {mu:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
mu, lo, hi = ci(imp)
print(f"OnRel-S improvement over ExoDrop: {mu*100:.2f}%  95% CI [{lo*100:.2f}%, {hi*100:.2f}%]")

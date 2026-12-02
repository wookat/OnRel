"""Phase 3 significance: paired Wilcoxon signed-rank across (market,backbone,seed) cells
for each corruption, method vs exodrop baseline. Uses results2/*.json."""
import glob, json, sys
import numpy as np
from collections import defaultdict
from scipy import stats

def main(res_dir="results2"):
    recs = [json.load(open(f)) for f in glob.glob(f"{res_dir}/*_s*.json")]
    methods = ["r1", "r3", "r2v2", "r5"]
    corrs = sorted({c for r in recs for c in r["grid"]})
    print(f"{'corr':12} {'n':>3}" + "".join(f"{m + ' W-p':>12}{m + ' win%':>10}" for m in methods))
    for c in corrs:
        base = [r["grid"][c]["exodrop"] for r in recs if c in r["grid"]]
        row = f"{c:12} {len(base):3}"
        for m in methods:
            ours = [r["grid"][c][m] for r in recs if c in r["grid"]]
            d = np.array(base) - np.array(ours)          # >0 => ours better
            p = stats.wilcoxon(d).pvalue if np.abs(d).sum() > 0 else 1.0
            row += f"{p:12.2e}{100 * (d > 0).mean():9.0f}%"
        print(row)
    # also vs endo for corrupted settings
    print("\nvs endo (should be >= endo i.e. never-worse claim):")
    print(f"{'corr':12} {'n':>3}" + "".join(f"{m + ' W-p':>12}{m + ' win%':>10}" for m in methods))
    for c in corrs:
        base = [r["grid"][c]["endo"] for r in recs if c in r["grid"]]
        row = f"{c:12} {len(base):3}"
        for m in methods:
            ours = [r["grid"][c][m] for r in recs if c in r["grid"]]
            d = np.array(base) - np.array(ours)
            p = stats.wilcoxon(d).pvalue if np.abs(d).sum() > 0 else 1.0
            row += f"{p:12.2e}{100 * (d > 0).mean():9.0f}%"
        print(row)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results2")

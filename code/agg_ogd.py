"""Aggregate OGD-over-g baseline results (results_ogd/*.json):
seed-mean cell ratios vs endo; clean mean, corrupted mean, worst cell."""
import glob, json, sys
import numpy as np
from collections import defaultdict

def main(res_dir="results_ogd"):
    recs = [json.load(open(f)) for f in glob.glob(f"{res_dir}/*_s*.json")]
    print("n_recs", len(recs))
    blocks = defaultdict(list)
    for r in recs:
        blocks[(r["market"], r["backbone"])].append(r)
    methods = ["exodrop", "ogd", "ogd_d", "r1"]
    corrs = sorted({c for r in recs for c in r["grid"]})
    use = [c for c in corrs if c != "none_0.0" and c != "lag_24"]
    print(f"{'method':8}{'clean mean':>12}{'corr mean':>12}{'worst cell':>12}{'worst cond':>22}")
    for m in methods:
        clean, corr, worst = [], [], (None, -1)
        for (mk, bb), rs in blocks.items():
            cl = np.mean([r["grid"]["none_0.0"][m] / r["grid"]["none_0.0"]["endo"] for r in rs])
            clean.append(cl)
            for c in use:
                mu = np.mean([r["grid"][c][m] / r["grid"][c]["endo"] for r in rs])
                corr.append(mu)
                if mu > worst[1]:
                    worst = (f"{mk}/{bb}/{c}", mu)
        print(f"{m:8}{np.mean(clean):12.3f}{np.mean(corr):12.3f}{worst[1]:12.3f}{worst[0]:>22}")
    # per-family worst
    print("\nper-condition worst seed-mean cell:")
    print(f"{'cond':14}" + "".join(f"{m:>10}" for m in methods))
    for c in use + ["none_0.0"]:
        row = f"{c:14}"
        for m in methods:
            w = max(np.mean([r["grid"][c][m] / r["grid"][c]["endo"] for r in rs])
                    for (mk, bb), rs in blocks.items())
            row += f"{w:10.3f}"
        print(row)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_ogd")

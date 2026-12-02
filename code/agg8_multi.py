"""P0-1 aggregation: real-trace replay (results8) and TTA baselines (results7)
per backbone. Ratios vs endo within each (market,backbone,seed) cell."""
import glob, json, sys
import numpy as np
from collections import defaultdict

def agg(res_dir, backbones):
    recs = [json.load(open(f)) for f in glob.glob(f"{res_dir}/*.json")]
    for bb in backbones:
        rs = [r for r in recs if r.get("backbone") == bb]
        if not rs:
            continue
        corrs = sorted({c for r in rs for c in r["grid"]})
        methods = [m for m in rs[0]["grid"][corrs[0]] if m != "endo"]
        print(f"===== {res_dir} backbone={bb} (n={len(rs)}) =====")
        for c in corrs:
            print(f"== {c} ==")
            # seed-mean per market
            per_mkt = defaultdict(lambda: defaultdict(list))
            for r in rs:
                if c not in r["grid"]:
                    continue
                for m in methods:
                    per_mkt[r["market"]][m].append(r["grid"][c][m] / r["grid"][c]["endo"])
            for m in methods:
                cell_means = [np.mean(v[m]) for v in per_mkt.values() if v[m]]
                allr = [x for v in per_mkt.values() for x in v[m]]
                if not allr:
                    continue
                print(f"{m:>10} mean={np.mean(allr):.3f} worstcell={max(cell_means):.3f} "
                      f"worstseed={max(allr):.3f} best={min(allr):.3f}")

for d in sys.argv[1:] or ["results8", "results7"]:
    agg(d, ["mlp", "linear", "tide"])

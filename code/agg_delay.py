import glob, json, sys
import numpy as np
from collections import defaultdict

recs = [json.load(open(f)) for f in glob.glob(sys.argv[1] + "/*.json")]
agg = defaultdict(list)
for r in recs:
    for c, e in r["grid"].items():
        agg[c].append(e)
ms = ["endo", "exodrop", "r1", "r2v2", "r5", "oracle"]
hdr = "corr"
print(f"{hdr:20}" + "".join(f"{m:>9}" for m in ms) + "  (ratio vs endo, mean over markets/seeds)")
for c in sorted(agg):
    e = {m: np.mean([x[m] for x in agg[c]]) for m in ms}
    print(f"{c:20}" + "".join(f"{e[m] / e['endo']:9.3f}" for m in ms))

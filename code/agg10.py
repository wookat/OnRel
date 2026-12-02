"""Aggregate A run10 (input-side detector baselines) and run11 (H=168)."""
import glob, json, sys
import numpy as np
from collections import defaultdict


def agg(dirname, keys):
    cells = defaultdict(list)   # (market, corruption) -> list over seeds of dict
    for fp in sorted(glob.glob(f"{dirname}/*.json")):
        r = json.load(open(fp))
        for corr, v in r["grid"].items():
            cells[(r["market"], corr)].append(v)
    per_corr = defaultdict(lambda: defaultdict(list))
    print(f"== {dirname}: {len(set(m for m,_ in cells))} markets, "
          f"{len(set(c for _,c in cells))} corruptions, "
          f"{len(next(iter(cells.values())))} seeds")
    worst = {k: (0, None) for k in keys if k != "endo"}
    for (mk, corr), vs in sorted(cells.items()):
        endo = np.mean([v["endo"] for v in vs])
        for k in keys:
            if k == "endo":
                continue
            ratio = np.mean([v[k] for v in vs]) / endo
            per_corr[corr][k].append(ratio)
            if ratio > worst[k][0]:
                worst[k] = (ratio, (mk, corr))
    hdr = "corruption      " + "".join(f"{k:>10s}" for k in keys if k != "endo")
    print(hdr)
    for corr in sorted(per_corr):
        row = f"{corr:16s}"
        for k in keys:
            if k == "endo":
                continue
            row += f"{np.mean(per_corr[corr][k]):10.3f}"
        print(row)
    print("MEAN over all cells:")
    for k in keys:
        if k == "endo":
            continue
        allv = [x for corr in per_corr for x in per_corr[corr][k]]
        print(f"  {k:10s} mean {np.mean(allv):.3f}  worst {worst[k][0]:.3f} @ {worst[k][1]}")
    if "flag_rate" in next(iter(cells.values()))[0]:
        fr = defaultdict(list)
        for (mk, corr), vs in cells.items():
            fr[corr].append(np.mean([v["flag_rate"] for v in vs]))
        print("flag rates:", {c: round(float(np.mean(v)), 3) for c, v in sorted(fr.items())})


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "results10"
    if "11" in d:
        agg(d, ["endo", "exodrop", "r1"])
    else:
        agg(d, ["endo", "exodrop", "r1", "ddmask", "ddswitch"])

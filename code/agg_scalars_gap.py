"""Aggregate the two protocols where scalar aggregators had never been run:
  (A) hydrology, 4 gauges  -> hydro_multi/results_scalars_hydro/{tag}_{bb}_s{seed}.json
      (flat dict: cond -> {method: mse})
  (B) long horizon H=168   -> results11_scalars/{mk}_{bb}_s{seed}.json
      (rec["grid"]: cond -> {method: mse})

Reports, per method: clean mean, corrupted mean, worst seed-averaged cell, and
how many seed-averaged corrupted cells cross the endogenous reference. A "cell" is
(dataset x backbone x condition), seed-averaged, as in the paper.

Dedup: at H=24 stale_1.0 and lag_24 produce identical inputs, so lag_24 is
dropped from the hydrology statistics (the paper's convention). At H=168 they
differ and both are kept.

Run from paper-a/:
    HOME=~ ~/anaconda3/envs/tsf-research/bin/python agg_scalars_gap.py
"""
import glob, json, os
from collections import defaultdict

import numpy as np

ORDER = ["endo", "exodrop", "r1", "ogd", "ogd_d", "egd", "fs", "boa",
         "mlpoly", "ftl"]
LABEL = {"endo": "endo (floor)", "exodrop": "ExoDrop", "r1": "OnRel-S",
         "ogd": "proj. OGD", "ogd_d": "OGD-decay", "egd": "OneNet-EGD",
         "fs": "Fixed-Share", "boa": "BOA", "mlpoly": "ML-Poly",
         "ftl": "FTL switch"}


def collect(files, grid_key=None, drop=()):
    """-> cells[(dataset, backbone, cond)][method] = list of per-seed ratios"""
    cells = defaultdict(lambda: defaultdict(list))
    for f in files:
        rec = json.load(open(f))
        grid = rec[grid_key] if grid_key else rec
        base = os.path.basename(f)[:-5]                 # tag_backbone_sN
        tag, bb, sd = base.rsplit("_", 2)
        for cond, d in grid.items():
            if cond in drop:
                continue
            for m, v in d.items():
                cells[(tag, bb, cond)][m].append(v / d["endo"])
    return cells


def report(name, cells):
    print(f"\n===== {name} "
          f"({len({(a, b) for a, b, _ in cells})} dataset x backbone cells, "
          f"{len(cells)} cells total) =====")
    print(f"{'method':14}{'clean':>9}{'corr.mean':>11}{'worst':>9}"
          f"{'>1':>7}  worst cell")
    for m in ORDER:
        clean, corr, worst, ncross, ncell = [], [], (None, -1), 0, 0
        for (tag, bb, cond), d in cells.items():
            if m not in d:
                continue
            mu = float(np.mean(d[m]))
            if cond == "none_0.0":
                clean.append(mu); continue
            corr.append(mu); ncell += 1
            if mu > 1.0:
                ncross += 1
            if mu > worst[1]:
                worst = (f"{tag}/{bb}/{cond}", mu)
        if not corr:
            continue
        print(f"{LABEL[m]:14}{np.mean(clean):9.3f}{np.mean(corr):11.3f}"
              f"{worst[1]:9.3f}{ncross:4d}/{ncell:<3d}  {worst[0]}")


def per_dataset_worst(name, cells):
    """Worst corrupted seed-averaged cell per (dataset, backbone) -- the
    quantity the paper's safety claim is about."""
    print(f"\n----- {name}: worst corrupted cell per dataset x backbone -----")
    keys = sorted({(a, b) for a, b, _ in cells})
    ms = [m for m in ORDER if m != "endo"]
    print(f"{'dataset/bb':22}" + "".join(f"{LABEL[m][:9]:>10}" for m in ms))
    for tag, bb in keys:
        row = []
        for m in ms:
            vals = [float(np.mean(d[m])) for (t, b, c), d in cells.items()
                    if (t, b) == (tag, bb) and c != "none_0.0" and m in d]
            row.append(max(vals) if vals else float("nan"))
        print(f"{tag + '/' + bb:22}" + "".join(f"{v:10.3f}" for v in row))


def mechanism_isolation(files):
    """Report the exact severe-hydrology cell used for component isolation."""
    if not files:
        return
    cells = collect(files)
    key = ("hydro", "mlp", "stale_1.0")
    methods = [
        "exodrop", "ogd", "egd", "boa", "r1", "ogd_m", "mask_only",
    ]
    print("\n===== HYDROLOGY MECHANISM ISOLATION "
          "(headline gauge, MLP, stale_1.0) =====")
    for method in methods:
        values = cells[key][method]
        print(f"{method:12} {np.mean(values):.6f}  "
              f"seeds={len(values)} range=[{min(values):.6f},{max(values):.6f}]")


def main():
    hy = sorted(glob.glob("hydro_multi/results_scalars_hydro/*_s*.json"))
    if hy:
        cells = collect(hy, drop=("lag_24",))
        report("HYDROLOGY (H=24, lag_24 deduped)", cells)
        per_dataset_worst("HYDROLOGY", cells)
    else:
        print("no hydrology results yet")
    mechanism_isolation(sorted(
        glob.glob("hydro_multi/results_mech_mask/hydro_*_s*.json")
    ))
    h1 = sorted(glob.glob("results11_scalars/*_s*.json"))
    if h1:
        cells = collect(h1, grid_key="grid")
        report("EPF H=168 (stale_1.0 and lag_24 both kept)", cells)
        per_dataset_worst("EPF H=168", cells)
    else:
        print("\nno H=168 results yet")


if __name__ == "__main__":
    main()

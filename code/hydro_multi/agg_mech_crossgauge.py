"""Validate and aggregate the cross-gauge hydrology mechanism replication."""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


PROTOCOL = "hydro-crossgauge-mechanism-v1"
GAUGES = ("hydro11532500", "hydro12134500", "hydro14301000")
SEEDS = (0, 1, 2)
METHODS = ("exodrop", "mask_only", "ogd", "ogd_m", "r1")
LABELS = {
    "exodrop": "ExoDrop",
    "mask_only": "Mask-only",
    "ogd": "Projected OGD",
    "ogd_m": "Projected OGD + same masks",
    "r1": "OnRel-S",
}
BASELINE_METHODS = ("endo", "exodrop", "ogd", "r1")


def result_path(root, gauge, seed):
    return os.path.join(root, f"{gauge}_mlp_s{seed}.json")


def load_new(root):
    records = {}
    expected = {
        result_path(root, gauge, seed)
        for gauge in GAUGES for seed in SEEDS
    }
    actual = set(glob.glob(os.path.join(root, "*_mlp_s*.json")))
    extra = sorted(actual - expected)
    if extra:
        raise RuntimeError(f"unexpected result files: {extra}")
    for gauge in GAUGES:
        for seed in SEEDS:
            path = result_path(root, gauge, seed)
            if not os.path.exists(path):
                raise RuntimeError(f"missing result: {path}")
            with open(path) as f:
                rec = json.load(f)
            if rec.get("protocol") != PROTOCOL:
                raise RuntimeError(f"wrong protocol in {path}")
            if (rec.get("gauge"), rec.get("backbone"), rec.get("seed")) != (
                    gauge, "mlp", seed):
                raise RuntimeError(f"identity mismatch in {path}")
            metrics = rec["grid"]["stale_1.0"]
            needed = {"endo", *METHODS}
            if not needed.issubset(metrics):
                raise RuntimeError(f"missing methods in {path}: {needed - metrics.keys()}")
            records[(gauge, seed)] = rec
    return records


def validate_old(records, old_root, rtol, atol):
    print("===== REPRODUCTION CHECK AGAINST PRE-EXISTING RESULTS =====")
    print(f"tolerance: atol={atol:g}, rtol={rtol:g}")
    failures = []
    for gauge in GAUGES:
        for seed in SEEDS:
            old_path = os.path.join(old_root, f"{gauge}_mlp_s{seed}.json")
            with open(old_path) as f:
                old = json.load(f)["stale_1.0"]
            new = records[(gauge, seed)]["grid"]["stale_1.0"]
            diffs = []
            for method in BASELINE_METHODS:
                ok = np.isclose(new[method], old[method], rtol=rtol, atol=atol)
                rel = abs(new[method] - old[method]) / max(abs(old[method]), 1e-30)
                diffs.append(f"{method}={rel:.2e}")
                if not ok:
                    failures.append((gauge, seed, method, old[method], new[method]))
            print(f"{gauge} seed={seed}: " + " ".join(diffs))
    if failures:
        raise RuntimeError(f"baseline reproduction check failed: {failures}")
    print("baseline reproduction: PASS")


def report(records):
    values = defaultdict(lambda: defaultdict(list))
    print("\n===== SEVERE STALENESS MECHANISM ISOLATION =====")
    print("Ratios are full-stream MSE divided by the same-seed endogenous reference.")
    print(f"{'gauge':16} {'method':28} {'mean':>9} {'seed range':>21}")
    for gauge in GAUGES:
        for seed in SEEDS:
            d = records[(gauge, seed)]["grid"]["stale_1.0"]
            for method in METHODS:
                values[gauge][method].append(d[method] / d["endo"])
        for method in METHODS:
            v = np.asarray(values[gauge][method])
            print(f"{gauge:16} {LABELS[method]:28} {v.mean():9.6f} "
                  f"[{v.min():.6f}, {v.max():.6f}]")
        print()

    print("===== CROSS-GAUGE SUMMARY (equal weight per gauge after seed mean) =====")
    print(f"{'method':28} {'mean':>9} {'worst gauge':>14} {'worst':>9} {'< floor':>9}")
    for method in METHODS:
        per_gauge = {
            gauge: float(np.mean(values[gauge][method]))
            for gauge in GAUGES
        }
        worst_gauge = max(per_gauge, key=per_gauge.get)
        below = sum(v < 1.0 for v in per_gauge.values())
        print(f"{LABELS[method]:28} {np.mean(list(per_gauge.values())):9.6f} "
              f"{worst_gauge:>14} {per_gauge[worst_gauge]:9.6f} "
              f"{below:>6}/3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_mech_crossgauge_v1")
    ap.add_argument("--old-root", default="results_scalars_hydro")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-9)
    args = ap.parse_args()
    records = load_new(args.root)
    validate_old(records, args.old_root, args.rtol, args.atol)
    report(records)


if __name__ == "__main__":
    main()

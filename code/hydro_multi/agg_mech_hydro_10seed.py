"""Validate and aggregate the 4-gauge, 10-seed hydrology mechanism audit."""
import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict

import numpy as np


GAUGES = ("hydro", "hydro11532500", "hydro12134500", "hydro14301000")
CONDITIONS = ("none_0.0", "stale_1.0")
SEEDS = tuple(range(10))
METHODS = ("exodrop", "mask_only", "ogd", "ogd_m", "r1")
LABELS = {
    "exodrop": "ExoDrop",
    "mask_only": "Mask-only",
    "ogd": "Projected OGD",
    "ogd_m": "Projected OGD + same masks",
    "r1": "OnRel-S",
}
CHECK_METHODS = ("endo", "exodrop", "ogd", "r1")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_result(root, gauge, seed, condition):
    path = os.path.join(
        root, f"{gauge}_mlp_s{seed}_{condition}.json",
    )
    with open(path) as f:
        rec = json.load(f)
    identity = (
        rec.get("protocol"), rec.get("gauge"), rec.get("backbone"),
        rec.get("seed"), rec.get("condition"),
    )
    expected = (
        "hydro-mechanism-10seed-v1", gauge, "mlp", seed, condition,
    )
    if identity != expected:
        raise RuntimeError(f"identity mismatch in {path}")
    trace = rec.get("trace", {})
    npz_path = os.path.join(root, trace.get("file", ""))
    if not os.path.exists(npz_path) or sha256(npz_path) != trace.get("sha256"):
        raise RuntimeError(f"trace integrity mismatch for {path}")
    with np.load(npz_path) as arrays:
        if (len(arrays["origin"]) != trace.get("origins")
                or arrays["keep"].shape != (trace.get("origins"), 2)):
            raise RuntimeError(f"trace shape mismatch for {path}")
        for method, value in rec["metrics"].items():
            key = f"loss_{method}"
            if key in arrays and not np.isclose(
                    arrays[key].mean(), value, rtol=0, atol=1e-15):
                raise RuntimeError(f"trace aggregate mismatch: {path} {method}")
    return rec["metrics"], path, rec["trace"]


def load_all(root):
    expected_stems = {
        f"{gauge}_mlp_s{seed}_{condition}"
        for gauge in GAUGES for seed in SEEDS for condition in CONDITIONS
    }
    for suffix in ("json", "npz"):
        actual = {
            os.path.basename(path)[:-(len(suffix) + 1)]
            for path in glob.glob(os.path.join(root, f"*.{suffix}"))
        }
        if actual != expected_stems:
            raise RuntimeError(
                f"{suffix} result-set mismatch: "
                f"missing={sorted(expected_stems - actual)}, "
                f"extra={sorted(actual - expected_stems)}"
            )
    records, sources, traces = {}, {}, {}
    for gauge in GAUGES:
        for seed in SEEDS:
            for condition in CONDITIONS:
                metrics, path, trace = load_result(
                    root, gauge, seed, condition,
                )
                needed = {"endo", *METHODS}
                if not needed.issubset(metrics):
                    raise RuntimeError(f"missing methods in {path}")
                records[(gauge, seed, condition)] = metrics
                sources[(gauge, seed, condition)] = path
                traces[(gauge, seed, condition)] = trace
    return records, sources, traces


def validate_extension(records, old_root, rtol, atol):
    print("===== SEEDS 0-2 REPRODUCTION CHECK =====")
    print(f"tolerance: atol={atol:g}, rtol={rtol:g}")
    failures = []
    for gauge in GAUGES:
        for seed in range(3):
            old_path = os.path.join(old_root, f"{gauge}_mlp_s{seed}.json")
            with open(old_path) as f:
                old = json.load(f)
            for condition in CONDITIONS:
                new = records[(gauge, seed, condition)]
                diffs = []
                for method in CHECK_METHODS:
                    ok = np.isclose(
                        new[method], old[condition][method],
                        rtol=rtol, atol=atol,
                    )
                    rel = abs(new[method] - old[condition][method]) / max(
                        abs(old[condition][method]), 1e-30,
                    )
                    diffs.append(f"{method}={rel:.2e}")
                    if not ok:
                        failures.append((
                            gauge, seed, condition, method,
                            old[condition][method], new[method],
                        ))
                print(f"{gauge} seed={seed} {condition}: " + " ".join(diffs))
    if failures:
        raise RuntimeError(f"reproduction check failed: {failures}")
    print("seed 0-2 reproduction: PASS")


def summarize(records, seeds, title):
    ratios = defaultdict(lambda: defaultdict(list))
    print(f"\n===== {title} =====")
    print("Every value is a per-seed full-stream MSE / same-seed endo ratio.")
    print(f"{'gauge':16} {'condition':11} {'method':28} {'mean':>9} {'range':>21}")
    for gauge in GAUGES:
        for condition in CONDITIONS:
            for method in METHODS:
                vals = [
                    records[(gauge, seed, condition)][method]
                    / records[(gauge, seed, condition)]["endo"]
                    for seed in seeds
                ]
                ratios[(gauge, condition)][method] = vals
                print(f"{gauge:16} {condition:11} {LABELS[method]:28} "
                      f"{np.mean(vals):9.6f} "
                      f"[{min(vals):.6f}, {max(vals):.6f}]")
            print()

    print(f"----- {title}: stale mechanism contrasts -----")
    print(f"{'gauge':16} {'OGD+masks - OGD':>18} {'OnRel-S':>10} "
          f"{'OGD+masks':>11} {'mask-only':>11}")
    for gauge in GAUGES:
        stale = ratios[(gauge, "stale_1.0")]
        delta = np.mean(stale["ogd_m"]) - np.mean(stale["ogd"])
        print(f"{gauge:16} {delta:18.6f} {np.mean(stale['r1']):10.6f} "
              f"{np.mean(stale['ogd_m']):11.6f} "
              f"{np.mean(stale['mask_only']):11.6f}")


def confirmatory_decision(records):
    """Evaluate thresholds frozen before seeds 3--9 were launched."""
    seeds = range(3, 10)

    def mean_ratio(gauge, condition, method):
        return float(np.mean([
            records[(gauge, seed, condition)][method]
            / records[(gauge, seed, condition)]["endo"]
            for seed in seeds
        ]))

    print("\n===== PRE-REGISTERED CONFIRMATORY DECISION (SEEDS 3-9) =====")
    all_pass = True
    for gauge in GAUGES:
        ogd = mean_ratio(gauge, "stale_1.0", "ogd")
        ogd_m = mean_ratio(gauge, "stale_1.0", "ogd_m")
        relative = ogd_m / ogd - 1.0
        if gauge == "hydro14301000":
            passed = relative <= -0.02
            criterion = "relative improvement >=2%"
        else:
            passed = relative <= 0.02
            criterion = "relative degradation <=2%"
        all_pass &= passed
        print(f"{gauge}: stale ogd_m/ogd-1={relative:+.4%}; "
              f"{criterion}: {'PASS' if passed else 'FAIL'}")

        clean_ogd = mean_ratio(gauge, "none_0.0", "ogd")
        clean_ogd_m = mean_ratio(gauge, "none_0.0", "ogd_m")
        clean_relative = clean_ogd_m / clean_ogd - 1.0
        clean_pass = clean_relative <= 0.02
        all_pass &= clean_pass
        print(f"{gauge}: clean ogd_m/ogd-1={clean_relative:+.4%}; "
              f"clean degradation <=2%: {'PASS' if clean_pass else 'FAIL'}")

        floor_pass = ogd_m <= 1.05
        all_pass &= floor_pass
        print(f"{gauge}: stale ogd_m/floor={ogd_m:.6f}; "
              f"<=1.05: {'PASS' if floor_pass else 'FAIL'}")
    print(f"joint confirmatory decision: {'PASS' if all_pass else 'FAIL'}")


def summarize_traces(traces, seeds, title):
    print(f"\n===== {title}: MASK AND GATE DIAGNOSTICS =====")
    print(f"{'gauge':16} {'condition':11} {'keep ch0':>10} {'keep ch1':>10} "
          f"{'OGD mean':>10} {'OGD final':>10} {'OnRel mean':>11}")
    for gauge in GAUGES:
        for condition in CONDITIONS:
            rows = [traces[(gauge, seed, condition)] for seed in seeds]
            keep = np.asarray([row["channel_keep_rate"] for row in rows])
            print(f"{gauge:16} {condition:11} {keep[:, 0].mean():10.4f} "
                  f"{keep[:, 1].mean():10.4f} "
                  f"{np.mean([r['ogd_gate_mean'] for r in rows]):10.4f} "
                  f"{np.mean([r['ogd_gate_final'] for r in rows]):10.4f} "
                  f"{np.mean([r['onrel_gate_mean'] for r in rows]):11.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_mech_hydro_10seed_v1")
    ap.add_argument("--old-root", default="results_scalars_hydro")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-9)
    args = ap.parse_args()
    records, _, traces = load_all(args.root)
    validate_extension(records, args.old_root, args.rtol, args.atol)
    summarize(records, range(3), "EXTENSION SEEDS 0-2")
    summarize(records, range(3, 10), "CONFIRMATORY SEEDS 3-9")
    summarize(records, range(10), "ALL SEEDS 0-9")
    confirmatory_decision(records)
    summarize_traces(traces, range(3, 10), "CONFIRMATORY SEEDS 3-9")


if __name__ == "__main__":
    main()

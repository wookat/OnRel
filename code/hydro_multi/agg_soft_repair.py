"""Validate and aggregate continuous soft-repair experiments."""

import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict

import numpy as np


PROTOCOL = "hydro-soft-repair-explore-v1"
GAUGES = (
    "hydro",
    "hydro11532500",
    "hydro12134500",
    "hydro14301000",
)
CONDITIONS = ("none_0.0", "stale_1.0")
METHODS = (
    "ogd",
    "ogd_hard",
    "ogd_soft_sqrt",
    "ogd_soft_linear",
    "onrel_hard",
    "onrel_soft_sqrt",
    "onrel_soft_linear",
)
LABELS = {
    "ogd": "Raw OGD",
    "ogd_hard": "Hard OGD",
    "ogd_soft_sqrt": "Soft OGD (RMSE)",
    "ogd_soft_linear": "Soft OGD (MSE)",
    "onrel_hard": "Hard OnRel",
    "onrel_soft_sqrt": "Soft OnRel (RMSE)",
    "onrel_soft_linear": "Soft OnRel (MSE)",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def expected_stems(seeds):
    return {
        f"{gauge}_mlp_s{seed}_{condition}"
        for gauge in GAUGES
        for seed in seeds
        for condition in CONDITIONS
    }


def load_all(root, seeds):
    expected = expected_stems(seeds)
    for suffix in ("json", "npz"):
        actual = {
            os.path.basename(path)[:-(len(suffix) + 1)]
            for path in glob.glob(os.path.join(root, f"*.{suffix}"))
        }
        if actual != expected:
            raise RuntimeError(
                f"{suffix} result mismatch: "
                f"missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )

    records = {}
    for gauge in GAUGES:
        for seed in seeds:
            for condition in CONDITIONS:
                stem = f"{gauge}_mlp_s{seed}_{condition}"
                json_path = os.path.join(root, stem + ".json")
                with open(json_path) as f:
                    rec = json.load(f)
                identity = (
                    rec.get("protocol"),
                    rec.get("gauge"),
                    rec.get("backbone"),
                    rec.get("seed"),
                    rec.get("condition"),
                )
                expected_identity = (
                    PROTOCOL,
                    gauge,
                    "mlp",
                    seed,
                    condition,
                )
                if identity != expected_identity:
                    raise RuntimeError(f"identity mismatch: {json_path}")

                needed = {"endo", "exodrop", *METHODS}
                if not needed.issubset(rec.get("metrics", {})):
                    raise RuntimeError(f"missing metrics: {json_path}")
                trace = rec.get("trace", {})
                npz_path = os.path.join(root, trace.get("file", ""))
                if (
                    not os.path.exists(npz_path)
                    or sha256(npz_path) != trace.get("sha256")
                ):
                    raise RuntimeError(f"trace hash mismatch: {json_path}")

                with np.load(npz_path) as arrays:
                    if len(arrays["origin"]) != trace.get("origins"):
                        raise RuntimeError(f"trace length mismatch: {json_path}")
                    for method, value in rec["metrics"].items():
                        key = f"loss_{method}"
                        if key in arrays and not np.isclose(
                            arrays[key].mean(),
                            value,
                            rtol=0,
                            atol=1e-15,
                        ):
                            raise RuntimeError(
                                f"trace aggregate mismatch: "
                                f"{json_path} {method}"
                            )
                records[(gauge, seed, condition)] = rec
    return records


def verify_shared(records, seeds, reference_root):
    mapping = {
        "endo": "endo",
        "exodrop": "exodrop",
        "ogd": "ogd",
        "ogd_hard": "ogd_m",
        "onrel_hard": "r1",
    }
    maximum = 0.0
    for gauge in GAUGES:
        for seed in seeds:
            for condition in CONDITIONS:
                stem = f"{gauge}_mlp_s{seed}_{condition}.json"
                with open(os.path.join(reference_root, stem)) as f:
                    reference = json.load(f)
                metrics = records[(gauge, seed, condition)]["metrics"]
                for current, old in mapping.items():
                    maximum = max(
                        maximum,
                        abs(metrics[current] - reference["metrics"][old]),
                    )
    if maximum != 0.0:
        raise RuntimeError(
            f"shared-method reproduction mismatch: max_abs={maximum}"
        )
    print(f"shared-method exact reproduction: PASS (max_abs={maximum:.1e})")


def ratios(records, seeds):
    values = defaultdict(lambda: defaultdict(list))
    for gauge in GAUGES:
        for condition in CONDITIONS:
            for seed in seeds:
                metrics = records[(gauge, seed, condition)]["metrics"]
                endo = metrics["endo"]
                for method in METHODS:
                    values[(gauge, condition)][method].append(
                        metrics[method] / endo
                    )
    return values


def mean(values, gauge, condition, method):
    return float(np.mean(values[(gauge, condition)][method]))


def print_table(values):
    print("\n===== FULL-STREAM MSE / SAME-SEED ENDOGENOUS REFERENCE =====")
    print(
        f"{'gauge':16} {'condition':11} "
        + " ".join(f"{LABELS[m]:>19}" for m in METHODS)
    )
    for gauge in GAUGES:
        for condition in CONDITIONS:
            row = [
                f"{mean(values, gauge, condition, method):19.6f}"
                for method in METHODS
            ]
            print(f"{gauge:16} {condition:11} " + " ".join(row))

    print("\n===== MACRO MEAN OVER EIGHT CELLS =====")
    for method in METHODS:
        macro = float(np.mean([
            mean(values, gauge, condition, method)
            for gauge in GAUGES
            for condition in CONDITIONS
        ]))
        print(f"{LABELS[method]:21} {macro:.6f}")


def evaluate_primary(values, primary, headline_min_gain):
    raw_method = "ogd"
    hard_method = "ogd_hard"
    print(f"\n===== PRIMARY CHECK: {LABELS[primary]} =====")
    passed = True

    headline_raw = mean(
        values,
        "hydro",
        "stale_1.0",
        raw_method,
    )
    headline_soft = mean(
        values,
        "hydro",
        "stale_1.0",
        primary,
    )
    headline_gain = 1.0 - headline_soft / headline_raw
    criterion1 = (
        headline_soft <= 1.05
        and headline_gain >= headline_min_gain
    )
    passed &= criterion1
    print(
        "1 headline safety+gain: "
        f"soft={headline_soft:.6f}, "
        f"gain_vs_raw={headline_gain:.2%}: "
        f"{'PASS' if criterion1 else 'FAIL'}"
    )

    criterion2 = True
    criterion3 = True
    for gauge in GAUGES:
        for condition in CONDITIONS:
            raw = mean(values, gauge, condition, raw_method)
            hard = mean(values, gauge, condition, hard_method)
            soft = mean(values, gauge, condition, primary)
            if raw < hard:
                relative = soft / raw - 1.0
                cell_pass = relative <= 0.02
                criterion2 &= cell_pass
                print(
                    f"2 raw-best {gauge}/{condition}: "
                    f"soft/raw-1={relative:+.2%}: "
                    f"{'PASS' if cell_pass else 'FAIL'}"
                )
            elif hard < raw:
                relative_hard = soft / hard - 1.0
                improvement_raw = 1.0 - soft / raw
                cell_pass = (
                    relative_hard <= 0.02
                    or improvement_raw >= 0.02
                )
                criterion3 &= cell_pass
                print(
                    f"3 hard-best {gauge}/{condition}: "
                    f"soft/hard-1={relative_hard:+.2%}, "
                    f"gain_vs_raw={improvement_raw:+.2%}: "
                    f"{'PASS' if cell_pass else 'FAIL'}"
                )
    passed &= criterion2
    passed &= criterion3

    macro = {}
    for method in (raw_method, hard_method, primary):
        macro[method] = float(np.mean([
            mean(values, gauge, condition, method)
            for gauge in GAUGES
            for condition in CONDITIONS
        ]))
    criterion4 = (
        macro[primary] <= macro[raw_method]
        and macro[primary] <= macro[hard_method]
    )
    passed &= criterion4
    print(
        "4 macro mean: "
        f"raw={macro[raw_method]:.6f}, "
        f"hard={macro[hard_method]:.6f}, "
        f"soft={macro[primary]:.6f}: "
        f"{'PASS' if criterion4 else 'FAIL'}"
    )
    print(f"\nJOINT PRIMARY CHECK: {'PASS' if passed else 'FAIL'}")
    return passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--seed-end", type=int, required=True)
    ap.add_argument(
        "--reference-root",
        default=None,
        help="adaptive-repair root for exact shared-method reproduction",
    )
    ap.add_argument(
        "--primary",
        choices=("ogd_soft_sqrt", "ogd_soft_linear"),
        default="ogd_soft_sqrt",
    )
    ap.add_argument(
        "--headline-min-gain",
        type=float,
        default=0.05,
    )
    args = ap.parse_args()
    seeds = tuple(range(args.seed_start, args.seed_end + 1))
    records = load_all(args.root, seeds)
    print(
        f"validated {len(records)} JSON/NPZ pairs for "
        f"seeds {args.seed_start}--{args.seed_end}"
    )
    if args.reference_root:
        verify_shared(records, seeds, args.reference_root)
    values = ratios(records, seeds)
    print_table(values)
    evaluate_primary(values, args.primary, args.headline_min_gain)


if __name__ == "__main__":
    main()

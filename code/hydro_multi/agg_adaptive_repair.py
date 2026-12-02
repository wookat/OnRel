"""Validate and aggregate the frozen adaptive-repair confirmation matrix."""

import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict

import numpy as np


PROTOCOL = "hydro-adaptive-repair-explore-v1"
GAUGES = (
    "hydro",
    "hydro11532500",
    "hydro12134500",
    "hydro14301000",
)
SEEDS = tuple(range(10, 20))
CONDITIONS = ("none_0.0", "stale_1.0")
METHODS = ("ogd", "ogd_m", "ar_ctx", "r1", "ar_guard", "ar_project")
LABELS = {
    "ogd": "Raw OGD",
    "ogd_m": "Repaired OGD",
    "ar_ctx": "Adaptive repair",
    "r1": "OnRel-S",
    "ar_guard": "Anchor guard",
    "ar_project": "Anchor projection",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def expected_stems():
    return {
        f"{gauge}_mlp_s{seed}_{condition}"
        for gauge in GAUGES
        for seed in SEEDS
        for condition in CONDITIONS
    }


def load_all(root):
    expected = expected_stems()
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
        for seed in SEEDS:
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

                needed = {"endo", *METHODS}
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


def ratios(records):
    values = defaultdict(lambda: defaultdict(list))
    for gauge in GAUGES:
        for condition in CONDITIONS:
            for seed in SEEDS:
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
    print("===== FRESH SEEDS 10-19: FULL-STREAM MSE / SAME-SEED FLOOR =====")
    print(
        f"{'gauge':16} {'condition':11} "
        + " ".join(f"{LABELS[m]:>18}" for m in METHODS)
    )
    for gauge in GAUGES:
        for condition in CONDITIONS:
            row = [
                f"{mean(values, gauge, condition, method):18.6f}"
                for method in METHODS
            ]
            print(f"{gauge:16} {condition:11} " + " ".join(row))

    print("\n===== PER-SEED RANGE FOR ADAPTIVE REPAIR =====")
    for gauge in GAUGES:
        for condition in CONDITIONS:
            vals = values[(gauge, condition)]["ar_ctx"]
            print(
                f"{gauge:16} {condition:11} "
                f"mean={np.mean(vals):.6f} "
                f"range=[{min(vals):.6f}, {max(vals):.6f}]"
            )


def evaluate_criteria(values):
    print("\n===== FROZEN SUCCESS CRITERIA =====")
    passed = True

    headline_raw = mean(values, "hydro", "stale_1.0", "ogd")
    headline_adaptive = mean(values, "hydro", "stale_1.0", "ar_ctx")
    headline_gain = 1.0 - headline_adaptive / headline_raw
    criterion1 = headline_adaptive <= 1.05 and headline_gain >= 0.05
    passed &= criterion1
    print(
        "1 headline safety+gain: "
        f"adaptive={headline_adaptive:.6f}, "
        f"gain_vs_raw={headline_gain:.2%}: "
        f"{'PASS' if criterion1 else 'FAIL'}"
    )

    criterion2 = True
    criterion3 = True
    for gauge in GAUGES:
        for condition in CONDITIONS:
            raw = mean(values, gauge, condition, "ogd")
            repaired = mean(values, gauge, condition, "ogd_m")
            adaptive = mean(values, gauge, condition, "ar_ctx")
            if raw < repaired:
                relative = adaptive / raw - 1.0
                cell_pass = relative <= 0.02
                criterion2 &= cell_pass
                print(
                    f"2 raw-best {gauge}/{condition}: "
                    f"adaptive/raw-1={relative:+.2%}: "
                    f"{'PASS' if cell_pass else 'FAIL'}"
                )
            elif repaired < raw:
                relative_repaired = adaptive / repaired - 1.0
                improvement_raw = 1.0 - adaptive / raw
                cell_pass = (
                    relative_repaired <= 0.02
                    or improvement_raw >= 0.02
                )
                criterion3 &= cell_pass
                print(
                    f"3 repair-best {gauge}/{condition}: "
                    f"adaptive/repaired-1={relative_repaired:+.2%}, "
                    f"gain_vs_raw={improvement_raw:+.2%}: "
                    f"{'PASS' if cell_pass else 'FAIL'}"
                )
    passed &= criterion2
    passed &= criterion3

    macro = {}
    for method in ("ogd", "ogd_m", "ar_ctx"):
        macro[method] = float(np.mean([
            mean(values, gauge, condition, method)
            for gauge in GAUGES
            for condition in CONDITIONS
        ]))
    criterion4 = (
        macro["ar_ctx"] <= macro["ogd"]
        and macro["ar_ctx"] <= macro["ogd_m"]
    )
    passed &= criterion4
    print(
        "4 macro mean: "
        f"raw={macro['ogd']:.6f}, "
        f"repaired={macro['ogd_m']:.6f}, "
        f"adaptive={macro['ar_ctx']:.6f}: "
        f"{'PASS' if criterion4 else 'FAIL'}"
    )
    print(f"\nJOINT CONFIRMATORY DECISION: {'PASS' if passed else 'FAIL'}")
    return passed


def print_selector_diagnostics(records):
    print("\n===== SELECTOR DIAGNOSTICS =====")
    for gauge in GAUGES:
        for condition in CONDITIONS:
            rates = [
                records[(gauge, seed, condition)]["trace"][
                    "ctx_repair_rate"
                ]
                for seed in SEEDS
            ]
            print(
                f"{gauge:16} {condition:11} "
                f"repair_rate={np.mean(rates):.4f} "
                f"range=[{min(rates):.4f}, {max(rates):.4f}]"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default="results_adaptive_repair_confirm_v1",
    )
    args = ap.parse_args()
    records = load_all(args.root)
    values = ratios(records)
    print_table(values)
    evaluate_criteria(values)
    print_selector_diagnostics(records)


if __name__ == "__main__":
    main()

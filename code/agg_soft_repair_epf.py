"""Validate and aggregate the EPF soft-repair compatibility matrix."""

import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict

import numpy as np

from data import CORRUPTIONS, MARKETS
from models import BACKBONES


PROTOCOL = "epf-soft-repair-compat-v2"
CONDITIONS = tuple(
    f"{mode}_{strength}"
    for mode, strength in CORRUPTIONS
)
BACKBONE_NAMES = tuple(sorted(BACKBONES))
METHODS = (
    "ogd",
    "ogd_hard",
    "ogd_soft",
    "ogd_soft_sqrt",
    "onrel_hard",
    "onrel_soft",
)
LABELS = {
    "ogd": "Raw OGD",
    "ogd_hard": "Hard OGD",
    "ogd_soft": "Soft OGD",
    "ogd_soft_sqrt": "Soft OGD (RMSE)",
    "onrel_hard": "OnRel-S",
    "onrel_soft": "Soft OnRel",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def expected_stems(seeds):
    return {
        f"{market}_{backbone}_s{seed}_{condition}"
        for market in MARKETS
        for backbone in BACKBONE_NAMES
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
    for market in MARKETS:
        for backbone in BACKBONE_NAMES:
            for seed in seeds:
                for condition in CONDITIONS:
                    stem = (
                        f"{market}_{backbone}_s{seed}_{condition}"
                    )
                    json_path = os.path.join(root, stem + ".json")
                    with open(json_path) as f:
                        record = json.load(f)
                    identity = (
                        record.get("protocol"),
                        record.get("market"),
                        record.get("backbone"),
                        record.get("seed"),
                        record.get("condition"),
                    )
                    expected_identity = (
                        PROTOCOL,
                        market,
                        backbone,
                        seed,
                        condition,
                    )
                    if identity != expected_identity:
                        raise RuntimeError(
                            f"identity mismatch: {json_path}"
                        )

                    needed = {"endo", "exodrop", *METHODS}
                    if not needed.issubset(record.get("metrics", {})):
                        raise RuntimeError(
                            f"missing metrics: {json_path}"
                        )
                    trace = record.get("trace", {})
                    npz_path = os.path.join(
                        root,
                        trace.get("file", ""),
                    )
                    if (
                        not os.path.exists(npz_path)
                        or sha256(npz_path) != trace.get("sha256")
                    ):
                        raise RuntimeError(
                            f"trace hash mismatch: {json_path}"
                        )

                    with np.load(npz_path) as arrays:
                        if len(arrays["origin"]) != trace.get("origins"):
                            raise RuntimeError(
                                f"trace length mismatch: {json_path}"
                            )
                        for method, value in record["metrics"].items():
                            key = f"loss_{method}"
                            if key in arrays and not np.isclose(
                                arrays[key].mean(),
                                value,
                                rtol=0,
                                atol=1e-15,
                            ):
                                raise RuntimeError(
                                    "trace aggregate mismatch: "
                                    f"{json_path} {method}"
                                )
                    records[
                        (market, backbone, seed, condition)
                    ] = record
    return records


def verify_shared(records, seeds, reference_root):
    mapping = {
        "endo": "endo",
        "exodrop": "exodrop",
        "ogd": "ogd",
        "onrel_hard": "r1",
    }
    maximum = 0.0
    for market in MARKETS:
        for backbone in BACKBONE_NAMES:
            for seed in seeds:
                reference_path = os.path.join(
                    reference_root,
                    f"{market}_{backbone}_s{seed}.json",
                )
                with open(reference_path) as f:
                    reference = json.load(f)["grid"]
                for condition in CONDITIONS:
                    metrics = records[
                        (market, backbone, seed, condition)
                    ]["metrics"]
                    for current, old in mapping.items():
                        maximum = max(
                            maximum,
                            abs(
                                metrics[current]
                                - reference[condition][old]
                            ),
                        )
    tolerance = 1e-7
    if maximum > tolerance:
        raise RuntimeError(
            "shared-method reproduction mismatch: "
            f"max_abs={maximum:.3e} > {tolerance:.1e}"
        )
    print(
        "shared-method reproduction: PASS "
        f"(max_abs={maximum:.3e})"
    )


def cell_values(records, seeds):
    values = defaultdict(lambda: defaultdict(list))
    for market in MARKETS:
        for backbone in BACKBONE_NAMES:
            for condition in CONDITIONS:
                for seed in seeds:
                    metrics = records[
                        (market, backbone, seed, condition)
                    ]["metrics"]
                    denominator = metrics["endo"]
                    for method in METHODS:
                        values[
                            (market, backbone, condition)
                        ][method].append(
                            metrics[method] / denominator
                        )
    return values


def cell_mean(values, cell, method):
    return float(np.mean(values[cell][method]))


def cells(condition_filter=None, backbone_filter=None):
    output = []
    for market in MARKETS:
        for backbone in BACKBONE_NAMES:
            if (
                backbone_filter is not None
                and backbone != backbone_filter
            ):
                continue
            for condition in CONDITIONS:
                if (
                    condition_filter is not None
                    and not condition_filter(condition)
                ):
                    continue
                output.append((market, backbone, condition))
    return output


def aggregate(values, selected_cells, method):
    return float(np.mean([
        cell_mean(values, cell, method)
        for cell in selected_cells
    ]))


def print_summary(values):
    clean_cells = cells(lambda condition: condition == "none_0.0")
    corrupted_cells = cells(
        lambda condition: condition != "none_0.0"
    )
    all_cells = cells()

    print("\n===== GLOBAL SUMMARY: MEAN OF SEED-NORMALIZED CELLS =====")
    print(
        f"{'method':20} {'clean':>10} {'corrupted':>12} "
        f"{'macro':>10} {'worst':>10}"
    )
    for method in METHODS:
        print(
            f"{LABELS[method]:20} "
            f"{aggregate(values, clean_cells, method):10.6f} "
            f"{aggregate(values, corrupted_cells, method):12.6f} "
            f"{aggregate(values, all_cells, method):10.6f} "
            f"{max(cell_mean(values, cell, method) for cell in all_cells):10.6f}"
        )

    print("\n===== BY BACKBONE =====")
    print(
        f"{'backbone':10} {'method':20} {'clean':>10} "
        f"{'corrupted':>12} {'worst':>10}"
    )
    for backbone in BACKBONE_NAMES:
        backbone_clean = cells(
            lambda condition: condition == "none_0.0",
            backbone,
        )
        backbone_corrupt = cells(
            lambda condition: condition != "none_0.0",
            backbone,
        )
        backbone_all = cells(backbone_filter=backbone)
        for method in ("ogd", "ogd_hard", "ogd_soft", "onrel_hard"):
            print(
                f"{backbone:10} {LABELS[method]:20} "
                f"{aggregate(values, backbone_clean, method):10.6f} "
                f"{aggregate(values, backbone_corrupt, method):12.6f} "
                f"{max(cell_mean(values, cell, method) for cell in backbone_all):10.6f}"
            )


def evaluate_criteria(values):
    raw = "ogd"
    hard = "ogd_hard"
    soft = "ogd_soft"
    all_cells = cells()
    clean_cells = cells(lambda condition: condition == "none_0.0")
    corrupted_cells = cells(
        lambda condition: condition != "none_0.0"
    )

    print("\n===== FROZEN CROSS-DOMAIN SUCCESS CRITERIA =====")
    passed = True

    worst_soft = max(
        cell_mean(values, cell, soft)
        for cell in all_cells
    )
    criterion1 = worst_soft <= 1.05
    passed &= criterion1
    print(
        f"1 worst-cell safety: soft={worst_soft:.6f}: "
        f"{'PASS' if criterion1 else 'FAIL'}"
    )

    clean_relative = {
        cell: (
            cell_mean(values, cell, soft)
            / cell_mean(values, cell, raw)
            - 1.0
        )
        for cell in clean_cells
    }
    criterion2 = max(clean_relative.values()) <= 0.02
    passed &= criterion2
    worst_clean_cell = max(clean_relative, key=clean_relative.get)
    print(
        "2 per-cell clean cost: "
        f"max={clean_relative[worst_clean_cell]:+.2%} "
        f"at {'/'.join(worst_clean_cell)}: "
        f"{'PASS' if criterion2 else 'FAIL'}"
    )

    macro = {
        method: aggregate(values, all_cells, method)
        for method in (raw, hard, soft)
    }
    criterion3 = (
        macro[soft] <= macro[raw]
        and macro[soft] <= macro[hard]
    )
    passed &= criterion3
    print(
        "3 macro mean: "
        f"raw={macro[raw]:.6f}, hard={macro[hard]:.6f}, "
        f"soft={macro[soft]:.6f}: "
        f"{'PASS' if criterion3 else 'FAIL'}"
    )

    corrupted = {
        method: aggregate(values, corrupted_cells, method)
        for method in (raw, hard, soft)
    }
    criterion4 = (
        corrupted[soft] <= corrupted[raw]
        and corrupted[soft] <= corrupted[hard]
    )
    passed &= criterion4
    print(
        "4 corrupted mean: "
        f"raw={corrupted[raw]:.6f}, "
        f"hard={corrupted[hard]:.6f}, "
        f"soft={corrupted[soft]:.6f}: "
        f"{'PASS' if criterion4 else 'FAIL'}"
    )

    hard_harmful = []
    hard_helpful = []
    trade_failures = []
    for cell in corrupted_cells:
        raw_value = cell_mean(values, cell, raw)
        hard_value = cell_mean(values, cell, hard)
        soft_value = cell_mean(values, cell, soft)
        hard_change = hard_value / raw_value - 1.0
        if hard_change >= 0.02:
            hard_harmful.append(cell)
            if soft_value / raw_value - 1.0 > 0.02:
                trade_failures.append((
                    "harmful",
                    cell,
                    soft_value / raw_value - 1.0,
                ))
        elif hard_change <= -0.02:
            hard_helpful.append(cell)
            within_hard = soft_value / hard_value - 1.0 <= 0.02
            improves_raw = 1.0 - soft_value / raw_value >= 0.02
            if not (within_hard or improves_raw):
                trade_failures.append((
                    "helpful",
                    cell,
                    soft_value / hard_value - 1.0,
                ))
    criterion5 = not trade_failures
    passed &= criterion5
    print(
        "5 material hard-repair regimes: "
        f"harmful={len(hard_harmful)}, helpful={len(hard_helpful)}, "
        f"failures={len(trade_failures)}: "
        f"{'PASS' if criterion5 else 'FAIL'}"
    )
    for kind, cell, relative in trade_failures[:20]:
        print(
            f"  {kind} {'/'.join(cell)} relative={relative:+.2%}"
        )

    print(
        "\nJOINT CROSS-DOMAIN DECISION: "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--seed-start", required=True, type=int)
    parser.add_argument("--seed-end", required=True, type=int)
    parser.add_argument("--reference-root", default=None)
    args = parser.parse_args()

    seeds = tuple(range(args.seed_start, args.seed_end + 1))
    records = load_all(args.root, seeds)
    print(
        f"validated {len(records)} JSON/NPZ pairs for "
        f"seeds {args.seed_start}--{args.seed_end}"
    )
    if args.reference_root:
        verify_shared(records, seeds, args.reference_root)
    values = cell_values(records, seeds)
    print_summary(values)
    evaluate_criteria(values)


if __name__ == "__main__":
    main()

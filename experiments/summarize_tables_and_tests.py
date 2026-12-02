"""Aggregate confirmatory & diagnostic JSON results and run statistical significance tests."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from onrel.evaluation import cluster_bootstrap_ci, holm_bonferroni_adjust, paired_wilcoxon


def summarize_confirmatory_dir(results_dir: Path) -> None:
    """Summarize Table 2 confirmatory JSON bundles (Raw OGD vs Hard Repair vs OnRel)."""
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(results_dir.glob("*.json"))]
    if not records:
        print(f"No JSON records found in {results_dir}")
        return

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for rec in records:
        domain_id = rec.get("market") or rec.get("gauge", "unknown")
        grouped[(domain_id, rec["backbone"], rec["condition"])].append(rec)

    methods = ("raw_ogd", "hard_repair", "onrel")
    clean_cells: dict[str, list[float]] = {m: [] for m in methods}
    corrupt_cells: dict[str, list[float]] = {m: [] for m in methods}
    all_cells: dict[str, list[float]] = {m: [] for m in methods}

    for (_, _, cond), recs in sorted(grouped.items()):
        if cond == "lag_24":
            continue  # deduplicated at H=24 where lag_24 == stale_1.0 bitwise
        for m in methods:
            seed_ratios = [r["metrics"][m] / r["metrics"]["endo"] for r in recs]
            cell_mean = float(np.mean(seed_ratios))
            all_cells[m].append(cell_mean)
            if cond == "none_0.0":
                clean_cells[m].append(cell_mean)
            else:
                corrupt_cells[m].append(cell_mean)

    print(f"=== Confirmatory Summary ({results_dir}, {len(all_cells['onrel'])} deduplicated cells) ===")
    for m in methods:
        c_mean = float(np.mean(clean_cells[m])) if clean_cells[m] else float("nan")
        d_mean = float(np.mean(corrupt_cells[m])) if corrupt_cells[m] else float("nan")
        macro = float(np.mean(all_cells[m]))
        worst = float(np.max(all_cells[m]))
        print(f"  {m:12s} | Clean={c_mean:.4f} | Corrupt={d_mean:.4f} | Macro={macro:.4f} | Worst={worst:.4f}")


def summarize_diagnostic_dir(results_dir: Path) -> None:
    """Run blocked Wilcoxon + Holm-Bonferroni & cluster bootstrap CIs on Table 3 grids."""
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(results_dir.glob("*_s*.json"))]
    if not records:
        print(f"No diagnostic JSON records found in {results_dir}")
        return

    corrupted_conds = (
        "lag_6",
        "missing_0.5",
        "missing_1.0",
        "noise_0.5",
        "noise_1.0",
        "stale_0.5",
        "stale_1.0",
    )
    blocks: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        blocks[(rec["market"], rec["backbone"])].append(rec)

    pairs = (
        ("ratio_hard", "exodrop"),
        ("instance_gate", "exodrop"),
        ("hybrid_hard", "exodrop"),
        ("ratio_hard", "endo"),
    )
    summaries = []
    for method, base in pairs:
        m_vals, b_vals = [], []
        for rs in blocks.values():
            for cond in corrupted_conds:
                if all(cond in r["grid"] for r in rs):
                    m_vals.append(float(np.mean([r["grid"][cond][method] for r in rs])))
                    b_vals.append(float(np.mean([r["grid"][cond][base] for r in rs])))
        w = paired_wilcoxon(m_vals, b_vals)
        summaries.append((f"{method} vs {base}", w))

    adj_p = holm_bonferroni_adjust([s.p_value for _, s in summaries])
    print(f"=== Blocked Wilcoxon + Holm-Bonferroni ({results_dir}) ===")
    for (label, w), p_holm in zip(summaries, adj_p):
        print(
            f"  {label:28s} | n={w.n_pairs:3d} | win={w.win_rate_pct:5.1f}% "
            f"| p={w.p_value:.2e} | p_holm={p_holm:.2e}"
        )

    cluster_ratios: dict[str, list[float]] = defaultdict(list)
    for (market, _), rs in blocks.items():
        for cond in corrupted_conds:
            if all(cond in r["grid"] for r in rs):
                cluster_ratios[market].append(
                    float(np.mean([r["grid"][cond]["ratio_hard"] / r["grid"][cond]["endo"] for r in rs]))
                )
    if cluster_ratios:
        mean_r, lo, hi = cluster_bootstrap_ci({k: np.asarray(v) for k, v in cluster_ratios.items()})
        print(f"  Cluster bootstrap corrupted ratio (Ratio-Hard vs Endo): {mean_r:.3f} [{lo:.3f}, {hi:.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize OnRel outputs and run statistical tests.")
    parser.add_argument("--confirmatory-dir", default=None)
    parser.add_argument("--diagnostic-dir", default=None)
    args = parser.parse_args()

    if args.confirmatory_dir:
        summarize_confirmatory_dir(Path(args.confirmatory_dir))
    if args.diagnostic_dir:
        summarize_diagnostic_dir(Path(args.diagnostic_dir))


if __name__ == "__main__":
    main()

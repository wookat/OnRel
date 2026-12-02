"""Unified command-line interface for OnRel experiments, monitoring, and tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from onrel.config import MonitorConfig, TrainingConfig, WindowConfig
from onrel.data import (
    CANONICAL_EPF_CORRUPTIONS,
    EPF_MARKETS,
    HYDROLOGY_CONFIRMATORY_CORRUPTIONS,
    chronological_splits,
    load_epf_market,
    load_usgs_hydrology_gauge,
    standardize_series,
)
from onrel.evaluation import evaluate_confirmatory_stream, evaluate_diagnostic_stream
from onrel.models import train_frozen_branches
from onrel.monitoring import MixtureHoeffdingMonitor
from onrel.utils import relative_ratio, save_json_atomic, save_verified_bundle


def _cmd_epf_confirmatory(args: argparse.Namespace) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    window = WindowConfig(seq_len=args.seq_len, pred_len=args.pred_len)
    train_cfg = TrainingConfig(epochs=args.epochs)
    out_dir = Path(args.output_dir)

    for market in args.markets:
        raw = load_epf_market(market, args.data_dir)
        sp = chronological_splits(len(raw))
        data, _, _ = standardize_series(raw, sp.train_end)
        for seed in args.seeds:
            branches = train_frozen_branches(args.backbone, data, sp.train_end, device, seed, window=window, config=train_cfg)
            for corr in CANONICAL_EPF_CORRUPTIONS:
                res = evaluate_confirmatory_stream(branches, data, sp.val_end, sp.test_end, device, corr, seed, window=window)
                ref = res.mean_mse["endo"]
                ratios = {k: round(relative_ratio(v, ref), 6) for k, v in res.mean_mse.items()}
                stem = f"{market}_{args.backbone}_s{seed}_{corr.name}"
                record = {
                    "protocol": "epf-confirmatory",
                    "market": market,
                    "backbone": args.backbone,
                    "seed": seed,
                    "condition": corr.name,
                    "metrics": res.mean_mse,
                    "ratios_vs_endogenous": ratios,
                }
                save_verified_bundle(
                    out_dir / f"{stem}.json",
                    out_dir / f"{stem}.npz",
                    record,
                    {**res.per_origin_losses, "ogd_gate": res.ogd_gate_trace, "soft_weights": res.continuous_weight_trace},
                )
                print(f"[EPF] {stem:28s} | RawOGD={ratios['raw_ogd']:.4f} Hard={ratios['hard_repair']:.4f} OnRel={ratios['onrel']:.4f}")


def _cmd_hydrology_confirmatory(args: argparse.Namespace) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    window = WindowConfig(seq_len=args.seq_len, pred_len=args.pred_len)
    train_cfg = TrainingConfig(epochs=args.epochs)
    out_dir = Path(args.output_dir)

    for csv_file in args.gauge_csvs:
        csv_path = Path(csv_file)
        gauge_name = csv_path.stem
        raw = load_usgs_hydrology_gauge(csv_path)
        sp = chronological_splits(len(raw))
        data, _, _ = standardize_series(raw, sp.train_end)
        for seed in args.seeds:
            branches = train_frozen_branches("mlp", data, sp.train_end, device, seed, window=window, config=train_cfg)
            for corr in HYDROLOGY_CONFIRMATORY_CORRUPTIONS:
                res = evaluate_confirmatory_stream(branches, data, sp.val_end, sp.test_end, device, corr, seed, window=window)
                ref = res.mean_mse["endo"]
                ratios = {k: round(relative_ratio(v, ref), 6) for k, v in res.mean_mse.items()}
                stem = f"{gauge_name}_mlp_s{seed}_{corr.name}"
                record = {
                    "protocol": "hydrology-confirmatory",
                    "gauge": gauge_name,
                    "backbone": "mlp",
                    "seed": seed,
                    "condition": corr.name,
                    "metrics": res.mean_mse,
                    "ratios_vs_endogenous": ratios,
                }
                save_verified_bundle(
                    out_dir / f"{stem}.json",
                    out_dir / f"{stem}.npz",
                    record,
                    {**res.per_origin_losses, "ogd_gate": res.ogd_gate_trace, "soft_weights": res.continuous_weight_trace},
                )
                print(f"[Hydro] {stem:30s} | RawOGD={ratios['raw_ogd']:.4f} Hard={ratios['hard_repair']:.4f} OnRel={ratios['onrel']:.4f}")


def _cmd_epf_diagnostic(args: argparse.Namespace) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    window = WindowConfig(seq_len=args.seq_len, pred_len=args.pred_len)
    train_cfg = TrainingConfig(epochs=args.epochs)
    out_dir = Path(args.output_dir)

    for market in args.markets:
        raw = load_epf_market(market, args.data_dir)
        sp = chronological_splits(len(raw))
        data, _, _ = standardize_series(raw, sp.train_end)
        for seed in args.seeds:
            branches = train_frozen_branches(args.backbone, data, sp.train_end, device, seed, window=window, config=train_cfg)
            grid_out: dict[str, dict[str, float]] = {}
            for corr in CANONICAL_EPF_CORRUPTIONS:
                grid_out[corr.name] = evaluate_diagnostic_stream(branches, data, sp.val_end, sp.test_end, device, corr, seed, window=window)
            out_file = out_dir / f"{market}_{args.backbone}_s{seed}.json"
            save_json_atomic(out_file, {"market": market, "backbone": args.backbone, "seed": seed, "grid": grid_out})
            print(f"[Diag] saved {out_file}")


def _cmd_monitor(args: argparse.Namespace) -> None:
    monitor = MixtureHoeffdingMonitor(MonitorConfig(alpha=args.alpha, clip_bound=args.clip))
    files = sorted(Path(args.traces_dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"No .npz trace files found in {args.traces_dir}")
    for fp in files:
        archive = np.load(fp)
        if "endo" not in archive.files:
            continue
        endo = archive["endo"]
        for key in sorted(archive.files):
            if key in {"endo", "ogd_gate", "soft_weights"} or archive[key].shape != endo.shape:
                continue
            summary = monitor.evaluate_stream(archive[key] - endo)
            status = f"FIRED at {summary.stopping_index}" if summary.fired else "safe (never fired)"
            print(f"{fp.name:36s} | {key:12s} | {status}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="onrel", description="OnRel: Online Reliability Control for Forecasting")
    sub = parser.add_subparsers(dest="command", required=True)

    p_epf = sub.add_parser("epf-confirmatory", help="Run Table 2(a) shared-trajectory OnRel confirmatory evaluation on EPF")
    p_epf.add_argument("--markets", nargs="+", default=list(EPF_MARKETS))
    p_epf.add_argument("--data-dir", default=None, help="Directory containing {NP,PJM,BE,FR,DE}.csv")
    p_epf.add_argument("--backbone", choices=["linear", "mlp", "tide"], default="mlp")
    p_epf.add_argument("--seeds", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8, 9])
    p_epf.add_argument("--seq-len", type=int, default=168)
    p_epf.add_argument("--pred-len", type=int, default=24)
    p_epf.add_argument("--epochs", type=int, default=8)
    p_epf.add_argument("--device", default=None)
    p_epf.add_argument("--output-dir", default="outputs/epf_confirmatory")
    p_epf.set_defaults(func=_cmd_epf_confirmatory)

    p_hyd = sub.add_parser("hydrology-confirmatory", help="Run Table 2(b) OnRel confirmatory evaluation on USGS gauges")
    p_hyd.add_argument("--gauge-csvs", nargs="+", required=True, help="Paths to USGS gauge CSV files")
    p_hyd.add_argument("--seeds", type=int, nargs="+", default=list(range(20, 30)))
    p_hyd.add_argument("--seq-len", type=int, default=168)
    p_hyd.add_argument("--pred-len", type=int, default=24)
    p_hyd.add_argument("--epochs", type=int, default=8)
    p_hyd.add_argument("--device", default=None)
    p_hyd.add_argument("--output-dir", default="outputs/hydrology_confirmatory")
    p_hyd.set_defaults(func=_cmd_hydrology_confirmatory)

    p_diag = sub.add_parser("epf-diagnostic", help="Run Table 3 broad diagnostic evaluation on EPF")
    p_diag.add_argument("--markets", nargs="+", default=list(EPF_MARKETS))
    p_diag.add_argument("--data-dir", default=None)
    p_diag.add_argument("--backbone", choices=["linear", "mlp", "tide"], default="mlp")
    p_diag.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_diag.add_argument("--seq-len", type=int, default=168)
    p_diag.add_argument("--pred-len", type=int, default=24)
    p_diag.add_argument("--epochs", type=int, default=8)
    p_diag.add_argument("--device", default=None)
    p_diag.add_argument("--output-dir", default="outputs/epf_diagnostic")
    p_diag.set_defaults(func=_cmd_epf_diagnostic)

    p_mon = sub.add_parser("monitor", help="Evaluate anytime-valid e-process monitor on saved .npz traces")
    p_mon.add_argument("--traces-dir", required=True)
    p_mon.add_argument("--alpha", type=float, default=0.05)
    p_mon.add_argument("--clip", type=float, default=0.5)
    p_mon.set_defaults(func=_cmd_monitor)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

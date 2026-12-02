"""Reproduce Proposition 1 delayed-feedback EWA regret check and e-process monitoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from onrel.config import MonitorConfig, WindowConfig
from onrel.data import (
    CorruptionSpec,
    apply_covariate_corruption,
    chronological_splits,
    load_epf_market,
    rolling_origin_indices,
    standardize_series,
)
from onrel.models import train_forecaster
from onrel.monitoring import MixtureHoeffdingMonitor, run_interleaved_delayed_ewa
from onrel.utils import horizon_mse, make_stream_rng, save_json_atomic


@torch.no_grad()
def compute_branch_loss_streams(
    data: np.ndarray,
    train_end: int,
    val_end: int,
    test_end: int,
    backbone: str,
    seed: int,
    corruption: CorruptionSpec,
    device: torch.device,
    window: WindowConfig = WindowConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    m_endo = train_forecaster(backbone, data, train_end, device, seed, covariate_dropout=1.0, window=window)
    m_cov = train_forecaster(backbone, data, train_end, device, seed, covariate_dropout=0.0, window=window)
    origins = rolling_origin_indices(len(data), window.seq_len, window.pred_len, val_end, test_end)
    rng = make_stream_rng(seed)

    endo_losses: list[float] = []
    cov_losses: list[float] = []
    for s in origins:
        xt = torch.from_numpy(data[s - window.seq_len : s, -1]).unsqueeze(0).to(device)
        cf_obs = apply_covariate_corruption(
            data[s : s + window.pred_len, :-1], corruption.family, corruption.severity, rng
        )
        cft = torch.from_numpy(cf_obs).unsqueeze(0).to(device)
        target = data[s : s + window.pred_len, -1]
        pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
        pc = m_cov(xt, cft)[0].cpu().numpy()
        endo_losses.append(horizon_mse(pe, target))
        cov_losses.append(horizon_mse(pc, target))
    return np.asarray(endo_losses, dtype=np.float64), np.asarray(cov_losses, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify delayed-EWA regret bound and e-process monitor.")
    parser.add_argument("--markets", nargs="+", default=["NP", "PJM", "BE", "FR", "DE"])
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--backbone", default="mlp")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/regret_and_monitor")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window = WindowConfig()
    monitor = MixtureHoeffdingMonitor(MonitorConfig(alpha=0.05, clip_bound=0.5))
    regimes = (
        CorruptionSpec("none", 0.0),
        CorruptionSpec("noise", 1.0),
        CorruptionSpec("stale", 0.5),
        CorruptionSpec("stale", 1.0),
    )

    out_dir = Path(args.output_dir)
    for market in args.markets:
        raw = load_epf_market(market, args.data_dir)
        sp = chronological_splits(len(raw))
        data, _, _ = standardize_series(raw, sp.train_end)
        for corr in regimes:
            le, lc = compute_branch_loss_streams(
                data, sp.train_end, sp.val_end, sp.test_end, args.backbone, args.seed, corr, device, window
            )
            reg = run_interleaved_delayed_ewa(le, lc, maturation_delay=window.maturation_delay)
            mon = monitor.evaluate_stream(lc - le, maturation_delay=window.maturation_delay)
            record = {
                "market": market,
                "backbone": args.backbone,
                "seed": args.seed,
                "condition": corr.name,
                "final_regret": reg.final_regret,
                "theoretical_bound": reg.theoretical_bound,
                "regret_to_bound_ratio": reg.final_regret / reg.theoretical_bound,
                "monitor_fired_on_unprotected_cov": mon.fired,
                "monitor_stopping_index": mon.stopping_index,
                "monitor_deterministic_clipped_bound": mon.deterministic_bound_at_end,
            }
            save_json_atomic(out_dir / f"{market}_{corr.name}.json", record)
            print(
                f"{market} {corr.name:10s} | regret={reg.final_regret:6.2f} / bound={reg.theoretical_bound:6.1f} "
                f"({100 * reg.final_regret / reg.theoretical_bound:4.1f}%) | alarm={mon.fired}"
            )


if __name__ == "__main__":
    main()

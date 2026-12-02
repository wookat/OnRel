"""Reproduce Recorded NWP Error Replay, Online Aggregators (BOA/FS/ML-Poly/OGD/EGD), and TTA."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from onrel.config import TrainingConfig, WindowConfig
from onrel.controllers import (
    BernsteinOnlineAggregator,
    ChannelRepairMechanism,
    FixedShareAggregator,
    LossRatioGate,
    MaturedFeedbackQueue,
    MLPolyAggregator,
    OneNetEGDAggregator,
    ProceedLiteAdapter,
    ProjectedOGDAnchor,
    TAFASAdapter,
)
from onrel.data import (
    EPF_MARKETS,
    NWP_REPLAY_SCALES,
    RecordedNWPErrorReplayer,
    chronological_splits,
    load_epf_market,
    rolling_origin_indices,
    standardize_series,
)
from onrel.models import FrozenBranchSet, train_frozen_branches
from onrel.utils import horizon_mse, make_stream_rng, save_json_atomic, seed_everything


@torch.no_grad()
def evaluate_nwp_replay_aggregators(
    branches: FrozenBranchSet,
    data: np.ndarray,
    val_end: int,
    test_end: int,
    device: torch.device,
    replayer: RecordedNWPErrorReplayer,
    severity: float,
    seed: int,
    window: WindowConfig = WindowConfig(),
) -> dict[str, float]:
    """Evaluate Ratio-Hard alongside Projected-OGD, OneNet-EGD, BOA, Fixed-Share, ML-Poly, FTL."""
    replayer.reset()
    m_endo, m_drop = branches.endogenous, branches.covariate_dropout
    n_cov = data.shape[1] - 1
    origins = rolling_origin_indices(len(data), window.seq_len, window.pred_len, val_end, test_end)
    rng = make_stream_rng(seed)

    ratio_gate = LossRatioGate(dims=1)
    repair = ChannelRepairMechanism(n_covariates=n_cov)
    ogd = ProjectedOGDAnchor()
    egd = OneNetEGDAggregator(pred_len=window.pred_len)
    aggs = {
        "fixed_share": FixedShareAggregator(),
        "boa": BernsteinOnlineAggregator(),
        "ml_poly": MLPolyAggregator(),
    }
    queue: MaturedFeedbackQueue[tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]] = (
        MaturedFeedbackQueue(window.maturation_delay)
    )

    keys = (
        "endo",
        "exodrop",
        "ratio_hard",
        "projected_ogd",
        "onenet_egd",
        "fixed_share",
        "boa",
        "ml_poly",
        "ftl",
        "forward_fill",
    )
    losses: dict[str, list[float]] = {k: [] for k in keys}
    seq_len, pred_len = window.seq_len, window.pred_len

    for s in origins:
        for rec in queue.pop_matured(s):
            s0 = rec.issue_origin
            pe0, pd0, pj0, w_egd0 = rec.payload
            y0 = data[s0 : s0 + pred_len, -1]
            ee, ec = horizon_mse(pe0, y0), horizon_mse(pd0, y0)
            ratio_gate.update(ee, ec)
            repair.update(pj0, y0)
            ogd.update(pe0, pd0, y0)
            egd.update(w_egd0, pe0, pd0, y0)
            for agg in aggs.values():
                agg.update(np.asarray([ee, ec], dtype=np.float64))

        xt_np = data[s - seq_len : s, -1]
        target = data[s : s + pred_len, -1]
        cf_obs = replayer(data[s : s + pred_len, :-1], "real", severity, rng)
        xt = torch.from_numpy(xt_np).unsqueeze(0).to(device)
        cft = torch.from_numpy(cf_obs).unsqueeze(0).to(device)

        pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
        pd = m_drop(xt, cft)[0].cpu().numpy()
        probes = repair.run_leave_one_in_probes(m_drop, xt, cf_obs, device)

        e0 = ratio_gate.ema_endogenous.scalar
        ec = ratio_gate.ema_covariate.scalar
        g = float(ratio_gate.gate_weight)
        rw = repair.compute_weights(e0)
        cf_hard = repair.apply_shrinkage(cf_obs, rw.binary_hard)
        p_hard = m_drop(xt, torch.from_numpy(cf_hard).unsqueeze(0).to(device))[0].cpu().numpy()

        cf_ff = np.repeat(data[s - 1, :-1][None, :], pred_len, axis=0).astype(np.float32)
        p_ff = m_drop(xt, torch.from_numpy(cf_ff).unsqueeze(0).to(device))[0].cpu().numpy()

        preds = {
            "endo": pe,
            "exodrop": pd,
            "ratio_hard": (1.0 - g) * pe + g * p_hard,
            "projected_ogd": ogd.fuse(pe, pd),
            "onenet_egd": egd.fuse(pe, pd),
            "ftl": pe if e0 <= ec else pd,
            "forward_fill": p_ff,
        }
        for name, agg in aggs.items():
            w = agg.weights
            preds[name] = w[0] * pe + w[1] * pd

        for k, pred in preds.items():
            losses[k].append(horizon_mse(pred, target))
        queue.push(s, (pe, pd, probes, egd.weights.copy()))

    return {k: float(np.mean(v)) for k, v in losses.items()}


def evaluate_tta_replay(
    branches: FrozenBranchSet,
    data: np.ndarray,
    train_end: int,
    val_end: int,
    test_end: int,
    device: torch.device,
    replayer: RecordedNWPErrorReplayer,
    severity: float,
    seed: int,
    window: WindowConfig = WindowConfig(),
) -> dict[str, float]:
    """Evaluate leakage-free TAFAS and PROCEED-lite under recorded NWP error replay."""
    replayer.reset()
    seed_everything(seed)
    rng = make_stream_rng(seed)
    m_endo, m_drop = branches.endogenous, branches.covariate_dropout
    n_cov = data.shape[1] - 1

    tafas = TAFASAdapter(m_drop, window.seq_len, window.pred_len, device)
    proceed = ProceedLiteAdapter(n_cov, window.pred_len, device)
    train_stats = (
        float(data[:train_end, -1].mean()),
        float(data[:train_end, -1].std()),
        data[:train_end, :-1].mean(axis=0),
        data[:train_end, :-1].std(axis=0),
    )

    val_origins = rolling_origin_indices(
        len(data), window.seq_len, window.pred_len, train_end, val_end - window.pred_len
    )
    step = max(1, len(val_origins) // 400)
    for s in val_origins[::step]:
        xt_np = data[s - window.seq_len : s, -1]
        cf_np = data[s : s + window.pred_len, :-1]
        xt = torch.from_numpy(xt_np).unsqueeze(0).to(device)
        cft = torch.from_numpy(cf_np).unsqueeze(0).to(device)
        y_t = torch.from_numpy(data[s : s + window.pred_len, -1]).unsqueeze(0).to(device)
        with torch.no_grad():
            base_pred = m_drop(xt, cft)
        dv = torch.from_numpy(proceed.compute_drift_vector(xt_np, cf_np, train_stats)).unsqueeze(0).to(device)
        proceed.adapt_on_matured(base_pred, dv, y_t)

    test_origins = rolling_origin_indices(len(data), window.seq_len, window.pred_len, val_end, test_end)
    queue: MaturedFeedbackQueue[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = MaturedFeedbackQueue(
        window.maturation_delay
    )
    losses = {k: [] for k in ("endo", "exodrop", "tafas", "proceed_lite")}

    for s in test_origins:
        for rec in queue.pop_matured(s):
            s0 = rec.issue_origin
            x0, c0, d0 = rec.payload
            y0 = torch.from_numpy(data[s0 : s0 + window.pred_len, -1]).unsqueeze(0).to(device)
            tafas.adapt_on_matured(x0, c0, y0)
            with torch.no_grad():
                bp0 = m_drop(x0, c0)
            proceed.adapt_on_matured(bp0, d0, y0)

        xt_np = data[s - window.seq_len : s, -1]
        target = data[s : s + window.pred_len, -1]
        cf_obs = replayer(data[s : s + window.pred_len, :-1], "real", severity, rng)
        xt = torch.from_numpy(xt_np).unsqueeze(0).to(device)
        cft = torch.from_numpy(cf_obs).unsqueeze(0).to(device)
        dv = torch.from_numpy(proceed.compute_drift_vector(xt_np, cf_obs, train_stats)).unsqueeze(0).to(device)

        with torch.no_grad():
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pd = m_drop(xt, cft)[0].cpu().numpy()
            p_tafas = tafas.predict(xt, cft)[0].cpu().numpy()
            p_proc = pd + proceed.correction(dv)[0].cpu().numpy()

        losses["endo"].append(horizon_mse(pe, target))
        losses["exodrop"].append(horizon_mse(pd, target))
        losses["tafas"].append(horizon_mse(p_tafas, target))
        losses["proceed_lite"].append(horizon_mse(p_proc, target))
        queue.push(s, (xt, cft, dv))

    return {k: float(np.mean(v)) for k, v in losses.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run recorded NWP error replay across aggregators and TTA.")
    parser.add_argument("--trace-npy", required=True, help="Path to nwp_error_trace_berlin.npy")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--markets", nargs="+", default=list(EPF_MARKETS))
    parser.add_argument("--backbone", choices=["linear", "mlp", "tide"], default="mlp")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--include-tta", action="store_true")
    parser.add_argument("--output-dir", default="outputs/nwp_replay")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    replayer = RecordedNWPErrorReplayer(np.load(args.trace_npy))
    out_dir = Path(args.output_dir)

    for market in args.markets:
        raw = load_epf_market(market, args.data_dir)
        sp = chronological_splits(len(raw))
        data, _, _ = standardize_series(raw, sp.train_end)
        for seed in args.seeds:
            branches = train_frozen_branches(args.backbone, data, sp.train_end, device, seed, config=TrainingConfig())
            grid: dict[str, dict[str, float]] = {}
            for spec in NWP_REPLAY_SCALES:
                agg_metrics = evaluate_nwp_replay_aggregators(
                    branches, data, sp.val_end, sp.test_end, device, replayer, float(spec.severity), seed
                )
                if args.include_tta:
                    tta_metrics = evaluate_tta_replay(
                        branches, data, sp.train_end, sp.val_end, sp.test_end, device, replayer, float(spec.severity), seed
                    )
                    agg_metrics.update({k: v for k, v in tta_metrics.items() if k in {"tafas", "proceed_lite"}})
                grid[spec.name] = agg_metrics
            save_json_atomic(
                out_dir / f"{market}_{args.backbone}_s{seed}.json",
                {"market": market, "backbone": args.backbone, "seed": seed, "grid": grid},
            )


if __name__ == "__main__":
    main()

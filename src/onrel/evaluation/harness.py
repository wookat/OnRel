"""Causal rolling-origin evaluation harnesses for confirmatory and diagnostic protocols."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from onrel.config import AnchorConfig, RepairConfig, WindowConfig
from onrel.controllers.anchor import LossRatioGate, ProjectedOGDAnchor
from onrel.controllers.base import MaturedFeedbackQueue
from onrel.controllers.repair import ChannelRepairMechanism
from onrel.controllers.wrappers import DiagnosticControllerSuite
from onrel.data.corruptions import CorruptionSpec, apply_covariate_corruption
from onrel.data.datasets import rolling_origin_indices
from onrel.models.trainer import FrozenBranchSet
from onrel.utils.metrics import horizon_mse, oracle_convex_combination
from onrel.utils.seeding import make_stream_rng

CorruptionFn = Callable[[np.ndarray, str, float | int, np.random.RandomState], np.ndarray]


@dataclass
class ConfirmatoryStreamResult:
    """Summary metrics and per-origin traces for shared-trajectory repair evaluation."""

    mean_mse: dict[str, float]
    per_origin_losses: dict[str, np.ndarray]
    ogd_gate_trace: np.ndarray
    ratio_gate_trace: np.ndarray
    hard_mask_trace: np.ndarray
    continuous_weight_trace: np.ndarray
    continuous_sqrt_weight_trace: np.ndarray


@dataclass(frozen=True)
class _SharedPending:
    pred_endo: np.ndarray
    pred_drop: np.ndarray
    probes: list[np.ndarray]


@torch.no_grad()
def evaluate_confirmatory_stream(
    branches: FrozenBranchSet,
    data: np.ndarray,
    val_end: int,
    test_end: int,
    device: torch.device,
    corruption: CorruptionSpec,
    seed: int,
    window: WindowConfig = WindowConfig(),
    anchor_cfg: AnchorConfig = AnchorConfig(),
    repair_cfg: RepairConfig = RepairConfig(),
    corrupt_fn: CorruptionFn = apply_covariate_corruption,
) -> ConfirmatoryStreamResult:
    """Evaluate OnRel, Raw OGD, and Hard Repair under one exact projected-OGD trajectory.

    Reproduces the confirmatory protocol of Table 2 (both EPF and Hydrology):
    all OGD-anchored controllers share the identical scalar weight sequence w_t
    updated from raw matured losses, isolating the effect of channel-level repair.
    """
    m_endo = branches.endogenous
    m_drop = branches.covariate_dropout
    n_cov = data.shape[1] - 1
    origins = rolling_origin_indices(
        len(data), window.seq_len, window.pred_len, val_end, test_end, stride=window.stride
    )
    rng = make_stream_rng(seed)

    ogd_anchor = ProjectedOGDAnchor(
        initial_weight=anchor_cfg.initial_weight,
        step_scale=anchor_cfg.ogd_step_scale,
    )
    ratio_gate = LossRatioGate(dims=1, ema_decay=anchor_cfg.ema_decay)
    repair = ChannelRepairMechanism(
        n_covariates=n_cov,
        tolerance_tau=repair_cfg.tolerance_tau,
        ema_decay=repair_cfg.ema_decay,
    )
    queue: MaturedFeedbackQueue[_SharedPending] = MaturedFeedbackQueue(window.maturation_delay)

    method_keys = (
        "endo",
        "exodrop",
        "raw_ogd",
        "hard_repair",
        "onrel",
        "onrel_sqrt",
        "ratio_hard",
        "ratio_soft",
    )
    losses: dict[str, list[float]] = {k: [] for k in method_keys}
    ogd_trace: list[float] = []
    ratio_trace: list[float] = []
    hard_trace: list[np.ndarray] = []
    soft_trace: list[np.ndarray] = []
    sqrt_trace: list[np.ndarray] = []

    seq_len, pred_len = window.seq_len, window.pred_len
    for s in origins:
        for rec in queue.pop_matured(s):
            s0 = rec.issue_origin
            y0 = data[s0 : s0 + pred_len, -1]
            ee = horizon_mse(rec.payload.pred_endo, y0)
            ec = horizon_mse(rec.payload.pred_drop, y0)
            ratio_gate.update(ee, ec)
            repair.update(rec.payload.probes, y0)
            ogd_anchor.update(rec.payload.pred_endo, rec.payload.pred_drop, y0)

        xt_np = data[s - seq_len : s, -1]
        target = data[s : s + pred_len, -1]
        cf_obs = corrupt_fn(data[s : s + pred_len, :-1], corruption.family, corruption.severity, rng)

        xt = torch.from_numpy(xt_np).unsqueeze(0).to(device)
        cft = torch.from_numpy(cf_obs).unsqueeze(0).to(device)
        pred_endo = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
        pred_drop = m_drop(xt, cft)[0].cpu().numpy()
        probes = repair.run_leave_one_in_probes(m_drop, xt, cf_obs, device)

        e0 = ratio_gate.ema_endogenous.scalar
        g_ratio = float(ratio_gate.gate_weight)
        rw = repair.compute_weights(e0)

        repaired_preds: dict[str, np.ndarray] = {}
        for mode_key, ch_weights in (
            ("hard", rw.binary_hard),
            ("soft", rw.continuous_linear),
            ("sqrt", rw.continuous_sqrt),
        ):
            cf_rep = repair.apply_shrinkage(cf_obs, ch_weights)
            rep_t = torch.from_numpy(cf_rep).unsqueeze(0).to(device)
            repaired_preds[mode_key] = m_drop(xt, rep_t)[0].cpu().numpy()

        step_preds = {
            "endo": pred_endo,
            "exodrop": pred_drop,
            "raw_ogd": ogd_anchor.fuse(pred_endo, pred_drop),
            "hard_repair": ogd_anchor.fuse(pred_endo, repaired_preds["hard"]),
            "onrel": ogd_anchor.fuse(pred_endo, repaired_preds["soft"]),
            "onrel_sqrt": ogd_anchor.fuse(pred_endo, repaired_preds["sqrt"]),
            "ratio_hard": (1.0 - g_ratio) * pred_endo + g_ratio * repaired_preds["hard"],
            "ratio_soft": (1.0 - g_ratio) * pred_endo + g_ratio * repaired_preds["soft"],
        }
        for key, pred in step_preds.items():
            losses[key].append(horizon_mse(pred, target))

        ogd_trace.append(ogd_anchor.weight)
        ratio_trace.append(g_ratio)
        hard_trace.append(rw.binary_hard.astype(np.float32))
        soft_trace.append(rw.continuous_linear.astype(np.float32))
        sqrt_trace.append(rw.continuous_sqrt.astype(np.float32))
        queue.push(s, _SharedPending(pred_endo, pred_drop, probes))

    loss_arrays = {k: np.asarray(v, dtype=np.float32) for k, v in losses.items()}
    return ConfirmatoryStreamResult(
        mean_mse={k: float(np.mean(v)) for k, v in losses.items()},
        per_origin_losses=loss_arrays,
        ogd_gate_trace=np.asarray(ogd_trace, dtype=np.float32),
        ratio_gate_trace=np.asarray(ratio_trace, dtype=np.float32),
        hard_mask_trace=np.asarray(hard_trace, dtype=np.float32),
        continuous_weight_trace=np.asarray(soft_trace, dtype=np.float32),
        continuous_sqrt_weight_trace=np.asarray(sqrt_trace, dtype=np.float32),
    )


@dataclass(frozen=True)
class _DiagPending:
    pred_endo: np.ndarray
    pred_drop: np.ndarray
    aug_feats: np.ndarray
    probes: list[np.ndarray]


@torch.no_grad()
def evaluate_diagnostic_stream(
    branches: FrozenBranchSet,
    data: np.ndarray,
    val_end: int,
    test_end: int,
    device: torch.device,
    corruption: CorruptionSpec,
    seed: int,
    window: WindowConfig = WindowConfig(),
    anchor_cfg: AnchorConfig = AnchorConfig(),
    repair_cfg: RepairConfig = RepairConfig(),
    corrupt_fn: CorruptionFn = apply_covariate_corruption,
) -> dict[str, float]:
    """Evaluate broad diagnostic controllers (Ratio-Hard, Instance-Gate, Hybrid-Hard, Oracle)."""
    m_endo = branches.endogenous
    m_drop = branches.covariate_dropout
    n_cov = data.shape[1] - 1
    origins = rolling_origin_indices(
        len(data), window.seq_len, window.pred_len, val_end, test_end, stride=window.stride
    )
    rng = make_stream_rng(seed)

    suite = DiagnosticControllerSuite(n_cov, window.pred_len, anchor_cfg, repair_cfg)
    queue: MaturedFeedbackQueue[_DiagPending] = MaturedFeedbackQueue(window.maturation_delay)

    method_keys = (
        "endo",
        "exodrop",
        "ratio_hard",
        "horizon_hard",
        "instance_gate",
        "hybrid_hard",
        "oracle",
    )
    losses: dict[str, list[float]] = {k: [] for k in method_keys}
    seq_len, pred_len = window.seq_len, window.pred_len

    for s in origins:
        for rec in queue.pop_matured(s):
            s0 = rec.issue_origin
            y0 = data[s0 : s0 + pred_len, -1]
            suite.update_from_matured(
                rec.payload.pred_endo,
                rec.payload.pred_drop,
                rec.payload.probes,
                rec.payload.aug_feats,
                y0,
            )

        xt_np = data[s - seq_len : s, -1]
        target = data[s : s + pred_len, -1]
        cf_obs = corrupt_fn(data[s : s + pred_len, :-1], corruption.family, corruption.severity, rng)

        xt = torch.from_numpy(xt_np).unsqueeze(0).to(device)
        cft = torch.from_numpy(cf_obs).unsqueeze(0).to(device)
        pred_endo = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
        pred_drop = m_drop(xt, cft)[0].cpu().numpy()
        probes = suite.repair.run_leave_one_in_probes(m_drop, xt, cf_obs, device)

        rw = suite.repair.compute_weights(suite.scalar_ratio_gate.ema_endogenous.scalar)
        cf_hard = suite.repair.apply_shrinkage(cf_obs, rw.binary_hard)
        pred_hard = m_drop(xt, torch.from_numpy(cf_hard).unsqueeze(0).to(device))[0].cpu().numpy()

        diag_preds, aug_feats = suite.compute_forecasts(
            pred_endo, pred_drop, pred_hard, cf_obs, data[s - 1, :-1]
        )
        pred_oracle, _ = oracle_convex_combination(pred_endo, pred_drop, target)

        all_preds = {
            "endo": pred_endo,
            "exodrop": pred_drop,
            **diag_preds,
            "oracle": pred_oracle,
        }
        for key, pred in all_preds.items():
            losses[key].append(horizon_mse(pred, target))

        queue.push(s, _DiagPending(pred_endo, pred_drop, aug_feats, probes))

    return {k: float(np.mean(v)) for k, v in losses.items()}

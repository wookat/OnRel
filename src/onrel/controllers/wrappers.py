"""High-level online reliability wrappers aligned with Table 1 of the AAAI-27 paper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from onrel.config import AnchorConfig, RepairConfig, WindowConfig
from onrel.controllers.anchor import LossRatioGate, OnlineRidgeInstanceGate, ProjectedOGDAnchor
from onrel.controllers.base import MaturedEMA, MaturedFeedbackQueue
from onrel.controllers.repair import ChannelRepairMechanism
from onrel.models.trainer import FrozenBranchSet
from onrel.utils.features import compute_covariate_drift_features


@dataclass(frozen=True)
class _OnRelPendingPayload:
    pred_endogenous: np.ndarray
    pred_covariate_raw: np.ndarray
    probe_predictions: list[np.ndarray]


class OnRelController:
    """Hierarchical Anchor-Then-Repair reliability wrapper (primary method in paper).

    Separates two causal online decisions using matured outcomes (s <= t - H - d):
      1. Branch-level anchoring: Projected OGD updates scalar exposure w_t in [0, 1]
         on raw endogenous and covariate predictions.
      2. Channel-level repair: Leave-one-in matured EMAs set shrinkage weights
         a_{t,j} = min(1, tau * E_0(t) / E_j(t)) (or binary mask for HardRepair,
         or identity 1 for RawOGD).
    """

    def __init__(
        self,
        branches: FrozenBranchSet,
        n_covariates: int,
        device: torch.device,
        repair_mode: str = "continuous",
        window: WindowConfig = WindowConfig(),
        anchor_cfg: AnchorConfig = AnchorConfig(),
        repair_cfg: RepairConfig = RepairConfig(),
    ) -> None:
        if repair_mode not in {"continuous", "continuous_sqrt", "binary", "none"}:
            raise ValueError(f"Invalid repair_mode {repair_mode!r}")
        self.branches = branches
        self.n_covariates = int(n_covariates)
        self.device = device
        self.repair_mode = repair_mode
        self.window = window

        self.anchor = ProjectedOGDAnchor(
            initial_weight=anchor_cfg.initial_weight,
            step_scale=anchor_cfg.ogd_step_scale,
        )
        self.endogenous_ema = MaturedEMA(dims=1, decay=repair_cfg.ema_decay)
        self.repair = ChannelRepairMechanism(
            n_covariates=self.n_covariates,
            tolerance_tau=repair_cfg.tolerance_tau,
            ema_decay=repair_cfg.ema_decay,
        )
        self.queue: MaturedFeedbackQueue[_OnRelPendingPayload] = MaturedFeedbackQueue(
            maturation_delay=window.maturation_delay
        )

    def ingest_matured(self, current_origin: int, full_target_series: np.ndarray) -> int:
        """Process all previously issued forecasts whose targets have matured by ``current_origin``."""
        matured_records = self.queue.pop_matured(current_origin)
        for rec in matured_records:
            s0 = rec.issue_origin
            y0 = full_target_series[s0 : s0 + self.window.pred_len]
            pe0 = rec.payload.pred_endogenous
            pd0 = rec.payload.pred_covariate_raw

            ee = float(((pe0 - y0) ** 2).mean())
            self.endogenous_ema.update(ee)
            if self.repair_mode != "none":
                self.repair.update(rec.payload.probe_predictions, y0)
            self.anchor.update(pe0, pd0, y0)
        return len(matured_records)

    @torch.no_grad()
    def predict_and_enqueue(
        self,
        origin: int,
        target_history: np.ndarray,
        observed_future_covariates: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Issue causal forecast at ``origin`` and enqueue raw predictions for delayed maturation.

        Returns:
            Tuple ``(prediction, channel_weights)`` of shapes ``[H]`` and ``[K]``.
        """
        xt = torch.from_numpy(target_history).unsqueeze(0).to(self.device)
        cft = torch.from_numpy(observed_future_covariates).unsqueeze(0).to(self.device)

        pred_endo = self.branches.endogenous(xt, torch.zeros_like(cft))[0].cpu().numpy()
        pred_raw = self.branches.covariate_dropout(xt, cft)[0].cpu().numpy()

        if self.repair_mode == "none":
            weights = np.ones(self.n_covariates, dtype=np.float64)
            probes: list[np.ndarray] = []
            pred_branch = pred_raw
        else:
            probes = self.repair.run_leave_one_in_probes(
                self.branches.covariate_dropout, xt, observed_future_covariates, self.device
            )
            rw = self.repair.compute_weights(self.endogenous_ema.scalar)
            if self.repair_mode == "continuous":
                weights = rw.continuous_linear
            elif self.repair_mode == "continuous_sqrt":
                weights = rw.continuous_sqrt
            else:
                weights = rw.binary_hard
            repaired_cov = self.repair.apply_shrinkage(observed_future_covariates, weights)
            rep_tensor = torch.from_numpy(repaired_cov).unsqueeze(0).to(self.device)
            pred_branch = self.branches.covariate_dropout(xt, rep_tensor)[0].cpu().numpy()

        forecast = self.anchor.fuse(pred_endo, pred_branch)
        self.queue.push(origin, _OnRelPendingPayload(pred_endo, pred_raw, probes))
        return forecast, weights


class DiagnosticControllerSuite:
    """Broad-grid diagnostic controllers (Ratio-Hard, Instance-Gate, Hybrid-Hard)."""

    def __init__(
        self,
        n_covariates: int,
        pred_len: int,
        anchor_cfg: AnchorConfig = AnchorConfig(),
        repair_cfg: RepairConfig = RepairConfig(),
    ) -> None:
        self.n_covariates = int(n_covariates)
        self.scalar_ratio_gate = LossRatioGate(dims=1, ema_decay=anchor_cfg.ema_decay)
        self.horizon_ratio_gate = LossRatioGate(dims=pred_len, ema_decay=anchor_cfg.ema_decay)
        self.ridge_gate = OnlineRidgeInstanceGate(
            feature_dim=3 * self.n_covariates,
            ridge_penalty=anchor_cfg.ridge_penalty,
            temperature=anchor_cfg.ridge_temperature,
            warmup_windows=anchor_cfg.ridge_warmup_windows,
        )
        self.repair = ChannelRepairMechanism(
            n_covariates=self.n_covariates,
            tolerance_tau=repair_cfg.tolerance_tau,
            ema_decay=repair_cfg.ema_decay,
        )
        self.cov_mean = np.zeros(self.n_covariates, dtype=np.float32)
        self.cov_std = np.ones(self.n_covariates, dtype=np.float32)

    def update_from_matured(
        self,
        pred_endogenous: np.ndarray,
        pred_covariate_raw: np.ndarray,
        probe_predictions: list[np.ndarray],
        augmented_drift_features: np.ndarray,
        matured_target: np.ndarray,
    ) -> None:
        sq_endo = (pred_endogenous - matured_target) ** 2
        sq_cov = (pred_covariate_raw - matured_target) ** 2
        ee, ec = float(sq_endo.mean()), float(sq_cov.mean())
        self.scalar_ratio_gate.update(ee, ec)
        self.horizon_ratio_gate.update(sq_endo, sq_cov)
        self.repair.update(probe_predictions, matured_target)
        self.ridge_gate.update(augmented_drift_features, float(np.clip(ec - ee, -2.0, 2.0)))

    def compute_forecasts(
        self,
        pred_endogenous: np.ndarray,
        pred_covariate_raw: np.ndarray,
        pred_covariate_hard_repaired: np.ndarray,
        observed_covariates: np.ndarray,
        last_history_covariates: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        g_scalar = float(self.scalar_ratio_gate.gate_weight)
        g_horizon = np.asarray(self.horizon_ratio_gate.gate_weight, dtype=np.float64)
        feats = compute_covariate_drift_features(
            observed_covariates, self.cov_mean, self.cov_std, last_history_covariates
        ).ravel()
        g_inst_raw, aug_feats = self.ridge_gate.predict_gate(feats)

        g_inst = g_scalar if g_inst_raw is None else g_inst_raw
        g_hybrid = g_horizon if g_inst_raw is None else np.clip(g_horizon * (2.0 * g_inst_raw), 0.0, 1.0)

        forecasts = {
            "ratio_hard": (1.0 - g_scalar) * pred_endogenous + g_scalar * pred_covariate_hard_repaired,
            "horizon_hard": (1.0 - g_horizon) * pred_endogenous + g_horizon * pred_covariate_hard_repaired,
            "instance_gate": (1.0 - g_inst) * pred_endogenous + g_inst * pred_covariate_raw,
            "hybrid_hard": (1.0 - g_hybrid) * pred_endogenous + g_hybrid * pred_covariate_hard_repaired,
        }
        return forecasts, aug_feats

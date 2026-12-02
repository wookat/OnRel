"""Configuration dataclasses for OnRel forecasting, online control, and monitoring."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WindowConfig:
    """Rolling-origin forecasting and delayed-feedback timing specification.

    Attributes:
        seq_len: Target lookback history length L.
        pred_len: Forecast horizon length H.
        reporting_delay: Extra post-horizon reporting delay d >= 0.
        stride: Step size between consecutive evaluation origins.
    """

    seq_len: int = 168
    pred_len: int = 24
    reporting_delay: int = 0
    stride: int = 1

    @property
    def maturation_delay(self) -> int:
        """Total maturation delay D = H + d before an origin's full target is observed."""
        return self.pred_len + self.reporting_delay


@dataclass(frozen=True)
class TrainingConfig:
    """Offline training hyperparameters for frozen forecasting backbones."""

    epochs: int = 8
    batch_size: int = 128
    learning_rate: float = 1e-3
    exogenous_dropout: float = 0.3


@dataclass(frozen=True)
class AnchorConfig:
    """Hyperparameters for branch-level endogenous anchoring controllers."""

    initial_weight: float = 0.5
    ogd_step_scale: float = 0.5
    ema_decay: float = 0.98
    ridge_penalty: float = 10.0
    ridge_temperature: float = 20.0
    ridge_warmup_windows: int = 20


@dataclass(frozen=True)
class RepairConfig:
    """Hyperparameters for matured leave-one-in channel-level repair.

    Attributes:
        tolerance_tau: Relative tolerance tau >= 1 against endogenous EMA loss E_0(t).
        ema_decay: Exponential moving average smoothing factor beta in (0, 1).
        exponent: Shrinkage exponent p in a_{t,j} = min(1, (tau * E_0 / E_j)^p);
            p = 1.0 corresponds to the primary linear MSE ratio rule in the paper,
            and p = 0.5 corresponds to the root-MSE sensitivity variant.
    """

    tolerance_tau: float = 1.05
    ema_decay: float = 0.98
    exponent: float = 1.0


@dataclass(frozen=True)
class MonitorConfig:
    """Hyperparameters for the anytime-valid mixture-Hoeffding e-process monitor."""

    alpha: float = 0.05
    clip_bound: float = 0.5
    lambda_grid: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)

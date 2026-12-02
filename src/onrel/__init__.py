"""OnRel: Anchor Then Repair — Online Reliability Control for Forecasting (AAAI 2027)."""

from onrel.config import AnchorConfig, MonitorConfig, RepairConfig, TrainingConfig, WindowConfig
from onrel.controllers import (
    ChannelRepairMechanism,
    DiagnosticControllerSuite,
    MaturedEMA,
    MaturedFeedbackQueue,
    OnRelController,
    ProjectedOGDAnchor,
)
from onrel.data import (
    CANONICAL_EPF_CORRUPTIONS,
    EPF_MARKETS,
    HYDROLOGY_CONFIRMATORY_CORRUPTIONS,
    CorruptionSpec,
    apply_covariate_corruption,
)
from onrel.evaluation import evaluate_confirmatory_stream, evaluate_diagnostic_stream
from onrel.models import (
    BACKBONE_REGISTRY,
    FrozenBranchSet,
    LinearForecaster,
    NBEATSxMLPForecaster,
    TiDEForecaster,
    build_backbone,
    train_forecaster,
    train_frozen_branches,
)
from onrel.monitoring import MixtureHoeffdingMonitor, run_interleaved_delayed_ewa

__version__ = "1.0.0"

__all__ = [
    "AnchorConfig",
    "BACKBONE_REGISTRY",
    "CANONICAL_EPF_CORRUPTIONS",
    "ChannelRepairMechanism",
    "CorruptionSpec",
    "DiagnosticControllerSuite",
    "EPF_MARKETS",
    "FrozenBranchSet",
    "HYDROLOGY_CONFIRMATORY_CORRUPTIONS",
    "LinearForecaster",
    "MaturedEMA",
    "MaturedFeedbackQueue",
    "MixtureHoeffdingMonitor",
    "MonitorConfig",
    "NBEATSxMLPForecaster",
    "OnRelController",
    "ProjectedOGDAnchor",
    "RepairConfig",
    "TiDEForecaster",
    "TrainingConfig",
    "WindowConfig",
    "__version__",
    "apply_covariate_corruption",
    "build_backbone",
    "evaluate_confirmatory_stream",
    "evaluate_diagnostic_stream",
    "run_interleaved_delayed_ewa",
    "train_forecaster",
    "train_frozen_branches",
]

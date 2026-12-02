"""Streaming evaluation harnesses and statistical significance procedures."""

from onrel.evaluation.harness import (
    ConfirmatoryStreamResult,
    evaluate_confirmatory_stream,
    evaluate_diagnostic_stream,
)
from onrel.evaluation.statistics import (
    WilcoxonSummary,
    cluster_bootstrap_ci,
    holm_bonferroni_adjust,
    paired_wilcoxon,
)

__all__ = [
    "ConfirmatoryStreamResult",
    "WilcoxonSummary",
    "cluster_bootstrap_ci",
    "evaluate_confirmatory_stream",
    "evaluate_diagnostic_stream",
    "holm_bonferroni_adjust",
    "paired_wilcoxon",
]

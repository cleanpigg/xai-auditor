"""Data types, enums, and structural definitions for xai-auditor."""

from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


# Data typing aliases
Array1D = Sequence[float]
Array2D = Sequence[Sequence[float]]
PredictProbaCallable = Callable[[Array2D], List[float]]


class RiskTier(str, Enum):
    """Operational risk tiers based on composite explainability trust scores."""
    LOW_RISK = "Low Risk"
    MEDIUM_RISK = "Medium Risk"
    HIGH_RISK = "High Risk"
    CRITICAL_RISK = "Critical Risk"


class ApprovalStatus(str, Enum):
    """Regulatory approval recommendations."""
    APPROVED_UNCONDITIONAL = "Approved for Unconditional Production Deployment"
    APPROVED_STANDARD_TELEMETRY = "Approved with Standard Governance Telemetry"
    CONDITIONAL_APPROVAL = "Conditional Approval with Mandatory Secondary Review"
    REJECTED_REAUDIT_REQUIRED = "Deployment Rejected / Hard Re-Audit Mandated"


class AuditDimension(str, Enum):
    """The six core explainability audit dimensions."""
    STABILITY = "stability"
    FIDELITY = "fidelity"
    CONSISTENCY = "consistency"
    MANIPULATION = "manipulation"
    DRIFT = "drift"
    COVERAGE = "coverage"


class ModelFamily(str, Enum):
    """Supported machine learning model families."""
    XGBOOST = "xgboost"
    RANDOM_FOREST = "random_forest"
    LOGISTIC_REGRESSION = "logistic_regression"
    MLP = "mlp"
    CUSTOM = "custom"


class ExplainerFamily(str, Enum):
    """Supported explainability algorithm families."""
    SHAP = "shap"
    LIME = "lime"


# Exact Dimension Weights matching the Explainability Auditor methodology
DIMENSION_WEIGHTS: Dict[AuditDimension, float] = {
    AuditDimension.FIDELITY: 0.25,
    AuditDimension.STABILITY: 0.20,
    AuditDimension.CONSISTENCY: 0.15,
    AuditDimension.MANIPULATION: 0.15,
    AuditDimension.DRIFT: 0.15,
    AuditDimension.COVERAGE: 0.10,
}

DIMENSION_DISPLAY_NAMES: Dict[AuditDimension, str] = {
    AuditDimension.STABILITY: "Local Lipschitz Stability",
    AuditDimension.FIDELITY: "Attribution Fidelity",
    AuditDimension.CONSISTENCY: "Cross-Method Explainer Consistency",
    AuditDimension.MANIPULATION: "Adversarial Manipulation Resistance",
    AuditDimension.DRIFT: "Distributional Explanation Drift",
    AuditDimension.COVERAGE: "Operational Coverage & Latency Profiling",
}

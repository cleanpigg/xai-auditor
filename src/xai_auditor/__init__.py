"""
xai-auditor: Quantitative Explainability Auditing and Model Risk Management for Machine Learning.
"""

from xai_auditor.__version__ import __author__, __license__, __version__
from xai_auditor.auditor import Auditor
from xai_auditor.auditors.base import BaseAuditor
from xai_auditor.auditors.consistency import ConsistencyAuditor
from xai_auditor.auditors.coverage import CoverageAuditor
from xai_auditor.auditors.drift import DriftAuditor
from xai_auditor.auditors.fidelity import FidelityAuditor
from xai_auditor.auditors.manipulation import ManipulationAuditor
from xai_auditor.auditors.runner import AuditRunner
from xai_auditor.auditors.stability import StabilityAuditor
from xai_auditor.core.exceptions import (
    AuditError,
    CardinalityError,
    ConfigurationError,
    DatasetError,
    ExplainerError,
    InsufficientDataError,
    ModelError,
    ModelNotFittedError,
    TargetError,
    ValidationError,
    XAIAuditorError,
    ZeroVarianceError,
)
from xai_auditor.core.types import (
    DIMENSION_DISPLAY_NAMES,
    DIMENSION_WEIGHTS,
    ApprovalStatus,
    AuditDimension,
    ExplainerFamily,
    ModelFamily,
    RiskTier,
)
from xai_auditor.explainers.base import BaseExplainer, Explanation
from xai_auditor.explainers.lime_explainer import LocalLinearLimeExplainer
from xai_auditor.explainers.shap_explainer import PermutationShapExplainer
from xai_auditor.models.adapters import UniversalModelAdapter
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.models.builtins import (
    BuiltinLogisticRegression,
    BuiltinMLP,
    BuiltinRandomForest,
    BuiltinXGBoost,
    LogisticRegressionModel,
    MLPModel,
    RandomForestModel,
    XGBoostModel,
)
from xai_auditor.results.models import AuditResult, DimensionResult, Finding
from xai_auditor.scoring.risk_classifier import classify_risk
from xai_auditor.scoring.trust_score import calculate_trust_score

__all__ = [
    "__version__",
    "__author__",
    "__license__",
    # Main public API
    "Auditor",
    # Individual Dimension Auditors
    "BaseAuditor",
    "StabilityAuditor",
    "FidelityAuditor",
    "ConsistencyAuditor",
    "ManipulationAuditor",
    "DriftAuditor",
    "CoverageAuditor",
    "AuditRunner",
    # Data models & results
    "AuditResult",
    "DimensionResult",
    "Finding",
    "Explanation",
    # Core types & enums
    "AuditDimension",
    "RiskTier",
    "ApprovalStatus",
    "ModelFamily",
    "ExplainerFamily",
    "DIMENSION_WEIGHTS",
    "DIMENSION_DISPLAY_NAMES",
    # Models
    "BaseModelAdapter",
    "UniversalModelAdapter",
    "BuiltinLogisticRegression",
    "BuiltinRandomForest",
    "BuiltinXGBoost",
    "BuiltinMLP",
    "LogisticRegressionModel",
    "RandomForestModel",
    "XGBoostModel",
    "MLPModel",
    # Explainers
    "BaseExplainer",
    "PermutationShapExplainer",
    "LocalLinearLimeExplainer",
    # Scoring & Risk
    "calculate_trust_score",
    "classify_risk",
    # Exceptions
    "XAIAuditorError",
    "ValidationError",
    "DatasetError",
    "TargetError",
    "CardinalityError",
    "InsufficientDataError",
    "ZeroVarianceError",
    "ModelError",
    "ModelNotFittedError",
    "ExplainerError",
    "AuditError",
    "ConfigurationError",
]

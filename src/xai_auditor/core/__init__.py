"""Core primitives, types, linear algebra, and validation."""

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
from xai_auditor.core.preprocessing import PreprocessingPipeline
from xai_auditor.core.types import (
    DIMENSION_DISPLAY_NAMES,
    DIMENSION_WEIGHTS,
    ApprovalStatus,
    AuditDimension,
    ExplainerFamily,
    ModelFamily,
    RiskTier,
)
from xai_auditor.core.validation import DatasetValidator

__all__ = [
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
    "RiskTier",
    "ApprovalStatus",
    "AuditDimension",
    "ModelFamily",
    "ExplainerFamily",
    "DIMENSION_WEIGHTS",
    "DIMENSION_DISPLAY_NAMES",
    "DatasetValidator",
    "PreprocessingPipeline",
]

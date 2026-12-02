"""Core infrastructure, validation, and data structures for xai-auditor."""

from xai_auditor.core.batch import ExplanationBatch
from xai_auditor.core.exceptions import (
    AuditExecutionError,
    ConfigurationError,
    NumericalIntegrityError,
    ShapeMismatchError,
    ValidationError,
    XAIAuditorError,
)
from xai_auditor.core.ingestion import from_lime, from_shap
from xai_auditor.core.validation import (
    validate_2d_array,
    validate_evaluated_mask,
    validate_feature_names,
)

__all__ = [
    "ExplanationBatch",
    "from_shap",
    "from_lime",
    "XAIAuditorError",
    "ValidationError",
    "ShapeMismatchError",
    "NumericalIntegrityError",
    "ConfigurationError",
    "AuditExecutionError",
    "validate_2d_array",
    "validate_feature_names",
    "validate_evaluated_mask",
]

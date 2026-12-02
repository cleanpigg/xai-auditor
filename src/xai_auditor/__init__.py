"""
xai-auditor: Quantitative Explainability Auditing and Model Risk Management for Machine Learning.
"""

from xai_auditor.__version__ import __author__, __license__, __version__
from xai_auditor.auditors.consistency import audit_consistency
from xai_auditor.auditors.coverage import audit_coverage
from xai_auditor.auditors.drift import audit_drift
from xai_auditor.auditors.fidelity import audit_fidelity
from xai_auditor.auditors.manipulation import audit_manipulation
from xai_auditor.auditors.stability import audit_stability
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
from xai_auditor.orchestrator import Auditor
from xai_auditor.results.models import (
    AuditFailure,
    AuditReport,
    AuditRunResult,
    Finding,
    Severity,
)

__all__ = [
    "__version__",
    "__author__",
    "__license__",
    # Orchestrator
    "Auditor",
    # Core
    "ExplanationBatch",
    "from_shap",
    "from_lime",
    # Exceptions
    "XAIAuditorError",
    "ValidationError",
    "ShapeMismatchError",
    "NumericalIntegrityError",
    "ConfigurationError",
    "AuditExecutionError",
    # Results
    "AuditReport",
    "AuditRunResult",
    "AuditFailure",
    "Finding",
    "Severity",
    # Auditors
    "audit_coverage",
    "audit_consistency",
    "audit_fidelity",
    "audit_stability",
    "audit_manipulation",
    "audit_drift",
]

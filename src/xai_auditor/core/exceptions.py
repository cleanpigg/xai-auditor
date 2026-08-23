"""Exception hierarchy for xai-auditor."""


class XAIAuditorError(Exception):
    """Base exception class for all errors in xai-auditor."""
    pass


class ValidationError(XAIAuditorError):
    """Raised when dataset, target, or configuration validation fails."""
    pass


class DatasetError(ValidationError):
    """Raised when an invalid dataset is provided."""
    pass


class TargetError(ValidationError):
    """Raised when target column or label validation fails."""
    pass


class CardinalityError(TargetError):
    """Raised when binary classification target cardinality requirements are violated."""
    pass


class InsufficientDataError(DatasetError):
    """Raised when dataset contains fewer samples than required for auditing."""
    pass


class ZeroVarianceError(ValidationError):
    """Raised when all feature values are constant and variance is zero."""
    pass


class ModelError(XAIAuditorError):
    """Raised when model inference or wrapping encounters an error."""
    pass


class ModelNotFittedError(ModelError):
    """Raised when an unfitted model is provided to the auditor."""
    pass


class ExplainerError(XAIAuditorError):
    """Raised when explanation generation encounters a numerical or structural failure."""
    pass


class AuditError(XAIAuditorError):
    """Raised when an audit dimension execution fails."""
    pass


class ConfigurationError(XAIAuditorError):
    """Raised when invalid parameters or conflicting options are specified."""
    pass

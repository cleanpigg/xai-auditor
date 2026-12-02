"""Custom exception hierarchy for xai-auditor."""


class XAIAuditorError(Exception):
    """Base exception for all errors raised by xai-auditor."""
    pass


class ValidationError(XAIAuditorError):
    """Raised when input datasets, attributions, or configurations fail validation."""
    pass


class ShapeMismatchError(ValidationError):
    """Raised when feature counts or instance dimensions do not match expected shapes."""
    pass


class NumericalIntegrityError(ValidationError):
    """Raised when non-finite values (NaN, Inf) or corrupted numbers violate integrity constraints."""
    pass


class ConfigurationError(XAIAuditorError):
    """Raised when an auditor or evaluation suite is configured with invalid parameters."""
    pass


class AuditExecutionError(XAIAuditorError):
    """Raised when an audit computation fails during execution."""
    pass

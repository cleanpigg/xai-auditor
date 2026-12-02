"""Structured result models and finding representations for xai-auditor."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


class Severity(str, Enum):
    """Severity levels for audit findings."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


@dataclass(frozen=True)
class Finding:
    """
    A specific qualitative observation or risk issue identified during an audit.

    Attributes
    ----------
    dimension : str
        The audit dimension identifier (e.g., 'coverage').
    severity : Severity
        Severity level indicating governance impact.
    title : str
        Short summary of the finding.
    description : str
        Detailed description explaining the issue, affected counts, and context.
    metric_name : Optional[str]
        Associated numerical metric name if applicable.
    metric_value : Optional[float]
        Associated numerical value if applicable.
    details : Dict[str, Any]
        Additional context-specific diagnostic details.
    """
    dimension: str
    severity: Severity
    title: str
    description: str
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuditReport:
    """
    Structured result returned by an audit evaluation.

    Attributes
    ----------
    dimension : str
        Identifier of the audited dimension.
    metrics : Dict[str, Any]
        Dictionary of raw and aggregated quantitative metrics.
    findings : List[Finding]
        List of structured findings identified during evaluation.
    is_assessed : bool
        True if the audit was successfully assessed; False if unassessed due to missing preconditions.
    score : Optional[float]
        Optional normalized score (None if unassessed or if scoring is deferred/unapproved).
    metadata : Dict[str, Any]
        Contextual run metadata.
    """
    dimension: str
    metrics: Dict[str, Any]
    findings: List[Finding]
    is_assessed: bool = True
    score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_html(self, *, title: Optional[str] = None) -> str:
        """Render this audit report as a standalone, offline-ready HTML document."""
        from xai_auditor.results.reporting import _format_html_report

        return _format_html_report(self, title=title)

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serialize this audit report to a standard RFC 8259 JSON string."""
        from xai_auditor.results.reporting import _format_json_report

        return _format_json_report(self, indent=indent)

    def to_file(self, path: Union[str, Path]) -> Path:
        """
        Save this audit report to disk, inferring HTML or JSON format from the
        file extension (`.html`, `.htm`, or `.json`).
        """
        from xai_auditor.results.reporting import _save_report

        return _save_report(self, path)

    def __str__(self) -> str:
        """Return a readable human-friendly terminal summary of this report."""
        from xai_auditor.results.reporting import _format_console_report

        return _format_console_report(self)


@dataclass(frozen=True)
class AuditFailure:
    """
    Explicit record of a failed audit execution within an Auditor run.

    Preserves the original exception type, message, and exception instance
    without silently suppressing failures.
    """
    dimension: str
    error_type: str
    message: str
    exception: BaseException


@dataclass(frozen=True)
class AuditRunResult:
    """
    Structured combined result returned by `Auditor.run(...)`.

    Preserves individual `AuditReport` objects verbatim alongside explicit
    execution status tracking across all known dimensions (`not_requested`,
    `completed`, `failed`, `unexecuted`) and transparent failure records.
    Does not compute an arbitrary composite trust score.
    """
    reports: Dict[str, AuditReport]
    failures: Dict[str, AuditFailure]
    requested_audits: Tuple[str, ...]
    completed_audits: Tuple[str, ...]
    failed_audits: Tuple[str, ...]
    unexecuted_audits: Tuple[str, ...]
    statuses: Dict[str, str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def not_requested_audits(self) -> Tuple[str, ...]:
        """Tuple of known audit dimensions that were not selected for this run."""
        return tuple(dim for dim, status in self.statuses.items() if status == "not_requested")

    @property
    def all_succeeded(self) -> bool:
        """
        True if every requested audit executed and returned an AuditReport
        (including reports with `is_assessed=False`), with zero failures and
        zero fail-fast unexecuted audits.
        """
        return (
            len(self.failed_audits) == 0
            and len(self.unexecuted_audits) == 0
            and set(self.completed_audits) == set(self.requested_audits)
        )

    @property
    def partial_success(self) -> bool:
        """
        True if at least one requested audit completed and at least one requested
        audit either failed or was skipped (`unexecuted`) due to fail-fast.
        """
        return len(self.completed_audits) > 0 and (
            len(self.failed_audits) > 0 or len(self.unexecuted_audits) > 0
        )

    def get_report(self, dimension: str) -> Optional[AuditReport]:
        """Return the AuditReport for `dimension` if completed, else None."""
        return self.reports.get(dimension)

    def get_failure(self, dimension: str) -> Optional[AuditFailure]:
        """Return the AuditFailure for `dimension` if failed, else None."""
        return self.failures.get(dimension)

    def to_html(self, *, title: Optional[str] = None) -> str:
        """Render the combined audit run result as a standalone, offline-ready HTML document."""
        from xai_auditor.results.reporting import _format_html_report

        return _format_html_report(self, title=title)

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serialize the combined audit run result to a standard RFC 8259 JSON string."""
        from xai_auditor.results.reporting import _format_json_report

        return _format_json_report(self, indent=indent)

    def to_file(self, path: Union[str, Path]) -> Path:
        """
        Save the combined audit run result to disk, inferring HTML or JSON format
        from the file extension (`.html`, `.htm`, or `.json`).
        """
        from xai_auditor.results.reporting import _save_report

        return _save_report(self, path)

    def __str__(self) -> str:
        """Return a readable human-friendly terminal summary of the audit run."""
        from xai_auditor.results.reporting import _format_console_report

        return _format_console_report(self)


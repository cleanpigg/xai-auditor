"""Data models and result classes for explainability audits."""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from xai_auditor.core.types import (
    ApprovalStatus,
    AuditDimension,
    DIMENSION_DISPLAY_NAMES,
    DIMENSION_WEIGHTS,
    ModelFamily,
    RiskTier,
)


@dataclass
class Finding:
    """An individual qualitative or quantitative assurance finding."""
    dimension: AuditDimension
    severity: str  # "PASS", "LOW", "MEDIUM", "HIGH", "CRITICAL"
    title: str
    description: str
    recommendation: str
    metric_value: Optional[float] = None


@dataclass
class DimensionResult:
    """The outcome of auditing a single explainability dimension."""
    dimension: AuditDimension
    name: str
    score: int  # 0 to 100
    weight: float  # e.g., 0.25
    metrics: Dict[str, Any]
    findings: List[Finding] = field(default_factory=list)
    raw_evidence: Dict[str, Any] = field(default_factory=dict)
    execution_time_ms: float = 0.0

    @property
    def weighted_contribution(self) -> float:
        """Return the weighted score contribution (score * weight)."""
        return round(self.score * self.weight, 2)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize dimension result to dictionary."""
        return {
            "dimension": self.dimension.value,
            "name": self.name,
            "score": self.score,
            "weight": self.weight,
            "weighted_contribution": self.weighted_contribution,
            "metrics": self.metrics,
            "findings": [asdict(f) for f in self.findings],
            "raw_evidence": self.raw_evidence,
            "execution_time_ms": self.execution_time_ms,
        }


@dataclass
class AuditResult:
    """The comprehensive outcome of a complete multi-dimension explainability audit."""
    trust_score: int  # 0 to 100
    risk_tier: RiskTier
    approval_status: ApprovalStatus
    dimension_results: Dict[AuditDimension, DimensionResult]
    model_name: str
    model_family: ModelFamily
    dataset_name: str
    n_samples: int
    n_features: int
    feature_names: List[str]
    model_performance: Dict[str, float] = field(default_factory=dict)
    audit_config: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    total_execution_time_ms: float = 0.0

    @property
    def is_approved(self) -> bool:
        """Return True if audit outcome is approved for deployment."""
        return self.risk_tier in (RiskTier.LOW_RISK, RiskTier.MEDIUM_RISK)

    def get_dimension(self, dimension: AuditDimension) -> Optional[DimensionResult]:
        """Retrieve result for a specific dimension."""
        return self.dimension_results.get(dimension)

    def get_all_findings(self) -> List[Finding]:
        """Aggregate all findings across all dimensions."""
        all_findings: List[Finding] = []
        for dim_res in self.dimension_results.values():
            all_findings.extend(dim_res.findings)
        return all_findings

    def to_dict(self) -> Dict[str, Any]:
        """Serialize complete audit outcome to dictionary."""
        return {
            "trust_score": self.trust_score,
            "risk_tier": self.risk_tier.value,
            "approval_status": self.approval_status.value,
            "is_approved": self.is_approved,
            "model_name": self.model_name,
            "model_family": self.model_family.value,
            "dataset_name": self.dataset_name,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "feature_names": self.feature_names,
            "model_performance": self.model_performance,
            "audit_config": self.audit_config,
            "timestamp": self.timestamp,
            "total_execution_time_ms": self.total_execution_time_ms,
            "dimensions": {
                dim.value: res.to_dict()
                for dim, res in self.dimension_results.items()
            },
            "findings": [asdict(f) for f in self.get_all_findings()],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def save_json(self, filepath: str, indent: int = 2) -> None:
        """Save audit report to JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(self.to_json(indent=indent))

    def save_html_report(self, filepath: str) -> None:
        """Generate and save standalone HTML governance report."""
        from xai_auditor.reporting.html_reporter import generate_html_report
        html_content = generate_html_report(self)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html_content)

    def save_html(self, filepath: str) -> None:
        """Alias for save_html_report."""
        self.save_html_report(filepath)

    def summary(self) -> str:
        """Return formatted plain-text summary."""
        from xai_auditor.reporting.text_reporter import generate_text_summary
        return generate_text_summary(self)

"""Multi-auditor orchestration engine."""

import time
from typing import Any, Dict, List, Optional, Sequence, Set

from xai_auditor.auditors.base import BaseAuditor
from xai_auditor.auditors.consistency import ConsistencyAuditor
from xai_auditor.auditors.coverage import CoverageAuditor
from xai_auditor.auditors.drift import DriftAuditor
from xai_auditor.auditors.fidelity import FidelityAuditor
from xai_auditor.auditors.manipulation import ManipulationAuditor
from xai_auditor.auditors.stability import StabilityAuditor
from xai_auditor.core.types import AuditDimension
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.results.models import DimensionResult


class AuditRunner:
    """Orchestrates execution of individual and composite audit dimensions."""

    def __init__(
        self,
        dimensions: Optional[Sequence[AuditDimension]] = None,
        stability_kwargs: Optional[Dict[str, Any]] = None,
        fidelity_kwargs: Optional[Dict[str, Any]] = None,
        consistency_kwargs: Optional[Dict[str, Any]] = None,
        manipulation_kwargs: Optional[Dict[str, Any]] = None,
        drift_kwargs: Optional[Dict[str, Any]] = None,
        coverage_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.selected_dimensions: Set[AuditDimension] = (
            set(dimensions)
            if dimensions is not None
            else set(AuditDimension)
        )

        self.auditors: Dict[AuditDimension, BaseAuditor] = {
            AuditDimension.STABILITY: StabilityAuditor(**(stability_kwargs or {})),
            AuditDimension.FIDELITY: FidelityAuditor(**(fidelity_kwargs or {})),
            AuditDimension.CONSISTENCY: ConsistencyAuditor(**(consistency_kwargs or {})),
            AuditDimension.MANIPULATION: ManipulationAuditor(**(manipulation_kwargs or {})),
            AuditDimension.DRIFT: DriftAuditor(**(drift_kwargs or {})),
            AuditDimension.COVERAGE: CoverageAuditor(**(coverage_kwargs or {})),
        }

    def run_all(
        self,
        model: BaseModelAdapter,
        X: Sequence[Sequence[float]],
        feature_names: Optional[Sequence[str]] = None,
        feature_stds: Optional[Sequence[float]] = None,
        feature_means: Optional[Sequence[float]] = None,
        X_monitoring: Optional[Sequence[Sequence[float]]] = None,
    ) -> Dict[AuditDimension, DimensionResult]:
        """Execute selected audit dimensions."""
        results: Dict[AuditDimension, DimensionResult] = {}

        for dim in AuditDimension:
            if dim in self.selected_dimensions:
                auditor = self.auditors[dim]
                dim_result = auditor.audit(
                    model=model,
                    X=X,
                    feature_names=feature_names,
                    feature_stds=feature_stds,
                    feature_means=feature_means,
                    X_monitoring=X_monitoring,
                )
                results[dim] = dim_result

        return results

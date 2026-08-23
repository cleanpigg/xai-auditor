"""Main public Auditor API for xai-auditor."""

import time
from typing import Any, Dict, List, Optional, Sequence, Union

from xai_auditor.auditors.runner import AuditRunner
from xai_auditor.core.exceptions import ModelError
from xai_auditor.core.preprocessing import PreprocessingPipeline
from xai_auditor.core.types import (
    AuditDimension,
    ModelFamily,
)
from xai_auditor.core.validation import DatasetValidator
from xai_auditor.models.adapters import UniversalModelAdapter
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.results.models import AuditResult, DimensionResult
from xai_auditor.scoring.risk_classifier import classify_risk
from xai_auditor.scoring.trust_score import calculate_trust_score


class Auditor:
    """
    Main entry point for quantitative Explainability Auditing and Model Risk Management.
    """

    def __init__(
        self,
        model: Any,
        X: Any,
        y: Optional[Any] = None,
        feature_names: Optional[Sequence[str]] = None,
        dataset_name: str = "Evaluation Dataset",
        model_name: Optional[str] = None,
        model_family: Optional[Union[ModelFamily, str]] = None,
        X_monitoring: Optional[Any] = None,
        dimensions: Optional[Sequence[Union[AuditDimension, str]]] = None,
        custom_dimension_weights: Optional[Dict[AuditDimension, float]] = None,
        stability_kwargs: Optional[Dict[str, Any]] = None,
        fidelity_kwargs: Optional[Dict[str, Any]] = None,
        consistency_kwargs: Optional[Dict[str, Any]] = None,
        manipulation_kwargs: Optional[Dict[str, Any]] = None,
        drift_kwargs: Optional[Dict[str, Any]] = None,
        coverage_kwargs: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        random_seed: Optional[int] = None,
    ) -> None:
        effective_seed = random_seed if random_seed is not None else (seed if seed is not None else 42)
        stab_kw = dict(stability_kwargs or {})
        stab_kw.setdefault("seed", effective_seed)
        fid_kw = dict(fidelity_kwargs or {})
        fid_kw.setdefault("seed", effective_seed)
        cons_kw = dict(consistency_kwargs or {})
        cons_kw.setdefault("seed", effective_seed)
        man_kw = dict(manipulation_kwargs or {})
        man_kw.setdefault("seed", effective_seed)
        drift_kw = dict(drift_kwargs or {})
        drift_kw.setdefault("seed", effective_seed)
        cov_kw = dict(coverage_kwargs or {})
        cov_kw.setdefault("seed", effective_seed)
        # 1. Wrap and validate model
        if isinstance(model, BaseModelAdapter):
            self.model: BaseModelAdapter = model
            if model_name is not None:
                self.model.model_name = model_name
        else:
            self.model = UniversalModelAdapter(
                model=model,
                model_family=model_family,
                model_name=model_name,
            )

        # 2. Validate and standardize primary dataset
        self.X, self.y, self.feature_names = DatasetValidator.validate_dataset(
            X=X,
            y=y,
            feature_names=feature_names,
        )

        # 3. Validate monitoring dataset if provided
        self.X_monitoring: Optional[List[List[float]]] = None
        if X_monitoring is not None:
            clean_mon, _, _ = DatasetValidator.validate_dataset(
                X=X_monitoring,
                y=None,
                feature_names=self.feature_names,
            )
            self.X_monitoring = clean_mon

        self.dataset_name = dataset_name
        self.custom_dimension_weights = custom_dimension_weights

        # 4. Parse selected dimensions
        self.selected_dimensions: Optional[List[AuditDimension]] = None
        if dimensions is not None:
            self.selected_dimensions = []
            for d in dimensions:
                if isinstance(d, AuditDimension):
                    self.selected_dimensions.append(d)
                elif isinstance(d, str):
                    self.selected_dimensions.append(AuditDimension(d.lower()))

        # 5. Fit preprocessing pipeline to capture feature statistics
        self.pipeline = PreprocessingPipeline().fit(self.X)

        # 6. Instantiate runner
        self.runner = AuditRunner(
            dimensions=self.selected_dimensions,
            stability_kwargs=stab_kw,
            fidelity_kwargs=fid_kw,
            consistency_kwargs=cons_kw,
            manipulation_kwargs=man_kw,
            drift_kwargs=drift_kw,
            coverage_kwargs=cov_kw,
        )

    def run(self) -> AuditResult:
        """Execute the complete explainability audit suite and return an AuditResult."""
        start_time = time.perf_counter()

        # Run all selected auditors
        dimension_results = self.runner.run_all(
            model=self.model,
            X=self.X,
            feature_names=self.feature_names,
            feature_stds=self.pipeline.stds,
            feature_means=self.pipeline.means,
            X_monitoring=self.X_monitoring,
        )

        # Extract dimension scores for composite calculation
        scores = {dim: res.score for dim, res in dimension_results.items()}

        # Compute composite trust score
        trust_score = calculate_trust_score(
            dimension_scores=scores,
            custom_weights=self.custom_dimension_weights,
        )

        # Determine risk tier and regulatory approval status
        risk_tier, approval_status = classify_risk(trust_score)

        # Compute baseline model performance if labels were provided
        model_perf: Dict[str, float] = {}
        if self.y is not None and len(self.X) >= 5:
            try:
                preds = self.model.predict_proba(self.X)
                binary_preds = [1 if p >= 0.5 else 0 for p in preds]
                acc = sum(1 for p, act in zip(binary_preds, self.y) if p == act) / len(self.y)
                model_perf["accuracy"] = round(acc, 4)
            except Exception:
                pass

        total_elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return AuditResult(
            trust_score=trust_score,
            risk_tier=risk_tier,
            approval_status=approval_status,
            dimension_results=dimension_results,
            model_name=self.model.model_name,
            model_family=self.model.model_family,
            dataset_name=self.dataset_name,
            n_samples=len(self.X),
            n_features=len(self.feature_names),
            feature_names=self.feature_names,
            model_performance=model_perf,
            audit_config={
                "selected_dimensions": [d.value for d in (self.selected_dimensions or list(AuditDimension))],
            },
            total_execution_time_ms=round(total_elapsed_ms, 2),
        )

    def audit_dimension(self, dimension: Union[AuditDimension, str]) -> DimensionResult:
        """Run a single audit dimension independently."""
        dim_enum = AuditDimension(dimension.lower()) if isinstance(dimension, str) else dimension
        auditor = self.runner.auditors[dim_enum]
        return auditor.audit(
            model=self.model,
            X=self.X,
            feature_names=self.feature_names,
            feature_stds=self.pipeline.stds,
            feature_means=self.pipeline.means,
            X_monitoring=self.X_monitoring,
        )

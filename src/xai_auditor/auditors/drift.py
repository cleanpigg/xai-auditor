"""Dimension 5: Distributional Explanation Drift Auditor (PSI and Wasserstein Distance)."""

import time
from typing import Any, Dict, List, Optional, Sequence

from xai_auditor.auditors.base import BaseAuditor
from xai_auditor.core.preprocessing import PreprocessingPipeline
from xai_auditor.core.types import AuditDimension, ExplainerFamily
from xai_auditor.explainers.registry import create_explainer
from xai_auditor.metrics.drift import (
    calculate_feature_psi,
    calculate_standardized_wasserstein,
    calculate_wasserstein_distance_1d,
)
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.results.models import DimensionResult, Finding
from xai_auditor.scoring.dimension_scores import score_drift


class DriftAuditor(BaseAuditor):
    """
    Evaluates temporal and cohort explanation stability between baseline and
    monitoring data partitions using the Population Stability Index (PSI)
    and Standardized Wasserstein Distance on feature attribution distributions.
    """

    def __init__(
        self,
        split_ratio: float = 0.5,
        n_samples_per_window: int = 100,
        bin_strategy: str = "quantile",
        n_bins: int = 4,
        seed: int = 42,
    ) -> None:
        self.split_ratio = split_ratio
        self.n_samples_per_window = n_samples_per_window
        self.bin_strategy = bin_strategy
        self.n_bins = n_bins
        self.seed = seed

    @property
    def dimension(self) -> AuditDimension:
        return AuditDimension.DRIFT

    def audit(
        self,
        model: BaseModelAdapter,
        X: Sequence[Sequence[float]],
        feature_names: Optional[Sequence[str]] = None,
        feature_stds: Optional[Sequence[float]] = None,
        feature_means: Optional[Sequence[float]] = None,
        X_monitoring: Optional[Sequence[Sequence[float]]] = None,
        **kwargs: Any,
    ) -> DimensionResult:
        start_time = time.perf_counter()

        p = len(X[0])
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{j}" for j in range(p)]
        )

        # 1. Establish baseline and monitoring matrices with dynamic sample window
        if X_monitoring is not None:
            base_X = list(X)[:min(len(X), self.n_samples_per_window)]
            mon_X = list(X_monitoring)[:min(len(X_monitoring), self.n_samples_per_window)]
        else:
            b_split, m_split = PreprocessingPipeline.baseline_monitoring_split(
                X, split_ratio=self.split_ratio
            )
            base_X = b_split[:min(len(b_split), self.n_samples_per_window)]
            mon_X = m_split[:min(len(m_split), self.n_samples_per_window)]

        explainer = create_explainer(
            ExplainerFamily.SHAP,
            model,
            background_data=base_X,
            seed=self.seed,
        )

        base_explanations = [
            explainer.explain_instance(row, feature_names=names) for row in base_X
        ]
        mon_explanations = [
            explainer.explain_instance(row, feature_names=names) for row in mon_X
        ]

        # 2. Compute PSI and Wasserstein per feature
        feature_psis: Dict[str, float] = {}
        feature_wassersteins: Dict[str, float] = {}
        feature_std_wassersteins: Dict[str, float] = {}

        for j in range(p):
            f_name = names[j]
            base_vals = [abs(exp.attributions[j]) for exp in base_explanations]
            mon_vals = [abs(exp.attributions[j]) for exp in mon_explanations]

            psi = calculate_feature_psi(
                base_vals,
                mon_vals,
                n_bins=self.n_bins,
                bin_strategy=self.bin_strategy,
            )
            wass = calculate_wasserstein_distance_1d(base_vals, mon_vals)
            std_wass = calculate_standardized_wasserstein(base_vals, mon_vals)

            feature_psis[f_name] = psi
            feature_wassersteins[f_name] = wass
            feature_std_wassersteins[f_name] = std_wass

        max_psi = max(feature_psis.values()) if feature_psis else 0.0
        avg_psi = sum(feature_psis.values()) / max(1, len(feature_psis))
        avg_wass = sum(feature_wassersteins.values()) / max(1, len(feature_wassersteins))
        avg_std_wass = sum(feature_std_wassersteins.values()) / max(1, len(feature_std_wassersteins))

        # 3. Compute dimension score
        score = score_drift(
            mean_feature_psi=avg_psi,
            mean_standardized_wasserstein=avg_std_wass,
        )

        # 4. Generate findings
        findings: List[Finding] = []
        if avg_psi < 0.10 and avg_std_wass < 0.35:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="PASS",
                    title="Stationary Explanation Distribution Verified",
                    description=(
                        f"No significant explanation drift detected across temporal partitions "
                        f"(Mean PSI = {avg_psi:.4f}, Mean Std Wasserstein = {avg_std_wass:.4f})."
                    ),
                    recommendation="Continue standard scheduled explanation drift telemetry.",
                    metric_value=avg_psi,
                )
            )
        elif avg_psi < 0.25 and avg_std_wass < 0.75:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="MEDIUM",
                    title="Moderate Explanation Drift Observed",
                    description=(
                        f"Moderate shift in attribution distributions "
                        f"(Mean PSI = {avg_psi:.4f}, Mean Std Wasserstein = {avg_std_wass:.4f})."
                    ),
                    recommendation="Review recent feature distribution shifts and investigate population changes.",
                    metric_value=avg_psi,
                )
            )
        else:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="HIGH",
                    title="Critical Explanation Drift Detected",
                    description=(
                        f"Significant divergence in attribution profiles "
                        f"(Mean PSI = {avg_psi:.4f}, Max PSI = {max_psi:.4f}, "
                        f"Mean Std Wasserstein = {avg_std_wass:.4f}). "
                        "Explanations no longer reflect baseline distribution characteristics."
                    ),
                    recommendation="Trigger model and explainer recalibration immediately.",
                    metric_value=avg_psi,
                )
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return DimensionResult(
            dimension=self.dimension,
            name=self.name,
            score=score,
            weight=self.default_weight,
            metrics={
                "mean_feature_psi": round(avg_psi, 4),
                "max_feature_psi": round(max_psi, 4),
                "mean_wasserstein_distance": round(avg_wass, 4),
                "mean_standardized_wasserstein": round(avg_std_wass, 4),
                "baseline_samples": len(base_X),
                "monitoring_samples": len(mon_X),
                "bin_strategy": self.bin_strategy,
            },
            findings=findings,
            raw_evidence={
                "feature_psis": {k: round(v, 4) for k, v in feature_psis.items()},
                "feature_wassersteins": {k: round(v, 4) for k, v in feature_wassersteins.items()},
                "feature_std_wassersteins": {k: round(v, 4) for k, v in feature_std_wassersteins.items()},
            },
            execution_time_ms=round(elapsed_ms, 2),
        )


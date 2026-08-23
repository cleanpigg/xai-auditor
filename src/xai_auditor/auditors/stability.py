"""Dimension 1: Local Lipschitz Stability Auditor."""

import random
import time
from typing import Any, Dict, List, Optional, Sequence

from xai_auditor.auditors.base import BaseAuditor
from xai_auditor.core.linalg import euclidean_distance, mean
from xai_auditor.core.types import AuditDimension, ExplainerFamily
from xai_auditor.explainers.registry import create_explainer
from xai_auditor.metrics.correlation import spearman_rank_correlation
from xai_auditor.metrics.similarity import attribution_variance
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.results.models import DimensionResult, Finding
from xai_auditor.scoring.dimension_scores import score_stability


class StabilityAuditor(BaseAuditor):
    """
    Evaluates attribution invariance and rank preservation under small
    epsilon-Gaussian feature perturbations (Lipschitz stability).
    """

    def __init__(
        self,
        epsilon: float = 0.02,
        n_samples: int = 15,
        seed: int = 42,
    ) -> None:
        self.epsilon = epsilon
        self.n_samples = n_samples
        self.seed = seed

    @property
    def dimension(self) -> AuditDimension:
        return AuditDimension.STABILITY

    def audit(
        self,
        model: BaseModelAdapter,
        X: Sequence[Sequence[float]],
        feature_names: Optional[Sequence[str]] = None,
        feature_stds: Optional[Sequence[float]] = None,
        feature_means: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> DimensionResult:
        start_time = time.perf_counter()

        n_pts = min(len(X), self.n_samples)
        sample_X = [list(X[i]) for i in range(n_pts)]
        p = len(sample_X[0])

        stds = list(feature_stds) if feature_stds else [1.0] * p
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{j}" for j in range(p)]
        )

        explainer = create_explainer(
            ExplainerFamily.SHAP,
            model,
            background_data=sample_X,
            seed=self.seed,
        )

        # 1. Compute baseline explanations
        baseline_explanations = [
            explainer.explain_instance(row, feature_names=names)
            for row in sample_X
        ]
        base_attributions = [exp.attributions for exp in baseline_explanations]

        # 2. Synthesize epsilon-perturbed instances and compute explanations
        rng = random.Random(self.seed)
        perturbed_X: List[List[float]] = []
        for i in range(n_pts):
            perturbed_row = [
                sample_X[i][j] + rng.uniform(-self.epsilon * stds[j], self.epsilon * stds[j])
                for j in range(p)
            ]
            perturbed_X.append(perturbed_row)

        perturbed_explanations = [
            explainer.explain_instance(row, feature_names=names)
            for row in perturbed_X
        ]
        pert_attributions = [exp.attributions for exp in perturbed_explanations]

        # 3. Calculate stability metrics
        instance_consistencies: List[float] = []
        rank_correlations: List[float] = []
        euclidean_deltas: List[float] = []

        for i in range(n_pts):
            dist = euclidean_distance(base_attributions[i], pert_attributions[i])
            euclidean_deltas.append(dist)
            # Local consistency: max(0, 1 - 3 * dist)
            c_local = max(0.0, 1.0 - 3.0 * dist)
            instance_consistencies.append(c_local)

            corr = spearman_rank_correlation(base_attributions[i], pert_attributions[i])
            rank_correlations.append(corr)

        avg_consistency = mean(instance_consistencies)
        avg_rank_corr = mean(rank_correlations)
        avg_variance = attribution_variance(base_attributions, pert_attributions)
        avg_distance = mean(euclidean_deltas)

        # 4. Compute dimension score
        score = score_stability(
            local_consistency=avg_consistency,
            rank_correlation=avg_rank_corr,
        )

        # 5. Generate findings
        findings: List[Finding] = []
        if score >= 80:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="PASS",
                    title="High Local Lipschitz Stability Verified",
                    description=(
                        f"Explanation attributions remained robust under epsilon={self.epsilon} "
                        f"perturbations with average rank correlation of {avg_rank_corr:.3f}."
                    ),
                    recommendation="Maintain standard explanation stability monitoring.",
                    metric_value=avg_rank_corr,
                )
            )
        elif score >= 65:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="MEDIUM",
                    title="Moderate Local Perturbation Sensitivity",
                    description=(
                        f"Attribution rank correlation degraded to {avg_rank_corr:.3f} under "
                        "minor feature noise."
                    ),
                    recommendation="Consider increasing explainer sampling budget or regularizing the model.",
                    metric_value=avg_rank_corr,
                )
            )
        else:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="HIGH",
                    title="Severe Explanation Instability Detected",
                    description="Minor non-semantic feature perturbations cause dramatic flips in attribution ranks.",
                    recommendation="Do not deploy explainer without smoothing or gradient regularized models.",
                    metric_value=avg_rank_corr,
                )
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return DimensionResult(
            dimension=self.dimension,
            name=self.name,
            score=score,
            weight=self.default_weight,
            metrics={
                "local_consistency": round(avg_consistency, 4),
                "spearman_rank_correlation": round(avg_rank_corr, 4),
                "attribution_variance": round(avg_variance, 6),
                "mean_euclidean_delta": round(avg_distance, 4),
                "epsilon_tested": self.epsilon,
                "n_samples_tested": n_pts,
            },
            findings=findings,
            raw_evidence={
                "instance_consistencies": [round(c, 4) for c in instance_consistencies[:5]],
                "euclidean_deltas": [round(d, 4) for d in euclidean_deltas[:5]],
            },
            execution_time_ms=round(elapsed_ms, 2),
        )

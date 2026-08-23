"""Dimension 2: Attribution Fidelity Auditor (ROAR and KAR Feature Ablation)."""

import time
from typing import Any, Dict, List, Optional, Sequence

from xai_auditor.auditors.base import BaseAuditor
from xai_auditor.core.linalg import mean
from xai_auditor.core.types import AuditDimension, ExplainerFamily
from xai_auditor.explainers.registry import create_explainer
from xai_auditor.metrics.fidelity import evaluate_kar_curve, evaluate_roar_curve
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.results.models import DimensionResult, Finding
from xai_auditor.scoring.dimension_scores import score_fidelity


class FidelityAuditor(BaseAuditor):
    """
    Evaluates empirical causal faithfulness of feature attributions using
    ROAR (Remove and Retain) and KAR (Keep and Retain) probability curves.
    """

    def __init__(
        self,
        n_samples: int = 15,
        max_ablation_steps: int = 6,
        seed: int = 42,
    ) -> None:
        self.n_samples = n_samples
        self.max_ablation_steps = max_ablation_steps
        self.seed = seed

    @property
    def dimension(self) -> AuditDimension:
        return AuditDimension.FIDELITY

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

        means = list(feature_means) if feature_means else [mean([row[j] for row in sample_X]) for j in range(p)]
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

        explanations = [
            explainer.explain_instance(row, feature_names=names)
            for row in sample_X
        ]
        attributions = [exp.attributions for exp in explanations]

        # 1. Evaluate ROAR curve (Remove and Retest)
        roar_steps, roar_effectiveness = evaluate_roar_curve(
            model=model,
            X=sample_X,
            attributions=attributions,
            feature_means=means,
            max_steps=self.max_ablation_steps,
        )

        # 2. Evaluate KAR curve (Keep and Retest)
        kar_steps, kar_recovery = evaluate_kar_curve(
            model=model,
            X=sample_X,
            attributions=attributions,
            feature_means=means,
            max_steps=self.max_ablation_steps,
        )

        # 3. Compute dimension score
        score = score_fidelity(roar_effectiveness=roar_effectiveness)

        # 4. Generate findings
        findings: List[Finding] = []
        if score >= 75:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="PASS",
                    title="High Attribution Causal Faithfulness",
                    description=(
                        f"Systematic removal of top-attributed features triggered significant model "
                        f"prediction displacement (ROAR effectiveness: {roar_effectiveness:.3f})."
                    ),
                    recommendation="Attribution rankings accurately capture decision drivers.",
                    metric_value=roar_effectiveness,
                )
            )
        else:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="HIGH",
                    title="Attribution Faithfulness Deficit",
                    description=(
                        "Ablating top-ranked features did not produce proportional prediction changes, "
                        "indicating potential surrogate hallucination."
                    ),
                    recommendation="Re-evaluate explainer background reference sets and check feature collinearity.",
                    metric_value=roar_effectiveness,
                )
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return DimensionResult(
            dimension=self.dimension,
            name=self.name,
            score=score,
            weight=self.default_weight,
            metrics={
                "roar_effectiveness": round(roar_effectiveness, 4),
                "kar_recovery_rate": round(kar_recovery, 4),
                "max_ablation_steps": len(roar_steps),
                "n_samples_tested": n_pts,
            },
            findings=findings,
            raw_evidence={
                "roar_step_curves": [round(s, 4) for s in roar_steps],
                "kar_step_curves": [round(s, 4) for s in kar_steps],
            },
            execution_time_ms=round(elapsed_ms, 2),
        )

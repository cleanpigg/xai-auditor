"""Dimension 4: Adversarial Manipulation Resistance Auditor (Explanation Manipulation Index)."""

import time
from typing import Any, Dict, List, Optional, Sequence

from xai_auditor.auditors.base import BaseAuditor
from xai_auditor.core.types import AuditDimension, ExplainerFamily
from xai_auditor.explainers.lime_explainer import LocalLinearLimeExplainer
from xai_auditor.explainers.shap_explainer import PermutationShapExplainer
from xai_auditor.metrics.manipulation import calculate_explanation_manipulation_index
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.results.models import DimensionResult, Finding
from xai_auditor.scoring.dimension_scores import score_manipulation_resistance


class ManipulationAuditor(BaseAuditor):
    """
    Evaluates attribution sensitivity to explainer hyperparameter tuning
    (LIME kernel widths, sample budgets, SHAP background reference slices)
    to synthesize the Explanation Manipulation Index (EMI).
    """

    def __init__(
        self,
        n_samples: int = 10,
        seed: int = 42,
    ) -> None:
        self.n_samples = n_samples
        self.seed = seed

    @property
    def dimension(self) -> AuditDimension:
        return AuditDimension.MANIPULATION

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

        # 1. Test 4 LIME parameter regimes:
        # Config 1: Default (sigma=0.75, N=50)
        # Config 2: Narrow Window (sigma=0.35, N=30)
        # Config 3: Broad Window (sigma=1.50, N=100)
        # Config 4: Sparse Sample (sigma=0.75, N=20)
        lime_configs = [
            {"kernel_width": 0.75, "n_samples": 50},
            {"kernel_width": 0.35, "n_samples": 30},
            {"kernel_width": 1.50, "n_samples": 100},
            {"kernel_width": 0.75, "n_samples": 20},
        ]
        lime_regimes: List[List[List[float]]] = []

        for cfg in lime_configs:
            lime_exp = LocalLinearLimeExplainer(
                model=model,
                feature_stds=stds,
                n_samples=cfg["n_samples"],
                kernel_width=cfg["kernel_width"],
                seed=self.seed,
            )
            regime_attrs = [
                lime_exp.explain_instance(row, feature_names=names).attributions
                for row in sample_X
            ]
            lime_regimes.append(regime_attrs)

        # 2. Test 3 SHAP background regimes:
        # Config 1: Full background (N=30)
        # Config 2: Medium background (N=10)
        # Config 3: Small background (N=5)
        shap_bg_sizes = [min(len(sample_X), 30), min(len(sample_X), 10), min(len(sample_X), 5)]
        shap_regimes: List[List[List[float]]] = []

        for bg_size in shap_bg_sizes:
            bg_slice = sample_X[:max(1, bg_size)]
            shap_exp = PermutationShapExplainer(
                model=model,
                background_data=bg_slice,
                n_permutations=15,
                seed=self.seed,
            )
            regime_attrs = [
                shap_exp.explain_instance(row, feature_names=names).attributions
                for row in sample_X
            ]
            shap_regimes.append(regime_attrs)

        # 3. Calculate EMI
        emi = calculate_explanation_manipulation_index(
            lime_regime_attributions=lime_regimes,
            shap_regime_attributions=shap_regimes,
        )

        # 4. Compute dimension score
        score = score_manipulation_resistance(emi=emi)

        # 5. Generate findings
        findings: List[Finding] = []
        if emi <= 0.20:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="PASS",
                    title="High Resistance to Hyperparameter Manipulation",
                    description=(
                        f"Explanation Manipulation Index is low (EMI = {emi:.3f}). "
                        "Attributions remain stable across varying kernel widths and reference set sizes."
                    ),
                    recommendation="Parameter configuration is robust against adversary tuning.",
                    metric_value=emi,
                )
            )
        else:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="HIGH",
                    title="Vulnerability to Explainer Cherry-Picking Detected",
                    description=(
                        f"Attributions shifted significantly under explainer hyperparameter variation (EMI = {emi:.3f}). "
                        "An operator could manipulate perceived feature importance by altering kernel width."
                    ),
                    recommendation="Fix and cryptographically lock explainer hyperparameters in governance registry.",
                    metric_value=emi,
                )
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return DimensionResult(
            dimension=self.dimension,
            name=self.name,
            score=score,
            weight=self.default_weight,
            metrics={
                "explanation_manipulation_index": round(emi, 4),
                "lime_regimes_evaluated": len(lime_configs),
                "shap_regimes_evaluated": len(shap_bg_sizes),
                "n_samples_tested": n_pts,
            },
            findings=findings,
            raw_evidence={
                "lime_configs_tested": [str(c) for c in lime_configs],
                "shap_bg_sizes_tested": shap_bg_sizes,
            },
            execution_time_ms=round(elapsed_ms, 2),
        )

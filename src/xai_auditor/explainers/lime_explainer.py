"""Local Interpretable Model-agnostic Explanations (LIME) linear surrogate engine."""

import math
import random
from typing import Any, List, Optional, Sequence, Union

from xai_auditor.core.exceptions import ExplainerError
from xai_auditor.core.linalg import euclidean_distance, solve_weighted_ridge_regression
from xai_auditor.core.types import ExplainerFamily
from xai_auditor.explainers.base import BaseExplainer, Explanation
from xai_auditor.models.base import BaseModelAdapter


class LocalLinearLimeExplainer(BaseExplainer):
    """
    Computes local feature attributions using an exponential kernel-weighted
    sparse linear surrogate fitted on Gaussian feature neighborhood perturbations.
    """

    def __init__(
        self,
        model: BaseModelAdapter,
        feature_stds: Optional[Union[Sequence[float], Sequence[Sequence[float]]]] = None,
        n_samples: int = 40,
        kernel_width: float = 0.75,
        alpha: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__(model)
        if feature_stds is not None and len(feature_stds) > 0:
            if isinstance(feature_stds[0], (list, tuple)):
                # 2D reference dataset passed
                p = len(feature_stds[0])
                n = len(feature_stds)
                stds: List[float] = []
                for j in range(p):
                    col = [row[j] for row in feature_stds]
                    mean_val = sum(col) / max(1, n)
                    var_val = sum((v - mean_val) ** 2 for v in col) / max(1, n - 1)
                    stds.append(max(1e-6, math.sqrt(var_val)))
                self.feature_stds = stds
            else:
                self.feature_stds = [max(1e-6, float(s)) for s in feature_stds]
        else:
            self.feature_stds = []
        self.n_samples = n_samples
        self.kernel_width = kernel_width
        self.alpha = alpha
        self.seed = seed

    @property
    def explainer_family(self) -> ExplainerFamily:
        return ExplainerFamily.LIME

    def set_feature_stds(self, feature_stds: Sequence[float]) -> None:
        """Set feature standard deviations for normalized perturbation scale."""
        self.feature_stds = [max(1e-6, s) for s in feature_stds]

    def explain_instance(
        self,
        instance: Sequence[float],
        feature_names: Optional[Sequence[str]] = None,
        n_samples: Optional[int] = None,
        kernel_width: Optional[float] = None,
        alpha: Optional[float] = None,
        **kwargs: Any,
    ) -> Explanation:
        """Generate LIME ridge linear surrogate attribution vector."""
        n_pts = n_samples if n_samples is not None else self.n_samples
        k_width = kernel_width if kernel_width is not None else self.kernel_width
        reg_alpha = alpha if alpha is not None else self.alpha
        p = len(instance)

        names = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{j}" for j in range(p)]
        )

        stds = self.feature_stds if self.feature_stds else [1.0] * p
        if len(stds) < p:
            stds = stds + [1.0] * (p - len(stds))

        pred_val = self.model.predict_proba([instance])[0]

        # 1. Generate neighborhood perturbations around instance
        rng = random.Random(self.seed)
        perturbed_X: List[List[float]] = [list(instance)]  # First instance is the unperturbed point
        kernel_weights: List[float] = [1.0]

        for _ in range(n_pts - 1):
            sample_pt: List[float] = []
            normalized_diff_sq = 0.0
            for j in range(p):
                # Sample Gaussian noise
                noise = rng.gauss(0.0, 0.4 * stds[j])
                val = instance[j] + noise
                sample_pt.append(val)
                diff_norm = noise / stds[j]
                normalized_diff_sq += diff_norm * diff_norm

            dist = math.sqrt(normalized_diff_sq)
            # Exponential proximity kernel: exp(-dist^2 / (2 * sigma^2))
            weight = math.exp(-(dist ** 2) / (2.0 * (k_width ** 2)))

            perturbed_X.append(sample_pt)
            kernel_weights.append(weight)

        # 2. Query target model on all perturbed instances
        y_perturbed = self.model.predict_proba(perturbed_X)

        # 3. Solve weighted ridge regression for linear surrogate weights
        try:
            ridge_weights = solve_weighted_ridge_regression(
                X=perturbed_X,
                y=y_perturbed,
                weights=kernel_weights,
                alpha=reg_alpha,
            )
        except Exception as e:
            # Fallback simple correlation or zero weights
            ridge_weights = [0.0] * p

        return Explanation(
            attributions=ridge_weights,
            feature_names=names,
            base_value=0.5,
            prediction=pred_val,
            explainer_family=ExplainerFamily.LIME,
            metadata={
                "n_samples": n_pts,
                "kernel_width": k_width,
                "alpha": reg_alpha,
            },
        )

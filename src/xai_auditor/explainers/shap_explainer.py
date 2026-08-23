"""Permutation Shapley value explanation engine with efficiency additivity constraint."""

import math
import random
from typing import Any, List, Optional, Sequence

from xai_auditor.core.exceptions import ExplainerError
from xai_auditor.core.linalg import mean
from xai_auditor.core.types import ExplainerFamily
from xai_auditor.explainers.base import BaseExplainer, Explanation
from xai_auditor.models.base import BaseModelAdapter


class PermutationShapExplainer(BaseExplainer):
    """
    Computes game-theoretic Shapley feature attributions using marginal permutation sampling
    over background reference datasets, strictly enforcing the efficiency/additivity constraint:
    sum_j phi_j = f(x) - E[f(z)].
    """

    def __init__(
        self,
        model: BaseModelAdapter,
        background_data: Optional[Sequence[Sequence[float]]] = None,
        background_size: Optional[int] = None,
        n_permutations: int = 15,
        seed: int = 42,
    ) -> None:
        super().__init__(model)
        if background_data is not None:
            bg = list(background_data)
            if background_size is not None and background_size > 0:
                bg = bg[:background_size]
            self.background_data = bg
        else:
            self.background_data = []
        self.n_permutations = n_permutations
        self.seed = seed
        self._base_value: Optional[float] = None


    @property
    def explainer_family(self) -> ExplainerFamily:
        return ExplainerFamily.SHAP

    def set_background(self, background_data: Sequence[Sequence[float]]) -> None:
        """Set or update the background reference distribution."""
        self.background_data = [list(r) for r in background_data]
        self._base_value = None

    def compute_base_value(self) -> float:
        """Compute expected baseline value E[f(z)] over background samples."""
        if self._base_value is not None:
            return self._base_value

        if not self.background_data:
            return 0.5

        sample_size = min(len(self.background_data), 30)
        subset = self.background_data[:sample_size]
        preds = self.model.predict_proba(subset)
        self._base_value = mean(preds)
        return self._base_value

    def explain_instance(
        self,
        instance: Sequence[float],
        feature_names: Optional[Sequence[str]] = None,
        n_permutations: Optional[int] = None,
        **kwargs: Any,
    ) -> Explanation:
        """Calculate Shapley attribution vector for an individual instance."""
        n_perms = n_permutations if n_permutations is not None else self.n_permutations
        p = len(instance)
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{j}" for j in range(p)]
        )

        pred_val = self.model.predict_proba([instance])[0]
        base_val = self.compute_base_value()

        # Background sample slice
        bg_samples = self.background_data if self.background_data else [[0.0] * p]
        n_bg = min(len(bg_samples), 15)
        active_bg = bg_samples[:n_bg]

        raw_attributions = [0.0] * p
        rng = random.Random(self.seed)

        # Permutation sampling loop
        for perm_idx in range(n_perms):
            perm = list(range(p))
            rng.shuffle(perm)

            # Evaluate marginal additions along permutation path
            # S: set of features evaluated so far
            current_x = list(instance)
            # Pick a random reference background instance for this permutation
            ref_z = active_bg[perm_idx % len(active_bg)]

            # Start with all-reference
            coalition = list(ref_z)
            prev_pred = self.model.predict_proba([coalition])[0]

            for feature_j in perm:
                coalition[feature_j] = instance[feature_j]
                curr_pred = self.model.predict_proba([coalition])[0]
                marginal_contribution = curr_pred - prev_pred
                raw_attributions[feature_j] += marginal_contribution
                prev_pred = curr_pred

        # Average over permutations
        for j in range(p):
            raw_attributions[j] /= max(1, n_perms)

        # Enforce Shapley Efficiency/Additivity constraint: sum(phi_j) == pred_val - base_val
        target_diff = pred_val - base_val
        raw_sum = sum(raw_attributions)

        if abs(raw_sum) > 1e-9:
            scale_factor = target_diff / raw_sum
            final_attributions = [a * scale_factor for a in raw_attributions]
        else:
            final_attributions = [target_diff / max(1, p)] * p

        return Explanation(
            attributions=final_attributions,
            feature_names=names,
            base_value=base_val,
            prediction=pred_val,
            explainer_family=ExplainerFamily.SHAP,
            metadata={
                "n_permutations": n_perms,
                "raw_sum": raw_sum,
                "target_diff": target_diff,
            },
        )

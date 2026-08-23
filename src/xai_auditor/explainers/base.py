"""Base interfaces and data structures for XAI explainers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from xai_auditor.core.types import ExplainerFamily
from xai_auditor.models.base import BaseModelAdapter


@dataclass
class Explanation:
    """Represents a feature attribution explanation for a specific sample."""
    attributions: List[float]
    feature_names: List[str]
    base_value: float
    prediction: float
    explainer_family: ExplainerFamily
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def absolute_attributions(self) -> List[float]:
        """Return absolute attribution magnitudes."""
        return [abs(a) for a in self.attributions]

    def get_top_k_indices(self, k: int = 3) -> List[int]:
        """Return indices of top-k features sorted by absolute importance."""
        indexed = sorted(
            enumerate(self.attributions),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        return [idx for idx, _ in indexed[:k]]

    def get_top_k_features(self, k: int = 3) -> List[str]:
        """Return names of top-k features sorted by absolute importance."""
        indices = self.get_top_k_indices(k=k)
        return [self.feature_names[i] for i in indices if i < len(self.feature_names)]

    def top_features(self, k: int = 3) -> List[str]:
        """Convenience alias for get_top_k_features."""
        return self.get_top_k_features(k=k)

    def top_indices(self, k: int = 3) -> List[int]:
        """Convenience alias for get_top_k_indices."""
        return self.get_top_k_indices(k=k)



class BaseExplainer(ABC):
    """Abstract interface for local feature attribution explainers."""

    def __init__(self, model: BaseModelAdapter) -> None:
        self.model = model

    @property
    @abstractmethod
    def explainer_family(self) -> ExplainerFamily:
        """Return the explainer algorithm family."""
        pass

    @abstractmethod
    def explain_instance(
        self,
        instance: Sequence[float],
        feature_names: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> Explanation:
        """Generate feature attribution explanation for a single instance."""
        pass

    def explain_batch(
        self,
        X: Sequence[Sequence[float]],
        feature_names: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> List[Explanation]:
        """Generate explanations for multiple instances."""
        return [
            self.explain_instance(row, feature_names=feature_names, **kwargs)
            for row in X
        ]

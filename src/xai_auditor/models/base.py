"""Abstract base interface and protocols for model adapters."""

from abc import ABC, abstractmethod
from typing import Any, Callable, List, Optional, Sequence

from xai_auditor.core.types import ModelFamily


class BaseModelAdapter(ABC):
    """Abstract interface that all machine learning models must satisfy for auditing."""

    @abstractmethod
    def predict_proba(self, X: Sequence[Sequence[float]]) -> List[float]:
        """
        Return positive class prediction probabilities P(y=1 | x) for each sample in X.
        Must return a list of floats in range [0.0, 1.0].
        """
        pass

    @property
    @abstractmethod
    def model_family(self) -> ModelFamily:
        """Return the model family classification."""
        pass

    @property
    def model_name(self) -> str:
        """Return a human-readable model name."""
        if hasattr(self, "_model_name") and self._model_name:
            return self._model_name
        return self.model_family.value.replace("_", " ").title()

    @model_name.setter
    def model_name(self, value: str) -> None:
        self._model_name = value

    def get_underlying_model(self) -> Any:
        """Return raw underlying model instance."""
        return self

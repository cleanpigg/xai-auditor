"""Abstract base interface for audit dimension evaluators."""

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

from xai_auditor.core.types import (
    DIMENSION_DISPLAY_NAMES,
    DIMENSION_WEIGHTS,
    AuditDimension,
)
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.results.models import DimensionResult, Finding


class BaseAuditor(ABC):
    """Abstract base class for all individual explainability audit dimensions."""

    @property
    @abstractmethod
    def dimension(self) -> AuditDimension:
        """Return audit dimension enum."""
        pass

    @property
    def name(self) -> str:
        """Return human-readable dimension name."""
        return DIMENSION_DISPLAY_NAMES[self.dimension]

    @property
    def default_weight(self) -> float:
        """Return standard regulatory weight."""
        return DIMENSION_WEIGHTS[self.dimension]

    @abstractmethod
    def audit(
        self,
        model: BaseModelAdapter,
        X: Sequence[Sequence[float]],
        feature_names: Optional[Sequence[str]] = None,
        feature_stds: Optional[Sequence[float]] = None,
        feature_means: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> DimensionResult:
        """Execute dimension audit and return structured DimensionResult."""
        pass

"""Model wrappers, interfaces, and reference architectures."""

from xai_auditor.models.adapters import UniversalModelAdapter
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.models.builtins import (
    BuiltinLogisticRegression,
    BuiltinMLP,
    BuiltinRandomForest,
    BuiltinXGBoost,
)

__all__ = [
    "BaseModelAdapter",
    "UniversalModelAdapter",
    "BuiltinLogisticRegression",
    "BuiltinRandomForest",
    "BuiltinXGBoost",
    "BuiltinMLP",
]

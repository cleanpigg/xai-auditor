"""Explainer factory and registry."""

from typing import Any, Dict, Optional, Type

from xai_auditor.core.exceptions import ConfigurationError
from xai_auditor.core.types import ExplainerFamily
from xai_auditor.explainers.base import BaseExplainer
from xai_auditor.explainers.lime_explainer import LocalLinearLimeExplainer
from xai_auditor.explainers.shap_explainer import PermutationShapExplainer
from xai_auditor.models.base import BaseModelAdapter

_EXPLAINER_REGISTRY: Dict[ExplainerFamily, Type[BaseExplainer]] = {
    ExplainerFamily.SHAP: PermutationShapExplainer,
    ExplainerFamily.LIME: LocalLinearLimeExplainer,
}


def register_explainer(family: ExplainerFamily, explainer_cls: Type[BaseExplainer]) -> None:
    """Register a custom explainer class."""
    _EXPLAINER_REGISTRY[family] = explainer_cls


def create_explainer(
    family: ExplainerFamily,
    model: BaseModelAdapter,
    **kwargs: Any,
) -> BaseExplainer:
    """Instantiate an explainer by family."""
    if family not in _EXPLAINER_REGISTRY:
        raise ConfigurationError(f"Unsupported explainer family: {family}. Available: {list(_EXPLAINER_REGISTRY.keys())}")
    return _EXPLAINER_REGISTRY[family](model, **kwargs)

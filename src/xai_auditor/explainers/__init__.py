"""Explainer interfaces, permutation SHAP, and sparse LIME engines."""

from xai_auditor.explainers.base import BaseExplainer, Explanation
from xai_auditor.explainers.lime_explainer import LocalLinearLimeExplainer
from xai_auditor.explainers.registry import create_explainer, register_explainer
from xai_auditor.explainers.shap_explainer import PermutationShapExplainer

__all__ = [
    "BaseExplainer",
    "Explanation",
    "PermutationShapExplainer",
    "LocalLinearLimeExplainer",
    "create_explainer",
    "register_explainer",
]

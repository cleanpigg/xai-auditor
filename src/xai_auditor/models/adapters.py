"""Adapters to wrap third-party machine learning models."""

import math
from typing import Any, Callable, List, Optional, Sequence, Union

from xai_auditor.core.exceptions import ModelError
from xai_auditor.core.types import ModelFamily
from xai_auditor.models.base import BaseModelAdapter


class UniversalModelAdapter(BaseModelAdapter):
    """
    Wraps standard Scikit-Learn classifiers, XGBoost models, LightGBM models,
    or arbitrary Python prediction callables.
    """

    def __init__(
        self,
        model: Any,
        model_family: Optional[Union[ModelFamily, str]] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self._raw_model = model
        self._custom_name = model_name

        if isinstance(model_family, str):
            try:
                self._family = ModelFamily(model_family.lower())
            except ValueError:
                self._family = ModelFamily.CUSTOM
        elif isinstance(model_family, ModelFamily):
            self._family = model_family
        else:
            self._family = self._infer_model_family(model)

    def _infer_model_family(self, model: Any) -> ModelFamily:
        """Infer model architecture family from class name and modules."""
        if callable(model) and not hasattr(model, "predict_proba") and not hasattr(model, "predict"):
            return ModelFamily.CUSTOM

        cls_name = model.__class__.__name__.lower()
        if "xgb" in cls_name or "xgboost" in cls_name:
            return ModelFamily.XGBOOST
        if "forest" in cls_name:
            return ModelFamily.RANDOM_FOREST
        if "logistic" in cls_name or "linear" in cls_name:
            return ModelFamily.LOGISTIC_REGRESSION
        if "mlp" in cls_name or "neural" in cls_name or "sequential" in cls_name or "net" in cls_name:
            return ModelFamily.MLP

        return ModelFamily.CUSTOM

    @property
    def model_family(self) -> ModelFamily:
        return self._family

    @property
    def model_name(self) -> str:
        if self._custom_name:
            return self._custom_name
        if hasattr(self._raw_model, "__class__"):
            return self._raw_model.__class__.__name__
        return "UniversalModelAdapter"

    @model_name.setter
    def model_name(self, value: str) -> None:
        self._custom_name = value

    def get_underlying_model(self) -> Any:
        return self._raw_model

    def predict_proba(self, X: Sequence[Sequence[float]]) -> List[float]:
        """Generate positive class probabilities P(y=1 | x)."""
        if not X:
            return []

        model = self._raw_model

        # 1. Scikit-Learn style predict_proba
        if hasattr(model, "predict_proba") and callable(model.predict_proba):
            try:
                raw_preds = model.predict_proba(X)
                # Check shape: if 2D with 2 columns, take index 1
                if hasattr(raw_preds, "tolist"):
                    raw_preds = raw_preds.tolist()

                if isinstance(raw_preds, list) and raw_preds and isinstance(raw_preds[0], list):
                    if len(raw_preds[0]) >= 2:
                        return [self._clamp(row[1]) for row in raw_preds]
                    return [self._clamp(row[0]) for row in raw_preds]
                elif isinstance(raw_preds, list):
                    return [self._clamp(p) for p in raw_preds]
            except Exception as e:
                raise ModelError(f"Error during model.predict_proba call: {e}") from e

        # 2. XGBoost / LightGBM Booster style predict
        if hasattr(model, "predict") and callable(model.predict):
            try:
                raw_preds = model.predict(X)
                if hasattr(raw_preds, "tolist"):
                    raw_preds = raw_preds.tolist()

                if isinstance(raw_preds, list) and raw_preds:
                    if isinstance(raw_preds[0], list):
                        if len(raw_preds[0]) >= 2:
                            return [self._clamp(row[1]) for row in raw_preds]
                        return [self._clamp(row[0]) for row in raw_preds]
                    return [self._clamp(p) for p in raw_preds]
            except Exception as e:
                raise ModelError(f"Error during model.predict call: {e}") from e

        # 3. Direct callable function
        if callable(model):
            try:
                raw_preds = model(X)
                if hasattr(raw_preds, "tolist"):
                    raw_preds = raw_preds.tolist()

                if isinstance(raw_preds, list) and raw_preds:
                    if isinstance(raw_preds[0], list):
                        return [self._clamp(row[1] if len(row) >= 2 else row[0]) for row in raw_preds]
                    return [self._clamp(p) for p in raw_preds]
            except Exception as e:
                raise ModelError(f"Error calling prediction function: {e}") from e

        raise ModelError(
            f"Provided model object of type {type(model)} does not implement "
            "`predict_proba`, `predict`, or `__call__`."
        )

    @staticmethod
    def _clamp(val: Any) -> float:
        """Sanitize and clamp probability to [0.0, 1.0]."""
        try:
            p = float(val)
            if math.isnan(p):
                return 0.5
            return max(0.0, min(1.0, p))
        except (ValueError, TypeError):
            return 0.5

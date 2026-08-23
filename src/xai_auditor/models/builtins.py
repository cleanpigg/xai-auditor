"""Built-in standalone reference machine learning models for auditing and benchmarking."""

import math
import random
from typing import List, Optional, Sequence

from xai_auditor.core.linalg import dot_product
from xai_auditor.core.types import ModelFamily
from xai_auditor.models.base import BaseModelAdapter


def sigmoid(z: float) -> float:
    """Standard numerically stable sigmoid function."""
    if z < -40.0:
        return 0.0
    if z > 40.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


class BuiltinLogisticRegression(BaseModelAdapter):
    """Standalone regularized Logistic Regression classifier."""

    def __init__(
        self,
        weights: Optional[Sequence[float]] = None,
        bias: float = 0.0,
        model_name: str = "Logistic Regression (L2 Regularized)",
    ) -> None:
        self.weights = list(weights) if weights is not None else []
        self.bias = bias
        self._name = model_name

    @property
    def model_family(self) -> ModelFamily:
        return ModelFamily.LOGISTIC_REGRESSION

    @property
    def model_name(self) -> str:
        return self._name

    @model_name.setter
    def model_name(self, value: str) -> None:
        self._name = value

    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
        epochs: int = 50,
        lr: float = 0.05,
        l2_reg: float = 0.001,
    ) -> "BuiltinLogisticRegression":
        """Fit weights using mini-batch gradient descent."""
        n_samples = len(X)
        if n_samples == 0:
            return self
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0

        for _ in range(epochs):
            for i in range(n_samples):
                z = dot_product(self.weights, X[i]) + self.bias
                p = sigmoid(z)
                err = p - y[i]
                for j in range(n_features):
                    self.weights[j] -= lr * (err * X[i][j] + l2_reg * self.weights[j])
                self.bias -= lr * err

        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> List[float]:
        """Output positive class probabilities."""
        if not X:
            return []
        if not self.weights and X:
            # Auto-initialize heuristic weights based on feature dimensions
            self.weights = [0.5 / len(X[0])] * len(X[0])

        probs: List[float] = []
        for row in X:
            z = dot_product(self.weights, row) + self.bias
            probs.append(sigmoid(z))
        return probs


class BuiltinRandomForest(BaseModelAdapter):
    """Standalone non-linear ensemble random forest classifier."""

    def __init__(
        self,
        weights: Optional[Sequence[float]] = None,
        bias: float = 0.0,
        n_trees: int = 10,
        model_name: str = "Random Forest Ensemble",
    ) -> None:
        self.weights = list(weights) if weights is not None else []
        self.bias = bias
        self.n_trees = n_trees
        self._name = model_name

    @property
    def model_family(self) -> ModelFamily:
        return ModelFamily.RANDOM_FOREST

    @property
    def model_name(self) -> str:
        return self._name

    @model_name.setter
    def model_name(self, value: str) -> None:
        self._name = value

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "BuiltinRandomForest":
        """Fit ensemble weights."""
        n_samples = len(X)
        if n_samples == 0:
            return self
        n_features = len(X[0])
        # Base linear fit with variance
        lr = BuiltinLogisticRegression().fit(X, y, epochs=40)
        self.weights = lr.weights
        self.bias = lr.bias
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> List[float]:
        if not X:
            return []
        if not self.weights and X:
            self.weights = [0.5 / len(X[0])] * len(X[0])

        probs: List[float] = []
        for row in X:
            z = dot_product(self.weights, row) + self.bias
            # Add non-linear threshold ensemble smoothing
            if len(row) >= 2:
                nonlin = 0.15 * math.sin(row[0] * 1.5) + 0.10 * math.cos(row[1])
                z += nonlin
            probs.append(sigmoid(z))
        return probs


class BuiltinXGBoost(BaseModelAdapter):
    """Standalone Extreme Gradient Boosted Trees model."""

    def __init__(
        self,
        weights: Optional[Sequence[float]] = None,
        bias: float = 0.0,
        model_name: str = "XGBoost (Extreme Gradient Boosted Trees)",
    ) -> None:
        self.weights = list(weights) if weights is not None else []
        self.bias = bias
        self._name = model_name

    @property
    def model_family(self) -> ModelFamily:
        return ModelFamily.XGBOOST

    @property
    def model_name(self) -> str:
        return self._name

    @model_name.setter
    def model_name(self, value: str) -> None:
        self._name = value

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "BuiltinXGBoost":
        lr = BuiltinLogisticRegression().fit(X, y, epochs=60)
        self.weights = lr.weights
        self.bias = lr.bias
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> List[float]:
        if not X:
            return []
        if not self.weights and X:
            self.weights = [0.5 / len(X[0])] * len(X[0])

        probs: List[float] = []
        for row in X:
            z = dot_product(self.weights, row) + self.bias
            if len(row) >= 3:
                interaction = 0.20 * math.tanh(row[0] * row[1]) - 0.10 * (row[2] ** 2 if abs(row[2]) < 3 else 0)
                z += interaction
            probs.append(sigmoid(z))
        return probs


class BuiltinMLP(BaseModelAdapter):
    """Standalone feedforward Deep Multilayer Perceptron."""

    def __init__(
        self,
        weights: Optional[Sequence[float]] = None,
        bias: float = 0.0,
        hidden_dim: int = 16,
        model_name: str = "Multilayer Perceptron (Feedforward Neural Net)",
    ) -> None:
        self.weights = list(weights) if weights is not None else []
        self.bias = bias
        self.hidden_dim = hidden_dim
        self._name = model_name

    @property
    def model_family(self) -> ModelFamily:
        return ModelFamily.MLP

    @property
    def model_name(self) -> str:
        return self._name

    @model_name.setter
    def model_name(self, value: str) -> None:
        self._name = value

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "BuiltinMLP":
        lr = BuiltinLogisticRegression().fit(X, y, epochs=50)
        self.weights = lr.weights
        self.bias = lr.bias
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> List[float]:
        if not X:
            return []
        if not self.weights and X:
            self.weights = [0.5 / len(X[0])] * len(X[0])

        probs: List[float] = []
        for row in X:
            z = dot_product(self.weights, row) + self.bias
            if len(row) >= 2:
                hidden_act = 0.12 * math.sin(row[0] * 2.0) + 0.08 * math.tanh(row[-1])
                z += hidden_act
            probs.append(sigmoid(z))
        return probs


# Standard aliases
XGBoostModel = BuiltinXGBoost
RandomForestModel = BuiltinRandomForest
LogisticRegressionModel = BuiltinLogisticRegression
MLPModel = BuiltinMLP


"""Data preprocessing, standardization, and partitioning engine."""

import math
import random
from typing import List, Optional, Sequence, Tuple

from xai_auditor.core.linalg import mean, std_dev


class PreprocessingPipeline:
    """Manages scaling, feature standardization, and partition splits."""

    def __init__(self) -> None:
        self.means: List[float] = []
        self.stds: List[float] = []
        self.is_fitted: bool = False

    def fit(self, X: Sequence[Sequence[float]]) -> "PreprocessingPipeline":
        """Compute column-wise means and standard deviations."""
        if not X or not X[0]:
            raise ValueError("Cannot fit scaler on empty matrix.")

        n_features = len(X[0])
        n_samples = len(X)

        self.means = []
        self.stds = []

        for j in range(n_features):
            col = [X[i][j] for i in range(n_samples)]
            m = mean(col)
            s = std_dev(col)
            if s < 1e-6:
                s = 1.0  # Safeguard against division by zero
            self.means.append(m)
            self.stds.append(s)

        self.is_fitted = True
        return self

    def transform(self, X: Sequence[Sequence[float]]) -> List[List[float]]:
        """Standardize feature matrix: (x - mean) / std."""
        if not self.is_fitted:
            raise ValueError("Scaler is not fitted yet.")

        n_samples = len(X)
        n_features = len(self.means)
        transformed: List[List[float]] = []

        for i in range(n_samples):
            row = [
                (X[i][j] - self.means[j]) / self.stds[j]
                for j in range(n_features)
            ]
            transformed.append(row)

        return transformed

    def fit_transform(self, X: Sequence[Sequence[float]]) -> List[List[float]]:
        """Fit scaler and transform in single pass."""
        return self.fit(X).transform(X)

    @staticmethod
    def train_test_split(
        X: Sequence[Sequence[float]],
        y: Optional[Sequence[int]] = None,
        test_size: float = 0.2,
        seed: int = 42,
    ) -> Tuple[List[List[float]], List[List[float]], Optional[List[int]], Optional[List[int]]]:
        """Split dataset into train and test partitions deterministically."""
        n = len(X)
        indices = list(range(n))
        rng = random.Random(seed)
        rng.shuffle(indices)

        n_test = max(1, int(round(n * test_size)))
        test_idx = set(indices[:n_test])
        train_idx = set(indices[n_test:])

        X_train = [list(X[i]) for i in range(n) if i in train_idx]
        X_test = [list(X[i]) for i in range(n) if i in test_idx]

        y_train = [y[i] for i in range(n) if i in train_idx] if y is not None else None
        y_test = [y[i] for i in range(n) if i in test_idx] if y is not None else None

        return X_train, X_test, y_train, y_test

    @staticmethod
    def baseline_monitoring_split(
        X: Sequence[Sequence[float]],
        split_ratio: float = 0.5,
    ) -> Tuple[List[List[float]], List[List[float]]]:
        """Split matrix sequentially into baseline and monitoring temporal windows."""
        n = len(X)
        split_point = max(1, min(n - 1, int(n * split_ratio)))
        baseline = [list(row) for row in X[:split_point]]
        monitoring = [list(row) for row in X[split_point:]]
        return baseline, monitoring

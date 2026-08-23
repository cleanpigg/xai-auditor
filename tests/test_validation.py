"""Unit tests for dataset and target validation logic."""

import unittest
from xai_auditor.core.exceptions import (
    CardinalityError,
    DatasetError,
    InsufficientDataError,
    TargetError,
    ZeroVarianceError,
)
from xai_auditor.core.validation import DatasetValidator


class TestDatasetValidator(unittest.TestCase):
    """Test suite for dataset validation rules."""

    def test_valid_dataset_conversion(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]
        y = [0, 1, 0, 1, 0]
        feature_names = ["feat_a", "feat_b"]

        clean_X, clean_y, names = DatasetValidator.validate_dataset(
            X=X, y=y, feature_names=feature_names
        )

        self.assertEqual(len(clean_X), 5)
        self.assertEqual(len(clean_X[0]), 2)
        self.assertEqual(clean_y, [0, 1, 0, 1, 0])
        self.assertEqual(names, ["feat_a", "feat_b"])

    def test_insufficient_data_error(self):
        X = [[1.0, 2.0], [3.0, 4.0]]
        with self.assertRaises(InsufficientDataError):
            DatasetValidator.validate_dataset(X, min_samples=5)

    def test_zero_variance_error(self):
        X = [[5.0, 10.0], [5.0, 10.0], [5.0, 10.0], [5.0, 10.0], [5.0, 10.0]]
        with self.assertRaises(ZeroVarianceError):
            DatasetValidator.validate_dataset(X)

    def test_target_cardinality_single_class_error(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]
        y = [1, 1, 1, 1, 1]  # Only 1 unique class
        with self.assertRaises(CardinalityError):
            DatasetValidator.validate_dataset(X, y=y)

    def test_target_cardinality_multi_class_error(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]
        y = [0, 1, 2, 0, 1]  # 3 distinct classes
        with self.assertRaises(CardinalityError):
            DatasetValidator.validate_dataset(X, y=y)

    def test_target_length_mismatch(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]
        y = [0, 1, 0]  # Only 3 labels for 5 samples
        with self.assertRaises(TargetError):
            DatasetValidator.validate_dataset(X, y=y)

    def test_nan_imputation(self):
        X = [
            [1.0, 10.0],
            [2.0, float("nan")],
            [3.0, 30.0],
            [4.0, 40.0],
            [5.0, 50.0],
        ]
        clean_X, _, _ = DatasetValidator.validate_dataset(X)
        # Column 1 valid values: 10, 30, 40, 50 -> Mean is 32.5
        self.assertAlmostEqual(clean_X[1][1], 32.5, places=3)


if __name__ == "__main__":
    unittest.main()

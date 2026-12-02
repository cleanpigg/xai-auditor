"""Unit and integration tests for native SHAP and LIME ingestion adapters."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import shap
from lime.lime_tabular import LimeTabularExplainer

from xai_auditor import (
    ExplanationBatch,
    ShapeMismatchError,
    ValidationError,
    from_lime,
    from_shap,
)


class TestShapIngestion:
    """Tests for from_shap native ingestion."""

    @pytest.fixture
    def binary_model_and_data(self):
        np.random.seed(42)
        X = np.random.normal(0, 1, (25, 4))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        clf = LogisticRegression().fit(X, y)
        feature_names = ["age", "income", "credit_score", "debt"]
        return clf, X, feature_names

    @pytest.fixture
    def multiclass_model_and_data(self):
        np.random.seed(42)
        X = np.random.normal(0, 1, (30, 4))
        y = np.array([0, 1, 2] * 10)
        clf = LogisticRegression().fit(X, y)
        feature_names = ["age", "income", "credit_score", "debt"]
        return clf, X, feature_names

    def test_valid_2d_shap_explanation_ingestion(self, binary_model_and_data) -> None:
        clf, X, feature_names = binary_model_and_data
        explainer = shap.Explainer(clf.predict_proba, X, feature_names=feature_names, seed=42)
        # Use single output or slice to 2D
        exp = explainer(X[:10])
        # If explainer produces (10, 4, 2), slice to 2D to test 2D path
        values_2d = exp.values[:, :, 1] if exp.values.ndim == 3 else exp.values
        # Create a mock or wrap with custom object exposing values & feature_names
        class Mock2DShapExplanation:
            def __init__(self, vals, fnames):
                self.values = vals
                self.feature_names = fnames
                self.base_values = np.zeros(len(vals))

        mock_exp = Mock2DShapExplanation(values_2d, feature_names)
        batch = from_shap(mock_exp)

        assert isinstance(batch, ExplanationBatch)
        assert batch.shape == (10, 4)
        assert batch.feature_names == ("age", "income", "credit_score", "debt")
        assert batch.explainer_name == "shap"
        assert batch.evaluated_mask is None
        assert batch.is_sparse is False

    def test_multiclass_shap_requires_explicit_target_class(self, multiclass_model_and_data) -> None:
        clf, X, feature_names = multiclass_model_and_data
        explainer = shap.Explainer(clf.predict_proba, X, feature_names=feature_names, seed=42)
        exp = explainer(X[:5])
        assert exp.values.ndim == 3  # (5, 4, 3)

        # Ingestion WITHOUT target_class must fail with ValidationError
        with pytest.raises(ValidationError, match="Multiclass SHAP explanation detected"):
            from_shap(exp)

    def test_multiclass_shap_with_valid_target_class(self, multiclass_model_and_data) -> None:
        clf, X, feature_names = multiclass_model_and_data
        explainer = shap.Explainer(clf.predict_proba, X, feature_names=feature_names, seed=42)
        exp = explainer(X[:5])

        batch = from_shap(exp, target_class=2)
        assert isinstance(batch, ExplanationBatch)
        assert batch.shape == (5, 4)
        assert batch.target_class == 2
        # Verify values match class 2 slice exactly
        np.testing.assert_allclose(batch.values, exp.values[:, :, 2])

    def test_multiclass_shap_target_class_out_of_bounds(self, multiclass_model_and_data) -> None:
        clf, X, feature_names = multiclass_model_and_data
        explainer = shap.Explainer(clf.predict_proba, X, feature_names=feature_names, seed=42)
        exp = explainer(X[:5])

        with pytest.raises(ShapeMismatchError, match="out of bounds"):
            from_shap(exp, target_class=99)

        with pytest.raises(ShapeMismatchError, match="out of bounds"):
            from_shap(exp, target_class=-1)

    def test_invalid_none_explanation_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError, match="cannot be None"):
            from_shap(None)

    def test_malformed_dimensions_raises_shape_error(self) -> None:
        # 1D or 4D arrays
        bad_exp_1d = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ShapeMismatchError, match="must be 2D .* or 3D"):
            from_shap(bad_exp_1d)

        bad_exp_4d = np.zeros((2, 3, 4, 5))
        with pytest.raises(ShapeMismatchError, match="must be 2D .* or 3D"):
            from_shap(bad_exp_4d)


class TestLimeIngestion:
    """Tests for from_lime native ingestion."""

    @pytest.fixture
    def trained_classifier_and_explainer(self):
        np.random.seed(42)
        X = np.random.normal(0, 1, (40, 4))
        y = (X[:, 0] * 1.5 - X[:, 2] > 0).astype(int)
        clf = LogisticRegression().fit(X, y)
        feature_names = ["feat_a", "feat_b", "feat_c", "feat_d"]
        explainer = LimeTabularExplainer(
            X,
            feature_names=feature_names,
            class_names=["neg", "pos"],
            random_state=42,
        )
        return clf, X, feature_names, explainer

    def test_valid_native_lime_explanation_ingestion(self, trained_classifier_and_explainer) -> None:
        clf, X, feature_names, explainer = trained_classifier_and_explainer

        # Explain 2 instances, evaluating top 2 features per instance (sparse)
        exp0 = explainer.explain_instance(X[0], clf.predict_proba, num_features=2, labels=[1])
        exp1 = explainer.explain_instance(X[1], clf.predict_proba, num_features=2, labels=[1])

        batch = from_lime([exp0, exp1], feature_names=feature_names, target_class=1)

        assert isinstance(batch, ExplanationBatch)
        assert batch.shape == (2, 4)
        assert batch.feature_names == ("feat_a", "feat_b", "feat_c", "feat_d")
        assert batch.explainer_name == "lime"
        assert batch.target_class == 1
        assert batch.evaluated_mask is not None
        assert batch.is_sparse is True

        # Exactly 2 features should be True in evaluated_mask per instance
        assert np.sum(batch.evaluated_mask[0]) == 2
        assert np.sum(batch.evaluated_mask[1]) == 2

    def test_single_lime_explanation_ingestion(self, trained_classifier_and_explainer) -> None:
        clf, X, feature_names, explainer = trained_classifier_and_explainer
        exp = explainer.explain_instance(X[0], clf.predict_proba, num_features=3, labels=[1])

        # Pass single object instead of list
        batch = from_lime(exp, feature_names=feature_names, target_class=1)
        assert batch.shape == (1, 4)
        assert np.sum(batch.evaluated_mask[0]) == 3

    def test_unevaluated_features_not_mistaken_for_genuine_zero_attributions(
        self, trained_classifier_and_explainer
    ) -> None:
        clf, X, feature_names, explainer = trained_classifier_and_explainer
        exp = explainer.explain_instance(X[0], clf.predict_proba, num_features=2, labels=[1])

        batch = from_lime(exp, feature_names=feature_names, target_class=1)

        # For unevaluated features, evaluated_mask is False
        evaluated_indices = set(np.where(batch.evaluated_mask[0])[0])
        unevaluated_indices = set(range(4)) - evaluated_indices

        assert len(evaluated_indices) == 2
        assert len(unevaluated_indices) == 2

        for u_idx in unevaluated_indices:
            assert batch.evaluated_mask[0, u_idx] == False

    def test_lime_multiclass_requires_explicit_target_class_when_ambiguous(self) -> None:
        feature_names = ["f0", "f1", "f2"]

        # Synthetic mock mimicking LIME multiclass explanation with multiple available labels
        class MockMulticlassLimeExplanation:
            def available_labels(self):
                return [0, 1, 2]

            def as_map(self):
                return {
                    0: [(0, 0.5), (1, -0.2)],
                    1: [(1, 0.8), (2, 0.1)],
                    2: [(0, -0.4), (2, 0.3)],
                }

        mock_exp = MockMulticlassLimeExplanation()

        # Omission of target_class on multi-label explanation must fail
        with pytest.raises(ValidationError, match="Multiclass LIME explanation"):
            from_lime([mock_exp], feature_names=feature_names)

        # Explicit target_class succeeds
        batch = from_lime([mock_exp], feature_names=feature_names, target_class=1)
        assert batch.shape == (1, 3)
        assert batch.target_class == 1
        assert batch.values[0, 1] == 0.8
        assert batch.values[0, 2] == 0.1
        assert batch.evaluated_mask[0, 0] == False

    def test_lime_missing_feature_names_raises_validation_error(self) -> None:
        class DummyExp:
            def available_labels(self):
                return [1]

        with pytest.raises(ValidationError, match="feature_names is required"):
            from_lime([DummyExp()], feature_names=[])

    def test_source_mutation_does_not_affect_created_batch(self, trained_classifier_and_explainer) -> None:
        clf, X, feature_names, explainer = trained_classifier_and_explainer
        exp = explainer.explain_instance(X[0], clf.predict_proba, num_features=2, labels=[1])

        batch = from_lime(exp, feature_names=feature_names, target_class=1)
        original_val = float(batch.values[0, np.where(batch.evaluated_mask[0])[0][0]])

        # Mutate the lime internal representation after batch creation
        exp.as_map()[1] = [(0, 9999.0)]

        # Verify batch was not mutated
        current_val = float(batch.values[0, np.where(batch.evaluated_mask[0])[0][0]])
        assert current_val == original_val

    def test_lime_inconsistent_single_labels_without_target_class_raises_validation_error(self) -> None:
        feature_names = ["f0", "f1", "f2"]

        class MockSingleLabelLime:
            def __init__(self, label: int, pairs: list[tuple[int, float]]) -> None:
                self._label = label
                self._pairs = pairs

            def available_labels(self):
                return [self._label]

            def as_map(self):
                return {self._label: self._pairs}

        exp_a = MockSingleLabelLime(0, [(0, 0.5), (1, -0.1)])
        exp_b = MockSingleLabelLime(0, [(1, 0.3), (2, 0.2)])
        exp_diff = MockSingleLabelLime(1, [(0, 0.7), (2, -0.4)])

        # Matching single labels with target_class=None continue to work
        batch_ok = from_lime([exp_a, exp_b], feature_names=feature_names, target_class=None)
        assert batch_ok.shape == (2, 3)
        assert batch_ok.target_class is None

        # Heterogeneous single labels with target_class=None must fail loudly
        with pytest.raises(ValidationError, match="Inconsistent target labels"):
            from_lime([exp_a, exp_diff], feature_names=feature_names, target_class=None)

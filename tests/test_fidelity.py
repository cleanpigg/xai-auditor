"""
Comprehensive test suite for the Fidelity Auditor.

Covers:
1. AOPC deletion on a controlled model.
2. AOPC insertion on a controlled model.
3. Positive attribution contributors.
4. Negative attribution suppressors.
5. Mixed-sign attribution vectors.
6. Zero-attribution features.
7. A model with known monotonic behaviour.
8. A model with deliberately non-monotonic behaviour.
9. Binary classification.
10. Multiclass target selection.
11. Regression predictions.
12. Empirical background replacement.
13. Numerical and categorical feature handling.
14. Invalid inputs and configurations.
15. Input immutability.
16. Reproducibility.
17. Insufficient or invalid prediction outputs.
"""

from typing import Any
import numpy as np
import pandas as pd
import pytest

from xai_auditor import (
    ExplanationBatch,
    NumericalIntegrityError,
    ShapeMismatchError,
    ValidationError,
    audit_fidelity,
)


class TestFidelityAuditor:
    """Test suite validating Fidelity Auditor metrics and signed-attribution methodology."""

    def test_aopc_deletion_on_controlled_model(self) -> None:
        """
        1. AOPC deletion on a controlled model with hand-calculated drops.
        f(x) = x0 + x1 + x2
        x = [5.0, 3.0, 1.0], background is all zeros [0.0, 0.0, 0.0].
        Original prediction f(x) = 9.0.
        Attributions: [5.0, 3.0, 1.0] -> sorted order: x0, x1, x2.
        Step 1 (delete x0): f([0, 3, 1]) = 4.0. Drop = 9 - 4 = 5.0.
        Step 2 (delete x1): f([0, 0, 1]) = 1.0. Drop = 9 - 1 = 8.0.
        Step 3 (delete x2): f([0, 0, 0]) = 0.0. Drop = 9 - 0 = 9.0.
        Mean drop (AOPC Deletion) = (5 + 8 + 9) / 3 = 22 / 3 = 7.3333...
        """
        model = lambda x: np.sum(x, axis=1)
        X_eval = np.array([[5.0, 3.0, 1.0]])
        X_bg = np.array([[0.0, 0.0, 0.0]])
        attrs = np.array([[5.0, 3.0, 1.0]])
        fnames = ["x0", "x1", "x2"]

        batch = ExplanationBatch(attrs, feature_names=fnames)
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=3,
            samples_per_step=1,
            random_state=42,
        )

        assert report.dimension == "fidelity"
        assert report.is_assessed is True
        assert report.score is None
        assert report.metrics["aopc_deletion"] == pytest.approx(22.0 / 3.0)
        assert report.metrics["deletion_curve"] == pytest.approx([9.0, 4.0, 1.0, 0.0])

    def test_aopc_insertion_on_controlled_model(self) -> None:
        """
        2. AOPC insertion on a controlled model with hand-calculated recovery.
        f(x) = x0 + x1 + x2
        x = [5.0, 3.0, 1.0], background is all zeros [0.0, 0.0, 0.0].
        Baseline f([0, 0, 0]) = 0.0.
        Attributions: [5.0, 3.0, 1.0] -> sorted order: x0, x1, x2.
        Step 1 (insert x0): f([5, 0, 0]) = 5.0. Recovery = 5.0 - 0.0 = 5.0.
        Step 2 (insert x1): f([5, 3, 0]) = 8.0. Recovery = 8.0 - 0.0 = 8.0.
        Step 3 (insert x2): f([5, 3, 1]) = 9.0. Recovery = 9.0 - 0.0 = 9.0.
        Mean recovery (AOPC Insertion) = (5 + 8 + 9) / 3 = 22 / 3 = 7.3333...
        """
        model = lambda x: np.sum(x, axis=1)
        X_eval = np.array([[5.0, 3.0, 1.0]])
        X_bg = np.array([[0.0, 0.0, 0.0]])
        attrs = np.array([[5.0, 3.0, 1.0]])
        fnames = ["x0", "x1", "x2"]

        batch = ExplanationBatch(attrs, feature_names=fnames)
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=3,
            samples_per_step=1,
            random_state=42,
        )

        assert report.metrics["aopc_insertion"] == pytest.approx(22.0 / 3.0)
        assert report.metrics["insertion_curve"] == pytest.approx([0.0, 5.0, 8.0, 9.0])

    def test_positive_attribution_contributors(self) -> None:
        """
        3. Positive attribution contributors: removing positive features must not increase prediction.
        Model: f(x) = 2*x0 + 3*x1
        Instance x = [4.0, 4.0], Background = [0.0, 0.0].
        Attributions: [8.0, 12.0] (both positive).
        """
        model = lambda x: 2.0 * x[:, 0] + 3.0 * x[:, 1]
        X_eval = np.array([[4.0, 4.0]])
        X_bg = np.array([[0.0, 0.0]])
        attrs = np.array([[8.0, 12.0]])

        batch = ExplanationBatch(attrs, feature_names=["x0", "x1"])
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=2,
            samples_per_step=1,
        )

        assert report.metrics["soft_monotonicity_violation_rate"] == 0.0
        assert report.metrics["monotonicity_violations_count"] == 0
        assert report.metrics["total_directional_checks"] == 2

    def test_negative_attribution_suppressors(self) -> None:
        """
        4. Negative attribution suppressors: removing suppressors must relieve suppression (increase prediction).
        Model: f(x) = -2*x0 - 3*x1
        Instance x = [4.0, 4.0], Background = [0.0, 0.0].
        Attributions: [-8.0, -12.0] (both negative).
        Baseline pred: -20.0.
        Step 1 (delete x1, which has attr -12): pred goes to -8.0 (increased!).
        Step 2 (delete x0, which has attr -8): pred goes to 0.0 (increased!).
        Since both features are negative suppressors, removing them increases prediction,
        which matches expectation. Violation rate must be 0.0.
        """
        model = lambda x: -2.0 * x[:, 0] - 3.0 * x[:, 1]
        X_eval = np.array([[4.0, 4.0]])
        X_bg = np.array([[0.0, 0.0]])
        attrs = np.array([[-8.0, -12.0]])

        batch = ExplanationBatch(attrs, feature_names=["x0", "x1"])
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=2,
            samples_per_step=1,
        )

        assert report.metrics["soft_monotonicity_violation_rate"] == 0.0
        assert report.metrics["monotonicity_violations_count"] == 0
        assert report.metrics["total_directional_checks"] == 2

    def test_mixed_sign_attribution_vectors(self) -> None:
        """
        5. Mixed-sign attribution vectors: positive contributors and negative suppressors.
        Model: f(x) = 5*x0 - 4*x1 + 2*x2
        Instance x = [2.0, 2.0, 2.0], Background = [0.0, 0.0, 0.0].
        Attributions: [10.0, -8.0, 4.0].
        Ranking: x0 (|10|), x1 (|-8|), x2 (|4|).
        - Baseline: f(x) = 10 - 8 + 4 = 6.0.
        - Step 1 (remove x0, attr +10): f([0, 2, 2]) = -4.0. Positive removed, pred decreased (6 -> -4). OK!
        - Step 2 (remove x1, attr -8): f([0, 0, 2]) = 4.0. Suppressor removed, pred increased (-4 -> 4). OK!
        - Step 3 (remove x2, attr +4): f([0, 0, 0]) = 0.0. Positive removed, pred decreased (4 -> 0). OK!
        Violation rate must be 0.0!
        """
        model = lambda x: 5.0 * x[:, 0] - 4.0 * x[:, 1] + 2.0 * x[:, 2]
        X_eval = np.array([[2.0, 2.0, 2.0]])
        X_bg = np.array([[0.0, 0.0, 0.0]])
        attrs = np.array([[10.0, -8.0, 4.0]])

        batch = ExplanationBatch(attrs, feature_names=["x0", "x1", "x2"])
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=3,
            samples_per_step=1,
        )

        assert report.metrics["soft_monotonicity_violation_rate"] == 0.0
        assert report.metrics["monotonicity_violations_count"] == 0
        assert report.metrics["total_directional_checks"] == 3

    def test_zero_attribution_features(self) -> None:
        """
        6. Zero-attribution features have no directional expectation and do not trigger violations.
        Model: f(x) = 5*x0 + 0*x1
        Instance x = [2.0, 10.0], Background = [0.0, 0.0].
        Attributions: [10.0, 0.0].
        """
        model = lambda x: 5.0 * x[:, 0]
        X_eval = np.array([[2.0, 10.0]])
        X_bg = np.array([[0.0, 0.0]])
        attrs = np.array([[10.0, 0.0]])

        batch = ExplanationBatch(attrs, feature_names=["x0", "x1"])
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=2,
            samples_per_step=1,
        )

        assert report.metrics["soft_monotonicity_violation_rate"] == 0.0
        assert report.metrics["zero_attribution_steps_count"] == 1
        assert report.metrics["total_directional_checks"] == 1

    def test_model_with_known_monotonic_behaviour(self) -> None:
        """7. A strictly monotonic linear model with ground-truth signed attributions."""
        model = lambda x: 3.0 * x[:, 0] + 2.0 * x[:, 1] + 1.0 * x[:, 2]
        X_eval = np.array([[3.0, 2.0, 1.0], [4.0, 3.0, 2.0]])
        X_bg = np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.1]])
        attrs = np.array([[9.0, 4.0, 1.0], [12.0, 6.0, 2.0]])

        batch = ExplanationBatch(attrs, feature_names=["f0", "f1", "f2"])
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=3,
            samples_per_step=2,
            random_state=42,
        )

        assert report.metrics["soft_monotonicity_violation_rate"] == 0.0
        assert report.metrics["aopc_deletion"] > 0.0

    def test_model_with_deliberately_non_monotonic_behaviour(self) -> None:
        """
        8. A model with deliberately inverted or non-monotonic behaviour.
        Model: f(x) = 5*x0 (positive contributor).
        Explainer erroneously claims x0 is a negative suppressor: attr = -10.0!
        When x0 is removed, pred drops from 50 to 0.
        Since explainer claimed it was a suppressor, removing it was expected to increase pred.
        Because pred decreased, a violation MUST be recorded!
        """
        model = lambda x: 5.0 * x[:, 0]
        X_eval = np.array([[10.0]])
        X_bg = np.array([[0.0]])
        attrs = np.array([[-10.0]])

        batch = ExplanationBatch(attrs, feature_names=["x0"])
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=1,
            samples_per_step=1,
        )

        assert report.metrics["soft_monotonicity_violation_rate"] == 1.0
        assert report.metrics["monotonicity_violations_count"] == 1

    def test_binary_classification(self) -> None:
        """9. Binary classification model returning (N, 2) probabilities."""
        class BinaryModel:
            def predict_proba(self, X: np.ndarray) -> np.ndarray:
                p1 = 1.0 / (1.0 + np.exp(-X[:, 0]))
                p0 = 1.0 - p1
                return np.column_stack([p0, p1])

        model = BinaryModel()
        X_eval = np.array([[2.0, 1.0]])
        X_bg = np.array([[0.0, 0.0], [-1.0, -1.0]])
        attrs = np.array([[1.5, 0.5]])

        batch = ExplanationBatch(attrs, feature_names=["f0", "f1"], target_class=1)
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=2,
            samples_per_step=2,
            random_state=42,
        )

        assert report.metrics["target_class"] == 1
        assert report.metrics["aopc_deletion"] > 0.0

    def test_multiclass_target_selection(self) -> None:
        """
        10. Multiclass target selection:
        Explicit target selection succeeds; missing target selection raises ValidationError.
        """
        class MulticlassModel:
            def predict_proba(self, X: np.ndarray) -> np.ndarray:
                n = len(X)
                # 3 classes
                p = np.zeros((n, 3))
                p[:, 0] = 0.2
                p[:, 1] = 0.3
                p[:, 2] = 0.5
                return p

        model = MulticlassModel()
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0]])
        attrs = np.array([[0.5, 0.2]])

        # Case A: Explicit target_class = 2 works
        batch = ExplanationBatch(attrs, feature_names=["f0", "f1"])
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            target_class=2,
            k_steps=1,
            samples_per_step=1,
        )
        assert report.metrics["target_class"] == 2

        # Case B: Missing target_class raises ValidationError
        with pytest.raises(ValidationError, match="Multiclass model output detected"):
            audit_fidelity(
                batch=batch,
                model=model,
                background_data=X_bg,
                evaluation_data=X_eval,
                target_class=None,
            )

    def test_regression_predictions(self) -> None:
        """11. Regression predictions returning continuous real numbers."""
        model = lambda x: 100.0 + 10.0 * x[:, 0] - 5.0 * x[:, 1]
        X_eval = np.array([[3.0, 2.0]])
        X_bg = np.array([[0.0, 0.0]])
        attrs = np.array([[30.0, -10.0]])

        batch = ExplanationBatch(attrs, feature_names=["x0", "x1"])
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=2,
            samples_per_step=1,
        )

        assert report.metrics["target_class"] is None
        assert report.metrics["deletion_curve"][0] == pytest.approx(120.0)
        assert report.metrics["soft_monotonicity_violation_rate"] == 0.0

    def test_empirical_background_replacement(self) -> None:
        """12. Verify empirical background replacement uses provided background values, not zeros."""
        recorded_inputs: list[np.ndarray] = []

        def custom_model(X: np.ndarray) -> np.ndarray:
            recorded_inputs.append(np.copy(X))
            return np.sum(X, axis=1)

        X_eval = np.array([[10.0, 20.0]])
        # Background data has non-zero constant 99.0
        X_bg = np.array([[99.0, 99.0]])
        attrs = np.array([[10.0, 5.0]])

        batch = ExplanationBatch(attrs, feature_names=["f0", "f1"])
        audit_fidelity(
            batch=batch,
            model=custom_model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=1,
            samples_per_step=1,
            random_state=42,
        )

        # Check that 99.0 appears in the perturbed evaluation input (empirical replacement)
        has_99 = any(99.0 in inp for inp in recorded_inputs)
        assert has_99, "Perturbation did not use empirical background values (99.0)."

    def test_numerical_and_categorical_feature_handling(self) -> None:
        """13. Numerical and categorical feature handling via pandas DataFrame."""
        def model_df(df: Any) -> np.ndarray:
            # Simple model reading numeric 'age' and categorical 'category'
            preds = []
            for _, row in df.iterrows():
                score = float(row["age"]) * 2.0
                if row["category"] == "premium":
                    score += 50.0
                preds.append(score)
            return np.array(preds)

        df_eval = pd.DataFrame([{"age": 30.0, "category": "premium"}])
        df_bg = pd.DataFrame([
            {"age": 20.0, "category": "standard"},
            {"age": 25.0, "category": "standard"},
        ])
        attrs = np.array([[60.0, 50.0]])

        batch = ExplanationBatch(attrs, feature_names=["age", "category"])
        report = audit_fidelity(
            batch=batch,
            model=model_df,
            background_data=df_bg,
            evaluation_data=df_eval,
            k_steps=2,
            samples_per_step=2,
            random_state=42,
        )

        assert report.is_assessed is True
        assert report.metrics["aopc_deletion"] > 0.0

    def test_invalid_inputs_and_configurations(self) -> None:
        """14. Invalid inputs and configurations raise descriptive errors."""
        model = lambda x: np.sum(x, axis=1)
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        # Invalid k_steps
        with pytest.raises(ValidationError, match="k_steps must be a positive integer"):
            audit_fidelity(batch, model, X_bg, evaluation_data=X_eval, k_steps=0)

        # Invalid samples_per_step
        with pytest.raises(ValidationError, match="samples_per_step must be a positive integer"):
            audit_fidelity(batch, model, X_bg, evaluation_data=X_eval, samples_per_step=-1)

        # Non-callable model
        with pytest.raises(ValidationError, match="model must be a callable"):
            audit_fidelity(batch, "not_a_model", X_bg, evaluation_data=X_eval)

        # Feature count mismatch in background
        with pytest.raises(ShapeMismatchError, match="background_data feature count"):
            audit_fidelity(batch, model, np.array([[0.0, 0.0, 0.0]]), evaluation_data=X_eval)

        # Feature count mismatch in evaluation data
        with pytest.raises(ShapeMismatchError, match="evaluation_data feature count"):
            audit_fidelity(batch, model, X_bg, evaluation_data=np.array([[1.0, 2.0, 3.0]]))

        # Missing evaluation data
        with pytest.raises(ValidationError, match="Evaluation feature data"):
            audit_fidelity(batch, model, X_bg)

    def test_input_immutability(self) -> None:
        """15. Input immutability: original evaluation data, background, and batch are not mutated."""
        model = lambda x: np.sum(x, axis=1)
        X_eval = np.array([[5.0, 10.0]])
        X_eval_orig = X_eval.copy()
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0]])
        X_bg_orig = X_bg.copy()
        attrs = np.array([[5.0, 10.0]])
        batch = ExplanationBatch(attrs, feature_names=["f0", "f1"])

        audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=2,
            samples_per_step=2,
            random_state=42,
        )

        np.testing.assert_array_equal(X_eval, X_eval_orig)
        np.testing.assert_array_equal(X_bg, X_bg_orig)

    def test_reproducibility(self) -> None:
        """16. Reproducibility: identical random_state produces identical results."""
        model = lambda x: np.sum(x, axis=1)
        X_eval = np.array([[10.0, 20.0, 30.0]])
        X_bg = np.random.RandomState(0).randn(50, 3)
        attrs = np.array([[5.0, 15.0, 25.0]])
        batch = ExplanationBatch(attrs, feature_names=["f0", "f1", "f2"])

        report1 = audit_fidelity(
            batch, model, X_bg, evaluation_data=X_eval, k_steps=3, samples_per_step=10, random_state=123
        )
        report2 = audit_fidelity(
            batch, model, X_bg, evaluation_data=X_eval, k_steps=3, samples_per_step=10, random_state=123
        )

        assert report1.metrics["aopc_deletion"] == pytest.approx(report2.metrics["aopc_deletion"])
        assert report1.metrics["aopc_insertion"] == pytest.approx(report2.metrics["aopc_insertion"])
        assert report1.metrics["deletion_curve"] == pytest.approx(report2.metrics["deletion_curve"])

    def test_insufficient_or_invalid_prediction_outputs(self) -> None:
        """17. Insufficient or invalid prediction outputs raise errors."""
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        # Model returning NaN
        nan_model = lambda x: np.array([np.nan] * len(x))
        with pytest.raises(NumericalIntegrityError, match="non-finite values"):
            audit_fidelity(batch, nan_model, X_bg, evaluation_data=X_eval)

        # Model returning discrete integer classes
        int_model = lambda x: np.array([1] * len(x), dtype=int)
        with pytest.raises(ValidationError, match="continuous predictions"):
            audit_fidelity(batch, int_model, X_bg, evaluation_data=X_eval)

        # Model returning wrong row count
        mismatch_model = lambda x: np.array([1.0])
        X_bg_multi = np.array([[0.0, 0.0], [1.0, 1.0]])
        with pytest.raises(ShapeMismatchError, match="Model returned 1 predictions, expected"):
            audit_fidelity(batch, mismatch_model, X_bg_multi, evaluation_data=X_eval, samples_per_step=2)

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_non_finite_evaluated_attributions_raise_numerical_integrity_error(self, bad_val: float) -> None:
        """18. Non-finite values (NaN, +Inf, -Inf) in evaluated attribution entries raise NumericalIntegrityError."""
        model = lambda x: np.sum(x, axis=1)
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0]])

        # Dense batch (all entries evaluated)
        batch_dense = ExplanationBatch(np.array([[1.0, bad_val]]), feature_names=["f0", "f1"])
        with pytest.raises(NumericalIntegrityError, match="non-finite attribution values"):
            audit_fidelity(batch_dense, model, X_bg, evaluation_data=X_eval, k_steps=2, samples_per_step=1)

        # Masked batch where the non-finite entry IS evaluated
        mask = np.array([[True, True]])
        batch_masked = ExplanationBatch(
            np.array([[1.0, bad_val]]),
            feature_names=["f0", "f1"],
            evaluated_mask=mask,
        )
        with pytest.raises(NumericalIntegrityError, match="non-finite attribution values"):
            audit_fidelity(batch_masked, model, X_bg, evaluation_data=X_eval, k_steps=2, samples_per_step=1)

    def test_non_finite_unevaluated_attributions_are_ignored(self) -> None:
        """19. Non-finite values in entries marked evaluated_mask=False are ignored safely."""
        model = lambda x: 3.0 * x[:, 0] + 100.0 * x[:, 1]
        X_eval = np.array([[4.0, 5.0]])
        X_bg = np.array([[0.0, 0.0]])
        attrs = np.array([[12.0, np.nan]])
        mask = np.array([[True, False]])

        batch = ExplanationBatch(attrs, feature_names=["f0", "f1"], evaluated_mask=mask)
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=2,
            samples_per_step=1,
        )

        # Only f0 (1 step) was evaluated and perturbed:
        # orig = 12 + 500 = 512; after deleting f0 -> 0 + 500 = 500; drop = 12.0
        assert report.is_assessed is True
        assert report.metrics["k_steps"] == 1
        assert report.metrics["aopc_deletion"] == pytest.approx(12.0)
        assert report.metrics["zero_attribution_steps_count"] == 0

    def test_sparse_evaluated_mask_caps_steps_and_never_perturbs_unevaluated_features(self) -> None:
        """20. Sparse evaluated_mask caps per-instance steps and never perturbs unevaluated features."""
        recorded_del_and_ins: list[np.ndarray] = []

        def tracking_model(X: np.ndarray) -> np.ndarray:
            recorded_del_and_ins.append(np.copy(X))
            return 10.0 * X[:, 0] + 100.0 * X[:, 1] + 1000.0 * X[:, 2]

        X_eval = np.array([[2.0, 3.0, 4.0]])
        X_bg = np.array([[0.0, 0.0, 0.0]])
        # f1 and f2 are unevaluated (e.g., masked out with 0.0 attribution)
        attrs = np.array([[20.0, 0.0, 0.0]])
        mask = np.array([[True, False, False]])

        batch = ExplanationBatch(attrs, feature_names=["f0", "f1", "f2"], evaluated_mask=mask)
        report = audit_fidelity(
            batch=batch,
            model=tracking_model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=3,
            samples_per_step=1,
        )

        assert report.is_assessed is True
        assert report.metrics["k_steps"] == 1
        assert report.metrics["requested_k_steps"] == 3
        assert report.metrics["zero_attribution_steps_count"] == 0
        # orig = 20 + 300 + 4000 = 4320; step 1 (delete f0) = 4300 -> drop = 20.0
        assert report.metrics["aopc_deletion"] == pytest.approx(20.0)
        assert report.metrics["deletion_curve"] == pytest.approx([4320.0, 4300.0])
        # Insertion: bg = 0; step 1 (insert f0=2) = 20 -> recovery = 20.0
        assert report.metrics["aopc_insertion"] == pytest.approx(20.0)
        assert report.metrics["insertion_curve"] == pytest.approx([0.0, 20.0])

        # Verify f1 and f2 were never modified away from their starting values in deletion or insertion
        # First call is smoke test + baseline (f1=3, f2=4). Deletion calls keep f1=3, f2=4; insertion keeps f1=0, f2=0.
        for call_arr in recorded_del_and_ins:
            for row in call_arr:
                assert (row[1] == 3.0 and row[2] == 4.0) or (row[1] == 0.0 and row[2] == 0.0)

    def test_zero_evaluated_features_instances_all_and_mixed(self) -> None:
        """21. Zero-evaluated instances are handled safely without inventing metric values."""
        model = lambda x: 5.0 * x[:, 0] + 2.0 * x[:, 1]
        X_bg = np.array([[0.0, 0.0]])

        # Case A: All instances have 0 evaluated features
        X_eval_all = np.array([[4.0, 3.0], [2.0, 1.0]])
        attrs_all = np.zeros((2, 2))
        mask_all = np.zeros((2, 2), dtype=bool)
        batch_all = ExplanationBatch(attrs_all, feature_names=["f0", "f1"], evaluated_mask=mask_all)

        report_all = audit_fidelity(
            batch=batch_all,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval_all,
            k_steps=2,
            samples_per_step=1,
        )

        assert report_all.is_assessed is False
        assert report_all.metrics["aopc_deletion"] is None
        assert report_all.metrics["aopc_insertion"] is None
        assert report_all.metrics["soft_monotonicity_violation_rate"] is None
        assert report_all.metrics["deletion_curve"] == []
        assert report_all.metrics["insertion_curve"] == []
        assert report_all.metrics["k_steps"] == 0
        assert report_all.metrics["assessable_instance_count"] == 0
        assert report_all.metrics["empty_evaluation_instances_count"] == 2
        assert isinstance(str(report_all), str)
        assert isinstance(report_all.to_json(), str)

        # Case B: Mixed batch (instance 0 has 0 evaluated features; instance 1 has 1 evaluated feature)
        X_eval_mixed = np.array([[4.0, 3.0], [2.0, 1.0]])
        attrs_mixed = np.array([[0.0, 0.0], [10.0, 0.0]])
        mask_mixed = np.array([[False, False], [True, False]])
        batch_mixed = ExplanationBatch(attrs_mixed, feature_names=["f0", "f1"], evaluated_mask=mask_mixed)

        report_mixed = audit_fidelity(
            batch=batch_mixed,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval_mixed,
            k_steps=2,
            samples_per_step=1,
        )

        # Only instance 1 contributes: deleting f0 drops prediction by 5*2 = 10.0 (not diluted to 5.0)
        assert report_mixed.is_assessed is True
        assert report_mixed.metrics["assessable_instance_count"] == 1
        assert report_mixed.metrics["empty_evaluation_instances_count"] == 1
        assert report_mixed.metrics["k_steps"] == 1
        assert report_mixed.metrics["aopc_deletion"] == pytest.approx(10.0)
        assert report_mixed.metrics["aopc_insertion"] == pytest.approx(10.0)

    def test_deterministic_feature_name_tie_breaking(self) -> None:
        """22. Equal |attribution| values break ties deterministically ascending by feature name, not index."""
        # Column 0 is "zeta", column 1 is "alpha", column 2 is "beta".
        # All have |attribution| == 5.0. Expected perturbation order: alpha (col 1), beta (col 2), zeta (col 0).
        model = lambda x: 1.0 * x[:, 0] + 10.0 * x[:, 1] + 100.0 * x[:, 2]
        X_eval = np.array([[1.0, 1.0, 1.0]])
        X_bg = np.array([[0.0, 0.0, 0.0]])
        attrs = np.array([[5.0, 5.0, -5.0]])

        batch = ExplanationBatch(attrs, feature_names=["zeta", "alpha", "beta"])
        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=3,
            samples_per_step=1,
        )

        # Baseline = 1 + 10 + 100 = 111.
        # Step 1 deletes "alpha" (col 1, weight 10) -> 101.
        # Step 2 deletes "beta" (col 2, weight 100) -> 1.
        # Step 3 deletes "zeta" (col 0, weight 1) -> 0.
        assert report.metrics["deletion_curve"] == pytest.approx([111.0, 101.0, 1.0, 0.0])
        # Insertion: 0 -> insert alpha (10) -> insert beta (110) -> insert zeta (111)
        assert report.metrics["insertion_curve"] == pytest.approx([0.0, 10.0, 110.0, 111.0])

    def test_dataframe_reordered_columns_aligned_to_batch_feature_names(self) -> None:
        """23. Reordered DataFrame columns in evaluation_data and background_data align to batch.feature_names."""
        def named_df_model(df: pd.DataFrame) -> np.ndarray:
            return 10.0 * df["a"].to_numpy(dtype=float) + 1.0 * df["b"].to_numpy(dtype=float)

        X_eval_np = np.array([[4.0, 2.0]])
        X_bg_np = np.array([[0.0, 0.0], [1.0, 1.0]])
        attrs = np.array([[40.0, 2.0]])
        batch = ExplanationBatch(attrs, feature_names=["a", "b"])

        # Canonical DataFrames
        df_eval_canon = pd.DataFrame(X_eval_np, columns=["a", "b"])
        df_bg_canon = pd.DataFrame(X_bg_np, columns=["a", "b"])
        rep_canon = audit_fidelity(
            batch, named_df_model, df_bg_canon, evaluation_data=df_eval_canon, k_steps=2, samples_per_step=2, random_state=7
        )

        # Reordered DataFrames (both reversed)
        df_eval_rev = pd.DataFrame({"b": [2.0], "a": [4.0]})
        df_bg_rev = pd.DataFrame({"b": [0.0, 1.0], "a": [0.0, 1.0]})
        rep_rev = audit_fidelity(
            batch, named_df_model, df_bg_rev, evaluation_data=df_eval_rev, k_steps=2, samples_per_step=2, random_state=7
        )

        assert rep_rev.metrics["aopc_deletion"] == pytest.approx(rep_canon.metrics["aopc_deletion"])
        assert rep_rev.metrics["aopc_insertion"] == pytest.approx(rep_canon.metrics["aopc_insertion"])
        assert rep_rev.metrics["deletion_curve"] == pytest.approx(rep_canon.metrics["deletion_curve"])
        assert rep_rev.metrics["insertion_curve"] == pytest.approx(rep_canon.metrics["insertion_curve"])

    def test_dataframe_invalid_columns_raise_validation_error(self) -> None:
        """24. Missing, unexpected, or duplicate DataFrame columns raise ValidationError."""
        model = lambda df: np.sum(df.to_numpy(dtype=float), axis=1)
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["a", "b"])
        df_valid = pd.DataFrame({"a": [1.0], "b": [2.0]})

        # Missing column in evaluation_data
        with pytest.raises(ValidationError, match="missing feature column"):
            audit_fidelity(batch, model, df_valid, evaluation_data=pd.DataFrame({"a": [1.0]}))

        # Unexpected column in evaluation_data
        with pytest.raises(ValidationError, match="unexpected feature column"):
            audit_fidelity(batch, model, df_valid, evaluation_data=pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]}))

        # Duplicate columns in evaluation_data
        df_dup = pd.DataFrame([[1.0, 2.0]], columns=["a", "a"])
        with pytest.raises(ValidationError, match="duplicate feature column"):
            audit_fidelity(batch, model, df_valid, evaluation_data=df_dup)

        # Missing / unexpected / duplicate columns in background_data
        with pytest.raises(ValidationError, match="missing feature column"):
            audit_fidelity(batch, model, pd.DataFrame({"a": [0.0]}), evaluation_data=df_valid)

        with pytest.raises(ValidationError, match="unexpected feature column"):
            audit_fidelity(batch, model, pd.DataFrame({"a": [0.0], "b": [0.0], "extra": [0.0]}), evaluation_data=df_valid)

        with pytest.raises(ValidationError, match="duplicate feature column"):
            audit_fidelity(batch, model, pd.DataFrame([[0.0, 0.0]], columns=["b", "b"]), evaluation_data=df_valid)

    @pytest.mark.parametrize("bad_bool", [True, False, np.bool_(True), np.bool_(False)])
    def test_boolean_integer_parameters_rejected(self, bad_bool: Any) -> None:
        """25. Boolean values (Python bool and np.bool_) are rejected for k_steps and samples_per_step."""
        model = lambda x: np.sum(x, axis=1)
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        with pytest.raises(ValidationError, match="k_steps must be a positive integer"):
            audit_fidelity(batch, model, X_bg, evaluation_data=X_eval, k_steps=bad_bool)

        with pytest.raises(ValidationError, match="samples_per_step must be a positive integer"):
            audit_fidelity(batch, model, X_bg, evaluation_data=X_eval, samples_per_step=bad_bool)

        # np.integer still works normally
        report = audit_fidelity(
            batch, model, X_bg, evaluation_data=X_eval, k_steps=np.int64(2), samples_per_step=np.int64(1)
        )
        assert report.is_assessed is True

    def test_metadata_preserves_custom_keys_and_protects_canonical_fields(self) -> None:
        """User metadata cannot overwrite canonical fields; custom keys are retained."""
        model = lambda X: np.column_stack([1.0 - np.clip(X[:, 0] * 0.1, 0, 1), np.clip(X[:, 0] * 0.1, 0, 1)])
        X_eval = np.array([[2.0, 1.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0]])
        batch = ExplanationBatch(np.array([[2.0, 0.5]]), feature_names=["f0", "f1"], target_class=1)

        user_meta = {
            "k_steps": 999,
            "samples_per_step": 999,
            "target_class": 0,
            "random_state": 999,
            "custom_tag": "fid-check",
            "owner": "qa",
        }
        original_copy = dict(user_meta)

        report = audit_fidelity(
            batch=batch,
            model=model,
            background_data=X_bg,
            evaluation_data=X_eval,
            k_steps=2,
            samples_per_step=1,
            random_state=7,
            metadata=user_meta,
        )

        assert report.metadata["k_steps"] == 2
        assert report.metadata["samples_per_step"] == 1
        assert report.metadata["target_class"] == 1
        assert report.metadata["random_state"] == 7
        assert report.metadata["custom_tag"] == "fid-check"
        assert report.metadata["owner"] == "qa"
        assert user_meta == original_copy

    def test_explicit_target_class_validation_and_batch_compatibility(self) -> None:
        """Explicit target_class must be valid and compatible with batch.target_class."""
        model = lambda X: np.column_stack([1.0 - np.clip(X[:, 0] * 0.1, 0, 1), np.clip(X[:, 0] * 0.1, 0, 1)])
        X_eval = np.array([[2.0, 1.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0]])

        batch_c1 = ExplanationBatch(np.array([[2.0, 0.5]]), feature_names=["f0", "f1"], target_class=1)
        batch_none = ExplanationBatch(np.array([[2.0, 0.5]]), feature_names=["f0", "f1"], target_class=None)

        # Compatible explicit target_class matches batch.target_class
        rep_match = audit_fidelity(batch_c1, model, X_bg, evaluation_data=X_eval, target_class=1, samples_per_step=1)
        assert rep_match.metadata["target_class"] == 1

        # Explicit target_class with batch.target_class=None uses explicit class
        rep_explicit = audit_fidelity(batch_none, model, X_bg, evaluation_data=X_eval, target_class=0, samples_per_step=1)
        assert rep_explicit.metadata["target_class"] == 0

        # Conflicting explicit target_class vs batch.target_class raises ValidationError
        with pytest.raises(ValidationError, match="Target class mismatch"):
            audit_fidelity(batch_c1, model, X_bg, evaluation_data=X_eval, target_class=0, samples_per_step=1)

        # Invalid target_class types/values raise ValidationError
        for bad_tc in (True, False, np.bool_(True), -1, "1", 1.5):
            with pytest.raises(ValidationError, match="target_class"):
                audit_fidelity(batch_none, model, X_bg, evaluation_data=X_eval, target_class=bad_tc, samples_per_step=1)  # type: ignore[arg-type]

    def test_mixed_integer_and_float_arrays_preserve_floating_point_precision(self) -> None:
        """
        Regression: integer evaluation_data with floating-point background_data (and vice versa)
        must not truncate decimal values during deletion/insertion feature replacement, while
        pure integer inputs still preserve integer dtype.
        """
        seen_dtypes: list[np.dtype] = []

        def linear_model(X: np.ndarray) -> np.ndarray:
            arr = np.asarray(X)
            seen_dtypes.append(arr.dtype)
            return 2.0 * arr[:, 0] + 1.0 * arr[:, 1]

        # Case 1: int64 evaluation_data + float64 background_data
        # f([2, 2]) = 6.0; background = [0.75, 0.25] => f([0.75, 0.25]) = 1.75
        # Delete x0 (attr 4.0): f([0.75, 2.0]) = 3.5 (drop 2.5)
        # Delete x1 (attr 2.0): f([0.75, 0.25]) = 1.75 (drop 4.25)
        # Expected deletion AOPC = (2.5 + 4.25) / 2 = 3.375
        # Insertion: baseline = 1.75; step1 f([2.0, 0.25]) = 4.25 (rec 2.5); step2 f([2, 2]) = 6.0 (rec 4.25)
        # Expected insertion AOPC = 3.375
        X_eval_int = np.array([[2, 2]], dtype=np.int64)
        X_bg_float = np.array([[0.75, 0.25]], dtype=np.float64)
        batch_1 = ExplanationBatch(np.array([[4.0, 2.0]]), feature_names=["x0", "x1"])

        rep_1 = audit_fidelity(
            batch=batch_1,
            model=linear_model,
            background_data=X_bg_float,
            evaluation_data=X_eval_int,
            k_steps=2,
            samples_per_step=1,
            random_state=42,
        )
        assert rep_1.metrics["deletion_curve"] == pytest.approx([6.0, 3.5, 1.75])
        assert rep_1.metrics["insertion_curve"] == pytest.approx([1.75, 4.25, 6.0])
        assert rep_1.metrics["aopc_deletion"] == pytest.approx(3.375)
        assert rep_1.metrics["aopc_insertion"] == pytest.approx(3.375)

        # Case 2: float64 evaluation_data + int64 background_data
        # f([2.75, 1.25]) = 6.75; background = [0, 0] => f([0, 0]) = 0.0
        # Insertion step1 f([2.75, 0.0]) = 5.5; step2 f([2.75, 1.25]) = 6.75
        X_eval_float = np.array([[2.75, 1.25]], dtype=np.float64)
        X_bg_int = np.array([[0, 0]], dtype=np.int64)
        batch_2 = ExplanationBatch(np.array([[5.5, 1.25]]), feature_names=["x0", "x1"])

        rep_2 = audit_fidelity(
            batch=batch_2,
            model=linear_model,
            background_data=X_bg_int,
            evaluation_data=X_eval_float,
            k_steps=2,
            samples_per_step=1,
            random_state=42,
        )
        assert rep_2.metrics["deletion_curve"] == pytest.approx([6.75, 1.25, 0.0])
        assert rep_2.metrics["insertion_curve"] == pytest.approx([0.0, 5.5, 6.75])

        # Case 3: Pure integer evaluation_data + integer background_data preserves int64 dtype
        seen_dtypes.clear()
        audit_fidelity(
            batch=batch_1,
            model=linear_model,
            background_data=X_bg_int,
            evaluation_data=X_eval_int,
            k_steps=2,
            samples_per_step=1,
            random_state=42,
        )
        assert all(dt == np.dtype(np.int64) for dt in seen_dtypes)

"""
Comprehensive test suite for the Stability Auditor.

Covers:
1. A perfectly stable deterministic explainer.
2. An explainer whose output changes with input perturbations.
3. An explainer with sampling variability across repeated runs.
4. A deterministic explainer with zero sampling variance.
5. Numerical feature perturbations.
6. Categorical feature perturbations.
7. Constant and near-constant numerical features.
8. Empirical bounds and valid categorical sampling.
9. Feature-name alignment.
10. Sparse evaluated masks.
11. Target-class consistency.
12. Invalid explainer outputs.
13. Zero-distance and numerical-integrity handling.
14. Input immutability.
15. Random-state reproducibility.
16. Invalid configuration values.
17. Insufficient background data.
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
    audit_stability,
)


class TestStabilityAuditor:
    """Test suite validating Stability Auditor metrics and decoupling of sensitivity from sampling variance."""

    def test_perfectly_stable_deterministic_explainer(self) -> None:
        """
        1. A perfectly stable deterministic explainer:
        Constant attributions regardless of input or repeated runs.
        Both Local Lipschitz and Sampling Variance must be 0.0.
        """
        # Explainer always returns constant attributions [1.0, 2.0]
        constant_explainer = lambda x: np.array([[1.0, 2.0]] * len(x))
        X_eval = np.array([[10.0, 20.0]])
        X_bg = np.array([[5.0, 15.0], [15.0, 25.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=constant_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=0.02,
            n_perturbations=5,
            n_runs=5,
            random_state=42,
        )

        assert report.dimension == "stability"
        assert report.is_assessed is True
        assert report.score is None  # Scoring is unapproved/deferred
        assert report.metrics["empirical_local_lipschitz_mean"] == pytest.approx(0.0)
        assert report.metrics["empirical_local_lipschitz_max"] == pytest.approx(0.0)
        assert report.metrics["sampling_variance_mean"] == pytest.approx(0.0)
        assert report.metrics["is_deterministic_explainer"] is True

    def test_explainer_changes_with_input_perturbations(self) -> None:
        """
        2. Explainer whose output changes with input perturbations:
        g(x) = 2 * x (deterministic function of input).
        When input is perturbed, attributions change (Lipschitz > 0).
        On unchanged input, repeated runs produce identical attributions (Sampling Variance == 0).
        Verifies that input sensitivity is NOT conflated with sampling variance!
        """
        linear_explainer = lambda x: 2.0 * np.asarray(x, dtype=float)
        X_eval = np.array([[5.0, 10.0]])
        X_bg = np.array([[0.0, 0.0], [10.0, 20.0]])
        batch = ExplanationBatch(np.array([[10.0, 20.0]]), feature_names=["f0", "f1"])

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=linear_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=0.05,
            n_perturbations=10,
            n_runs=5,
            random_state=42,
        )

        # Attributions shift with inputs -> Lipschitz must be strictly positive
        assert report.metrics["empirical_local_lipschitz_mean"] > 0.0
        # But deterministic on unchanged inputs -> Sampling Variance must be strictly 0.0
        assert report.metrics["sampling_variance_mean"] == pytest.approx(0.0)
        assert report.metrics["is_deterministic_explainer"] is True

    def test_explainer_with_sampling_variability_across_runs(self) -> None:
        """
        3. Explainer with internal sampling variability (e.g. Monte Carlo stochasticity):
        Attributions vary even when the input instance is completely unchanged.
        Sampling Variance must be strictly > 0.0.
        """
        call_count = [0]

        def stochastic_explainer(x: Any) -> np.ndarray:
            call_count[0] += 1
            # Adds slight deterministic variation per call to simulate stochasticity
            noise = 0.5 * call_count[0]
            arr = np.asarray(x, dtype=float)
            return np.ones((len(arr), 2)) * noise

        X_eval = np.array([[5.0, 10.0]])
        X_bg = np.array([[0.0, 0.0], [10.0, 20.0]])
        batch = ExplanationBatch(np.array([[1.0, 1.0]]), feature_names=["f0", "f1"])

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=stochastic_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_runs=5,
            random_state=42,
        )

        assert report.metrics["sampling_variance_mean"] > 0.0
        assert report.metrics["is_deterministic_explainer"] is False

    def test_deterministic_explainer_zero_sampling_variance(self) -> None:
        """4. Purely deterministic explainer must exhibit zero sampling variance."""
        det_explainer = lambda x: np.asarray(x, dtype=float) * 0.5
        X_eval = np.array([[2.0, 4.0], [6.0, 8.0]])
        X_bg = np.array([[0.0, 0.0], [10.0, 10.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0], [3.0, 4.0]]), feature_names=["f0", "f1"])

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=det_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_runs=4,
            random_state=42,
        )

        assert report.metrics["sampling_variance_mean"] == pytest.approx(0.0)
        assert report.metrics["is_deterministic_explainer"] is True

    def test_numerical_feature_perturbations(self) -> None:
        """5. Numerical features perturbed via scaled Gaussian jitter based on standard deviations."""
        recorded_inputs: list[np.ndarray] = []

        def recording_explainer(x: Any) -> np.ndarray:
            recorded_inputs.append(np.copy(np.asarray(x)))
            return np.ones((len(x), 2))

        X_eval = np.array([[10.0, 20.0]])
        # Background std: std(col0) = 5.0, std(col1) = 10.0
        X_bg = np.array([[5.0, 10.0], [15.0, 30.0]])
        batch = ExplanationBatch(np.array([[1.0, 1.0]]), feature_names=["f0", "f1"])

        audit_stability(
            batch=batch,
            model=None,
            explainer=recording_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=0.05,
            n_perturbations=5,
            n_runs=2,
            random_state=42,
        )

        # Check that perturbed inputs are recorded and different from original
        pert_recorded = [inp[0] for inp in recorded_inputs if not np.array_equal(inp[0], X_eval[0])]
        assert len(pert_recorded) > 0

    def test_categorical_feature_perturbations(self) -> None:
        """6. Categorical feature perturbations sample empirical categories without Gaussian noise."""
        recorded_categories: set[str] = set()

        def cat_explainer(df: Any) -> np.ndarray:
            for cat in df["category"]:
                recorded_categories.add(str(cat))
            return np.ones((len(df), 2))

        df_eval = pd.DataFrame([{"num": 10.0, "category": "A"}])
        # Background only contains categories 'A', 'B', 'C'
        df_bg = pd.DataFrame([
            {"num": 10.0, "category": "A"},
            {"num": 20.0, "category": "B"},
            {"num": 30.0, "category": "C"},
        ])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["num", "category"])

        audit_stability(
            batch=batch,
            model=None,
            explainer=cat_explainer,
            background_data=df_bg,
            evaluation_data=df_eval,
            perturbation_radius=0.5,
            n_perturbations=15,
            n_runs=2,
            random_state=42,
        )

        # Perturbed categories must only be valid members of {'A', 'B', 'C'}, never floats or NaN
        assert recorded_categories.issubset({"A", "B", "C"})

    def test_constant_and_near_constant_features(self) -> None:
        """7. Constant and near-constant numerical features (std = 0) are not perturbed."""
        recorded_inputs: list[np.ndarray] = []

        def spy_explainer(x: Any) -> np.ndarray:
            recorded_inputs.append(np.copy(np.asarray(x)))
            return np.ones((len(x), 2))

        # col1 is strictly constant (0.0 everywhere)
        X_eval = np.array([[10.0, 0.0]])
        X_bg = np.array([[5.0, 0.0], [15.0, 0.0], [20.0, 0.0]])
        batch = ExplanationBatch(np.array([[1.0, 0.0]]), feature_names=["var_feat", "const_feat"])

        audit_stability(
            batch=batch,
            model=None,
            explainer=spy_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=0.05,
            n_perturbations=5,
            n_runs=2,
            random_state=42,
        )

        # Verify that const_feat remained strictly 0.0 across all perturbed evaluations
        for inp in recorded_inputs:
            assert inp[0, 1] == pytest.approx(0.0)

    def test_empirical_bounds_and_valid_categorical_sampling(self) -> None:
        """8. Numerical perturbations stay within empirical bounds [min(X_bg), max(X_bg)]."""
        recorded_inputs: list[np.ndarray] = []

        def spy_explainer(x: Any) -> np.ndarray:
            recorded_inputs.append(np.copy(np.asarray(x)))
            return np.ones((len(x), 1))

        # x is at boundary: 100.0 (max)
        X_eval = np.array([[100.0]])
        X_bg = np.array([[0.0], [50.0], [100.0]])
        batch = ExplanationBatch(np.array([[1.0]]), feature_names=["f0"])

        audit_stability(
            batch=batch,
            model=None,
            explainer=spy_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=1.0,  # large jitter to test clipping
            n_perturbations=20,
            n_runs=2,
            random_state=42,
        )

        # All perturbed values must be clipped at max 100.0 and min 0.0
        for inp in recorded_inputs:
            assert np.all(inp[:, 0] <= 100.0 + 1e-7)
            assert np.all(inp[:, 0] >= 0.0 - 1e-7)

    def test_feature_name_alignment(self) -> None:
        """9. Explainer returning ExplanationBatch with permuted feature names is aligned by name."""
        # Explainer returns features in reverse order: ['f1', 'f0']
        def permuted_explainer(x: Any) -> ExplanationBatch:
            vals = np.array([[20.0, 10.0]])  # f1=20, f0=10
            return ExplanationBatch(vals, feature_names=["f1", "f0"])

        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [5.0, 5.0]])
        # Batch expects order: ['f0', 'f1'] with values [10, 20]
        batch = ExplanationBatch(np.array([[10.0, 20.0]]), feature_names=["f0", "f1"])

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=permuted_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=3,
            n_runs=2,
        )

        # Explanations align perfectly -> Lipschitz is 0.0
        assert report.metrics["empirical_local_lipschitz_mean"] == pytest.approx(0.0)

    def test_sparse_evaluated_masks(self) -> None:
        """10. Explainer returning ExplanationBatch with sparse evaluated mask is handled without error."""
        def sparse_explainer(x: Any) -> ExplanationBatch:
            vals = np.array([[5.0, 0.0]])
            mask = np.array([[True, False]])
            return ExplanationBatch(vals, feature_names=["f0", "f1"], evaluated_mask=mask)

        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [2.0, 2.0]])
        batch = ExplanationBatch(
            np.array([[5.0, 0.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, False]]),
        )

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=sparse_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=3,
            n_runs=2,
        )

        assert report.is_assessed is True
        assert report.metrics["empirical_local_lipschitz_mean"] == pytest.approx(0.0)

    def test_target_class_consistency(self) -> None:
        """11. Multiclass 3D explainer output preserves target_class selection."""
        def multiclass_explainer(x: Any) -> np.ndarray:
            n = len(x)
            # shape (n, n_features=2, n_classes=3)
            out = np.zeros((n, 2, 3))
            out[:, :, 0] = 1.0
            out[:, :, 1] = 2.0
            out[:, :, 2] = 3.0  # target class 2 has value 3.0
            return out

        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [2.0, 2.0]])
        batch = ExplanationBatch(np.array([[3.0, 3.0]]), feature_names=["f0", "f1"], target_class=2)

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=multiclass_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            target_class=2,
            n_perturbations=2,
            n_runs=2,
        )

        assert report.metrics["target_class"] == 2
        assert report.metrics["empirical_local_lipschitz_mean"] == pytest.approx(0.0)

    def test_invalid_explainer_outputs(self) -> None:
        """12. Invalid explainer outputs (NaNs, wrong feature count, invalid dimensions) raise errors."""
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        # Explainer returning NaN
        nan_explainer = lambda x: np.array([[np.nan, 1.0]])
        with pytest.raises(NumericalIntegrityError, match="non-finite values"):
            audit_stability(batch, None, nan_explainer, X_bg, evaluation_data=X_eval)

        # Explainer returning wrong feature count (3 features instead of 2)
        wrong_count_explainer = lambda x: np.array([[1.0, 2.0, 3.0]])
        with pytest.raises(ShapeMismatchError, match="3 features, expected 2"):
            audit_stability(batch, None, wrong_count_explainer, X_bg, evaluation_data=X_eval)

    def test_zero_distance_and_numerical_integrity_handling(self) -> None:
        """13. Zero-distance perturbation does not trigger division by zero."""
        # Explainer constant
        det_explainer = lambda x: np.array([[1.0, 2.0]] * len(x))
        X_eval = np.array([[5.0, 5.0]])
        # Background has 0 standard deviation on all features -> perturbations have distance 0.0
        X_bg = np.array([[5.0, 5.0], [5.0, 5.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=det_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=5,
            n_runs=2,
        )

        assert report.metrics["zero_distance_perturbations_count"] == 5
        assert report.metrics["zero_distance_zero_shift_count"] == 5
        assert report.metrics["empirical_local_lipschitz_mean"] is None
        assert report.metrics["empirical_local_lipschitz_max"] is None

    def test_input_immutability(self) -> None:
        """14. Evaluation data and background data are not mutated in place."""
        X_eval = np.array([[10.0, 20.0]])
        X_eval_copy = X_eval.copy()
        X_bg = np.array([[5.0, 15.0], [15.0, 25.0]])
        X_bg_copy = X_bg.copy()
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])
        explainer = lambda x: np.asarray(x) * 0.1

        audit_stability(
            batch=batch,
            model=None,
            explainer=explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=5,
            n_runs=3,
            random_state=42,
        )

        np.testing.assert_array_equal(X_eval, X_eval_copy)
        np.testing.assert_array_equal(X_bg, X_bg_copy)

    def test_random_state_reproducibility(self) -> None:
        """15. Identical random_state produces identical perturbations and metrics."""
        explainer = lambda x: np.asarray(x) * 2.0
        X_eval = np.array([[10.0, 20.0]])
        X_bg = np.array([[0.0, 0.0], [20.0, 40.0]])
        batch = ExplanationBatch(np.array([[20.0, 40.0]]), feature_names=["f0", "f1"])

        report1 = audit_stability(
            batch, None, explainer, X_bg, evaluation_data=X_eval, n_perturbations=10, random_state=777
        )
        report2 = audit_stability(
            batch, None, explainer, X_bg, evaluation_data=X_eval, n_perturbations=10, random_state=777
        )

        assert report1.metrics["empirical_local_lipschitz_mean"] == pytest.approx(
            report2.metrics["empirical_local_lipschitz_mean"]
        )
        assert report1.metrics["empirical_local_lipschitz_max"] == pytest.approx(
            report2.metrics["empirical_local_lipschitz_max"]
        )

    def test_invalid_configuration_values(self) -> None:
        """16. Invalid configuration values raise ValidationError."""
        explainer = lambda x: np.ones((len(x), 2))
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        # perturbation_radius <= 0
        with pytest.raises(ValidationError, match="perturbation_radius must be a positive number"):
            audit_stability(batch, None, explainer, X_bg, evaluation_data=X_eval, perturbation_radius=0.0)

        # n_perturbations < 1
        with pytest.raises(ValidationError, match="n_perturbations must be a positive integer"):
            audit_stability(batch, None, explainer, X_bg, evaluation_data=X_eval, n_perturbations=0)

        # n_runs < 1
        with pytest.raises(ValidationError, match="n_runs must be a positive integer"):
            audit_stability(batch, None, explainer, X_bg, evaluation_data=X_eval, n_runs=0)

    def test_insufficient_background_data(self) -> None:
        """17. Insufficient or empty background data raises ValidationError."""
        explainer = lambda x: np.ones((len(x), 2))
        X_eval = np.array([[1.0, 2.0]])
        empty_bg = np.empty((0, 2))
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        with pytest.raises(ValidationError, match="background_data must contain at least 1 instance"):
            audit_stability(batch, None, explainer, empty_bg, evaluation_data=X_eval)

    def test_integer_array_perturbation_without_truncation(self) -> None:
        """18. Integer NumPy arrays and DataFrame int columns preserve float perturbations without truncation."""
        recorded_inputs: list[np.ndarray] = []

        def recording_explainer(x: Any) -> np.ndarray:
            arr = np.asarray(x)
            recorded_inputs.append(arr.copy())
            return np.asarray(arr, dtype=np.float64) * 2.0

        # >4 unique integer values so numerical (not categorical)
        X_eval = np.array([[10, 20]], dtype=np.int64)
        X_bg = np.array([[0, 0], [10, 20], [20, 40], [30, 60], [40, 80]], dtype=np.int64)
        batch = ExplanationBatch(np.array([[20.0, 40.0]]), feature_names=["f0", "f1"])

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=recording_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=0.05,
            n_perturbations=10,
            n_runs=2,
            random_state=42,
        )

        # Perturbed samples (beyond smoke test + n_runs) must retain non-integer floats
        pert_samples = recorded_inputs[1 + 2 :]
        assert len(pert_samples) == 10
        has_fractional = any(
            not float(sample[0, j]).is_integer()
            for sample in pert_samples
            for j in range(2)
        )
        assert has_fractional is True
        # Since g(x) = 2*x, sensitivity > 0 and deterministic on unchanged input
        assert report.metrics["empirical_local_lipschitz_mean"] > 0.0
        assert report.metrics["sampling_variance_mean"] == pytest.approx(0.0)

        # Also verify mixed integer categorical + integer numerical DataFrame
        df_eval = pd.DataFrame({"cat_int": pd.Series([0], dtype="int64"), "num_int": pd.Series([20], dtype="int64")})
        df_bg = pd.DataFrame({
            "cat_int": pd.Series([0, 1, 0, 1, 0], dtype="int64"),
            "num_int": pd.Series([0, 10, 20, 30, 40], dtype="int64"),
        })
        df_recorded: list[pd.DataFrame] = []

        def df_explainer(df: Any) -> np.ndarray:
            df_recorded.append(df.copy())
            return np.ones((len(df), 2))

        audit_stability(
            batch=ExplanationBatch(np.array([[1.0, 1.0]]), feature_names=["cat_int", "num_int"]),
            model=None,
            explainer=df_explainer,
            background_data=df_bg,
            evaluation_data=df_eval,
            categorical_features=["cat_int"],
            perturbation_radius=0.05,
            n_perturbations=8,
            n_runs=2,
            random_state=7,
        )
        df_perts = df_recorded[3:]
        assert any(not float(df_p["num_int"].iloc[0]).is_integer() for df_p in df_perts)
        assert all(int(df_p["cat_int"].iloc[0]) in {0, 1} for df_p in df_perts)

    def test_lime_explain_instance_execution_and_model_usage(self) -> None:
        """19. Official LIME explain_instance integrates properly and invokes the supplied model."""
        from sklearn.linear_model import LogisticRegression
        from lime.lime_tabular import LimeTabularExplainer
        from xai_auditor import from_lime

        rng = np.random.RandomState(42)
        X_train = rng.normal(0.0, 1.0, size=(60, 3))
        y_train = (X_train[:, 0] + 0.5 * X_train[:, 1] > 0.0).astype(int)
        clf = LogisticRegression(random_state=42).fit(X_train, y_train)

        feature_names = ["x0", "x1", "x2"]
        lime_exp = LimeTabularExplainer(
            training_data=X_train,
            feature_names=feature_names,
            mode="classification",
            random_state=42,
        )

        X_eval = X_train[:2]
        predict_calls = [0]

        def spy_predict_proba(arr: np.ndarray) -> np.ndarray:
            predict_calls[0] += 1
            return clf.predict_proba(arr)

        baseline_exps = [
            lime_exp.explain_instance(X_eval[i], clf.predict_proba, labels=(1,), num_features=2, num_samples=200)
            for i in range(len(X_eval))
        ]
        batch = from_lime(baseline_exps, feature_names=feature_names, target_class=1)

        report = audit_stability(
            batch=batch,
            model=spy_predict_proba,
            explainer=lime_exp,
            background_data=X_train,
            evaluation_data=X_eval,
            perturbation_radius=0.05,
            n_perturbations=2,
            n_runs=2,
            target_class=1,
            random_state=42,
        )

        assert predict_calls[0] > 0
        assert report.is_assessed is True
        assert report.metrics["target_class"] == 1
        assert report.metrics["sampling_variance_mean"] is not None
        assert report.metrics["empirical_local_lipschitz_mean"] is not None

        # Passing model=None for an explain_instance explainer must raise ValidationError
        with pytest.raises(ValidationError, match="model.*required"):
            audit_stability(
                batch=batch,
                model=None,
                explainer=lime_exp,
                background_data=X_train,
                evaluation_data=X_eval,
                target_class=1,
            )

    def test_changing_evaluated_masks_sampling_variance(self) -> None:
        """20. Sampling variance evaluates only actually evaluated features across changing masks."""
        run_outputs = [
            ExplanationBatch(
                np.array([[1.0, 10.0]]),
                feature_names=["f0", "f1"],
                evaluated_mask=np.array([[True, True]]),
            ),
            ExplanationBatch(
                np.array([[3.0, 999.0]]),
                feature_names=["f0", "f1"],
                evaluated_mask=np.array([[True, False]]),  # f1 masked out
            ),
            ExplanationBatch(
                np.array([[5.0, 888.0]]),
                feature_names=["f0", "f1"],
                evaluated_mask=np.array([[True, False]]),  # f1 masked out
            ),
        ]
        call_idx = [0]

        def changing_mask_explainer(x: Any) -> ExplanationBatch:
            idx = call_idx[0]
            call_idx[0] += 1
            if idx == 0:
                # smoke test call
                return run_outputs[0]
            if idx <= 3:
                return run_outputs[idx - 1]
            return ExplanationBatch(
                np.array([[1.0, 10.0]]),
                feature_names=["f0", "f1"],
                evaluated_mask=np.array([[True, True]]),
            )

        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        batch = ExplanationBatch(
            np.array([[1.0, 10.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, True]]),
        )

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=changing_mask_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=2,
            n_runs=3,
            random_state=42,
        )

        # f0 evaluated 3 times: [1.0, 3.0, 5.0] -> sample var (ddof=1) = 4.0
        # f1 evaluated 1 time: [10.0] -> unavailable (None), not 0.0 and not polluted by 999/888
        obs_counts = report.metrics["sampling_variance_observation_counts"][0]
        feat_vars = report.metrics["per_instance_feature_sampling_variance"][0]
        assert obs_counts == {"f0": 3, "f1": 1}
        assert feat_vars["f0"] == pytest.approx(4.0)
        assert feat_vars["f1"] is None
        assert report.metrics["sampling_variance_mean"] == pytest.approx(4.0)

        # If every feature has < 2 evaluated observations across runs, variance is unavailable (None)
        one_obs_runs = [
            ExplanationBatch(np.array([[1.0, 0.0]]), feature_names=["f0", "f1"], evaluated_mask=np.array([[True, False]])),
            ExplanationBatch(np.array([[0.0, 2.0]]), feature_names=["f0", "f1"], evaluated_mask=np.array([[False, True]])),
        ]
        idx2 = [0]

        def sparse_disjoint_runs(x: Any) -> ExplanationBatch:
            c = idx2[0]
            idx2[0] += 1
            if c == 0:
                return one_obs_runs[0]
            if c <= 2:
                return one_obs_runs[c - 1]
            return one_obs_runs[0]

        report_unavail = audit_stability(
            batch=batch,
            model=None,
            explainer=sparse_disjoint_runs,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=1,
            n_runs=2,
            random_state=42,
        )
        assert report_unavail.metrics["sampling_variance_mean"] is None
        assert report_unavail.metrics["sampling_variance_max"] is None
        assert report_unavail.metrics["is_deterministic_explainer"] is None

    def test_masked_nan_values_ignored(self) -> None:
        """21. Masked-out NaN values do not trigger NumericalIntegrityError or corrupt results."""
        def masked_nan_explainer(x: Any) -> ExplanationBatch:
            return ExplanationBatch(
                np.array([[2.0, np.nan]]),
                feature_names=["f0", "f1"],
                evaluated_mask=np.array([[True, False]]),
            )

        X_eval = np.array([[1.5, 2.5]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        batch = ExplanationBatch(
            np.array([[2.0, np.nan]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, False]]),
        )

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=masked_nan_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=4,
            n_runs=3,
            random_state=42,
        )

        assert report.metrics["sampling_variance_mean"] == pytest.approx(0.0)
        assert report.metrics["per_instance_feature_sampling_variance"][0]["f1"] is None
        assert report.metrics["empirical_local_lipschitz_mean"] == pytest.approx(0.0)

    def test_insufficient_common_evaluated_features(self) -> None:
        """22. Disjoint sparse masks report unassessable comparisons; partial overlap uses only common features."""
        # Case A: completely disjoint masks -> unassessable
        def disjoint_explainer(x: Any) -> ExplanationBatch:
            return ExplanationBatch(
                np.array([[0.0, 100.0]]),
                feature_names=["f0", "f1"],
                evaluated_mask=np.array([[False, True]]),
            )

        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        batch_a = ExplanationBatch(
            np.array([[5.0, 0.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, False]]),
        )

        report_disjoint = audit_stability(
            batch=batch_a,
            model=None,
            explainer=disjoint_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=4,
            n_runs=2,
            random_state=42,
        )

        assert report_disjoint.metrics["unassessable_comparisons_count"] == 4
        assert report_disjoint.metrics["empirical_local_lipschitz_mean"] is None
        assert report_disjoint.metrics["empirical_local_lipschitz_max"] is None
        assert report_disjoint.metrics["per_instance_lipschitz"] == [None]

        # Case B: partial overlap -> only commonly evaluated f0 contributes to d_a (0.0 diff on f0)
        def partial_overlap_explainer(x: Any) -> ExplanationBatch:
            return ExplanationBatch(
                np.array([[5.0, 999.0, 888.0]]),
                feature_names=["f0", "f1", "f2"],
                evaluated_mask=np.array([[True, False, True]]),
            )

        X_eval3 = np.array([[1.0, 2.0, 3.0]])
        X_bg3 = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [4.0, 4.0, 4.0]])
        batch_b = ExplanationBatch(
            np.array([[5.0, 10.0, 777.0]]),
            feature_names=["f0", "f1", "f2"],
            evaluated_mask=np.array([[True, True, False]]),
        )

        report_partial = audit_stability(
            batch=batch_b,
            model=None,
            explainer=partial_overlap_explainer,
            background_data=X_bg3,
            evaluation_data=X_eval3,
            n_perturbations=3,
            n_runs=2,
            random_state=42,
        )

        # Common feature is only f0 (both 5.0) -> d_a == 0.0 regardless of f1/f2
        assert report_partial.metrics["unassessable_comparisons_count"] == 0
        assert report_partial.metrics["empirical_local_lipschitz_mean"] == pytest.approx(0.0)

    def test_invalid_categorical_feature_specifications(self) -> None:
        """23. Invalid categorical feature names, out-of-range indices, and booleans raise ValidationError."""
        explainer = lambda x: np.ones((len(x), 2))
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        with pytest.raises(ValidationError, match="not found in feature_names"):
            audit_stability(batch, None, explainer, X_bg, evaluation_data=X_eval, categorical_features=["missing"])

        with pytest.raises(ValidationError, match="out of bounds"):
            audit_stability(batch, None, explainer, X_bg, evaluation_data=X_eval, categorical_features=[5])

        with pytest.raises(ValidationError, match="out of bounds"):
            audit_stability(batch, None, explainer, X_bg, evaluation_data=X_eval, categorical_features=[-1])

        with pytest.raises(ValidationError, match="bool"):
            audit_stability(batch, None, explainer, X_bg, evaluation_data=X_eval, categorical_features=[True])

    def test_single_run_unavailable_sampling_variance(self) -> None:
        """24. n_runs=1 reports sampling variance and determinism as unavailable (None)."""
        explainer = lambda x: np.ones((len(x), 2))
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=3,
            n_runs=1,
            random_state=42,
        )

        assert report.metrics["sampling_variance_mean"] is None
        assert report.metrics["sampling_variance_max"] is None
        assert report.metrics["is_deterministic_explainer"] is None
        assert report.metrics["per_instance_sampling_variance"] == [None]
        assert any("Unavailable" in f.title for f in report.findings)

    def test_zero_distance_zero_shift_and_nonzero_shift(self) -> None:
        """25. Zero input distance handles zero shift as undefined (None) and nonzero shift as non-finite (inf)."""
        X_eval = np.array([[5.0, 5.0]])
        X_bg = np.array([[5.0, 5.0], [5.0, 5.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        # Subcase A: d_x == 0 and d_a == 0 -> undefined (None), never invented as 0.0
        const_exp = lambda x: np.array([[1.0, 2.0]] * len(x))
        rep_zero = audit_stability(
            batch=batch,
            model=None,
            explainer=const_exp,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=3,
            n_runs=2,
        )
        assert rep_zero.metrics["zero_distance_zero_shift_count"] == 3
        assert rep_zero.metrics["zero_distance_nonzero_shift_count"] == 0
        assert rep_zero.metrics["empirical_local_lipschitz_mean"] is None
        assert rep_zero.metrics["per_instance_lipschitz"] == [None]

        # Subcase B: d_x == 0 and d_a > 0 -> non-finite (inf), never silently skipped or 0.0
        counter = [0]

        def drifting_exp(x: Any) -> np.ndarray:
            counter[0] += 1
            return np.array([[1.0 + counter[0], 2.0]] * len(x))

        rep_inf = audit_stability(
            batch=batch,
            model=None,
            explainer=drifting_exp,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_perturbations=3,
            n_runs=2,
        )
        assert rep_inf.metrics["zero_distance_nonzero_shift_count"] == 3
        assert np.isinf(rep_inf.metrics["empirical_local_lipschitz_mean"])
        assert np.isinf(rep_inf.metrics["empirical_local_lipschitz_max"])
        assert np.isinf(rep_inf.metrics["per_instance_lipschitz"][0])
        assert any("Non-Finite" in f.title for f in rep_inf.findings)

    def test_invalid_evaluated_attribution_values(self) -> None:
        """26. Genuine non-finite values in evaluated entries raise NumericalIntegrityError."""
        explainer = lambda x: np.ones((len(x), 2))
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])

        # Non-finite value in baseline batch evaluated entry
        bad_batch = ExplanationBatch(
            np.array([[np.nan, 2.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, True]]),
        )
        with pytest.raises(NumericalIntegrityError, match="Baseline ExplanationBatch"):
            audit_stability(bad_batch, None, explainer, X_bg, evaluation_data=X_eval)

        # Inf value returned by explainer in evaluated entry
        good_batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])
        inf_explainer = lambda x: ExplanationBatch(
            np.array([[1.0, np.inf]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, True]]),
        )
        with pytest.raises(NumericalIntegrityError, match="non-finite values"):
            audit_stability(good_batch, None, inf_explainer, X_bg, evaluation_data=X_eval)

    def test_ingestion_and_validation_error_propagation(self) -> None:
        """27. Genuine ingestion/validation errors and unsupported explainers are propagated explicitly."""
        import shap

        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        # 3D shap.Explanation missing target_class must propagate ValidationError from from_shap
        def missing_class_shap_explainer(x: Any) -> shap.Explanation:
            return shap.Explanation(values=np.ones((len(x), 2, 3)), feature_names=["f0", "f1"])

        with pytest.raises(ValidationError, match="target_class"):
            audit_stability(batch, None, missing_class_shap_explainer, X_bg, evaluation_data=X_eval)

        # Out-of-bounds target_class in 3D shap.Explanation must propagate ShapeMismatchError
        with pytest.raises(ShapeMismatchError, match="out of bounds"):
            audit_stability(batch, None, missing_class_shap_explainer, X_bg, evaluation_data=X_eval, target_class=9)

        # Unsupported explainer interface must be rejected explicitly
        class UnsupportedExplainer:
            explain_instance = "not_callable"

        with pytest.raises(ValidationError, match="explainer must be callable"):
            audit_stability(batch, None, UnsupportedExplainer(), X_bg, evaluation_data=X_eval)

    def test_dataframe_reordered_evaluation_and_background_columns_aligned(self) -> None:
        """28. Reordered evaluation and background DataFrame columns align cleanly to batch.feature_names."""
        def named_explainer(df: pd.DataFrame) -> np.ndarray:
            a_vals = df["a"].to_numpy(dtype=np.float64)
            b_vals = df["b"].to_numpy(dtype=np.float64)
            return np.column_stack([10.0 * a_vals, 1.0 * b_vals])

        df_eval_canon = pd.DataFrame({"a": [5.0], "b": [2.0]})
        df_bg_canon = pd.DataFrame({"a": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0], "b": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
        batch = ExplanationBatch(np.array([[50.0, 2.0]]), feature_names=["a", "b"])

        rep_canon = audit_stability(
            batch=batch,
            model=None,
            explainer=named_explainer,
            background_data=df_bg_canon,
            evaluation_data=df_eval_canon,
            perturbation_radius=0.05,
            n_perturbations=6,
            n_runs=3,
            random_state=42,
        )

        # Subcase A: Reordered evaluation_data columns only
        df_eval_rev = pd.DataFrame({"b": [2.0], "a": [5.0]})
        rep_eval_rev = audit_stability(
            batch=batch,
            model=None,
            explainer=named_explainer,
            background_data=df_bg_canon,
            evaluation_data=df_eval_rev,
            perturbation_radius=0.05,
            n_perturbations=6,
            n_runs=3,
            random_state=42,
        )
        assert rep_eval_rev.metrics["empirical_local_lipschitz_mean"] == pytest.approx(
            rep_canon.metrics["empirical_local_lipschitz_mean"]
        )
        assert rep_eval_rev.metrics["sampling_variance_mean"] == pytest.approx(
            rep_canon.metrics["sampling_variance_mean"]
        )

        # Subcase B: Reordered background_data columns only
        df_bg_rev = pd.DataFrame({"b": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "a": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]})
        rep_bg_rev = audit_stability(
            batch=batch,
            model=None,
            explainer=named_explainer,
            background_data=df_bg_rev,
            evaluation_data=df_eval_canon,
            perturbation_radius=0.05,
            n_perturbations=6,
            n_runs=3,
            random_state=42,
        )
        assert rep_bg_rev.metrics["empirical_local_lipschitz_mean"] == pytest.approx(
            rep_canon.metrics["empirical_local_lipschitz_mean"]
        )
        assert rep_bg_rev.metrics["sampling_variance_mean"] == pytest.approx(
            rep_canon.metrics["sampling_variance_mean"]
        )

    def test_dataframe_missing_unexpected_duplicate_columns_raise_validation_error(self) -> None:
        """29. Missing, unexpected, or duplicate DataFrame columns raise ValidationError; NumPy keeps ShapeMismatchError."""
        explainer = lambda df: np.ones((len(df), 2))
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["a", "b"])
        df_valid = pd.DataFrame({"a": [1.0], "b": [2.0]})

        # Missing / unexpected / duplicate in evaluation_data
        with pytest.raises(ValidationError, match="missing feature column"):
            audit_stability(batch, None, explainer, df_valid, evaluation_data=pd.DataFrame({"a": [1.0]}))

        with pytest.raises(ValidationError, match="unexpected feature column"):
            audit_stability(
                batch, None, explainer, df_valid, evaluation_data=pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]})
            )

        df_dup_eval = pd.DataFrame([[1.0, 2.0]], columns=["a", "a"])
        with pytest.raises(ValidationError, match="duplicate feature column"):
            audit_stability(batch, None, explainer, df_valid, evaluation_data=df_dup_eval)

        # Missing / unexpected / duplicate in background_data
        with pytest.raises(ValidationError, match="missing feature column"):
            audit_stability(batch, None, explainer, pd.DataFrame({"a": [0.0]}), evaluation_data=df_valid)

        with pytest.raises(ValidationError, match="unexpected feature column"):
            audit_stability(
                batch, None, explainer, pd.DataFrame({"a": [0.0], "b": [0.0], "extra": [0.0]}), evaluation_data=df_valid
            )

        df_dup_bg = pd.DataFrame([[0.0, 0.0]], columns=["b", "b"])
        with pytest.raises(ValidationError, match="duplicate feature column"):
            audit_stability(batch, None, explainer, df_dup_bg, evaluation_data=df_valid)

        # NumPy feature count mismatch still raises ShapeMismatchError
        with pytest.raises(ShapeMismatchError, match="evaluation_data feature count"):
            audit_stability(batch, None, explainer, np.array([[0.0, 0.0]]), evaluation_data=np.array([[1.0, 2.0, 3.0]]))
        with pytest.raises(ShapeMismatchError, match="background_data feature count"):
            audit_stability(batch, None, explainer, np.array([[0.0, 0.0, 0.0]]), evaluation_data=np.array([[1.0, 2.0]]))

    @pytest.mark.parametrize(
        "bad_radius",
        [np.nan, float("nan"), np.inf, -np.inf, float("inf"), float("-inf"), 0, 0.0, -0.05, -1, True, False, np.bool_(True), np.bool_(False)],
    )
    def test_invalid_perturbation_radius_values_rejected(self, bad_radius: Any) -> None:
        """30. Non-finite (NaN, +/-Inf), zero, negative, and boolean perturbation_radius raise ValidationError."""
        explainer = lambda x: np.ones((len(x), 2))
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 1.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        with pytest.raises(ValidationError, match="perturbation_radius must be a positive number"):
            audit_stability(
                batch,
                None,
                explainer,
                X_bg,
                evaluation_data=X_eval,
                perturbation_radius=bad_radius,
            )

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_numerical_background_non_finite_values_raise_numerical_integrity_error(self, bad_val: float) -> None:
        """31. Numerical background columns containing NaN, +Inf, or -Inf raise NumericalIntegrityError."""
        explainer = lambda x: np.ones((len(x), 2))
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["num0", "num1"])
        X_eval = np.array([[1.0, 2.0]])

        # NumPy array background with non-finite entry
        X_bg_bad = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, bad_val], [3.0, 4.0], [4.0, 5.0]])
        with pytest.raises(NumericalIntegrityError, match="Numerical background column"):
            audit_stability(batch, None, explainer, X_bg_bad, evaluation_data=X_eval)

        # DataFrame background with non-finite entry (even when non-null values look discrete)
        df_eval = pd.DataFrame({"num0": [1.0], "num1": [1.0]})
        df_bg_bad = pd.DataFrame({"num0": [0.0, 1.0, 0.0, 1.0, bad_val], "num1": [1.0, 2.0, 3.0, 4.0, 5.0]})
        with pytest.raises(NumericalIntegrityError, match="Numerical background column"):
            audit_stability(batch, None, explainer, df_bg_bad, evaluation_data=df_eval)

    def test_valid_categorical_background_and_numpy_workflow_preserved(self) -> None:
        """32. Valid categorical background columns and NumPy array workflows remain supported."""
        def mixed_df_explainer(df: pd.DataFrame) -> np.ndarray:
            num_term = 2.0 * df["num"].to_numpy(dtype=np.float64)
            cat_term = np.where(df["cat"] == "vip", 10.0, 1.0)
            return np.column_stack([num_term, cat_term])

        df_eval = pd.DataFrame({"cat": ["vip"], "num": [3.0]})
        df_bg = pd.DataFrame(
            {
                "cat": pd.Categorical(["std", "vip", "basic", "std", "vip"]),
                "num": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )
        batch_df = ExplanationBatch(np.array([[6.0, 10.0]]), feature_names=["num", "cat"])

        report_df = audit_stability(
            batch=batch_df,
            model=None,
            explainer=mixed_df_explainer,
            background_data=df_bg,
            evaluation_data=df_eval,
            perturbation_radius=0.1,
            n_perturbations=6,
            n_runs=2,
            random_state=123,
        )
        assert report_df.is_assessed is True
        assert report_df.metrics["sampling_variance_mean"] == pytest.approx(0.0)
        assert report_df.metrics["empirical_local_lipschitz_mean"] is not None

        # Existing valid NumPy array workflow with np.float64 radius
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]])
        batch_np = ExplanationBatch(np.array([[2.0, 4.0]]), feature_names=["f0", "f1"])
        rep_np = audit_stability(
            batch=batch_np,
            model=None,
            explainer=lambda x: np.asarray(x, dtype=np.float64) * 2.0,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=np.float64(0.05),
            n_perturbations=5,
            n_runs=2,
            random_state=42,
        )
        assert rep_np.is_assessed is True
        assert rep_np.metrics["empirical_local_lipschitz_mean"] > 0.0
        assert rep_np.metrics["sampling_variance_mean"] == pytest.approx(0.0)

    def test_unassessed_when_lipschitz_and_sampling_variance_both_none(self) -> None:
        """When both empirical_local_lipschitz_mean and sampling_variance_mean are None, is_assessed=False."""
        X_eval = np.array([[5.0, 5.0]])
        X_bg_const = np.array([[5.0, 5.0], [5.0, 5.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])
        const_exp = lambda x: np.array([[1.0, 2.0]] * len(x))

        # Case A: n_runs=1 and zero-distance zero-shift -> both primary metrics None
        rep_zero_dx = audit_stability(
            batch=batch,
            model=None,
            explainer=const_exp,
            background_data=X_bg_const,
            evaluation_data=X_eval,
            n_perturbations=3,
            n_runs=1,
            random_state=42,
        )
        assert rep_zero_dx.is_assessed is False
        assert rep_zero_dx.metrics["empirical_local_lipschitz_mean"] is None
        assert rep_zero_dx.metrics["sampling_variance_mean"] is None
        assert any("Lipschitz Sensitivity Unavailable" in f.title for f in rep_zero_dx.findings)
        assert any("Sampling Variance Unavailable" in f.title for f in rep_zero_dx.findings)

        # Case B: n_runs=1 and disjoint sparse masks -> both primary metrics None
        X_eval_var = np.array([[1.0, 2.0]])
        X_bg_var = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        sparse_batch = ExplanationBatch(
            np.array([[5.0, 0.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, False]]),
        )
        disjoint_exp = lambda x: ExplanationBatch(
            np.array([[0.0, 9.0]] * len(x)),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[False, True]] * len(x)),
        )
        rep_disjoint = audit_stability(
            batch=sparse_batch,
            model=None,
            explainer=disjoint_exp,
            background_data=X_bg_var,
            evaluation_data=X_eval_var,
            n_perturbations=3,
            n_runs=1,
            random_state=42,
        )
        assert rep_disjoint.is_assessed is False
        assert rep_disjoint.metrics["empirical_local_lipschitz_mean"] is None
        assert rep_disjoint.metrics["sampling_variance_mean"] is None

    def test_single_available_or_zero_valued_metric_retains_is_assessed_true(self) -> None:
        """If either Lipschitz or sampling variance is available (even 0.0), is_assessed=True."""
        X_eval = np.array([[5.0, 5.0]])
        X_bg_const = np.array([[5.0, 5.0], [5.0, 5.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])
        const_exp = lambda x: np.array([[1.0, 2.0]] * len(x))

        # Case A: Lipschitz is None, sampling_variance_mean == 0.0 -> assessed
        rep_var_only = audit_stability(
            batch=batch,
            model=None,
            explainer=const_exp,
            background_data=X_bg_const,
            evaluation_data=X_eval,
            n_perturbations=3,
            n_runs=2,
            random_state=42,
        )
        assert rep_var_only.metrics["empirical_local_lipschitz_mean"] is None
        assert rep_var_only.metrics["sampling_variance_mean"] == 0.0
        assert rep_var_only.is_assessed is True

        # Case B: sampling_variance_mean is None (n_runs=1), Lipschitz == 0.0 -> assessed
        X_bg_var = np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0], [6.0, 6.0]])
        rep_lip_zero = audit_stability(
            batch=batch,
            model=None,
            explainer=const_exp,
            background_data=X_bg_var,
            evaluation_data=X_eval,
            n_perturbations=3,
            n_runs=1,
            random_state=42,
        )
        assert rep_lip_zero.metrics["sampling_variance_mean"] is None
        assert rep_lip_zero.metrics["empirical_local_lipschitz_mean"] == 0.0
        assert rep_lip_zero.is_assessed is True

    def test_metadata_preserves_custom_keys_and_protects_canonical_fields(self) -> None:
        """User metadata cannot overwrite canonical fields; custom keys are retained."""
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"], target_class=2)
        explainer = lambda X: ExplanationBatch(
            np.tile([1.0, 2.0], (len(X), 1)), feature_names=["f0", "f1"], target_class=2
        )

        user_meta = {
            "perturbation_radius": 99.0,
            "n_perturbations": 999,
            "n_runs": 999,
            "target_class": 0,
            "random_state": 999,
            "custom_tag": "stab-check",
            "owner": "qa",
        }
        original_copy = dict(user_meta)

        report = audit_stability(
            batch=batch,
            model=None,
            explainer=explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=0.05,
            n_perturbations=2,
            n_runs=2,
            random_state=7,
            target_class=2,
            metadata=user_meta,
        )

        assert report.metadata["perturbation_radius"] == pytest.approx(0.05)
        assert report.metadata["n_perturbations"] == 2
        assert report.metadata["n_runs"] == 2
        assert report.metadata["target_class"] == 2
        assert report.metadata["random_state"] == 7
        assert report.metadata["custom_tag"] == "stab-check"
        assert report.metadata["owner"] == "qa"
        assert user_meta == original_copy

    def test_explicit_target_class_validation_and_batch_compatibility(self) -> None:
        """Explicit target_class must be valid and compatible with batch.target_class."""
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]])
        explainer = lambda X: np.tile([1.0, 2.0], (len(X), 1))

        batch_c1 = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"], target_class=1)
        batch_none = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"], target_class=None)

        rep_match = audit_stability(
            batch_c1, None, explainer, X_bg, evaluation_data=X_eval, n_perturbations=2, n_runs=1, target_class=1
        )
        assert rep_match.metadata["target_class"] == 1

        rep_explicit = audit_stability(
            batch_none, None, explainer, X_bg, evaluation_data=X_eval, n_perturbations=2, n_runs=1, target_class=2
        )
        assert rep_explicit.metadata["target_class"] == 2

        with pytest.raises(ValidationError, match="Target class mismatch"):
            audit_stability(
                batch_c1, None, explainer, X_bg, evaluation_data=X_eval, n_perturbations=2, n_runs=1, target_class=0
            )

        for bad_tc in (True, False, np.bool_(True), -1, "1", 1.5):
            with pytest.raises(ValidationError, match="target_class"):
                audit_stability(
                    batch_none,
                    None,
                    explainer,
                    X_bg,
                    evaluation_data=X_eval,
                    n_perturbations=2,
                    n_runs=1,
                    target_class=bad_tc,  # type: ignore[arg-type]
                )

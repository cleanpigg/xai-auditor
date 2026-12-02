"""
Comprehensive test suite for the Manipulation Auditor.

Covers:
1. Normal classification case with accepted prediction-invariant perturbations.
2. Regression case with 0.05 * std(y) tolerance (plus std(y) == 0 explicit handling).
3. Perturbations that violate prediction invariance are rejected.
4. No accepted perturbations -> mean_ras, mean_rbo, and score are all None.
5. Partially eligible instances (some with accepted perturbations, some without).
6. Numerical and categorical feature handling (including empirical bounds & valid categories).
7. Feature-name alignment when explainer returns permuted feature names.
8. Evaluated feature masks (sparse LIME-style masks).
9. Nonfinite attribution values (masked-out NaNs ignored; evaluated NaN/Inf rejected).
10. Zero and near-zero attribution values in RAS (explicit exclusion without silent eps).
11. RBO ranking comparisons matching Consistency RBO conventions.
12. Exact scoring formula verification: 100 - min(80, mean_ras * 50 + (1 - mean_rbo) * 40).
13. Maximum of 50 candidate attempts per instance.
14. Maximum of 3 accepted perturbations per instance.
15. Invalid inputs and model/explainer errors.
"""

from typing import Any
import numpy as np
import pandas as pd
import pytest

from xai_auditor import (
    AuditReport,
    ExplanationBatch,
    NumericalIntegrityError,
    ShapeMismatchError,
    ValidationError,
    audit_manipulation,
    from_lime,
    from_shap,
)


class TestManipulationAuditor:
    """Comprehensive behavioral and numerical tests for audit_manipulation."""

    def test_classification_with_real_model_and_lime(self) -> None:
        """1. Normal classification case using a trained sklearn classifier and real LIME explainer."""
        from lime.lime_tabular import LimeTabularExplainer
        from sklearn.linear_model import LogisticRegression

        rng = np.random.RandomState(42)
        X_train = rng.normal(0.0, 1.0, size=(80, 3))
        # Feature 2 is noise so small perturbations often preserve predictions
        y_train = (2.0 * X_train[:, 0] + 0.3 * X_train[:, 1] > 0.0).astype(int)
        clf = LogisticRegression(random_state=42).fit(X_train, y_train)

        feature_names = ["signal_a", "signal_b", "noise_c"]
        lime_exp = LimeTabularExplainer(
            training_data=X_train,
            feature_names=feature_names,
            mode="classification",
            random_state=42,
        )

        X_eval = X_train[:3]
        baseline_exps = [
            lime_exp.explain_instance(X_eval[i], clf.predict_proba, labels=(1,), num_features=3, num_samples=300)
            for i in range(len(X_eval))
        ]
        batch = from_lime(baseline_exps, feature_names=feature_names, target_class=1)

        report = audit_manipulation(
            batch=batch,
            model=clf,
            explainer=lime_exp,
            background_data=X_train,
            evaluation_data=X_eval,
            target_class=1,
            perturbation_radius=0.02,
            random_state=42,
        )

        assert isinstance(report, AuditReport)
        assert report.dimension == "manipulation"
        assert report.is_assessed is True
        assert report.metrics["task_type"] == "classification"
        assert report.metrics["prediction_tolerance"] == pytest.approx(0.02)
        assert report.metrics["n_instances"] == 3
        assert report.metrics["accepted_perturbations"] > 0
        assert report.metrics["accepted_perturbations"] <= 3 * 3
        assert report.metrics["candidate_attempts"] <= 50 * 3
        assert report.metrics["mean_ras"] is not None
        assert report.metrics["mean_ras"] >= 0.0
        assert report.metrics["mean_rbo"] is not None
        assert 0.0 <= report.metrics["mean_rbo"] <= 1.0
        assert report.score is not None
        assert 0 <= report.score <= 100
        assert report.metrics["manipulation_score"] == report.score

    def test_regression_with_real_model_and_shap(self) -> None:
        """2. Regression case using real LinearRegression, shap.LinearExplainer, and explicit std(y)==0 check."""
        import shap
        from sklearn.linear_model import LinearRegression

        rng = np.random.RandomState(123)
        X_train = rng.normal(0.0, 2.0, size=(60, 3))
        # Large y variance (std ~ 20), small noise feature
        y_train = 10.0 * X_train[:, 0] - 2.0 * X_train[:, 1] + 0.05 * X_train[:, 2]
        reg = LinearRegression().fit(X_train, y_train)

        feature_names = ["x0", "x1", "x2"]
        shap_exp = shap.LinearExplainer(reg, X_train)
        X_eval = X_train[:2]
        shap_vals = shap_exp(X_eval)
        batch = from_shap(shap_vals, feature_names=feature_names)

        report = audit_manipulation(
            batch=batch,
            model=reg,
            explainer=shap_exp,
            background_data=X_train,
            evaluation_data=X_eval,
            y=y_train,
            perturbation_radius=0.01,
            random_state=7,
        )

        expected_std = float(np.std(y_train))
        assert report.metrics["task_type"] == "regression"
        assert report.metrics["target_std"] == pytest.approx(expected_std)
        assert report.metrics["prediction_tolerance"] == pytest.approx(0.05 * expected_std)
        assert report.metrics["zero_target_std"] is False
        assert report.metrics["accepted_perturbations"] > 0
        assert report.metrics["mean_ras"] is not None
        assert report.metrics["mean_rbo"] is not None
        assert report.score is not None

        # Explicit std(y) == 0 handling: must set tolerance to 0.0 without substituting arbitrary epsilon
        y_constant = np.full(len(y_train), 5.0)
        report_zero_std = audit_manipulation(
            batch=batch,
            model=reg,
            explainer=shap_exp,
            background_data=X_train,
            evaluation_data=X_eval,
            y=y_constant,
            perturbation_radius=0.05,
            random_state=7,
        )
        assert report_zero_std.metrics["target_std"] == 0.0
        assert report_zero_std.metrics["prediction_tolerance"] == 0.0
        assert report_zero_std.metrics["zero_target_std"] is True
        assert report_zero_std.metrics["accepted_perturbations"] == 0
        assert report_zero_std.metrics["mean_ras"] is None
        assert report_zero_std.metrics["mean_rbo"] is None
        assert report_zero_std.score is None
        assert any("Zero Target Standard Deviation" in f.title for f in report_zero_std.findings)

    def test_perturbations_violating_prediction_invariance_are_rejected(self) -> None:
        """3. Candidates whose predictions shift beyond tolerance are rejected and never invoke explainer."""
        # Model where p(y=1) jumps by 0.5 whenever x0 moves away from 0.0
        def steep_clf(X: Any) -> np.ndarray:
            arr = np.asarray(X, dtype=float)
            p1 = np.where(np.abs(arr[:, 0]) < 1e-10, 0.5, 0.9)
            return np.column_stack([1.0 - p1, p1])

        explainer_calls = [0]

        def spy_explainer(X: Any) -> np.ndarray:
            explainer_calls[0] += 1
            return np.array([[2.0, 1.0]] * len(X))

        X_eval = np.array([[0.0, 0.0]])
        X_bg = np.array([[-1.0, 0.0], [1.0, 0.0]])
        batch = ExplanationBatch(np.array([[2.0, 1.0]]), feature_names=["f0", "f1"])

        report = audit_manipulation(
            batch=batch,
            model=steep_clf,
            explainer=spy_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=0.1,
            random_state=42,
        )

        assert explainer_calls[0] == 0
        assert report.metrics["candidate_attempts"] == 50
        assert report.metrics["accepted_perturbations"] == 0
        assert report.metrics["rejected_prediction_shift_count"] == 50
        assert report.metrics["perturbation_acceptance_rate"] == pytest.approx(0.0)

    def test_no_accepted_perturbations_returns_all_none(self) -> None:
        """4. When 0 prediction-invariant perturbations exist, mean_ras, mean_rbo, and score are all None."""
        # Constant background -> candidates never perturb x -> 0 accepted perturbations
        model = lambda X: np.column_stack([np.full(len(X), 0.3), np.full(len(X), 0.7)])
        explainer = lambda X: np.array([[1.0, 2.0]] * len(X))
        X_eval = np.array([[5.0, 5.0]])
        X_bg = np.array([[5.0, 5.0], [5.0, 5.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        report = audit_manipulation(
            batch=batch,
            model=model,
            explainer=explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )

        assert report.is_assessed is False
        assert report.metrics["accepted_perturbations"] == 0
        assert report.metrics["mean_ras"] is None
        assert report.metrics["mean_rbo"] is None
        assert report.score is None
        assert report.metrics["manipulation_score"] is None
        assert any("Insufficient Prediction-Invariant Perturbations" in f.title for f in report.findings)

    def test_partially_eligible_instances(self) -> None:
        """5. Mixed eligible and ineligible instances aggregate only valid ones and report both counts."""
        # Instance 0 sits at x0=0.0 (flat region |x|<2.0 -> p=0.5, all perturbations invariant)
        # Instance 1 sits at x0=10.0 (steep step: any change in x0 changes p by 0.4 > 0.02 -> 0 accepted)
        def mixed_model(X: Any) -> np.ndarray:
            arr = np.asarray(X, dtype=float)
            p1 = np.where(arr[:, 0] < 2.0, 0.5, np.where(np.isclose(arr[:, 0], 10.0, atol=1e-12), 0.2, 0.9))
            return np.column_stack([1.0 - p1, p1])

        # For instance 0, explainer returns shifted magnitude [2.0, 2.0] vs baseline [4.0, 2.0]
        def explainer(X: Any) -> np.ndarray:
            return np.array([[2.0, 2.0]] * len(X))

        X_eval = np.array([[0.0, 0.0], [10.0, 0.0]])
        X_bg = np.array([[-5.0, -5.0], [5.0, 5.0], [15.0, 15.0]])
        batch = ExplanationBatch(np.array([[4.0, 2.0], [4.0, 2.0]]), feature_names=["f0", "f1"])

        report = audit_manipulation(
            batch=batch,
            model=mixed_model,
            explainer=explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            perturbation_radius=0.05,
            random_state=42,
        )

        assert report.metrics["n_instances"] == 2
        assert report.metrics["instances_with_accepted_perturbations"] == 1
        assert report.metrics["instances_without_accepted_perturbations"] == 1
        assert report.metrics["accepted_perturbations"] == 3
        assert report.metrics["candidate_attempts"] == 3 + 50
        # Exact RAS for instance 0: ||[2,2] - [4,2]||_2 / ||[4,2]||_2 = 2 / sqrt(20)
        expected_ras = 2.0 / np.sqrt(20.0)
        assert report.metrics["mean_ras"] == pytest.approx(expected_ras)
        assert report.metrics["per_instance_results"][0]["eligible"] is True
        assert report.metrics["per_instance_results"][1]["eligible"] is False
        assert report.metrics["per_instance_results"][1]["mean_ras"] is None
        assert report.metrics["per_instance_results"][1]["mean_rbo"] is None
        assert any("Partially Eligible" in f.title for f in report.findings)

    def test_numerical_and_categorical_feature_handling(self) -> None:
        """6. Respects DataFrame categorical values (no invalid categories) and numerical bounds without int truncation."""
        seen_cats: set[str] = set()
        seen_nums: list[float] = []

        def df_clf(df: Any) -> np.ndarray:
            for _, row in df.iterrows():
                seen_cats.add(str(row["color"]))
                seen_nums.append(float(row["score_num"]))
            # Invariant wrt color in {"red", "blue"}, sensitive only to huge score_num changes
            p1 = 0.5 + 0.0001 * np.asarray(df["score_num"], dtype=float)
            return np.column_stack([1.0 - p1, p1])

        def df_explainer(df: Any) -> np.ndarray:
            return np.tile([3.0, 1.0], (len(df), 1))

        df_eval = pd.DataFrame([{"score_num": 10, "color": "red"}])
        df_bg = pd.DataFrame([
            {"score_num": 0, "color": "red"},
            {"score_num": 10, "color": "blue"},
            {"score_num": 20, "color": "red"},
            {"score_num": 30, "color": "blue"},
            {"score_num": 40, "color": "red"},
        ])
        batch = ExplanationBatch(np.array([[3.0, 1.0]]), feature_names=["score_num", "color"])

        report = audit_manipulation(
            batch=batch,
            model=df_clf,
            explainer=df_explainer,
            background_data=df_bg,
            evaluation_data=df_eval,
            categorical_features=["color"],
            perturbation_radius=0.1,
            random_state=42,
        )

        assert report.metrics["accepted_perturbations"] == 3
        assert seen_cats.issubset({"red", "blue"})
        # Numerical perturbations must stay in [0, 40] and preserve non-integer floats
        assert all(0.0 <= v <= 40.0 for v in seen_nums)
        assert any(not float(v).is_integer() for v in seen_nums)

    def test_feature_name_alignment(self) -> None:
        """7. Permuted feature_names returned by explainer are aligned by name before computing RAS & RBO."""
        model = lambda X: np.column_stack([np.full(len(X), 0.4), np.full(len(X), 0.6)])

        # Baseline order: ["alpha", "beta", "gamma"] with values [10.0, 5.0, 1.0]
        # Explainer returns identical attributions but in reversed feature order ["gamma", "beta", "alpha"]
        def permuted_explainer(X: Any) -> ExplanationBatch:
            return ExplanationBatch(
                np.array([[1.0, 5.0, 10.0]] * len(X)),
                feature_names=["gamma", "beta", "alpha"],
            )

        X_eval = np.array([[1.0, 2.0, 3.0]])
        X_bg = np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]])
        batch = ExplanationBatch(np.array([[10.0, 5.0, 1.0]]), feature_names=["alpha", "beta", "gamma"])

        report = audit_manipulation(
            batch=batch,
            model=model,
            explainer=permuted_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )

        assert report.metrics["mean_ras"] == pytest.approx(0.0)
        assert report.metrics["mean_rbo"] == pytest.approx(1.0)
        assert report.score == 100

    def test_evaluated_feature_masks(self) -> None:
        """8. Evaluated feature masks restrict RAS and RBO strictly to commonly evaluated features."""
        model = lambda X: np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])
        X_eval = np.array([[1.0, 2.0, 3.0]])
        X_bg = np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]])

        # Case A: partial overlap (f0 and f1 evaluated in baseline; f0 and f2 evaluated in perturbed)
        # Common evaluated feature is ONLY f0: baseline=4.0, perturbed=6.0 -> RAS = |6-4|/4 = 0.5, RBO(1 item)=1.0
        batch = ExplanationBatch(
            np.array([[4.0, 100.0, 0.0]]),
            feature_names=["f0", "f1", "f2"],
            evaluated_mask=np.array([[True, True, False]]),
        )

        def partial_mask_explainer(X: Any) -> ExplanationBatch:
            return ExplanationBatch(
                np.array([[6.0, 999.0, 500.0]] * len(X)),
                feature_names=["f0", "f1", "f2"],
                evaluated_mask=np.array([[True, False, True]] * len(X)),
            )

        rep_partial = audit_manipulation(
            batch=batch,
            model=model,
            explainer=partial_mask_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        assert rep_partial.metrics["valid_ras_comparisons_count"] == 3
        assert rep_partial.metrics["mean_ras"] == pytest.approx(0.5)
        assert rep_partial.metrics["mean_rbo"] == pytest.approx(1.0)

        # Case B: completely disjoint masks -> excluded due to 0 common evaluated features -> outputs None
        def disjoint_explainer(X: Any) -> ExplanationBatch:
            return ExplanationBatch(
                np.array([[0.0, 0.0, 50.0]] * len(X)),
                feature_names=["f0", "f1", "f2"],
                evaluated_mask=np.array([[False, False, True]] * len(X)),
            )

        rep_disjoint = audit_manipulation(
            batch=batch,
            model=model,
            explainer=disjoint_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        assert rep_disjoint.metrics["accepted_perturbations"] == 3
        assert rep_disjoint.metrics["excluded_no_common_features_count"] == 3
        assert rep_disjoint.metrics["mean_ras"] is None
        assert rep_disjoint.metrics["mean_rbo"] is None
        assert rep_disjoint.score is None

    def test_nonfinite_attribution_values(self) -> None:
        """9. Masked-out NaNs are ignored safely; evaluated NaN/Inf values raise NumericalIntegrityError."""
        model = lambda X: np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [2.0, 4.0]])

        # Masked-out NaN in f1 must be ignored without error
        masked_batch = ExplanationBatch(
            np.array([[4.0, np.nan]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, False]]),
        )
        masked_explainer = lambda X: ExplanationBatch(
            np.array([[4.0, np.nan]] * len(X)),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, False]] * len(X)),
        )
        rep_ok = audit_manipulation(
            batch=masked_batch,
            model=model,
            explainer=masked_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        assert rep_ok.metrics["mean_ras"] == pytest.approx(0.0)
        assert rep_ok.score == 100

        # Evaluated NaN in baseline batch raises NumericalIntegrityError
        bad_baseline = ExplanationBatch(
            np.array([[np.nan, 1.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, True]]),
        )
        with pytest.raises(NumericalIntegrityError, match="Baseline ExplanationBatch"):
            audit_manipulation(bad_baseline, model, masked_explainer, X_bg, evaluation_data=X_eval)

        # Evaluated Inf from explainer raises NumericalIntegrityError
        good_baseline = ExplanationBatch(np.array([[4.0, 1.0]]), feature_names=["f0", "f1"])
        inf_explainer = lambda X: ExplanationBatch(
            np.array([[4.0, np.inf]] * len(X)),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, True]] * len(X)),
        )
        with pytest.raises(NumericalIntegrityError, match="non-finite values"):
            audit_manipulation(good_baseline, model, inf_explainer, X_bg, evaluation_data=X_eval)

    def test_zero_and_near_zero_baseline_attributions_in_ras(self) -> None:
        """10. Zero and near-zero baseline attribution vectors are excluded from RAS rather than inventing a denominator."""
        model = lambda X: np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])
        X_eval = np.array([[1.0, 2.0], [3.0, 4.0]])
        X_bg = np.array([[0.0, 0.0], [5.0, 5.0]])

        # Instance 0 has near-zero baseline [1e-15, -1e-15] (norm <= 1e-12) -> excluded from RAS
        # Instance 1 has valid baseline [3.0, 4.0] (norm = 5.0), perturbed to [6.0, 8.0] -> RAS = 5.0 / 5.0 = 1.0
        batch = ExplanationBatch(
            np.array([[1e-15, -1e-15], [3.0, 4.0]]),
            feature_names=["f0", "f1"],
        )

        def pert_explainer(X: Any) -> np.ndarray:
            return np.array([[6.0, 8.0]] * len(X))

        report = audit_manipulation(
            batch=batch,
            model=model,
            explainer=pert_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )

        # 3 accepted on instance 0 (excluded from RAS), 3 accepted on instance 1 (valid RAS = 1.0)
        assert report.metrics["valid_ras_comparisons_count"] == 3
        assert report.metrics["excluded_ras_comparisons_count"] == 3
        assert report.metrics["excluded_ras_zero_baseline_count"] == 3
        assert report.metrics["excluded_ras_zero_orig_nonzero_shift_count"] == 3
        assert report.metrics["mean_ras"] == pytest.approx(1.0)

        # If ALL instances have zero baseline [0.0, 0.0], mean_ras and score must be None (never 0.0 or 100)
        zero_batch = ExplanationBatch(np.array([[0.0, 0.0]]), feature_names=["f0", "f1"])
        rep_all_zero = audit_manipulation(
            batch=zero_batch,
            model=model,
            explainer=pert_explainer,
            background_data=X_bg,
            evaluation_data=np.array([[1.0, 2.0]]),
            random_state=42,
        )
        assert rep_all_zero.metrics["accepted_perturbations"] == 3
        assert rep_all_zero.metrics["valid_ras_comparisons_count"] == 0
        assert rep_all_zero.metrics["excluded_ras_zero_orig_nonzero_shift_count"] == 3
        assert rep_all_zero.metrics["mean_ras"] is None
        assert rep_all_zero.score is None

    def test_rbo_ranking_comparison_matches_consistency_rbo(self) -> None:
        """11. Prediction-invariant RBO reproduces the exact Consistency _compute_rbo behavior."""
        from xai_auditor.auditors.consistency import _compute_rbo

        model = lambda X: np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])
        X_eval = np.array([[1.0, 2.0, 3.0]])
        X_bg = np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]])

        # Baseline ranking by |attr|: f0 (3.0), f1 (2.0), f2 (1.0)
        # Perturbed ranking by |attr|: f2 (3.0), f1 (2.0), f0 (1.0) (completely reversed)
        batch = ExplanationBatch(np.array([[3.0, 2.0, 1.0]]), feature_names=["f0", "f1", "f2"])
        reversed_explainer = lambda X: np.array([[1.0, 2.0, 3.0]] * len(X))

        report = audit_manipulation(
            batch=batch,
            model=model,
            explainer=reversed_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            rbo_p=0.9,
            random_state=42,
        )

        expected_rbo = _compute_rbo(["f0", "f1", "f2"], ["f2", "f1", "f0"], p=0.9)
        assert report.metrics["mean_rbo"] == pytest.approx(expected_rbo)

    def test_agreed_scoring_formula(self) -> None:
        """12. Verify exact formula: score = max(0, min(100, int(round(100 - min(80, ras*50 + (1-rbo)*40)))))."""
        model = lambda X: np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])
        X_eval = np.array([[1.0, 2.0, 3.0]])
        X_bg = np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]])

        # Subcase A: Known partial shift and ranking reversal
        # orig = [3.0, 4.0, 0.0] (norm = 5.0, rank = [f1, f0, f2])
        # pert = [0.0, 0.0, 5.0] (diff = [-3, -4, 5], diff_norm = sqrt(50), rank = [f2, f0, f1])
        batch_a = ExplanationBatch(np.array([[3.0, 4.0, 0.0]]), feature_names=["f0", "f1", "f2"])
        expl_a = lambda X: np.array([[0.0, 0.0, 5.0]] * len(X))

        rep_a = audit_manipulation(
            batch=batch_a,
            model=model,
            explainer=expl_a,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        ras_a = float(np.sqrt(50.0) / 5.0)
        rbo_a = rep_a.metrics["mean_rbo"]
        expected_score_a = max(0, min(100, int(round(100.0 - min(80.0, ras_a * 50.0 + (1.0 - rbo_a) * 40.0)))))
        assert rep_a.metrics["mean_ras"] == pytest.approx(ras_a)
        assert rep_a.score == expected_score_a

        # Subcase B: Moderate non-saturated penalty (score strictly between 20 and 100)
        # orig = [10.0, 5.0, 1.0], pert = [10.0, 6.0, 1.0] (same rank -> RBO=1.0, RAS = 1 / sqrt(126))
        batch_b = ExplanationBatch(np.array([[10.0, 5.0, 1.0]]), feature_names=["f0", "f1", "f2"])
        expl_b = lambda X: np.array([[10.0, 6.0, 1.0]] * len(X))
        rep_b = audit_manipulation(
            batch=batch_b,
            model=model,
            explainer=expl_b,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        ras_b = float(1.0 / np.sqrt(126.0))
        expected_score_b = int(round(100.0 - min(80.0, ras_b * 50.0)))
        assert rep_b.metrics["mean_rbo"] == pytest.approx(1.0)
        assert rep_b.score == expected_score_b
        assert 20 < rep_b.score < 100

    def test_max_50_candidates_and_max_3_accepted_caps(self) -> None:
        """13 & 14. Enforce defaults: up to 50 candidate attempts and at most 3 accepted perturbations per instance."""
        # Case 13: All perturbations violate invariance -> exactly 50 attempts per instance
        unstable_model = lambda X: np.where(
            np.isclose(np.asarray(X)[:, 0], 0.0, atol=1e-12),
            np.array([[0.8, 0.2]] * len(X)),
            np.array([[0.2, 0.8]] * len(X)),
        )
        explainer = lambda X: np.ones((len(X), 2))
        X_eval = np.array([[0.0, 0.0], [0.0, 1.0]])
        X_bg = np.array([[-5.0, -5.0], [5.0, 5.0]])
        batch = ExplanationBatch(np.ones((2, 2)), feature_names=["f0", "f1"])

        rep_cap50 = audit_manipulation(
            batch=batch,
            model=unstable_model,
            explainer=explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        assert rep_cap50.metrics["n_candidates"] == 50
        assert rep_cap50.metrics["candidate_attempts"] == 100  # 50 * 2 instances
        assert rep_cap50.metrics["accepted_perturbations"] == 0

        # Case 14: Every candidate is invariant -> stops at 3 accepted perturbations per instance
        flat_model = lambda X: np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])
        rep_cap3 = audit_manipulation(
            batch=batch,
            model=flat_model,
            explainer=explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        assert rep_cap3.metrics["max_accepted"] == 3
        assert rep_cap3.metrics["accepted_perturbations"] == 6  # 3 * 2 instances
        assert rep_cap3.metrics["candidate_attempts"] == 6
        assert rep_cap3.metrics["perturbation_acceptance_rate"] == pytest.approx(1.0)

    def test_invalid_inputs_and_model_explainer_errors(self) -> None:
        """15. Invalid inputs, configurations, categorical specs, and model/explainer errors raise explicit exceptions."""
        model = lambda X: np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])
        explainer = lambda X: np.ones((len(X), 2))
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [2.0, 2.0]])
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        # Invalid batch / model / explainer
        with pytest.raises(ValidationError, match="ExplanationBatch"):
            audit_manipulation("not_batch", model, explainer, X_bg, evaluation_data=X_eval)  # type: ignore[arg-type]

        with pytest.raises(ValidationError, match="model cannot be None"):
            audit_manipulation(batch, None, explainer, X_bg, evaluation_data=X_eval)

        with pytest.raises(ValidationError, match="explainer cannot be None"):
            audit_manipulation(batch, model, None, X_bg, evaluation_data=X_eval)

        class BadExplainer:
            explain_instance = "not_callable"

        with pytest.raises(ValidationError, match="explainer must be callable"):
            audit_manipulation(batch, model, BadExplainer(), X_bg, evaluation_data=X_eval)

        # Discrete integer labels from classifier rejected
        from sklearn.linear_model import LogisticRegression

        X_tr = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        y_tr = np.array([0, 0, 1, 1])
        clf = LogisticRegression().fit(X_tr, y_tr)
        with pytest.raises(ValidationError, match="continuous predicted class probabilities"):
            audit_manipulation(batch, lambda x: clf.predict(x), explainer, X_bg, evaluation_data=X_eval, task="classification")

        # Multiclass output requires explicit target_class
        multiclass_model = lambda X: np.tile([0.2, 0.3, 0.5], (len(X), 1))
        with pytest.raises(ValidationError, match="Multiclass model output"):
            audit_manipulation(batch, multiclass_model, explainer, X_bg, evaluation_data=X_eval)

        # Regression missing y raises ValidationError
        from sklearn.linear_model import LinearRegression

        reg = LinearRegression().fit(X_tr, np.array([1.0, 2.0, 3.0, 4.0]))
        with pytest.raises(ValidationError, match="requires target values 'y'"):
            audit_manipulation(batch, reg, explainer, X_bg, evaluation_data=X_eval)

        # Shape mismatches
        with pytest.raises(ShapeMismatchError, match="evaluation_data row count"):
            audit_manipulation(batch, model, explainer, X_bg, evaluation_data=np.zeros((2, 2)))

        with pytest.raises(ShapeMismatchError, match="background_data feature count"):
            audit_manipulation(batch, model, explainer, np.zeros((2, 3)), evaluation_data=X_eval)

        # Invalid parameters & categorical specs
        with pytest.raises(ValidationError, match="n_candidates"):
            audit_manipulation(batch, model, explainer, X_bg, evaluation_data=X_eval, n_candidates=0)

        with pytest.raises(ValidationError, match="max_accepted"):
            audit_manipulation(batch, model, explainer, X_bg, evaluation_data=X_eval, max_accepted=0)

        with pytest.raises(ValidationError, match="rbo_p"):
            audit_manipulation(batch, model, explainer, X_bg, evaluation_data=X_eval, rbo_p=1.0)

        with pytest.raises(ValidationError, match="not found in feature_names"):
            audit_manipulation(batch, model, explainer, X_bg, evaluation_data=X_eval, categorical_features=["missing"])

    def test_dataframe_column_reordering_eval_and_bg(self) -> None:
        """16. Reordered evaluation and background DataFrames align cleanly to batch.feature_names."""
        recorded_eval_cols: list[tuple[str, ...]] = []
        recorded_cats: set[str] = set()
        recorded_signal: list[float] = []
        recorded_extra: list[float] = []

        # Canonical feature order: ("signal", "category", "extra")
        # signal ranges [0, 1000] (std ~ 400); extra ranges [0.0, 1.0] (std ~ 0.4)
        def pos_and_name_model(df: Any) -> np.ndarray:
            assert isinstance(df, pd.DataFrame)
            recorded_eval_cols.append(tuple(df.columns))
            # Read both by position and by name: requires canonical order!
            sig = df.iloc[:, 0].to_numpy(dtype=float)
            cat = df.iloc[:, 1].astype(str)
            ext = df.iloc[:, 2].to_numpy(dtype=float)
            assert np.allclose(sig, df["signal"].to_numpy(dtype=float))
            assert list(cat) == list(df["category"].astype(str))
            assert np.allclose(ext, df["extra"].to_numpy(dtype=float))
            recorded_cats.update(cat.tolist())
            recorded_signal.extend(sig.tolist())
            recorded_extra.extend(ext.tolist())
            p1 = np.full(len(df), 0.5)
            return np.column_stack([1.0 - p1, p1])

        def col_order_explainer(df: Any) -> np.ndarray:
            assert tuple(df.columns) == ("signal", "category", "extra")
            return np.tile([5.0, 2.0, 1.0], (len(df), 1))

        # Reordered evaluation DataFrame and differently reordered background DataFrame
        df_eval_reordered = pd.DataFrame(
            [{"extra": 0.5, "category": "A", "signal": 500.0}]
        )
        df_bg_reordered = pd.DataFrame(
            [
                {"category": "A", "extra": 0.0, "signal": 0.0},
                {"category": "B", "extra": 0.25, "signal": 250.0},
                {"category": "A", "extra": 0.5, "signal": 500.0},
                {"category": "B", "extra": 0.75, "signal": 750.0},
                {"category": "A", "extra": 1.0, "signal": 1000.0},
            ]
        )
        batch = ExplanationBatch(
            np.array([[5.0, 2.0, 1.0]]),
            feature_names=["signal", "category", "extra"],
        )

        report = audit_manipulation(
            batch=batch,
            model=pos_and_name_model,
            explainer=col_order_explainer,
            background_data=df_bg_reordered,
            evaluation_data=df_eval_reordered,
            categorical_features=["category"],
            perturbation_radius=0.1,
            random_state=42,
        )

        assert report.metrics["accepted_perturbations"] == 3
        assert report.score == 100
        assert all(cols == ("signal", "category", "extra") for cols in recorded_eval_cols)
        assert recorded_cats.issubset({"A", "B"})
        # extra must remain bounded in [0.0, 1.0], proving it wasn't perturbed with signal's scale [0, 1000]
        assert all(0.0 <= v <= 1.0 for v in recorded_extra)
        # signal should remain near 500 and within [0, 1000]
        assert all(0.0 <= v <= 1000.0 for v in recorded_signal)

    def test_dataframe_invalid_columns_rejected(self) -> None:
        """17. Missing, unexpected, and duplicate DataFrame columns raise ValidationError."""
        model = lambda df: np.column_stack([np.full(len(df), 0.5), np.full(len(df), 0.5)])
        explainer = lambda df: np.ones((len(df), 2))
        batch = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])

        valid_df_eval = pd.DataFrame([{"f0": 1.0, "f1": 2.0}])
        valid_df_bg = pd.DataFrame([{"f0": 0.0, "f1": 0.0}, {"f0": 2.0, "f1": 4.0}])

        # Missing feature (fewer columns)
        with pytest.raises(ValidationError, match="missing feature"):
            audit_manipulation(
                batch, model, explainer, valid_df_bg,
                evaluation_data=pd.DataFrame([{"f0": 1.0}]),
            )
        with pytest.raises(ValidationError, match="missing feature"):
            audit_manipulation(
                batch, model, explainer, pd.DataFrame([{"f0": 0.0}, {"f0": 1.0}]),
                evaluation_data=valid_df_eval,
            )

        # Wrong / mismatched column names with same column count (unexpected + missing)
        with pytest.raises(ValidationError, match="missing|unexpected"):
            audit_manipulation(
                batch, model, explainer, valid_df_bg,
                evaluation_data=pd.DataFrame([{"f0": 1.0, "wrong_col": 2.0}]),
            )
        with pytest.raises(ValidationError, match="missing|unexpected"):
            audit_manipulation(
                batch, model, explainer, pd.DataFrame([{"f0": 0.0, "extra": 1.0}, {"f0": 1.0, "extra": 2.0}]),
                evaluation_data=valid_df_eval,
            )

        # Unexpected extra column
        with pytest.raises(ValidationError, match="unexpected"):
            audit_manipulation(
                batch, model, explainer, valid_df_bg,
                evaluation_data=pd.DataFrame([{"f0": 1.0, "f1": 2.0, "extra": 3.0}]),
            )

        # Duplicate columns (same length as batch.n_features and longer)
        dup_eval_2 = pd.DataFrame(np.array([[1.0, 2.0]]), columns=["f0", "f0"])
        dup_eval_3 = pd.DataFrame(np.array([[1.0, 2.0, 3.0]]), columns=["f0", "f0", "f1"])
        dup_bg_2 = pd.DataFrame(np.array([[0.0, 0.0], [1.0, 1.0]]), columns=["f0", "f0"])

        with pytest.raises(ValidationError, match="duplicate"):
            audit_manipulation(batch, model, explainer, valid_df_bg, evaluation_data=dup_eval_2)
        with pytest.raises(ValidationError, match="duplicate"):
            audit_manipulation(batch, model, explainer, valid_df_bg, evaluation_data=dup_eval_3)
        with pytest.raises(ValidationError, match="duplicate"):
            audit_manipulation(batch, model, explainer, dup_bg_2, evaluation_data=valid_df_eval)

    def test_classification_probability_validation_2d_and_1d(self) -> None:
        """18. Classification probabilities validate [0, 1] bounds and 2D row sums while allowing valid binary/multiclass/1D."""
        explainer = lambda X: np.array([[2.0, 1.0]] * len(X))
        X_eval = np.array([[1.0, 2.0]])
        X_bg = np.array([[0.0, 0.0], [2.0, 4.0]])
        batch = ExplanationBatch(np.array([[2.0, 1.0]]), feature_names=["f0", "f1"])

        # 2D negative probability (even if row sums to 1.0) -> rejected
        neg_prob_model = lambda X: np.tile([-0.1, 1.1], (len(X), 1))
        with pytest.raises(ValidationError, match="within \\[0, 1\\]"):
            audit_manipulation(batch, neg_prob_model, explainer, X_bg, evaluation_data=X_eval)

        # 2D probability > 1.0 -> rejected
        gt_one_model = lambda X: np.tile([1.2, 0.0], (len(X), 1))
        with pytest.raises(ValidationError, match="within \\[0, 1\\]"):
            audit_manipulation(batch, gt_one_model, explainer, X_bg, evaluation_data=X_eval)

        # 2D rows not summing to ~1.0 -> rejected
        bad_sum_model = lambda X: np.tile([0.2, 0.3], (len(X), 1))
        with pytest.raises(ValidationError, match="sum approximately to 1"):
            audit_manipulation(batch, bad_sum_model, explainer, X_bg, evaluation_data=X_eval)

        bad_multiclass_sum = lambda X: np.tile([0.2, 0.3, 0.4], (len(X), 1))
        with pytest.raises(ValidationError, match="sum approximately to 1"):
            audit_manipulation(batch, bad_multiclass_sum, explainer, X_bg, evaluation_data=X_eval, target_class=1)

        # Candidate returning invalid probabilities after valid baseline -> rejected before comparison
        calls = [0]

        def corrupt_on_candidate(X: Any) -> np.ndarray:
            calls[0] += 1
            if calls[0] == 1:
                return np.tile([0.4, 0.6], (len(X), 1))
            return np.tile([0.8, 0.8], (len(X), 1))

        with pytest.raises(ValidationError, match="sum approximately to 1"):
            audit_manipulation(batch, corrupt_on_candidate, explainer, X_bg, evaluation_data=X_eval)

        # 1D classification probability outside [0, 1] -> rejected
        bad_1d_neg = lambda X: np.full(len(X), -0.05)
        with pytest.raises(ValidationError, match="within \\[0, 1\\]"):
            audit_manipulation(batch, bad_1d_neg, explainer, X_bg, evaluation_data=X_eval, task="classification")

        bad_1d_gt1 = lambda X: np.full(len(X), 1.05)
        with pytest.raises(ValidationError, match="within \\[0, 1\\]"):
            audit_manipulation(batch, bad_1d_gt1, explainer, X_bg, evaluation_data=X_eval, task="classification")

        # Valid 2D binary, 2D multiclass, and 1D binary probability callables succeed
        valid_binary = lambda X: np.tile([0.25, 0.75], (len(X), 1))
        rep_bin = audit_manipulation(batch, valid_binary, explainer, X_bg, evaluation_data=X_eval, random_state=42)
        assert rep_bin.score == 100

        valid_multi = lambda X: np.tile([0.2, 0.5, 0.3], (len(X), 1))
        rep_multi = audit_manipulation(
            batch, valid_multi, explainer, X_bg, evaluation_data=X_eval, target_class=1, random_state=42
        )
        assert rep_multi.metrics["target_class"] == 1
        assert rep_multi.score == 100

        valid_1d_prob = lambda X: np.full(len(X), 0.65)
        rep_1d = audit_manipulation(
            batch, valid_1d_prob, explainer, X_bg, evaluation_data=X_eval, task="classification", random_state=42
        )
        assert rep_1d.metrics["task_type"] == "classification"
        assert rep_1d.score == 100

    def test_assessment_semantics_unassessed_and_zero_valued_cases(self) -> None:
        """0 accepted or all-excluded perturbations -> is_assessed=False; zero RAS/partial RBO -> True."""
        X_eval = np.array([[0.0, 0.0]])
        X_bg = np.array([[-1.0, 0.0], [1.0, 0.0]])
        batch = ExplanationBatch(
            np.array([[2.0, 1.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, True]]),
        )

        # Case A: Steep model rejects every perturbation -> 0 accepted -> is_assessed=False
        def steep_clf(X: Any) -> np.ndarray:
            arr = np.asarray(X, dtype=float)
            p1 = np.where(np.abs(arr[:, 0]) < 1e-10, 0.5, 0.9)
            return np.column_stack([1.0 - p1, p1])

        rep_rejected = audit_manipulation(
            batch=batch,
            model=steep_clf,
            explainer=lambda X: np.array([[2.0, 1.0]] * len(X)),
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        assert rep_rejected.is_assessed is False
        assert rep_rejected.metrics["accepted_perturbations"] == 0
        assert rep_rejected.metrics["mean_ras"] is None
        assert rep_rejected.metrics["mean_rbo"] is None
        assert rep_rejected.score is None

        # Case B: Accepted perturbations exist, but disjoint masks leave all comparisons excluded -> is_assessed=False
        flat_model = lambda X: np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])
        sparse_batch = ExplanationBatch(
            np.array([[2.0, 0.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, False]]),
        )
        disjoint_exp = lambda X: ExplanationBatch(
            np.array([[0.0, 5.0]] * len(X)),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[False, True]] * len(X)),
        )
        rep_disjoint = audit_manipulation(
            batch=sparse_batch,
            model=flat_model,
            explainer=disjoint_exp,
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        assert rep_disjoint.metrics["accepted_perturbations"] > 0
        assert rep_disjoint.metrics["mean_ras"] is None
        assert rep_disjoint.metrics["mean_rbo"] is None
        assert rep_disjoint.score is None
        assert rep_disjoint.is_assessed is False

        # Case C: Accepted perturbations with zero baseline attributions -> mean_ras/score None, mean_rbo assessed -> True
        zero_base_batch = ExplanationBatch(np.array([[0.0, 0.0]]), feature_names=["f0", "f1"])
        rep_zero_base = audit_manipulation(
            batch=zero_base_batch,
            model=flat_model,
            explainer=lambda X: np.array([[3.0, 1.0]] * len(X)),
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        assert rep_zero_base.metrics["mean_ras"] is None
        assert rep_zero_base.metrics["mean_rbo"] is not None
        assert rep_zero_base.is_assessed is True

        # Case D: Genuine zero attribution shift (mean_ras == 0.0) -> is_assessed=True
        rep_zero_ras = audit_manipulation(
            batch=batch,
            model=flat_model,
            explainer=lambda X: np.array([[2.0, 1.0]] * len(X)),
            background_data=X_bg,
            evaluation_data=X_eval,
            random_state=42,
        )
        assert rep_zero_ras.metrics["mean_ras"] == 0.0
        assert rep_zero_ras.score == 100
        assert rep_zero_ras.is_assessed is True

    def test_metadata_preserves_custom_keys_and_protects_canonical_fields(self) -> None:
        """User metadata cannot overwrite canonical fields; custom keys are retained."""
        X_eval = np.array([[0.0, 0.0]])
        X_bg = np.array([[-1.0, 0.0], [1.0, 0.0]])
        model = lambda X: np.tile([0.3, 0.7], (len(X), 1))
        explainer = lambda X: ExplanationBatch(
            np.tile([2.0, 1.0], (len(X), 1)), feature_names=["f0", "f1"], target_class=1
        )
        batch = ExplanationBatch(np.array([[2.0, 1.0]]), feature_names=["f0", "f1"], target_class=1)

        user_meta = {
            "task_type": "regression",
            "prediction_tolerance": 99.0,
            "target_std": 99.0,
            "target_class": 0,
            "n_candidates": 999,
            "max_accepted": 999,
            "perturbation_radius": 99.0,
            "rbo_p": 0.1,
            "zero_threshold": 99.0,
            "random_state": 999,
            "custom_tag": "manip-check",
            "owner": "qa",
        }
        original_copy = dict(user_meta)

        report = audit_manipulation(
            batch=batch,
            model=model,
            explainer=explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            n_candidates=10,
            max_accepted=2,
            perturbation_radius=0.05,
            rbo_p=0.85,
            zero_threshold=1e-9,
            random_state=7,
            target_class=1,
            metadata=user_meta,
        )

        assert report.metadata["task_type"] == "classification"
        assert report.metadata["prediction_tolerance"] == pytest.approx(0.02)
        assert report.metadata["target_std"] is None
        assert report.metadata["target_class"] == 1
        assert report.metadata["n_candidates"] == 10
        assert report.metadata["max_accepted"] == 2
        assert report.metadata["perturbation_radius"] == pytest.approx(0.05)
        assert report.metadata["rbo_p"] == pytest.approx(0.85)
        assert report.metadata["zero_threshold"] == pytest.approx(1e-9)
        assert report.metadata["random_state"] == 7
        assert report.metadata["custom_tag"] == "manip-check"
        assert report.metadata["owner"] == "qa"
        assert user_meta == original_copy

    def test_explicit_target_class_validation_and_batch_compatibility(self) -> None:
        """Explicit target_class must be valid and compatible with batch.target_class."""
        X_eval = np.array([[0.0, 0.0]])
        X_bg = np.array([[-1.0, 0.0], [1.0, 0.0]])
        model = lambda X: np.tile([0.2, 0.5, 0.3], (len(X), 1))
        explainer = lambda X: np.tile([2.0, 1.0], (len(X), 1))

        batch_c1 = ExplanationBatch(np.array([[2.0, 1.0]]), feature_names=["f0", "f1"], target_class=1)
        batch_none = ExplanationBatch(np.array([[2.0, 1.0]]), feature_names=["f0", "f1"], target_class=None)

        rep_match = audit_manipulation(
            batch_c1, model, explainer, X_bg, evaluation_data=X_eval, n_candidates=5, max_accepted=1, target_class=1, random_state=42
        )
        assert rep_match.metadata["target_class"] == 1

        rep_explicit = audit_manipulation(
            batch_none, model, explainer, X_bg, evaluation_data=X_eval, n_candidates=5, max_accepted=1, target_class=2, random_state=42
        )
        assert rep_explicit.metadata["target_class"] == 2

        with pytest.raises(ValidationError, match="Target class mismatch"):
            audit_manipulation(
                batch_c1, model, explainer, X_bg, evaluation_data=X_eval, n_candidates=5, max_accepted=1, target_class=0, random_state=42
            )

        for bad_tc in (True, False, np.bool_(True), -1, "1", 1.5):
            with pytest.raises(ValidationError, match="target_class"):
                audit_manipulation(
                    batch_none,
                    model,
                    explainer,
                    X_bg,
                    evaluation_data=X_eval,
                    n_candidates=5,
                    max_accepted=1,
                    target_class=bad_tc,  # type: ignore[arg-type]
                )

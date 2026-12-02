"""Unit tests for xai-auditor package foundation and ExplanationBatch."""

import numpy as np
import pytest

import xai_auditor
from xai_auditor import (
    ExplanationBatch,
    NumericalIntegrityError,
    ShapeMismatchError,
    ValidationError,
    __version__,
)
from xai_auditor.core.validation import (
    validate_2d_array,
    validate_evaluated_mask,
    validate_feature_names,
)


class TestPackageInitialization:
    """Verify package imports and versioning."""

    def test_version_string(self) -> None:
        assert __version__ == "1.0.0"
        assert xai_auditor.__version__ == "1.0.0"

    def test_clean_public_exports(self) -> None:
        # Check clean public exports and ensure legacy monolithic/explainer classes are absent
        assert hasattr(xai_auditor, "ExplanationBatch")
        assert hasattr(xai_auditor, "ValidationError")
        assert hasattr(xai_auditor, "Auditor")
        assert not hasattr(xai_auditor, "AuditSuite")
        assert not hasattr(xai_auditor, "BaseAuditor")
        assert not hasattr(xai_auditor, "PermutationShapExplainer")
        assert not hasattr(xai_auditor, "BuiltinLogisticRegression")


class TestExplanationBatchConstruction:
    """Verify ExplanationBatch creation, typing, and property access."""

    def test_valid_construction_with_defaults(self) -> None:
        values = [[0.1, -0.2, 0.5], [0.0, 0.4, -0.1]]
        batch = ExplanationBatch(values)

        assert batch.shape == (2, 3)
        assert batch.n_instances == 2
        assert batch.n_features == 3
        assert batch.feature_names == ("feature_0", "feature_1", "feature_2")
        assert batch.explainer_name == "custom"
        assert batch.target_class is None
        assert batch.evaluated_mask is None
        assert batch.is_sparse is False
        assert isinstance(batch.values, np.ndarray)
        assert batch.values.dtype == np.float64

    def test_valid_construction_with_explicit_metadata(self) -> None:
        values = np.array([[1.0, 2.0], [3.0, 4.0]])
        names = ["income", "credit_score"]
        mask = [[True, True], [True, False]]
        meta = {"dataset": "credit_test", "seed": 42}

        batch = ExplanationBatch(
            values=values,
            feature_names=names,
            explainer_name="lime",
            target_class=1,
            evaluated_mask=mask,
            metadata=meta,
        )

        assert batch.shape == (2, 2)
        assert batch.feature_names == ("income", "credit_score")
        assert batch.explainer_name == "lime"
        assert batch.target_class == 1
        assert batch.is_sparse is True
        assert batch.metadata == meta
        assert batch.evaluated_mask is not None
        assert bool(batch.evaluated_mask[1, 1]) is False


class TestExplanationBatchValidation:
    """Verify strict validation and error handling."""

    def test_none_values_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError, match="cannot be None"):
            ExplanationBatch(None)

    def test_invalid_1d_array_raises_shape_mismatch(self) -> None:
        with pytest.raises(ShapeMismatchError, match="must be a 2-dimensional array"):
            ExplanationBatch([0.1, 0.2, 0.3])

    def test_invalid_3d_array_raises_shape_mismatch(self) -> None:
        with pytest.raises(ShapeMismatchError, match="must be a 2-dimensional array"):
            ExplanationBatch(np.zeros((2, 3, 4)))

    def test_empty_rows_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError, match="must contain at least 1 instance"):
            ExplanationBatch(np.zeros((0, 4)))

    def test_empty_columns_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError, match="must contain at least 1 feature"):
            ExplanationBatch(np.zeros((4, 0)))

    def test_feature_name_length_mismatch_raises_shape_error(self) -> None:
        values = np.zeros((3, 2))
        with pytest.raises(ShapeMismatchError, match="Feature names count"):
            ExplanationBatch(values, feature_names=["f1", "f2", "f3"])

    def test_evaluated_mask_shape_mismatch_raises_shape_error(self) -> None:
        values = np.zeros((3, 2))
        with pytest.raises(ShapeMismatchError, match="evaluated_mask shape"):
            ExplanationBatch(values, evaluated_mask=np.ones((3, 3), dtype=bool))

    def test_invalid_target_class_type_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="target_class must be an integer"):
            ExplanationBatch(np.zeros((2, 2)), target_class="invalid_class")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_bool", [True, False, np.bool_(True), np.bool_(False)])
    def test_boolean_target_class_raises_validation_error(self, bad_bool) -> None:
        with pytest.raises(ValidationError, match="target_class must be a non-negative integer"):
            ExplanationBatch(np.zeros((2, 2)), target_class=bad_bool)

    @pytest.mark.parametrize("neg_cls", [-1, np.int64(-2)])
    def test_negative_target_class_raises_validation_error(self, neg_cls) -> None:
        with pytest.raises(ValidationError, match="target_class must be a non-negative integer"):
            ExplanationBatch(np.zeros((2, 2)), target_class=neg_cls)

    @pytest.mark.parametrize("valid_cls", [0, 2, np.int64(0), np.int32(3)])
    def test_valid_python_and_numpy_integer_target_class_accepted(self, valid_cls) -> None:
        batch = ExplanationBatch(np.zeros((2, 2)), target_class=valid_cls)
        assert batch.target_class == int(valid_cls)
        assert type(batch.target_class) is int

    def test_duplicate_feature_names_rejected_while_case_distinct_allowed(self) -> None:
        vals = np.zeros((2, 3))
        with pytest.raises(ValidationError, match="duplicate feature name"):
            ExplanationBatch(vals, feature_names=["age", "income", "age"])

        with pytest.raises(ValidationError, match="duplicate feature name"):
            validate_feature_names(["age", " age ", "debt"], 3)

        # Case-sensitive distinct feature names must remain distinct and accepted
        batch = ExplanationBatch(vals, feature_names=["Age", "age", "INCOME"])
        assert batch.feature_names == ("Age", "age", "INCOME")


class TestNumericalIntegrityAndSparseSemantics:
    """Verify NaN, Inf, and sparse LIME semantics."""

    def test_nan_values_allowed_in_batch_for_auditing(self) -> None:
        # ExplanationBatch stores raw attributions including NaNs so Coverage auditor can detect them
        arr = np.array([[1.0, np.nan], [0.5, 0.2]])
        batch = ExplanationBatch(arr)
        assert np.isnan(batch.values[0, 1])

    def test_inf_values_allowed_in_batch_for_auditing(self) -> None:
        arr = np.array([[np.inf, 2.0], [0.5, 0.2]])
        batch = ExplanationBatch(arr)
        assert np.isinf(batch.values[0, 0])

    def test_strict_validation_helpers_flag_nan_and_inf_when_disallowed(self) -> None:
        arr_nan = np.array([[1.0, np.nan]])
        with pytest.raises(NumericalIntegrityError, match="contains 1 NaN value"):
            validate_2d_array(arr_nan, allow_nan=False)

        arr_inf = np.array([[np.inf, 1.0]])
        with pytest.raises(NumericalIntegrityError, match="contains 1 infinite value"):
            validate_2d_array(arr_inf, allow_inf=False)

    def test_sparse_lime_evaluated_mask_semantics(self) -> None:
        # 3 features: f0, f1, f2.
        # LIME selected only f0 and f2 for instance 0. f1 was intentionally unevaluated (e.g. NaN or 0 in raw).
        # We ensure mask distinguishes unevaluated features from zero attribution.
        values = np.array([[1.5, 0.0, -0.8]])
        mask = np.array([[True, False, True]])

        batch = ExplanationBatch(values, evaluated_mask=mask, explainer_name="lime")
        assert batch.is_sparse is True
        assert batch.evaluated_mask[0, 1] == False
        assert batch.evaluated_mask[0, 0] == True
        assert batch.evaluated_mask[0, 2] == True


class TestImmutabilityProtection:
    """Verify that ExplanationBatch and underlying arrays cannot be mutated."""

    def test_attribute_assignment_raises_attribute_error(self) -> None:
        batch = ExplanationBatch(np.ones((2, 2)))
        with pytest.raises(AttributeError, match="is immutable"):
            batch.explainer_name = "tampered"  # type: ignore[misc]

    def test_attribute_deletion_raises_attribute_error(self) -> None:
        batch = ExplanationBatch(np.ones((2, 2)))
        with pytest.raises(AttributeError, match="is immutable"):
            del batch.values  # type: ignore[misc]

    def test_underlying_values_array_writeable_flag_is_false(self) -> None:
        batch = ExplanationBatch(np.ones((2, 2)))
        assert batch.values.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            batch.values[0, 0] = 999.0

    def test_underlying_evaluated_mask_writeable_flag_is_false(self) -> None:
        batch = ExplanationBatch(np.ones((2, 2)), evaluated_mask=np.ones((2, 2), dtype=bool))
        assert batch.evaluated_mask is not None
        assert batch.evaluated_mask.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            batch.evaluated_mask[0, 0] = False

    def test_modifying_source_array_after_construction_does_not_mutate_batch(self) -> None:
        source_arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        batch = ExplanationBatch(source_arr)

        source_arr[0, 0] = 9999.0
        assert batch.values[0, 0] == 1.0

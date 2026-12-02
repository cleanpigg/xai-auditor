"""Comprehensive unit tests for the Consistency Auditor."""

import numpy as np
import pytest

from xai_auditor import (
    AuditReport,
    ExplanationBatch,
    Finding,
    Severity,
    ShapeMismatchError,
    ValidationError,
    audit_consistency,
)


class TestConsistencyAuditor:
    """Test suite for audit_consistency."""

    def test_two_explainers_identical_rankings(self) -> None:
        """Two explainers with identical feature importance order have RBO=1.0, Jaccard=1.0, Spearman=1.0, Top1=1.0."""
        # Feature order by magnitude: f2 (3.0), f0 (2.0), f1 (1.0)
        vals_a = np.array([[2.0, 1.0, 3.0]])
        vals_b = np.array([[20.0, 10.0, 30.0]])  # Different scale, identical ranking
        fnames = ["f0", "f1", "f2"]

        batch_a = ExplanationBatch(vals_a, feature_names=fnames, explainer_name="shap")
        batch_b = ExplanationBatch(vals_b, feature_names=fnames, explainer_name="lime")

        report = audit_consistency([batch_a, batch_b], top_k=2)

        assert isinstance(report, AuditReport)
        assert report.dimension == "consistency"
        assert report.is_assessed is True
        assert report.score is None

        assert report.metrics["mean_rbo"] == pytest.approx(1.0)
        assert report.metrics["mean_top_k_jaccard"] == pytest.approx(1.0)
        assert report.metrics["mean_spearman"] == pytest.approx(1.0)
        assert report.metrics["top_1_dominance_agreement"] == pytest.approx(1.0)
        assert report.metrics["kendalls_w"] is None  # Unavailable for < 3 explainers

    def test_two_explainers_reversed_rankings(self) -> None:
        """Two explainers with completely reversed rankings."""
        # Explainer A: f0 (3.0), f1 (2.0), f2 (1.0) -> ranking: f0, f1, f2
        # Explainer B: f0 (1.0), f1 (2.0), f2 (3.0) -> ranking: f2, f1, f0
        vals_a = np.array([[3.0, 2.0, 1.0]])
        vals_b = np.array([[1.0, 2.0, 3.0]])
        fnames = ["f0", "f1", "f2"]

        batch_a = ExplanationBatch(vals_a, feature_names=fnames, explainer_name="shap")
        batch_b = ExplanationBatch(vals_b, feature_names=fnames, explainer_name="lime")

        report = audit_consistency([batch_a, batch_b], top_k=1)

        assert report.metrics["mean_spearman"] == pytest.approx(-1.0)
        assert report.metrics["top_1_dominance_agreement"] == 0.0
        assert report.metrics["mean_rbo"] == pytest.approx(0.855)
        assert report.metrics["mean_rbo"] < 1.0

    def test_partial_top_k_overlap(self) -> None:
        """Hand-verifiable partial top-k Jaccard overlap."""
        # Explainer A: f0, f1, f2, f3 (magnitudes 4, 3, 2, 1) -> top-2 is {f0, f1}
        # Explainer B: f0, f2, f1, f3 (magnitudes 4, 3, 2, 1) -> top-2 is {f0, f2}
        vals_a = np.array([[4.0, 3.0, 2.0, 1.0]])
        vals_b = np.array([[4.0, 2.0, 3.0, 1.0]])
        fnames = ["f0", "f1", "f2", "f3"]

        batch_a = ExplanationBatch(vals_a, feature_names=fnames)
        batch_b = ExplanationBatch(vals_b, feature_names=fnames)

        report = audit_consistency([batch_a, batch_b], top_k=2)

        # Intersection {f0} (1), Union {f0, f1, f2} (3) -> Jaccard = 1/3
        assert report.metrics["mean_top_k_jaccard"] == pytest.approx(1.0 / 3.0)
        assert report.metrics["top_1_dominance_agreement"] == 1.0  # Both have top-1 as f0

    def test_three_explainers_kendalls_w_perfect_concordance(self) -> None:
        """Kendall's W is computed and equals 1.0 when 3 explainers agree unanimously."""
        vals_1 = np.array([[3.0, 2.0, 1.0]])
        vals_2 = np.array([[30.0, 20.0, 10.0]])
        vals_3 = np.array([[0.9, 0.5, 0.1]])
        fnames = ["f0", "f1", "f2"]

        b1 = ExplanationBatch(vals_1, feature_names=fnames, explainer_name="e1")
        b2 = ExplanationBatch(vals_2, feature_names=fnames, explainer_name="e2")
        b3 = ExplanationBatch(vals_3, feature_names=fnames, explainer_name="e3")

        report = audit_consistency([b1, b2, b3])

        assert report.metrics["n_explainers"] == 3
        assert report.metrics["kendalls_w"] is not None
        assert report.metrics["kendalls_w"] == pytest.approx(1.0)
        assert report.metrics["top_1_dominance_agreement"] == 1.0

    def test_kendalls_w_unavailable_for_two_explainers(self) -> None:
        """Kendall's W is reported as None when < 3 explainers are provided."""
        b1 = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"])
        b2 = ExplanationBatch(np.array([[2.0, 1.0]]), feature_names=["f0", "f1"])

        report = audit_consistency([b1, b2])
        assert report.metrics["kendalls_w"] is None

    def test_feature_name_alignment_when_column_order_differs(self) -> None:
        """Features are aligned by name, not array column index."""
        # Batch A columns: ["age", "income"], values: [10.0, 1.0] -> age > income
        # Batch B columns: ["income", "age"], values: [1.0, 10.0] -> age > income
        b_a = ExplanationBatch(np.array([[10.0, 1.0]]), feature_names=["age", "income"], explainer_name="shap")
        b_b = ExplanationBatch(np.array([[1.0, 10.0]]), feature_names=["income", "age"], explainer_name="lime")

        report = audit_consistency([b_a, b_b])

        # Because age is top in both and income is second in both, agreement should be perfect 1.0
        assert report.metrics["mean_rbo"] == pytest.approx(1.0)
        assert report.metrics["mean_top_k_jaccard"] == pytest.approx(1.0)
        assert report.metrics["mean_spearman"] == pytest.approx(1.0)
        assert report.metrics["top_1_dominance_agreement"] == 1.0

    def test_sparse_lime_mask_evaluated_common_features_only(self) -> None:
        """Respects evaluated_mask; only common evaluated features are compared."""
        # 4 features: ["f0", "f1", "f2", "f3"]
        # Batch A evaluates ["f0", "f1", "f2"]
        # Batch B evaluates ["f1", "f2", "f3"]
        # Common evaluated features: ["f1", "f2"]
        vals_a = np.array([[5.0, 3.0, 1.0, 0.0]])
        mask_a = np.array([[True, True, True, False]])
        b_a = ExplanationBatch(vals_a, feature_names=["f0", "f1", "f2", "f3"], evaluated_mask=mask_a)

        vals_b = np.array([[0.0, 2.0, 4.0, 9.0]])
        mask_b = np.array([[False, True, True, True]])
        b_b = ExplanationBatch(vals_b, feature_names=["f0", "f1", "f2", "f3"], evaluated_mask=mask_b)

        report = audit_consistency([b_a, b_b])

        # Pairwise comparison should have exactly 2 common features: f1 and f2
        pair_info = list(report.metrics["pairwise_results"].values())[0]
        assert pair_info["mean_common_features"] == 2.0

        # In common features:
        # A: f1 (3.0) > f2 (1.0)
        # B: f2 (4.0) > f1 (2.0)
        # Spearman on these two common features should be -1.0
        assert pair_info["mean_spearman"] == pytest.approx(-1.0)

    def test_nan_and_inf_entries_excluded_from_common_ranking(self) -> None:
        """NaN and Inf entries are excluded from ranking calculations."""
        # Batch A has NaN in f1
        vals_a = np.array([[5.0, np.nan, 2.0]])
        b_a = ExplanationBatch(vals_a, feature_names=["f0", "f1", "f2"])

        # Batch B has finite values in all
        vals_b = np.array([[1.0, 2.0, 3.0]])
        b_b = ExplanationBatch(vals_b, feature_names=["f0", "f1", "f2"])

        report = audit_consistency([b_a, b_b])

        # Common valid features: f0 and f2 (f1 excluded because it's NaN in A)
        pair_info = list(report.metrics["pairwise_results"].values())[0]
        assert pair_info["mean_common_features"] == 2.0

    def test_insufficient_common_features_reports_none(self) -> None:
        """When 0 common evaluated features exist, metrics return None."""
        # Disjoint evaluated features
        vals_a = np.array([[1.0, 0.0]])
        mask_a = np.array([[True, False]])  # only f0 evaluated
        b_a = ExplanationBatch(vals_a, feature_names=["f0", "f1"], evaluated_mask=mask_a)

        vals_b = np.array([[0.0, 2.0]])
        mask_b = np.array([[False, True]])  # only f1 evaluated
        b_b = ExplanationBatch(vals_b, feature_names=["f0", "f1"], evaluated_mask=mask_b)

        report = audit_consistency([b_a, b_b])

        assert report.metrics["unavailable_comparisons_count"] == 1
        assert report.metrics["mean_rbo"] is None
        assert report.metrics["mean_top_k_jaccard"] is None
        assert report.metrics["mean_spearman"] is None

    def test_tied_attribution_magnitudes_handled_deterministically(self) -> None:
        """Tied attribution magnitudes are resolved deterministically by feature name."""
        # Explainer A: f0=2.0, f1=2.0 (tied). By name tie-break: f0, f1
        vals_a = np.array([[2.0, 2.0]])
        b_a = ExplanationBatch(vals_a, feature_names=["f0", "f1"])
        b_b = ExplanationBatch(vals_a, feature_names=["f0", "f1"])

        report = audit_consistency([b_a, b_b])
        assert report.metrics["mean_rbo"] == pytest.approx(1.0)
        assert report.metrics["top_1_dominance_agreement"] == 1.0

    def test_mismatched_instance_counts_raises_error(self) -> None:
        """Mismatched instance counts between batches raises ShapeMismatchError."""
        b_a = ExplanationBatch(np.ones((5, 2)))
        b_b = ExplanationBatch(np.ones((3, 2)))

        with pytest.raises(ShapeMismatchError, match="Instance count mismatch"):
            audit_consistency([b_a, b_b])

    def test_mismatched_target_classes_raises_error(self) -> None:
        """Mismatched target classes raise ValidationError."""
        b_a = ExplanationBatch(np.ones((2, 2)), target_class=0)
        b_b = ExplanationBatch(np.ones((2, 2)), target_class=1)

        with pytest.raises(ValidationError, match="Target class mismatch"):
            audit_consistency([b_a, b_b])

    def test_input_immutability_preserved(self) -> None:
        """audit_consistency does not mutate inputs."""
        b_a = ExplanationBatch(np.array([[1.0, 2.0]]))
        b_b = ExplanationBatch(np.array([[2.0, 1.0]]))

        _ = audit_consistency([b_a, b_b])

        assert b_a.values.flags.writeable is False
        assert b_b.values.flags.writeable is False

    def test_invalid_input_types_raise_validation_error(self) -> None:
        """Invalid inputs (single batch or non-ExplanationBatch) raise ValidationError."""
        with pytest.raises(ValidationError, match="requires at least 2"):
            audit_coverage_batch = ExplanationBatch(np.ones((2, 2)))
            audit_consistency([audit_coverage_batch])  # Only 1 batch

        with pytest.raises(ValidationError, match="is not an ExplanationBatch"):
            audit_consistency([audit_coverage_batch, "invalid_batch"])  # type: ignore[list-item]

    @pytest.mark.parametrize(
        "bad_top_k",
        [-1, 0, np.int64(0), 2.5, 2.0, True, False, np.bool_(True), np.bool_(False), "2", None],
    )
    def test_invalid_top_k_raises_validation_error(self, bad_top_k) -> None:
        """Invalid top_k values (<=0, float, bool, np.bool_, non-numeric) raise ValidationError."""
        b_a = ExplanationBatch(np.array([[3.0, 2.0, 1.0]]))
        b_b = ExplanationBatch(np.array([[1.0, 2.0, 3.0]]))
        with pytest.raises(ValidationError, match="top_k"):
            audit_consistency([b_a, b_b], top_k=bad_top_k)

    @pytest.mark.parametrize(
        "bad_rbo_p",
        [0, 0.0, 1, 1.0, -0.1, 1.5, np.nan, np.inf, -np.inf, True, False, np.bool_(True), np.bool_(False), "0.9", None],
    )
    def test_invalid_rbo_p_raises_validation_error(self, bad_rbo_p) -> None:
        """Invalid rbo_p values (outside (0, 1), NaN, Inf, bool, non-numeric) raise ValidationError."""
        b_a = ExplanationBatch(np.array([[3.0, 2.0, 1.0]]))
        b_b = ExplanationBatch(np.array([[1.0, 2.0, 3.0]]))
        with pytest.raises(ValidationError, match="rbo_p"):
            audit_consistency([b_a, b_b], rbo_p=bad_rbo_p)

    def test_valid_numpy_scalar_parameters_accepted(self) -> None:
        """Valid NumPy integer top_k and NumPy float rbo_p scalars are accepted."""
        b_a = ExplanationBatch(np.array([[3.0, 2.0, 1.0]]), feature_names=["f0", "f1", "f2"])
        b_b = ExplanationBatch(np.array([[3.0, 1.0, 2.0]]), feature_names=["f0", "f1", "f2"])

        report = audit_consistency([b_a, b_b], top_k=np.int64(2), rbo_p=np.float64(0.85))
        assert report.is_assessed is True
        assert report.metrics["top_k"] == 2
        assert type(report.metrics["top_k"]) is int
        assert report.metrics["rbo_p"] == pytest.approx(0.85)
        assert type(report.metrics["rbo_p"]) is float

    def test_supported_sequence_inputs_and_invalid_batch_collections(self) -> None:
        """Supports list, tuple, and custom Sequence collections; rejects strings and unrelated objects."""
        from collections import UserList
        from collections.abc import Sequence

        class MinimalBatchSequence(Sequence):
            def __init__(self, items):
                self._items = items

            def __getitem__(self, index):
                return self._items[index]

            def __len__(self):
                return len(self._items)

        b_a = ExplanationBatch(np.array([[3.0, 2.0, 1.0]]), feature_names=["f0", "f1", "f2"], explainer_name="e1")
        b_b = ExplanationBatch(np.array([[3.0, 1.0, 2.0]]), feature_names=["f0", "f1", "f2"], explainer_name="e2")

        rep_list = audit_consistency([b_a, b_b], top_k=2)
        rep_tuple = audit_consistency((b_a, b_b), top_k=2)
        rep_userlist = audit_consistency(UserList([b_a, b_b]), top_k=2)
        rep_custom = audit_consistency(MinimalBatchSequence([b_a, b_b]), top_k=2)

        for rep in (rep_tuple, rep_userlist, rep_custom):
            assert rep.metrics["mean_rbo"] == pytest.approx(rep_list.metrics["mean_rbo"])
            assert rep.metrics["mean_top_k_jaccard"] == pytest.approx(rep_list.metrics["mean_top_k_jaccard"])
            assert rep.metrics["mean_spearman"] == pytest.approx(rep_list.metrics["mean_spearman"])

        # Strings, bytes, sets, dicts, single batch, scalars must raise ValidationError
        for bad_collection in ("ab", b"ab", bytearray(b"ab"), {b_a, b_b}, {"a": b_a, "b": b_b}, b_a, 42, None):
            with pytest.raises(ValidationError, match="requires at least 2"):
                audit_consistency(bad_collection)  # type: ignore[arg-type]

    def test_unassessed_when_no_valid_comparisons_or_top1_exist(self) -> None:
        """No pairwise comparisons, Kendall's W, or Top-1 assessments -> is_assessed=False."""
        # Case A: All entries masked out / non-finite in at least one explainer per instance
        b_a = ExplanationBatch(
            np.array([[np.nan, np.nan], [1.0, 2.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, True], [False, False]]),
            explainer_name="e1",
        )
        b_b = ExplanationBatch(
            np.array([[1.0, 2.0], [np.inf, -np.inf]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, True], [True, True]]),
            explainer_name="e2",
        )
        b_c = ExplanationBatch(
            np.array([[2.0, 1.0], [1.0, 3.0]]),
            feature_names=["f0", "f1"],
            explainer_name="e3",
        )

        # Pair (e1, e2): 0 common features on both instances
        rep_two = audit_consistency([b_a, b_b])
        assert rep_two.is_assessed is False
        assert rep_two.metrics["assessed_pairwise_comparisons"] == 0
        assert rep_two.metrics["assessable_top_1_instances"] == 0
        assert rep_two.metrics["mean_rbo"] is None
        assert rep_two.metrics["mean_top_k_jaccard"] is None
        assert rep_two.metrics["mean_spearman"] is None
        assert rep_two.metrics["kendalls_w"] is None
        assert rep_two.metrics["top_1_dominance_agreement"] is None
        assert any("Unavailable Pairwise Comparisons Observed" in f.title for f in rep_two.findings)

        # 3-explainer case where all batches are completely empty -> Kendall's W also None -> is_assessed=False
        empty_a = ExplanationBatch(np.zeros((1, 2)), feature_names=["f0", "f1"], evaluated_mask=np.array([[False, False]]), explainer_name="ea")
        empty_b = ExplanationBatch(np.zeros((1, 2)), feature_names=["f0", "f1"], evaluated_mask=np.array([[False, False]]), explainer_name="eb")
        empty_c = ExplanationBatch(np.zeros((1, 2)), feature_names=["f0", "f1"], evaluated_mask=np.array([[False, False]]), explainer_name="ec")
        rep_three_empty = audit_consistency([empty_a, empty_b, empty_c])
        assert rep_three_empty.is_assessed is False
        assert rep_three_empty.metrics["kendalls_w"] is None

    def test_partial_or_zero_valued_assessments_retain_is_assessed_true(self) -> None:
        """Zero-valued Top-1 agreement or partial valid comparisons retain is_assessed=True."""
        # Case A: Disjoint evaluated features -> pairwise metrics None, but top_1_dominance_agreement == 0.0
        disjoint_a = ExplanationBatch(
            np.array([[1.0, 0.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, False]]),
        )
        disjoint_b = ExplanationBatch(
            np.array([[0.0, 2.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[False, True]]),
        )
        rep_disjoint = audit_consistency([disjoint_a, disjoint_b])
        assert rep_disjoint.is_assessed is True
        assert rep_disjoint.metrics["mean_rbo"] is None
        assert rep_disjoint.metrics["top_1_dominance_agreement"] == 0.0

        # Case B: Instance 0 has no common features; Instance 1 has valid common features -> is_assessed=True
        partial_a = ExplanationBatch(
            np.array([[0.0, 0.0], [5.0, 1.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[False, False], [True, True]]),
        )
        partial_b = ExplanationBatch(
            np.array([[1.0, 2.0], [1.0, 5.0]]),
            feature_names=["f0", "f1"],
            evaluated_mask=np.array([[True, True], [True, True]]),
        )
        rep_partial = audit_consistency([partial_a, partial_b])
        assert rep_partial.is_assessed is True
        assert rep_partial.metrics["unavailable_comparisons_count"] == 1
        assert rep_partial.metrics["assessed_pairwise_comparisons"] == 1
        assert rep_partial.metrics["top_1_dominance_agreement"] == 0.0

    def test_metadata_preserves_custom_keys_and_protects_canonical_fields(self) -> None:
        """User metadata cannot overwrite canonical fields; custom keys are retained."""
        b_a = ExplanationBatch(
            np.array([[3.0, 2.0, 1.0]]),
            feature_names=["f0", "f1", "f2"],
            explainer_name="shap",
            target_class=2,
        )
        b_b = ExplanationBatch(
            np.array([[3.0, 1.0, 2.0]]),
            feature_names=["f0", "f1", "f2"],
            explainer_name="lime",
            target_class=2,
        )
        user_meta = {
            "n_batches": 99,
            "explainer_names": ["spoofed"],
            "target_class": 0,
            "custom_tag": "cons-check",
            "owner": "qa",
        }
        original_copy = dict(user_meta)

        report = audit_consistency([b_a, b_b], metadata=user_meta)

        assert report.metadata["n_batches"] == 2
        assert report.metadata["explainer_names"] == ["shap", "lime"]
        assert report.metadata["target_class"] == 2
        assert report.metadata["custom_tag"] == "cons-check"
        assert report.metadata["owner"] == "qa"
        assert user_meta == original_copy

    def test_target_class_consistency_matrix(self) -> None:
        """Allow None+non-None target classes with resolution; reject conflicting non-None classes."""
        vals_a = np.array([[3.0, 2.0, 1.0]])
        vals_b = np.array([[3.0, 1.0, 2.0]])
        vals_c = np.array([[2.0, 3.0, 1.0]])
        fnames = ["f0", "f1", "f2"]

        # Both None -> allowed, resolved target_class is None
        rep_none = audit_consistency([
            ExplanationBatch(vals_a, feature_names=fnames, explainer_name="e1", target_class=None),
            ExplanationBatch(vals_b, feature_names=fnames, explainer_name="e2", target_class=None),
        ])
        assert rep_none.metadata["target_class"] is None

        # Same non-None -> allowed, resolved target_class is 1
        rep_same = audit_consistency([
            ExplanationBatch(vals_a, feature_names=fnames, explainer_name="e1", target_class=1),
            ExplanationBatch(vals_b, feature_names=fnames, explainer_name="e2", target_class=1),
        ])
        assert rep_same.metadata["target_class"] == 1

        # One None and one specified (both orders) -> allowed, resolves to specified class
        rep_none_first = audit_consistency([
            ExplanationBatch(vals_a, feature_names=fnames, explainer_name="e1", target_class=None),
            ExplanationBatch(vals_b, feature_names=fnames, explainer_name="e2", target_class=1),
        ])
        assert rep_none_first.metadata["target_class"] == 1

        rep_none_second = audit_consistency([
            ExplanationBatch(vals_a, feature_names=fnames, explainer_name="e1", target_class=1),
            ExplanationBatch(vals_b, feature_names=fnames, explainer_name="e2", target_class=None),
        ])
        assert rep_none_second.metadata["target_class"] == 1

        # Mixed 3-batch with None + 2 + None -> resolves to 2
        rep_three_mixed = audit_consistency([
            ExplanationBatch(vals_a, feature_names=fnames, explainer_name="e1", target_class=None),
            ExplanationBatch(vals_b, feature_names=fnames, explainer_name="e2", target_class=2),
            ExplanationBatch(vals_c, feature_names=fnames, explainer_name="e3", target_class=None),
        ])
        assert rep_three_mixed.metadata["target_class"] == 2

        # Conflicting non-None target classes (even after an initial None batch) -> ValidationError
        with pytest.raises(ValidationError, match="Target class mismatch"):
            audit_consistency([
                ExplanationBatch(vals_a, feature_names=fnames, explainer_name="e1", target_class=None),
                ExplanationBatch(vals_b, feature_names=fnames, explainer_name="e2", target_class=0),
                ExplanationBatch(vals_c, feature_names=fnames, explainer_name="e3", target_class=1),
            ])

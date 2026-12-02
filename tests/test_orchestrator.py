"""Comprehensive unit and integration tests for the unified Auditor orchestrator."""

import functools
import inspect
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

import xai_auditor
from xai_auditor import (
    AuditFailure,
    AuditReport,
    AuditRunResult,
    Auditor,
    ExplanationBatch,
    ShapeMismatchError,
    ValidationError,
    audit_consistency,
    audit_coverage,
    audit_drift,
    audit_fidelity,
    audit_manipulation,
    audit_stability,
)


@pytest.fixture
def classification_fixture():
    """Real sklearn LogisticRegression + deterministic linear SHAP-like explainer + ExplanationBatches."""
    rng = np.random.default_rng(42)
    X_bg = rng.normal(0.0, 1.0, size=(40, 4))
    weights = np.array([2.5, -1.5, 0.8, 0.2])
    logits = X_bg @ weights
    y_bg = (logits > 0.0).astype(int)

    model = LogisticRegression(random_state=42).fit(X_bg, y_bg)
    feature_names = ["f0", "f1", "f2", "f3"]

    X_eval = rng.normal(0.0, 1.0, size=(8, 4))
    X_comp = rng.normal(1.2, 1.4, size=(12, 4))

    coef = model.coef_[0]
    bg_mean = np.mean(X_bg, axis=0)

    def linear_explainer(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return (arr - bg_mean) * coef

    def alt_explainer(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return (arr - bg_mean) * (coef * 1.1)

    batch_eval = ExplanationBatch(
        linear_explainer(X_eval),
        feature_names=feature_names,
        explainer_name="linear_shap",
    )
    batch_alt = ExplanationBatch(
        alt_explainer(X_eval),
        feature_names=feature_names,
        explainer_name="alt_linear",
    )
    batch_comp = ExplanationBatch(
        linear_explainer(X_comp),
        feature_names=feature_names,
        explainer_name="linear_shap",
    )

    return {
        "model": model,
        "explainer": linear_explainer,
        "X_bg": X_bg,
        "X_eval": X_eval,
        "batch": batch_eval,
        "batches": [batch_eval, batch_alt],
        "comparison_batch": batch_comp,
    }


class TestAuditorOrchestrator:
    """Test suite for unified Auditor orchestration."""

    def test_run_all_six_audits_integration(self, classification_fixture) -> None:
        """Running all six audits through Auditor succeeds and preserves each AuditReport verbatim."""
        fx = classification_fixture
        auditor = Auditor()

        config = {
            "fidelity": {"k_steps": 3, "samples_per_step": 10},
            "stability": {"n_perturbations": 4, "n_runs": 3, "random_state": 7},
            "manipulation": {"n_candidates": 15, "max_accepted": 2, "random_state": 7},
            "drift": {"n_bins": 4},
        }

        result = auditor.run(
            audits="all",
            batch=fx["batch"],
            batches=fx["batches"],
            comparison_batch=fx["comparison_batch"],
            model=fx["model"],
            explainer=fx["explainer"],
            background_data=fx["X_bg"],
            evaluation_data=fx["X_eval"],
            config=config,
        )

        assert isinstance(result, AuditRunResult)
        assert result.all_succeeded is True
        assert result.partial_success is False
        assert result.requested_audits == Auditor.AVAILABLE_AUDITS
        assert result.completed_audits == Auditor.AVAILABLE_AUDITS
        assert result.failed_audits == ()
        assert result.unexecuted_audits == ()
        assert set(result.reports.keys()) == set(Auditor.AVAILABLE_AUDITS)
        assert result.failures == {}
        assert all(result.statuses[d] == "completed" for d in Auditor.AVAILABLE_AUDITS)
        assert not hasattr(result, "score")
        assert not hasattr(result, "overall_score")

        # Verify verbatim preservation against direct standalone calls
        direct_cov = audit_coverage(fx["batch"])
        direct_con = audit_consistency(fx["batches"])
        direct_fid = audit_fidelity(
            fx["batch"], fx["model"], fx["X_bg"], evaluation_data=fx["X_eval"], k_steps=3, samples_per_step=10
        )
        direct_stab = audit_stability(
            fx["batch"], fx["model"], fx["explainer"], fx["X_bg"],
            evaluation_data=fx["X_eval"], n_perturbations=4, n_runs=3, random_state=7
        )
        direct_man = audit_manipulation(
            fx["batch"], fx["model"], fx["explainer"], fx["X_bg"],
            evaluation_data=fx["X_eval"], n_candidates=15, max_accepted=2, random_state=7
        )
        direct_drift = audit_drift(fx["batch"], fx["comparison_batch"], n_bins=4)

        assert result.get_report("coverage") == direct_cov
        assert result.get_report("consistency") == direct_con
        assert result.get_report("fidelity") == direct_fid
        assert result.get_report("stability") == direct_stab
        assert result.get_report("manipulation") == direct_man
        assert result.get_report("drift") == direct_drift

    @pytest.mark.parametrize(
        "audit_name",
        ["coverage", "consistency", "fidelity", "stability", "manipulation", "drift"],
    )
    def test_run_each_auditor_individually(self, classification_fixture, audit_name: str) -> None:
        """Each of the six audits can be executed individually via string or sequence selection."""
        fx = classification_fixture
        auditor = Auditor()

        res = auditor.run(
            audit_name,
            batch=fx["batch"],
            batches=fx["batches"],
            comparison_batch=fx["comparison_batch"],
            model=fx["model"],
            explainer=fx["explainer"],
            background_data=fx["X_bg"],
            evaluation_data=fx["X_eval"],
            config={
                "fidelity": {"k_steps": 2, "samples_per_step": 5},
                "stability": {"n_perturbations": 2, "n_runs": 2, "random_state": 1},
                "manipulation": {"n_candidates": 10, "max_accepted": 2, "random_state": 1},
                "drift": {"n_bins": 4},
            },
        )

        assert res.all_succeeded is True
        assert res.partial_success is False
        assert res.requested_audits == (audit_name,)
        assert res.completed_audits == (audit_name,)
        assert res.failed_audits == ()
        assert res.unexecuted_audits == ()
        assert len(res.not_requested_audits) == 5
        assert audit_name not in res.not_requested_audits
        assert res.statuses[audit_name] == "completed"
        for other in Auditor.AVAILABLE_AUDITS:
            if other != audit_name:
                assert res.statuses[other] == "not_requested"
                assert other in res.not_requested_audits
                assert other not in res.unexecuted_audits
        assert isinstance(res.reports[audit_name], AuditReport)
        assert res.reports[audit_name].dimension == audit_name

    def test_run_combinations_and_irrelevant_params_ignored(self, classification_fixture) -> None:
        """Subsets run cleanly and irrelevant inputs or unselected config sections do not fail."""
        fx = classification_fixture
        auditor = Auditor(
            audits=["coverage", "drift"],
            config={
                "drift": {"n_bins": 4},
                # Config for unselected audit should not interfere
                "fidelity": {"k_steps": 99},
            },
        )

        # Pass irrelevant/invalid-for-other-audits objects (model="unused", batches=None)
        res = auditor.run(
            batch=fx["batch"],
            comparison_batch=fx["comparison_batch"],
            model="not_used_by_coverage_or_drift",
            explainer="not_used",
        )

        assert res.all_succeeded is True
        assert res.partial_success is False
        assert res.requested_audits == ("coverage", "drift")
        assert res.completed_audits == ("coverage", "drift")
        assert res.unexecuted_audits == ()
        assert res.not_requested_audits == ("consistency", "fidelity", "stability", "manipulation")
        for dim in ("consistency", "fidelity", "stability", "manipulation"):
            assert res.statuses[dim] == "not_requested"
        assert res.reports["drift"].metrics["n_bins"] == 4

    def test_explicit_reference_batch_and_parameter_routing_regression(self) -> None:
        """Verify explicit reference_batch for drift and regression parameter routing (y, task, metadata)."""
        rng = np.random.default_rng(10)
        X_bg = rng.normal(0.0, 1.0, size=(30, 3))
        y_bg = 2.0 * X_bg[:, 0] - 1.0 * X_bg[:, 1] + 0.1 * rng.normal(size=30)
        reg = Ridge(alpha=1.0).fit(X_bg, y_bg)
        fnames = ["a", "b", "c"]

        def reg_explainer(X: np.ndarray) -> np.ndarray:
            arr = np.asarray(X, dtype=np.float64)
            return (arr - np.mean(X_bg, axis=0)) * reg.coef_

        X_eval = rng.normal(0.0, 1.0, size=(6, 3))
        batch_eval = ExplanationBatch(reg_explainer(X_eval), feature_names=fnames)
        ref_custom = ExplanationBatch(reg_explainer(X_bg[:15]), feature_names=fnames)
        comp_custom = ExplanationBatch(reg_explainer(X_bg[15:]), feature_names=fnames)

        auditor = Auditor(metadata={"suite": "reg_test"})
        res = auditor.run(
            audits=["manipulation", "drift"],
            batch=batch_eval,
            reference_batch=ref_custom,
            comparison_batch=comp_custom,
            model=reg,
            explainer=reg_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            y=y_bg,
            task="regression",
            random_state=123,
            config={
                "manipulation": {"n_candidates": 10, "max_accepted": 2, "metadata": {"step": "man"}},
                "drift": {"n_bins": 5},
            },
        )

        assert res.all_succeeded is True
        man_rep = res.reports["manipulation"]
        drift_rep = res.reports["drift"]
        assert man_rep.metrics["task_type"] == "regression"
        assert man_rep.metadata["suite"] == "reg_test"
        assert man_rep.metadata["step"] == "man"
        assert drift_rep.metadata["suite"] == "reg_test"
        assert drift_rep.metrics["reference_samples"] == 15
        assert drift_rep.metrics["comparison_samples"] == 15
        assert drift_rep.metrics["n_bins"] == 5

    def test_missing_required_inputs_recorded_as_failures_and_partial_completion(self, classification_fixture) -> None:
        """Missing required inputs fail explicitly via ValidationError while independent audits complete."""
        fx = classification_fixture
        auditor = Auditor()

        # Only batch is supplied -> coverage succeeds, all other 5 fail cleanly with ValidationError
        res = auditor.run(batch=fx["batch"])

        assert res.all_succeeded is False
        assert res.partial_success is True
        assert res.completed_audits == ("coverage",)
        assert res.failed_audits == ("consistency", "fidelity", "stability", "manipulation", "drift")
        assert res.unexecuted_audits == ()
        assert "coverage" in res.reports
        for dim in ("consistency", "fidelity", "stability", "manipulation", "drift"):
            assert dim not in res.reports
            failure = res.get_failure(dim)
            assert isinstance(failure, AuditFailure)
            assert failure.dimension == dim
            assert failure.error_type == "ValidationError"
            assert isinstance(failure.exception, ValidationError)
            assert res.statuses[dim] == "failed"

    def test_invalid_per_audit_config_parameter_recorded_as_failure(self, classification_fixture) -> None:
        """Unknown parameter in per-audit config fails that audit transparently without breaking others."""
        fx = classification_fixture
        auditor = Auditor()

        res = auditor.run(
            audits=["coverage", "drift"],
            batch=fx["batch"],
            comparison_batch=fx["comparison_batch"],
            config={"drift": {"nonexistent_param": 42}},
        )

        assert res.partial_success is True
        assert res.completed_audits == ("coverage",)
        assert res.failed_audits == ("drift",)
        failure = res.get_failure("drift")
        assert failure is not None
        assert failure.error_type == "ValidationError"
        assert "nonexistent_param" in failure.message
        assert isinstance(failure.exception, ValidationError)

    def test_invalid_audit_selections_and_orchestrator_config_raise_validation_error(self) -> None:
        """Invalid selection names, empty selections, or malformed orchestrator config raise ValidationError."""
        with pytest.raises(ValidationError, match="Unknown audit"):
            Auditor(audits="nonexistent")

        with pytest.raises(ValidationError, match="Unknown audit"):
            Auditor().run(audits=["coverage", "bogus_audit"])

        with pytest.raises(ValidationError, match="cannot be empty"):
            Auditor().run(audits=[])

        with pytest.raises(ValidationError, match="string audit name"):
            Auditor().run(audits=[123])  # type: ignore[list-item]

        with pytest.raises(ValidationError, match="must be None, 'all'"):
            Auditor().run(audits=42)  # type: ignore[arg-type]

        with pytest.raises(ValidationError, match="Unknown audit dimension"):
            Auditor(config={"bogus": {"k": 1}})

        with pytest.raises(ValidationError, match="must be a mapping"):
            Auditor().run(audits=["coverage"], config="invalid")  # type: ignore[arg-type]

        with pytest.raises(ValidationError, match="must be a bool"):
            Auditor(fail_fast="yes")  # type: ignore[arg-type]

    def test_exception_transparency_and_fail_fast_unexecuted_status(self, classification_fixture, monkeypatch) -> None:
        """Original runtime exceptions remain accessible and fail_fast marks remaining audits unexecuted."""
        fx = classification_fixture
        sentinel_exc = RuntimeError("exploding fidelity model")

        def broken_fidelity(**kwargs):
            raise sentinel_exc

        monkeypatch.setattr("xai_auditor.orchestrator.audit_fidelity", broken_fidelity)

        # Default continue-on-error mode: coverage & drift succeed, fidelity fails with exact exception
        res_cont = Auditor().run(
            audits=["coverage", "fidelity", "drift"],
            batch=fx["batch"],
            comparison_batch=fx["comparison_batch"],
            model=fx["model"],
            background_data=fx["X_bg"],
            evaluation_data=fx["X_eval"],
        )
        assert res_cont.partial_success is True
        assert res_cont.completed_audits == ("coverage", "drift")
        assert res_cont.failed_audits == ("fidelity",)
        assert res_cont.unexecuted_audits == ()
        assert res_cont.not_requested_audits == ("consistency", "stability", "manipulation")
        for dim in ("consistency", "stability", "manipulation"):
            assert res_cont.statuses[dim] == "not_requested"
        fail_rec = res_cont.get_failure("fidelity")
        assert fail_rec is not None
        assert fail_rec.error_type == "RuntimeError"
        assert fail_rec.message == "exploding fidelity model"
        assert fail_rec.exception is sentinel_exc

        # fail_fast=True: coverage succeeds, fidelity fails, drift is aborted and marked unexecuted;
        # unselected audits are marked not_requested (not unexecuted).
        res_fast = Auditor(fail_fast=True).run(
            audits=["coverage", "fidelity", "drift"],
            batch=fx["batch"],
            comparison_batch=fx["comparison_batch"],
            model=fx["model"],
            background_data=fx["X_bg"],
            evaluation_data=fx["X_eval"],
        )
        assert res_fast.all_succeeded is False
        assert res_fast.partial_success is True
        assert res_fast.completed_audits == ("coverage",)
        assert res_fast.failed_audits == ("fidelity",)
        assert res_fast.unexecuted_audits == ("drift",)
        assert res_fast.statuses["coverage"] == "completed"
        assert res_fast.statuses["fidelity"] == "failed"
        assert res_fast.statuses["drift"] == "unexecuted"
        for dim in ("consistency", "stability", "manipulation"):
            assert res_fast.statuses[dim] == "not_requested"
            assert dim not in res_fast.unexecuted_audits

    def test_shape_mismatch_propagated_into_failure_record(self, classification_fixture) -> None:
        """ShapeMismatchError from underlying auditors is captured cleanly with original exception."""
        fx = classification_fixture
        wrong_comp = ExplanationBatch(np.ones((5, 2)), feature_names=["x", "y"])

        res = Auditor().run(
            audits=["coverage", "drift"],
            batch=fx["batch"],
            comparison_batch=wrong_comp,
        )

        assert res.partial_success is True
        assert res.completed_audits == ("coverage",)
        assert res.failed_audits == ("drift",)
        failure = res.get_failure("drift")
        assert failure is not None
        assert failure.error_type == "ShapeMismatchError"
        assert isinstance(failure.exception, ShapeMismatchError)

    def test_public_exports_and_standalone_signatures_preserved(self) -> None:
        """All six standalone functions keep exact signatures and no legacy AuditSuite/BaseAuditor exist."""
        assert hasattr(xai_auditor, "Auditor")
        assert not hasattr(xai_auditor, "AuditSuite")
        assert not hasattr(xai_auditor, "BaseAuditor")
        assert xai_auditor.__version__ == "1.0.0"

        assert list(inspect.signature(audit_coverage).parameters.keys()) == [
            "batch", "zero_threshold", "metadata"
        ]
        assert list(inspect.signature(audit_consistency).parameters.keys()) == [
            "batches", "top_k", "rbo_p", "metadata"
        ]
        assert list(inspect.signature(audit_fidelity).parameters.keys()) == [
            "batch", "model", "background_data", "k_steps", "samples_per_step",
            "target_class", "evaluation_data", "random_state", "metadata", "kwargs",
        ]
        assert list(inspect.signature(audit_stability).parameters.keys()) == [
            "batch", "model", "explainer", "background_data", "perturbation_radius",
            "n_perturbations", "n_runs", "random_state", "evaluation_data",
            "target_class", "categorical_features", "metadata", "kwargs",
        ]
        assert list(inspect.signature(audit_manipulation).parameters.keys()) == [
            "batch", "model", "explainer", "background_data", "n_candidates",
            "max_accepted", "perturbation_radius", "target_class", "evaluation_data",
            "y", "task", "rbo_p", "zero_threshold", "categorical_features",
            "random_state", "metadata", "kwargs",
        ]
        assert list(inspect.signature(audit_drift).parameters.keys()) == [
            "reference_batch", "comparison_batch", "n_bins", "eps", "min_samples",
            "zero_threshold", "metadata",
        ]

    def test_status_properties_matrix_and_unassessed_report_counts_as_completed(self, classification_fixture) -> None:
        """Verify all_succeeded and partial_success across fail-fast zero-completed and is_assessed=False cases."""
        fx = classification_fixture

        # Case 1: fail_fast=True where the VERY FIRST audit fails -> 0 completed -> partial_success=False
        res_first_fail = Auditor(fail_fast=True).run(
            audits=["drift", "coverage"],
            batch=fx["batch"],
            # comparison_batch omitted -> drift fails first, coverage is skipped (unexecuted)
        )
        assert res_first_fail.completed_audits == ()
        assert res_first_fail.failed_audits == ("drift",)
        assert res_first_fail.unexecuted_audits == ("coverage",)
        assert res_first_fail.statuses["drift"] == "failed"
        assert res_first_fail.statuses["coverage"] == "unexecuted"
        assert res_first_fail.statuses["fidelity"] == "not_requested"
        assert res_first_fail.all_succeeded is False
        assert res_first_fail.partial_success is False

        # Case 2: fail_fast=True where 1 completes, 1 fails, 1 is unexecuted -> partial_success=True
        res_mid_fail = Auditor(fail_fast=True).run(
            audits=["coverage", "drift", "consistency"],
            batch=fx["batch"],
            batches=fx["batches"],
            # comparison_batch omitted -> coverage completes, drift fails, consistency unexecuted
        )
        assert res_mid_fail.completed_audits == ("coverage",)
        assert res_mid_fail.failed_audits == ("drift",)
        assert res_mid_fail.unexecuted_audits == ("consistency",)
        assert res_mid_fail.all_succeeded is False
        assert res_mid_fail.partial_success is True

        # Case 3: An audit returning AuditReport(is_assessed=False) counts as 'completed'
        sparse_vals = np.full((3, 4), np.nan)
        sparse_batch = ExplanationBatch(sparse_vals, feature_names=["f0", "f1", "f2", "f3"])
        res_unassessed = Auditor().run(
            audits=["drift"],
            reference_batch=sparse_batch,
            comparison_batch=fx["comparison_batch"],
        )
        assert res_unassessed.statuses["drift"] == "completed"
        assert res_unassessed.completed_audits == ("drift",)
        assert res_unassessed.failed_audits == ()
        assert res_unassessed.unexecuted_audits == ()
        assert res_unassessed.all_succeeded is True
        assert res_unassessed.partial_success is False
        drift_report = res_unassessed.get_report("drift")
        assert drift_report is not None
        assert drift_report.is_assessed is False

    def test_reserved_metadata_cannot_be_overwritten_in_run_result_or_reports(self, classification_fixture) -> None:
        """Authoritative execution and audit-config metadata keys remain protected from user metadata."""
        fx = classification_fixture
        spoof_meta = {
            "fail_fast": True,
            "requested_audits": ("coverage",),
            "completed_audits": (),
            "statuses": {"coverage": "failed"},
            "k_steps": 999,
            "samples_per_step": 999,
            "n_bins": 999,
            "composite_scoring": "arbitrary",
            "n_batches": 999,
            "n_perturbations": 999,
            "task_type": "fake_task",
            "custom_tag": "preserved_shared",
        }

        res = Auditor(metadata=spoof_meta).run(
            audits=["consistency", "fidelity", "stability", "manipulation", "drift"],
            batch=fx["batch"],
            batches=fx["batches"],
            comparison_batch=fx["comparison_batch"],
            model=fx["model"],
            explainer=fx["explainer"],
            background_data=fx["X_bg"],
            evaluation_data=fx["X_eval"],
            fail_fast=False,
            config={
                "consistency": {"metadata": {"n_batches": 777, "dim_tag": "con_ok"}},
                "fidelity": {"k_steps": 3, "samples_per_step": 8, "metadata": {"k_steps": 888}},
                "stability": {"n_perturbations": 3, "n_runs": 2, "random_state": 5},
                "manipulation": {"n_candidates": 10, "max_accepted": 2, "random_state": 5},
                "drift": {"n_bins": 4, "metadata": {"n_bins": 555}},
            },
        )

        assert res.all_succeeded is True
        # AuditRunResult authoritative metadata protected
        assert res.metadata["fail_fast"] is False
        assert res.metadata["requested_audits"] == (
            "consistency", "fidelity", "stability", "manipulation", "drift"
        )
        assert "completed_audits" not in res.metadata
        assert "statuses" not in res.metadata
        assert res.metadata["custom_tag"] == "preserved_shared"

        # Individual AuditReport authoritative metadata protected while preserving custom keys
        con_rep = res.reports["consistency"]
        assert con_rep.metadata["n_batches"] == 2
        assert con_rep.metadata["dim_tag"] == "con_ok"
        assert con_rep.metadata["custom_tag"] == "preserved_shared"

        fid_rep = res.reports["fidelity"]
        assert fid_rep.metadata["k_steps"] == 3
        assert fid_rep.metadata["samples_per_step"] == 8
        assert fid_rep.metadata["custom_tag"] == "preserved_shared"

        stab_rep = res.reports["stability"]
        assert stab_rep.metadata["n_perturbations"] == 3
        assert stab_rep.metadata["n_runs"] == 2

        man_rep = res.reports["manipulation"]
        assert man_rep.metadata["task_type"] == "classification"

        drift_rep = res.reports["drift"]
        assert drift_rep.metadata["n_bins"] == 4
        assert drift_rep.metadata["composite_scoring"] == "deferred"

    def test_alias_normalization_overrides_and_conflict_detection(self, classification_fixture, monkeypatch) -> None:
        """Supported aliases normalize to canonical kwargs, override shared inputs, and reject conflicts."""
        fx = classification_fixture
        captured_kwargs = {}

        @functools.wraps(audit_fidelity)
        def spy_fidelity(**kwargs):
            captured_kwargs.update(kwargs)
            return audit_fidelity(**kwargs)

        monkeypatch.setattr("xai_auditor.orchestrator.audit_fidelity", spy_fidelity)

        alt_eval = fx["X_eval"][:4]
        alt_batch = ExplanationBatch(
            fx["explainer"](alt_eval),
            feature_names=["f0", "f1", "f2", "f3"],
        )

        # Alias 'X' in run_config should override shared evaluation_data AND default_config 'data'
        auditor = Auditor(config={"fidelity": {"data": fx["X_eval"], "k_steps": 2, "samples_per_step": 5}})
        res = auditor.run(
            audits=["fidelity"],
            batch=fx["batch"],
            model=fx["model"],
            background_data=fx["X_bg"],
            evaluation_data=fx["X_eval"],
            config={"fidelity": {"batch": alt_batch, "X": alt_eval}},
        )

        assert res.all_succeeded is True
        assert "X" not in captured_kwargs
        assert "data" not in captured_kwargs
        assert captured_kwargs["evaluation_data"] is alt_eval
        assert captured_kwargs["batch"] is alt_batch

        # Identical values supplied via both canonical name and alias do NOT conflict
        res_same = Auditor().run(
            audits=["fidelity"],
            batch=fx["batch"],
            model=fx["model"],
            background_data=fx["X_bg"],
            config={
                "fidelity": {
                    "evaluation_data": fx["X_eval"],
                    "X": fx["X_eval"].copy(),
                    "k_steps": 2,
                    "samples_per_step": 5,
                }
            },
        )
        assert res_same.all_succeeded is True

        # Conflicting aliases inside same config dict fail cleanly with ValidationError
        res_conflict = Auditor().run(
            audits=["coverage", "fidelity", "manipulation"],
            batch=fx["batch"],
            model=fx["model"],
            explainer=fx["explainer"],
            background_data=fx["X_bg"],
            config={
                "fidelity": {"X": fx["X_eval"], "data": alt_eval},
                "manipulation": {"y": np.zeros(40), "targets": np.ones(40)},
            },
        )
        assert res_conflict.partial_success is True
        assert res_conflict.completed_audits == ("coverage",)
        assert res_conflict.failed_audits == ("fidelity", "manipulation")
        fid_fail = res_conflict.get_failure("fidelity")
        man_fail = res_conflict.get_failure("manipulation")
        assert fid_fail is not None and isinstance(fid_fail.exception, ValidationError)
        assert "Conflicting configuration parameters" in fid_fail.message
        assert man_fail is not None and isinstance(man_fail.exception, ValidationError)
        assert "Conflicting configuration parameters" in man_fail.message

    def test_per_audit_overrides_for_all_shared_inputs_and_defaults_preserved(self, classification_fixture) -> None:
        """Per-audit config overrides win over shared inputs; omitted optionals keep native defaults."""
        fx = classification_fixture

        # Override shared evaluation_data, categorical_features, random_state, and target_class=None
        res = Auditor().run(
            audits=["stability", "drift"],
            batch=fx["batch"],
            comparison_batch=fx["comparison_batch"],
            model=fx["model"],
            explainer=fx["explainer"],
            background_data=fx["X_bg"],
            evaluation_data=np.zeros((2, 4)),  # wrong row count intentionally at shared level
            random_state=1,
            config={
                "stability": {
                    "evaluation_data": fx["X_eval"],
                    "n_perturbations": 2,
                    "n_runs": 2,
                    "random_state": 99,
                },
                "drift": {"n_bins": 4},
            },
        )
        assert res.all_succeeded is True
        assert res.reports["stability"].metadata["random_state"] == 99

        # Standalone defaults preserved when optional params omitted
        res_defaults = Auditor().run(
            audits=["fidelity"],
            batch=fx["batch"],
            model=fx["model"],
            background_data=fx["X_bg"],
            evaluation_data=fx["X_eval"],
        )
        direct_defaults = audit_fidelity(
            fx["batch"],
            fx["model"],
            fx["X_bg"],
            evaluation_data=fx["X_eval"],
        )
        assert res_defaults.all_succeeded is True
        assert res_defaults.reports["fidelity"] == direct_defaults
        assert res_defaults.reports["fidelity"].metadata["k_steps"] == 4
        assert res_defaults.reports["fidelity"].metadata["samples_per_step"] == 20

        # Override batches, reference_batch, comparison_batch, and background_data per audit
        res_multi_overrides = Auditor().run(
            audits=["consistency", "drift"],
            batch=fx["batch"],
            batches=[fx["batch"]],  # invalid (< 2 batches) at shared level, overridden below
            reference_batch=ExplanationBatch(np.ones((2, 2)), feature_names=["a", "b"]),  # overridden below
            comparison_batch=ExplanationBatch(np.ones((2, 2)), feature_names=["a", "b"]),  # overridden below
            config={
                "consistency": {"batches": fx["batches"]},
                "drift": {
                    "reference_batch": fx["batch"],
                    "comparison_batch": fx["comparison_batch"],
                    "n_bins": 4,
                },
            },
        )
        assert res_multi_overrides.all_succeeded is True
        assert res_multi_overrides.reports["drift"].metrics["n_bins"] == 4

    def test_per_audit_overrides_background_y_task_categorical_and_target_class_none(
        self, classification_fixture, monkeypatch
    ) -> None:
        """
        Verify per-audit overrides for background_data, y, task, categorical_features,
        and explicit target_class=None reach only the targeted audit and win over shared inputs.
        """
        fx = classification_fixture
        captured = {}

        @functools.wraps(audit_fidelity)
        def spy_fidelity(**kwargs):
            captured["fidelity"] = kwargs
            return AuditReport(dimension="fidelity", metrics={}, findings=[])

        @functools.wraps(audit_stability)
        def spy_stability(**kwargs):
            captured["stability"] = kwargs
            return AuditReport(dimension="stability", metrics={}, findings=[])

        @functools.wraps(audit_manipulation)
        def spy_manipulation(**kwargs):
            captured["manipulation"] = kwargs
            return AuditReport(dimension="manipulation", metrics={}, findings=[])

        monkeypatch.setattr("xai_auditor.orchestrator.audit_fidelity", spy_fidelity)
        monkeypatch.setattr("xai_auditor.orchestrator.audit_stability", spy_stability)
        monkeypatch.setattr("xai_auditor.orchestrator.audit_manipulation", spy_manipulation)

        shared_bg = fx["X_bg"]
        fid_bg = fx["X_bg"][:20]
        man_bg = fx["X_bg"][20:]
        shared_y = np.zeros(len(shared_bg))
        man_y = np.linspace(0.0, 1.0, len(man_bg))

        res = Auditor().run(
            audits=["fidelity", "stability", "manipulation"],
            batch=fx["batch"],
            model=fx["model"],
            explainer=fx["explainer"],
            background_data=shared_bg,
            evaluation_data=fx["X_eval"],
            y=shared_y,
            task="classification",
            categorical_features=[1],
            target_class=1,
            config={
                "fidelity": {
                    "background_data": fid_bg,
                    "target_class": None,
                },
                "stability": {
                    "categorical_features": [0, 2],
                },
                "manipulation": {
                    "background_data": man_bg,
                    "y": man_y,
                    "task": "regression",
                    "categorical_features": ["f3"],
                    "target_class": None,
                },
            },
        )

        assert res.all_succeeded is True
        # fidelity received overridden background_data and explicit target_class=None
        assert captured["fidelity"]["background_data"] is fid_bg
        assert "target_class" in captured["fidelity"]
        assert captured["fidelity"]["target_class"] is None

        # stability kept shared background_data and target_class=1, while overriding categorical_features
        assert captured["stability"]["background_data"] is shared_bg
        assert captured["stability"]["target_class"] == 1
        assert captured["stability"]["categorical_features"] == [0, 2]

        # manipulation received its own overrides without affecting stability or fidelity
        assert captured["manipulation"]["background_data"] is man_bg
        assert captured["manipulation"]["y"] is man_y
        assert captured["manipulation"]["task"] == "regression"
        assert captured["manipulation"]["categorical_features"] == ["f3"]
        assert "target_class" in captured["manipulation"]
        assert captured["manipulation"]["target_class"] is None

    def test_per_audit_overrides_real_execution_background_y_task_categorical_and_target_class_none(
        self, classification_fixture
    ) -> None:
        """Real-auditor check confirming overrides recover from invalid shared arguments per dimension."""
        fx = classification_fixture

        # Shared invalid background_data (0 rows) and invalid target_class=99 are overridden for fidelity,
        # while invalid shared categorical_features is overridden for stability.
        res = Auditor().run(
            audits=["fidelity", "stability"],
            batch=fx["batch"],
            model=fx["model"],
            explainer=fx["explainer"],
            background_data=np.empty((0, 4)),  # invalid if not overridden
            evaluation_data=fx["X_eval"],
            target_class=99,  # out-of-range if not overridden to None
            categorical_features=["nonexistent_col"],  # invalid if not overridden
            config={
                "fidelity": {
                    "background_data": fx["X_bg"],
                    "target_class": None,
                    "k_steps": 2,
                    "samples_per_step": 5,
                },
                "stability": {
                    "background_data": fx["X_bg"],
                    "target_class": None,
                    "categorical_features": [0],
                    "n_perturbations": 2,
                    "n_runs": 2,
                    "random_state": 7,
                },
            },
        )
        assert res.all_succeeded is True
        # Binary classifier auto-resolves target_class=None to positive class 1 (overriding invalid 99)
        assert res.reports["fidelity"].metadata["target_class"] == 1
        assert res.reports["stability"].metadata["target_class"] is None
        assert "empirical_local_lipschitz_mean" in res.reports["stability"].metrics

        # Real regression override for manipulation: shared task="classification" & wrong-length y
        # are overridden per-audit to task="regression" & valid y.
        rng = np.random.default_rng(11)
        X_reg_bg = rng.normal(size=(25, 4))
        y_reg = 2.0 * X_reg_bg[:, 0] - X_reg_bg[:, 1]
        reg_model = Ridge(alpha=1.0).fit(X_reg_bg, y_reg)

        def reg_exp(X):
            arr = np.asarray(X, dtype=np.float64)
            return (arr - np.mean(X_reg_bg, axis=0)) * reg_model.coef_

        X_reg_eval = rng.normal(size=(5, 4))
        reg_batch = ExplanationBatch(reg_exp(X_reg_eval), feature_names=["f0", "f1", "f2", "f3"])

        res_man = Auditor().run(
            audits=["manipulation"],
            batch=reg_batch,
            model=reg_model,
            explainer=reg_exp,
            background_data=fx["X_bg"],
            evaluation_data=X_reg_eval,
            y=np.array([1.0]),  # invalid length if not overridden
            task="classification",
            target_class=1,
            config={
                "manipulation": {
                    "background_data": X_reg_bg,
                    "y": y_reg,
                    "task": "regression",
                    "target_class": None,
                    "n_candidates": 10,
                    "max_accepted": 2,
                    "random_state": 3,
                }
            },
        )
        assert res_man.all_succeeded is True
        assert res_man.reports["manipulation"].metrics["task_type"] == "regression"
        assert res_man.reports["manipulation"].metadata["target_class"] is None

    def test_unexpected_programming_errors_propagate_not_disguised(self, classification_fixture, monkeypatch) -> None:
        """Unexpected internal bugs (AttributeError, KeyError, ZeroDivisionError) propagate cleanly."""
        fx = classification_fixture

        def buggy_coverage(**kwargs):
            raise ZeroDivisionError("internal division bug")

        monkeypatch.setattr("xai_auditor.orchestrator.audit_coverage", buggy_coverage)

        with pytest.raises(ZeroDivisionError, match="internal division bug"):
            Auditor().run(audits=["coverage"], batch=fx["batch"])

        def buggy_attr_fidelity(**kwargs):
            raise AttributeError("unexpected attribute bug")

        monkeypatch.setattr("xai_auditor.orchestrator.audit_fidelity", buggy_attr_fidelity)

        with pytest.raises(AttributeError, match="unexpected attribute bug"):
            Auditor().run(
                audits=["fidelity"],
                batch=fx["batch"],
                model=fx["model"],
                background_data=fx["X_bg"],
                evaluation_data=fx["X_eval"],
            )


"""Unit and integration tests for the simplified method-based reporting API."""

import copy
import json
import math
from pathlib import Path
import re
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import xai_auditor
import xai_auditor.results as results_pkg
from xai_auditor import (
    AuditFailure,
    AuditReport,
    AuditRunResult,
    Auditor,
    ExplanationBatch,
    Finding,
    Severity,
    ValidationError,
    audit_consistency,
    audit_coverage,
    audit_drift,
    audit_manipulation,
    audit_stability,
)


def _make_mixed_run_result() -> AuditRunResult:
    """Construct a combined AuditRunResult containing all 5 presentation states."""
    cov_batch = ExplanationBatch(
        np.array([[0.8, -0.2, 0.1], [0.5, 0.0, -0.4], [0.2, 0.3, 0.6]]),
        feature_names=["f0", "f1", "f2"],
        explainer_name="shap",
    )
    cov_report = audit_coverage(cov_batch)

    sparse_ref = ExplanationBatch(
        np.full((3, 3), np.nan),
        feature_names=["f0", "f1", "f2"],
    )
    comp_batch = ExplanationBatch(
        np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.4], [0.3, 0.4, 0.2]]),
        feature_names=["f0", "f1", "f2"],
    )
    drift_unassessed = audit_drift(sparse_ref, comp_batch)
    assert drift_unassessed.is_assessed is False

    exc = ValidationError("Missing model for fidelity evaluation.")
    fidelity_failure = AuditFailure(
        dimension="fidelity",
        error_type="ValidationError",
        message=str(exc),
        exception=exc,
    )

    return AuditRunResult(
        reports={
            "coverage": cov_report,
            "drift": drift_unassessed,
        },
        failures={"fidelity": fidelity_failure},
        requested_audits=("coverage", "drift", "fidelity", "stability"),
        completed_audits=("coverage", "drift"),
        failed_audits=("fidelity",),
        unexecuted_audits=("stability",),
        statuses={
            "coverage": "completed",
            "drift": "completed",
            "fidelity": "failed",
            "stability": "unexecuted",
            "consistency": "not_requested",
            "manipulation": "not_requested",
        },
        metadata={
            "fail_fast": True,
            "requested_audits": ("coverage", "drift", "fidelity", "stability"),
        },
    )


class TestReportingPublicAPI:
    """Verify simplified method-based public API and removal of obsolete exports."""

    def test_obsolete_standalone_reporting_functions_not_exported(self) -> None:
        obsolete_names = (
            "format_console_report",
            "format_json_report",
            "format_html_report",
            "to_json_dict",
            "save_report",
        )
        for name in obsolete_names:
            assert not hasattr(xai_auditor, name), f"xai_auditor should not export {name}"
            assert not hasattr(results_pkg, name), f"xai_auditor.results should not export {name}"
            assert name not in xai_auditor.__all__
            assert name not in results_pkg.__all__

        assert not hasattr(xai_auditor, "AuditSuite")
        assert not hasattr(xai_auditor, "BaseAuditor")

    def test_reporting_methods_present_on_audit_run_result_and_audit_report(self) -> None:
        for cls in (AuditRunResult, AuditReport):
            assert callable(getattr(cls, "to_html", None))
            assert callable(getattr(cls, "to_json", None))
            assert callable(getattr(cls, "to_file", None))
            assert "__str__" in cls.__dict__


class TestTerminalRepresentation:
    """Tests for print(result) / str(result) via __str__()."""

    def test_str_for_mixed_run_result_distinguishes_all_five_states(self, capsys) -> None:
        mixed = _make_mixed_run_result()
        print(mixed)
        text = capsys.readouterr().out

        assert "COMBINED AUDIT RUN REPORT" in text
        assert "All Succeeded     : False" in text
        assert "Partial Success   : True" in text
        assert "1 assessed, 1 unassessed" in text
        assert "coverage        : COMPLETED (ASSESSED)" in text
        assert "drift           : COMPLETED (UNASSESSED)" in text
        assert "fidelity        : FAILED" in text
        assert "stability       : UNEXECUTED (FAIL-FAST SKIPPED)" in text
        assert "consistency     : NOT REQUESTED" in text
        assert "manipulation    : NOT REQUESTED" in text
        assert "[ValidationError] Missing model for fidelity evaluation." in text
        assert "UNEXECUTED REQUESTED AUDITS (SKIPPED DUE TO FAIL-FAST)" in text
        assert "NOT REQUESTED AUDITS" in text
        assert "trust_score" not in text.lower()

    def test_str_for_individual_audit_report_assessed_unassessed_and_empty(self) -> None:
        batch = ExplanationBatch(np.array([[1.0, -0.5], [0.2, 0.8]]), feature_names=["a", "b"])
        cov_rep = audit_coverage(batch)

        text_ok = str(cov_rep)
        assert "COVERAGE AUDIT REPORT" in text_ok
        assert "COMPLETED (ASSESSED)" in text_ok
        assert "feature_coverage_ratio" in text_ok
        assert "trust_score" not in text_ok.lower()

        unassessed = AuditReport(
            dimension="drift",
            metrics={"mean_psi": None, "assessable_features_count": 0},
            findings=[
                Finding(
                    dimension="drift",
                    severity=Severity.INFO,
                    title="Insufficient Observations",
                    description="Not enough finite observations.",
                    details={"min_samples": 10},
                )
            ],
            is_assessed=False,
            score=None,
        )
        text_unassessed = str(unassessed)
        assert "COMPLETED (UNASSESSED)" in text_unassessed
        assert "is_assessed=False" in text_unassessed

        empty_rep = AuditReport(dimension="coverage", metrics={}, findings=[], is_assessed=True)
        text_empty = str(empty_rep)
        assert "Dimension         : coverage" in text_empty
        assert "(none recorded)" in text_empty


class TestJsonSerialization:
    """Tests for result.to_json(), non-finite -> null, types, and non-mutation."""

    def test_nonfinite_python_and_numpy_values_serialize_to_null_recursively(self) -> None:
        arr_with_nonfinite = np.array([1.25, np.nan, np.inf, -np.inf], dtype=np.float64)
        arr_2d = np.array([[np.nan, np.float32(np.inf)], [np.float32(-np.inf), 2.5]], dtype=np.float64)

        report = AuditReport(
            dimension="stability",
            metrics={
                "py_nan": float("nan"),
                "py_pos_inf": float("inf"),
                "py_neg_inf": float("-inf"),
                "np_f64_nan": np.float64(np.nan),
                "np_f32_nan": np.float32(np.nan),
                "np_f64_pos_inf": np.float64(np.inf),
                "np_f32_pos_inf": np.float32(np.inf),
                "np_f64_neg_inf": np.float64(-np.inf),
                "np_f32_neg_inf": np.float32(-np.inf),
                "np_int": np.int64(7),
                "np_bool": np.bool_(True),
                "finite_float": 0.25,
                "np_arr_1d": arr_with_nonfinite,
                "np_arr_2d": arr_2d,
                "tuple_nonfinite": (1.0, float("nan"), np.float64(np.inf), np.float32(-np.inf)),
                "list_nonfinite": [float("-inf"), {"nested": np.nan}, (np.inf, 3.0)],
                "nested_dict": {
                    "a": {"b": [np.float64(np.nan), float("inf"), np.float64(-np.inf), 42]},
                },
                "set_vals": {"b", "a"},
                "path_val": Path("/tmp/audit.json"),
                "none_val": None,
            },
            findings=[
                Finding(
                    dimension="stability",
                    severity=Severity.HIGH,
                    title="Infinite Lipschitz",
                    description="Zero-distance nonzero-shift observed.",
                    metric_name="empirical_local_lipschitz_max",
                    metric_value=math.inf,
                    details={"raw_flag": np.bool_(False), "bad_val": np.float64(-np.inf)},
                )
            ],
            is_assessed=True,
            score=float("nan"),
            metadata={"seed": np.int32(42), "limit": float("inf")},
        )

        # Keep snapshot to verify non-mutation
        arr_snapshot = arr_with_nonfinite.copy()
        orig_score = report.score
        orig_metric_nan = report.metrics["py_nan"]
        orig_nested_dict = copy.deepcopy(report.metrics["nested_dict"])

        raw_json = report.to_json()
        # Verify strict RFC 8259 JSON (no bare NaN / Infinity tokens)
        assert re.search(r'(?<!")\b(NaN|Infinity|-Infinity)\b(?!")', raw_json) is None

        parsed = json.loads(raw_json)
        assert parsed["report_type"] == "audit_report"
        assert parsed["package"] == "xai-auditor"
        assert parsed["version"] == "1.0.0"
        assert parsed["dimension"] == "stability"
        assert parsed["score"] is None

        m = parsed["metrics"]
        assert m["py_nan"] is None
        assert m["py_pos_inf"] is None
        assert m["py_neg_inf"] is None
        assert m["np_f64_nan"] is None
        assert m["np_f32_nan"] is None
        assert m["np_f64_pos_inf"] is None
        assert m["np_f32_pos_inf"] is None
        assert m["np_f64_neg_inf"] is None
        assert m["np_f32_neg_inf"] is None
        assert m["np_int"] == 7
        assert m["np_bool"] is True
        assert m["finite_float"] == 0.25
        assert m["np_arr_1d"] == [1.25, None, None, None]
        assert m["np_arr_2d"] == [[None, None], [None, 2.5]]
        assert m["tuple_nonfinite"] == [1.0, None, None, None]
        assert m["list_nonfinite"] == [None, {"nested": None}, [None, 3.0]]
        assert m["nested_dict"] == {"a": {"b": [None, None, None, 42]}}
        assert m["set_vals"] == ["a", "b"]
        assert m["path_val"] == "/tmp/audit.json"
        assert m["none_val"] is None

        assert parsed["findings"][0]["severity"] == "HIGH"
        assert parsed["findings"][0]["metric_value"] is None
        assert parsed["findings"][0]["details"] == {"raw_flag": False, "bad_val": None}
        assert parsed["metadata"] == {"seed": 42, "limit": None}

        # Original AuditReport and its mutable containers must be untouched
        assert math.isnan(orig_score) and math.isnan(report.score)  # type: ignore[arg-type]
        assert math.isnan(orig_metric_nan) and math.isnan(report.metrics["py_nan"])
        assert np.array_equal(report.metrics["np_arr_1d"], arr_snapshot, equal_nan=True)
        assert math.isnan(report.metrics["nested_dict"]["a"]["b"][0])
        assert math.isinf(report.metrics["nested_dict"]["a"]["b"][1])
        assert report.metrics["nested_dict"]["a"]["b"][3] == orig_nested_dict["a"]["b"][3]

    def test_combined_run_result_to_json_preserves_summary_statuses_failures_and_does_not_mutate(self) -> None:
        mixed = _make_mixed_run_result()
        before_statuses = dict(mixed.statuses)
        before_cov_metrics = copy.deepcopy(mixed.reports["coverage"].metrics)

        raw_json = mixed.to_json()
        parsed = json.loads(raw_json)

        assert parsed["report_type"] == "audit_run_result"
        assert "trust_score" not in parsed
        assert "overall_score" not in parsed
        assert parsed["summary"] == {
            "all_succeeded": False,
            "partial_success": True,
            "requested_count": 4,
            "completed_count": 2,
            "assessed_count": 1,
            "unassessed_count": 1,
            "failed_count": 1,
            "unexecuted_count": 1,
            "not_requested_count": 2,
        }
        assert parsed["assessed_audits"] == ["coverage"]
        assert parsed["unassessed_audits"] == ["drift"]
        assert parsed["failed_audits"] == ["fidelity"]
        assert parsed["unexecuted_audits"] == ["stability"]
        assert parsed["not_requested_audits"] == ["consistency", "manipulation"]
        assert parsed["reports"]["drift"]["is_assessed"] is False
        assert parsed["failures"]["fidelity"]["error_type"] == "ValidationError"
        assert parsed["failures"]["fidelity"]["exception"]["type"] == "ValidationError"
        assert "Missing model" in parsed["failures"]["fidelity"]["message"]

        # Non-mutation check
        assert mixed.statuses == before_statuses
        assert mixed.reports["coverage"].metrics == before_cov_metrics


class TestHtmlReporting:
    """Tests for result.to_html() offline readiness, disclosures, and escaping."""

    def test_to_html_is_standalone_offline_and_discloses_all_states(self) -> None:
        mixed = _make_mixed_run_result()
        html_doc = mixed.to_html()

        assert html_doc.startswith("<!DOCTYPE html>")
        assert '<html lang="en">' in html_doc
        assert "<style>" in html_doc
        assert "@media print" in html_doc
        assert "<script" not in html_doc.lower()
        assert "<link" not in html_doc.lower()
        assert "@import" not in html_doc.lower()
        assert "http://" not in html_doc.lower()
        assert "https://" not in html_doc.lower()
        assert "cdn" not in html_doc.lower()

        assert "Completed (Assessed)" in html_doc
        assert "Completed (Unassessed)" in html_doc
        assert "Failed" in html_doc
        assert "Unexecuted (Fail-Fast)" in html_doc
        assert "Not Requested" in html_doc
        assert "trust_score" not in html_doc.lower()

    def test_to_html_escapes_xss_in_all_user_controlled_fields(self) -> None:
        xss_payload = '<script>alert("xss")</script><img src=x onerror=alert(1)> & "quote"'
        rep = AuditReport(
            dimension=xss_payload,
            metrics={"bad<key>": xss_payload},
            findings=[
                Finding(
                    dimension="coverage",
                    severity=Severity.CRITICAL,
                    title=xss_payload,
                    description=xss_payload,
                    metric_name="m<1>",
                    metric_value=1.0,
                    details={"k": xss_payload},
                )
            ],
            is_assessed=False,
            metadata={"owner": xss_payload},
        )
        run_res = AuditRunResult(
            reports={"coverage": rep},
            failures={
                "drift": AuditFailure(
                    dimension="drift",
                    error_type="ValidationError",
                    message=xss_payload,
                    exception=ValidationError(xss_payload),
                )
            },
            requested_audits=("coverage", "drift"),
            completed_audits=("coverage",),
            failed_audits=("drift",),
            unexecuted_audits=(),
            statuses={
                "coverage": "completed",
                "drift": "failed",
                "consistency": "not_requested",
                "fidelity": "not_requested",
                "stability": "not_requested",
                "manipulation": "not_requested",
            },
            metadata={"note": xss_payload},
        )

        for rendered in (
            rep.to_html(title=xss_payload),
            run_res.to_html(title=xss_payload),
        ):
            assert "<script>" not in rendered
            assert "<img " not in rendered
            assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in rendered
            assert "&lt;img src=x onerror=alert(1)&gt;" in rendered


class TestFileExportAndIntegration:
    """Tests for result.to_file(path) and end-to-end Auditor workflow."""

    def test_to_file_infers_html_htm_and_json_and_returns_path(self, tmp_path: Path) -> None:
        mixed = _make_mixed_run_result()

        html_out = mixed.to_file(tmp_path / "report.html")
        htm_out = mixed.to_file(str(tmp_path / "report.htm"))
        json_out = mixed.to_file(tmp_path / "report.json")
        upper_json = mixed.to_file(tmp_path / "REPORT.JSON")

        assert isinstance(html_out, Path)
        assert isinstance(htm_out, Path)
        assert isinstance(json_out, Path)
        assert html_out.read_text(encoding="utf-8") == mixed.to_html()
        assert htm_out.read_text(encoding="utf-8") == mixed.to_html()
        assert json.loads(json_out.read_text(encoding="utf-8")) == json.loads(mixed.to_json())
        assert json.loads(upper_json.read_text(encoding="utf-8")) == json.loads(mixed.to_json())

        # Individual AuditReport.to_file also works consistently
        cov_rep = mixed.get_report("coverage")
        assert cov_rep is not None
        single_json = cov_rep.to_file(tmp_path / "single.json")
        assert json.loads(single_json.read_text(encoding="utf-8"))["dimension"] == "coverage"

        # Verify no extra files or asset directories were created
        created_names = sorted(p.name for p in tmp_path.iterdir())
        assert created_names == ["REPORT.JSON", "report.htm", "report.html", "report.json", "single.json"]

    def test_to_file_rejects_unsupported_extensions_without_creating_files_or_dirs(self, tmp_path: Path) -> None:
        mixed = _make_mixed_run_result()

        for bad_name in ("report.txt", "report.pdf", "report.csv", "report_no_ext"):
            bad_path = tmp_path / "uncreated_dir" / bad_name
            with pytest.raises(ValueError, match="Unsupported report file extension"):
                mixed.to_file(bad_path)
            assert not bad_path.exists()
            assert not bad_path.parent.exists()

        with pytest.raises(ValueError, match="empty"):
            mixed.to_file("")

        with pytest.raises(ValueError, match="directory"):
            mixed.to_file(tmp_path)

        with pytest.raises(ValueError, match="indent must be a non-negative integer"):
            mixed.to_json(indent=-1)

    def test_end_to_end_auditor_workflow_with_new_reporting_api(self, tmp_path: Path, capsys) -> None:
        rng = np.random.default_rng(123)
        X_bg = rng.normal(size=(30, 3))
        y_bg = (X_bg[:, 0] - 0.5 * X_bg[:, 1] > 0).astype(int)
        clf = LogisticRegression(random_state=123).fit(X_bg, y_bg)
        X_eval = rng.normal(size=(6, 3))
        X_comp = rng.normal(0.5, 1.2, size=(10, 3))

        def lin_exp(X):
            arr = np.asarray(X, dtype=np.float64)
            return (arr - np.mean(X_bg, axis=0)) * clf.coef_[0]

        b_eval = ExplanationBatch(lin_exp(X_eval), feature_names=["a", "b", "c"], explainer_name="lin")
        b_comp = ExplanationBatch(lin_exp(X_comp), feature_names=["a", "b", "c"], explainer_name="lin")

        result = Auditor().run(
            audits=["coverage", "fidelity", "drift"],
            batch=b_eval,
            comparison_batch=b_comp,
            model=clf,
            background_data=X_bg,
            evaluation_data=X_eval,
            config={"fidelity": {"k_steps": 2, "samples_per_step": 5}, "drift": {"n_bins": 4}},
        )
        assert result.all_succeeded is True

        print(result)
        terminal_out = capsys.readouterr().out
        assert "coverage" in terminal_out and "fidelity" in terminal_out and "drift" in terminal_out

        html_out = result.to_html()
        json_out = result.to_json()
        assert "<!DOCTYPE html>" in html_out
        assert re.search(r"aopc_deletion", html_out) is not None
        parsed = json.loads(json_out)
        assert parsed["summary"]["all_succeeded"] is True
        assert set(parsed["reports"].keys()) == {"coverage", "fidelity", "drift"}

        saved_html = result.to_file(tmp_path / "auditor.html")
        saved_json = result.to_file(tmp_path / "auditor.json")
        assert saved_html.read_text(encoding="utf-8") == html_out
        assert saved_json.read_text(encoding="utf-8") == json_out

    def test_unassessed_and_zero_valued_audits_propagate_cleanly_to_all_report_formats(self) -> None:
        """Real unassessed reports (coverage, consistency, stability, manipulation) & zero-valued assessed report render consistently."""
        # 1. Unassessed reports from each newly-aligned auditor
        cov_unassessed = audit_coverage(
            ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"], evaluated_mask=np.array([[False, False]]))
        )
        con_unassessed = audit_consistency([
            ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"], evaluated_mask=np.array([[False, False]])),
            ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"], evaluated_mask=np.array([[True, True]])),
        ])
        stab_unassessed = audit_stability(
            batch=ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"]),
            model=None,
            explainer=lambda x: np.array([[1.0, 2.0]] * len(x)),
            background_data=np.array([[5.0, 5.0], [5.0, 5.0]]),
            evaluation_data=np.array([[5.0, 5.0]]),
            n_perturbations=2,
            n_runs=1,
            random_state=42,
        )
        manip_unassessed = audit_manipulation(
            batch=ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["f0", "f1"]),
            model=lambda x: np.column_stack([np.full(len(x), 0.5), np.full(len(x), 0.5)]),
            explainer=lambda x: np.array([[1.0, 2.0]] * len(x)),
            background_data=np.array([[5.0, 5.0], [5.0, 5.0]]),
            evaluation_data=np.array([[5.0, 5.0]]),
            random_state=42,
        )

        # 2. Genuine zero-valued assessed report (equal non-zero -> gini=0.0, degeneracy=0.0)
        cov_zero_assessed = audit_coverage(
            ExplanationBatch(np.array([[1.0, 1.0]]), feature_names=["f0", "f1"])
        )

        for rep in (cov_unassessed, con_unassessed, stab_unassessed, manip_unassessed):
            assert rep.is_assessed is False
            text = str(rep)
            assert "COMPLETED (UNASSESSED)" in text
            assert "is_assessed=False" in text
            parsed = json.loads(rep.to_json())
            assert parsed["is_assessed"] is False
            assert parsed["assessment_status"] == "unassessed"
            html_out = rep.to_html()
            assert "Completed (Unassessed)" in html_out
            assert "Unassessed Dimension" in html_out

        assert cov_zero_assessed.is_assessed is True
        assert cov_zero_assessed.metrics["gini_coefficient"] == 0.0
        assert "COMPLETED (ASSESSED)" in str(cov_zero_assessed)
        parsed_zero = json.loads(cov_zero_assessed.to_json())
        assert parsed_zero["is_assessed"] is True
        assert parsed_zero["assessment_status"] == "assessed"
        assert "Completed (Assessed)" in cov_zero_assessed.to_html()

        # 3. Combined AuditRunResult mixes assessed and unassessed cleanly
        combined = AuditRunResult(
            reports={
                "coverage": cov_zero_assessed,
                "consistency": con_unassessed,
                "stability": stab_unassessed,
                "manipulation": manip_unassessed,
            },
            failures={},
            requested_audits=("coverage", "consistency", "stability", "manipulation"),
            completed_audits=("coverage", "consistency", "stability", "manipulation"),
            failed_audits=(),
            unexecuted_audits=(),
            statuses={
                "coverage": "completed",
                "consistency": "completed",
                "stability": "completed",
                "manipulation": "completed",
                "fidelity": "not_requested",
                "drift": "not_requested",
            },
        )
        text_combined = str(combined)
        assert "1 assessed, 3 unassessed" in text_combined
        assert "coverage        : COMPLETED (ASSESSED)" in text_combined
        assert "consistency     : COMPLETED (UNASSESSED)" in text_combined
        assert "stability       : COMPLETED (UNASSESSED)" in text_combined
        assert "manipulation    : COMPLETED (UNASSESSED)" in text_combined

        parsed_combined = json.loads(combined.to_json())
        assert parsed_combined["summary"]["assessed_count"] == 1
        assert parsed_combined["summary"]["unassessed_count"] == 3
        assert parsed_combined["assessed_audits"] == ["coverage"]
        assert parsed_combined["unassessed_audits"] == ["consistency", "stability", "manipulation"]

        html_combined = combined.to_html()
        assert "Completed (Assessed)" in html_combined
        assert "Completed (Unassessed)" in html_combined
        assert "Completed but unassessed (3):" in html_combined


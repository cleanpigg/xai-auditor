"""End-to-end integration tests for xai-auditor v1.0.0 workflows."""

import copy
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import pytest
import shap
from sklearn.linear_model import LogisticRegression

import xai_auditor
from xai_auditor import (
    AuditFailure,
    AuditReport,
    AuditRunResult,
    Auditor,
    ExplanationBatch,
    Finding,
    Severity,
    ValidationError,
    from_lime,
    from_shap,
)


def _strict_json_loads(payload: str):
    """Parse JSON while strictly rejecting non-standard NaN/Infinity constants."""

    def _reject_nonfinite(token: str):
        raise ValueError(f"Non-standard JSON constant encountered: {token}")

    return json.loads(payload, parse_constant=_reject_nonfinite)


def _assert_self_contained_html(html_text: str) -> None:
    """Verify HTML5 structure and absence of external network dependencies."""
    assert html_text.lstrip().startswith("<!DOCTYPE html>")
    assert "<html" in html_text
    assert "</html>" in html_text
    assert "<style>" in html_text
    assert "</style>" in html_text
    lowered = html_text.lower()
    assert "http://" not in lowered
    assert "https://" not in lowered
    assert "<script" not in lowered
    assert "<link" not in lowered
    assert "@import" not in lowered


class TestEndToEndShapIntegration:
    """End-to-end tests: shap.Explanation -> from_shap -> Auditor -> reporting."""

    def test_binary_shap_workflow_all_six_audits_and_reporting(self, tmp_path: Path) -> None:
        """Full 2D/binary SHAP workflow from ingestion through JSON/HTML/file reporting."""
        rng = np.random.default_rng(42)
        feature_names = ["age", "income", "utilization", "tenure"]
        X_bg = rng.normal(0.0, 1.0, size=(32, 4))
        weights = np.array([2.2, -1.6, 0.9, 0.3])
        y_bg = ((X_bg @ weights) > 0.0).astype(int)
        model = LogisticRegression(random_state=42).fit(X_bg, y_bg)

        X_eval = rng.normal(0.0, 1.0, size=(6, 4))
        X_comp = rng.normal(0.9, 1.3, size=(12, 4))

        def positive_proba(X: np.ndarray) -> np.ndarray:
            return model.predict_proba(np.asarray(X, dtype=np.float64))[:, 1]

        shap_explainer = shap.Explainer(
            positive_proba,
            X_bg,
            feature_names=feature_names,
            seed=42,
        )
        shap_eval = shap_explainer(X_eval)
        shap_comp = shap_explainer(X_comp)
        assert isinstance(shap_eval, shap.Explanation)
        assert shap_eval.values.ndim == 2

        batch_eval = from_shap(shap_eval)
        batch_comp = from_shap(shap_comp)

        assert isinstance(batch_eval, ExplanationBatch)
        assert batch_eval.explainer_name == "shap"
        assert batch_eval.feature_names == tuple(feature_names)
        assert batch_eval.n_instances == 6
        assert batch_eval.n_features == 4
        assert batch_eval.target_class is None
        assert batch_eval.evaluated_mask is None
        np.testing.assert_allclose(batch_eval.values, shap_eval.values)

        # Secondary batch for cross-method consistency comparison
        alt_explainer = lambda X: positive_proba(X)[:, None] * np.array([1.0, -0.8, 0.4, 0.1])
        batch_alt = ExplanationBatch(
            alt_explainer(X_eval),
            feature_names=feature_names,
            explainer_name="linear_surrogate",
        )

        # Callable wrapper returning shap.Explanation for stability & manipulation
        def shap_batch_callable(X: np.ndarray) -> shap.Explanation:
            return shap_explainer(np.asarray(X, dtype=np.float64))

        run_result = Auditor().run(
            audits="all",
            batch=batch_eval,
            batches=[batch_eval, batch_alt],
            comparison_batch=batch_comp,
            model=model,
            explainer=shap_batch_callable,
            background_data=X_bg,
            evaluation_data=X_eval,
            metadata={"workflow": "shap_binary_e2e"},
            config={
                "fidelity": {"k_steps": 3, "samples_per_step": 8, "random_state": 42},
                "stability": {"n_perturbations": 2, "n_runs": 2, "random_state": 42},
                "manipulation": {"n_candidates": 8, "max_accepted": 2, "random_state": 42},
                "drift": {"n_bins": 4, "min_samples": 4},
            },
        )

        assert isinstance(run_result, AuditRunResult)
        assert run_result.all_succeeded is True
        assert run_result.partial_success is False
        assert run_result.completed_audits == Auditor.AVAILABLE_AUDITS
        assert all(run_result.reports[d].is_assessed for d in Auditor.AVAILABLE_AUDITS)
        assert run_result.metadata["workflow"] == "shap_binary_e2e"
        assert run_result.reports["drift"].metadata["n_bins"] == 4
        assert run_result.reports["fidelity"].metadata["target_class"] == 1

        # Export to JSON, HTML, console string, and files
        json_text = run_result.to_json()
        parsed = _strict_json_loads(json_text)
        assert parsed["report_type"] == "audit_run_result"
        assert parsed["version"] == "1.0.0"
        assert parsed["summary"]["all_succeeded"] is True
        assert parsed["summary"]["assessed_count"] == 6
        assert parsed["metadata"]["workflow"] == "shap_binary_e2e"
        for dim in Auditor.AVAILABLE_AUDITS:
            assert dim in parsed["reports"]
            assert parsed["reports"][dim]["is_assessed"] is True

        html_text = run_result.to_html(title="SHAP Binary E2E Report")
        _assert_self_contained_html(html_text)
        assert "SHAP Binary E2E Report" in html_text
        for dim in Auditor.AVAILABLE_AUDITS:
            assert f"Dimension: {dim}" in html_text

        console_text = str(run_result)
        assert "COMBINED AUDIT RUN REPORT" in console_text
        for dim in Auditor.AVAILABLE_AUDITS:
            assert dim in console_text

        default_html_text = run_result.to_html()
        json_path = run_result.to_file(tmp_path / "shap_report.json")
        html_path = run_result.to_file(tmp_path / "shap_report.html")
        assert _strict_json_loads(json_path.read_text(encoding="utf-8")) == parsed
        assert html_path.read_text(encoding="utf-8") == default_html_text

    def test_multiclass_shap_workflow_with_explicit_target_class(self) -> None:
        """3D multiclass shap.Explanation -> from_shap(target_class=2) -> Auditor -> reporting."""
        rng = np.random.default_rng(7)
        feature_names = ["f0", "f1", "f2", "f3"]
        X_bg = rng.normal(0.0, 1.0, size=(30, 4))
        # Deterministic 3-class assignment
        logits = np.column_stack([
            -X_bg[:, 0],
            X_bg[:, 1],
            X_bg[:, 0] + X_bg[:, 2],
        ])
        y_bg = np.argmax(logits, axis=1)
        model = LogisticRegression(random_state=7).fit(X_bg, y_bg)

        X_eval = rng.normal(0.0, 1.0, size=(4, 4))
        X_comp = rng.normal(0.8, 1.1, size=(6, 4))

        shap_explainer = shap.Explainer(
            model.predict_proba,
            X_bg,
            feature_names=feature_names,
            seed=7,
        )
        exp_eval = shap_explainer(X_eval)
        exp_comp = shap_explainer(X_comp)
        assert exp_eval.values.ndim == 3
        assert exp_eval.values.shape[2] == 3

        # Missing target_class must fail explicitly
        with pytest.raises(ValidationError, match="Multiclass SHAP explanation"):
            from_shap(exp_eval)

        target_cls = 2
        batch_eval = from_shap(exp_eval, target_class=target_cls)
        batch_comp = from_shap(exp_comp, target_class=target_cls)
        batch_alt = ExplanationBatch(
            exp_eval.values[:, :, target_cls] * 0.9,
            feature_names=feature_names,
            explainer_name="scaled_shap",
            target_class=target_cls,
        )

        assert batch_eval.target_class == 2
        assert batch_eval.feature_names == tuple(feature_names)
        np.testing.assert_allclose(batch_eval.values, exp_eval.values[:, :, 2])

        # Explainer callable returning 3D SHAP array so stability/manipulation slice target_class=2
        def multiclass_shap_fn(X: np.ndarray) -> shap.Explanation:
            return shap_explainer(np.asarray(X, dtype=np.float64))

        run_result = Auditor().run(
            audits="all",
            batch=batch_eval,
            batches=[batch_eval, batch_alt],
            comparison_batch=batch_comp,
            model=model,
            explainer=multiclass_shap_fn,
            background_data=X_bg,
            evaluation_data=X_eval,
            target_class=target_cls,
            config={
                "fidelity": {"k_steps": 3, "samples_per_step": 6, "random_state": 7},
                "stability": {"n_perturbations": 2, "n_runs": 2, "random_state": 7},
                "manipulation": {"n_candidates": 6, "max_accepted": 2, "random_state": 7},
                "drift": {"n_bins": 3, "min_samples": 4},
            },
        )

        assert run_result.all_succeeded is True
        for dim in ("consistency", "fidelity", "stability", "manipulation", "drift"):
            assert run_result.reports[dim].metadata["target_class"] == 2

        parsed = _strict_json_loads(run_result.to_json())
        assert parsed["reports"]["fidelity"]["metadata"]["target_class"] == 2
        assert parsed["reports"]["consistency"]["metadata"]["target_class"] == 2
        assert parsed["reports"]["drift"]["metadata"]["target_class"] == 2
        html_text = run_result.to_html()
        _assert_self_contained_html(html_text)
        assert "target_class" in html_text


class TestEndToEndLimeIntegration:
    """End-to-end tests: LIME explanations -> from_lime -> Auditor -> reporting."""

    def test_sparse_binary_lime_workflow_all_six_audits(self) -> None:
        """Full sparse LIME workflow across coverage, consistency, fidelity, stability, manipulation, and drift."""
        rng = np.random.default_rng(101)
        feature_names = ["feat_a", "feat_b", "feat_c", "feat_d"]
        X_bg = rng.normal(0.0, 1.0, size=(36, 4))
        y_bg = ((2.0 * X_bg[:, 0] - 1.5 * X_bg[:, 1] + 0.5 * X_bg[:, 2]) > 0.0).astype(int)
        model = LogisticRegression(random_state=101).fit(X_bg, y_bg)

        lime_explainer = LimeTabularExplainer(
            X_bg,
            feature_names=feature_names,
            class_names=["class_0", "class_1"],
            random_state=101,
        )

        X_eval = rng.normal(0.0, 1.0, size=(3, 4))
        X_comp = rng.normal(1.0, 1.2, size=(5, 4))

        # Sparse LIME baseline (2 of 4 features per instance)
        eval_exps = [
            lime_explainer.explain_instance(row, model.predict_proba, num_features=2, labels=(1,), num_samples=100)
            for row in X_eval
        ]
        comp_exps = [
            lime_explainer.explain_instance(row, model.predict_proba, num_features=4, labels=(1,), num_samples=100)
            for row in X_comp
        ]

        batch_lime = from_lime(eval_exps, feature_names=feature_names, target_class=1)
        batch_lime_comp = from_lime(comp_exps, feature_names=feature_names, target_class=1)

        assert isinstance(batch_lime, ExplanationBatch)
        assert batch_lime.explainer_name == "lime"
        assert batch_lime.is_sparse is True
        assert batch_lime.target_class == 1
        assert batch_lime.evaluated_mask is not None
        assert np.all(batch_lime.evaluated_mask.sum(axis=1) == 2)

        # Compare sparse LIME batch against dense surrogate batch in consistency
        dense_batch = ExplanationBatch(
            np.tile([2.0, -1.5, 0.5, 0.1], (len(X_eval), 1)),
            feature_names=feature_names,
            explainer_name="dense_ref",
            target_class=1,
        )

        run_result = Auditor().run(
            audits="all",
            batch=batch_lime,
            batches=[batch_lime, dense_batch],
            comparison_batch=batch_lime_comp,
            model=model,
            explainer=lime_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            target_class=1,
            config={
                "fidelity": {"k_steps": 4, "samples_per_step": 6, "random_state": 101},
                "stability": {"n_perturbations": 2, "n_runs": 2, "random_state": 101},
                "manipulation": {"n_candidates": 6, "max_accepted": 2, "random_state": 101},
                "drift": {"n_bins": 3, "min_samples": 2},
            },
        )

        assert run_result.all_succeeded is True
        assert run_result.completed_audits == Auditor.AVAILABLE_AUDITS
        # Sparse LIME coverage evaluates only the 2 unmasked features per instance (6 of 12 total cells)
        assert run_result.reports["coverage"].metrics["total_evaluated_entries"] == 6
        assert run_result.reports["coverage"].metrics["per_instance_evaluated_count"] == [2, 2, 2]
        assert run_result.reports["coverage"].metrics["feature_coverage_ratio"] == pytest.approx(1.0)
        # Fidelity must cap executed steps to the 2 evaluated features per instance
        assert run_result.reports["fidelity"].metrics["k_steps"] == 2
        assert run_result.reports["stability"].is_assessed is True
        assert run_result.reports["drift"].is_assessed is True

        parsed = _strict_json_loads(run_result.to_json())
        assert parsed["summary"]["completed_count"] == 6
        assert parsed["reports"]["coverage"]["metrics"]["total_evaluated_entries"] == 6
        assert parsed["reports"]["fidelity"]["metadata"]["k_steps"] == 2

        html_text = run_result.to_html(title="LIME Sparse E2E Report")
        _assert_self_contained_html(html_text)
        assert "LIME Sparse E2E Report" in html_text

    def test_multiclass_lime_workflow_with_explicit_target_class(self) -> None:
        """Multiclass LIME explanations require explicit target_class and integrate end-to-end."""
        rng = np.random.default_rng(19)
        feature_names = ["x0", "x1", "x2", "x3"]
        X_bg = rng.normal(0.0, 1.0, size=(36, 4))
        logits = np.column_stack([
            -X_bg[:, 0] + 0.3 * X_bg[:, 1],
            X_bg[:, 1] - 0.2 * X_bg[:, 2],
            X_bg[:, 0] + X_bg[:, 2],
        ])
        y_bg = np.argmax(logits, axis=1)
        model = LogisticRegression(random_state=19).fit(X_bg, y_bg)

        lime_explainer = LimeTabularExplainer(
            X_bg,
            feature_names=feature_names,
            class_names=["c0", "c1", "c2"],
            random_state=19,
        )

        X_eval = rng.normal(0.0, 1.0, size=(3, 4))
        multiclass_exps = [
            lime_explainer.explain_instance(
                row, model.predict_proba, num_features=3, labels=(0, 1, 2), num_samples=100
            )
            for row in X_eval
        ]

        # Multiple labels present -> target_class=None must be rejected
        with pytest.raises(ValidationError, match="Multiclass LIME explanation"):
            from_lime(multiclass_exps, feature_names=feature_names)

        batch_c2 = from_lime(multiclass_exps, feature_names=feature_names, target_class=2)
        assert batch_c2.target_class == 2
        assert batch_c2.shape == (3, 4)
        assert batch_c2.is_sparse is True

        # Cross-method consistency against a multiclass SHAP batch for the same class 2
        shap_exp = shap.Explainer(model.predict_proba, X_bg, feature_names=feature_names, seed=19)(X_eval)
        shap_c2 = from_shap(shap_exp, target_class=2)

        run_result = Auditor().run(
            audits=["coverage", "consistency", "fidelity", "stability", "drift"],
            batch=batch_c2,
            batches=[batch_c2, shap_c2],
            comparison_batch=shap_c2,
            model=model,
            explainer=lime_explainer,
            background_data=X_bg,
            evaluation_data=X_eval,
            target_class=2,
            config={
                "fidelity": {"k_steps": 3, "samples_per_step": 6, "random_state": 19},
                "stability": {"n_perturbations": 2, "n_runs": 1, "random_state": 19},
                "drift": {"n_bins": 3, "min_samples": 2},
            },
        )

        assert run_result.all_succeeded is True
        assert run_result.reports["consistency"].metadata["target_class"] == 2
        assert run_result.reports["fidelity"].metadata["target_class"] == 2
        assert run_result.reports["stability"].metadata["target_class"] == 2
        assert run_result.reports["drift"].metadata["target_class"] == 2
        assert run_result.not_requested_audits == ("manipulation",)

        parsed = _strict_json_loads(run_result.to_json())
        assert parsed["not_requested_audits"] == ["manipulation"]
        assert parsed["reports"]["consistency"]["metadata"]["target_class"] == 2
        _assert_self_contained_html(run_result.to_html())


class TestCrossComponentReportingIntegration:
    """Verify JSON, HTML, file export, console summary, non-finite safety, and non-mutation."""

    def test_mixed_states_nonfinite_metrics_file_roundtrip_and_nonmutation(self, tmp_path: Path) -> None:
        """Mixed assessed, unassessed, failed, not_requested, and Inf/NaN values export safely without mutation."""
        # Reference batch contains evaluated NaN so coverage detects non-finite entries
        # and drift becomes unassessed when min_samples exceeds valid finite counts.
        batch = ExplanationBatch(
            np.array([
                [1.5, np.nan, 0.2],
                [np.nan, 0.8, 0.3],
            ]),
            feature_names=["f0", "f1", "f2"],
            explainer_name="shap",
            target_class=1,
        )
        comp_batch = ExplanationBatch(
            np.array([
                [0.9, 0.4, np.inf],
                [1.1, 0.5, 0.2],
            ]),
            feature_names=["f0", "f1", "f2"],
            explainer_name="shap",
            target_class=1,
        )

        # Construct a stochastic explainer whose repeated calls on unchanged inputs yield zero input distance
        # with nonzero attribution shift in stability -> produces genuine math.inf Lipschitz sensitivity!
        call_counter = [0]

        def jittering_explainer(X: np.ndarray) -> np.ndarray:
            call_counter[0] += 1
            return np.tile([float(call_counter[0]), 0.5, 0.1], (len(X), 1))

        # Constant background ensures zero-distance perturbations in stability -> math.inf ratio
        const_bg = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        eval_x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

        # Fail-fast=False with missing background_data for fidelity -> fidelity fails, others run
        # Run coverage, stability, drift, fidelity; leave consistency & manipulation unrequested
        # Wait: pass background_data ONLY to stability via config so fidelity still fails!
        clean_batch = ExplanationBatch(
            np.array([[1.0, 0.5, 0.2], [0.8, 0.4, 0.1]]),
            feature_names=["f0", "f1", "f2"],
            explainer_name="shap",
            target_class=1,
        )
        res_cov_drift = Auditor(fail_fast=False).run(
            audits=["coverage", "drift", "fidelity"],
            batch=batch,
            comparison_batch=comp_batch,
            metadata={"run_label": "mixed<script>&check"},
            config={"drift": {"min_samples": 5}},
        )

        # Also produce a real stability report with math.inf in metrics
        rep_stab_inf = Auditor().run(
            audits=["stability"],
            batch=clean_batch,
            explainer=jittering_explainer,
            background_data=const_bg,
            evaluation_data=eval_x,
            config={"stability": {"n_perturbations": 2, "n_runs": 2, "random_state": 42}},
        ).reports["stability"]
        assert math.isinf(rep_stab_inf.metrics["empirical_local_lipschitz_mean"])

        # Combine into an authentic AuditRunResult containing assessed, unassessed, Inf metrics, failed, and not_requested
        combined = AuditRunResult(
            reports={
                "coverage": res_cov_drift.reports["coverage"],
                "drift": res_cov_drift.reports["drift"],
                "stability": rep_stab_inf,
            },
            failures={"fidelity": res_cov_drift.failures["fidelity"]},
            requested_audits=("coverage", "drift", "stability", "fidelity"),
            completed_audits=("coverage", "drift", "stability"),
            failed_audits=("fidelity",),
            unexecuted_audits=(),
            statuses={
                "coverage": "completed",
                "consistency": "not_requested",
                "fidelity": "failed",
                "stability": "completed",
                "manipulation": "not_requested",
                "drift": "completed",
            },
            metadata={"run_label": "mixed<script>&check", "nan_meta": float("nan")},
        )

        # Deep snapshot before reporting calls
        snapshot_reports = copy.deepcopy(combined.reports)
        snapshot_statuses = copy.deepcopy(combined.statuses)
        snapshot_metadata = copy.deepcopy(combined.metadata)
        snapshot_failure_msg = combined.failures["fidelity"].message

        # Execute all reporting APIs
        json_str = combined.to_json()
        html_str = combined.to_html(title="Mixed & Non-Finite <Test>")
        default_html_str = combined.to_html()
        console_str = str(combined)
        out_json = combined.to_file(tmp_path / "out.json")
        out_html = combined.to_file(tmp_path / "out.html")
        out_htm = combined.to_file(tmp_path / "out.htm")

        # Verify strict RFC 8259 JSON (no bare NaN/Infinity tokens; non-finite values serialized to null)
        assert re.search(r":\s*-?(?:NaN|Infinity)\b", json_str) is None
        parsed = _strict_json_loads(json_str)
        assert parsed["summary"]["assessed_count"] == 2  # coverage + stability
        assert parsed["summary"]["unassessed_count"] == 1  # drift
        assert parsed["summary"]["failed_count"] == 1  # fidelity
        assert parsed["summary"]["not_requested_count"] == 2
        assert parsed["reports"]["coverage"]["is_assessed"] is True
        assert parsed["reports"]["drift"]["is_assessed"] is False
        assert parsed["reports"]["stability"]["metrics"]["empirical_local_lipschitz_mean"] is None
        assert parsed["metadata"]["nan_meta"] is None
        assert parsed["metadata"]["run_label"] == "mixed<script>&check"
        assert "fidelity" in parsed["failures"]

        # File round-trip checks
        assert _strict_json_loads(out_json.read_text(encoding="utf-8")) == parsed
        assert out_html.read_text(encoding="utf-8") == default_html_str
        assert out_htm.read_text(encoding="utf-8") == default_html_str

        # HTML self-containment & XSS escaping checks
        _assert_self_contained_html(html_str)
        assert "mixed&lt;script&gt;&amp;check" in html_str
        assert "Mixed &amp; Non-Finite &lt;Test&gt;" in html_str
        for dim in ("coverage", "drift", "stability", "fidelity", "consistency", "manipulation"):
            assert dim in html_str
            assert dim in console_str

        assert "COMPLETED (ASSESSED)" in console_str
        assert "COMPLETED (UNASSESSED)" in console_str
        assert "FAILED" in console_str
        assert "NOT REQUESTED" in console_str

        # Non-mutation verification: original Inf/NaN values & structures remain untouched
        assert math.isinf(combined.reports["stability"].metrics["empirical_local_lipschitz_mean"])
        assert math.isnan(combined.metadata["nan_meta"])
        assert combined.statuses == snapshot_statuses
        assert combined.failures["fidelity"].message == snapshot_failure_msg
        assert combined.reports["coverage"].metrics == snapshot_reports["coverage"].metrics
        assert combined.reports["drift"].metrics == snapshot_reports["drift"].metrics
        assert snapshot_metadata["run_label"] == combined.metadata["run_label"]


class TestPublicExportsAndCLIIntegration:
    """Verify public exports, package metadata, and CLI end-to-end execution."""

    def test_documented_public_imports_and_version(self) -> None:
        assert xai_auditor.__version__ == "1.0.0"
        for symbol in xai_auditor.__all__:
            assert hasattr(xai_auditor, symbol), f"Missing public export: {symbol}"

        assert isinstance(AuditReport("coverage", {}, []), AuditReport)
        assert Severity.HIGH.value == "HIGH"
        assert isinstance(Finding("coverage", Severity.INFO, "t", "d"), Finding)
        assert isinstance(AuditFailure("coverage", "Err", "msg", RuntimeError("msg")), AuditFailure)

    def test_cli_end_to_end_json_and_html_report(self, tmp_path: Path) -> None:
        ref_csv = tmp_path / "ref.csv"
        comp_csv = tmp_path / "comp.csv"
        ref_rows = "\n".join(f"{0.1 * i:.2f},{0.2 * i:.2f},{0.3 * i:.2f}" for i in range(1, 7))
        comp_rows = "\n".join(f"{1.0 + 0.1 * i:.2f},{1.2 + 0.2 * i:.2f},{1.4 + 0.3 * i:.2f}" for i in range(1, 7))
        ref_csv.write_text(f"f0,f1,f2\n{ref_rows}\n", encoding="utf-8")
        comp_csv.write_text(f"f0,f1,f2\n{comp_rows}\n", encoding="utf-8")
        out_html = tmp_path / "cli_report.html"

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "xai_auditor",
                "run",
                "--batch",
                str(ref_csv),
                "--comparison",
                str(comp_csv),
                "--json",
                "--output",
                str(out_html),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        parsed = _strict_json_loads(proc.stdout)
        assert parsed["requested_audits"] == ["coverage", "drift"]
        assert parsed["summary"]["all_succeeded"] is True
        assert parsed["reports"]["coverage"]["is_assessed"] is True
        assert parsed["reports"]["drift"]["is_assessed"] is True
        assert out_html.exists()
        _assert_self_contained_html(out_html.read_text(encoding="utf-8"))

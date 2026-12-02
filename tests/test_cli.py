"""Unit and integration tests for the file-based xai-auditor CLI."""

import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from xai_auditor import __version__
from xai_auditor.cli import _load_batch_from_file, main


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(v) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestCLIFileLoading:
    """Tests for CSV, NPY, NPZ, feature names, external masks, and strict safety checks."""

    def test_load_csv_with_nan_and_inf_preserves_feature_names_and_flags_nonfinite(
        self, tmp_path: Path, capsys
    ) -> None:
        csv_path = _write_csv(
            tmp_path / "attrs.csv",
            ["age", "income", "tenure"],
            [
                [0.5, -0.2, 0.1],
                [0.3, "nan", "inf"],
                ["-inf", 0.4, 0.2],
            ],
        )

        loaded = _load_batch_from_file(str(csv_path))
        assert loaded.feature_names == ("age", "income", "tenure")

        rc = main(["run", "--batch", str(csv_path), "--json"])
        captured = capsys.readouterr()

        assert rc == 0
        assert captured.err == ""
        parsed = json.loads(captured.out)
        assert parsed["requested_audits"] == ["coverage"]
        cov = parsed["reports"]["coverage"]["metrics"]
        assert cov["n_features"] == 3
        assert cov["nan_count"] == 1
        assert cov["pos_inf_count"] == 1
        assert cov["neg_inf_count"] == 1

    def test_load_npy_with_default_and_explicit_feature_names(self, tmp_path: Path, capsys) -> None:
        arr = np.array([[0.8, -0.2, 0.1], [0.4, 0.5, -0.6]], dtype=np.float64)
        npy_path = tmp_path / "attrs.npy"
        np.save(npy_path, arr, allow_pickle=False)

        loaded_default = _load_batch_from_file(str(npy_path))
        assert loaded_default.feature_names == ("feature_0", "feature_1", "feature_2")

        rc_default = main(["run", "--batch", str(npy_path), "--json"])
        out_default = json.loads(capsys.readouterr().out)
        assert rc_default == 0
        assert out_default["reports"]["coverage"]["metrics"]["n_features"] == 3

        # Explicit --feature-names propagates into drift report metrics
        rc_named = main(
            [
                "run",
                "--batch",
                str(npy_path),
                "--comparison",
                str(npy_path),
                "--feature-names",
                "f_a,f_b,f_c",
                "--json",
            ]
        )
        out_named = json.loads(capsys.readouterr().out)
        assert rc_named == 0
        assert out_named["reports"]["drift"]["metrics"]["feature_names"] == ["f_a", "f_b", "f_c"]

    def test_load_npz_full_and_minimal_schemas(self, tmp_path: Path, capsys) -> None:
        vals = np.array([[0.8, 0.0, -0.2], [0.0, 0.5, 0.1]], dtype=np.float64)
        mask = np.array([[True, False, True], [False, True, True]], dtype=bool)
        npz_full = tmp_path / "full.npz"
        np.savez(
            npz_full,
            values=vals,
            evaluated_mask=mask,
            feature_names=np.array(["age", "income", "score"]),
            explainer_name=np.array("lime"),
            target_class=np.array(1),
        )

        loaded_full = _load_batch_from_file(str(npz_full))
        assert loaded_full.feature_names == ("age", "income", "score")
        assert loaded_full.explainer_name == "lime"
        assert loaded_full.target_class == 1

        rc_full = main(["run", "--batch", str(npz_full), "--json"])
        out_full = json.loads(capsys.readouterr().out)
        assert rc_full == 0
        cov_m = out_full["reports"]["coverage"]["metrics"]
        assert cov_m["total_evaluated_entries"] == 4  # Respects sparse mask (2 entries False)

        # Minimal NPZ containing only required 'values'
        npz_min = tmp_path / "minimal.npz"
        np.savez(npz_min, values=vals)
        rc_min = main(["run", "--batch", str(npz_min), "--json"])
        out_min = json.loads(capsys.readouterr().out)
        assert rc_min == 0
        assert out_min["reports"]["coverage"]["metrics"]["total_evaluated_entries"] == 6

    def test_external_mask_for_csv_and_npy_and_conflict_rejection_on_npz(
        self, tmp_path: Path, capsys
    ) -> None:
        csv_path = _write_csv(
            tmp_path / "sparse.csv",
            ["f0", "f1", "f2"],
            [[0.5, 0.0, -0.1], [0.0, 0.3, 0.2]],
        )
        mask_csv = _write_csv(
            tmp_path / "mask.csv",
            ["f0", "f1", "f2"],
            [[1, 0, 1], [0, 1, 1]],
        )

        rc = main(["run", "--batch", str(csv_path), "--mask", str(mask_csv), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert out["reports"]["coverage"]["metrics"]["total_evaluated_entries"] == 4

        # NPY mask on NPY batch
        npy_vals = tmp_path / "vals.npy"
        npy_mask = tmp_path / "mask.npy"
        np.save(npy_vals, np.array([[1.0, 2.0], [3.0, 4.0]]))
        np.save(npy_mask, np.array([[True, False], [True, True]]))
        rc_npy = main(["run", "--batch", str(npy_vals), "--mask", str(npy_mask), "--json"])
        out_npy = json.loads(capsys.readouterr().out)
        assert rc_npy == 0
        assert out_npy["reports"]["coverage"]["metrics"]["total_evaluated_entries"] == 3

        # Mismatched mask shape -> exit 2
        bad_mask = tmp_path / "bad_mask.npy"
        np.save(bad_mask, np.array([[True, False]]))
        rc_bad = main(["run", "--batch", str(npy_vals), "--mask", str(bad_mask)])
        err = capsys.readouterr().err
        assert rc_bad == 2
        assert "shape" in err.lower()

        # NPZ with embedded evaluated_mask rejects external --mask
        npz_masked = tmp_path / "masked.npz"
        np.savez(
            npz_masked,
            values=np.array([[1.0, 2.0], [3.0, 4.0]]),
            evaluated_mask=np.array([[True, True], [True, False]]),
        )
        rc_conflict = main(["run", "--batch", str(npz_masked), "--mask", str(npy_mask)])
        err_conflict = capsys.readouterr().err
        assert rc_conflict == 2
        assert "conflicting" in err_conflict.lower()

    def test_malformed_files_invalid_dimensions_unsupported_extensions_and_no_pickle(
        self, tmp_path: Path, capsys
    ) -> None:
        # 1. Empty CSV
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")
        assert main(["run", "--batch", str(empty_csv)]) == 2
        assert "empty" in capsys.readouterr().err.lower()

        # 2. Headerless numeric float CSV (missing headers)
        no_header_csv = tmp_path / "no_header.csv"
        no_header_csv.write_text("0.5,-0.2\n0.1,0.3\n", encoding="utf-8")
        assert main(["run", "--batch", str(no_header_csv)]) == 2
        assert "header" in capsys.readouterr().err.lower()

        # 3. Ragged CSV
        ragged_csv = tmp_path / "ragged.csv"
        ragged_csv.write_text("a,b\n1.0,2.0\n3.0\n", encoding="utf-8")
        assert main(["run", "--batch", str(ragged_csv)]) == 2
        assert "ragged" in capsys.readouterr().err.lower()

        # 4. Non-numeric CSV cell
        bad_cell_csv = _write_csv(tmp_path / "bad_cell.csv", ["a", "b"], [[1.0, "abc"]])
        assert main(["run", "--batch", str(bad_cell_csv)]) == 2
        assert "non-numeric" in capsys.readouterr().err.lower()

        # 5. 1D NPY invalid dimensions
        npy_1d = tmp_path / "one_d.npy"
        np.save(npy_1d, np.array([1.0, 2.0, 3.0]))
        assert main(["run", "--batch", str(npy_1d)]) == 2
        assert "2d" in capsys.readouterr().err.lower()

        # 6. Pickle / object NPY rejected (allow_pickle=False enforced)
        obj_npy = tmp_path / "pickled.npy"
        np.save(obj_npy, np.array([{"a": 1}], dtype=object), allow_pickle=True)
        assert main(["run", "--batch", str(obj_npy)]) == 2
        assert "pickle" in capsys.readouterr().err.lower()

        # 7. Malformed NPZ missing 'values' and unsupported key
        bad_npz = tmp_path / "missing_values.npz"
        np.savez(bad_npz, arr=np.ones((2, 2)))
        assert main(["run", "--batch", str(bad_npz)]) == 2
        assert "unsupported" in capsys.readouterr().err.lower() or "values" in capsys.readouterr().err.lower()

        # 8. Unsupported input extension
        txt_file = tmp_path / "attrs.txt"
        txt_file.write_text("1,2\n", encoding="utf-8")
        assert main(["run", "--batch", str(txt_file)]) == 2
        assert "unsupported" in capsys.readouterr().err.lower()

        # 9. Feature names length mismatch
        good_csv = _write_csv(tmp_path / "good.csv", ["a", "b"], [[1.0, 2.0], [3.0, 4.0]])
        assert main(["run", "--batch", str(good_csv), "--feature-names", "only_one"]) == 2
        assert "--feature-names" in capsys.readouterr().err.lower()


class TestCLIAuditExecutionAndOutputs:
    """Tests for audit inference, explicit selection, failures, and console/JSON/HTML outputs."""

    def test_consistency_with_batches_and_target_class(self, tmp_path: Path, capsys) -> None:
        b1 = _write_csv(
            tmp_path / "shap.csv",
            ["f0", "f1", "f2"],
            [[0.9, 0.4, 0.1], [0.8, 0.3, 0.2], [0.7, 0.5, 0.1]],
        )
        b2 = _write_csv(
            tmp_path / "lime.csv",
            ["f0", "f1", "f2"],
            [[0.85, 0.35, 0.1], [0.75, 0.25, 0.15], [0.65, 0.45, 0.05]],
        )

        rc = main(
            ["run", "--batches", str(b1), str(b2), "--target-class", "1", "--json"]
        )
        out = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert out["requested_audits"] == ["consistency"]
        assert out["summary"]["all_succeeded"] is True
        assert out["reports"]["consistency"]["metadata"]["target_class"] == 1

    def test_drift_and_coverage_inference_plus_simultaneous_json_stdout_and_html_file(
        self, tmp_path: Path, capsys
    ) -> None:
        ref = _write_csv(
            tmp_path / "ref.csv",
            ["f0", "f1"],
            [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]],
        )
        comp = _write_csv(
            tmp_path / "comp.csv",
            ["f0", "f1"],
            [[1.1, 1.2], [1.3, 1.4], [1.5, 1.6], [1.7, 1.8]],
        )
        html_out = tmp_path / "report.html"

        rc = main(
            [
                "run",
                "--batch",
                str(ref),
                "--comparison",
                str(comp),
                "--json",
                "--output",
                str(html_out),
            ]
        )
        captured = capsys.readouterr()
        assert rc == 0
        assert captured.err == ""

        parsed = json.loads(captured.out)
        assert parsed["requested_audits"] == ["coverage", "drift"]
        assert parsed["summary"]["all_succeeded"] is True
        assert html_out.exists()
        html_text = html_out.read_text(encoding="utf-8")
        assert html_text.startswith("<!DOCTYPE html>")
        assert "coverage" in html_text and "drift" in html_text

    def test_console_output_and_json_file_export(self, tmp_path: Path, capsys) -> None:
        batch = _write_csv(tmp_path / "b.csv", ["a", "b"], [[0.4, -0.2], [0.1, 0.6]])
        json_out = tmp_path / "report.json"

        rc = main(["run", "--batch", str(batch), "--audits", "coverage", "-o", str(json_out)])
        captured = capsys.readouterr()

        assert rc == 0
        assert "COMBINED AUDIT RUN REPORT" in captured.out
        assert "coverage        : COMPLETED (ASSESSED)" in captured.out
        saved = json.loads(json_out.read_text(encoding="utf-8"))
        assert saved["requested_audits"] == ["coverage"]
        assert saved["reports"]["coverage"]["is_assessed"] is True

    def test_unsupported_audits_missing_inputs_and_conflicting_combinations(
        self, tmp_path: Path, capsys
    ) -> None:
        b1 = _write_csv(tmp_path / "b1.csv", ["a", "b"], [[1.0, 2.0], [3.0, 4.0]])
        b2 = _write_csv(tmp_path / "b2.csv", ["a", "b"], [[1.1, 2.1], [3.1, 4.1]])

        # Unsupported live-model audits
        for live_audit in ("fidelity", "stability", "manipulation"):
            rc = main(["run", "--batch", str(b1), "--audits", live_audit])
            err = capsys.readouterr().err
            assert rc == 2
            assert "python api" in err.lower()

        # --comparison without --batch
        assert main(["run", "--comparison", str(b2)]) == 2
        assert "--comparison requires --batch" in capsys.readouterr().err

        # --batches with single file
        assert main(["run", "--batches", str(b1)]) == 2
        assert "at least 2" in capsys.readouterr().err

        # Ambiguous --batch and --batches without --audits
        assert main(["run", "--batch", str(b1), "--batches", str(b1), str(b2)]) == 2
        assert "ambiguous" in capsys.readouterr().err.lower()

        # Silently unused input (--comparison passed with --audits coverage)
        assert main(["run", "--batch", str(b1), "--comparison", str(b2), "--audits", "coverage"]) == 2
        assert "--comparison was supplied" in capsys.readouterr().err

        # Unsupported output extension rejected with exit 2
        bad_out = tmp_path / "report.pdf"
        assert main(["run", "--batch", str(b1), "--output", str(bad_out)]) == 2
        assert not bad_out.exists()
        assert "unsupported output file extension" in capsys.readouterr().err.lower()

    def test_audit_failure_exit_code_1_and_fail_fast_behaviour(
        self, tmp_path: Path, capsys
    ) -> None:
        # Mismatched feature names between ref and comparison causes drift to fail in Auditor
        ref = _write_csv(tmp_path / "ref.csv", ["a", "b"], [[0.1, 0.2], [0.3, 0.4]])
        comp_mismatch = _write_csv(tmp_path / "comp.csv", ["x", "y"], [[0.1, 0.2], [0.3, 0.4]])

        # Fail-fast stops before coverage when drift runs first and fails
        rc_ff = main(
            [
                "run",
                "--batch",
                str(ref),
                "--comparison",
                str(comp_mismatch),
                "--audits",
                "drift,coverage",
                "--fail-fast",
                "--json",
            ]
        )
        out_ff = json.loads(capsys.readouterr().out)
        assert rc_ff == 1
        assert out_ff["failed_audits"] == ["drift"]
        assert out_ff["unexecuted_audits"] == ["coverage"]
        assert out_ff["summary"]["all_succeeded"] is False

        # Non-fail-fast allows coverage to complete despite drift failing
        rc_cont = main(
            [
                "run",
                "--batch",
                str(ref),
                "--comparison",
                str(comp_mismatch),
                "--audits",
                "drift,coverage",
                "--json",
            ]
        )
        out_cont = json.loads(capsys.readouterr().out)
        assert rc_cont == 1
        assert out_cont["failed_audits"] == ["drift"]
        assert out_cont["completed_audits"] == ["coverage"]

    def test_version_and_module_invocation(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "xai_auditor", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stdout.strip() == f"xai-auditor {__version__}"

"""Verification tests ensuring README.md examples, CLI docs, and metadata stay accurate."""

import inspect
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
import pytest

import xai_auditor
from xai_auditor.cli import main as cli_main

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


def _extract_code_blocks(markdown_text: str, language: str) -> list[str]:
    pattern = re.compile(rf"```{re.escape(language)}\n(.*?)```", re.DOTALL)
    return [match.group(1) for match in pattern.finditer(markdown_text)]


class TestDocumentationAccuracy:
    """Verify README examples, public API signatures, and package metadata consistency."""

    def test_all_python_readme_examples_execute_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        readme_text = README_PATH.read_text(encoding="utf-8")
        python_blocks = _extract_code_blocks(readme_text, "python")
        assert len(python_blocks) >= 5

        monkeypatch.chdir(tmp_path)
        for idx, code in enumerate(python_blocks):
            namespace: dict[str, object] = {}
            exec(compile(code, f"README.md#python-{idx}", "exec"), namespace, namespace)

        # Quick start writes audit_report.html and audit_report.json into cwd
        assert (tmp_path / "audit_report.html").is_file()
        assert (tmp_path / "audit_report.json").is_file()

    def test_public_exports_and_audit_signatures_match_docs(self) -> None:
        expected_exports = {
            "__version__",
            "__author__",
            "__license__",
            "Auditor",
            "ExplanationBatch",
            "from_shap",
            "from_lime",
            "XAIAuditorError",
            "ValidationError",
            "ShapeMismatchError",
            "NumericalIntegrityError",
            "ConfigurationError",
            "AuditExecutionError",
            "AuditReport",
            "AuditRunResult",
            "AuditFailure",
            "Finding",
            "Severity",
            "audit_coverage",
            "audit_consistency",
            "audit_fidelity",
            "audit_stability",
            "audit_manipulation",
            "audit_drift",
        }
        assert set(xai_auditor.__all__) == expected_exports
        for symbol in expected_exports:
            assert hasattr(xai_auditor, symbol)

        # Verify documented parameter names & defaults on all 6 standalone auditors
        cov_params = inspect.signature(xai_auditor.audit_coverage).parameters
        assert list(cov_params) == ["batch", "zero_threshold", "metadata"]
        assert cov_params["zero_threshold"].default == 1e-12

        cons_params = inspect.signature(xai_auditor.audit_consistency).parameters
        assert list(cons_params) == ["batches", "top_k", "rbo_p", "metadata"]
        assert cons_params["top_k"].default == 5
        assert cons_params["rbo_p"].default == 0.9

        fid_params = inspect.signature(xai_auditor.audit_fidelity).parameters
        assert fid_params["k_steps"].default == 10
        assert fid_params["samples_per_step"].default == 20
        assert fid_params["random_state"].default == 42

        stab_params = inspect.signature(xai_auditor.audit_stability).parameters
        assert stab_params["perturbation_radius"].default == 0.02
        assert stab_params["n_perturbations"].default == 10
        assert stab_params["n_runs"].default == 5
        assert stab_params["random_state"].default is None

        manip_params = inspect.signature(xai_auditor.audit_manipulation).parameters
        assert manip_params["n_candidates"].default == 50
        assert manip_params["max_accepted"].default == 3
        assert manip_params["perturbation_radius"].default == 0.05
        assert manip_params["rbo_p"].default == 0.9
        assert manip_params["zero_threshold"].default == 1e-12
        assert manip_params["random_state"].default == 42

        drift_params = inspect.signature(xai_auditor.audit_drift).parameters
        assert drift_params["n_bins"].default == 10
        assert drift_params["eps"].default == 1e-4
        assert drift_params["min_samples"].default == 2
        assert drift_params["zero_threshold"].default == 1e-12

    def test_cli_documented_commands_and_flags(self, tmp_path: Path, capsys) -> None:
        # Prepare representative fixtures for the CLI commands documented in README
        csv_ref = tmp_path / "reference.csv"
        csv_comp = tmp_path / "comparison.csv"
        csv_ref.write_text("age,income,tenure\n0.5,-0.2,0.1\n0.4,-0.1,0.2\n0.6,-0.3,0.0\n", encoding="utf-8")
        csv_comp.write_text("age,income,tenure\n0.2,-0.5,0.3\n0.1,-0.4,0.4\n0.3,-0.6,0.2\n", encoding="utf-8")

        npy_vals = tmp_path / "attrs.npy"
        npy_mask = tmp_path / "mask.npy"
        np.save(npy_vals, np.array([[0.8, -0.2, 0.1], [0.4, 0.5, -0.6]]), allow_pickle=False)
        np.save(npy_mask, np.array([[True, False, True], [True, True, False]]), allow_pickle=False)

        npz_a = tmp_path / "shap_attrs.npz"
        npz_b = tmp_path / "lime_attrs.npz"
        np.savez(npz_a, values=np.array([[0.8, -0.2, 0.1], [0.4, 0.5, -0.6]]), explainer_name=np.array("shap"))
        np.savez(npz_b, values=np.array([[0.7, -0.1, 0.2], [0.3, 0.6, -0.4]]), explainer_name=np.array("lime"))

        # Single batch coverage
        assert cli_main(["run", "--batch", str(csv_ref)]) == 0
        capsys.readouterr()

        # NPY + external mask + feature names
        assert cli_main(
            ["run", "--batch", str(npy_vals), "--mask", str(npy_mask), "--feature-names", "age,income,tenure"]
        ) == 0
        capsys.readouterr()

        # Consistency across NPZ files
        assert cli_main(["run", "--batches", str(npz_a), str(npz_b)]) == 0
        capsys.readouterr()

        # Drift + JSON + HTML output
        out_html = tmp_path / "report.html"
        assert (
            cli_main(
                [
                    "run",
                    "--batch",
                    str(csv_ref),
                    "--comparison",
                    str(csv_comp),
                    "--json",
                    "--output",
                    str(out_html),
                ]
            )
            == 0
        )
        assert out_html.is_file()
        capsys.readouterr()

        # `python -m xai_auditor --version` matches xai_auditor.__version__
        proc = subprocess.run(
            [sys.executable, "-m", "xai_auditor", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert f"xai-auditor {xai_auditor.__version__}" in proc.stdout

    def test_pyproject_metadata_matches_runtime_version(self) -> None:
        pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
        assert f'version = "{xai_auditor.__version__}"' in pyproject_text
        assert f'"{xai_auditor.__license__}"' in pyproject_text
        if tomllib is not None:
            parsed = tomllib.loads(pyproject_text)
            assert parsed["project"]["name"] == "xai-auditor"
            assert parsed["project"]["version"] == xai_auditor.__version__
            assert parsed["project"]["dependencies"] == ["numpy>=1.20.0", "scipy>=1.7.0"]

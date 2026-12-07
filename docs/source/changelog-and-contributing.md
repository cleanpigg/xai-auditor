# Changelog & Contributing

## Current Release: `xai-auditor` v1.0.0

Verified package metadata from `pyproject.toml`, `src/xai_auditor/__version__.py`, and `LICENSE`:

| Field | Value |
| --- | --- |
| **Package name** | `xai-auditor` |
| **Version** | `1.0.0` |
| **License** | `Apache-2.0` (Apache License, Version 2.0; `Copyright 2026 FDERE LTD`) |
| **Author metadata** | `Fdere AI, Explainability Auditor Team` |
| **Python support** | `>= 3.9` (`3.9`, `3.10`, `3.11`, `3.12`) |
| **Core dependencies** | `numpy >= 1.20.0`, `scipy >= 1.7.0` |
| **Optional extras** | `shap` (`shap >= 0.40.0`), `lime` (`lime >= 0.2.0`), `all` (`shap`, `lime`, `scikit-learn >= 1.0.0`, `pandas >= 1.3.0`), `test` (`pytest >= 7.0.0` + `all`) |
| **CLI entry point** | `xai-auditor = "xai_auditor.cli:main"` (also runnable via `python -m xai_auditor`) |
| **Source repository** | <https://github.com/cleanpigg/xai-auditor> |
| **Issue tracker** | <https://github.com/cleanpigg/xai-auditor/issues> |

### Capabilities in `v1.0.0`

- **Immutable attribution data model & ingestion**: {class}`~xai_auditor.ExplanationBatch` with read-only `float64` arrays and explicit sparse `evaluated_mask` support, alongside {func}`~xai_auditor.from_shap` and {func}`~xai_auditor.from_lime` (requiring explicit `target_class` on multiclass outputs).
- **Six standalone audit dimensions**: {func}`~xai_auditor.audit_coverage`, {func}`~xai_auditor.audit_consistency`, {func}`~xai_auditor.audit_fidelity`, {func}`~xai_auditor.audit_stability`, {func}`~xai_auditor.audit_manipulation`, and {func}`~xai_auditor.audit_drift`.
- **Unified orchestration & structured results**: {class}`~xai_auditor.Auditor` returning {class}`~xai_auditor.AuditRunResult` with per-dimension {class}`~xai_auditor.AuditReport` and {class}`~xai_auditor.AuditFailure` records, explicit `is_assessed` flags, and `fail_fast` control.
- **Method-based reporting & export**: `__str__()`, strict RFC 8259 `to_json()`, self-contained offline HTML5 `to_html()`, and extension-validated `to_file()` (`.json`, `.html`, `.htm`) on both `AuditReport` and `AuditRunResult`.
- **Static file-based CLI**: `xai-auditor run` supporting `coverage`, `consistency`, and `drift` on `.csv`, `.npy`, and strict-allowlist `.npz` inputs (`allow_pickle=False`).

`v1.0.0` is strictly a diagnostic library: five dimensions leave `AuditReport.score = None` (only `audit_manipulation` computes a bounded `20`–`100` heuristic score when valid comparisons exist), `Auditor` does not aggregate reports into a composite score, and passing audits does not constitute certification.

---

## Release History & Historical Evidence

```{note}
**Absence of Pre-`1.0.0` Changelog & Local Git History**

This `v1.0.0` repository snapshot does not contain a `CHANGELOG.md` file or preserved pre-`1.0.0` Git commit history. Detailed historical release notes for earlier iterations cannot be derived from repository files and are intentionally omitted rather than reconstructed from memory.
```

Historical context directly verifiable inside the `v1.0.0` codebase and test suite:

- **Modular standalone & orchestrated architecture**: `tests/test_batch.py` and `tests/test_orchestrator.py` explicitly verify that legacy monolithic or built-in model/explainer classes (`AuditSuite`, `BaseAuditor`, `PermutationShapExplainer`, `BuiltinLogisticRegression`) are absent in `v1.0.0`. Instead, `v1.0.0` exposes six standalone `audit_*` functions plus the {class}`~xai_auditor.Auditor` orchestrator, and assumes users supply their own models, explainers, and attributions.
- **Preserved parameter aliases in `Auditor` config**: `src/xai_auditor/orchestrator.py` retains backward-compatibility normalization inside per-dimension `config` (`X`, `X_eval`, `data` -> `evaluation_data`; `y_bg`, `y_train`, `y_background`, `targets` -> `y`), rejecting conflicting alias values with {exc}`~xai_auditor.ValidationError`.
- **Legacy multiclass SHAP list handling**: `src/xai_auditor/auditors/stability.py` and `src/xai_auditor/auditors/manipulation.py` automatically stack legacy list-of-2D-arrays outputs from older SHAP multiclass `shap_values` calls during perturbation runs.

---

## Repository Structure

```text
xai-auditor/
├── .gitignore
├── .readthedocs.yaml           # Read the Docs v2 config (Ubuntu 24.04, Python 3.11, fail_on_warning)
├── LICENSE                     # Apache License 2.0
├── README.md                   # Package overview, quickstart, API summary, CLI guide
├── pyproject.toml              # Package metadata, dependencies, extras, pytest config
├── docs/
│   ├── Makefile                # Runs sphinx-build with SPHINXOPTS ?= -W --keep-going
│   ├── make.bat
│   ├── requirements.txt        # Sphinx, Furo, MyST-NB, sphinx-copybutton
│   └── source/                 # Sphinx Markdown & API reference sources
├── examples/
│   └── tutorials/              # Canonical tutorial notebooks (01–04) and tutorials/README.md
├── src/
│   └── xai_auditor/
│       ├── __init__.py         # Top-level public exports (__all__)
│       ├── __main__.py         # `python -m xai_auditor` entry point
│       ├── __version__.py      # Version, author, and license constants
│       ├── cli.py              # Static CLI parser, file loaders, and exit codes
│       ├── orchestrator.py     # Auditor orchestrator and config alias normalization
│       ├── core/               # ExplanationBatch, exceptions, ingestion, validation
│       ├── auditors/           # coverage, consistency, fidelity, stability, manipulation, drift
│       └── results/            # AuditReport, AuditRunResult, AuditFailure, JSON/HTML/text exporters
└── tests/                      # pytest suite (13 test_*.py modules covering all dimensions, CLI, docs)
```

---

## Development Setup

Clone the repository and install `xai-auditor` in editable mode alongside test and optional ecosystem dependencies inside an isolated Python `>= 3.9` environment (Python `3.11` matches `.readthedocs.yaml`):

```bash
git clone https://github.com/cleanpigg/xai-auditor.git
cd xai-auditor

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -e ".[test]"
```

Optional dependency groups defined in `pyproject.toml`:

- `pip install -e .`: Core package and CLI only (`numpy`, `scipy`).
- `pip install -e ".[shap]"`: Adds `shap >= 0.40.0`.
- `pip install -e ".[lime]"`: Adds `lime >= 0.2.0`.
- `pip install -e ".[all]"`: Adds `shap`, `lime`, `scikit-learn`, and `pandas`.
- `pip install -e ".[test]"`: Adds `pytest >= 7.0.0` plus all `[all]` runtime integrations.

---

## Running the Test Suite

`pyproject.toml` configures `pytest` with `testpaths = ["tests"]` and `addopts = "-v --strict-markers"`:

```bash
pytest
```

To run a focused test module (for example, coverage or documentation/README verification):

```bash
pytest tests/test_coverage.py
pytest tests/test_docs.py
```

`tests/test_docs.py` verifies that Python blocks in `README.md` execute cleanly, CLI examples succeed, `xai_auditor.__all__` exposes expected symbols, standalone auditor parameter defaults match documentation, and `pyproject.toml` metadata matches `xai_auditor.__version__` / `__license__`.

`pyproject.toml` does not declare a separate linter, formatter, or static type-checker dependency group in this repository snapshot.

---

## Building Documentation Locally

Documentation dependencies are isolated in `docs/requirements.txt` (`sphinx>=7.2,<10`, `furo>=2024.1.29`, `myst-nb>=1.1.0`, `sphinx-copybutton>=0.5.2`) rather than `pyproject.toml`:

```bash
pip install -r docs/requirements.txt
sphinx-build -a -E -W --keep-going docs/source docs/build/html
```

Or via `docs/Makefile`:

```bash
make -C docs html
```

`docs/source/conf.py` sets `nb_execution_mode = "off"`, so Sphinx renders saved outputs in `examples/tutorials/*.ipynb` without re-executing notebooks during builds. Clean generated HTML before packaging or committing (`make -C docs clean`).

---

## Project Conventions, Licensing, and Reporting Issues

### Observed Code & Documentation Conventions

- **Python compatibility & layout**: `src/` layout targeting Python `>= 3.9` with core dependencies restricted to `numpy` and `scipy`; optional ecosystem libraries (`shap`, `lime`, `pandas`, `scikit-learn`) remain optional or duck-typed.
- **Docstrings**: NumPy docstring format parsed by `sphinx.ext.napoleon` (`napoleon_numpy_docstring = True` in `docs/source/conf.py`).
- **Explicit error & missingness semantics**: Invalid configurations and mismatched shapes raise typed {exc}`~xai_auditor.XAIAuditorError` subclasses rather than bare `IndexError` or silent fallbacks; undefined mathematical quantities return `None` / `is_assessed=False` rather than synthetic defaults.
- **Safe serialization**: Binary CLI loaders require `allow_pickle=False` and allowlisted `.npz` keys; JSON export enforces `allow_nan=False` (RFC 8259); HTML export escapes all untrusted text and avoids external scripts/links.

### Reporting Bugs & Proposing Changes

Report bugs, documentation discrepancies, or feature proposals on the repository issue tracker:

- **GitHub Issues**: <https://github.com/cleanpigg/xai-auditor/issues>
- **Source Repository**: <https://github.com/cleanpigg/xai-auditor>

When opening an issue, include:

1. `python --version`, `xai_auditor.__version__`, and installed optional library versions (`numpy`, `scipy`, `shap`, `lime`, `pandas`, `scikit-learn`).
2. A minimal reproducible Python script or CLI invocation (using small synthetic arrays if your production data is private).
3. Full tracebacks, CLI exit codes, or relevant serialized `AuditFailure` output.

This repository does not include a separate `CONTRIBUTING.md`, formal governance charter, private security disclosure email, or maintainer response-time commitments; contributions and inquiries follow standard GitHub issues and pull requests under the terms of the **Apache-2.0** license (`LICENSE`, Section 5).

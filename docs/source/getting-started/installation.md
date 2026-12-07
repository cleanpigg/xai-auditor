# Installation

## Python Requirements

`xai-auditor` v1.0.0 requires **Python >= 3.9** (`3.9`, `3.10`, `3.11`, and `3.12`) and works on Linux, macOS, and Windows.

Use an isolated virtual environment (`venv`, `conda`, or `uv`) before installing so optional explanation libraries do not conflict with other projects.

---

## Core Installation

Install the core package and CLI from PyPI:

```bash
pip install xai-auditor
```

To pin the exact `1.0.0` release:

```bash
pip install xai-auditor==1.0.0
```

The core installation pulls in only **`numpy >= 1.20.0`** and **`scipy >= 1.7.0`**, and registers the `xai-auditor` console entry point (`xai_auditor.cli:main`, also runnable as `python -m xai_auditor`).

With the core package alone, you can:

- Construct and validate {class}`~xai_auditor.ExplanationBatch` objects from NumPy arrays or Python sequences.
- Run all six standalone audit functions and {class}`~xai_auditor.Auditor` using NumPy arrays, Python models, and custom explainer callables.
- Run static file-based audits (`coverage`, `consistency`, `drift`) via the `xai-auditor` CLI on `.csv`, `.npy`, and `.npz` files.
- Export console summaries, RFC 8259 JSON reports, and standalone offline HTML reports.

---

## Optional Extras (`shap`, `lime`, `all`, `test`)

If you use native SHAP or LIME explainer objects, `scikit-learn` models, or `pandas.DataFrame` inputs, install the corresponding extra from `pyproject.toml`:

| Install Command | Added Dependencies | Purpose |
| --- | --- | --- |
| `pip install "xai-auditor[shap]"` | `shap>=0.40.0` | Working with `shap.Explainer` and `shap.Explanation` objects |
| `pip install "xai-auditor[lime]"` | `lime>=0.2.0` | Working with `LimeTabularExplainer` and `lime.explanation.Explanation` objects |
| `pip install "xai-auditor[all]"` | `shap>=0.40.0`, `lime>=0.2.0`, `scikit-learn>=1.0.0`, `pandas>=1.3.0` | Full native SHAP/LIME ingestion, `pandas.DataFrame` support, and `scikit-learn` workflows |
| `pip install "xai-auditor[test]"` | `pytest>=7.0.0`, `scikit-learn>=1.0.0`, `pandas>=1.3.0`, `shap>=0.40.0`, `lime>=0.2.0` | Running the test suite alongside all optional ecosystem integrations |

To install from a local source checkout in editable mode with test dependencies:

```bash
git clone https://github.com/cleanpigg/xai-auditor.git
cd xai-auditor
pip install -e ".[test]"
```

---

## Core vs. Optional Dependencies

`xai-auditor` avoids mandatory heavy ML framework dependencies at import time:

- **Required runtime dependencies**:
  - `numpy >= 1.20.0`: Array storage, numerical checks, norms, binning, and perturbation sampling.
  - `scipy >= 1.7.0`: Rank-order correlation, Kendall's *W* tie handling, pairwise distance calculations (`cdist`), and 1D Wasserstein-1 distance (`wasserstein_distance`).
- **Optional runtime integrations**:
  - `shap >= 0.40.0`: Required only if you generate `shap.Explanation` objects or pass a SHAP explainer into `audit_stability` / `audit_manipulation`. Notice that {func}`~xai_auditor.from_shap` reads `.values`, `.feature_names`, and `.base_values` via duck typing, so it can also ingest pre-computed 2D/3D NumPy attribution arrays without `shap` installed.
  - `lime >= 0.2.0`: Required to construct `LimeTabularExplainer` instances and native LIME explanation objects. {func}`~xai_auditor.from_lime` reads `.available_labels()` and `.as_map()` via duck typing.
  - `pandas >= 1.3.0`: Detected dynamically via `try: import pandas as pd` in `fidelity`, `stability`, and `manipulation`. When `pandas` is installed, you may pass `pandas.DataFrame` objects as `background_data` or `evaluation_data`, and columns are aligned by name against `batch.feature_names`. Without `pandas`, pass 2D NumPy arrays or sequences.
  - `scikit-learn >= 1.0.0`: Not required by `xai-auditor` itself, but commonly used to provide estimators exposing `.predict` / `.predict_proba` (also installed transitively by `lime` and included in `[all]`).

---

## Verifying the Installation

Verify the Python package and core audit pipeline using core dependencies only:

```python
import numpy as np
import xai_auditor
from xai_auditor import ExplanationBatch, audit_coverage

print("xai-auditor version:", xai_auditor.__version__)

batch = ExplanationBatch(
    values=np.array([[0.40, -0.15, 0.22], [0.12, 0.31, -0.08]]),
    feature_names=["age", "income", "utilization"],
    explainer_name="custom",
)
report = audit_coverage(batch)

assert xai_auditor.__version__ == "1.0.0"
assert report.is_assessed is True
assert report.metrics["feature_coverage_ratio"] == 1.0
print("FCR:", report.metrics["feature_coverage_ratio"])
```

Verify the CLI entry point in your terminal:

```bash
xai-auditor --version
```

Or via module invocation:

```bash
python -m xai_auditor --version
```

Both commands print `xai-auditor 1.0.0`.

If you installed `[all]` (or `[shap]` / `[lime]`), you can also confirm optional libraries import cleanly:

```python
import pandas
import shap
import lime
import sklearn
```

---

## Common Installation Issues

### Shell Globbing on Bracketed Extras (`[shap]`, `[all]`)

In `zsh` and some `bash` configurations, unquoted square brackets are treated as filename glob patterns, producing errors such as `no matches found: xai-auditor[all]`. Always quote the package specifier:

```bash
pip install "xai-auditor[all]"
```

### `xai-auditor` Command Not Found After `pip install`

If `xai-auditor --version` fails with `command not found`, your active Python environment's `bin/` (Linux/macOS) or `Scripts\` (Windows) directory is not on `PATH`, or `pip` installed into a different Python interpreter. Use explicit module execution instead:

```bash
python -m pip install xai-auditor
python -m xai_auditor --version
```

### Python Version Older Than 3.9

`pyproject.toml` declares `requires-python = ">=3.9"`. Installing under Python 3.8 or older causes `pip` to fail dependency resolution or install an incompatible version. Check `python --version` and create a virtual environment with Python 3.9–3.12.

### Building `lime` in Minimal Environments

`lime >= 0.2.0` may be distributed as a source archive (`.tar.gz`) on some platforms and pulls in `scikit-image`, `matplotlib`, and `scikit-learn`. If installing `xai-auditor[lime]` fails during wheel building:

1. Upgrade build tooling first: `python -m pip install --upgrade pip setuptools wheel`.
2. Verify your Python version is `3.9`–`3.12` so prebuilt wheels are available for `scipy`, `scikit-learn`, `scikit-image`, and `matplotlib`.

### Passing a `pandas.DataFrame` Without `pandas` Installed

Core `pip install xai-auditor` does not install `pandas`. If your workflow passes `DataFrame` objects to `audit_fidelity`, `audit_stability`, or `audit_manipulation`, install `pandas` directly or install `pip install "xai-auditor[all]"`.

---

Next: follow the runnable walkthrough in {doc}`quickstart`.

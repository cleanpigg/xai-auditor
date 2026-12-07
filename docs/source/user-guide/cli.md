# Command-Line Interface (CLI)

`xai-auditor` includes a file-based CLI for running **static attribution audits** (`coverage`, `consistency`, `drift`) on saved `.csv`, `.npy`, and `.npz` attribution matrices without writing Python code or unpickling arbitrary objects.

```{important}
**CLI Scope Boundary: Static Audits Only**

The CLI supports **only `coverage`, `consistency`, and `drift`**. Interactive audits (`fidelity`, `stability`, and `manipulation`) require live Python `model` and `explainer` objects and are **not** available through the CLI—requesting them exits with code `2` and directs you to the Python API ({func}`~xai_auditor.audit_fidelity`, {func}`~xai_auditor.audit_stability`, {func}`~xai_auditor.audit_manipulation`, or {class}`~xai_auditor.Auditor`).
```

---

## Installation & Invocation

Installing `xai-auditor` registers the console entry point `xai-auditor` (`xai_auditor.cli:main`) and also supports module execution via `python -m xai_auditor`:

```bash
xai-auditor --version
python -m xai_auditor --version
# xai-auditor 1.0.0

xai-auditor --help
xai-auditor run --help
```

Invoking `xai-auditor` without a subcommand prints usage guidance to `stderr` and exits with status `2`.

---

## `xai-auditor run` Options & Defaults

```text
xai-auditor run [OPTIONS]
```

| Option | Argument | Default | Description |
| --- | --- | --- | --- |
| `--batch` | `PATH` | `None` | Primary attribution file (`.csv`, `.npy`, or `.npz`) for `coverage` and `drift` reference. |
| `--comparison` | `PATH` | `None` | Comparison attribution file (`.csv`, `.npy`, or `.npz`) for `drift` (requires `--batch`). |
| `--batches` | `PATH [PATH ...]` | `None` | Two or more attribution files (`.csv`, `.npy`, or `.npz`) for `consistency`. May be repeated or given multiple paths. |
| `--mask` | `PATH` | `None` | External 2D evaluated mask file (`.csv` or `.npy`) applied to `--batch`. Cannot be used with `--batches` or with an `.npz` file that already embeds `evaluated_mask`. |
| `--feature-names` | `NAMES` | `None` | Comma-separated feature names (e.g., `"age,income,tenure"`). Overrides embedded CSV/NPZ/default names across loaded batches when the length matches the column count. |
| `--target-class` | `INT` | `None` | Non-negative integer target class attached to loaded batches. Fails with exit code `2` if negative or if it conflicts with a `target_class` embedded inside an `.npz` file. |
| `--audits`, `-a` | `AUDIT [AUDIT ...]` | Inferred | Audits to execute from `{coverage, consistency, drift}`. Supports repeated flags, space-separated names, or comma-separated tokens (for example `-a drift,coverage`). |
| `--fail-fast` | *(flag)* | `False` | Stop executing remaining requested audits after the first failure. |
| `--output`, `-o` | `PATH` | `None` | Save report to disk; extension must be `.html`, `.htm`, or `.json` (validated before running audits). |
| `--json` | *(flag)* | `False` | Print RFC 8259 JSON to `stdout` instead of the formatted console summary. May be combined with `-o report.html`. |

Note that the CLI executes `Auditor` using each dimension's standard defaults (`top_k=5`, `rbo_p=0.9`, `n_bins=10`, `eps=1e-4`, `min_samples=2`, `zero_threshold=1e-12`) and records `metadata={"invocation": "cli"}` on the run result and `{"source_file": str(path)}` on each loaded batch. If you need custom dimension hyperparameters, call `Auditor` or standalone audit functions in Python.

### Audit Selection Inference & Strict Input Validation

When `--audits` / `-a` is omitted, the CLI infers audits directly from the input flags:

| Input Flags Supplied | Inferred Audits |
| --- | --- |
| `--batch` only | `("coverage",)` |
| `--batch` + `--comparison` | `("coverage", "drift")` |
| `--batches` (`>= 2` files) | `("consistency",)` |
| Both `--batch` and `--batches` (without `--audits`) | Rejected (exit `2`: ambiguous input combination) |

When `--audits` is specified explicitly, the CLI enforces two-way consistency—every selected audit must have its required input flags, **and** every supplied input file flag must actually be used by at least one selected audit (for example, passing `--comparison comp.csv --audits coverage` exits `2` rather than silently ignoring `comp.csv`).

---

## Supported Input Formats

All binary `.npy`/`.npz` loads enforce **`allow_pickle=False`**—object arrays or pickled payloads are rejected with exit code `2`.

### 1. CSV (`.csv`)

- **Header row required**: First row must contain non-empty feature names (`utf-8-sig` BOM handled automatically). If every token in row 1 parses as a floating-point number (`"0.5"`, `"-0.2"`, `"nan"`), the CLI rejects the file as headerless.
- **Data rows**: At least one data row matching the header column count; empty cells, ragged rows, or unparseable non-numeric strings fail with exit `2`. Standard float tokens `"nan"`, `"inf"`, and `"-inf"` parse cleanly so `coverage` and `drift` can detect and report them.
- **Masking & metadata**: CSV files default to dense evaluations unless `--mask` is supplied.

### 2. NumPy Array (`.npy`)

- Must contain a **2D numeric NumPy array** with shape `(n_instances, n_features)` where both dimensions are `>= 1`.
- Feature names default to `("feature_0", "feature_1", ...)` unless overridden via `--feature-names`.
- `explainer_name` defaults to `"custom"` (or the file stem, such as `"shap"` for `shap.npy`, when loaded via `--batches`).

### 3. NumPy Archive (`.npz`)

Must be a valid archive containing only keys from the strict allowlist:

| NPZ Key | Requirement | Expected Format |
| --- | --- | --- |
| `values` | **Required** | 2D numeric array `(n_instances, n_features)`, non-empty. |
| `evaluated_mask` | Optional | 2D `bool` or `{0, 1}` integer array matching `values.shape`. |
| `feature_names` | Optional | 1D string/bytes array of length `values.shape[1]`. |
| `explainer_name` | Optional | Scalar non-empty string/bytes array. |
| `target_class` | Optional | Scalar non-bool integer array. |

Any unknown key inside an `.npz` file fails immediately with exit code `2`.

### 4. External Evaluated Mask (`--mask`, `.csv` or `.npy`)

- **`.npy` mask**: 2D `bool` or `{0, 1}` integer array matching `values.shape`.
- **`.csv` mask**: Case-insensitive cells from `{"0", "1", "true", "false"}`. If row 1 contains non-boolean labels (a header row matching the feature columns), it is automatically skipped; otherwise all rows are read as mask data.
- Applies only to `--batch`. For multiple batches under `--batches`, embed `evaluated_mask` inside each `.npz` file.

---

## Output Formats & Exit Codes

- **Standard output (`stdout`)**: Formatted console report by default, or RFC 8259 JSON (`--json`).
- **Saved file (`--output` / `-o`)**: HTML5 offline report (`.html`, `.htm`) or JSON (`.json`). Unsupported extensions (such as `.pdf`, `.txt`, `.csv`) fail before execution with exit `2`.

### Exit Codes

| Exit Code | Meaning | Typical Causes |
| --- | --- | --- |
| `0` | Success | All requested audits completed cleanly (`result.all_succeeded == True`, including `is_assessed=False` reports). |
| `1` | Audit failure | One or more audits raised a domain error during execution inside `Auditor.run()` (for example, mismatched feature names in `drift` or mismatched `n_instances` in `consistency`). The report/JSON containing `AuditFailure` details is still printed and saved if `-o` was requested. |
| `2` | CLI or input error | Missing subcommand, unknown flag, Python-API-only audit requested (`fidelity`/`stability`/`manipulation`), missing file, malformed CSV/NPY/NPZ, pickle/object array, conflicting `--mask`/`--target-class`/`--feature-names`, or unsupported `--output` extension. |

---

## Verified CLI Examples

Prepare sample attribution files:

```python
import numpy as np
from pathlib import Path

out_dir = Path("/tmp/xai_cli_demo")
out_dir.mkdir(parents=True, exist_ok=True)

# Reference CSV and comparison CSV (with a 1-row NaN/Inf check case optional)
(out_dir / "ref.csv").write_text(
    "age,income,tenure\n0.5,-0.2,0.1\n0.4,-0.3,0.2\n0.6,-0.1,0.05\n",
    encoding="utf-8",
)
(out_dir / "comp.csv").write_text(
    "age,income,tenure\n0.2,0.7,-0.1\n0.1,0.8,-0.2\n0.3,0.6,0.0\n",
    encoding="utf-8",
)

# Sparse LIME archive (.npz) for consistency alongside dense SHAP (.npz)
vals_shap = np.array([[0.5, -0.2, 0.1], [0.4, -0.3, 0.2], [0.6, -0.1, 0.05]])
vals_lime = np.array([[0.45, -0.18, 0.0], [0.35, -0.25, 0.0], [0.55, 0.0, 0.08]])
mask_lime = np.array([[True, True, False], [True, True, False], [True, False, True]])

np.savez(out_dir / "shap.npz", values=vals_shap, feature_names=np.array(["age", "income", "tenure"]), explainer_name=np.array("shap"))
np.savez(out_dir / "lime.npz", values=vals_lime, evaluated_mask=mask_lime, feature_names=np.array(["age", "income", "tenure"]), explainer_name=np.array("lime"))
```

Run static CLI audits:

```bash
# 1. Coverage + Drift inferred automatically; save HTML report & print JSON to stdout
xai-auditor run \
  --batch /tmp/xai_cli_demo/ref.csv \
  --comparison /tmp/xai_cli_demo/comp.csv \
  --json \
  --output /tmp/xai_cli_demo/drift_report.html

# 2. Cross-explainer consistency across sparse NPZ + dense NPZ
python -m xai_auditor run \
  --batches /tmp/xai_cli_demo/shap.npz /tmp/xai_cli_demo/lime.npz \
  --output /tmp/xai_cli_demo/consistency.json

# 3. Attempting an interactive Python-only audit fails clearly (exit code 2)
xai-auditor run --batch /tmp/xai_cli_demo/ref.csv --audits fidelity
```

---

## Troubleshooting

- **`Audit 'fidelity' is not supported by the CLI...` (exit `2`)**: Run interactive dimensions (`fidelity`, `stability`, `manipulation`) from Python with a live `model`/`explainer` and `background_data`/`evaluation_data`.
- **`CSV file ... appears to be missing a feature header row`**: Ensure row 1 contains feature names rather than numeric values. For headerless matrices, save as `.npy` and pass `--feature-names col1,col2,...`.
- **`Failed to load NPY file ... Object arrays cannot be loaded when allow_pickle=False`**: Re-save pure numeric `float64` arrays rather than pickled Python dictionaries or object arrays.
- **`Conflicting evaluated masks: NPZ archive ... already contains an embedded 'evaluated_mask'`**: Omit `--mask` when `evaluated_mask` is already embedded inside the `.npz` archive.

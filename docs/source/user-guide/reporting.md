# Reporting & Export

Every {class}`~xai_auditor.AuditReport` and {class}`~xai_auditor.AuditRunResult` includes built-in presentation and serialization methods for terminal inspection, strictly RFC 8259 JSON export, standalone offline HTML export, and extension-based file saving.

`xai-auditor` v1.0.0 uses **method-based reporting directly on result objects** (`result.to_json()`, `result.to_html()`, `result.to_file()`, and `str(result)` / `print(result)`). Standalone reporting functions from legacy prototypes (such as `format_json_report` or `save_report`) are not part of the v1.0.0 public API.

---

## Result Data Models

All five result models are frozen dataclasses (or `str` enum for `Severity`) re-exported at top level from `xai_auditor` and `xai_auditor.results`:

| Model | Role | Key Fields |
| --- | --- | --- |
| {class}`~xai_auditor.Severity` | Governance finding level | `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `INFO` |
| {class}`~xai_auditor.Finding` | Qualitative observation tied to metrics | `dimension`, `severity`, `title`, `description`, `metric_name`, `metric_value`, `details` |
| {class}`~xai_auditor.AuditReport` | Single-dimension audit result | `dimension`, `metrics`, `findings`, `is_assessed`, `score`, `metadata` |
| {class}`~xai_auditor.AuditFailure` | Captured failure inside `Auditor.run()` | `dimension`, `error_type`, `message`, `exception` |
| {class}`~xai_auditor.AuditRunResult` | Multi-dimension orchestrated result | `reports`, `failures`, `requested_audits`, `completed_audits`, `failed_audits`, `unexecuted_audits`, `not_requested_audits` (property), `statuses`, `metadata` |

---

## Export and Display Methods

Both {class}`~xai_auditor.AuditReport` and {class}`~xai_auditor.AuditRunResult` expose identical reporting methods:

| Method | Signature | Output |
| --- | --- | --- |
| `__str__()` | `str(result)` / `print(result)` | Formatted 72-column plain-text terminal summary. |
| `to_json()` | `result.to_json(*, indent=2) -> str` | Strictly RFC 8259 compliant JSON string. `indent` must be `None` (compact) or a non-negative `int` (booleans or negative ints raise `ValueError`). |
| `to_html()` | `result.to_html(*, title=None) -> str` | Self-contained, print-ready HTML5 string using embedded CSS only. |
| `to_file()` | `result.to_file(path) -> Path` | Writes HTML or JSON inferred from `.html`, `.htm`, or `.json` (case-insensitive) and returns the resolved `Path`. |

---

## Terminal Summaries (`str(result)`)

Printing or calling `str()` on a result produces a human-readable ASCII summary distinguishing all execution and assessment states:

- **`AuditReport`**: Displays `Dimension`, `Status` (`"COMPLETED (ASSESSED)"` or `"COMPLETED (UNASSESSED)"` with an explicit `Disclosure` line when `is_assessed=False`), `Score` (printing `"None (deferred/unavailable)"` when `None`), partitioned scalar vs. structured `Metrics`, numbered `Findings` with severity tags, and `Metadata`.
- **`AuditRunResult`**: Summarizes `All Succeeded`, `Partial Success`, counts for `Requested`, `Completed` (`X assessed, Y unassessed`), `Failed`, `Unexecuted`, and `Not Requested`, a `DIMENSION STATUS SUMMARY` table covering all six dimensions, detailed sections for every completed report, `[ErrorType] message` entries under `FAILED AUDITS`, fail-fast skip explanations under `UNEXECUTED REQUESTED AUDITS`, and `NOT REQUESTED AUDITS`.

Sequences longer than 8 items (or nested/non-scalar lists longer than 6 items) and dictionaries with more than 8 keys are truncated in terminal display (for example `[..., ... (24 items)]`), `None` renders as `None (N/A)`, floats format to `%.6g`, and `finding.details` is omitted in the concise console view.

---

## RFC 8259 JSON Serialization (`to_json()`)

`to_json()` converts Python, NumPy, Enum, Exception, and `Path` objects without mutating the source `AuditReport` or `AuditRunResult`, enforcing `json.dumps(..., allow_nan=False)`:

- **Non-finite floats serialize to JSON `null`**: Any Python `float` or NumPy `float32`/`float64` value equal to `NaN`, `+inf`, or `-inf`—inside `score`, `metrics`, nested arrays/lists/tuples/dicts, `finding.metric_value`, `finding.details`, or `metadata`—becomes `null` (`None`) in JSON so output strictly conforms to RFC 8259. The original in-memory NumPy arrays and metrics retain their `NaN`/`Inf` values untouched.
- **Type conversions**:
  - `np.integer` -> Python `int`; `np.bool_` -> Python `bool`; `np.ndarray` -> nested lists via `.tolist()`.
  - `Severity` (and other `Enum` values) -> `.value` string (e.g., `"CRITICAL"`).
  - `BaseException` (in `AuditFailure.exception`) -> `{"type": type(exc).__name__, "message": str(exc)}`.
  - `Path` -> `str(path)`; `set` / `frozenset` -> list sorted by `str(item)`; `bytes` -> UTF-8 string (`errors="replace"`).
  - Arbitrary custom objects fall back to `str(value)`.

### JSON Payload Schemas

For an **`AuditReport`**, `to_json()` outputs:

```json
{
  "report_type": "audit_report",
  "package": "xai-auditor",
  "version": "1.0.0",
  "dimension": "coverage",
  "assessment_status": "assessed",
  "is_assessed": true,
  "score": null,
  "metrics": {},
  "findings": [
    {
      "dimension": "coverage",
      "severity": "INFO",
      "title": "...",
      "description": "...",
      "metric_name": "...",
      "metric_value": 0.0,
      "details": {}
    }
  ],
  "metadata": {}
}
```

For an **`AuditRunResult`**, `to_json()` outputs:

```json
{
  "report_type": "audit_run_result",
  "package": "xai-auditor",
  "version": "1.0.0",
  "summary": {
    "all_succeeded": false,
    "partial_success": true,
    "requested_count": 3,
    "completed_count": 2,
    "assessed_count": 1,
    "unassessed_count": 1,
    "failed_count": 1,
    "unexecuted_count": 0,
    "not_requested_count": 3
  },
  "requested_audits": ["coverage", "drift", "fidelity"],
  "completed_audits": ["coverage", "drift"],
  "assessed_audits": ["coverage"],
  "unassessed_audits": ["drift"],
  "failed_audits": ["fidelity"],
  "unexecuted_audits": [],
  "not_requested_audits": ["consistency", "stability", "manipulation"],
  "statuses": {
    "coverage": "completed",
    "drift": "completed",
    "fidelity": "failed",
    "consistency": "not_requested",
    "stability": "not_requested",
    "manipulation": "not_requested"
  },
  "reports": { "coverage": {}, "drift": {} },
  "failures": {
    "fidelity": {
      "dimension": "fidelity",
      "error_type": "ValidationError",
      "message": "...",
      "exception": { "type": "ValidationError", "message": "..." }
    }
  },
  "metadata": {}
}
```

Neither schema contains any `trust_score` or `overall_score` key.

---

## Standalone Offline HTML Reports (`to_html()`)

`to_html(title=None)` generates a self-contained HTML5 document (`<!DOCTYPE html>`, `<html lang="en">`) designed for offline archival and browser printing:

- **Zero external dependencies**: Uses only embedded inline CSS (`<style>`) including `@media print` rules. No `<script>` tags, `<link>` stylesheets, `@import` rules, external fonts, CDN URLs, or network calls appear in the output.
- **XSS escaping**: All dimension names, metric keys/values, finding titles/descriptions/details, failure messages, metadata values, and custom `title` arguments pass through `html.escape(..., quote=True)`.
- **Visual sections (`AuditRunResult`)**:
  - Top header with version banner and custom `title` (defaults to `"xai-auditor Combined Audit Report"` for `AuditRunResult`, or `"xai-auditor Report — <dimension>"` for `AuditReport`).
  - 7-card KPI strip (`Requested`, `Completed`, `Assessed`, `Unassessed`, `Failed`, `Unexecuted`, `Not Requested`).
  - Warning/error callout banner disclosing failed, fail-fast unexecuted, unassessed, and not-requested dimensions.
  - `Execution Overview` table with color-coded status badges and `all_succeeded` / `partial_success` flags.
  - Individual dimension cards showing `Score`, `Metrics` key–value table, `Findings` cards with `CRITICAL`/`HIGH`/`MEDIUM`/`LOW`/`INFO` severity badges, and `Metadata` table.
  - `Failed Audits` card and `Run Metadata` card.

---

## Extension-Based File Export (`to_file()`)

`result.to_file(path)` writes the serialized report in UTF-8 encoding and returns a `pathlib.Path`:

- `.html` or `.htm` (case-insensitive): writes `result.to_html()`.
- `.json` (case-insensitive): writes `result.to_json(indent=2)`.
- **Strict pre-validation**: Empty strings/paths, existing directory paths, or unsupported extensions (such as `.txt`, `.pdf`, `.csv`, or files without an extension) raise `ValueError` **before** creating any parent directories or writing any files (`mkdir(parents=True, exist_ok=True)` runs only on valid paths).
- No sidecar asset directories are ever created alongside HTML files.

---

## Practical Example

```python
import json
from pathlib import Path
import tempfile
import numpy as np
from xai_auditor import Auditor, ExplanationBatch

cov_batch = ExplanationBatch(
    values=np.array([[0.7, -0.2, 0.1], [0.4, 0.0, -0.5]]),
    feature_names=["age", "income", "tenure"],
    explainer_name="shap",
)
broken_batch = ExplanationBatch(
    values=np.full((2, 3), np.nan),
    feature_names=["age", "income", "tenure"],
)

# Run coverage (assessed) alongside drift (completes as unassessed due to NaN reference) and fidelity (fails: missing model)
result = Auditor(fail_fast=False).run(
    audits=["coverage", "drift", "fidelity"],
    batch=cov_batch,
    reference_batch=broken_batch,
    comparison_batch=cov_batch,
)

# 1. Terminal summary
print(result)

# 2. RFC 8259 JSON export (note NaN -> null)
json_str = result.to_json(indent=2)
payload = json.loads(json_str)
print("Summary counts:", payload["summary"])
print("Drift mean_psi in JSON:", payload["reports"]["drift"]["metrics"]["mean_psi"])
print("Fidelity failure:", payload["failures"]["fidelity"]["error_type"])

# 3. Offline HTML and file exports
html_str = result.to_html(title="Quarterly XAI Diagnostic Run")
assert html_str.startswith("<!DOCTYPE html>") and "<script" not in html_str.lower()

with tempfile.TemporaryDirectory() as tmpdir:
    json_path = result.to_file(Path(tmpdir) / "reports" / "audit.json")
    html_path = result.to_file(Path(tmpdir) / "reports" / "audit.html")
    print("Saved files:", json_path.name, html_path.name)
```

---

## Reporting Limitations & Portability Notes

- **JSON `null` conflates missing and non-finite floats**: Because RFC 8259 JSON has no `NaN`/`Infinity` literals, `to_json()` serializes both `None` (an unavailable metric) and `float('nan')` / `float('inf')` (e.g., infinite Lipschitz ratios in stability) as `null`. Cross-reference findings (`nan_count`, `inf_count`, `zero_distance_nonzero_shift_count`) or inspect Python objects directly when distinguishing missingness from overflow.
- **Read-only export (no `from_json` loader)**: Serialized JSON and HTML are archival/presentation artifacts; `xai-auditor` does not deserialize JSON strings back into `AuditReport` or `AuditRunResult` dataclasses, and non-JSON metadata types (tuples, sets, custom objects) normalize to lists or strings.
- **Concise truncation in console and HTML tables**: Long per-instance arrays (`> 8` elements, or `> 6` for nested/non-scalar sequences) and nested metric dictionaries (`> 8` keys in console, `> 10` in HTML) are preview-truncated in terminal and HTML summaries (`... (N items)` / `... (N keys)`). Use `to_json()` or inspect `report.metrics[...]` directly in Python when full row-level vectors are needed.

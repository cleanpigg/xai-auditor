"""
Presentation and serialization layer for xai-auditor reports.

Consumes `AuditReport` and `AuditRunResult` objects produced by the six
auditors or the `Auditor` orchestrator and formats them into:
- Human-readable console summaries
- Standard RFC 8259 compliant JSON documents
- Self-contained, print-ready offline HTML reports

This module is strictly a presentation layer and never performs audit
calculations, derives composite trust scores, or introduces external network
dependencies.
"""

from collections.abc import Mapping, Sequence
from enum import Enum
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from xai_auditor.__version__ import __version__
from xai_auditor.results.models import (
    AuditFailure,
    AuditReport,
    AuditRunResult,
    Finding,
    Severity,
)

__all__: List[str] = []

AuditResultLike = Union[AuditReport, AuditRunResult]


def _validate_result_object(result: Any) -> None:
    """Validate that `result` is an AuditReport or AuditRunResult."""
    if not isinstance(result, (AuditReport, AuditRunResult)):
        raise TypeError(
            f"Expected an AuditReport or AuditRunResult instance, got '{type(result).__name__}'."
        )


def _sanitize_json_value(value: Any) -> Any:
    """
    Recursively convert Python/NumPy/Enum/Exception objects into strictly
    standard JSON-compatible values (`allow_nan=False` safe).
    """
    if value is None or isinstance(value, (bool, str)):
        return value

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, Enum):
        return _sanitize_json_value(value.value)

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return None
        return fval

    if isinstance(value, np.ndarray):
        return _sanitize_json_value(value.tolist())

    if isinstance(value, BaseException):
        return {
            "type": type(value).__name__,
            "message": str(value),
        }

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}

    if isinstance(value, (set, frozenset)):
        return [_sanitize_json_value(item) for item in sorted(value, key=lambda x: str(x))]

    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [_sanitize_json_value(item) for item in value]

    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")

    return str(value)


def _serialize_finding(finding: Finding) -> Dict[str, Any]:
    """Serialize a Finding dataclass to a JSON-safe dictionary."""
    return {
        "dimension": finding.dimension,
        "severity": _sanitize_json_value(finding.severity),
        "title": finding.title,
        "description": finding.description,
        "metric_name": finding.metric_name,
        "metric_value": _sanitize_json_value(finding.metric_value),
        "details": _sanitize_json_value(finding.details),
    }


def _serialize_audit_report(report: AuditReport) -> Dict[str, Any]:
    """Serialize an AuditReport dataclass to a JSON-safe dictionary."""
    return {
        "report_type": "audit_report",
        "package": "xai-auditor",
        "version": __version__,
        "dimension": report.dimension,
        "assessment_status": "assessed" if report.is_assessed else "unassessed",
        "is_assessed": bool(report.is_assessed),
        "score": _sanitize_json_value(report.score),
        "metrics": _sanitize_json_value(report.metrics),
        "findings": [_serialize_finding(f) for f in report.findings],
        "metadata": _sanitize_json_value(report.metadata),
    }


def _serialize_audit_failure(failure: AuditFailure) -> Dict[str, Any]:
    """Serialize an AuditFailure dataclass to a JSON-safe dictionary."""
    return {
        "dimension": failure.dimension,
        "error_type": failure.error_type,
        "message": failure.message,
        "exception": _sanitize_json_value(failure.exception),
    }


def _serialize_run_result(run_result: AuditRunResult) -> Dict[str, Any]:
    """Serialize an AuditRunResult dataclass to a JSON-safe dictionary."""
    assessed_audits = [
        dim for dim in run_result.completed_audits
        if dim in run_result.reports and run_result.reports[dim].is_assessed
    ]
    unassessed_audits = [
        dim for dim in run_result.completed_audits
        if dim in run_result.reports and not run_result.reports[dim].is_assessed
    ]
    not_requested = list(run_result.not_requested_audits)

    return {
        "report_type": "audit_run_result",
        "package": "xai-auditor",
        "version": __version__,
        "summary": {
            "all_succeeded": bool(run_result.all_succeeded),
            "partial_success": bool(run_result.partial_success),
            "requested_count": len(run_result.requested_audits),
            "completed_count": len(run_result.completed_audits),
            "assessed_count": len(assessed_audits),
            "unassessed_count": len(unassessed_audits),
            "failed_count": len(run_result.failed_audits),
            "unexecuted_count": len(run_result.unexecuted_audits),
            "not_requested_count": len(not_requested),
        },
        "requested_audits": list(run_result.requested_audits),
        "completed_audits": list(run_result.completed_audits),
        "assessed_audits": assessed_audits,
        "unassessed_audits": unassessed_audits,
        "failed_audits": list(run_result.failed_audits),
        "unexecuted_audits": list(run_result.unexecuted_audits),
        "not_requested_audits": not_requested,
        "statuses": _sanitize_json_value(run_result.statuses),
        "reports": {
            dim: _serialize_audit_report(rep)
            for dim, rep in run_result.reports.items()
        },
        "failures": {
            dim: _serialize_audit_failure(fail)
            for dim, fail in run_result.failures.items()
        },
        "metadata": _sanitize_json_value(run_result.metadata),
    }


def _to_json_dict(result: AuditResultLike) -> Dict[str, Any]:
    """
    Convert an `AuditReport` or `AuditRunResult` into a standard JSON-safe dictionary.

    Handles NumPy scalars/arrays, Enums (`Severity`), Exceptions, `Path`, `None`,
    and converts non-finite floats (`NaN`, `+inf`, `-inf`) to `None` (`null` in JSON)
    without mutating the source result object.
    """
    _validate_result_object(result)
    if isinstance(result, AuditReport):
        return _serialize_audit_report(result)
    return _serialize_run_result(result)


def _format_json_report(
    result: AuditResultLike,
    *,
    indent: Optional[int] = 2,
) -> str:
    """
    Render an `AuditReport` or `AuditRunResult` as a valid RFC 8259 JSON string.
    """
    if indent is not None and (isinstance(indent, bool) or not isinstance(indent, int) or indent < 0):
        raise ValueError(f"indent must be a non-negative integer or None, got {indent!r}.")
    payload = _to_json_dict(result)
    return json.dumps(payload, indent=indent, allow_nan=False)


def _format_display_value(value: Any, *, max_items: int = 8, include_details: bool = False) -> str:
    """Format a value concisely for console and HTML display."""
    if value is None:
        return "None (N/A)"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, Enum):
        return _format_display_value(value.value, max_items=max_items, include_details=include_details)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return "NaN"
        if math.isinf(fval):
            return "Infinity" if fval > 0 else "-Infinity"
        return f"{fval:.6g}"
    if isinstance(value, np.ndarray):
        return _format_display_value(value.tolist(), max_items=max_items, include_details=include_details)
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, BaseException):
        return f"{type(value).__name__}: {value}"
    if isinstance(value, (set, frozenset)):
        items_list = sorted(value, key=lambda x: str(x))
        return _format_display_value(items_list, max_items=max_items, include_details=include_details)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        if len(value) == 0:
            return "[]"
        if include_details or len(value) <= max_items:
            parts = [
                _format_display_value(item, max_items=max_items, include_details=include_details)
                for item in value
            ]
            return "[" + ", ".join(parts) + "]"
        preview = [
            _format_display_value(item, max_items=max_items, include_details=False)
            for item in value[:3]
        ]
        return f"[{', '.join(preview)}, ... ({len(value)} items)]"
    if isinstance(value, Mapping):
        if len(value) == 0:
            return "{}"
        items = list(value.items())
        if include_details or len(items) <= max_items:
            parts = [
                f"{k}: {_format_display_value(v, max_items=max_items, include_details=include_details)}"
                for k, v in items
            ]
            return "{" + ", ".join(parts) + "}"
        preview = [
            f"{k}: {_format_display_value(v, max_items=max_items, include_details=False)}"
            for k, v in items[:3]
        ]
        return "{" + ", ".join(preview) + f", ... ({len(items)} keys)" + "}"
    clean = _sanitize_json_value(value)
    if clean is None:
        return "None (N/A)"
    return str(clean)



def _partition_metrics(metrics: Mapping[str, Any]) -> Tuple[List[Tuple[str, Any]], List[Tuple[str, Any]]]:
    """Separate scalar/summary metrics from nested/per-instance structures for readable display."""
    scalars: List[Tuple[str, Any]] = []
    structured: List[Tuple[str, Any]] = []
    for key, val in metrics.items():
        clean = _sanitize_json_value(val)
        if isinstance(clean, (dict, list)) and not (
            isinstance(clean, list) and len(clean) <= 6 and all(not isinstance(x, (dict, list)) for x in clean)
        ):
            structured.append((str(key), val))
        else:
            scalars.append((str(key), val))
    return scalars, structured


def _render_console_report_section(
    report: AuditReport,
    *,
    include_details: bool = False,
    indent_prefix: str = "",
) -> List[str]:
    """Render an individual AuditReport section into lines for console display."""
    lines: List[str] = []
    assess_label = "COMPLETED (ASSESSED)" if report.is_assessed else "COMPLETED (UNASSESSED)"
    score_str = _format_display_value(report.score) if report.score is not None else "None (deferred/unavailable)"

    lines.append(f"{indent_prefix}Dimension         : {report.dimension}")
    lines.append(f"{indent_prefix}Status            : {assess_label}")
    lines.append(f"{indent_prefix}Score             : {score_str}")

    if not report.is_assessed:
        lines.append(
            f"{indent_prefix}Disclosure        : Audit executed cleanly, but preconditions were insufficient for quantitative assessment (is_assessed=False)."
        )

    lines.append(f"{indent_prefix}Metrics:")
    if not report.metrics:
        lines.append(f"{indent_prefix}  (none recorded)")
    else:
        scalars, structured = _partition_metrics(report.metrics)
        for key, val in scalars:
            lines.append(
                f"{indent_prefix}  - {key}: {_format_display_value(val, include_details=include_details)}"
            )
        for key, val in structured:
            lines.append(
                f"{indent_prefix}  - {key}: {_format_display_value(val, include_details=include_details)}"
            )

    lines.append(f"{indent_prefix}Findings ({len(report.findings)}):")
    if not report.findings:
        lines.append(f"{indent_prefix}  (none recorded)")
    else:
        for idx, finding in enumerate(report.findings, start=1):
            sev = finding.severity.value if isinstance(finding.severity, Severity) else str(finding.severity)
            lines.append(f"{indent_prefix}  {idx}. [{sev}] {finding.title}")
            lines.append(f"{indent_prefix}     {finding.description}")
            if finding.metric_name is not None:
                mval = _format_display_value(finding.metric_value, include_details=include_details)
                lines.append(f"{indent_prefix}     Metric: {finding.metric_name} = {mval}")
            if include_details and finding.details:
                dval = _format_display_value(finding.details, include_details=True)
                lines.append(f"{indent_prefix}     Details: {dval}")

    if report.metadata:
        lines.append(f"{indent_prefix}Metadata:")
        for key, val in report.metadata.items():
            lines.append(
                f"{indent_prefix}  - {key}: {_format_display_value(val, include_details=include_details)}"
            )
    return lines


def _resolve_console_status_label(run_result: AuditRunResult, dim: str) -> str:
    """Resolve clear status label distinguishing assessed vs unassessed completed audits."""
    raw = run_result.statuses.get(dim, "not_requested")
    if raw == "completed":
        rep = run_result.reports.get(dim)
        if rep is not None and not rep.is_assessed:
            return "COMPLETED (UNASSESSED)"
        return "COMPLETED (ASSESSED)"
    if raw == "failed":
        return "FAILED"
    if raw == "unexecuted":
        return "UNEXECUTED (FAIL-FAST SKIPPED)"
    if raw == "not_requested":
        return "NOT REQUESTED"
    return raw.upper()


def _format_console_report(
    result: AuditResultLike,
    *,
    title: Optional[str] = None,
    include_details: bool = False,
) -> str:
    """
    Format an `AuditReport` or `AuditRunResult` as a human-readable console summary.
    """
    _validate_result_object(result)
    lines: List[str] = []
    bar = "=" * 72
    sub_bar = "-" * 72

    if isinstance(result, AuditReport):
        header = title or f"xai-auditor v{__version__} — {result.dimension.upper()} AUDIT REPORT"
        lines.append(bar)
        lines.append(header)
        lines.append(bar)
        lines.extend(_render_console_report_section(result, include_details=include_details))
        lines.append(bar)
        return "\n".join(lines)

    # AuditRunResult formatting
    header = title or f"xai-auditor v{__version__} — COMBINED AUDIT RUN REPORT"
    assessed = [
        d for d in result.completed_audits
        if d in result.reports and result.reports[d].is_assessed
    ]
    unassessed = [
        d for d in result.completed_audits
        if d in result.reports and not result.reports[d].is_assessed
    ]
    not_requested = list(result.not_requested_audits)

    lines.append(bar)
    lines.append(header)
    lines.append(bar)
    lines.append(f"All Succeeded     : {result.all_succeeded}")
    lines.append(f"Partial Success   : {result.partial_success}")
    lines.append(
        f"Requested ({len(result.requested_audits)})     : "
        f"{', '.join(result.requested_audits) if result.requested_audits else '(none)'}"
    )
    lines.append(
        f"Completed ({len(result.completed_audits)})     : "
        f"{len(assessed)} assessed, {len(unassessed)} unassessed"
    )
    lines.append(
        f"Failed ({len(result.failed_audits)})        : "
        f"{', '.join(result.failed_audits) if result.failed_audits else '(none)'}"
    )
    lines.append(
        f"Unexecuted ({len(result.unexecuted_audits)})    : "
        f"{', '.join(result.unexecuted_audits) if result.unexecuted_audits else '(none)'}"
    )
    lines.append(
        f"Not Requested ({len(not_requested)}) : "
        f"{', '.join(not_requested) if not_requested else '(none)'}"
    )

    if result.metadata:
        lines.append("Run Metadata:")
        for k, v in result.metadata.items():
            lines.append(f"  - {k}: {_format_display_value(v, include_details=include_details)}")

    lines.append("")
    lines.append("DIMENSION STATUS SUMMARY")
    lines.append(sub_bar)
    ordered_dims: List[str] = list(result.requested_audits)
    for d in result.statuses:
        if d not in ordered_dims:
            ordered_dims.append(d)
    for dim in ordered_dims:
        label = _resolve_console_status_label(result, dim)
        lines.append(f"  {dim:<15} : {label}")

    if result.completed_audits:
        lines.append("")
        lines.append("COMPLETED AUDIT REPORTS")
        for dim in result.completed_audits:
            rep = result.reports.get(dim)
            if rep is None:
                continue
            lines.append(sub_bar)
            lines.extend(_render_console_report_section(rep, include_details=include_details))

    if result.failed_audits:
        lines.append("")
        lines.append("FAILED AUDITS")
        lines.append(sub_bar)
        for dim in result.failed_audits:
            fail = result.failures.get(dim)
            if fail is None:
                lines.append(f"  - {dim}: FAILED (no details recorded)")
            else:
                lines.append(f"  - {dim}: [{fail.error_type}] {fail.message}")

    if result.unexecuted_audits:
        lines.append("")
        lines.append("UNEXECUTED REQUESTED AUDITS (SKIPPED DUE TO FAIL-FAST)")
        lines.append(sub_bar)
        for dim in result.unexecuted_audits:
            lines.append(f"  - {dim}: Requested, not attempted because fail_fast stopped execution after an earlier failure.")

    if not_requested:
        lines.append("")
        lines.append("NOT REQUESTED AUDITS")
        lines.append(sub_bar)
        for dim in not_requested:
            lines.append(f"  - {dim}: Not selected in this audit run.")

    lines.append(bar)
    return "\n".join(lines)


_EMBEDDED_HTML_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --border: #e2e8f0;
  --text: #0f172a;
  --muted: #475569;
  --subtle: #64748b;
  --ok-bg: #dcfce7;
  --ok-fg: #166534;
  --warn-bg: #fef3c7;
  --warn-fg: #92400e;
  --err-bg: #fee2e2;
  --err-fg: #991b1b;
  --info-bg: #e0f2fe;
  --info-fg: #075985;
  --neutral-bg: #f1f5f9;
  --neutral-fg: #334155;
  --crit-bg: #7f1d1d;
  --crit-fg: #ffffff;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 24px;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 14px;
  line-height: 1.5;
}
.container { max-width: 1120px; margin: 0 auto; }
.header {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 20px 24px;
  margin-bottom: 20px;
}
.header h1 { margin: 0 0 6px 0; font-size: 22px; font-weight: 700; color: var(--text); }
.subtitle { color: var(--muted); font-size: 13px; margin: 0; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
}
.kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--subtle); }
.kpi-value { font-size: 20px; font-weight: 700; margin-top: 2px; color: var(--text); }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 18px 22px;
  margin-bottom: 18px;
  break-inside: avoid;
}
.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
  margin-bottom: 14px;
}
.card-header h2, .card-header h3 { margin: 0; font-size: 17px; }
.badge {
  display: inline-block;
  padding: 3px 9px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.03em;
  text-transform: uppercase;
}
.badge-assessed { background: var(--ok-bg); color: var(--ok-fg); }
.badge-unassessed { background: var(--warn-bg); color: var(--warn-fg); }
.badge-failed { background: var(--err-bg); color: var(--err-fg); }
.badge-unexecuted { background: var(--warn-bg); color: var(--warn-fg); }
.badge-not-requested { background: var(--neutral-bg); color: var(--neutral-fg); }
.sev-critical { background: var(--crit-bg); color: var(--crit-fg); }
.sev-high { background: var(--err-bg); color: var(--err-fg); }
.sev-medium { background: var(--warn-bg); color: var(--warn-fg); }
.sev-low { background: var(--neutral-bg); color: var(--neutral-fg); }
.sev-info { background: var(--info-bg); color: var(--info-fg); }
.callout {
  border-left: 4px solid #d97706;
  background: var(--warn-bg);
  color: var(--warn-fg);
  padding: 12px 16px;
  border-radius: 4px;
  margin-bottom: 18px;
}
.callout-error {
  border-left-color: #dc2626;
  background: var(--err-bg);
  color: var(--err-fg);
}
table { width: 100%; border-collapse: collapse; margin: 10px 0 14px 0; font-size: 13px; }
th, td {
  text-align: left;
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
  word-break: break-word;
}
th { background: var(--neutral-bg); font-weight: 600; color: var(--text); }
.mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 12px;
}
.finding {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 12px 14px;
  margin-bottom: 10px;
  background: #fcfdff;
  break-inside: avoid;
}
.finding-title { font-weight: 600; margin-left: 8px; }
.finding-desc { margin: 6px 0 0 0; color: var(--muted); }
.finding-meta { margin-top: 6px; font-size: 12px; color: var(--subtle); }
.empty-note { color: var(--subtle); font-style: italic; margin: 6px 0; }
h4 { margin: 14px 0 6px 0; font-size: 14px; color: var(--text); }
@media print {
  body { background: #ffffff; padding: 0; font-size: 12px; }
  .card, .header, .kpi-card { box-shadow: none; border-color: #cbd5e1; }
  .container { max-width: 100%; }
}
""".strip()


def _esc(value: Any) -> str:
    """Safely HTML-escape any value with quote escaping enabled."""
    return html.escape(str(value), quote=True)


def _severity_badge_class(severity: Any) -> str:
    sev_str = severity.value if isinstance(severity, Severity) else str(severity)
    mapping = {
        "CRITICAL": "sev-critical",
        "HIGH": "sev-high",
        "MEDIUM": "sev-medium",
        "LOW": "sev-low",
        "INFO": "sev-info",
    }
    return mapping.get(sev_str.upper(), "sev-info")


def _status_badge_html(status: str, is_assessed: Optional[bool] = None) -> str:
    if status == "completed":
        if is_assessed is False:
            return '<span class="badge badge-unassessed">Completed (Unassessed)</span>'
        return '<span class="badge badge-assessed">Completed (Assessed)</span>'
    if status == "failed":
        return '<span class="badge badge-failed">Failed</span>'
    if status == "unexecuted":
        return '<span class="badge badge-unexecuted">Unexecuted (Fail-Fast)</span>'
    if status == "not_requested":
        return '<span class="badge badge-not-requested">Not Requested</span>'
    return f'<span class="badge badge-not-requested">{_esc(status)}</span>'


def _render_html_kv_table(items: Sequence[Tuple[str, Any]], empty_text: str) -> str:
    if not items:
        return f'<p class="empty-note">{_esc(empty_text)}</p>'
    rows = []
    for k, v in items:
        formatted = _format_display_value(v, max_items=10, include_details=False)
        rows.append(
            f'<tr><td class="mono">{_esc(k)}</td><td class="mono">{_esc(formatted)}</td></tr>'
        )
    return (
        "<table><thead><tr><th>Key</th><th>Value</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _render_html_findings(findings: Sequence[Finding]) -> str:
    if not findings:
        return '<p class="empty-note">No findings recorded.</p>'
    blocks: List[str] = []
    for finding in findings:
        sev_val = finding.severity.value if isinstance(finding.severity, Severity) else str(finding.severity)
        sev_cls = _severity_badge_class(finding.severity)
        meta_parts: List[str] = []
        if finding.metric_name is not None:
            mval = _format_display_value(finding.metric_value)
            meta_parts.append(f"Metric: <code>{_esc(finding.metric_name)}</code> = <code>{_esc(mval)}</code>")
        if finding.details:
            dval = _format_display_value(finding.details, max_items=10)
            meta_parts.append(f"Details: <code>{_esc(dval)}</code>")
        meta_html = (
            f'<div class="finding-meta">{" | ".join(meta_parts)}</div>'
            if meta_parts
            else ""
        )
        blocks.append(
            '<div class="finding">'
            f'<div><span class="badge {sev_cls}">{_esc(sev_val)}</span>'
            f'<span class="finding-title">{_esc(finding.title)}</span></div>'
            f'<p class="finding-desc">{_esc(finding.description)}</p>'
            f"{meta_html}"
            "</div>"
        )
    return "".join(blocks)


def _render_html_audit_report_card(report: AuditReport, heading_tag: str = "h2") -> str:
    badge = _status_badge_html("completed", is_assessed=report.is_assessed)
    score_text = (
        _format_display_value(report.score)
        if report.score is not None
        else "None (deferred / unavailable)"
    )
    disclosure = ""
    if not report.is_assessed:
        disclosure = (
            '<div class="callout">'
            "<strong>Unassessed Dimension:</strong> This audit executed without runtime errors, "
            "but preconditions were insufficient to produce a quantitative assessment "
            "(<code>is_assessed=False</code>)."
            "</div>"
        )

    scalars, structured = _partition_metrics(report.metrics)
    metric_rows = scalars + structured
    metrics_html = _render_html_kv_table(metric_rows, "No metrics recorded.")
    findings_html = _render_html_findings(report.findings)
    meta_items = [(str(k), v) for k, v in report.metadata.items()]
    meta_html = _render_html_kv_table(meta_items, "No metadata recorded.")

    return (
        '<section class="card">'
        '<div class="card-header">'
        f"<{heading_tag}>Dimension: {_esc(report.dimension)}</{heading_tag}>"
        f"<div>{badge}</div>"
        "</div>"
        f"{disclosure}"
        f'<p><strong>Score:</strong> <span class="mono">{_esc(score_text)}</span></p>'
        "<h4>Metrics</h4>"
        f"{metrics_html}"
        f"<h4>Findings ({len(report.findings)})</h4>"
        f"{findings_html}"
        "<h4>Metadata</h4>"
        f"{meta_html}"
        "</section>"
    )


def _format_html_report(
    result: AuditResultLike,
    *,
    title: Optional[str] = None,
) -> str:
    """
    Render an `AuditReport` or `AuditRunResult` as a self-contained, print-ready
    HTML5 document using embedded CSS only (zero external CDN, font, script, or
    network dependencies).
    """
    _validate_result_object(result)

    if isinstance(result, AuditReport):
        doc_title = title or f"xai-auditor Report — {result.dimension}"
        body = (
            '<div class="container">'
            '<header class="header">'
            f"<h1>{_esc(doc_title)}</h1>"
            f'<p class="subtitle">Generated by xai-auditor v{_esc(__version__)} '
            "(Quantitative Explainability Auditing &amp; Model Risk Management)</p>"
            "</header>"
            f"{_render_html_audit_report_card(result, heading_tag='h2')}"
            "</div>"
        )
        return (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
            f"<title>{_esc(doc_title)}</title>\n"
            f"<style>\n{_EMBEDDED_HTML_CSS}\n</style>\n"
            "</head>\n"
            f"<body>\n{body}\n</body>\n"
            "</html>\n"
        )

    # AuditRunResult HTML rendering
    doc_title = title or "xai-auditor Combined Audit Report"
    assessed = [
        d for d in result.completed_audits
        if d in result.reports and result.reports[d].is_assessed
    ]
    unassessed = [
        d for d in result.completed_audits
        if d in result.reports and not result.reports[d].is_assessed
    ]
    not_requested = list(result.not_requested_audits)

    kpis = [
        ("Requested", len(result.requested_audits)),
        ("Completed", len(result.completed_audits)),
        ("Assessed", len(assessed)),
        ("Unassessed", len(unassessed)),
        ("Failed", len(result.failed_audits)),
        ("Unexecuted", len(result.unexecuted_audits)),
        ("Not Requested", len(not_requested)),
    ]
    kpi_html = "".join(
        '<div class="kpi-card">'
        f'<div class="kpi-label">{_esc(label)}</div>'
        f'<div class="kpi-value">{_esc(val)}</div>'
        "</div>"
        for label, val in kpis
    )

    # Disclosure callouts for incomplete/missing coverage
    disclosures: List[str] = []
    if result.failed_audits:
        disclosures.append(
            f"<strong>Failed dimensions ({len(result.failed_audits)}):</strong> "
            f"{_esc(', '.join(result.failed_audits))}."
        )
    if result.unexecuted_audits:
        disclosures.append(
            f"<strong>Unexecuted due to fail-fast ({len(result.unexecuted_audits)}):</strong> "
            f"{_esc(', '.join(result.unexecuted_audits))}."
        )
    if unassessed:
        disclosures.append(
            f"<strong>Completed but unassessed ({len(unassessed)}):</strong> "
            f"{_esc(', '.join(unassessed))}."
        )
    if not_requested:
        disclosures.append(
            f"<strong>Not requested ({len(not_requested)}):</strong> "
            f"{_esc(', '.join(not_requested))}."
        )

    disclosure_html = ""
    if disclosures:
        cls = "callout callout-error" if result.failed_audits else "callout"
        disclosure_html = f'<div class="{cls}">{"<br>".join(disclosures)}</div>'

    # Execution overview table
    ordered_dims: List[str] = list(result.requested_audits)
    for d in result.statuses:
        if d not in ordered_dims:
            ordered_dims.append(d)

    overview_rows: List[str] = []
    for dim in ordered_dims:
        status = result.statuses.get(dim, "not_requested")
        rep = result.reports.get(dim)
        fail = result.failures.get(dim)
        is_assessed = rep.is_assessed if rep is not None else None
        badge = _status_badge_html(status, is_assessed=is_assessed)

        if rep is not None:
            summary_note = f"{len(rep.findings)} finding(s); {len(rep.metrics)} metric(s)"
        elif fail is not None:
            summary_note = f"[{fail.error_type}] {fail.message}"
        elif status == "unexecuted":
            summary_note = "Requested, skipped after earlier fail-fast failure"
        else:
            summary_note = "Not selected for this run"

        overview_rows.append(
            "<tr>"
            f'<td class="mono"><strong>{_esc(dim)}</strong></td>'
            f"<td>{badge}</td>"
            f"<td>{_esc(summary_note)}</td>"
            "</tr>"
        )

    overview_card = (
        '<section class="card">'
        '<div class="card-header"><h2>Execution Overview</h2>'
        f'<span class="mono">all_succeeded={_esc(result.all_succeeded)} | partial_success={_esc(result.partial_success)}</span>'
        "</div>"
        "<table><thead><tr><th>Dimension</th><th>Status</th><th>Details</th></tr></thead>"
        f"<tbody>{''.join(overview_rows)}</tbody></table>"
        "</section>"
    )

    completed_cards = "".join(
        _render_html_audit_report_card(result.reports[dim], heading_tag="h3")
        for dim in result.completed_audits
        if dim in result.reports
    )

    failed_cards = ""
    if result.failed_audits:
        fail_blocks = []
        for dim in result.failed_audits:
            fail = result.failures.get(dim)
            err_type = fail.error_type if fail is not None else "UnknownError"
            err_msg = fail.message if fail is not None else "No error message recorded."
            fail_blocks.append(
                '<div class="finding">'
                f'<div><span class="badge badge-failed">{_esc(err_type)}</span>'
                f'<span class="finding-title">{_esc(dim)}</span></div>'
                f'<p class="finding-desc mono">{_esc(err_msg)}</p>'
                "</div>"
            )
        failed_cards = (
            '<section class="card">'
            '<div class="card-header"><h2>Failed Audits</h2></div>'
            f"{''.join(fail_blocks)}"
            "</section>"
        )

    run_meta_card = (
        '<section class="card">'
        '<div class="card-header"><h2>Run Metadata</h2></div>'
        f'{_render_html_kv_table([(str(k), v) for k, v in result.metadata.items()], "No run metadata recorded.")}'
        "</section>"
    )

    body = (
        '<div class="container">'
        '<header class="header">'
        f"<h1>{_esc(doc_title)}</h1>"
        f'<p class="subtitle">Generated by xai-auditor v{_esc(__version__)} '
        "(Quantitative Explainability Auditing &amp; Model Risk Management)</p>"
        "</header>"
        f'<div class="kpi-grid">{kpi_html}</div>'
        f"{disclosure_html}"
        f"{overview_card}"
        f"{completed_cards}"
        f"{failed_cards}"
        f"{run_meta_card}"
        "</div>"
    )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f"<title>{_esc(doc_title)}</title>\n"
        f"<style>\n{_EMBEDDED_HTML_CSS}\n</style>\n"
        "</head>\n"
        f"<body>\n{body}\n</body>\n"
        "</html>\n"
    )


def _save_report(
    result: AuditResultLike,
    output_path: Union[str, Path],
    *,
    title: Optional[str] = None,
    indent: Optional[int] = 2,
) -> Path:
    """
    Write a formatted report (`html` or `json`) to `output_path`.

    Infers the output format strictly from the file extension:
    - `.html`, `.htm` -> HTML
    - `.json` -> JSON
    Raises `ValueError` for unsupported extensions or invalid paths without
    creating files or directories.
    """
    _validate_result_object(result)

    if isinstance(output_path, str):
        if not output_path.strip():
            raise ValueError("Output file path cannot be empty.")
        path = Path(output_path)
    elif isinstance(output_path, Path):
        if not str(output_path).strip():
            raise ValueError("Output file path cannot be empty.")
        path = output_path
    else:
        raise ValueError(
            f"Expected a file path string or Path, got '{type(output_path).__name__}'."
        )

    if path.exists() and path.is_dir():
        raise ValueError(
            f"Output path '{path}' is a directory; please provide a file path ending in '.html', '.htm', or '.json'."
        )

    ext = path.suffix.lower()
    if ext in (".html", ".htm"):
        content = _format_html_report(result, title=title)
    elif ext == ".json":
        content = _format_json_report(result, indent=indent)
    else:
        ext_desc = repr(path.suffix) if path.suffix else "no extension"
        raise ValueError(
            f"Unsupported report file extension ({ext_desc}) for '{path}'. "
            "Supported extensions are '.html', '.htm', and '.json'."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path

"""Plain-text formatted audit summary generator."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xai_auditor.results.models import AuditResult


def generate_text_summary(result: "AuditResult") -> str:
    """Generate a clean, structured plain-text audit summary."""
    lines = [
        "=" * 78,
        "EXPLAINABILITY AUDIT ASSURANCE REPORT",
        "=" * 78,
        f"Model:        {result.model_name} ({result.model_family.value})",
        f"Dataset:      {result.dataset_name} ({result.n_samples} samples, {result.n_features} features)",
        f"Timestamp:    {result.timestamp}",
        "-" * 78,
        f"EXPLAINABILITY TRUST SCORE:  {result.trust_score} / 100",
        f"RISK CLASSIFICATION TIER:    {result.risk_tier.value.upper()}",
        f"REGULATORY STATUS:           {result.approval_status.value}",
        "-" * 78,
        "DIMENSION BREAKDOWN:",
    ]

    for dim, dim_res in result.dimension_results.items():
        bar_len = int(dim_res.score / 5)
        bar = "#" * bar_len + "-" * (20 - bar_len)
        lines.append(
            f"  [{bar}] {dim_res.score:>3}/100  (Weight: {int(dim_res.weight * 100):>2}%)  {dim_res.name}"
        )

    lines.append("-" * 78)
    lines.append("KEY FINDINGS & RECOMMENDATIONS:")
    findings = result.get_all_findings()
    if findings:
        for f in findings:
            lines.append(f"  * [{f.severity}] {f.title}")
            lines.append(f"    Description:    {f.description}")
            lines.append(f"    Recommendation: {f.recommendation}")
    else:
        lines.append("  No negative findings identified.")

    lines.append("=" * 78)
    return "\n".join(lines)

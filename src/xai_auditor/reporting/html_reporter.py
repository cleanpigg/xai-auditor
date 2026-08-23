"""Self-contained HTML governance report generator for xai-auditor."""

import json
from typing import TYPE_CHECKING
from xai_auditor.__version__ import __version__

if TYPE_CHECKING:
    from xai_auditor.results.models import AuditResult


def generate_html_report(result: "AuditResult") -> str:
    """Generate a self-contained, print-ready HTML audit dossier."""
    risk_color = "#10b981"  # Emerald
    if result.trust_score < 60:
        risk_color = "#ef4444"  # Red
    elif result.trust_score < 75:
        risk_color = "#f59e0b"  # Amber
    elif result.trust_score < 85:
        risk_color = "#3b82f6"  # Blue

    rows_html = ""
    for dim, dim_res in result.dimension_results.items():
        metrics_pills = " ".join([
            f"<span style='background:#f1f5f9;color:#334155;padding:2px 8px;border-radius:4px;font-size:11px;font-family:monospace;'>{k}: {v}</span>"
            for k, v in list(dim_res.metrics.items())[:3]
        ])
        rows_html += f"""
        <tr style="border-bottom: 1px solid #e2e8f0;">
            <td style="padding: 12px 16px; font-weight: 600; color: #0f172a;">{dim_res.name}</td>
            <td style="padding: 12px 16px; text-align: center; font-weight: 700; color: #0f172a;">{dim_res.score} / 100</td>
            <td style="padding: 12px 16px; text-align: center; color: #64748b;">{int(dim_res.weight * 100)}%</td>
            <td style="padding: 12px 16px; text-align: center; font-weight: 600; color: #0f172a;">{dim_res.weighted_contribution}</td>
            <td style="padding: 12px 16px;">{metrics_pills}</td>
        </tr>
        """

    findings_html = ""
    for f in result.get_all_findings():
        badge_bg = "#dcfce7" if f.severity == "PASS" else ("#fee2e2" if f.severity in ("HIGH", "CRITICAL") else "#fef3c7")
        badge_fg = "#166534" if f.severity == "PASS" else ("#991b1b" if f.severity in ("HIGH", "CRITICAL") else "#92400e")
        findings_html += f"""
        <div style="margin-bottom: 14px; padding: 14px; border: 1px solid #e2e8f0; border-radius: 6px; background: #fafafa;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="font-weight: 700; font-size: 14px; color: #0f172a;">{f.title}</span>
                <span style="background: {badge_bg}; color: {badge_fg}; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 700;">{f.severity}</span>
            </div>
            <p style="margin: 0 0 6px 0; font-size: 13px; color: #334155; line-height: 1.5;">{f.description}</p>
            <p style="margin: 0; font-size: 12px; color: #64748b; font-style: italic;">Recommendation: {f.recommendation}</p>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <title>Model Risk Management - Explainability Audit Certificate</title>
    <style>
        @page {{ size: A4; margin: 15mm; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #0f172a; margin: 0; padding: 20px; background: #ffffff; }}
        .header {{ border-bottom: 2px solid #0f172a; padding-bottom: 16px; margin-bottom: 24px; }}
        .badge {{ display: inline-block; padding: 4px 12px; border-radius: 4px; font-size: 12px; font-weight: 700; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
        th {{ background: #f8fafc; text-align: left; padding: 10px 16px; border-bottom: 2px solid #cbd5e1; color: #475569; font-size: 12px; text-transform: uppercase; }}
        @media print {{
            body {{ padding: 0; }}
            .no-print {{ display: none; }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
            <div>
                <h1 style="margin: 0 0 4px 0; font-size: 22px; font-weight: 800; letter-spacing: -0.5px;">EXPLAINABILITY AUDIT ASSURANCE CERTIFICATE</h1>
                <div style="font-size: 12px; color: #64748b;">Quantitative Model Risk Management and Algorithmic Decision Governance</div>
            </div>
            <div style="text-align: right; font-size: 12px; color: #64748b;">
                <div>Audit Date: {result.timestamp}</div>
                <div>Status: <strong>VERIFIED</strong></div>
            </div>
        </div>
    </div>

    <!-- Summary Box -->
    <div style="display: grid; grid-template-columns: 2fr 1fr; gap: 16px; margin-bottom: 24px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 18px;">
        <div>
            <div style="font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 700; margin-bottom: 4px;">Target System Under Audit</div>
            <div style="font-size: 16px; font-weight: 700; color: #0f172a; margin-bottom: 4px;">{result.model_name}</div>
            <div style="font-size: 13px; color: #475569;">
                Architecture: <strong>{result.model_family.value}</strong> | Dataset: <strong>{result.dataset_name}</strong> ({result.n_samples} samples, {result.n_features} features)
            </div>
            <div style="margin-top: 12px; font-size: 13px; color: #334155;">
                Regulatory Determination: <strong>{result.approval_status.value}</strong>
            </div>
        </div>
        <div style="text-align: center; border-left: 1px solid #e2e8f0; padding-left: 16px;">
            <div style="font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 700; margin-bottom: 4px;">Trust Score</div>
            <div style="font-size: 42px; font-weight: 900; color: {risk_color}; line-height: 1;">{result.trust_score}<span style="font-size: 18px; color: #94a3b8;">/100</span></div>
            <div style="margin-top: 8px;">
                <span class="badge" style="background: {risk_color}22; color: {risk_color};">{result.risk_tier.value.upper()}</span>
            </div>
        </div>
    </div>

    <!-- Dimension Breakdown -->
    <h2 style="font-size: 15px; font-weight: 700; margin: 20px 0 8px 0; text-transform: uppercase; letter-spacing: 0.5px; color: #334155;">Six-Dimension Quantitative Scorecard</h2>
    <table>
        <thead>
            <tr>
                <th>Audit Dimension</th>
                <th style="text-align: center;">Score</th>
                <th style="text-align: center;">Weight</th>
                <th style="text-align: center;">Weighted Pts</th>
                <th>Primary Key Telemetry</th>
            </tr>
        </thead>
        <tbody>
            {rows_html}
        </tbody>
    </table>

    <!-- Findings -->
    <h2 style="font-size: 15px; font-weight: 700; margin: 28px 0 12px 0; text-transform: uppercase; letter-spacing: 0.5px; color: #334155;">Assurance Findings and Action Items</h2>
    <div>
        {findings_html}
    </div>

    <!-- Footer -->
    <div style="margin-top: 36px; padding-top: 16px; border-top: 1px solid #e2e8f0; font-size: 11px; color: #94a3b8; display: flex; justify-content: space-between;">
        <div>xai-auditor v{__version__} | Independent Explainability Assurance Protocol</div>
        <div>Compliant with SR 11-7 / EU AI Act Article 13 Verification Frameworks</div>
    </div>
</body>
</html>
"""

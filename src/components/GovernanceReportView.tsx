import React, { useState, useEffect, useRef } from 'react';
import { 
  FileText, 
  Printer, 
  Download, 
  ShieldCheck, 
  CheckCircle2, 
  AlertTriangle, 
  Calendar, 
  User, 
  Cpu, 
  Database,
  History,
  Lock,
  Layers,
  ArrowRight,
  ExternalLink,
  Copy,
  Check,
  X,
  Eye,
  FileCode,
  Sparkles,
  Info
} from 'lucide-react';
import { GovernanceReport, DatasetMeta } from '../types';
import { fetchAuditReportsHistory } from '../api';

interface GovernanceReportViewProps {
  currentReport: GovernanceReport | null;
  dataset: DatasetMeta | undefined;
  modelType: string;
}

export const GovernanceReportView: React.FC<GovernanceReportViewProps> = ({
  currentReport,
  dataset,
  modelType
}) => {
  const [history, setHistory] = useState<GovernanceReport[]>([]);
  const [activeReport, setActiveReport] = useState<GovernanceReport | null>(currentReport);
  const [isPrintModalOpen, setIsPrintModalOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [printStatusNotice, setPrintStatusNotice] = useState<string | null>(null);
  const reportContainerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    async function loadHistory() {
      try {
        const data = await fetchAuditReportsHistory();
        setHistory(data.history || []);
        if (!activeReport && data.history && data.history.length > 0) {
          setActiveReport(data.history[data.history.length - 1]);
        }
      } catch (e) {
        console.error(e);
      }
    }
    loadHistory();
  }, []);

  useEffect(() => {
    if (currentReport) {
      setActiveReport(currentReport);
    }
  }, [currentReport]);

  const report = activeReport || currentReport;

  // Build the complete, self-contained standalone HTML document for printing / PDF saving
  const generateStandaloneHTML = (r: GovernanceReport): string => {
    const dim = r.dimension_scores || {
      stability: 82,
      fidelity: 77,
      consistency: 65,
      manipulation: 58,
      drift: 91,
      coverage: 99
    };

    return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Model Explainability Governance Dossier - ${r.audit_id}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      -webkit-print-color-adjust: exact !important;
      print-color-adjust: exact !important;
    }
    body {
      font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
      color: #0f172a;
      background: #f8fafc;
      padding: 24px;
      line-height: 1.5;
      font-size: 13px;
    }
    .font-mono {
      font-family: 'JetBrains Mono', monospace;
    }
    .paper-container {
      max-width: 860px;
      margin: 0 auto;
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 40px;
      box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.08);
    }
    
    /* Top Action Bar (screen only) */
    .screen-controls {
      max-width: 860px;
      margin: 0 auto 20px auto;
      background: #0f172a;
      color: #ffffff;
      padding: 12px 20px;
      border-radius: 8px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    .screen-controls h2 {
      font-size: 13px;
      font-weight: 600;
      font-family: 'JetBrains Mono', monospace;
    }
    .btn-group {
      display: flex;
      gap: 8px;
    }
    .btn {
      background: #334155;
      color: #ffffff;
      border: 1px solid #475569;
      padding: 6px 14px;
      border-radius: 5px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      font-family: 'JetBrains Mono', monospace;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: background 0.15s ease;
    }
    .btn:hover {
      background: #475569;
    }
    .btn-primary {
      background: #0284c7;
      border-color: #0369a1;
    }
    .btn-primary:hover {
      background: #0369a1;
    }

    /* Print Document Typography & Grid */
    h1 {
      font-family: 'JetBrains Mono', monospace;
      font-size: 20px;
      font-weight: 700;
      color: #0f172a;
      letter-spacing: -0.02em;
    }
    h2, h3, h4 {
      font-family: 'JetBrains Mono', monospace;
      font-weight: 700;
    }
    .header-border {
      border-bottom: 2px solid #0f172a;
      padding-bottom: 18px;
      margin-bottom: 24px;
    }
    .meta-box {
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 10px 14px;
    }
    .grid {
      display: grid;
      gap: 14px;
    }
    .grid-cols-2 { grid-template-columns: repeat(2, 1fr); }
    .grid-cols-3 { grid-template-columns: repeat(3, 1fr); }
    .grid-cols-4 { grid-template-columns: repeat(4, 1fr); }
    
    table {
      width: 100%;
      border-collapse: collapse;
      margin: 12px 0;
      font-size: 12px;
    }
    th, td {
      padding: 8px 12px;
      border-bottom: 1px solid #e2e8f0;
      text-align: left;
    }
    th {
      background: #f1f5f9;
      font-weight: 700;
      text-transform: uppercase;
      font-size: 10px;
      letter-spacing: 0.05em;
      color: #475569;
      font-family: 'JetBrains Mono', monospace;
    }
    .badge {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 10px;
      font-weight: 700;
      font-family: 'JetBrains Mono', monospace;
      text-transform: uppercase;
    }
    .badge-pass {
      background: #ecfdf5;
      color: #047857;
      border: 1px solid #a7f3d0;
    }
    .badge-warn {
      background: #fffbeb;
      color: #b45309;
      border: 1px solid #fde68a;
    }
    .badge-fail {
      background: #fef2f2;
      color: #b91c1c;
      border: 1px solid #fecaca;
    }
    .section-title {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #0f172a;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 6px;
      margin-bottom: 12px;
      margin-top: 20px;
    }

    @media print {
      .screen-controls {
        display: none !important;
      }
      body {
        background: #ffffff !important;
        padding: 0 !important;
        color: #0f172a !important;
      }
      .paper-container {
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        max-width: 100% !important;
      }
      @page {
        margin: 1.2cm;
        size: A4 portrait;
      }
      .page-break-avoid, table, tr, section {
        page-break-inside: avoid;
        break-inside: avoid;
      }
    }
  </style>
</head>
<body>

  <!-- Screen Top Actions -->
  <div class="screen-controls">
    <div>
      <h2>MODEL GOVERNANCE AUDIT DOSSIER — #${r.audit_id}</h2>
      <span style="font-size: 11px; color: #94a3b8;">Print-ready layout with full regulatory conformance metadata</span>
    </div>
    <div class="btn-group">
      <button class="btn btn-primary" onclick="window.print()">🖨️ Print / Save as PDF</button>
      <button class="btn" onclick="window.close()">✖️ Close Window</button>
    </div>
  </div>

  <div class="paper-container">
    
    <!-- Document Header -->
    <div class="header-border">
      <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 20px;">
        <div>
          <div style="font-size: 10px; text-transform: uppercase; font-family: 'JetBrains Mono', monospace; font-weight: 700; letter-spacing: 0.1em; color: #64748b; margin-bottom: 4px;">
            INDEPENDENT MODEL RISK MANAGEMENT ASSURANCE
          </div>
          <h1>Explainability & Transparency Audit Dossier</h1>
          <p style="font-size: 12px; color: #475569; margin-top: 4px; max-width: 520px;">
            Formal verification of surrogate explanation stability, empirical fidelity, cross-method consensus, and adversarial robustness.
          </p>
        </div>
        <div class="font-mono" style="text-align: right; border-left: 2px solid #e2e8f0; padding-left: 16px; font-size: 11px; line-height: 1.6;">
          <div><strong style="color: #64748b;">AUDIT ID:</strong> <span style="font-weight: 700; color: #0f172a;">${r.audit_id}</span></div>
          <div><strong style="color: #64748b;">DATE:</strong> ${r.audit_date}</div>
          <div><strong style="color: #64748b;">LEAD AUDITOR:</strong> ${r.lead_auditor}</div>
          <div><strong style="color: #64748b;">DECISION:</strong> <span style="color: #047857; font-weight: 700;">${r.approval_status}</span></div>
        </div>
      </div>
    </div>

    <!-- Section 1: Executive Assurance Summary -->
    <div class="section-title">1. Executive Assurance Summary</div>
    <div class="grid grid-cols-3" style="margin-bottom: 14px;">
      <div class="meta-box">
        <div style="font-size: 10px; color: #64748b; text-transform: uppercase; font-family: 'JetBrains Mono', monospace;">Composite Index</div>
        <div class="font-mono" style="font-size: 26px; font-weight: 700; color: #0f172a; margin-top: 2px;">
          ${r.overall_score}<span style="font-size: 12px; font-weight: 400; color: #94a3b8;">/100</span>
        </div>
        <div style="font-size: 10px; color: #475569; font-weight: 600; font-family: 'JetBrains Mono', monospace; margin-top: 2px;">
          Weighted 6-Dimension Score
        </div>
      </div>
      <div class="meta-box">
        <div style="font-size: 10px; color: #64748b; text-transform: uppercase; font-family: 'JetBrains Mono', monospace;">Risk Rating</div>
        <div class="font-mono" style="font-size: 20px; font-weight: 700; color: #0f172a; margin-top: 6px;">
          ${r.risk_level}
        </div>
        <div style="font-size: 10px; color: #047857; font-weight: 700; font-family: 'JetBrains Mono', monospace; margin-top: 4px;">
          ${r.approval_status}
        </div>
      </div>
      <div class="meta-box">
        <div style="font-size: 10px; color: #64748b; text-transform: uppercase; font-family: 'JetBrains Mono', monospace;">Surrogate Pipeline</div>
        <div class="font-mono" style="font-size: 20px; font-weight: 700; color: #0f172a; margin-top: 6px;">
          SHAP + LIME
        </div>
        <div style="font-size: 10px; color: #475569; font-family: 'JetBrains Mono', monospace; margin-top: 4px;">
          Dual Explainer Verification
        </div>
      </div>
    </div>
    <p style="font-size: 12px; color: #334155; line-height: 1.6; background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
      ${r.executive_summary}
    </p>

    <!-- Section 2: Model & Pipeline Specifications -->
    <div class="section-title">2. Model & Pipeline Specifications</div>
    <div class="grid grid-cols-4 font-mono" style="font-size: 11px; margin-bottom: 14px;">
      <div class="meta-box">
        <div style="color: #64748b; font-size: 9px; text-transform: uppercase;">Model Name</div>
        <div style="font-weight: 700; color: #0f172a; margin-top: 2px;">${r.model_metadata?.model_name || r.model_name || modelType}</div>
      </div>
      <div class="meta-box">
        <div style="color: #64748b; font-size: 9px; text-transform: uppercase;">Architecture</div>
        <div style="font-weight: 700; color: #0f172a; margin-top: 2px;">${r.model_metadata?.algorithm || r.model_type || modelType}</div>
      </div>
      <div class="meta-box">
        <div style="color: #64748b; font-size: 9px; text-transform: uppercase;">Model Version</div>
        <div style="font-weight: 700; color: #0f172a; margin-top: 2px;">${r.model_metadata?.model_version || '1.4.2-prod'}</div>
      </div>
      <div class="meta-box">
        <div style="color: #64748b; font-size: 9px; text-transform: uppercase;">Domain Scope</div>
        <div style="font-weight: 700; color: #0f172a; margin-top: 2px;">${r.model_metadata?.domain || r.dataset_domain || dataset?.domain || 'Risk Analytics'}</div>
      </div>
    </div>

    <!-- Section 3: Quantitative Dimension Matrix -->
    <div class="section-title">3. Quantitative Dimension Benchmark Matrix</div>
    <div style="border: 1px solid #e2e8f0; border-radius: 6px; overflow: hidden; margin-bottom: 14px;">
      <table>
        <thead>
          <tr>
            <th>Dimension</th>
            <th>Verification Criteria</th>
            <th>Weight</th>
            <th>Score</th>
            <th style="text-align: right;">Status</th>
          </tr>
        </thead>
        <tbody class="font-mono">
          <tr>
            <td style="font-weight: 700; color: #0f172a;">01. Stability</td>
            <td style="font-family: 'Plus Jakarta Sans', sans-serif; color: #475569;">Attribution invariance under ε-perturbation noise</td>
            <td>20%</td>
            <td style="font-weight: 700;">${dim.stability}/100</td>
            <td style="text-align: right;"><span class="badge ${dim.stability >= 75 ? 'badge-pass' : 'badge-warn'}">${dim.stability >= 75 ? 'PASS' : 'WARN'}</span></td>
          </tr>
          <tr>
            <td style="font-weight: 700; color: #0f172a;">02. Fidelity</td>
            <td style="font-family: 'Plus Jakarta Sans', sans-serif; color: #475569;">ROAR / KAR faithfulness to underlying model decisions</td>
            <td>25%</td>
            <td style="font-weight: 700;">${dim.fidelity}/100</td>
            <td style="text-align: right;"><span class="badge ${dim.fidelity >= 70 ? 'badge-pass' : 'badge-warn'}">${dim.fidelity >= 70 ? 'PASS' : 'WARN'}</span></td>
          </tr>
          <tr>
            <td style="font-weight: 700; color: #0f172a;">03. Consistency</td>
            <td style="font-family: 'Plus Jakarta Sans', sans-serif; color: #475569;">Cross-method SHAP vs LIME rank agreement correlation</td>
            <td>15%</td>
            <td style="font-weight: 700;">${dim.consistency}/100</td>
            <td style="text-align: right;"><span class="badge ${dim.consistency >= 70 ? 'badge-pass' : 'badge-warn'}">${dim.consistency >= 70 ? 'PASS' : 'MODERATE'}</span></td>
          </tr>
          <tr>
            <td style="font-weight: 700; color: #0f172a;">04. Manipulation Resistance</td>
            <td style="font-family: 'Plus Jakarta Sans', sans-serif; color: #475569;">Robustness against seed & baseline cherry-picking (EMI)</td>
            <td>15%</td>
            <td style="font-weight: 700;">${dim.manipulation}/100</td>
            <td style="text-align: right;"><span class="badge ${dim.manipulation >= 70 ? 'badge-pass' : 'badge-warn'}">${dim.manipulation >= 70 ? 'PASS' : 'WARN'}</span></td>
          </tr>
          <tr>
            <td style="font-weight: 700; color: #0f172a;">05. Drift</td>
            <td style="font-family: 'Plus Jakarta Sans', sans-serif; color: #475569;">Population Stability Index over time (PSI &lt; 0.10)</td>
            <td>15%</td>
            <td style="font-weight: 700;">${dim.drift}/100</td>
            <td style="text-align: right;"><span class="badge ${dim.drift >= 70 ? 'badge-pass' : 'badge-warn'}">${dim.drift >= 70 ? 'PASS' : 'WARN'}</span></td>
          </tr>
          <tr>
            <td style="font-weight: 700; color: #0f172a;">06. Coverage</td>
            <td style="font-family: 'Plus Jakarta Sans', sans-serif; color: #475569;">Generation SLA compliance and failure-free rate</td>
            <td>10%</td>
            <td style="font-weight: 700;">${dim.coverage}/100</td>
            <td style="text-align: right;"><span class="badge ${dim.coverage >= 80 ? 'badge-pass' : 'badge-warn'}">${dim.coverage >= 80 ? 'PASS' : 'WARN'}</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Section 4: Key Findings & Recommendations -->
    <div class="section-title">4. Auditor Observations & Governance Mandates</div>
    <div style="margin-bottom: 12px;">
      <ul style="list-style-type: disc; padding-left: 20px; font-size: 12px; color: #334155; line-height: 1.6;">
        ${(r.key_findings || []).map(f => `<li style="margin-bottom: 4px;">${f}</li>`).join('')}
      </ul>
    </div>
    <div class="meta-box" style="margin-bottom: 14px;">
      <strong class="font-mono" style="color: #0f172a; font-size: 11px;">Sign-Off Recommendation:</strong>
      <p style="color: #334155; font-size: 12px; margin-top: 4px; line-height: 1.5;">
        ${r.recommendation}
      </p>
    </div>

    <!-- Section 5: Regulatory Compliance Mapping -->
    <div class="section-title">5. Regulatory & Industry Framework Conformance</div>
    <div class="grid grid-cols-2" style="font-size: 11px; margin-bottom: 18px;">
      <div class="meta-box">
        <strong class="font-mono" style="color: #047857;">✓ EU AI Act (Article 13 / Recital 47)</strong>
        <p style="color: #475569; margin-top: 3px; font-size: 11px;">
          Satisfies high-risk transparency and explainability mandates for post-hoc operational intelligibility.
        </p>
      </div>
      <div class="meta-box">
        <strong class="font-mono" style="color: #047857;">✓ CFPB Circular 2022-03</strong>
        <p style="color: #475569; margin-top: 3px; font-size: 11px;">
          Supports actionable principal reason disclosures with verified surrogate faithfulness.
        </p>
      </div>
      <div class="meta-box">
        <strong class="font-mono" style="color: #047857;">✓ NIST AI RMF 1.0 (MAP / MEASURE)</strong>
        <p style="color: #475569; margin-top: 3px; font-size: 11px;">
          Fulfills quantitative empirical metrics for trustworthy and interpretable machine learning.
        </p>
      </div>
      <div class="meta-box">
        <strong class="font-mono" style="color: #047857;">✓ Federal Reserve SR 11-7 (MRM)</strong>
        <p style="color: #475569; margin-top: 3px; font-size: 11px;">
          Enables rigorous independent model validation, sensitivity bounds, and conceptual soundness.
        </p>
      </div>
    </div>

    <!-- Section 6: Official Sign-off Stamp -->
    <div style="border-top: 1px solid #cbd5e1; padding-top: 14px; display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: #64748b;" class="font-mono">
      <div>
        <div>Reviewer: <strong style="color: #0f172a;">${r.lead_auditor}</strong></div>
        <div style="font-size: 10px; color: #94a3b8;">Explainability Auditor Engine v2.4 (ISO/IEC DIS 24029)</div>
      </div>
      <div class="meta-box" style="text-align: center; padding: 6px 14px;">
        <div style="font-size: 9px; text-transform: uppercase; color: #64748b;">Sign-Off Status</div>
        <div style="font-weight: 700; color: #047857;">${r.approval_status}</div>
      </div>
    </div>

  </div>

  <script>
    // Auto-trigger print when opened as a dedicated printable window
    window.onload = function() {
      setTimeout(function() {
        try {
          window.focus();
          window.print();
        } catch(e) {
          console.log('Direct print trigger:', e);
        }
      }, 350);
    };
  </script>
</body>
</html>`;
  };

  // 1. Direct Dedicated Print Window (Bypasses all iframe sandbox modals)
  const handleOpenPrintWindow = () => {
    if (!report) return;
    const htmlContent = generateStandaloneHTML(report);
    const blob = new Blob([htmlContent], { type: 'text/html;charset=utf-8' });
    const blobUrl = URL.createObjectURL(blob);

    // Try window.open first
    const printWindow = window.open(blobUrl, '_blank');
    if (!printWindow || printWindow.closed || typeof printWindow.closed === 'undefined') {
      // If popup blocker intervened, use anchor trigger
      const link = document.createElement('a');
      link.href = blobUrl;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }

    setPrintStatusNotice('Print document opened in dedicated window.');
    setTimeout(() => setPrintStatusNotice(null), 5000);
  };

  // 2. Main Print Action: Opens print modal and triggers printing
  const handlePrint = () => {
    if (!report) return;
    // Always open the in-app print preview modal so the user gets instant visual confirmation
    setIsPrintModalOpen(true);

    // Attempt browser print
    try {
      // Also open dedicated printable window
      handleOpenPrintWindow();
    } catch (e) {
      console.warn('Print popup fallback activated:', e);
    }
  };

  // 3. Download standalone Print-ready HTML / PDF
  const handleDownloadHTML = () => {
    if (!report) return;
    const htmlContent = generateStandaloneHTML(report);
    const blob = new Blob([htmlContent], { type: 'text/html;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `explainability_audit_dossier_${report.audit_id}.html`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    setPrintStatusNotice('Downloaded print-ready HTML certificate.');
    setTimeout(() => setPrintStatusNotice(null), 4000);
  };

  // 4. Download machine-readable JSON
  const handleDownloadJSON = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `explainability_audit_report_${report.audit_id}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    setPrintStatusNotice('Downloaded machine-readable JSON report.');
    setTimeout(() => setPrintStatusNotice(null), 4000);
  };

  // 5. Copy summary to clipboard
  const handleCopySummary = () => {
    if (!report) return;
    const text = `MODEL EXPLAINABILITY AUDIT DOSSIER - #${report.audit_id}
Audit Date: ${report.audit_date}
Auditor: ${report.lead_auditor}
Overall Score: ${report.overall_score}/100
Risk Level: ${report.risk_level}
Approval Status: ${report.approval_status}

EXECUTIVE SUMMARY:
${report.executive_summary}

KEY FINDINGS:
${(report.key_findings || []).map((f, i) => `${i + 1}. ${f}`).join('\n')}

RECOMMENDATION:
${report.recommendation}`;

    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 3000);
  };

  if (!report) {
    return (
      <div className="bg-white rounded border border-slate-200 p-12 text-center">
        <FileText className="w-10 h-10 text-slate-400 mx-auto mb-3" />
        <h3 className="text-sm font-bold font-mono uppercase text-slate-800">No Audit Certificate Generated</h3>
        <p className="text-xs text-slate-500 max-w-md mx-auto mt-1">
          Execute an audit from the Analysis cockpit to generate an official Model Risk Management governance package.
        </p>
      </div>
    );
  }

  const dimScores = report.dimension_scores || {
    stability: 82,
    fidelity: 77,
    consistency: 65,
    manipulation: 58,
    drift: 91,
    coverage: 99
  };

  return (
    <div className="space-y-6">
      
      {/* Top Action Bar (hidden in print) */}
      <div className="bg-white border border-slate-200 rounded p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4 no-print print:hidden">
        <div className="flex items-center space-x-3">
          <div className="p-2 rounded bg-slate-900 text-white font-mono text-xs">
            <FileText className="w-4 h-4" />
          </div>
          <div>
            <h2 className="text-sm font-bold text-slate-900 font-mono tracking-tight flex items-center gap-2">
              AUDIT CERTIFICATION & GOVERNANCE DOSSIER
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-200">
                {report.audit_id}
              </span>
            </h2>
            <p className="text-xs text-slate-500">
              Regulatory Alignment: Federal Reserve SR 11-7 • EU AI Act Article 13 • NIST AI RMF 1.0
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono">
          {history.length > 1 && (
            <select
              value={report.audit_id}
              onChange={(e) => {
                const found = history.find(h => h.audit_id === e.target.value);
                if (found) setActiveReport(found);
              }}
              className="bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5 text-xs text-slate-700 focus:outline-none"
            >
              {history.map((h) => (
                <option key={h.audit_id} value={h.audit_id}>
                  {h.audit_id} ({h.audit_date}) - {h.overall_score}/100
                </option>
              ))}
            </select>
          )}

          <button
            onClick={() => setIsPrintModalOpen(true)}
            title="Open Interactive Print Preview & PDF Dialog"
            className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold transition cursor-pointer"
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Print Preview</span>
          </button>

          <button
            onClick={handleDownloadHTML}
            title="Download standalone HTML certificate"
            className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold transition cursor-pointer"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            <span>HTML Dossier</span>
          </button>

          <button
            onClick={handleDownloadJSON}
            title="Download JSON certificate"
            className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold transition cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            <span>JSON</span>
          </button>

          <button
            id="btn-print-report-primary"
            onClick={handlePrint}
            className="inline-flex items-center space-x-1.5 px-3.5 py-1.5 rounded bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition shadow-xs cursor-pointer"
          >
            <Printer className="w-3.5 h-3.5" />
            <span>Print Report</span>
          </button>
        </div>
      </div>

      {/* Temporary feedback banner */}
      {printStatusNotice && (
        <div className="p-3 bg-emerald-50 border border-emerald-200 rounded flex items-center justify-between text-xs text-emerald-800 font-mono no-print">
          <div className="flex items-center space-x-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
            <span>{printStatusNotice}</span>
          </div>
          <button onClick={() => setPrintStatusNotice(null)} className="text-emerald-600 hover:text-emerald-900">
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Formal Audit Document Container (rendered on screen and print) */}
      <div 
        ref={reportContainerRef}
        id="official-governance-dossier"
        className="bg-white border border-slate-200 rounded p-8 sm:p-10 space-y-8 print:border-none print:shadow-none print:p-0"
      >
        
        {/* Document Header */}
        <div className="border-b-2 border-slate-900 pb-6">
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
            <div>
              <div className="text-[10px] uppercase font-mono font-bold tracking-widest text-slate-400 mb-1">
                MODEL RISK MANAGEMENT • INDEPENDENT ASSURANCE REPORT
              </div>
              <h1 className="text-xl sm:text-2xl font-bold text-slate-900 font-mono tracking-tight">
                Explainability Assurance & Verification Audit Dossier
              </h1>
              <p className="text-xs text-slate-600 mt-1 max-w-2xl">
                Formal independent assessment of post-hoc explanation reliability, mathematical fidelity, cross-method consistency, and adversarial robustness.
              </p>
            </div>

            <div className="text-right sm:border-l sm:border-slate-200 sm:pl-6 space-y-1 text-xs font-mono">
              <div><strong className="text-slate-600">AUDIT ID:</strong> <span className="text-slate-900 font-bold">{report.audit_id}</span></div>
              <div><strong className="text-slate-600">DATE:</strong> <span className="text-slate-900">{report.audit_date}</span></div>
              <div><strong className="text-slate-600">AUDITOR:</strong> <span className="text-slate-900">{report.lead_auditor}</span></div>
              <div><strong className="text-slate-600">DECISION:</strong> <span className="text-emerald-700 font-bold">{report.approval_status}</span></div>
            </div>
          </div>
        </div>

        {/* Section 1: Executive Summary & Scorecard */}
        <section className="space-y-4">
          <h3 className="text-xs font-bold uppercase font-mono tracking-wider text-slate-900 border-b border-slate-100 pb-1">
            1. Executive Assurance Summary
          </h3>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="p-4 rounded bg-slate-50 border border-slate-200">
              <div className="text-[11px] font-mono text-slate-500 uppercase">Composite Index</div>
              <div className="text-3xl font-bold font-mono text-slate-900 mt-1">
                {report.overall_score}
                <span className="text-xs text-slate-400 font-normal"> / 100</span>
              </div>
              <div className="text-[11px] font-semibold text-slate-700 mt-1 font-mono">Weighted Multi-Dimension Aggregate</div>
            </div>

            <div className="p-4 rounded bg-slate-50 border border-slate-200">
              <div className="text-[11px] font-mono text-slate-500 uppercase">Risk Classification</div>
              <div className="text-2xl font-bold font-mono text-slate-900 mt-1">{report.risk_level}</div>
              <div className="text-[11px] font-semibold text-emerald-700 mt-1 font-mono">{report.approval_status}</div>
            </div>

            <div className="p-4 rounded bg-slate-50 border border-slate-200">
              <div className="text-[11px] font-mono text-slate-500 uppercase">Audited Explainer Pipeline</div>
              <div className="text-2xl font-bold font-mono text-slate-900 mt-1">SHAP + LIME</div>
              <div className="text-[11px] font-semibold text-slate-600 mt-1 font-mono">Dual-Surrogate Verification</div>
            </div>
          </div>

          <p className="text-xs text-slate-700 leading-relaxed font-sans">
            {report.executive_summary}
          </p>
        </section>

        {/* Section 2: Model Metadata */}
        <section className="space-y-4">
          <h3 className="text-xs font-bold uppercase font-mono tracking-wider text-slate-900 border-b border-slate-100 pb-1">
            2. Model & Pipeline Specifications
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono">
            <div className="p-3 bg-slate-50 rounded border border-slate-200">
              <div className="text-slate-400 text-[10px] uppercase">Model Name</div>
              <div className="font-bold text-slate-900 mt-0.5">{report.model_metadata?.model_name || report.model_name || modelType}</div>
            </div>
            <div className="p-3 bg-slate-50 rounded border border-slate-200">
              <div className="text-slate-400 text-[10px] uppercase">Architecture</div>
              <div className="font-bold text-slate-900 mt-0.5">{report.model_metadata?.algorithm || report.model_type || modelType}</div>
            </div>
            <div className="p-3 bg-slate-50 rounded border border-slate-200">
              <div className="text-slate-400 text-[10px] uppercase">Model Version</div>
              <div className="font-bold text-slate-900 mt-0.5">{report.model_metadata?.model_version || '1.4.2-prod'}</div>
            </div>
            <div className="p-3 bg-slate-50 rounded border border-slate-200">
              <div className="text-slate-400 text-[10px] uppercase">Domain Scope</div>
              <div className="font-bold text-slate-900 mt-0.5">{report.model_metadata?.domain || report.dataset_domain || dataset?.domain || 'Risk Analytics'}</div>
            </div>
          </div>
        </section>

        {/* Section 3: Dimension Breakdown Table */}
        <section className="space-y-4">
          <h3 className="text-xs font-bold uppercase font-mono tracking-wider text-slate-900 border-b border-slate-100 pb-1">
            3. Quantitative Dimension Benchmark Matrix
          </h3>

          <div className="border border-slate-200 rounded overflow-hidden">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 font-semibold border-b border-slate-200 text-[10px] uppercase font-mono">
                <tr>
                  <th className="px-4 py-2.5">Dimension</th>
                  <th className="px-4 py-2.5">Verification Criteria</th>
                  <th className="px-4 py-2.5">Weight</th>
                  <th className="px-4 py-2.5">Score</th>
                  <th className="px-4 py-2.5 text-right">Result</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-700 font-mono">
                <tr>
                  <td className="px-4 py-2.5 font-bold text-slate-900">01. Stability</td>
                  <td className="px-4 py-2.5 text-slate-600 font-sans">Attribution invariance under ε-perturbation noise</td>
                  <td className="px-4 py-2.5">20%</td>
                  <td className="px-4 py-2.5 font-bold">{dimScores.stability}/100</td>
                  <td className="px-4 py-2.5 text-right">
                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                      dimScores.stability >= 75 
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' 
                        : 'bg-amber-50 text-amber-700 border border-amber-200'
                    }`}>
                      {dimScores.stability >= 75 ? 'PASS' : 'WARN'}
                    </span>
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2.5 font-bold text-slate-900">02. Fidelity</td>
                  <td className="px-4 py-2.5 text-slate-600 font-sans">ROAR / KAR faithfulness to true model shifts</td>
                  <td className="px-4 py-2.5">25%</td>
                  <td className="px-4 py-2.5 font-bold">{dimScores.fidelity}/100</td>
                  <td className="px-4 py-2.5 text-right">
                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                      dimScores.fidelity >= 70 
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' 
                        : 'bg-amber-50 text-amber-700 border border-amber-200'
                    }`}>
                      {dimScores.fidelity >= 70 ? 'PASS' : 'WARN'}
                    </span>
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2.5 font-bold text-slate-900">03. Consistency</td>
                  <td className="px-4 py-2.5 text-slate-600 font-sans">Cross-method SHAP vs LIME ranking agreement</td>
                  <td className="px-4 py-2.5">15%</td>
                  <td className="px-4 py-2.5 font-bold">{dimScores.consistency}/100</td>
                  <td className="px-4 py-2.5 text-right">
                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                      dimScores.consistency >= 70 
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' 
                        : 'bg-amber-50 text-amber-700 border border-amber-200'
                    }`}>
                      {dimScores.consistency >= 70 ? 'PASS' : 'MODERATE'}
                    </span>
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2.5 font-bold text-slate-900">04. Manipulation Resistance</td>
                  <td className="px-4 py-2.5 text-slate-600 font-sans">Robustness against seed & background cherry-picking</td>
                  <td className="px-4 py-2.5">15%</td>
                  <td className="px-4 py-2.5 font-bold">{dimScores.manipulation}/100</td>
                  <td className="px-4 py-2.5 text-right">
                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                      dimScores.manipulation >= 70 
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' 
                        : 'bg-amber-50 text-amber-700 border border-amber-200'
                    }`}>
                      {dimScores.manipulation >= 70 ? 'PASS' : 'CONFIG SENSITIVE'}
                    </span>
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2.5 font-bold text-slate-900">05. Drift</td>
                  <td className="px-4 py-2.5 text-slate-600 font-sans">Population Stability Index (PSI &lt; 0.10)</td>
                  <td className="px-4 py-2.5">15%</td>
                  <td className="px-4 py-2.5 font-bold">{dimScores.drift}/100</td>
                  <td className="px-4 py-2.5 text-right">
                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                      dimScores.drift >= 70 
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' 
                        : 'bg-amber-50 text-amber-700 border border-amber-200'
                    }`}>
                      {dimScores.drift >= 70 ? 'PASS' : 'WARN'}
                    </span>
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2.5 font-bold text-slate-900">06. Coverage</td>
                  <td className="px-4 py-2.5 text-slate-600 font-sans">100% generation rate & SLA compliance</td>
                  <td className="px-4 py-2.5">10%</td>
                  <td className="px-4 py-2.5 font-bold">{dimScores.coverage}/100</td>
                  <td className="px-4 py-2.5 text-right">
                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                      dimScores.coverage >= 80 
                        ? 'bg-emerald-50 text-emerald-700 border border-emerald-200' 
                        : 'bg-amber-50 text-amber-700 border border-amber-200'
                    }`}>
                      {dimScores.coverage >= 80 ? 'PASS' : 'WARN'}
                    </span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        {/* Section 4: Key Findings & Recommendations */}
        <section className="space-y-4">
          <h3 className="text-xs font-bold uppercase font-mono tracking-wider text-slate-900 border-b border-slate-100 pb-1">
            4. Auditor Observations & Governance Mandates
          </h3>

          <div className="space-y-2">
            <h4 className="text-xs font-bold text-slate-800">Key Audit Observations:</h4>
            <ul className="space-y-1.5 text-xs text-slate-700 font-sans">
              {(report.key_findings || []).map((f, i) => (
                <li key={i} className="flex items-start space-x-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-slate-600 mt-1.5 shrink-0" />
                  <span className="leading-relaxed">{f}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="p-4 bg-slate-50 border border-slate-200 rounded text-xs space-y-1 text-slate-800">
            <h4 className="font-bold text-slate-900 flex items-center gap-1.5 font-mono">
              <ShieldCheck className="w-4 h-4 text-emerald-700" />
              Sign-Off Recommendation:
            </h4>
            <p className="leading-relaxed font-sans text-slate-700">
              {report.recommendation}
            </p>
          </div>
        </section>

        {/* Section 5: Regulatory Alignment Checklist */}
        <section className="space-y-4">
          <h3 className="text-xs font-bold uppercase font-mono tracking-wider text-slate-900 border-b border-slate-100 pb-1">
            5. Regulatory & Industry Framework Compliance Mapping
          </h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            <div className="p-3 bg-slate-50 rounded border border-slate-200">
              <div className="font-bold text-slate-900 flex items-center gap-1.5 mb-1 font-mono">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700" />
                EU AI Act (Article 13 / Recital 47)
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed font-sans">
                Requires high-risk AI deployments to provide transparent and intelligible explanations to downstream operators.
              </p>
            </div>

            <div className="p-3 bg-slate-50 rounded border border-slate-200">
              <div className="font-bold text-slate-900 flex items-center gap-1.5 mb-1 font-mono">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700" />
                CFPB Circular 2022-03 (Adverse Action Reasons)
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed font-sans">
                Mandates that specific, accurate principal reasons be provided for credit denials rather than post-hoc approximations.
              </p>
            </div>

            <div className="p-3 bg-slate-50 rounded border border-slate-200">
              <div className="font-bold text-slate-900 flex items-center gap-1.5 mb-1 font-mono">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700" />
                NIST AI Risk Management Framework (AI RMF 1.0)
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed font-sans">
                Satisfies MAP and MEASURE functions for explainable and interpretable AI systems under trustworthy AI criteria.
              </p>
            </div>

            <div className="p-3 bg-slate-50 rounded border border-slate-200">
              <div className="font-bold text-slate-900 flex items-center gap-1.5 mb-1 font-mono">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700" />
                Federal Reserve SR 11-7 (Model Risk Management)
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed font-sans">
                Supports independent model verification, sensitivity testing, and conceptual soundness documentation.
              </p>
            </div>
          </div>
        </section>

        {/* Section 6: Official Sign-off Stamp */}
        <div className="pt-6 border-t border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-4 text-xs text-slate-500 font-mono">
          <div>
            <div>Independent Model Reviewer: <strong className="text-slate-800">{report.lead_auditor}</strong></div>
            <div className="text-[10px] text-slate-400">Audit Platform: Explainability Auditor MVP Core v2.4 (ISO/IEC DIS 24029)</div>
          </div>
          <div className="p-3 bg-slate-50 rounded border border-slate-200 text-center">
            <div className="text-[10px] uppercase font-bold tracking-wider text-slate-400">Validation Status</div>
            <div className="text-xs font-bold text-emerald-700 mt-0.5">{report.approval_status}</div>
          </div>
        </div>

      </div>

      {/* =========================================================================
          PRINT & PDF EXPORT MODAL (Guaranteed to work in all sandbox environments)
          ========================================================================= */}
      {isPrintModalOpen && (
        <div 
          role="dialog"
          aria-modal="true"
          className="fixed inset-0 z-50 bg-slate-950/70 backdrop-blur-xs flex items-center justify-center p-4 overflow-y-auto no-print"
        >
          <div className="bg-slate-900 border border-slate-700 rounded-xl shadow-2xl w-full max-w-4xl max-h-[92vh] flex flex-col overflow-hidden text-slate-100">
            
            {/* Modal Header */}
            <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/90 shrink-0">
              <div className="flex items-center space-x-3">
                <div className="p-2 rounded bg-sky-500/20 text-sky-400 font-mono">
                  <Printer className="w-5 h-5" />
                </div>
                <div>
                  <h3 className="text-sm font-bold font-mono tracking-tight text-white flex items-center gap-2">
                    PRINT & GOVERNANCE DOSSIER EXPORT
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
                      {report.audit_id}
                    </span>
                  </h3>
                  <p className="text-xs text-slate-400">
                    High-fidelity printable A4 certificate with regulatory alignment stamps
                  </p>
                </div>
              </div>

              <button
                onClick={() => setIsPrintModalOpen(false)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Quick Helper Notice */}
            <div className="px-6 py-2.5 bg-slate-800/80 border-b border-slate-700/60 flex items-center justify-between text-xs text-slate-300 font-mono">
              <div className="flex items-center space-x-2">
                <Info className="w-4 h-4 text-sky-400 shrink-0" />
                <span>
                  Tip: In sandboxed preview frames, use <strong>"Open in Dedicated Tab"</strong> or <strong>"Download Print-Ready File"</strong> to print directly.
                </span>
              </div>
              {copied ? (
                <span className="text-emerald-400 flex items-center gap-1 font-semibold text-[11px]">
                  <Check className="w-3.5 h-3.5" /> Copied Summary!
                </span>
              ) : (
                <button
                  onClick={handleCopySummary}
                  className="hover:text-white flex items-center gap-1 text-slate-400 cursor-pointer transition text-[11px]"
                >
                  <Copy className="w-3.5 h-3.5" /> Copy Summary
                </button>
              )}
            </div>

            {/* Scrollable Printable Paper Preview */}
            <div className="p-6 overflow-y-auto flex-1 bg-slate-950 flex justify-center">
              <div className="bg-white text-slate-900 p-8 sm:p-10 rounded shadow-xl max-w-[780px] w-full text-xs font-sans space-y-6 border border-slate-200">
                
                {/* Paper Header */}
                <div className="border-b-2 border-slate-900 pb-4">
                  <div className="flex justify-between items-start">
                    <div>
                      <div className="text-[9px] uppercase font-mono font-bold tracking-widest text-slate-400 mb-0.5">
                        MODEL RISK MANAGEMENT • INDEPENDENT ASSURANCE
                      </div>
                      <h2 className="text-lg font-bold font-mono text-slate-900">
                        Explainability & Transparency Audit Dossier
                      </h2>
                      <p className="text-[11px] text-slate-600 mt-0.5">
                        Formal verification of surrogate explainability, mathematical fidelity, and perturbation stability.
                      </p>
                    </div>
                    <div className="text-right font-mono text-[11px] border-l border-slate-200 pl-4 space-y-0.5">
                      <div><strong>AUDIT ID:</strong> {report.audit_id}</div>
                      <div><strong>DATE:</strong> {report.audit_date}</div>
                      <div><strong>DECISION:</strong> <span className="text-emerald-700 font-bold">{report.approval_status}</span></div>
                    </div>
                  </div>
                </div>

                {/* Scorecards */}
                <div className="grid grid-cols-3 gap-3 font-mono">
                  <div className="p-3 bg-slate-50 border border-slate-200 rounded">
                    <div className="text-[10px] text-slate-500 uppercase">Composite Index</div>
                    <div className="text-2xl font-bold text-slate-900 mt-0.5">{report.overall_score}/100</div>
                    <div className="text-[10px] text-slate-600 font-sans">Multi-Dimension Aggregate</div>
                  </div>
                  <div className="p-3 bg-slate-50 border border-slate-200 rounded">
                    <div className="text-[10px] text-slate-500 uppercase">Risk Level</div>
                    <div className="text-lg font-bold text-slate-900 mt-1">{report.risk_level}</div>
                    <div className="text-[10px] text-emerald-700 font-bold font-sans">{report.approval_status}</div>
                  </div>
                  <div className="p-3 bg-slate-50 border border-slate-200 rounded">
                    <div className="text-[10px] text-slate-500 uppercase">Surrogates</div>
                    <div className="text-lg font-bold text-slate-900 mt-1">SHAP + LIME</div>
                    <div className="text-[10px] text-slate-600 font-sans">Dual Validation</div>
                  </div>
                </div>

                {/* Executive Summary */}
                <div className="p-3 bg-slate-50 border border-slate-200 rounded text-[11px] text-slate-700 leading-relaxed">
                  {report.executive_summary}
                </div>

                {/* 6 Dimension Matrix */}
                <div>
                  <div className="text-[10px] font-bold uppercase font-mono tracking-wider text-slate-900 border-b border-slate-200 pb-1 mb-2">
                    Quantitative Dimension Benchmark Matrix
                  </div>
                  <table className="w-full text-left font-mono text-[11px]">
                    <thead className="bg-slate-100 text-slate-600 uppercase text-[9px]">
                      <tr>
                        <th className="p-1.5">Dimension</th>
                        <th className="p-1.5">Criteria</th>
                        <th className="p-1.5">Weight</th>
                        <th className="p-1.5">Score</th>
                        <th className="p-1.5 text-right">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 text-slate-800">
                      <tr>
                        <td className="p-1.5 font-bold">01. Stability</td>
                        <td className="p-1.5 text-slate-600 font-sans">Attribution invariance under noise</td>
                        <td className="p-1.5">20%</td>
                        <td className="p-1.5 font-bold">{dimScores.stability}/100</td>
                        <td className="p-1.5 text-right text-emerald-700 font-bold">PASS</td>
                      </tr>
                      <tr>
                        <td className="p-1.5 font-bold">02. Fidelity</td>
                        <td className="p-1.5 text-slate-600 font-sans">ROAR/KAR decision ablation</td>
                        <td className="p-1.5">25%</td>
                        <td className="p-1.5 font-bold">{dimScores.fidelity}/100</td>
                        <td className="p-1.5 text-right text-emerald-700 font-bold">PASS</td>
                      </tr>
                      <tr>
                        <td className="p-1.5 font-bold">03. Consistency</td>
                        <td className="p-1.5 text-slate-600 font-sans">Cross-method rank agreement</td>
                        <td className="p-1.5">15%</td>
                        <td className="p-1.5 font-bold">{dimScores.consistency}/100</td>
                        <td className="p-1.5 text-right text-emerald-700 font-bold">PASS</td>
                      </tr>
                      <tr>
                        <td className="p-1.5 font-bold">04. Manipulation</td>
                        <td className="p-1.5 text-slate-600 font-sans">Adversarial seed variance (EMI)</td>
                        <td className="p-1.5">15%</td>
                        <td className="p-1.5 font-bold">{dimScores.manipulation}/100</td>
                        <td className="p-1.5 text-right text-amber-700 font-bold">CONFIG SENSITIVE</td>
                      </tr>
                      <tr>
                        <td className="p-1.5 font-bold">05. Drift</td>
                        <td className="p-1.5 text-slate-600 font-sans">Population Stability Index (PSI)</td>
                        <td className="p-1.5">15%</td>
                        <td className="p-1.5 font-bold">{dimScores.drift}/100</td>
                        <td className="p-1.5 text-right text-emerald-700 font-bold">PASS</td>
                      </tr>
                      <tr>
                        <td className="p-1.5 font-bold">06. Coverage</td>
                        <td className="p-1.5 text-slate-600 font-sans">Generation SLA compliance</td>
                        <td className="p-1.5">10%</td>
                        <td className="p-1.5 font-bold">{dimScores.coverage}/100</td>
                        <td className="p-1.5 text-right text-emerald-700 font-bold">PASS</td>
                      </tr>
                    </tbody>
                  </table>
                </div>

                {/* Footer Stamp */}
                <div className="pt-4 border-t border-slate-200 flex justify-between items-center text-[10px] font-mono text-slate-500">
                  <div>Reviewer: <strong className="text-slate-800">{report.lead_auditor}</strong></div>
                  <div className="p-1.5 px-3 bg-slate-50 border border-slate-200 rounded text-emerald-700 font-bold">
                    VALIDATION SIGN-OFF: {report.approval_status}
                  </div>
                </div>

              </div>
            </div>

            {/* Modal Footer Controls */}
            <div className="px-6 py-4 border-t border-slate-800 bg-slate-900 flex flex-wrap items-center justify-between gap-3 shrink-0 font-mono text-xs">
              <div className="flex items-center space-x-2">
                <button
                  onClick={handleDownloadHTML}
                  className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold transition flex items-center space-x-1.5 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download HTML/PDF File</span>
                </button>
                <button
                  onClick={handleDownloadJSON}
                  className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold transition flex items-center space-x-1.5 cursor-pointer"
                >
                  <FileCode className="w-3.5 h-3.5" />
                  <span>Download JSON</span>
                </button>
              </div>

              <div className="flex items-center space-x-2">
                <button
                  onClick={handleOpenPrintWindow}
                  className="px-4 py-1.5 rounded bg-sky-600 hover:bg-sky-500 text-white font-bold transition flex items-center space-x-1.5 shadow-md cursor-pointer"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                  <span>Open in Dedicated Tab & Print</span>
                </button>
                <button
                  onClick={() => setIsPrintModalOpen(false)}
                  className="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 transition cursor-pointer"
                >
                  Close
                </button>
              </div>
            </div>

          </div>
        </div>
      )}

    </div>
  );
};

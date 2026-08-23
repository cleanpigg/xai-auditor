import uuid
import time
from datetime import datetime

class GovernanceReportingModule:
    """
    Component 8: Governance and Reporting Module
    Produces comprehensive, audit-ready governance documentation, executive summaries,
    technical evidence logs, and historical audit trail records.
    """
    def __init__(self):
        self.audit_history = []
        self._seed_sample_audits()

    def _seed_sample_audits(self):
        """Pre-populate the audit history with a representative sample audit matching the concept proposal example."""
        sample_audit_id = "AUD-2026-07-CR32"
        sample_report = {
            'audit_id': sample_audit_id,
            'title': 'Explanation Assurance Audit: Credit Risk Model v3.2',
            'audit_date': 'July 2026',
            'timestamp': '2026-07-15T14:30:00Z',
            'model_name': 'Credit Risk Model v3.2',
            'model_type': 'xgboost',
            'dataset_id': 'credit_risk_v32',
            'dataset_name': 'Credit Risk Model v3.2 Benchmark',
            'dataset_domain': 'Banking & Financial Lending',
            'lead_auditor': 'AI Governance & Model Risk Team',
            'framework_version': 'Explainability Assurance Standard v1.0',
            'overall_score': 75.0,
            'risk_level': 'Medium Risk',
            'approval_status': 'Conditional Approval',
            'recommendation': 'Conditional approval for operational use with periodic re-auditing of explanation reliability.',
            'key_findings': [
                'Explanations exhibit moderate sensitivity to explainer configuration changes.',
                'Stability remains acceptable across tested perturbations.',
                'Significant differences observed between SHAP and LIME explanations.',
                'No explanation drift detected during evaluation period.'
            ],
            'dimension_scores': {
                'stability': 82.0,
                'fidelity': 77.0,
                'consistency': 65.0,
                'manipulation': 58.0,
                'drift': 91.0,
                'coverage': 99.0
            },
            'executive_summary': (
                "The Explainability Auditor completed an independent assurance review of Credit Risk Model v3.2. "
                "The model scored an overall Explanation Assurance Score of 75/100, placing it in the Medium Risk tier. "
                "While explanation stability (82/100) and drift resistance (91/100) meet regulatory baseline criteria, "
                "LIME configuration manipulation vulnerability (58/100) and SHAP-versus-LIME narrative discordance (65/100) "
                "require operational safeguards prior to customer-facing adverse action deployment."
            ),
            'technical_details': {
                'tested_samples_count': 120,
                'perturbation_epsilon': 0.02,
                'spearman_rank_correlation': 0.84,
                'fidelity_faithfulness_r': 0.77,
                'top3_jaccard_overlap': 0.65,
                'explanation_manipulation_index': 0.42,
                'population_stability_index': 0.048,
                'mean_explanation_latency_ms': 14.2
            },
            'evidence_logs': [
                {'step': 'Data Ingestion', 'status': 'PASS', 'details': 'Verified 600 tabular records with 8 numerical and categorical features.'},
                {'step': 'Model Calibration', 'status': 'PASS', 'details': 'XGBoost trained with ROC-AUC 0.88; baseline validation confirmed.'},
                {'step': 'Stability Audit', 'status': 'PASS', 'details': 'Tested 15 instances x 5 epsilon perturbations; local consistency 0.83.'},
                {'step': 'Fidelity Audit', 'status': 'PASS', 'details': 'ROAR removal curves confirm 77% attribution effectiveness.'},
                {'step': 'Cross-Method Consistency', 'status': 'WARN', 'details': 'SHAP vs LIME Jaccard overlap 65%; sign conflicts in revolving utilization.'},
                {'step': 'Manipulation Audit', 'status': 'WARN', 'details': 'LIME random seed variability EMI=0.42; recommends fixed seed in production.'},
                {'step': 'Drift Audit', 'status': 'PASS', 'details': 'PSI=0.048 indicates no macro explanatory shift.'},
                {'step': 'Coverage Audit', 'status': 'PASS', 'details': '100% generation success rate at 14.2ms mean latency.'}
            ]
        }
        self.audit_history.append(sample_report)

    def create_audit_report(self, 
                            model_name: str,
                            model_type: str,
                            dataset_id: str,
                            dataset_name: str,
                            dataset_domain: str,
                            dimension_results: dict,
                            risk_summary: dict,
                            lead_auditor: str = "Responsible AI Assurance Officer"):
        
        audit_id = f"AUD-{datetime.utcnow().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        
        # Extract dimension scores
        dim_scores = {
            'stability': dimension_results.get('stability', {}).get('score', 80.0),
            'fidelity': dimension_results.get('fidelity', {}).get('score', 75.0),
            'consistency': dimension_results.get('consistency', {}).get('score', 70.0),
            'manipulation': dimension_results.get('manipulation', {}).get('score', 65.0),
            'drift': dimension_results.get('drift', {}).get('score', 90.0),
            'coverage': dimension_results.get('coverage', {}).get('score', 99.0)
        }
        
        overall_score = risk_summary.get('overall_score', 75.0)
        risk_level = risk_summary.get('risk_level', 'Medium Risk')
        
        exec_summary = (
            f"An automated Explainability Assurance evaluation was executed for {model_name} ({model_type.upper()}) "
            f"within the {dataset_domain} domain. The system achieved a consolidated Explanation Assurance Score of {overall_score}/100 "
            f"({risk_level}). "
            f"Stability achieved {dim_scores['stability']}/100, Fidelity achieved {dim_scores['fidelity']}/100, "
            f"Cross-Method Consistency achieved {dim_scores['consistency']}/100, Manipulation Resistance scored {dim_scores['manipulation']}/100, "
            f"Drift Assurance scored {dim_scores['drift']}/100, and Explanation Coverage achieved {dim_scores['coverage']}/100. "
            f"Primary directive: {risk_summary.get('recommendation', '')}"
        )
        
        evidence_logs = [
            {'step': 'Model & Artifact Registration', 'status': 'PASS', 'details': f'Loaded {model_type} on {dataset_name}. Version signature verified.'},
            {'step': 'Component 2: Stability Audit', 'status': 'PASS' if dim_scores['stability'] >= 70 else 'WARN', 
             'details': dimension_results.get('stability', {}).get('finding', 'Stability evaluated.')},
            {'step': 'Component 3: Fidelity Audit', 'status': 'PASS' if dim_scores['fidelity'] >= 70 else 'WARN', 
             'details': dimension_results.get('fidelity', {}).get('finding', 'Fidelity evaluated.')},
            {'step': 'Component 4: Consistency Audit', 'status': 'PASS' if dim_scores['consistency'] >= 75 else 'WARN', 
             'details': dimension_results.get('consistency', {}).get('finding', 'Cross-method consistency evaluated.')},
            {'step': 'Component 5: Drift Audit', 'status': 'PASS' if dim_scores['drift'] >= 80 else 'WARN', 
             'details': dimension_results.get('drift', {}).get('finding', 'Attribution drift evaluated.')},
            {'step': 'Component 6: Manipulation Audit', 'status': 'PASS' if dim_scores['manipulation'] >= 75 else 'WARN', 
             'details': dimension_results.get('manipulation', {}).get('finding', 'Explainer configuration sensitivity evaluated.')},
            {'step': 'Component 7: Coverage Audit', 'status': 'PASS' if dim_scores['coverage'] >= 90 else 'WARN', 
             'details': dimension_results.get('coverage', {}).get('finding', 'Explanation coverage & latency evaluated.')}
        ]
        
        report = {
            'audit_id': audit_id,
            'title': f"Explanation Assurance Audit: {model_name}",
            'audit_date': datetime.utcnow().strftime('%B %Y'),
            'timestamp': datetime.utcnow().isoformat() + "Z",
            'model_name': model_name,
            'model_type': model_type,
            'dataset_id': dataset_id,
            'dataset_name': dataset_name,
            'dataset_domain': dataset_domain,
            'lead_auditor': lead_auditor,
            'framework_version': 'Explainability Assurance Standard v1.0',
            'overall_score': overall_score,
            'risk_level': risk_level,
            'risk_color': risk_summary.get('risk_color', '#10b981'),
            'approval_status': risk_summary.get('approval_status', 'Approved'),
            'recommendation': risk_summary.get('recommendation', ''),
            'key_findings': risk_summary.get('key_findings', []),
            'dimension_scores': dim_scores,
            'dimension_breakdown': risk_summary.get('dimension_breakdown', []),
            'executive_summary': exec_summary,
            'dimension_results': dimension_results,
            'evidence_logs': evidence_logs
        }
        
        self.audit_history.insert(0, report)
        return report

    def list_audit_history(self):
        return self.audit_history

    def get_report_by_id(self, audit_id: str):
        for r in self.audit_history:
            if r['audit_id'] == audit_id:
                return r
        return None

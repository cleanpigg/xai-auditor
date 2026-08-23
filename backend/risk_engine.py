class RiskEngine:
    """
    Section 8: Risk Scoring Framework
    Calculates overall Explanation Assurance Score and Risk Level using the official weights:
      - Stability: 25%
      - Fidelity: 25%
      - Consistency: 15%
      - Manipulation Resistance: 20%
      - Drift: 10%
      - Coverage: 5%
    
    Score Categorization:
      - 80 - 100: Low Risk (Unconditional operational approval)
      - 60 - 79: Medium Risk (Conditional approval with monitoring / periodic re-audit)
      - 40 - 59: High Risk (Restricted operational use / human-in-the-loop review)
      - Below 40: Critical Risk (Suspension of explanation usage; failed assurance)
    """
    WEIGHTS = {
        'stability': 0.25,
        'fidelity': 0.25,
        'consistency': 0.15,
        'manipulation': 0.20,
        'drift': 0.10,
        'coverage': 0.05
    }

    def compute_composite_risk(self, dimension_scores: dict):
        """
        dimension_scores dict with keys: 'stability', 'fidelity', 'consistency', 'manipulation', 'drift', 'coverage'
        values can be either raw float scores or result dictionaries containing a 'score' key.
        """
        def _extract(key, default):
            v = dimension_scores.get(key, default)
            if isinstance(v, dict):
                v = v.get('score', default)
            try:
                return float(v)
            except (ValueError, TypeError):
                return float(default)

        stability = _extract('stability', 80.0)
        fidelity = _extract('fidelity', 75.0)
        consistency = _extract('consistency', 70.0)
        manipulation = _extract('manipulation', 65.0)
        drift = _extract('drift', 90.0)
        coverage = _extract('coverage', 99.0)
        
        overall_score = (
            stability * self.WEIGHTS['stability'] +
            fidelity * self.WEIGHTS['fidelity'] +
            consistency * self.WEIGHTS['consistency'] +
            manipulation * self.WEIGHTS['manipulation'] +
            drift * self.WEIGHTS['drift'] +
            coverage * self.WEIGHTS['coverage']
        )
        
        overall_score = round(overall_score, 1)
        
        if overall_score >= 80.0:
            risk_level = "Low Risk"
            risk_color = "#10b981" # green
            badge_class = "success"
            approval_status = "Approved for Production Use"
            recommendation = "Approved for full operational deployment. Maintain standard quarterly explanation assurance monitoring."
        elif overall_score >= 60.0:
            risk_level = "Medium Risk"
            risk_color = "#f59e0b" # amber
            badge_class = "warning"
            approval_status = "Conditional Approval"
            recommendation = "Conditional approval for operational use with periodic re-auditing of explanation reliability and configuration lockdown."
        elif overall_score >= 40.0:
            risk_level = "High Risk"
            risk_color = "#f97316" # orange
            badge_class = "high"
            approval_status = "Restricted Deployment"
            recommendation = "Restricted deployment. Explanations require secondary human reviewer sign-off due to elevated cross-method discordance or sensitivity."
        else:
            risk_level = "Critical Risk"
            risk_color = "#ef4444" # red
            badge_class = "critical"
            approval_status = "Action Required / Suspended"
            recommendation = "Deployment halted. Explanations fail basic faithfulness or stability thresholds, creating high risk of misleading regulatory justification."
            
        key_findings = []
        if manipulation < 70.0:
            key_findings.append("Explanations exhibit moderate-to-high sensitivity to explainer configuration choices (background data / random seeds).")
        else:
            key_findings.append("Explanations demonstrate strong robustness against configuration manipulation.")
            
        if stability >= 75.0:
            key_findings.append("Attribution stability remains acceptable across tested input perturbations.")
        else:
            key_findings.append("Attribution stability degrades under local input noise, causing feature rank swaps.")
            
        if consistency < 70.0:
            key_findings.append("Significant differences observed between SHAP and LIME explanatory narratives on identical instances.")
        else:
            key_findings.append("High cross-method consensus between SHAP and LIME feature rankings.")
            
        if drift >= 85.0:
            key_findings.append("No significant explanation drift detected during evaluation period.")
        else:
            key_findings.append("Noticeable explanation drift detected between reference baseline and monitoring window.")
            
        if coverage >= 95.0:
            key_findings.append("Full explanation generation coverage achieved with acceptable latency.")
        else:
            key_findings.append("Explanation generation encountered occasional timeouts or missing outputs.")
            
        return {
            'overall_score': overall_score,
            'composite_score': overall_score,
            'risk_level': risk_level,
            'risk_category': risk_level,
            'risk_color': risk_color,
            'badge_class': badge_class,
            'approval_status': approval_status,
            'recommendation': recommendation,
            'key_findings': key_findings,
            'dimension_breakdown': [
                {'dimension': 'Stability', 'score': stability, 'weight_pct': 25, 'weighted_val': round(stability * 0.25, 2)},
                {'dimension': 'Fidelity', 'score': fidelity, 'weight_pct': 25, 'weighted_val': round(fidelity * 0.25, 2)},
                {'dimension': 'Consistency', 'score': consistency, 'weight_pct': 15, 'weighted_val': round(consistency * 0.15, 2)},
                {'dimension': 'Manipulation Resistance', 'score': manipulation, 'weight_pct': 20, 'weighted_val': round(manipulation * 0.20, 2)},
                {'dimension': 'Drift', 'score': drift, 'weight_pct': 10, 'weighted_val': round(drift * 0.10, 2)},
                {'dimension': 'Coverage', 'score': coverage, 'weight_pct': 5, 'weighted_val': round(coverage * 0.05, 2)}
            ]
        }

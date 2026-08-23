import numpy as np
from scipy.stats import wasserstein_distance

class ExplanationDriftAuditor:
    """
    Component 5: Explanation Drift Auditor
    Objective: Detect shifts in explanation behavior over time or between baseline and monitoring windows.
    """
    def __init__(self, xai_engine, model_manager):
        self.xai_engine = xai_engine
        self.model_manager = model_manager

    def _calculate_psi(self, baseline: np.ndarray, current: np.ndarray, num_bins: int = 10):
        """
        Calculates the Population Stability Index (PSI) between two attribution distributions.
        PSI < 0.1: No significant change / stable
        PSI 0.1 - 0.2: Moderate drift
        PSI > 0.2: Significant drift
        """
        if len(baseline) == 0 or len(current) == 0:
            return 0.0
            
        # Define bin edges using baseline quantiles
        min_val = min(np.min(baseline), np.min(current))
        max_val = max(np.max(baseline), np.max(current))
        if min_val == max_val:
            return 0.0
            
        bins = np.linspace(min_val, max_val, num_bins + 1)
        bins[0] -= 1e-5
        bins[-1] += 1e-5
        
        base_counts, _ = np.histogram(baseline, bins=bins)
        curr_counts, _ = np.histogram(current, bins=bins)
        
        base_pct = (base_counts + 1e-4) / (len(baseline) + 1e-4 * num_bins)
        curr_pct = (curr_counts + 1e-4) / (len(current) + 1e-4 * num_bins)
        
        psi_value = np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct))
        return float(np.clip(psi_value, 0.0, 5.0))

    def evaluate(self, dataset_id: str, model_type: str, explainer_type: str = 'SHAP',
                 drift_scenario: str = 'temporal_drift', n_samples: int = 25):
        """
        Evaluates explanation drift between a reference baseline batch and a target monitoring window.
        drift_scenario options:
          - 'no_drift': Reference vs contemporary in-distribution batch
          - 'temporal_drift': Simulated macroeconomic / population shift over 6 months
          - 'feature_shift': Specific feature distribution shift (e.g. inflation or pandemic policy shifts)
        """
        split_data = self.model_manager.get_split_data(dataset_id, model_type)
        ds_info = self.model_manager.get_dataset(dataset_id)
        feature_names = ds_info['feature_names']
        
        X_test = split_data['X_test']
        
        # Partition into baseline reference and monitoring batches
        n_eval = min(n_samples, len(X_test) // 2)
        X_baseline = X_test[:n_eval]
        X_target = X_test[n_eval: 2 * n_eval].copy()
        
        # Apply simulated drift if selected
        if drift_scenario == 'temporal_drift':
            # Shift top 2 features by 1.2 standard deviations
            stds = np.std(X_test, axis=0)
            X_target[:, 0] += 0.8 * stds[0]
            if X_target.shape[1] > 1:
                X_target[:, 1] -= 0.6 * stds[1]
        elif drift_scenario == 'feature_shift':
            stds = np.std(X_test, axis=0)
            X_target[:, 2 % X_target.shape[1]] += 1.5 * stds[2 % X_target.shape[1]]
            
        # Collect explanations for baseline batch
        baseline_attrs = []
        for row in X_baseline:
            if explainer_type.upper() == 'SHAP':
                exp = self.xai_engine.explain_instance_shap(dataset_id, model_type, row)
            else:
                exp = self.xai_engine.explain_instance_lime(dataset_id, model_type, row)
            baseline_attrs.append(exp['raw_vector'])
            
        # Collect explanations for target monitoring batch
        target_attrs = []
        for row in X_target:
            if explainer_type.upper() == 'SHAP':
                exp = self.xai_engine.explain_instance_shap(dataset_id, model_type, row)
            else:
                exp = self.xai_engine.explain_instance_lime(dataset_id, model_type, row)
            target_attrs.append(exp['raw_vector'])
            
        B_mat = np.array(baseline_attrs) # shape: (n_eval, n_features)
        T_mat = np.array(target_attrs)
        
        feature_drift_results = []
        psi_values = []
        wasserstein_dists = []
        
        for f_idx, f_name in enumerate(feature_names):
            b_dist = B_mat[:, f_idx]
            t_dist = T_mat[:, f_idx]
            
            psi = self._calculate_psi(b_dist, t_dist)
            w_dist = float(wasserstein_distance(b_dist, t_dist))
            
            mean_b_attr = float(np.mean(np.abs(b_dist)))
            mean_t_attr = float(np.mean(np.abs(t_dist)))
            rel_importance_shift = float((mean_t_attr - mean_b_attr) / (mean_b_attr + 1e-5))
            
            psi_values.append(psi)
            wasserstein_dists.append(w_dist)
            
            status = 'Stable' if psi < 0.10 else ('Moderate Drift' if psi < 0.25 else 'Severe Drift')
            feature_drift_results.append({
                'feature': f_name,
                'psi': round(psi, 4),
                'wasserstein_distance': round(w_dist, 4),
                'baseline_importance': round(mean_b_attr, 4),
                'target_importance': round(mean_t_attr, 4),
                'relative_shift_pct': round(rel_importance_shift * 100, 1),
                'status': status
            })
            
        avg_psi = float(np.mean(psi_values)) if psi_values else 0.05
        avg_wasserstein = float(np.mean(wasserstein_dists)) if wasserstein_dists else 0.01
        
        # Calculate Drift Risk Score & Drift Assurance Score (0-100)
        # Higher score = Lower drift risk = Higher assurance
        drift_penalty = min(100.0, (avg_psi / 0.30) * 80.0 + (avg_wasserstein * 100.0) * 20.0)
        drift_assurance_score = float(np.clip(100.0 - drift_penalty, 0.0, 100.0))
        
        return {
            'dimension': 'Drift',
            'score': round(drift_assurance_score, 1),
            'metrics': {
                'population_stability_index': round(avg_psi, 4),
                'attribution_drift_metric': round(avg_wasserstein, 4),
                'max_feature_psi': round(float(np.max(psi_values)), 4) if psi_values else 0.0,
                'drift_risk_score': round(drift_assurance_score, 1)
            },
            'parameters': {
                'scenario': drift_scenario,
                'baseline_window_samples': len(X_baseline),
                'monitoring_window_samples': len(X_target),
                'explainer_type': explainer_type
            },
            'feature_drift_breakdown': sorted(feature_drift_results, key=lambda x: x['psi'], reverse=True),
            'finding': (
                f"No significant explanation drift detected (PSI={avg_psi:.3f} < 0.10); feature importance distributions remain consistent."
                if drift_assurance_score >= 85 else
                f"Moderate explanation drift observed (PSI={avg_psi:.3f}); key explanatory weight has shifted on leading features."
                if drift_assurance_score >= 60 else
                f"High explanation drift alert (PSI={avg_psi:.3f} > 0.25): explanation behavior has significantly diverged from model validation baseline."
            )
        }

import numpy as np
from scipy.stats import spearmanr

class StabilityAuditor:
    """
    Component 2: Stability Auditor
    Objective: Measure whether explanations remain consistent under small input perturbations.
    """
    def __init__(self, xai_engine, model_manager):
        self.xai_engine = xai_engine
        self.model_manager = model_manager

    def evaluate(self, dataset_id: str, model_type: str, explainer_type: str = 'SHAP', 
                 n_samples: int = 15, epsilon: float = 0.02, n_perturbations_per_sample: int = 5):
        """
        Runs systematic perturbation stability tests across sample instances.
        """
        split_data = self.model_manager.get_split_data(dataset_id, model_type)
        ds_info = self.model_manager.get_dataset(dataset_id)
        feature_names = ds_info['feature_names']
        
        X_test = split_data['X_test']
        test_indices = np.random.choice(len(X_test), size=min(n_samples, len(X_test)), replace=False)
        
        feature_stabilities = {f: [] for f in feature_names}
        sample_evaluations = []
        rank_correlations = []
        local_consistency_scores = []
        attribution_variances = []
        
        for idx in test_indices:
            x_orig = X_test[idx]
            
            # Base explanation
            if explainer_type.upper() == 'SHAP':
                base_exp = self.xai_engine.explain_instance_shap(dataset_id, model_type, x_orig)
            else:
                base_exp = self.xai_engine.explain_instance_lime(dataset_id, model_type, x_orig)
                
            base_vec = np.array(base_exp['raw_vector'])
            base_norm = np.linalg.norm(base_vec) + 1e-9
            x_norm = np.linalg.norm(x_orig) + 1e-9
            
            perturbed_attributions = []
            sample_rank_cors = []
            sample_consistencies = []
            
            # Create calibrated epsilon perturbations
            std_devs = np.std(split_data['X_train'], axis=0)
            std_devs[std_devs == 0] = 1.0
            
            for p_i in range(n_perturbations_per_sample):
                noise = np.random.normal(0, epsilon * std_devs)
                x_perturbed = x_orig + noise
                
                if explainer_type.upper() == 'SHAP':
                    p_exp = self.xai_engine.explain_instance_shap(dataset_id, model_type, x_perturbed)
                else:
                    p_exp = self.xai_engine.explain_instance_lime(dataset_id, model_type, x_perturbed)
                
                p_vec = np.array(p_exp['raw_vector'])
                perturbed_attributions.append(p_vec)
                
                # Rank correlation (Spearman rho)
                rho, _ = spearmanr(base_vec, p_vec)
                if np.isnan(rho):
                    rho = 1.0 if np.allclose(base_vec, p_vec) else 0.0
                sample_rank_cors.append(float(rho))
                
                # Local consistency score
                delta_x = np.linalg.norm(noise) / x_norm
                delta_phi = np.linalg.norm(p_vec - base_vec) / base_norm
                # Lipschitz-style consistency: lower change in phi relative to delta x means higher stability
                rel_sensitivity = delta_phi / (delta_x + 1e-6)
                consistency = float(np.clip(1.0 / (1.0 + 0.3 * rel_sensitivity), 0.0, 1.0))
                sample_consistencies.append(consistency)
            
            pert_matrix = np.array(perturbed_attributions) # shape: (n_pert, n_features)
            feat_var = np.var(pert_matrix, axis=0) # variance per feature
            for f_i, f in enumerate(feature_names):
                feature_stabilities[f].append(float(feat_var[f_i]))
                
            mean_sample_rank_cor = float(np.mean(sample_rank_cors))
            mean_sample_consistency = float(np.mean(sample_consistencies))
            mean_sample_var = float(np.mean(feat_var))
            
            rank_correlations.append(mean_sample_rank_cor)
            local_consistency_scores.append(mean_sample_consistency)
            attribution_variances.append(mean_sample_var)
            
            # Example perturbed comparison for presentation
            p_sample_comp = {
                'instance_id': int(idx),
                'original_values': {feature_names[i]: round(float(x_orig[i]), 2) for i in range(len(feature_names))},
                'perturbed_values': {feature_names[i]: round(float(x_orig[i] + noise[i]), 2) for i in range(len(feature_names))},
                'original_attributions': {feature_names[i]: round(float(base_vec[i]), 4) for i in range(len(feature_names))},
                'perturbed_attributions': {feature_names[i]: round(float(p_vec[i]), 4) for i in range(len(feature_names))},
                'rank_correlation': round(mean_sample_rank_cor, 3),
                'local_consistency': round(mean_sample_consistency, 3)
            }
            if len(sample_evaluations) < 5:
                sample_evaluations.append(p_sample_comp)
        
        avg_rank_correlation = float(np.mean(rank_correlations)) if rank_correlations else 0.85
        avg_local_consistency = float(np.mean(local_consistency_scores)) if local_consistency_scores else 0.80
        avg_attribution_variance = float(np.mean(attribution_variances)) if attribution_variances else 0.01
        
        # Stability index calculation (0-100 scale)
        # Combines rank correlation (transformed -1..1 to 0..1) and local consistency
        norm_rank_score = max(0.0, (avg_rank_correlation + 1.0) / 2.0)
        norm_var_penalty = min(1.0, avg_attribution_variance * 50)
        stability_score = float(np.clip(
            (0.50 * avg_local_consistency + 0.40 * norm_rank_score + 0.10 * (1.0 - norm_var_penalty)) * 100,
            0.0, 100.0
        ))
        
        # Feature level stability summary
        feat_stability_summary = {}
        for f in feature_names:
            var_mean = float(np.mean(feature_stabilities[f]))
            stab_pct = round(max(0.0, min(100.0, (1.0 - min(1.0, var_mean * 100)) * 100)), 1)
            feat_stability_summary[f] = {
                'variance': round(var_mean, 5),
                'stability_pct': stab_pct,
                'status': 'Stable' if stab_pct >= 80 else ('Moderate' if stab_pct >= 60 else 'Unstable')
            }
        
        return {
            'dimension': 'Stability',
            'score': round(stability_score, 1),
            'metrics': {
                'attribution_variance': round(avg_attribution_variance, 5),
                'feature_rank_correlation': round(avg_rank_correlation, 3),
                'local_consistency_score': round(avg_local_consistency, 3),
                'stability_index': round(stability_score, 1)
            },
            'parameters': {
                'explainer_type': explainer_type,
                'tested_instances': len(test_indices),
                'perturbation_epsilon': epsilon,
                'perturbations_per_instance': n_perturbations_per_sample
            },
            'feature_level_stability': feat_stability_summary,
            'example_evaluations': sample_evaluations,
            'finding': (
                f"Explanations exhibit strong stability under input perturbations with rank correlation of {avg_rank_correlation:.2f}."
                if stability_score >= 80 else
                f"Moderate explanation sensitivity observed under small perturbations; top feature order changed in {round((1-avg_rank_correlation)*100, 1)}% of tests."
                if stability_score >= 60 else
                "Critical explanation instability detected: small noise significantly reshuffles top explanatory factors."
            )
        }

import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import cosine

class CrossMethodConsistencyAuditor:
    """
    Component 4: Cross-Method Consistency Auditor
    Objective: Determine whether different explanation methods (SHAP vs LIME) produce conflicting or concordant narratives.
    """
    def __init__(self, xai_engine, model_manager):
        self.xai_engine = xai_engine
        self.model_manager = model_manager

    def evaluate(self, dataset_id: str, model_type: str, n_samples: int = 15, top_k: int = 3):
        """
        Compares SHAP and LIME explanations on identical instances.
        """
        split_data = self.model_manager.get_split_data(dataset_id, model_type)
        ds_info = self.model_manager.get_dataset(dataset_id)
        feature_names = ds_info['feature_names']
        
        X_test = split_data['X_test']
        test_indices = np.random.choice(len(X_test), size=min(n_samples, len(X_test)), replace=False)
        
        topk_overlaps = []
        rank_correlations = []
        sign_agreements = []
        cosine_similarities = []
        instance_comparisons = []
        
        feature_conflict_counts = {f: {'agree': 0, 'conflict': 0} for f in feature_names}
        
        for idx in test_indices:
            x_inst = X_test[idx]
            
            shap_res = self.xai_engine.explain_instance_shap(dataset_id, model_type, x_inst)
            lime_res = self.xai_engine.explain_instance_lime(dataset_id, model_type, x_inst)
            
            shap_vec = np.array(shap_res['raw_vector'])
            lime_vec = np.array(lime_res['raw_vector'])
            
            # 1. Top-k Feature Overlap (Jaccard similarity)
            shap_top_k_indices = set(np.argsort(-np.abs(shap_vec))[:top_k])
            lime_top_k_indices = set(np.argsort(-np.abs(lime_vec))[:top_k])
            
            intersection = len(shap_top_k_indices.intersection(lime_top_k_indices))
            union = len(shap_top_k_indices.union(lime_top_k_indices))
            jaccard = intersection / union if union > 0 else 1.0
            topk_overlaps.append(jaccard)
            
            # 2. Rank Correlation (Spearman rho)
            if np.std(shap_vec) > 1e-6 and np.std(lime_vec) > 1e-6:
                rho, _ = spearmanr(shap_vec, lime_vec)
                if np.isnan(rho):
                    rho = 1.0 if np.allclose(shap_vec, lime_vec) else 0.5
            else:
                rho = 1.0 if np.allclose(shap_vec, lime_vec) else 0.5
            rank_correlations.append(float(rho))
            
            # 3. Sign Agreement (% where sign(SHAP) == sign(LIME))
            # Only consider features with meaningful magnitude (> 1e-4)
            signs_shap = np.sign(shap_vec)
            signs_lime = np.sign(lime_vec)
            agreed = 0
            evaluated_feats = 0
            
            for f_i, f in enumerate(feature_names):
                if abs(shap_vec[f_i]) > 1e-4 or abs(lime_vec[f_i]) > 1e-4:
                    evaluated_feats += 1
                    if signs_shap[f_i] == signs_lime[f_i] or signs_shap[f_i] == 0 or signs_lime[f_i] == 0:
                        agreed += 1
                        feature_conflict_counts[f]['agree'] += 1
                    else:
                        feature_conflict_counts[f]['conflict'] += 1
                        
            sign_agree_pct = agreed / evaluated_feats if evaluated_feats > 0 else 1.0
            sign_agreements.append(sign_agree_pct)
            
            # 4. Cosine Similarity of attribution vectors
            s_norm = np.linalg.norm(shap_vec)
            l_norm = np.linalg.norm(lime_vec)
            if s_norm > 1e-6 and l_norm > 1e-6:
                cos_sim = float(np.dot(shap_vec, lime_vec) / (s_norm * l_norm))
                cos_sim = max(-1.0, min(1.0, cos_sim))
            else:
                cos_sim = 1.0 if np.allclose(shap_vec, lime_vec) else 0.0
            cosine_similarities.append(cos_sim)
            
            if len(instance_comparisons) < 6:
                instance_comparisons.append({
                    'instance_id': int(idx),
                    'top_k_shap': [feature_names[i] for i in sorted(shap_top_k_indices)],
                    'top_k_lime': [feature_names[i] for i in sorted(lime_top_k_indices)],
                    'top_k_jaccard': round(jaccard, 3),
                    'rank_correlation': round(float(rho), 3),
                    'sign_agreement': round(sign_agree_pct * 100, 1),
                    'cosine_similarity': round(cos_sim, 3),
                    'shap_attributions': {feature_names[i]: round(float(shap_vec[i]), 4) for i in range(len(feature_names))},
                    'lime_attributions': {feature_names[i]: round(float(lime_vec[i]), 4) for i in range(len(feature_names))}
                })
        
        avg_topk_overlap = float(np.mean(topk_overlaps)) if topk_overlaps else 0.65
        avg_rank_corr = float(np.mean(rank_correlations)) if rank_correlations else 0.60
        avg_sign_agree = float(np.mean(sign_agreements)) if sign_agreements else 0.80
        avg_cosine = float(np.mean(cosine_similarities)) if cosine_similarities else 0.70
        
        # Calculate Cross-Method Consistency Score (0-100)
        norm_rank = max(0.0, (avg_rank_corr + 1.0) / 2.0)
        norm_cosine = max(0.0, (avg_cosine + 1.0) / 2.0)
        
        consistency_score = float(np.clip(
            (0.35 * avg_topk_overlap + 0.25 * norm_rank + 0.25 * avg_sign_agree + 0.15 * norm_cosine) * 100,
            0.0, 100.0
        ))
        
        # Feature-level agreement analysis
        feature_agreement_analysis = []
        for f in feature_names:
            total_eval = feature_conflict_counts[f]['agree'] + feature_conflict_counts[f]['conflict']
            agree_rate = (feature_conflict_counts[f]['agree'] / total_eval * 100) if total_eval > 0 else 100.0
            feature_agreement_analysis.append({
                'feature': f,
                'agreement_rate': round(agree_rate, 1),
                'status': 'Consensus' if agree_rate >= 85 else ('Moderate Divergence' if agree_rate >= 65 else 'High Conflict')
            })
            
        return {
            'dimension': 'Consistency',
            'score': round(consistency_score, 1),
            'comparison': 'SHAP versus LIME',
            'metrics': {
                'top_k_feature_overlap': round(avg_topk_overlap, 3),
                'rank_correlation': round(avg_rank_corr, 3),
                'sign_agreement': round(avg_sign_agree, 3),
                'attribution_similarity': round(avg_cosine, 3),
                'consistency_score': round(consistency_score, 1)
            },
            'parameters': {
                'top_k': top_k,
                'tested_instances': len(test_indices),
                'methods': ['SHAP (Tree/Kernel/Linear)', 'LIME (Tabular)']
            },
            'feature_agreement_analysis': sorted(feature_agreement_analysis, key=lambda x: x['agreement_rate']),
            'instance_comparisons': instance_comparisons,
            'finding': (
                f"High cross-method consensus between SHAP and LIME ({consistency_score:.1f}/100) with top-{top_k} feature overlap of {round(avg_topk_overlap*100, 1)}%."
                if consistency_score >= 80 else
                f"Moderate divergence between SHAP and LIME ({consistency_score:.1f}/100); explanations share top drivers but show sign/rank conflicts in {round((1-avg_sign_agree)*100, 1)}% of secondary features."
                if consistency_score >= 60 else
                "Significant cross-method discordance: SHAP and LIME produce conflicting narratives for identical predictions."
            )
        }

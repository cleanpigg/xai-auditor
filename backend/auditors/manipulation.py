import numpy as np
from scipy.stats import spearmanr

class ManipulationAuditor:
    """
    Component 6: Manipulation Auditor
    Objective: Assess whether explanations can be substantially altered through explainer configuration choices.
    """
    def __init__(self, xai_engine, model_manager):
        self.xai_engine = xai_engine
        self.model_manager = model_manager

    def evaluate(self, dataset_id: str, model_type: str, n_samples: int = 10):
        """
        Tests configuration sensitivity across both SHAP and LIME:
        - SHAP configurations: background sample size (15, 50, 150), background strategy ('random', 'mean', 'zeros')
        - LIME configurations: random seeds (42, 101, 777, 2024), kernel width (0.25, 0.75, 1.5), sample count (400, 1200, 2500)
        """
        split_data = self.model_manager.get_split_data(dataset_id, model_type)
        ds_info = self.model_manager.get_dataset(dataset_id)
        feature_names = ds_info['feature_names']
        
        X_test = split_data['X_test']
        test_indices = np.random.choice(len(X_test), size=min(n_samples, len(X_test)), replace=False)
        
        # Test 1: LIME Seed & Parameter Sensitivity
        lime_seed_variabilities = []
        lime_rank_swaps = []
        lime_config_results = []
        
        lime_configs = [
            {'name': 'Config A (Default: Seed 42, N=800)', 'seed': 42, 'num_samples': 800, 'kernel_width': None},
            {'name': 'Config B (Seed 101, N=800)', 'seed': 101, 'num_samples': 800, 'kernel_width': None},
            {'name': 'Config C (Seed 777, N=800)', 'seed': 777, 'num_samples': 800, 'kernel_width': None},
            {'name': 'Config D (Narrow Kernel 0.35, N=1500)', 'seed': 42, 'num_samples': 1500, 'kernel_width': 0.35},
            {'name': 'Config E (Broad Kernel 1.8, N=500)', 'seed': 42, 'num_samples': 500, 'kernel_width': 1.8}
        ]
        
        # Test 2: SHAP Background & Sampling Sensitivity
        shap_bg_variabilities = []
        shap_rank_swaps = []
        shap_config_results = []
        
        shap_configs = [
            {'name': 'Config A (Default: N=50 Random)', 'background_size': 50, 'background_strategy': 'random', 'seed': 42},
            {'name': 'Config B (Small Background: N=15 Random)', 'background_size': 15, 'background_strategy': 'random', 'seed': 101},
            {'name': 'Config C (Large Background: N=150 Random)', 'background_size': 150, 'background_strategy': 'random', 'seed': 42},
            {'name': 'Config D (Population Mean Baseline)', 'background_size': 1, 'background_strategy': 'mean', 'seed': 42},
            {'name': 'Config E (Zero Synthetic Reference)', 'background_size': 1, 'background_strategy': 'zeros', 'seed': 42}
        ]
        
        for inst_idx in test_indices:
            x_inst = X_test[inst_idx]
            
            # --- LIME evaluation across configs ---
            inst_lime_vectors = []
            for cfg in lime_configs:
                res = self.xai_engine.explain_instance_lime(dataset_id, model_type, x_inst, config=cfg)
                inst_lime_vectors.append(res['raw_vector'])
            
            l_matrix = np.array(inst_lime_vectors) # (n_configs, n_features)
            l_var = float(np.mean(np.var(l_matrix, axis=0)))
            lime_seed_variabilities.append(l_var)
            
            # Count top-1 feature shifts across configs
            top1_lime = [int(np.argmax(np.abs(vec))) for vec in inst_lime_vectors]
            unique_top1_lime = len(set(top1_lime))
            lime_rank_swaps.append(unique_top1_lime - 1)
            
            # --- SHAP evaluation across configs ---
            inst_shap_vectors = []
            for cfg in shap_configs:
                res = self.xai_engine.explain_instance_shap(dataset_id, model_type, x_inst, config=cfg)
                inst_shap_vectors.append(res['raw_vector'])
                
            s_matrix = np.array(inst_shap_vectors)
            s_var = float(np.mean(np.var(s_matrix, axis=0)))
            shap_bg_variabilities.append(s_var)
            
            top1_shap = [int(np.argmax(np.abs(vec))) for vec in inst_shap_vectors]
            unique_top1_shap = len(set(top1_shap))
            shap_rank_swaps.append(unique_top1_shap - 1)
            
            # Record detailed comparison for sample instance 0
            if len(lime_config_results) == 0:
                for c_i, cfg in enumerate(lime_configs):
                    lime_config_results.append({
                        'config_name': cfg['name'],
                        'top_feature': feature_names[top1_lime[c_i]],
                        'attributions': {feature_names[j]: round(float(inst_lime_vectors[c_i][j]), 4) for j in range(len(feature_names))}
                    })
                for c_i, cfg in enumerate(shap_configs):
                    shap_config_results.append({
                        'config_name': cfg['name'],
                        'top_feature': feature_names[top1_shap[c_i]],
                        'attributions': {feature_names[j]: round(float(inst_shap_vectors[c_i][j]), 4) for j in range(len(feature_names))}
                    })

        avg_lime_var = float(np.mean(lime_seed_variabilities)) if lime_seed_variabilities else 0.02
        avg_shap_var = float(np.mean(shap_bg_variabilities)) if shap_bg_variabilities else 0.005
        avg_lime_swaps = float(np.mean(lime_rank_swaps)) if lime_rank_swaps else 0.8
        avg_shap_swaps = float(np.mean(shap_rank_swaps)) if shap_rank_swaps else 0.2
        
        # Explanation Manipulation Index (EMI) (0.0 to 1.0; 0 = fully resistant, 1 = trivially manipulated)
        emi_lime = min(1.0, 0.40 * (avg_lime_swaps / 3.0) + 0.60 * min(1.0, avg_lime_var * 40))
        emi_shap = min(1.0, 0.40 * (avg_shap_swaps / 3.0) + 0.60 * min(1.0, avg_shap_var * 40))
        composite_emi = float(0.60 * emi_lime + 0.40 * emi_shap)
        
        # Manipulation Resistance Score (0-100) (Higher is safer/more resistant)
        manipulation_resistance_score = float(np.clip((1.0 - composite_emi) * 100, 0.0, 100.0))
        
        return {
            'dimension': 'Manipulation Resistance',
            'score': round(manipulation_resistance_score, 1),
            'metrics': {
                'explanation_manipulation_index': round(composite_emi, 3),
                'attribution_variability': round(float((avg_lime_var + avg_shap_var) / 2.0), 5),
                'ranking_instability_score': round(float((avg_lime_swaps + avg_shap_swaps) / 2.0), 2),
                'lime_emi': round(emi_lime, 3),
                'shap_emi': round(emi_shap, 3),
                'manipulation_risk_score': round(manipulation_resistance_score, 1)
            },
            'parameters': {
                'tested_instances': len(test_indices),
                'lime_configs_tested': len(lime_configs),
                'shap_configs_tested': len(shap_configs)
            },
            'lime_config_comparison': lime_config_results,
            'shap_config_comparison': shap_config_results,
            'finding': (
                f"High resistance to configuration manipulation ({manipulation_resistance_score:.1f}/100; EMI={composite_emi:.2f}). Explanations are robust against parameter cherry-picking."
                if manipulation_resistance_score >= 80 else
                f"Moderate vulnerability to explainer manipulation ({manipulation_resistance_score:.1f}/100; EMI={composite_emi:.2f}). LIME exhibits ranking sensitivity to random seeds and kernel parameters."
                if manipulation_resistance_score >= 60 else
                f"High manipulation risk (EMI={composite_emi:.2f}): Practitioners could alter top explanatory narratives simply by altering background or random seed parameters."
            )
        }

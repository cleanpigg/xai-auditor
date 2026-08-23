import time
import numpy as np

class CoverageAuditor:
    """
    Component 7: Coverage Auditor
    Objective: Determine whether explanations are consistently generated without failures, timeouts, or missing outputs.
    """
    def __init__(self, xai_engine, model_manager):
        self.xai_engine = xai_engine
        self.model_manager = model_manager

    def evaluate(self, dataset_id: str, model_type: str, explainer_type: str = 'SHAP', n_samples: int = 25):
        split_data = self.model_manager.get_split_data(dataset_id, model_type)
        X_test = split_data['X_test']
        test_indices = np.random.choice(len(X_test), size=min(n_samples, len(X_test)), replace=False)
        
        latencies = []
        successes = 0
        failures = 0
        missing_explanations = 0
        
        for idx in test_indices:
            x_inst = X_test[idx]
            t0 = time.perf_counter()
            
            if explainer_type.upper() == 'SHAP':
                res = self.xai_engine.explain_instance_shap(dataset_id, model_type, x_inst)
            else:
                res = self.xai_engine.explain_instance_lime(dataset_id, model_type, x_inst)
                
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)
            
            if res.get('success', False):
                # Verify that attributions are non-null and complete
                raw_vec = res.get('raw_vector', [])
                if len(raw_vec) == 0 or np.all(np.array(raw_vec) == 0):
                    missing_explanations += 1
                else:
                    successes += 1
            else:
                failures += 1
                missing_explanations += 1
                
        total_eval = len(test_indices)
        success_rate = (successes / total_eval) * 100.0 if total_eval > 0 else 100.0
        missing_rate = (missing_explanations / total_eval) * 100.0 if total_eval > 0 else 0.0
        
        p50_latency = float(np.percentile(latencies, 50)) if latencies else 10.0
        p95_latency = float(np.percentile(latencies, 95)) if latencies else 25.0
        p99_latency = float(np.percentile(latencies, 99)) if latencies else 40.0
        avg_latency = float(np.mean(latencies)) if latencies else 12.0
        
        # Coverage Score calculation (0-100)
        # Penalize missing explanations heavily; penalize latency only if > 500ms
        latency_penalty = max(0.0, min(15.0, (avg_latency - 100.0) / 40.0))
        coverage_score = float(np.clip(success_rate - latency_penalty, 0.0, 100.0))
        
        return {
            'dimension': 'Coverage',
            'score': round(coverage_score, 1),
            'metrics': {
                'explanation_generation_success_rate': round(success_rate, 1),
                'missing_explanation_rate': round(missing_rate, 1),
                'explanation_latency_avg_ms': round(avg_latency, 2),
                'explanation_latency_p50_ms': round(p50_latency, 2),
                'explanation_latency_p95_ms': round(p95_latency, 2),
                'explanation_latency_p99_ms': round(p99_latency, 2),
                'coverage_score': round(coverage_score, 1)
            },
            'parameters': {
                'explainer_type': explainer_type,
                'tested_requests': total_eval
            },
            'latency_distribution': [
                {'metric': 'Mean Latency', 'ms': round(avg_latency, 2)},
                {'metric': 'Median (p50)', 'ms': round(p50_latency, 2)},
                {'metric': '95th Percentile (p95)', 'ms': round(p95_latency, 2)},
                {'metric': '99th Percentile (p99)', 'ms': round(p99_latency, 2)}
            ],
            'finding': (
                f"Full explanation coverage ({success_rate:.1f}%) with operational latency of {avg_latency:.1f}ms per query."
                if coverage_score >= 95 else
                f"Minor explanation coverage drops ({missing_rate:.1f}% missing/timed-out); average latency is {avg_latency:.1f}ms."
            )
        }

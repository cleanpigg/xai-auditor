import time
import uuid
from datetime import datetime

class ExplanationRepository:
    """
    Component 1: Explanation Collection Module
    Captures and stores explanation artifacts for audit analysis, governance, and traceability.
    """
    def __init__(self):
        self.records = [] # list of stored explanation artifacts

    def store_explanation(self, 
                          dataset_id: str,
                          model_type: str,
                          model_version: str,
                          instance_id: str,
                          input_features: dict,
                          prediction: dict,
                          explainer_type: str,
                          explainer_config: dict,
                          feature_attributions: dict,
                          base_value: float = 0.0,
                          latency_ms: float = 0.0,
                          audit_tag: str = "operational"):
        
        record_id = f"exp-{uuid.uuid4().hex[:8]}"
        record = {
            'prediction_id': record_id,
            'instance_id': str(instance_id),
            'dataset_id': dataset_id,
            'dataset_version': "v1.0-tabular",
            'model_type': model_type,
            'model_version': model_version,
            'timestamp': datetime.utcnow().isoformat() + "Z",
            'epoch_time': time.time(),
            'explainer_type': explainer_type,
            'explainer_config': explainer_config,
            'input_features': input_features,
            'prediction': prediction.get('prediction', 0),
            'prediction_label': "Class 1 (High Risk / Flagged)" if prediction.get('prediction') == 1 else "Class 0 (Low Risk / Standard)",
            'confidence': prediction.get('confidence', 0.0),
            'probabilities': prediction.get('probabilities', []),
            'feature_attributions': feature_attributions,
            'base_value': base_value,
            'latency_ms': latency_ms,
            'audit_tag': audit_tag
        }
        self.records.append(record)
        return record

    def query(self, dataset_id=None, model_type=None, explainer_type=None, limit=50):
        res = self.records
        if dataset_id:
            res = [r for r in res if r['dataset_id'] == dataset_id]
        if model_type:
            res = [r for r in res if r['model_type'] == model_type]
        if explainer_type:
            res = [r for r in res if r['explainer_type'].lower() == explainer_type.lower()]
        return sorted(res, key=lambda x: x['epoch_time'], reverse=True)[:limit]

    def get_by_id(self, prediction_id: str):
        for r in self.records:
            if r['prediction_id'] == prediction_id:
                return r
        return None

    def get_summary_stats(self):
        total = len(self.records)
        shap_count = sum(1 for r in self.records if r['explainer_type'] == 'SHAP')
        lime_count = sum(1 for r in self.records if r['explainer_type'] == 'LIME')
        avg_latency = (sum(r['latency_ms'] for r in self.records) / total) if total > 0 else 0.0
        
        return {
            'total_artifacts': total,
            'shap_count': shap_count,
            'lime_count': lime_count,
            'avg_latency_ms': round(avg_latency, 2),
            'unique_models': len(set(r['model_type'] for r in self.records)),
            'unique_datasets': len(set(r['dataset_id'] for r in self.records))
        }

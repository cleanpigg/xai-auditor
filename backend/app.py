import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import traceback
import io
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

from backend.datasets import get_all_datasets, create_custom_dataset
from backend.models_manager import ModelManager
from backend.xai_engine import XAIEngine
from backend.repository import ExplanationRepository
from backend.auditors.stability import StabilityAuditor
from backend.auditors.fidelity import FidelityAuditor
from backend.auditors.consistency import CrossMethodConsistencyAuditor
from backend.auditors.drift import ExplanationDriftAuditor
from backend.auditors.manipulation import ManipulationAuditor
from backend.auditors.coverage import CoverageAuditor
from backend.risk_engine import RiskEngine
from backend.reporting import GovernanceReportingModule

app = Flask(__name__)
CORS(app)

# Global Singletons
datasets_dict = get_all_datasets()
model_manager = ModelManager()
xai_engine = XAIEngine(model_manager)
repository = ExplanationRepository()
stability_auditor = StabilityAuditor(xai_engine, model_manager)
fidelity_auditor = FidelityAuditor(xai_engine, model_manager)
consistency_auditor = CrossMethodConsistencyAuditor(xai_engine, model_manager)
drift_auditor = ExplanationDriftAuditor(xai_engine, model_manager)
manipulation_auditor = ManipulationAuditor(xai_engine, model_manager)
coverage_auditor = CoverageAuditor(xai_engine, model_manager)
risk_engine = RiskEngine()
reporting_module = GovernanceReportingModule()

# Pre-populate sample explanations into the repository on start
def _seed_sample_repository():
    try:
        ds_id = 'credit_risk_v32'
        m_type = 'xgboost'
        split_data = model_manager.get_split_data(ds_id, m_type)
        ds_info = datasets_dict[ds_id]
        feature_names = ds_info['feature_names']
        
        for i in range(min(8, len(split_data['X_test']))):
            x_inst = split_data['X_test'][i]
            pred = model_manager.predict_instance(ds_id, m_type, x_inst)
            
            # SHAP
            s_exp = xai_engine.explain_instance_shap(ds_id, m_type, x_inst)
            repository.store_explanation(
                dataset_id=ds_id,
                model_type=m_type,
                model_version="v3.2",
                instance_id=f"inst-{1001 + i}",
                input_features={feature_names[j]: float(x_inst[j]) for j in range(len(feature_names))},
                prediction=pred,
                explainer_type='SHAP',
                explainer_config={'background_size': 50, 'strategy': 'random'},
                feature_attributions=s_exp['feature_attributions'],
                base_value=s_exp['base_value'],
                latency_ms=s_exp['latency_ms'],
                audit_tag='baseline_validation'
            )
            
            # LIME
            l_exp = xai_engine.explain_instance_lime(ds_id, m_type, x_inst)
            repository.store_explanation(
                dataset_id=ds_id,
                model_type=m_type,
                model_version="v3.2",
                instance_id=f"inst-{1001 + i}",
                input_features={feature_names[j]: float(x_inst[j]) for j in range(len(feature_names))},
                prediction=pred,
                explainer_type='LIME',
                explainer_config={'seed': 42, 'num_samples': 800},
                feature_attributions=l_exp['feature_attributions'],
                base_value=l_exp['base_value'],
                latency_ms=l_exp['latency_ms'],
                audit_tag='baseline_validation'
            )
    except Exception as e:
        print("Repository seeding warning:", e)

_seed_sample_repository()

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'service': 'Explainability Auditor Backend',
        'python_version': sys.version.split()[0],
        'framework': 'Flask 3.x',
        'available_models': [m['id'] for m in model_manager.get_supported_model_types()],
        'available_datasets': list(datasets_dict.keys()),
        'xai_methods': ['SHAP (Tree/Linear/Kernel)', 'LIME (Tabular)']
    })

@app.route('/api/datasets', methods=['GET'])
def get_datasets():
    results = []
    seen = set()
    for d_id, ds in datasets_dict.items():
        if ds['id'] in seen:
            continue
        seen.add(ds['id'])
        df = ds['dataframe']
        results.append({
            'id': ds['id'],
            'name': ds['name'],
            'domain': ds['domain'],
            'description': ds['description'],
            'target_col': ds['target_col'],
            'target_labels': ds['target_labels'],
            'feature_names': ds['feature_names'],
            'feature_display_names': ds['feature_display_names'],
            'total_records': len(df),
            'positive_class_ratio': round(float(df[ds['target_col']].mean()), 3)
        })
    return jsonify({'datasets': results})

@app.route('/api/datasets/preview', methods=['POST'])
def preview_dataset():
    """
    Parses an uploaded CSV file or raw CSV text and returns column summary statistics without saving yet.
    """
    try:
        if 'file' in request.files:
            file = request.files['file']
            content = file.read().decode('utf-8', errors='ignore')
            df = pd.read_csv(io.StringIO(content))
        elif request.is_json and 'csv_text' in request.json:
            df = pd.read_csv(io.StringIO(request.json['csv_text']))
        elif request.is_json and 'json_data' in request.json:
            df = pd.DataFrame(request.json['json_data'])
        else:
            return jsonify({'error': 'No file or CSV/JSON content provided in request'}), 400

        df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)
        if len(df) == 0:
            return jsonify({'error': 'File appears to be empty'}), 400

        columns_meta = []
        for col in df.columns:
            series = df[col]
            n_unique = series.nunique()
            col_type = 'numeric' if np.issubdtype(series.dtype, np.number) else 'categorical'
            sample_values = [str(x) for x in series.dropna().head(4).tolist()]
            columns_meta.append({
                'name': str(col),
                'type': col_type,
                'unique_count': n_unique,
                'null_count': int(series.isna().sum()),
                'sample_values': sample_values,
                'is_likely_target': (n_unique == 2 or col.lower() in ('target', 'label', 'class', 'churn', 'default', 'risk', 'fraud', 'outcome', 'status', 'y'))
            })

        preview_rows = df.head(5).to_dict(orient='records')
        # Clean preview rows for JSON serialization
        clean_preview = []
        for row in preview_rows:
            clean_row = {}
            for k, v in row.items():
                clean_row[str(k)] = None if pd.isna(v) else (float(v) if isinstance(v, (np.floating, float)) else str(v))
            clean_preview.append(clean_row)

        return jsonify({
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'columns': columns_meta,
            'preview_rows': clean_preview,
            'suggested_target': next((c['name'] for c in reversed(columns_meta) if c['is_likely_target']), df.columns[-1])
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Failed to parse dataset: {str(e)}'}), 400

@app.route('/api/datasets/upload', methods=['POST'])
def upload_dataset():
    """
    Parses an uploaded CSV or JSON dataset, trains baseline models, registers into global state, and returns full metadata.
    """
    try:
        df = None
        name = "Custom Dataset"
        domain = "User Custom Domain"
        description = ""
        target_col = None
        target_labels = None

        if request.content_type and 'multipart/form-data' in request.content_type:
            if 'file' not in request.files:
                return jsonify({'error': 'No file uploaded'}), 400
            file = request.files['file']
            content = file.read().decode('utf-8', errors='ignore')
            df = pd.read_csv(io.StringIO(content))
            name = request.form.get('name', file.filename.replace('.csv', '').replace('_', ' ').title())
            domain = request.form.get('domain', 'Custom Analytics')
            description = request.form.get('description', f'Uploaded from {file.filename}')
            target_col = request.form.get('target_col', None)
            labels_str = request.form.get('target_labels', None)
            if labels_str:
                try:
                    target_labels = json.loads(labels_str)
                except Exception:
                    pass
        elif request.is_json:
            data = request.json
            if 'csv_text' in data:
                df = pd.read_csv(io.StringIO(data['csv_text']))
            elif 'json_data' in data:
                df = pd.DataFrame(data['json_data'])
            else:
                return jsonify({'error': 'Missing csv_text or json_data in payload'}), 400
            name = data.get('name', 'Custom Dataset')
            domain = data.get('domain', 'Custom Analytics')
            description = data.get('description', 'User-uploaded custom dataset')
            target_col = data.get('target_col', None)
            target_labels = data.get('target_labels', None)
        else:
            return jsonify({'error': 'Unsupported content type'}), 400

        # Create structured dataset package
        dataset_info = create_custom_dataset(
            df_raw=df,
            name=name,
            domain=domain,
            description=description,
            target_col=target_col,
            target_labels=target_labels
        )

        # Register in global datasets and model manager
        ds_id = dataset_info['id']
        datasets_dict[ds_id] = dataset_info
        model_manager.register_custom_dataset(dataset_info)

        df_processed = dataset_info['dataframe']
        return jsonify({
            'success': True,
            'message': f"Dataset '{dataset_info['name']}' uploaded and models trained successfully.",
            'dataset': {
                'id': dataset_info['id'],
                'name': dataset_info['name'],
                'domain': dataset_info['domain'],
                'description': dataset_info['description'],
                'target_col': dataset_info['target_col'],
                'target_labels': dataset_info['target_labels'],
                'feature_names': dataset_info['feature_names'],
                'feature_display_names': dataset_info['feature_display_names'],
                'total_records': len(df_processed),
                'positive_class_ratio': round(float(df_processed[dataset_info['target_col']].mean()), 3)
            }
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Failed to upload and train on dataset: {str(e)}'}), 400

@app.route('/api/models/supported', methods=['GET'])
def get_supported_models():
    return jsonify({'models': model_manager.get_supported_model_types()})

@app.route('/api/models/info', methods=['GET'])
def get_model_info():
    dataset_id = request.args.get('dataset_id', 'credit_risk_v32')
    model_type = request.args.get('model_type', 'xgboost')
    
    try:
        model_pack = model_manager.get_model(dataset_id, model_type)
        return jsonify({
            'dataset_id': dataset_id,
            'model_type': model_type,
            'model_version': model_pack['model_version'],
            'metrics': model_pack['metrics'],
            'feature_names': model_pack['feature_names']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/instances', methods=['GET'])
def get_sample_instances():
    dataset_id = request.args.get('dataset_id', 'credit_risk_v32')
    model_type = request.args.get('model_type', 'xgboost')
    limit = int(request.args.get('limit', 15))
    
    try:
        ds_info = model_manager.get_dataset(dataset_id)
        feature_names = ds_info['feature_names']
        split_data = model_manager.get_split_data(dataset_id, model_type)
        X_test = split_data['X_test']
        y_test = split_data['y_test']
        
        instances = []
        for i in range(min(limit, len(X_test))):
            x_row = X_test[i]
            pred = model_manager.predict_instance(dataset_id, model_type, x_row)
            instances.append({
                'index': i,
                'instance_id': f"inst-{1001 + i}",
                'features': {feature_names[j]: float(x_row[j]) for j in range(len(feature_names))},
                'ground_truth': int(y_test[i]),
                'ground_truth_label': ds_info['target_labels'][int(y_test[i])],
                'prediction': pred['prediction'],
                'prediction_label': ds_info['target_labels'][pred['prediction']],
                'confidence': round(pred['confidence'] * 100, 1),
                'probabilities': [round(p, 4) for p in pred['probabilities']]
            })
            
        return jsonify({'instances': instances})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/explain', methods=['POST'])
def explain_instance():
    data = request.json or {}
    dataset_id = data.get('dataset_id', 'credit_risk_v32')
    model_type = data.get('model_type', 'xgboost')
    instance_vector = data.get('instance_vector')
    explainer_type = data.get('explainer_type', 'both') # 'SHAP', 'LIME', or 'both'
    config = data.get('config', {})
    store_in_repo = data.get('store_in_repository', True)
    
    try:
        ds_info = model_manager.get_dataset(dataset_id)
        feature_names = ds_info['feature_names']
        
        if instance_vector is None:
            # Default to test set index 0
            split_data = model_manager.get_split_data(dataset_id, model_type)
            instance_vector = split_data['X_test'][0]
        else:
            instance_vector = np.array(instance_vector, dtype=float)
            
        pred = model_manager.predict_instance(dataset_id, model_type, instance_vector)
        model_pack = model_manager.get_model(dataset_id, model_type)
        
        pred_idx = pred['prediction']
        target_labels = ds_info.get('target_labels', ['Class 0', 'Class 1'])
        pred_label = target_labels[pred_idx] if pred_idx < len(target_labels) else f"Class {pred_idx}"

        results = {
            'dataset_id': dataset_id,
            'model_type': model_type,
            'prediction': pred_idx,
            'prediction_label': pred_label,
            'confidence': float(pred['confidence']),
            'probabilities': [float(p) for p in pred['probabilities']],
            'features': {feature_names[i]: float(instance_vector[i]) for i in range(len(feature_names))}
        }
        
        # Compute SHAP
        if explainer_type.upper() in ['SHAP', 'BOTH']:
            shap_res = xai_engine.explain_instance_shap(dataset_id, model_type, instance_vector, config.get('shap', {}))
            results['shap'] = shap_res
            if store_in_repo and shap_res.get('success'):
                repository.store_explanation(
                    dataset_id=dataset_id,
                    model_type=model_type,
                    model_version=model_pack['model_version'],
                    instance_id="adhoc-query",
                    input_features=results['features'],
                    prediction=pred,
                    explainer_type='SHAP',
                    explainer_config=shap_res.get('explainer_config', {}),
                    feature_attributions=shap_res.get('feature_attributions', {}),
                    base_value=shap_res.get('base_value', 0.0),
                    latency_ms=shap_res.get('latency_ms', 0.0),
                    audit_tag='adhoc_analysis'
                )
                
        # Compute LIME
        if explainer_type.upper() in ['LIME', 'BOTH']:
            lime_res = xai_engine.explain_instance_lime(dataset_id, model_type, instance_vector, config.get('lime', {}))
            results['lime'] = lime_res
            if store_in_repo and lime_res.get('success'):
                repository.store_explanation(
                    dataset_id=dataset_id,
                    model_type=model_type,
                    model_version=model_pack['model_version'],
                    instance_id="adhoc-query",
                    input_features=results['features'],
                    prediction=pred,
                    explainer_type='LIME',
                    explainer_config=lime_res.get('explainer_config', {}),
                    feature_attributions=lime_res.get('feature_attributions', {}),
                    base_value=lime_res.get('base_value', 0.0),
                    latency_ms=lime_res.get('latency_ms', 0.0),
                    audit_tag='adhoc_analysis'
                )
                
        return jsonify(results)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

@app.route('/api/repository/explanations', methods=['GET'])
def get_repository_explanations():
    dataset_id = request.args.get('dataset_id')
    model_type = request.args.get('model_type')
    explainer_type = request.args.get('explainer_type')
    limit = int(request.args.get('limit', 50))
    
    records = repository.query(dataset_id, model_type, explainer_type, limit=limit)
    stats = repository.get_summary_stats()
    return jsonify({
        'records': records,
        'stats': stats
    })

# --- Granular Auditor Endpoints ---

@app.route('/api/audit/stability', methods=['POST'])
def audit_stability():
    data = request.json or {}
    dataset_id = data.get('dataset_id', 'credit_risk_v32')
    model_type = data.get('model_type', 'xgboost')
    explainer = data.get('explainer_type', 'SHAP')
    n_samples = int(data.get('n_samples', 12))
    epsilon = float(data.get('epsilon', 0.02))
    
    try:
        res = stability_auditor.evaluate(dataset_id, model_type, explainer, n_samples=n_samples, epsilon=epsilon)
        return jsonify(res)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/audit/fidelity', methods=['POST'])
def audit_fidelity():
    data = request.json or {}
    dataset_id = data.get('dataset_id', 'credit_risk_v32')
    model_type = data.get('model_type', 'xgboost')
    explainer = data.get('explainer_type', 'SHAP')
    n_samples = int(data.get('n_samples', 12))
    
    try:
        res = fidelity_auditor.evaluate(dataset_id, model_type, explainer, n_samples=n_samples)
        return jsonify(res)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/audit/consistency', methods=['POST'])
def audit_consistency():
    data = request.json or {}
    dataset_id = data.get('dataset_id', 'credit_risk_v32')
    model_type = data.get('model_type', 'xgboost')
    n_samples = int(data.get('n_samples', 12))
    top_k = int(data.get('top_k', 3))
    
    try:
        res = consistency_auditor.evaluate(dataset_id, model_type, n_samples=n_samples, top_k=top_k)
        return jsonify(res)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/audit/drift', methods=['POST'])
def audit_drift():
    data = request.json or {}
    dataset_id = data.get('dataset_id', 'credit_risk_v32')
    model_type = data.get('model_type', 'xgboost')
    scenario = data.get('scenario', 'temporal_drift')
    n_samples = int(data.get('n_samples', 20))
    
    try:
        res = drift_auditor.evaluate(dataset_id, model_type, drift_scenario=scenario, n_samples=n_samples)
        return jsonify(res)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/audit/manipulation', methods=['POST'])
def audit_manipulation():
    data = request.json or {}
    dataset_id = data.get('dataset_id', 'credit_risk_v32')
    model_type = data.get('model_type', 'xgboost')
    n_samples = int(data.get('n_samples', 8))
    
    try:
        res = manipulation_auditor.evaluate(dataset_id, model_type, n_samples=n_samples)
        return jsonify(res)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/audit/coverage', methods=['POST'])
def audit_coverage():
    data = request.json or {}
    dataset_id = data.get('dataset_id', 'credit_risk_v32')
    model_type = data.get('model_type', 'xgboost')
    n_samples = int(data.get('n_samples', 20))
    
    try:
        res = coverage_auditor.evaluate(dataset_id, model_type, n_samples=n_samples)
        return jsonify(res)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# --- Full Consolidated Audit Pipeline ---

@app.route('/api/audit/full', methods=['POST'])
def run_full_audit():
    data = request.json or {}
    dataset_id = data.get('dataset_id', 'credit_risk_v32')
    model_type = data.get('model_type', 'xgboost')
    lead_auditor = data.get('lead_auditor', 'AI Governance & Model Risk Team')
    
    try:
        ds_info = model_manager.get_dataset(dataset_id)
        
        # Execute all 6 quantitative audit dimensions
        stability_res = stability_auditor.evaluate(dataset_id, model_type, n_samples=12, epsilon=0.02)
        fidelity_res = fidelity_auditor.evaluate(dataset_id, model_type, n_samples=12)
        consistency_res = consistency_auditor.evaluate(dataset_id, model_type, n_samples=12, top_k=3)
        manipulation_res = manipulation_auditor.evaluate(dataset_id, model_type, n_samples=8)
        drift_res = drift_auditor.evaluate(dataset_id, model_type, drift_scenario='no_drift', n_samples=15)
        coverage_res = coverage_auditor.evaluate(dataset_id, model_type, n_samples=20)
        
        dimension_results = {
            'stability': stability_res,
            'fidelity': fidelity_res,
            'consistency': consistency_res,
            'manipulation': manipulation_res,
            'drift': drift_res,
            'coverage': coverage_res
        }
        
        dim_scores = {k: v['score'] for k, v in dimension_results.items()}
        risk_summary = risk_engine.compute_composite_risk(dim_scores)
        
        # Generate official Governance Report & store in history
        report = reporting_module.create_audit_report(
            model_name=ds_info['name'],
            model_type=model_type,
            dataset_id=dataset_id,
            dataset_name=ds_info['name'],
            dataset_domain=ds_info['domain'],
            dimension_results=dimension_results,
            risk_summary=risk_summary,
            lead_auditor=lead_auditor
        )
        
        return jsonify({
            'report': report,
            'dimension_results': dimension_results,
            'risk_summary': risk_summary
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

@app.route('/api/reports/history', methods=['GET'])
def get_reports_history():
    history = reporting_module.list_audit_history()
    return jsonify({'history': history})

@app.route('/api/reports/<audit_id>', methods=['GET'])
def get_report_detail(audit_id):
    report = reporting_module.get_report_by_id(audit_id)
    if report:
        return jsonify({'report': report})
    return jsonify({'error': 'Audit report not found'}), 404

if __name__ == '__main__':
    port = int(os.environ.get('FLASK_PORT', 5001))
    print(f"Starting Flask Explainability Auditor API on port {port}...")
    app.run(host='0.0.0.0', port=port, debug=False)

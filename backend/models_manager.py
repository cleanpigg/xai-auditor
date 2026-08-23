import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

from backend.datasets import get_all_datasets, normalize_dataset_id

class ModelManager:
    def __init__(self):
        self.datasets = get_all_datasets()
        self.cached_models = {} # key: (dataset_id, model_type)
        self.scalers = {}
        self.split_data = {}
        self._initialize_default_models()

    def get_dataset(self, dataset_id: str):
        normalized_id = normalize_dataset_id(dataset_id)
        if normalized_id not in self.datasets:
            normalized_id = 'credit_risk_v32'
        return self.datasets[normalized_id]

    def register_custom_dataset(self, dataset_info: dict):
        """Registers a newly parsed custom dataset and pre-trains core models."""
        ds_id = dataset_info['id']
        self.datasets[ds_id] = dataset_info
        # Pre-train baseline models
        self._train_and_cache(ds_id, 'xgboost')
        self._train_and_cache(ds_id, 'random_forest')
        self._train_and_cache(ds_id, 'logistic_regression')
        return dataset_info


    def _initialize_default_models(self):
        """Train baseline models on startup so audits run fast."""
        unique_ds = {'credit_risk_v32', 'healthcare_readmission', 'fraud_detection'}
        for ds_id in unique_ds:
            if ds_id in self.datasets:
                self._train_and_cache(ds_id, 'random_forest')
                self._train_and_cache(ds_id, 'xgboost')
                self._train_and_cache(ds_id, 'logistic_regression')

    def get_supported_model_types(self):
        return [
            {
                'id': 'xgboost',
                'name': 'XGBoost Classifier',
                'category': 'Gradient Boosted Trees',
                'description': 'Extreme gradient boosting tree ensemble with tree-based XAI support.'
            },
            {
                'id': 'lightgbm',
                'name': 'LightGBM Classifier',
                'category': 'Gradient Boosted Trees',
                'description': 'Light gradient boosting machine optimized for speed and high capacity.'
            },
            {
                'id': 'random_forest',
                'name': 'Random Forest Classifier',
                'category': 'Ensemble Trees',
                'description': 'Bagged ensemble of decision trees offering robust non-linear partitioning.'
            },
            {
                'id': 'logistic_regression',
                'name': 'Logistic Regression',
                'category': 'Linear Model',
                'description': 'Regularized generalized linear model serving as an interpretable baseline.'
            },
            {
                'id': 'neural_network',
                'name': 'Multi-Layer Perceptron (Neural Network)',
                'category': 'Deep Learning / MLP',
                'description': 'Non-linear multi-layer perceptron neural network requiring perturbation/kernel XAI.'
            }
        ]

    def _train_and_cache(self, dataset_id: str, model_type: str, hyperparameters: dict = None):
        dataset_id = normalize_dataset_id(dataset_id)
        if dataset_id not in self.datasets:
            dataset_id = 'credit_risk_v32'
        
        ds_info = self.datasets[dataset_id]
        df = ds_info['dataframe']
        target_col = ds_info['target_col']
        feature_names = ds_info['feature_names']
        
        X = df[feature_names].values
        y = df[target_col].values
        
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y
            )
        except Exception:
            # Fallback if stratified splitting fails on tiny class subsets
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=42
            )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        hp = hyperparameters or {}
        
        if model_type == 'xgboost':
            model = xgb.XGBClassifier(
                n_estimators=hp.get('n_estimators', 60),
                max_depth=hp.get('max_depth', 4),
                learning_rate=hp.get('learning_rate', 0.08),
                random_state=42,
                eval_metric='logloss'
            )
            model.fit(X_train, y_train)
            use_scaled = False
        elif model_type == 'lightgbm':
            min_samples = max(1, min(20, len(X_train) // 4))
            model = lgb.LGBMClassifier(
                n_estimators=hp.get('n_estimators', 60),
                max_depth=hp.get('max_depth', 4),
                learning_rate=hp.get('learning_rate', 0.08),
                min_child_samples=min_samples,
                random_state=42,
                verbosity=-1
            )
            model.fit(X_train, y_train)
            use_scaled = False
        elif model_type == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=hp.get('n_estimators', 70),
                max_depth=hp.get('max_depth', 6),
                random_state=42
            )
            model.fit(X_train, y_train)
            use_scaled = False
        elif model_type == 'logistic_regression':
            model = LogisticRegression(
                C=hp.get('C', 1.0),
                max_iter=1000,
                random_state=42
            )
            model.fit(X_train_scaled, y_train)
            use_scaled = True
        elif model_type == 'neural_network':
            model = MLPClassifier(
                hidden_layer_sizes=hp.get('hidden_layers', (32, 16)),
                max_iter=500,
                random_state=42
            )
            model.fit(X_train_scaled, y_train)
            use_scaled = True
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        eval_X = X_test_scaled if use_scaled else X_test
        y_pred = model.predict(eval_X)
        y_prob = model.predict_proba(eval_X)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        try:
            auc_val = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else float(accuracy_score(y_test, y_pred))
        except Exception:
            auc_val = float(accuracy_score(y_test, y_pred))

        metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred, zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, zero_division=0)),
            'f1_score': float(f1_score(y_test, y_pred, zero_division=0)),
            'roc_auc': auc_val,
            'train_samples': len(X_train),
            'test_samples': len(X_test)
        }
        
        cache_key = (dataset_id, model_type)
        self.cached_models[cache_key] = {
            'model': model,
            'use_scaled': use_scaled,
            'scaler': scaler,
            'metrics': metrics,
            'feature_names': feature_names,
            'model_version': f"v{abs(hash((dataset_id, model_type))) % 10000 / 1000:.1f}",
            'dataset_id': dataset_id,
            'model_type': model_type
        }
        
        self.split_data[cache_key] = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'X_train_scaled': X_train_scaled,
            'X_test_scaled': X_test_scaled
        }
        
        return self.cached_models[cache_key]

    def get_model(self, dataset_id: str, model_type: str):
        dataset_id = normalize_dataset_id(dataset_id)
        cache_key = (dataset_id, model_type)
        if cache_key not in self.cached_models:
            self._train_and_cache(dataset_id, model_type)
        return self.cached_models[cache_key]

    def get_split_data(self, dataset_id: str, model_type: str):
        dataset_id = normalize_dataset_id(dataset_id)
        cache_key = (dataset_id, model_type)
        if cache_key not in self.split_data:
            self._train_and_cache(dataset_id, model_type)
        return self.split_data[cache_key]

    def predict_instance(self, dataset_id: str, model_type: str, instance_vector: np.ndarray):
        dataset_id = normalize_dataset_id(dataset_id)
        model_pack = self.get_model(dataset_id, model_type)
        model = model_pack['model']
        use_scaled = model_pack['use_scaled']
        scaler = model_pack['scaler']
        
        X = np.array(instance_vector).reshape(1, -1)
        if use_scaled:
            X_eval = scaler.transform(X)
        else:
            X_eval = X
            
        prob = model.predict_proba(X_eval)[0]
        pred = int(np.argmax(prob))
        return {
            'prediction': pred,
            'probabilities': [float(p) for p in prob],
            'confidence': float(prob[pred])
        }

    def predict_batch_proba(self, dataset_id: str, model_type: str, X_batch: np.ndarray):
        dataset_id = normalize_dataset_id(dataset_id)
        model_pack = self.get_model(dataset_id, model_type)
        model = model_pack['model']
        use_scaled = model_pack['use_scaled']
        scaler = model_pack['scaler']
        
        if use_scaled:
            X_eval = scaler.transform(X_batch)
        else:
            X_eval = X_batch
        return model.predict_proba(X_eval)

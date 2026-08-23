import time
import io
import re
import scipy.special
import numpy as np
import shap
import shap.explainers._tree as st
from lime.lime_tabular import LimeTabularExplainer

# Patch shap XGBTreeModelLoader for XGBoost 2.x string base_score compatibility
def _patched_xgb_init(self, xgb_model):
    import xgboost as xgb
    st._check_xgboost_version(xgb.__version__)
    model = xgb_model
    raw = xgb_model.save_raw(raw_format='ubj')
    with io.BytesIO(raw) as fd:
        jmodel = st.decode_ubjson_buffer(fd)
    learner = jmodel['learner']
    learner_model_param = learner['learner_model_param']
    objective = learner['objective']
    booster = learner['gradient_booster']
    n_classes = max(int(learner_model_param['num_class']), 1)
    n_targets = max(int(learner_model_param['num_target']), 1)
    n_targets = max(n_targets, n_classes)
    if 'gbtree' in booster and 'model' not in booster:
        booster = booster['gbtree']
    if booster['model'].get('iteration_indptr', None) is not None:
        iteration_indptr = np.asarray(booster['model']['iteration_indptr'], dtype=np.int32)
        diff = np.diff(iteration_indptr)
    else:
        n_parallel_trees = int(booster['model']['gbtree_model_param']['num_parallel_tree'])
        diff = np.repeat(n_targets * n_parallel_trees, model.num_boosted_rounds())
    if np.any(diff != diff[0]):
        raise ValueError('vector-leaf is not yet supported.:', diff)
    self.n_trees_per_iter = int(diff[0])
    self.n_targets = n_targets
    
    raw_bs = learner_model_param['base_score']
    parsed_bs = float(re.sub(r'[\[\]]', '', str(raw_bs)).strip().split()[0])
    self.base_score = parsed_bs
    assert self.n_trees_per_iter > 0
    self.name_obj = objective['name']
    self.name_gbm = booster['name']
    
    if self.name_obj in ('binary:logistic', 'reg:logistic'):
        self.base_score = scipy.special.logit(parsed_bs)
    elif self.name_obj in ('reg:gamma', 'reg:tweedie', 'count:poisson', 'survival:cox', 'survival:aft'):
        self.base_score = np.log(self.base_score)
    else:
        self.base_score = parsed_bs
        
    self.num_feature = int(learner_model_param['num_feature'])
    self.num_class = int(learner_model_param['num_class'])
    trees = booster['model']['trees']
    self.num_trees = len(trees)
    self.node_parents = []
    self.node_cleft = []
    self.node_cright = []
    self.node_sindex = []
    self.children_default = []
    self.sum_hess = []
    self.values = []
    self.thresholds = []
    self.threshold_types = []
    self.features = []
    self.split_types = []
    self.categories = []
    feature_types = model.feature_types
    if feature_types is not None:
        cat_feature_indices = np.where(np.asarray(feature_types) == 'c')[0]
        if len(cat_feature_indices) == 0:
            self.cat_feature_indices = None
        else:
            self.cat_feature_indices = cat_feature_indices
    else:
        self.cat_feature_indices = None

    def to_integers(data):
        assert isinstance(data, list)
        return np.asanyarray(data, dtype=np.uint8)

    for i in range(self.num_trees):
        tree = trees[i]
        parents = np.asarray(tree['parents'])
        self.node_parents.append(parents)
        self.node_cleft.append(np.asarray(tree['left_children'], dtype=np.int32))
        self.node_cright.append(np.asarray(tree['right_children'], dtype=np.int32))
        self.node_sindex.append(np.asarray(tree['split_indices'], dtype=np.uint32))
        base_weight = np.asarray(tree['base_weights'], dtype=np.float32)
        if base_weight.size != self.node_cleft[-1].size:
            raise ValueError('vector-leaf is not yet supported.')
        default_left = to_integers(tree['default_left'])
        default_child = np.where(default_left == 1, self.node_cleft[-1], self.node_cright[-1]).astype(np.int64)
        self.children_default.append(default_child)
        self.sum_hess.append(np.asarray(tree['sum_hessian'], dtype=np.float64))
        is_leaf = self.node_cleft[-1] == -1
        split_cond = np.asarray(tree['split_conditions'], dtype=np.float32)
        leaf_weight = np.where(is_leaf, split_cond, 0.0)
        thresholds = np.where(is_leaf, 0.0, split_cond)
        thresholds = np.where(is_leaf, 0.0, np.nextafter(thresholds, -np.float32(np.inf)))
        threshold_types = np.zeros_like(thresholds, dtype=np.int32)
        self.values.append(leaf_weight.reshape(leaf_weight.size, 1))
        self.thresholds.append(thresholds)
        self.threshold_types.append(threshold_types)
        split_idx = np.asarray(tree['split_indices'], dtype=np.int64)
        self.features.append(split_idx)
        split_types = to_integers(tree['split_type'])
        self.split_types.append(split_types)
        cat_segments = tree.get('categories_segments', [])
        cat_sizes = tree.get('categories_sizes', [])
        cat_nodes = tree.get('categories_nodes', [])
        cats = tree.get('categories', [])
        if len(cat_segments) > 0 and len(cat_segments) == len(cat_sizes) == len(cat_nodes):
            tree_categories = self.parse_categories(cat_nodes, cat_segments, cat_sizes, cats, self.node_cleft[-1])
            self.categories.append(tree_categories)
        else:
            self.categories.append([])

if hasattr(st, 'XGBTreeModelLoader'):
    st.XGBTreeModelLoader.__init__ = _patched_xgb_init

def _safe_float(val):
    if val is None:
        return 0.0
    if isinstance(val, (int, float, np.floating, np.integer)):
        return float(val)
    if isinstance(val, (list, tuple, np.ndarray)):
        flat = np.asarray(val).flatten()
        return _safe_float(flat[0]) if len(flat) > 0 else 0.0
    clean = re.sub(r'[\[\]]', '', str(val)).strip()
    try:
        return float(clean.split()[0])
    except Exception:
        return 0.0

class XAIEngine:
    def __init__(self, model_manager):
        self.model_manager = model_manager
        self.lime_explainers = {} # key: (dataset_id, model_type, seed)

    def _get_lime_explainer(self, dataset_id: str, model_type: str, seed: int = 42, kernel_width: float = None):
        key = (dataset_id, model_type, seed, kernel_width)
        if key not in self.lime_explainers:
            split_data = self.model_manager.get_split_data(dataset_id, model_type)
            ds_info = self.model_manager.datasets[dataset_id]
            feature_names = ds_info['feature_names']
            
            explainer = LimeTabularExplainer(
                training_data=split_data['X_train'],
                feature_names=feature_names,
                class_names=ds_info['target_labels'],
                mode='classification',
                random_state=seed,
                kernel_width=kernel_width,
                discretize_continuous=False
            )
            self.lime_explainers[key] = explainer
        return self.lime_explainers[key]

    def explain_instance_shap(self, dataset_id: str, model_type: str, instance_vector: np.ndarray, config: dict = None):
        """
        Computes SHAP feature attributions.
        config options:
          - background_size: int (e.g. 50, 100, 200)
          - background_strategy: 'kmeans', 'random', 'medoid', 'zeros'
          - nsamples: int for KernelExplainer
        """
        start_time = time.perf_counter()
        config = config or {}
        model_pack = self.model_manager.get_model(dataset_id, model_type)
        split_data = self.model_manager.get_split_data(dataset_id, model_type)
        feature_names = model_pack['feature_names']
        model = model_pack['model']
        use_scaled = model_pack['use_scaled']
        scaler = model_pack['scaler']
        
        X_train = split_data['X_train_scaled'] if use_scaled else split_data['X_train']
        bg_size = min(config.get('background_size', 50), len(X_train))
        bg_strategy = config.get('background_strategy', 'random')
        
        # Prepare background data
        if bg_strategy == 'kmeans' and hasattr(shap, 'kmeans'):
            try:
                background = shap.kmeans(X_train, min(bg_size, 20))
            except Exception:
                background = X_train[:bg_size]
        elif bg_strategy == 'zeros':
            background = np.zeros((1, X_train.shape[1]))
        elif bg_strategy == 'mean':
            background = np.mean(X_train, axis=0, keepdims=True)
        else: # 'random'
            np.random.seed(config.get('seed', 42))
            idx = np.random.choice(len(X_train), size=bg_size, replace=False)
            background = X_train[idx]
        
        inst = np.array(instance_vector, dtype=float).reshape(1, -1)
        inst_eval = scaler.transform(inst) if use_scaled else inst
        
        try:
            if model_type in ['xgboost', 'lightgbm', 'random_forest']:
                explainer = shap.TreeExplainer(model, data=background)
                shap_values = explainer.shap_values(inst_eval)
                base_value = explainer.expected_value
            elif model_type == 'logistic_regression':
                explainer = shap.LinearExplainer(model, data=background)
                shap_values = explainer.shap_values(inst_eval)
                base_value = explainer.expected_value
            else:
                # KernelExplainer for Neural Network / Generic
                predict_fn = lambda x: model.predict_proba(scaler.transform(x) if use_scaled else x)
                explainer = shap.KernelExplainer(predict_fn, background)
                shap_values = explainer.shap_values(inst_eval, nsamples=config.get('nsamples', 100))
                base_value = explainer.expected_value
            
            # Format shap_values for target class (default: class 1)
            if hasattr(shap_values, 'values'):
                shap_values = shap_values.values

            if isinstance(shap_values, list):
                # Binary classification list: [class_0, class_1]
                target_idx = 1 if len(shap_values) > 1 else 0
                arr = np.asarray(shap_values[target_idx])
                vals = arr[0] if arr.ndim > 1 else arr
                base_val = _safe_float(base_value[target_idx] if (isinstance(base_value, (list, tuple, np.ndarray)) and len(base_value) > target_idx) else base_value)
            elif isinstance(shap_values, np.ndarray):
                if shap_values.ndim == 3:
                    # (samples, features, classes)
                    target_idx = 1 if shap_values.shape[2] > 1 else 0
                    vals = shap_values[0, :, target_idx]
                elif shap_values.ndim == 2:
                    vals = shap_values[0]
                else:
                    vals = shap_values
                base_val = _safe_float(base_value[1] if (isinstance(base_value, (list, tuple, np.ndarray)) and len(base_value) > 1) else base_value)
            else:
                vals = np.array(shap_values).flatten()
                base_val = _safe_float(base_value)

            attributions = {feature_names[i]: _safe_float(vals[i]) if i < len(vals) else 0.0 for i in range(len(feature_names))}
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            return {
                'success': True,
                'explainer_type': 'SHAP',
                'explainer_config': config,
                'feature_attributions': attributions,
                'base_value': base_val,
                'raw_vector': [_safe_float(attributions[f]) for f in feature_names],
                'latency_ms': round(latency_ms, 2),
                'error': None
            }
        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return {
                'success': False,
                'explainer_type': 'SHAP',
                'explainer_config': config,
                'feature_attributions': {f: 0.0 for f in feature_names},
                'base_value': 0.0,
                'raw_vector': [0.0] * len(feature_names),
                'latency_ms': round(latency_ms, 2),
                'error': str(e)
            }

    def explain_instance_lime(self, dataset_id: str, model_type: str, instance_vector: np.ndarray, config: dict = None):
        """
        Computes LIME feature attributions.
        config options:
          - seed: int (random state)
          - num_samples: int (e.g. 500, 1000, 2000)
          - kernel_width: float
          - num_features: int
        """
        start_time = time.perf_counter()
        config = config or {}
        seed = config.get('seed', 42)
        num_samples = config.get('num_samples', 800)
        kernel_width = config.get('kernel_width', None)
        
        model_pack = self.model_manager.get_model(dataset_id, model_type)
        feature_names = model_pack['feature_names']
        
        explainer = self._get_lime_explainer(
            dataset_id=dataset_id,
            model_type=model_type,
            seed=seed,
            kernel_width=kernel_width
        )
        
        inst = np.array(instance_vector, dtype=float).flatten()
        predict_fn = lambda X: self.model_manager.predict_batch_proba(dataset_id, model_type, X)
        
        try:
            exp = explainer.explain_instance(
                data_row=inst,
                predict_fn=predict_fn,
                num_features=len(feature_names),
                num_samples=num_samples,
                labels=(1,)
            )
            
            # Extract weights for class 1 using local_exp indices
            attributions = {f: 0.0 for f in feature_names}
            
            # 1. Try local_exp which maps directly: (feature_idx, weight)
            if hasattr(exp, 'local_exp') and 1 in exp.local_exp:
                for f_idx, weight in exp.local_exp[1]:
                    if 0 <= f_idx < len(feature_names):
                        attributions[feature_names[f_idx]] = _safe_float(weight)
            else:
                # Fallback to as_list mapping
                lime_map = dict(exp.as_list(label=1))
                for f in feature_names:
                    for k, v in lime_map.items():
                        if k.startswith(f + ' ') or k.endswith(' ' + f) or f == k or f' {f} ' in k:
                            attributions[f] = _safe_float(v)
                            break
            
            raw_vector = [_safe_float(attributions[f]) for f in feature_names]
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            intercept = float(exp.intercept[1]) if (hasattr(exp, 'intercept') and 1 in exp.intercept) else 0.0
            
            return {
                'success': True,
                'explainer_type': 'LIME',
                'explainer_config': config,
                'feature_attributions': attributions,
                'base_value': intercept,
                'raw_vector': raw_vector,
                'local_score': float(exp.score[1]) if (hasattr(exp, 'score') and 1 in exp.score) else 1.0,
                'latency_ms': round(latency_ms, 2),
                'error': None
            }
        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return {
                'success': False,
                'explainer_type': 'LIME',
                'explainer_config': config,
                'feature_attributions': {f: 0.0 for f in feature_names},
                'base_value': 0.0,
                'raw_vector': [0.0] * len(feature_names),
                'local_score': 0.0,
                'latency_ms': round(latency_ms, 2),
                'error': str(e)
            }

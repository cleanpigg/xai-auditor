import re
import time
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

def get_credit_risk_dataset():
    """
    Realistic Credit Risk dataset (e.g. Credit Risk Model v3.2 as cited in proposal).
    Features: Annual_Income, Credit_Score, Debt_To_Income, Loan_Amount, 
              Delinquency_Count, Employment_Years, Revolving_Utilization, Credit_History_Length
    Target: Default_Risk (0: Approved / Low Risk, 1: Default / High Risk)
    """
    np.random.seed(42)
    n_samples = 600
    
    annual_income = np.random.lognormal(mean=10.9, sigma=0.45, size=n_samples) # $30k - $150k
    annual_income = np.clip(annual_income, 25000, 220000)
    
    credit_score = np.random.normal(loc=680, scale=65, size=n_samples)
    credit_score = np.clip(credit_score, 480, 850)
    
    debt_to_income = np.random.beta(a=2, b=5, size=n_samples) * 0.70 # 0.05 - 0.60
    
    loan_amount = np.random.exponential(scale=18000, size=n_samples) + 3000
    loan_amount = np.clip(loan_amount, 3000, 80000)
    
    delinquency_count = np.random.poisson(lam=0.6, size=n_samples)
    delinquency_count = np.clip(delinquency_count, 0, 8)
    
    employment_years = np.random.exponential(scale=5.0, size=n_samples)
    employment_years = np.clip(employment_years, 0, 30)
    
    revolving_util = np.random.beta(a=3, b=3, size=n_samples) * 0.95
    credit_history_years = np.random.normal(loc=9, scale=4, size=n_samples)
    credit_history_years = np.clip(credit_history_years, 1, 35)
    
    # Ground truth logistic probability
    # High risk if high debt, low income, low credit score, high delinquencies
    z = (
        - 0.00003 * annual_income 
        - 0.015 * (credit_score - 650)
        + 5.5 * debt_to_income
        + 0.00004 * loan_amount
        + 0.65 * delinquency_count
        - 0.12 * employment_years
        + 2.8 * revolving_util
        - 0.08 * credit_history_years
        - 0.8
    )
    prob = 1 / (1 + np.exp(-z))
    default_risk = (prob > 0.45).astype(int)
    
    df = pd.DataFrame({
        'annual_income': np.round(annual_income, 0),
        'credit_score': np.round(credit_score, 0),
        'debt_to_income': np.round(debt_to_income, 3),
        'loan_amount': np.round(loan_amount, 0),
        'delinquency_count': delinquency_count.astype(int),
        'employment_years': np.round(employment_years, 1),
        'revolving_utilization': np.round(revolving_util, 3),
        'credit_history_years': np.round(credit_history_years, 1),
        'default_risk': default_risk
    })
    
    feature_names = [col for col in df.columns if col != 'default_risk']
    feature_display_names = {
        'annual_income': 'Annual Income ($)',
        'credit_score': 'FICO Credit Score',
        'debt_to_income': 'Debt-to-Income (DTI)',
        'loan_amount': 'Requested Loan Amount ($)',
        'delinquency_count': 'Prior Delinquencies (count)',
        'employment_years': 'Employment Duration (years)',
        'revolving_utilization': 'Revolving Line Utilization',
        'credit_history_years': 'Credit History Length (years)'
    }
    
    return {
        'id': 'credit_risk_v32',
        'name': 'Credit Risk Model v3.2',
        'domain': 'Banking & Financial Lending',
        'description': 'Evaluates credit underwriting risk & default probability for retail loan applications.',
        'target_col': 'default_risk',
        'target_labels': ['Approved / Low Risk', 'Default Risk / Reject'],
        'feature_names': feature_names,
        'feature_display_names': feature_display_names,
        'dataframe': df
    }

def get_healthcare_readmission_dataset():
    """
    Healthcare 30-day Patient Readmission dataset.
    Features: Age, Charlson_Comorbidity_Index, Prior_Admissions_12M, Length_Of_Stay,
              HbA1c_Level, Polypharmacy_Count, Systolic_BP, Mobility_Score
    Target: Readmitted_30D (0: No Readmission, 1: Readmitted)
    """
    np.random.seed(101)
    n_samples = 500
    
    age = np.random.normal(loc=67, scale=12, size=n_samples)
    age = np.clip(age, 22, 95)
    
    charlson_index = np.random.poisson(lam=2.4, size=n_samples)
    charlson_index = np.clip(charlson_index, 0, 10)
    
    prior_admissions = np.random.poisson(lam=1.2, size=n_samples)
    prior_admissions = np.clip(prior_admissions, 0, 8)
    
    length_of_stay = np.random.exponential(scale=4.5, size=n_samples) + 1.0
    length_of_stay = np.clip(length_of_stay, 1, 28)
    
    hba1c = np.random.normal(loc=6.8, scale=1.4, size=n_samples)
    hba1c = np.clip(hba1c, 4.5, 13.0)
    
    polypharmacy_count = np.random.poisson(lam=6.5, size=n_samples)
    systolic_bp = np.random.normal(loc=135, scale=18, size=n_samples)
    mobility_score = np.random.beta(a=3, b=2, size=n_samples) * 100
    
    z = (
        0.03 * (age - 60)
        + 0.45 * charlson_index
        + 0.55 * prior_admissions
        + 0.11 * length_of_stay
        + 0.25 * (hba1c - 6.0)
        + 0.08 * polypharmacy_count
        - 0.025 * mobility_score
        - 1.5
    )
    prob = 1 / (1 + np.exp(-z))
    readmitted = (prob > 0.48).astype(int)
    
    df = pd.DataFrame({
        'age': np.round(age, 0).astype(int),
        'charlson_comorbidity_index': charlson_index.astype(int),
        'prior_admissions_12m': prior_admissions.astype(int),
        'length_of_stay_days': np.round(length_of_stay, 1),
        'hba1c_level': np.round(hba1c, 1),
        'polypharmacy_med_count': polypharmacy_count.astype(int),
        'systolic_bp': np.round(systolic_bp, 0).astype(int),
        'mobility_score': np.round(mobility_score, 1),
        'readmitted_30d': readmitted
    })
    
    feature_names = [c for c in df.columns if c != 'readmitted_30d']
    feature_display_names = {
        'age': 'Patient Age (years)',
        'charlson_comorbidity_index': 'Charlson Comorbidity Index',
        'prior_admissions_12m': 'Prior Inpatient Admissions (12M)',
        'length_of_stay_days': 'Index Stay Duration (days)',
        'hba1c_level': 'Glycated Hemoglobin (HbA1c %)',
        'polypharmacy_med_count': 'Active Medications Count',
        'systolic_bp': 'Admission Systolic BP (mmHg)',
        'mobility_score': 'Functional Mobility Score (0-100)'
    }
    
    return {
        'id': 'healthcare_readmission',
        'name': 'Clinical Readmission Risk Model',
        'domain': 'Healthcare & Clinical Decision Support',
        'description': 'Predicts 30-day hospital readmission risk for clinical care coordination.',
        'target_col': 'readmitted_30d',
        'target_labels': ['Routine Discharge', '30-Day Readmission Risk'],
        'feature_names': feature_names,
        'feature_display_names': feature_display_names,
        'dataframe': df
    }

def get_fraud_detection_dataset():
    """
    Financial Transaction Fraud Detection dataset.
    Features: Transaction_Amount, Velocity_24H, Distance_From_Home_KM, Foreign_Country_Flag,
              Device_Trust_Score, Card_Present_Flag, Failed_PIN_Attempts
    Target: Is_Fraud (0: Legitimate, 1: Fraudulent)
    """
    np.random.seed(202)
    n_samples = 550
    
    tx_amount = np.random.exponential(scale=120, size=n_samples) + 5
    velocity_24h = np.random.poisson(lam=3.2, size=n_samples)
    distance_home = np.random.exponential(scale=25, size=n_samples)
    foreign_tx = np.random.binomial(n=1, p=0.08, size=n_samples)
    device_trust = np.random.beta(a=5, b=2, size=n_samples) * 100
    card_present = np.random.binomial(n=1, p=0.65, size=n_samples)
    failed_pins = np.random.poisson(lam=0.15, size=n_samples)
    
    z = (
        0.008 * tx_amount
        + 0.35 * velocity_24h
        + 0.015 * distance_home
        + 1.8 * foreign_tx
        - 0.04 * device_trust
        - 1.2 * card_present
        + 1.5 * failed_pins
        - 0.9
    )
    prob = 1 / (1 + np.exp(-z))
    is_fraud = (prob > 0.50).astype(int)
    
    df = pd.DataFrame({
        'transaction_amount': np.round(tx_amount, 2),
        'velocity_24h': velocity_24h.astype(int),
        'distance_from_home_km': np.round(distance_home, 1),
        'is_foreign_country': foreign_tx.astype(int),
        'device_trust_score': np.round(device_trust, 1),
        'is_card_present': card_present.astype(int),
        'failed_pin_attempts': failed_pins.astype(int),
        'is_fraud': is_fraud
    })
    
    feature_names = [c for c in df.columns if c != 'is_fraud']
    feature_display_names = {
        'transaction_amount': 'Transaction Amount ($)',
        'velocity_24h': '24-Hour Transaction Frequency',
        'distance_from_home_km': 'Distance from Cardholder Home (km)',
        'is_foreign_country': 'Cross-Border Foreign Transaction Flag',
        'device_trust_score': 'Device Biometric / Trust Score (0-100)',
        'is_card_present': 'Physical Card Present Flag',
        'failed_pin_attempts': 'Failed PIN / Auth Attempts'
    }
    
    return {
        'id': 'fraud_detection',
        'name': 'Real-Time Fraud Detection Engine',
        'domain': 'Fintech & Payment Security',
        'description': 'Identifies anomalous payment transactions requiring fraud intervention.',
        'target_col': 'is_fraud',
        'target_labels': ['Legitimate Transaction', 'Flagged Fraud'],
        'feature_names': feature_names,
        'feature_display_names': feature_display_names,
        'dataframe': df
    }

def normalize_dataset_id(dataset_id: str) -> str:
    if not dataset_id:
        return 'credit_risk_v32'
    normalized = str(dataset_id).strip().lower().replace(' ', '_')
    if normalized in ('credit_risk', 'credit_risk_v32', 'credit', 'credit_v32'):
        return 'credit_risk_v32'
    if normalized in ('healthcare', 'healthcare_readmission', 'readmission'):
        return 'healthcare_readmission'
    if normalized in ('fraud', 'fraud_detection', 'fraud_risk'):
        return 'fraud_detection'
    return normalized

def create_custom_dataset(df_raw: pd.DataFrame, name: str, domain: str = 'Custom Domain', description: str = '', target_col: str = None, target_labels: list = None) -> dict:
    """
    Cleans, encodes, and registers a custom pandas DataFrame into an Explainability Auditor dataset.
    """
    df = df_raw.copy()
    
    # Strip whitespace from column headers and deduplicate if necessary
    clean_column_names = []
    seen_names = {}
    for col in df.columns:
        c_str = str(col).strip()
        if not c_str:
            c_str = "feature"
        c_clean = re.sub(r'[^a-zA-Z0-9_]', '_', c_str).strip('_').lower()
        if not c_clean:
            c_clean = "col"
        if c_clean in seen_names:
            seen_names[c_clean] += 1
            c_clean = f"{c_clean}_{seen_names[c_clean]}"
        else:
            seen_names[c_clean] = 0
        clean_column_names.append(c_clean)
    df.columns = clean_column_names
    
    # Drop completely empty columns and rows
    df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)
    
    if len(df) < 15:
        raise ValueError("Uploaded dataset must contain at least 15 valid rows for model training and explainability auditing.")
    
    # Cap sample size at 3000 rows for responsive interactive performance
    if len(df) > 3000:
        df = df.sample(n=3000, random_state=42).reset_index(drop=True)
    
    # Auto-detect target column if not provided
    if target_col:
        target_col_clean = re.sub(r'[^a-zA-Z0-9_]', '_', str(target_col).strip()).strip('_').lower()
        if target_col_clean in df.columns:
            target_col = target_col_clean
        elif target_col in df.columns:
            pass
        else:
            target_col = None

    if not target_col or target_col not in df.columns:
        candidates = ['target', 'label', 'class', 'churn', 'default', 'risk', 'fraud', 'readmitted', 'status', 'outcome', 'y']
        found = None
        for cand in candidates:
            for col in df.columns:
                if cand == col.lower() or cand in col.lower():
                    found = col
                    break
            if found:
                break
        target_col = found if found else df.columns[-1]

    # Process target column into binary (0 or 1)
    y_raw = df[target_col]
    unique_vals = y_raw.dropna().unique()
    
    if len(unique_vals) < 2:
        raise ValueError(f"Target column '{target_col}' has only 1 distinct class. Classification models require at least 2 distinct outcome classes.")
    
    if len(unique_vals) == 2:
        val_map = {unique_vals[0]: 0, unique_vals[1]: 1}
        df[target_col] = y_raw.map(val_map).fillna(0).astype(int)
        if not target_labels or len(target_labels) != 2:
            target_labels = [f"Class {unique_vals[0]}", f"Class {unique_vals[1]}"]
    elif np.issubdtype(y_raw.dtype, np.number):
        # Binarize continuous values around the median
        med = float(y_raw.median())
        df[target_col] = (y_raw > med).astype(int)
        if not target_labels or len(target_labels) != 2:
            target_labels = [f"Below Median (≤ {med:.2f})", f"Above Median (> {med:.2f})"]
    else:
        # Multi-class categorical: binarize most frequent class vs rest
        top_val = y_raw.value_counts().index[0]
        df[target_col] = (y_raw == top_val).astype(int)
        if not target_labels or len(target_labels) != 2:
            target_labels = [f"Not {top_val}", f"{top_val}"]

    # Identify and clean feature columns
    raw_feature_cols = [c for c in df.columns if c != target_col]
    clean_cols = {}
    
    for c in raw_feature_cols:
        series = df[c]
        if series.nunique() <= 1:
            # Constant or empty column - skip
            continue
            
        # Try stripping currency, commas, percentages if object
        if series.dtype == 'object' or isinstance(series.dtype, pd.CategoricalDtype):
            # Check if this string series is actually formatted numbers (e.g. "$1,200", "25%")
            sample_str = series.dropna().astype(str)
            cleaned_str = sample_str.str.replace(r'[\$,€,£,%\s]', '', regex=True)
            numeric_conv = pd.to_numeric(cleaned_str, errors='coerce')
            
            if numeric_conv.notna().sum() > 0.8 * len(sample_str):
                # Successfully parsed as formatted numeric
                median_val = float(numeric_conv.median()) if not pd.isna(numeric_conv.median()) else 0.0
                clean_cols[c] = numeric_conv.fillna(median_val)
                continue
                
            if series.nunique() > len(df) * 0.85 and series.nunique() > 50:
                # High cardinality unique string (likely an ID/UUID column) - skip
                continue
                
            # Label encode standard categorical
            codes, _ = pd.factorize(series.fillna('Unknown'))
            clean_cols[c] = codes
        else:
            # Numeric column: replace inf with NaN, then fill NaNs with median
            num_series = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)
            median_val = float(num_series.median()) if not pd.isna(num_series.median()) else 0.0
            clean_cols[c] = num_series.fillna(median_val)

    processed_df = pd.DataFrame(clean_cols)
    for col in processed_df.columns:
        processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce').fillna(0.0)
        
    processed_df[target_col] = df[target_col].values
    
    feature_names = [c for c in processed_df.columns if c != target_col]
    if len(feature_names) < 2:
        raise ValueError("Dataset must contain at least 2 usable predictive feature columns.")
        
    # Generate human readable display names
    feature_display_names = {}
    for f in feature_names:
        words = f.replace('_', ' ').split()
        title_case = ' '.join(w.capitalize() for w in words)
        feature_display_names[f] = title_case

    clean_prefix = re.sub(r'[^a-zA-Z0-9_]', '', name.lower().replace(' ', '_'))[:20]
    if not clean_prefix:
        clean_prefix = "dataset"
    dataset_id = f"custom_{clean_prefix}_{str(int(time.time()))[-4:]}"
    
    return {
        'id': dataset_id,
        'name': name.strip() if name.strip() else 'Custom Uploaded Dataset',
        'domain': domain.strip() if domain.strip() else 'User Custom Dataset',
        'description': description.strip() if description.strip() else f'Custom user-uploaded dataset with {len(processed_df)} records and {len(feature_names)} features.',
        'target_col': target_col,
        'target_labels': target_labels if (target_labels and len(target_labels) == 2) else ['Negative Class (0)', 'Positive Class (1)'],
        'feature_names': feature_names,
        'feature_display_names': feature_display_names,
        'dataframe': processed_df
    }

def get_all_datasets():
    cr = get_credit_risk_dataset()
    hc = get_healthcare_readmission_dataset()
    fd = get_fraud_detection_dataset()
    return {
        'credit_risk_v32': cr,
        'credit_risk': cr,
        'healthcare_readmission': hc,
        'healthcare': hc,
        'fraud_detection': fd,
        'fraud': fd
    }


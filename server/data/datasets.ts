import { DatasetMeta } from '../../src/types';

export interface InternalDataset extends DatasetMeta {
  raw_data: Record<string, any>[];
  numeric_features: string[];
  feature_means: Record<string, number>;
  feature_stds: Record<string, number>;
  feature_mins: Record<string, number>;
  feature_maxs: Record<string, number>;
  X: number[][]; // normalized or numeric matrix
  y: number[];   // target vector
}

// Generate realistic synthetic credit risk dataset
function generateCreditRiskData(): InternalDataset {
  const feature_names = [
    'credit_score',
    'debt_to_income_ratio',
    'annual_income',
    'loan_amount',
    'delinquency_history',
    'revolving_utilization',
    'employment_years',
    'open_credit_lines',
    'inquiries_last_6m'
  ];

  const feature_display_names: Record<string, string> = {
    credit_score: 'FICO Credit Score (300-850)',
    debt_to_income_ratio: 'Debt-to-Income Ratio (DTI)',
    annual_income: 'Annual Verifiable Income ($)',
    loan_amount: 'Requested Loan Amount ($)',
    delinquency_history: 'Prior 30+ Day Delinquencies (Count)',
    revolving_utilization: 'Revolving Credit Line Utilization (%)',
    employment_years: 'Current Employment Duration (Years)',
    open_credit_lines: 'Total Open Credit Accounts',
    inquiries_last_6m: 'Recent Hard Inquiries (Last 6M)'
  };

  const total_records = 1200;
  const raw_data: Record<string, any>[] = [];
  const X: number[][] = [];
  const y: number[] = [];

  // Seeded deterministic generation
  let positiveCount = 0;
  for (let i = 0; i < total_records; i++) {
    const seed = (i * 9301 + 49297) % 233280;
    const r1 = seed / 233280;
    const r2 = ((i * 49297 + 9301) % 233280) / 233280;
    const r3 = ((i * 12345 + 67890) % 233280) / 233280;

    const credit_score = Math.round(580 + r1 * 260);
    const debt_to_income_ratio = Number((0.10 + r2 * 0.45).toFixed(3));
    const annual_income = Math.round(28000 + r3 * 110000);
    const loan_amount = Math.round(5000 + (r1 * 0.6 + r2 * 0.4) * 45000);
    const delinquency_history = r2 > 0.75 ? Math.floor(1 + r1 * 4) : 0;
    const revolving_utilization = Number((0.05 + (1 - r1 * 0.5 + r2 * 0.5) * 0.85).toFixed(3));
    const employment_years = Math.round(1 + r3 * 18);
    const open_credit_lines = Math.round(2 + r2 * 14);
    const inquiries_last_6m = Math.floor(r1 * 5);

    // Logistic risk function
    const logit = -3.5 
      + (700 - credit_score) * 0.015 
      + (debt_to_income_ratio - 0.28) * 6.5 
      + (revolving_utilization - 0.40) * 4.2 
      + delinquency_history * 0.85 
      + inquiries_last_6m * 0.35 
      - (annual_income - 65000) * 0.000025;

    const prob = 1 / (1 + Math.exp(-logit));
    const target = prob > 0.45 ? 1 : 0;
    if (target === 1) positiveCount++;

    const rowObj: Record<string, any> = {
      id: `CR-${1000 + i}`,
      credit_score,
      debt_to_income_ratio,
      annual_income,
      loan_amount,
      delinquency_history,
      revolving_utilization,
      employment_years,
      open_credit_lines,
      inquiries_last_6m,
      loan_default_risk: target
    };
    raw_data.push(rowObj);

    X.push([
      credit_score,
      debt_to_income_ratio,
      annual_income,
      loan_amount,
      delinquency_history,
      revolving_utilization,
      employment_years,
      open_credit_lines,
      inquiries_last_6m
    ]);
    y.push(target);
  }

  const { means, stds, mins, maxs } = computeStats(X, feature_names);

  return {
    id: 'credit_risk_v32',
    name: 'Retail Credit Risk Benchmark v3.2',
    domain: 'Consumer Lending & Credit Underwriting',
    description: 'Tabular consumer lending portfolio featuring borrower bureau scores, debt burden indices, and 24-month delinquency default outcomes.',
    target_col: 'loan_default_risk',
    target_labels: ['Non-Default (Prime)', 'Default / Charge-Off'],
    feature_names,
    feature_display_names,
    total_records,
    positive_class_ratio: Number((positiveCount / total_records).toFixed(3)),
    raw_data,
    numeric_features: feature_names,
    feature_means: means,
    feature_stds: stds,
    feature_mins: mins,
    feature_maxs: maxs,
    X,
    y
  };
}

// Generate clinical readmission dataset
function generateClinicalData(): InternalDataset {
  const feature_names = [
    'patient_age',
    'bmi_index',
    'systolic_blood_pressure',
    'fasting_glucose',
    'charlson_comorbidity_index',
    'prior_admissions_12m',
    'inpatient_length_of_stay',
    'medication_count',
    'creatinine_level'
  ];

  const feature_display_names: Record<string, string> = {
    patient_age: 'Patient Age (Years)',
    bmi_index: 'Body Mass Index (BMI kg/m²)',
    systolic_blood_pressure: 'Systolic Blood Pressure (mmHg)',
    fasting_glucose: 'Fasting Blood Glucose (mg/dL)',
    charlson_comorbidity_index: 'Charlson Comorbidity Score (0-10)',
    prior_admissions_12m: 'Prior Hospitalizations (Past 12M)',
    inpatient_length_of_stay: 'Index Stay Length of Stay (Days)',
    medication_count: 'Discharge Active Prescription Count',
    creatinine_level: 'Serum Creatinine (mg/dL)'
  };

  const total_records = 1000;
  const raw_data: Record<string, any>[] = [];
  const X: number[][] = [];
  const y: number[] = [];

  let positiveCount = 0;
  for (let i = 0; i < total_records; i++) {
    const r1 = ((i * 7919 + 104729) % 233280) / 233280;
    const r2 = ((i * 104729 + 7919) % 233280) / 233280;
    const r3 = ((i * 3571 + 99991) % 233280) / 233280;

    const patient_age = Math.round(35 + r1 * 52);
    const bmi_index = Number((19.5 + r2 * 22.0).toFixed(1));
    const systolic_blood_pressure = Math.round(105 + r3 * 65);
    const fasting_glucose = Math.round(80 + (r1 * 0.7 + r2 * 0.3) * 140);
    const charlson_comorbidity_index = Math.floor(r2 * 6);
    const prior_admissions_12m = r1 > 0.65 ? Math.floor(1 + r3 * 5) : 0;
    const inpatient_length_of_stay = Math.round(1 + r2 * 14);
    const medication_count = Math.round(2 + r3 * 16);
    const creatinine_level = Number((0.7 + r1 * 2.1).toFixed(2));

    const logit = -4.0 
      + (patient_age - 60) * 0.035 
      + charlson_comorbidity_index * 0.45 
      + prior_admissions_12m * 0.65 
      + (inpatient_length_of_stay - 4) * 0.12 
      + (creatinine_level - 1.1) * 0.8;

    const prob = 1 / (1 + Math.exp(-logit));
    const target = prob > 0.42 ? 1 : 0;
    if (target === 1) positiveCount++;

    const rowObj: Record<string, any> = {
      id: `MED-${2000 + i}`,
      patient_age,
      bmi_index,
      systolic_blood_pressure,
      fasting_glucose,
      charlson_comorbidity_index,
      prior_admissions_12m,
      inpatient_length_of_stay,
      medication_count,
      creatinine_level,
      readmission_30d: target
    };
    raw_data.push(rowObj);

    X.push([
      patient_age,
      bmi_index,
      systolic_blood_pressure,
      fasting_glucose,
      charlson_comorbidity_index,
      prior_admissions_12m,
      inpatient_length_of_stay,
      medication_count,
      creatinine_level
    ]);
    y.push(target);
  }

  const { means, stds, mins, maxs } = computeStats(X, feature_names);

  return {
    id: 'clinical_readmission_v4',
    name: 'Clinical 30-Day Readmission Risk v4',
    domain: 'Healthcare & Inpatient Risk Stratification',
    description: 'Electronic health record cohort tracking post-discharge 30-day emergency hospital readmission factors and comorbidity markers.',
    target_col: 'readmission_30d',
    target_labels: ['No Readmission', '30-Day Readmission'],
    feature_names,
    feature_display_names,
    total_records,
    positive_class_ratio: Number((positiveCount / total_records).toFixed(3)),
    raw_data,
    numeric_features: feature_names,
    feature_means: means,
    feature_stds: stds,
    feature_mins: mins,
    feature_maxs: maxs,
    X,
    y
  };
}

// Generate payment fraud dataset
function generateFraudData(): InternalDataset {
  const feature_names = [
    'transaction_amount',
    'cardholder_distance_miles',
    'device_trust_score',
    'hour_of_day',
    'foreign_transaction_flag',
    'velocity_last_1hr_tx_count',
    'merchant_risk_category',
    'cvv_match_status'
  ];

  const feature_display_names: Record<string, string> = {
    transaction_amount: 'Payment Amount ($ USD)',
    cardholder_distance_miles: 'Physical Distance from Home (Miles)',
    device_trust_score: 'Device Fingerprint Trust (0-100)',
    hour_of_day: 'Transaction Hour (0-23 UTC)',
    foreign_transaction_flag: 'Cross-Border Foreign Currency Flag',
    velocity_last_1hr_tx_count: '1-Hour Transaction Velocity',
    merchant_risk_category: 'Merchant MCC Risk Tier (1-5)',
    cvv_match_status: 'CVV2 Verification Match (1=Match, 0=Mismatch)'
  };

  const total_records = 1500;
  const raw_data: Record<string, any>[] = [];
  const X: number[][] = [];
  const y: number[] = [];

  let positiveCount = 0;
  for (let i = 0; i < total_records; i++) {
    const r1 = ((i * 13337 + 55555) % 233280) / 233280;
    const r2 = ((i * 55555 + 13337) % 233280) / 233280;
    const r3 = ((i * 99991 + 77777) % 233280) / 233280;

    const transaction_amount = Math.round(8 + Math.pow(r1, 2.5) * 2400);
    const cardholder_distance_miles = Math.round(r2 < 0.8 ? r2 * 25 : 50 + r3 * 3500);
    const device_trust_score = Math.round(15 + r3 * 85);
    const hour_of_day = Math.floor(r1 * 24);
    const foreign_transaction_flag = r2 > 0.88 ? 1 : 0;
    const velocity_last_1hr_tx_count = Math.floor(1 + Math.pow(r3, 3) * 12);
    const merchant_risk_category = Math.floor(1 + r2 * 5);
    const cvv_match_status = r1 > 0.05 ? 1 : 0;

    const logit = -4.5 
      + (transaction_amount > 400 ? 1.5 : 0) 
      + (cardholder_distance_miles > 300 ? 1.8 : 0) 
      + (50 - device_trust_score) * 0.04 
      + (velocity_last_1hr_tx_count > 4 ? 1.6 : 0) 
      + foreign_transaction_flag * 1.2 
      + (cvv_match_status === 0 ? 2.5 : 0);

    const prob = 1 / (1 + Math.exp(-logit));
    const target = prob > 0.40 ? 1 : 0;
    if (target === 1) positiveCount++;

    const rowObj: Record<string, any> = {
      id: `TX-${3000 + i}`,
      transaction_amount,
      cardholder_distance_miles,
      device_trust_score,
      hour_of_day,
      foreign_transaction_flag,
      velocity_last_1hr_tx_count,
      merchant_risk_category,
      cvv_match_status,
      is_fraudulent: target
    };
    raw_data.push(rowObj);

    X.push([
      transaction_amount,
      cardholder_distance_miles,
      device_trust_score,
      hour_of_day,
      foreign_transaction_flag,
      velocity_last_1hr_tx_count,
      merchant_risk_category,
      cvv_match_status
    ]);
    y.push(target);
  }

  const { means, stds, mins, maxs } = computeStats(X, feature_names);

  return {
    id: 'fraud_detection_v2',
    name: 'Payment Card Transaction Fraud v2',
    domain: 'Financial Crime & Fraud Prevention',
    description: 'High-frequency transaction streaming records containing velocity counters, geolocation divergence, and authorization risk signals.',
    target_col: 'is_fraudulent',
    target_labels: ['Legitimate Transaction', 'Confirmed Fraudulent'],
    feature_names,
    feature_display_names,
    total_records,
    positive_class_ratio: Number((positiveCount / total_records).toFixed(3)),
    raw_data,
    numeric_features: feature_names,
    feature_means: means,
    feature_stds: stds,
    feature_mins: mins,
    feature_maxs: maxs,
    X,
    y
  };
}

function computeStats(X: number[][], feature_names: string[]) {
  const n = X.length;
  const p = feature_names.length;
  const means: Record<string, number> = {};
  const stds: Record<string, number> = {};
  const mins: Record<string, number> = {};
  const maxs: Record<string, number> = {};

  for (let j = 0; j < p; j++) {
    const colName = feature_names[j];
    let sum = 0;
    let minVal = Infinity;
    let maxVal = -Infinity;

    for (let i = 0; i < n; i++) {
      const val = X[i][j];
      sum += val;
      if (val < minVal) minVal = val;
      if (val > maxVal) maxVal = val;
    }
    const mean = sum / n;
    means[colName] = mean;
    mins[colName] = minVal;
    maxs[colName] = maxVal;

    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const diff = X[i][j] - mean;
      varSum += diff * diff;
    }
    stds[colName] = Math.sqrt(varSum / Math.max(1, n - 1)) || 1.0;
  }

  return { means, stds, mins, maxs };
}

// In-Memory Database Registry
const datasetRegistry: Map<string, InternalDataset> = new Map();

// Initialize benchmark datasets
const credit = generateCreditRiskData();
const clinical = generateClinicalData();
const fraud = generateFraudData();

datasetRegistry.set(credit.id, credit);
datasetRegistry.set(clinical.id, clinical);
datasetRegistry.set(fraud.id, fraud);

export function getAllDatasets(): DatasetMeta[] {
  return Array.from(datasetRegistry.values()).map(d => ({
    id: d.id,
    name: d.name,
    domain: d.domain,
    description: d.description,
    target_col: d.target_col,
    target_labels: d.target_labels,
    feature_names: d.feature_names,
    feature_display_names: d.feature_display_names,
    total_records: d.total_records,
    positive_class_ratio: d.positive_class_ratio
  }));
}

export function getDatasetById(id: string): InternalDataset | undefined {
  return datasetRegistry.get(id);
}

// Robust Custom CSV Ingestion & Parsing
export function parseAndRegisterCsv(
  csvText: string,
  meta: {
    name: string;
    domain: string;
    description: string;
    target_col: string;
    target_labels?: string[];
  }
): InternalDataset {
  const lines = csvText.trim().split(/\r?\n/).filter(line => line.trim().length > 0);
  if (lines.length < 5) {
    throw new Error('CSV must contain at least a header and 4 observation rows.');
  }

  // Parse header
  const headers = lines[0].split(',').map(h => h.trim().replace(/^"|"$/g, ''));
  const targetCol = meta.target_col || headers[headers.length - 1];

  if (!headers.includes(targetCol)) {
    throw new Error(`Specified target column '${targetCol}' was not found in CSV headers: [${headers.join(', ')}]`);
  }

  const raw_data: Record<string, any>[] = [];
  const rawRows: Record<string, string>[] = [];

  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(',').map(p => p.trim().replace(/^"|"$/g, ''));
    if (parts.length !== headers.length) continue; // skip malformed lines

    const row: Record<string, string> = {};
    headers.forEach((h, idx) => {
      row[h] = parts[idx];
    });
    rawRows.push(row);
  }

  if (rawRows.length < 5) {
    throw new Error('Insufficient valid data rows found in CSV (minimum 5 required).');
  }

  // Identify numeric vs categorical columns
  const featureCols = headers.filter(h => h !== targetCol && h.toLowerCase() !== 'id');
  const numericFeatures: string[] = [];
  const categoricalMappers: Record<string, Map<string, number>> = {};

  featureCols.forEach(col => {
    let numericCount = 0;
    const distinctValues = new Set<string>();

    rawRows.forEach(r => {
      const val = r[col];
      if (val !== undefined && val !== '' && !isNaN(Number(val))) {
        numericCount++;
      }
      distinctValues.add(val);
    });

    if (numericCount / rawRows.length > 0.85) {
      numericFeatures.push(col);
    } else {
      // Categorical encoder
      const map = new Map<string, number>();
      let code = 0;
      distinctValues.forEach(v => {
        map.set(v, code++);
      });
      categoricalMappers[col] = map;
      numericFeatures.push(col); // Included as encoded numeric
    }
  });

  // Check target mapping (binary classification)
  const targetDistinct = Array.from(new Set(rawRows.map(r => r[targetCol])));
  const targetMap = new Map<string, number>();
  if (targetDistinct.length > 2) {
    throw new Error(`The target column '${targetCol}' has ${targetDistinct.length} distinct classes. The Explainability Auditor currently expects binary classification.`);
  }

  targetDistinct.forEach((val, idx) => {
    targetMap.set(val, idx);
  });

  const X: number[][] = [];
  const y: number[] = [];
  let positiveCount = 0;

  // Impute mean for missing values in numeric features
  const colSums: Record<string, number> = {};
  const colCounts: Record<string, number> = {};
  numericFeatures.forEach(f => {
    colSums[f] = 0;
    colCounts[f] = 0;
  });

  rawRows.forEach(r => {
    numericFeatures.forEach(f => {
      const val = Number(r[f]);
      if (!isNaN(val)) {
        colSums[f] += val;
        colCounts[f]++;
      }
    });
  });

  const colMeans: Record<string, number> = {};
  numericFeatures.forEach(f => {
    colMeans[f] = colCounts[f] > 0 ? colSums[f] / colCounts[f] : 0;
  });

  // Build matrix
  rawRows.forEach((r, idx) => {
    const rowObj: Record<string, any> = { id: `REC-${1000 + idx}` };
    const rowVec: number[] = [];

    numericFeatures.forEach(f => {
      let numVal: number;
      if (categoricalMappers[f]) {
        numVal = categoricalMappers[f].get(r[f]) ?? 0;
      } else {
        const parsed = Number(r[f]);
        numVal = isNaN(parsed) ? colMeans[f] : parsed;
      }
      rowVec.push(numVal);
      rowObj[f] = numVal;
    });

    const targetNum = targetMap.get(r[targetCol]) ?? 0;
    rowObj[targetCol] = targetNum;
    if (targetNum === 1) positiveCount++;

    raw_data.push(rowObj);
    X.push(rowVec);
    y.push(targetNum);
  });

  const displayNames: Record<string, string> = {};
  numericFeatures.forEach(f => {
    displayNames[f] = f.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
  });

  const { means, stds, mins, maxs } = computeStats(X, numericFeatures);

  const customId = `custom_${Date.now()}`;
  const datasetObj: InternalDataset = {
    id: customId,
    name: meta.name || 'Custom Ingested Dataset',
    domain: meta.domain || 'Custom Domain Analysis',
    description: meta.description || 'User-uploaded tabular dataset normalized for multi-dimensional explainability assurance.',
    target_col: targetCol,
    target_labels: meta.target_labels || [targetDistinct[0] || 'Class 0', targetDistinct[1] || 'Class 1'],
    feature_names: numericFeatures,
    feature_display_names: displayNames,
    total_records: X.length,
    positive_class_ratio: Number((positiveCount / X.length).toFixed(3)),
    raw_data,
    numeric_features: numericFeatures,
    feature_means: means,
    feature_stds: stds,
    feature_mins: mins,
    feature_maxs: maxs,
    X,
    y
  };

  datasetRegistry.set(customId, datasetObj);
  return datasetObj;
}

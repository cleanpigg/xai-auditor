import { 
  DatasetMeta, 
  DatasetPreviewResult,
  ModelMeta, 
  ModelInfo, 
  GovernanceReport, 
  StabilityResult, 
  FidelityResult, 
  ConsistencyResult, 
  DriftResult, 
  ManipulationResult, 
  CoverageResult, 
  RiskSummary, 
  ExplanationRecord 
} from './types';

const API_BASE = '/api';

async function handleResponse<T>(res: Response, context: string): Promise<T> {
  const text = await res.text();
  if (!text || !text.trim()) {
    if (!res.ok) {
      throw new Error(`${context} failed with HTTP status ${res.status}: ${res.statusText || 'Empty response'}`);
    }
    throw new Error(`${context} returned an empty response`);
  }
  
  let data: any;
  try {
    data = JSON.parse(text);
  } catch (err: any) {
    if (!res.ok) {
      throw new Error(`${context} failed with HTTP ${res.status}: ${text.slice(0, 150)}`);
    }
    throw new Error(`${context} returned invalid JSON: ${err.message}`);
  }

  if (!res.ok) {
    const errorMsg = data?.error || data?.message || `${context} failed with status ${res.status}`;
    throw new Error(errorMsg);
  }

  return data as T;
}

export async function checkBackendHealth() {
  const res = await fetch(`${API_BASE}/health`);
  return handleResponse<{ status: string; engine: string }>(res, 'Health check');
}

export async function fetchDatasets(): Promise<{ datasets: DatasetMeta[] }> {
  const res = await fetch(`${API_BASE}/datasets`);
  return handleResponse<{ datasets: DatasetMeta[] }>(res, 'Fetch datasets');
}

export async function previewDataset(data: { file?: File; csv_text?: string; json_data?: any[] }): Promise<DatasetPreviewResult> {
  let res: Response;
  if (data.file) {
    const formData = new FormData();
    formData.append('file', data.file);
    res = await fetch(`${API_BASE}/datasets/preview`, {
      method: 'POST',
      body: formData,
    });
  } else {
    res = await fetch(`${API_BASE}/datasets/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ csv_text: data.csv_text, json_data: data.json_data }),
    });
  }
  return handleResponse<DatasetPreviewResult>(res, 'Preview dataset');
}

export async function uploadDataset(params: {
  file?: File;
  csv_text?: string;
  json_data?: any[];
  name: string;
  domain: string;
  description: string;
  target_col: string;
  target_labels?: string[];
}): Promise<{ success: boolean; message: string; dataset: DatasetMeta }> {
  let res: Response;
  if (params.file) {
    const formData = new FormData();
    formData.append('file', params.file);
    formData.append('name', params.name);
    formData.append('domain', params.domain);
    formData.append('description', params.description);
    formData.append('target_col', params.target_col);
    if (params.target_labels) {
      formData.append('target_labels', JSON.stringify(params.target_labels));
    }
    res = await fetch(`${API_BASE}/datasets/upload`, {
      method: 'POST',
      body: formData,
    });
  } else {
    res = await fetch(`${API_BASE}/datasets/upload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });
  }
  return handleResponse<{ success: boolean; message: string; dataset: DatasetMeta }>(res, 'Upload dataset');
}

export async function fetchSupportedModels(): Promise<{ models: ModelMeta[] }> {
  const res = await fetch(`${API_BASE}/models/supported`);
  return handleResponse<{ models: ModelMeta[] }>(res, 'Fetch supported models');
}

export async function fetchModelInfo(datasetId: string, modelType: string): Promise<ModelInfo> {
  const res = await fetch(`${API_BASE}/models/info?dataset_id=${encodeURIComponent(datasetId)}&model_type=${encodeURIComponent(modelType)}`);
  return handleResponse<ModelInfo>(res, 'Fetch model info');
}

export async function fetchSampleInstances(datasetId: string, modelType: string, limit = 15) {
  const res = await fetch(`${API_BASE}/instances?dataset_id=${encodeURIComponent(datasetId)}&model_type=${encodeURIComponent(modelType)}&limit=${limit}`);
  return handleResponse<{ instances: any[]; total: number }>(res, 'Fetch sample instances');
}

export async function explainInstance(params: {
  dataset_id: string;
  model_type: string;
  instance_vector?: number[];
  explainer_type?: 'SHAP' | 'LIME' | 'both';
  config?: Record<string, any>;
}) {
  const res = await fetch(`${API_BASE}/explain`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  return handleResponse<any>(res, 'Compute explanation');
}

export async function fetchRepositoryRecords(params?: {
  dataset_id?: string;
  model_type?: string;
  explainer_type?: string;
  limit?: number;
}): Promise<{ records: ExplanationRecord[]; stats: any }> {
  const query = new URLSearchParams();
  if (params?.dataset_id) query.append('dataset_id', params.dataset_id);
  if (params?.model_type) query.append('model_type', params.model_type);
  if (params?.explainer_type) query.append('explainer_type', params.explainer_type);
  if (params?.limit) query.append('limit', String(params.limit));

  const res = await fetch(`${API_BASE}/repository/explanations?${query.toString()}`);
  return handleResponse<{ records: ExplanationRecord[]; stats: any }>(res, 'Fetch repository records');
}

export async function runFullAudit(params: {
  dataset_id: string;
  model_type: string;
  lead_auditor?: string;
}): Promise<{
  report: GovernanceReport;
  dimension_results: {
    stability: StabilityResult;
    fidelity: FidelityResult;
    consistency: ConsistencyResult;
    manipulation: ManipulationResult;
    drift: DriftResult;
    coverage: CoverageResult;
  };
  risk_summary: RiskSummary;
}> {
  const res = await fetch(`${API_BASE}/audit/full`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  return handleResponse<any>(res, 'Execute full audit');
}

export async function runStabilityAudit(dataset_id: string, model_type: string, epsilon = 0.02, n_samples = 15): Promise<StabilityResult> {
  const res = await fetch(`${API_BASE}/audit/stability`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dataset_id, model_type, epsilon, n_samples }),
  });
  return handleResponse<StabilityResult>(res, 'Run stability audit');
}

export async function runFidelityAudit(dataset_id: string, model_type: string, n_samples = 15): Promise<FidelityResult> {
  const res = await fetch(`${API_BASE}/audit/fidelity`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dataset_id, model_type, n_samples }),
  });
  return handleResponse<FidelityResult>(res, 'Run fidelity audit');
}

export async function runConsistencyAudit(dataset_id: string, model_type: string, top_k = 3, n_samples = 15): Promise<ConsistencyResult> {
  const res = await fetch(`${API_BASE}/audit/consistency`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dataset_id, model_type, top_k, n_samples }),
  });
  return handleResponse<ConsistencyResult>(res, 'Run consistency audit');
}

export async function runDriftAudit(dataset_id: string, model_type: string, scenario = 'temporal_drift', n_samples = 20): Promise<DriftResult> {
  const res = await fetch(`${API_BASE}/audit/drift`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dataset_id, model_type, scenario, n_samples }),
  });
  return handleResponse<DriftResult>(res, 'Run drift audit');
}

export async function runManipulationAudit(dataset_id: string, model_type: string, n_samples = 8): Promise<ManipulationResult> {
  const res = await fetch(`${API_BASE}/audit/manipulation`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dataset_id, model_type, n_samples }),
  });
  return handleResponse<ManipulationResult>(res, 'Run manipulation audit');
}

export async function runCoverageAudit(dataset_id: string, model_type: string, n_samples = 20): Promise<CoverageResult> {
  const res = await fetch(`${API_BASE}/audit/coverage`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dataset_id, model_type, n_samples }),
  });
  return handleResponse<CoverageResult>(res, 'Run coverage audit');
}

export async function fetchAuditReportsHistory(): Promise<{ history: GovernanceReport[] }> {
  const res = await fetch(`${API_BASE}/reports/history`);
  return handleResponse<{ history: GovernanceReport[] }>(res, 'Fetch audit reports history');
}

export async function fetchAuditReportDetail(auditId: string): Promise<{ report: GovernanceReport }> {
  const res = await fetch(`${API_BASE}/reports/${encodeURIComponent(auditId)}`);
  return handleResponse<{ report: GovernanceReport }>(res, 'Fetch audit report detail');
}


import axios, { AxiosError } from 'axios';
import type {
  DatasetInfo,
  EvalMetrics,
  ExperimentMetadata,
  GeneratedCode,
  HyperparameterRecommendation,
  JobResponse,
  ModelCard,
  ModelInfo,
  QuantizationResult,
  TrainingConfig,
  TrainingProgress,
} from '@/types';

/**
 * Single source of truth for the backend origin.
 * NEXT_PUBLIC_API_URL is injected by next.config.js (defaults to the local
 * development backend); nothing else in the UI should hardcode a host.
 */
export const API_URL = (process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000').replace(/\/$/, '');
export const WS_URL = (process.env.NEXT_PUBLIC_WS_URL || 'ws://localhost:8000').replace(/\/$/, '');

export const api = axios.create({
  baseURL: API_URL,
  timeout: 120_000,
});

/** Build an absolute backend URL for links/downloads. */
export function apiUrl(path: string): string {
  if (!path.startsWith('/')) return `${API_URL}/${path}`;
  return `${API_URL}${path}`;
}

/** Build the authenticated WebSocket URL for a training job. */
export function wsUrl(jobId: string, token?: string | null): string {
  const suffix = token ? `?token=${encodeURIComponent(token)}` : '';
  return `${WS_URL}/ws/training/${encodeURIComponent(jobId)}${suffix}`;
}

/** Extract a readable message from an Axios/fetch error shape. */
export function getErrorMessage(error: unknown, fallback = 'Request failed'): string {
  const axiosError = error as AxiosError<unknown>;
  const data = axiosError?.response?.data;
  if (typeof data === 'string' && data.trim()) return data;
  if (data && typeof data === 'object') {
    const payload = data as { error?: unknown; detail?: unknown; message?: unknown };
    const message = payload.detail ?? payload.error ?? payload.message;
    if (typeof message === 'string' && message.trim()) return message;
  }
  if (error instanceof Error && error.message) return error.message;
  return fallback;
}

export const apiClient = {
  async analyzeModel(modelId: string): Promise<ModelInfo> {
    const response = await api.post<ModelInfo>('/api/analyze-model', { model_id: modelId });
    return response.data;
  },

  async getPopularModels(): Promise<Array<Record<string, unknown>>> {
    const response = await api.get('/api/models/popular');
    return response.data;
  },

  async uploadDataset(file: File, format?: string): Promise<DatasetInfo> {
    const formData = new FormData();
    formData.append('file', file);
    const resolvedFormat =
      format || (file.name.toLowerCase().endsWith('.csv') ? 'csv' : file.name.toLowerCase().endsWith('.jsonl') ? 'jsonl' : 'json');
    formData.append('format', resolvedFormat);
    const response = await api.post<DatasetInfo>('/api/upload-dataset', formData);
    return response.data;
  },

  async validateDataset(datasetId: string, format?: string): Promise<DatasetInfo> {
    const response = await api.post<DatasetInfo>('/api/validate-dataset', {
      dataset_id: datasetId,
      format: format ?? null,
    });
    return response.data;
  },

  async recommendHyperparameters(
    modelId: string,
    datasetId: string,
    computeTier: string,
    taskType: string
  ): Promise<HyperparameterRecommendation> {
    const response = await api.post<HyperparameterRecommendation>('/api/recommend-hyperparameters', {
      model_id: modelId,
      dataset_id: datasetId,
      compute_tier: computeTier,
      task_type: taskType,
    });
    return response.data;
  },

  async startTraining(config: TrainingConfig, jobName?: string): Promise<JobResponse> {
    const response = await api.post<JobResponse>('/api/start-training', {
      config,
      job_name: jobName || `Training-${Date.now()}`,
    });
    return response.data;
  },

  async getTrainingProgress(jobId: string): Promise<TrainingProgress> {
    const response = await api.get<TrainingProgress>(`/api/training-progress/${encodeURIComponent(jobId)}`);
    return response.data;
  },

  async cancelTraining(jobId: string): Promise<{ message: string }> {
    const response = await api.post(`/api/cancel-training/${encodeURIComponent(jobId)}`);
    return response.data;
  },

  async listTrainingJobs(): Promise<{ jobs: TrainingProgress[] }> {
    const response = await api.get('/api/training-jobs');
    return response.data;
  },

  async deleteTrainingJob(jobId: string): Promise<Record<string, unknown>> {
    const response = await api.delete(`/api/training-jobs/${encodeURIComponent(jobId)}`);
    return response.data;
  },

  async generateCode(payload: {
    code_type: string;
    model_info?: Record<string, unknown>;
    config: Record<string, unknown>;
  }): Promise<GeneratedCode> {
    const response = await api.post<GeneratedCode>('/api/generate-code', payload);
    return response.data;
  },

  async getExperimentEval(jobId: string): Promise<{
    job_id: string;
    metrics: EvalMetrics | null;
    model_card: ModelCard | null;
  }> {
    const response = await api.get(`/api/experiment/${encodeURIComponent(jobId)}/eval`);
    return response.data;
  },

  async getExperimentMetadata(jobId: string): Promise<ExperimentMetadata> {
    const response = await api.get<ExperimentMetadata>(`/api/experiment/${encodeURIComponent(jobId)}/metadata`);
    return response.data;
  },

  async evaluateExperiment(jobId: string): Promise<{
    status: string;
    metrics: EvalMetrics;
    model_card: ModelCard;
  }> {
    const response = await api.post(`/api/experiment/${encodeURIComponent(jobId)}/evaluate`);
    return response.data;
  },

  async quantizeModel(payload: {
    model_path: string;
    method: string;
    bits: number;
  }): Promise<QuantizationResult> {
    const response = await api.post<QuantizationResult>('/api/quantize', payload);
    return response.data;
  },

  async compareQuantization(jobId: string): Promise<Record<string, unknown>> {
    const response = await api.get(`/api/quantization-comparison/${encodeURIComponent(jobId)}`);
    return response.data;
  },

  /** Fetch the model package as a blob (used for authenticated/typed downloads). */
  async downloadModel(jobId: string): Promise<Blob> {
    const response = await api.get(`/api/download-model/${encodeURIComponent(jobId)}`, {
      responseType: 'blob',
    });
    return response.data;
  },
};

export default apiClient;

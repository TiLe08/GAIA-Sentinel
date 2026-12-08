import type {
  AnomalyClass,
  BenchmarkRunRecord,
  CandidateDetail,
  CandidateSummary,
  DatabaseDiskStats,
  GeminiDossier,
  MlModelMetrics,
  MlModelRecord,
  MlPoolSummary,
  MlSeedProgress,
  MlTrainProgress,
  MlTrainingSampleRecord,
  NoveltyStatus,
  ScanConfig,
  ScanJobRecord,
  TriageStatus,
} from '../shared/types.ts';

export interface DashboardStats {
  totalCachedStars: number;
  totalCandidates: number;
  novelAnomalies: number;
  knownPlanetsMatched: number;
  compactBinaryCandidates: number;
  multipleSystemsFound: number;
  maxMultiplicityOrder: number;
  watchlistCount: number;
  activeJobs: number;
  databasePath: string;
  storage?: DatabaseDiskStats;
  storageLimits?: {
    maxDbBytes: number;
    freeDiskBytes: number | null;
    minFreeDiskBytes: number;
    blockedReason: string | null;
  };
  archiveTransport?: {
    activePhotometrySource: 'esa_cdn77_bulk' | 'esa_datalink';
    dataLinkBypassed: boolean;
    dataLinkBypassRemainingSec: number;
    lastDataLinkError: string | null;
    mirrors: {
      esaTapHits: number;
      ariDr4TapHits: number;
      irsaDr3TapHits: number;
      dataLinkHits: number;
      cdnBulkHits: number;
    };
  };
}

export interface JobCheckpointRow {
  id: number;
  jobId: string;
  batchIndex: number;
  lastSourceId: string;
  starsInBatch: number;
  anomaliesInBatch: number;
  errorMessage: string | null;
  createdAt: string;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  });
  const data = (await resp.json().catch(() => ({}))) as Record<string, unknown>;
  if (!resp.ok) {
    throw new Error(typeof data.error === 'string' ? data.error : `Request failed (${resp.status})`);
  }
  return data as T;
}

export const api = {
  getStats: () => requestJson<DashboardStats>('/api/stats'),

  listScans: () => requestJson<{ jobs: ScanJobRecord[] }>('/api/scans'),

  createScan: (config: Partial<ScanConfig>) =>
    requestJson<{ job: ScanJobRecord }>('/api/scans', {
      method: 'POST',
      body: JSON.stringify(config),
    }),

  getScan: (id: string) =>
    requestJson<{ job: ScanJobRecord; checkpoints: JobCheckpointRow[]; isActive: boolean }>(
      `/api/scans/${encodeURIComponent(id)}`
    ),

  startScan: (id: string) =>
    requestJson<{ job: ScanJobRecord }>(`/api/scans/${encodeURIComponent(id)}/start`, {
      method: 'POST',
    }),

  pauseScan: (id: string) =>
    requestJson<{ job: ScanJobRecord }>(`/api/scans/${encodeURIComponent(id)}/pause`, {
      method: 'POST',
    }),

  resetScan: (id: string) =>
    requestJson<{ job: ScanJobRecord }>(`/api/scans/${encodeURIComponent(id)}/reset`, {
      method: 'POST',
    }),

  listCandidates: (params: Record<string, string | number | boolean | undefined>) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== '' && v !== 'all' && v !== false) {
        qs.set(k, String(v));
      }
    }
    return requestJson<{ candidates: CandidateSummary[] }>(`/api/candidates?${qs.toString()}`);
  },

  getCandidate: (id: number) => requestJson<{ candidate: CandidateDetail }>(`/api/candidates/${id}`),

  updateCandidate: (id: number, body: { triageStatus?: TriageStatus; userNotes?: string }) =>
    requestJson<{ candidate: CandidateSummary }>(`/api/candidates/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),

  reanalyzeCandidate: (
    id: number,
    body: {
      detrendSigma: number;
      detrendWindow: number;
      blsMinPeriodDays: number;
      blsMaxPeriodDays: number;
    }
  ) =>
    requestJson<{ candidate: CandidateDetail }>(`/api/candidates/${id}/reanalyze`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  requestAiReview: (id: number) =>
    requestJson<{ dossier: GeminiDossier }>(`/api/candidates/${id}/ai-review`, {
      method: 'POST',
    }),

  pruneStorage: (removeQuietCandidates = true) =>
    requestJson<{
      bytesBefore: number;
      bytesAfter: number;
      bytesReclaimed: number;
      quietCandidatesRemoved: number;
      orphanedStarsRemoved: number;
      orphanedNasaRemoved: number;
      oldModelsRemoved: number;
      oldCheckpointsRemoved: number;
      storage: DatabaseDiskStats;
    }>('/api/storage/prune', {
      method: 'POST',
      body: JSON.stringify({ removeQuietCandidates }),
    }),

  getMlStatus: () =>
    requestJson<{
      featureNames: string[];
      poolSummary: MlPoolSummary;
      samples: MlTrainingSampleRecord[];
      activeModel: MlModelRecord | null;
      models: MlModelRecord[];
      seedProgress: MlSeedProgress;
      trainProgress: MlTrainProgress;
    }>('/api/ml/status'),

  getMlDataset: () =>
    requestJson<{
      featureNames: string[];
      samples: MlTrainingSampleRecord[];
      activeModelName: string | null;
      activeWeights: {
        version: number;
        inputDim: number;
        h1Dim: number;
        h2Dim: number;
        generation?: number;
        members: unknown[];
      } | null;
    }>('/api/ml/dataset'),

  getMlSeedStatus: () =>
    requestJson<{
      progress: MlSeedProgress;
      poolSummary: MlPoolSummary;
    }>('/api/ml/seed-status'),

  seedMlDataset: (options?: {
    mode?: 'standard' | 'expanded' | 'deep' | 'custom';
    targetCount?: number;
    replaceSeeded?: boolean;
  }) =>
    requestJson<{ started: boolean; progress: MlSeedProgress }>('/api/ml/seed-dataset', {
      method: 'POST',
      body: JSON.stringify(options ?? { mode: 'expanded' }),
    }),

  stopMlSeedHarvest: () =>
    requestJson<{ progress: MlSeedProgress }>('/api/ml/seed-stop', {
      method: 'POST',
    }),

  addMlSample: (candidateId: number, label: 'planet_or_exotic' | 'false_positive_or_quiet') =>
    requestJson<{ poolSummary: MlPoolSummary; samples: MlTrainingSampleRecord[] }>('/api/ml/samples', {
      method: 'POST',
      body: JSON.stringify({ candidateId, label }),
    }),

  getMlTrainStatus: () => requestJson<{ progress: MlTrainProgress }>('/api/ml/train-status'),

  trainMlModel: (body: {
    name?: string;
    epochs: number;
    trainingRounds?: number;
    learningRate: number;
    ensembleSize?: number;
    dropoutRate?: number;
    maxTrainingSamples?: number | null;
    continueFromActiveModel?: boolean;
  }) =>
    requestJson<{ started: boolean; progress: MlTrainProgress }>('/api/ml/train', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  stopMlTraining: () =>
    requestJson<{ progress: MlTrainProgress }>('/api/ml/train-stop', {
      method: 'POST',
    }),

  importGpuTrainedModel: (body: {
    name: string;
    architecture: string;
    sampleCount: number;
    epochs: number;
    learningRate: number;
    weights: Record<string, unknown>;
    metrics: MlModelMetrics;
  }) =>
    requestJson<{ model: MlModelRecord; rescoredCount: number; models: MlModelRecord[] }>(
      '/api/ml/import-trained-model',
      {
        method: 'POST',
        body: JSON.stringify(body),
      }
    ),

  rescoreCandidates: () =>
    requestJson<{ rescoredCount: number }>('/api/ml/rescore', { method: 'POST' }),

  listBenchmarks: () => requestJson<{ runs: BenchmarkRunRecord[] }>('/api/benchmark/runs'),

  runBenchmark: () => requestJson<{ run: BenchmarkRunRecord }>('/api/benchmark/run', { method: 'POST' }),

  getCalibrationReport: (includeSelfTest = true) =>
    requestJson<Record<string, unknown>>(
      `/api/calibration/report?includeSelfTest=${includeSelfTest ? 'true' : 'false'}`
    ),
};

export function formatClassLabel(c: AnomalyClass): string {
  switch (c) {
    case 'transit_planet':
      return 'Transit Planet';
    case 'rv_astrometric_planet':
      return 'RV / Astrometric Planet';
    case 'multiple_system':
      return 'Multiple System';
    case 'dust_dipper':
      return 'Dust / Aperiodic Dipper';
    case 'spectral_anomaly':
      return 'Spectral Anomaly';
    case 'compact_binary':
      return 'Compact Binary (BH/NS)';
    case 'eclipsing_binary':
      return 'Eclipsing Binary';
    default:
      return 'Quiet Star';
  }
}

export function classToneText(c: AnomalyClass): string {
  switch (c) {
    case 'transit_planet':
    case 'rv_astrometric_planet':
      return 'text-emerald-400';
    case 'multiple_system':
    case 'compact_binary':
    case 'dust_dipper':
    case 'spectral_anomaly':
      return 'text-amber-400';
    case 'eclipsing_binary':
      return 'text-rose-400';
    default:
      return 'text-slate-400';
  }
}

export function formatNoveltyLabel(n: NoveltyStatus): string {
  switch (n) {
    case 'known_planet':
      return 'NASA Confirmed';
    case 'known_binary':
      return 'Vetted Binary';
    default:
      return 'Novel Uncataloged';
  }
}

export function fmt(val: number | null | undefined, digits = 2, suffix = ''): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return `${val.toFixed(digits)}${suffix}`;
}

import type {
  AnomalyClass,
  BenchmarkRunRecord,
  CandidateDetail,
  CandidateSummary,
  DatabaseDiskStats,
  GaiaRelease,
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
  StolasEngine,
  StolasMessage,
  StolasThreadDetail,
  StolasThreadSummary,
  LocalOllamaStatus,
  ObservatoryCrossCheckResult,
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
  geminiConfigured?: boolean;
  storage?: DatabaseDiskStats;
  archiveTransport?: {
    activePhotometrySource: 'esa_cdn77_bulk' | 'esa_datalink';
    dataLinkBypassed: boolean;
    dataLinkBypassRemainingSec: number;
    lastDataLinkError: string | null;
    esaTapBypassed?: boolean;
    esaTapBypassRemainingSec?: number;
    lastEsaTapError?: string | null;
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

  getScanCursor: (release: GaiaRelease, cohort: string) =>
    requestJson<{ lastSourceId: string; totalJobs: number; scannedStars: number }>(
      `/api/scans/cursor?release=${encodeURIComponent(release)}&cohort=${encodeURIComponent(cohort)}`
    ),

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

  deleteScan: (id: string) =>
    requestJson<{ deleted: boolean; id: string }>(`/api/scans/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),

  deleteInactiveScans: () =>
    requestJson<{ deletedCount: number }>('/api/scans/inactive', {
      method: 'DELETE',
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

  deleteCandidate: (id: number) =>
    requestJson<{ deleted: boolean; id: number }>(`/api/candidates/${id}`, {
      method: 'DELETE',
    }),

  deleteCandidatesBulk: (ids: number[]) =>
    requestJson<{ deletedCount: number }>('/api/candidates/bulk-delete', {
      method: 'POST',
      body: JSON.stringify({ ids }),
    }),

  deleteDismissedCandidates: () =>
    requestJson<{ deletedCount: number }>('/api/candidates/dismissed', {
      method: 'DELETE',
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

  refreshCandidateCatalogs: (id: number) =>
    requestJson<{ candidate: CandidateDetail }>(`/api/candidates/${id}/refresh-catalogs`, {
      method: 'POST',
    }),

  crossCheckObservatories: (id: number) =>
    requestJson<{ crossCheck: ObservatoryCrossCheckResult }>(`/api/candidates/${id}/observatory-crosscheck`, {
      method: 'POST',
    }),

  enrichCandidate: (id: number) =>
    requestJson<{
      candidate: CandidateDetail;
      crossCheck: ObservatoryCrossCheckResult;
      sourcesQueried: string[];
      addedItems: string[];
    }>(`/api/candidates/${id}/enrich`, {
      method: 'POST',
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
    release?: GaiaRelease;
  }) =>
    requestJson<{ started: boolean; progress: MlSeedProgress }>('/api/ml/seed-dataset', {
      method: 'POST',
      body: JSON.stringify(options ?? { mode: 'expanded', release: 'gaiadr4' }),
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

  // STOLAS Conversational Advisor API
  getStolasLocalStatus: (baseUrl?: string) =>
    requestJson<LocalOllamaStatus>(
      `/api/stolas/local-status${baseUrl ? `?baseUrl=${encodeURIComponent(baseUrl)}` : ''}`
    ),

  listStolasThreads: () => requestJson<{ threads: StolasThreadSummary[] }>('/api/stolas/threads'),

  createOrOpenStolasThread: (body: {
    candidateId?: number | null;
    title?: string;
    reuseExisting?: boolean;
    engine?: StolasEngine;
  }) =>
    requestJson<{ thread: StolasThreadDetail; candidate: CandidateDetail | null }>('/api/stolas/threads', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getStolasThread: (threadId: string) =>
    requestJson<{ thread: StolasThreadDetail; candidate: CandidateDetail | null }>(
      `/api/stolas/threads/${encodeURIComponent(threadId)}`
    ),

  sendStolasMessage: (
    threadId: string,
    body: { content: string; engine?: StolasEngine; localModel?: string; localBaseUrl?: string }
  ) =>
    requestJson<{
      userMessage: StolasMessage;
      assistantMessage: StolasMessage;
      thread: StolasThreadDetail;
    }>(`/api/stolas/threads/${encodeURIComponent(threadId)}/messages`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  deleteStolasThread: (threadId: string) =>
    requestJson<{ deleted: boolean }>(`/api/stolas/threads/${encodeURIComponent(threadId)}`, {
      method: 'DELETE',
    }),

  pullLocalOllamaModel: async (
    model: string,
    onProgress: (ev: { status: string; completed?: number; total?: number }) => void,
    baseUrl?: string
  ): Promise<void> => {
    const res = await fetch('/api/stolas/local-pull', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model, baseUrl }),
    });
    if (!res.ok || !res.body) {
      let msg = `Pull failed (${res.status})`;
      try {
        const j = (await res.json()) as { error?: string };
        if (j.error) msg = j.error;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          const obj = JSON.parse(trimmed) as { status?: string; completed?: number; total?: number; error?: string };
          if (obj.error) throw new Error(obj.error);
          if (obj.status) {
            onProgress({ status: obj.status, completed: obj.completed, total: obj.total });
          }
        } catch (err) {
          if (err instanceof Error && !err.message.includes('JSON')) throw err;
        }
      }
    }
  },
};

export function formatClassLabel(c: AnomalyClass): string {
  switch (c) {
    case 'transit_planet':
      return 'Transit Planet';
    case 'rv_astrometric_planet':
      return 'RV / Astrometric Planet';
    case 'brown_dwarf':
      return 'Brown Dwarf';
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
    case 'brown_dwarf':
      return 'text-orange-400';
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
      return 'Known Planet';
    case 'known_compact':
      return 'Known BH / Compact';
    case 'known_candidate':
      return 'Known / Gaia-Flagged Candidate';
    case 'known_binary':
      return 'Vetted Binary';
    default:
      return 'Novel Uncataloged';
  }
}

export function formatDetectionMethodLabel(method: string | null | undefined): string {
  if (!method || method === 'none') return 'Multi-Modal Telemetry';
  const [base, sub] = method.split(':');
  const subTag = sub ? ` (${sub})` : '';
  switch (base) {
    case 'transit_bls':
      return 'Transit Photometry (BLS)';
    case 'transit_bls_multipass':
      return 'Multi-Pass Transit (BLS)';
    case 'gaia_transit_catalog':
      return 'Gaia Transit Catalog';
    case 'rv_nss_orbit':
      return `Radial Velocity · Gaia NSS${subTag || ' (SB1)'}`;
    case 'astrometric_nss':
      return `Astrometry · Gaia NSS${subTag || ' (Orbital)'}`;
    case 'multi_mechanism':
      return 'Transit + RV / Astrometry Fusion';
    case 'ttv_perturber':
      return 'TTV Transit Timing (O−C)';
    case 'rv_excess_outer':
      return 'Radial Velocity Scatter Excess';
    case 'astrometric_ruwe_outer':
      return 'Astrometric RUWE Wobble';
    case 'aperiodic_dip':
    case 'dust_clump':
      return 'Aperiodic Dimming (Photometry)';
    case 'spectral':
      return 'XP / RVS Spectroscopy';
    case 'comoving_astrometry':
      return 'Co-Moving Gaia Astrometry';
    case 'catalog_external':
      return 'External Archive';
    default:
      return method.replace(/_/g, ' ');
  }
}

export function detectionMethodToneText(method: string | null | undefined): string {
  if (!method) return 'text-slate-400';
  const base = method.split(':')[0];
  switch (base) {
    case 'transit_bls':
    case 'transit_bls_multipass':
    case 'gaia_transit_catalog':
      return 'text-cyan-300';
    case 'multi_mechanism':
      return 'text-emerald-300';
    case 'rv_nss_orbit':
    case 'rv_excess_outer':
      return 'text-amber-300';
    case 'astrometric_nss':
    case 'astrometric_ruwe_outer':
    case 'comoving_astrometry':
      return 'text-sky-300';
    case 'ttv_perturber':
      return 'text-orange-300';
    case 'aperiodic_dip':
    case 'dust_clump':
    case 'spectral':
      return 'text-amber-400';
    default:
      return 'text-slate-400';
  }
}

export function fmt(val: number | null | undefined, digits = 2, suffix = ''): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return `${val.toFixed(digits)}${suffix}`;
}

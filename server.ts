import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import {
  createScanJob,
  getActiveMlModel,
  getCandidateDetail,
  getDashboardStats,
  getMlPoolSummary,
  getScanJob,
  listBenchmarkRuns,
  listCandidates,
  listJobCheckpoints,
  listMlModels,
  listMlTrainingSamples,
  listMlTrainingSamplesPreview,
  listScanJobs,
  pruneAndCompactDatabase,
  saveCandidateGeminiDossier,
  saveTrainedMlModel,
  updateCandidateTriage,
  upsertCandidate,
  upsertMlTrainingSample,
} from './src/server/db.ts';
import { ML_FEATURE_NAMES, runMultiModalDsp } from './src/server/dspEngine.ts';
import { getArchiveTransportStatus, validateRelease } from './src/server/gaiaClient.ts';
import { generateAstrophysicalReview } from './src/server/geminiTriage.ts';
import {
  getMlTrainProgress,
  predictWithActiveModel,
  rescoreAllCandidatesWithActiveModel,
  startNeuralTrainingJob,
  stopMlTrainingJob,
} from './src/server/mlEngine.ts';
import { scanOrchestrator } from './src/server/scanManager.ts';
import { buildCalibrationReport } from './src/server/calibrationReport.ts';
import { runGaiaSelfTest } from './src/server/selfTest.ts';
import type { MlModelMetrics, ScanConfig, ScanStreamEvent, TriageStatus } from './src/shared/types.ts';

function sanitizeScanConfig(body: Record<string, unknown>): ScanConfig {
  const cohortRaw = String(body.cohort ?? 'multi_sweep');
  const allowedCohorts = [
    'multi_sweep',
    'planetary_transit',
    'nss_orbits',
    'sky_cone',
    'spectral_survey',
    'custom_ids',
    'benchmark',
  ] as const;
  const cohort = (allowedCohorts as readonly string[]).includes(cohortRaw)
    ? (cohortRaw as ScanConfig['cohort'])
    : 'multi_sweep';

  const customIdsRaw = Array.isArray(body.customSourceIds)
    ? body.customSourceIds.map((v) => String(v).trim()).filter(Boolean)
    : typeof body.customSourceIds === 'string'
      ? body.customSourceIds
          .split(/[\s,;]+/)
          .map((s) => s.trim())
          .filter(Boolean)
      : [];

  const channelsObj = (body.channels ?? {}) as Record<string, unknown>;

  return {
    name: String(body.name ?? `Gaia ${cohort.replace(/_/g, ' ')} scan`).slice(0, 80),
    release: validateRelease(String(body.release ?? 'gaiadr4')),
    cohort,
    batchSize: Math.min(Math.max(Number(body.batchSize ?? 6), 1), 25),
    maxStars: Math.min(Math.max(Number(body.maxStars ?? 24), 1), 50000),
    raDeg: Number.isFinite(Number(body.raDeg)) ? Math.min(Math.max(Number(body.raDeg), 0), 360) : 290.667,
    decDeg: Number.isFinite(Number(body.decDeg)) ? Math.min(Math.max(Number(body.decDeg), -90), 90) : 44.5,
    radiusDeg: Number.isFinite(Number(body.radiusDeg))
      ? Math.min(Math.max(Number(body.radiusDeg), 0.05), 5)
      : 0.75,
    minMag: Number.isFinite(Number(body.minMag)) ? Math.min(Math.max(Number(body.minMag), 2), 20) : 7,
    maxMag: Number.isFinite(Number(body.maxMag)) ? Math.min(Math.max(Number(body.maxMag), 3), 21) : 15,
    customSourceIds: customIdsRaw.slice(0, 100),
    detrendSigma: Number.isFinite(Number(body.detrendSigma))
      ? Math.min(Math.max(Number(body.detrendSigma), 1.5), 8)
      : 3.5,
    detrendWindow: Number.isFinite(Number(body.detrendWindow))
      ? Math.min(Math.max(Number(body.detrendWindow), 5), 120)
      : 35,
    blsMinPeriodDays: Number.isFinite(Number(body.blsMinPeriodDays))
      ? Math.min(Math.max(Number(body.blsMinPeriodDays), 0.25), 20)
      : 0.4,
    blsMaxPeriodDays: Number.isFinite(Number(body.blsMaxPeriodDays))
      ? Math.min(Math.max(Number(body.blsMaxPeriodDays), 1), 60)
      : 20,
    channels: {
      photometry: channelsObj.photometry !== false,
      rvAndOrbits: channelsObj.rvAndOrbits !== false,
      spectra: channelsObj.spectra !== false,
      compactBinaries: channelsObj.compactBinaries !== false,
      multipleSystems: channelsObj.multipleSystems !== false,
    },
    autoGeminiTopScore: Boolean(body.autoGeminiTopScore),
    storeOnlyInteresting: body.storeOnlyInteresting !== false,
  };
}

function escapeCsvCell(val: unknown): string {
  const s = val === null || val === undefined ? '' : String(val);
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT ?? 3000);

  app.use(express.json({ limit: '16mb' }));

  // --- Overview Telemetry ---
  // Step-by-step check of the Gaia connection, downloads and detector (open in a browser)
  app.get('/api/self-test', async (_req, res) => {
    try {
      const report = await runGaiaSelfTest();
      res.type('application/json').send(JSON.stringify(report, null, 2));
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/api/calibration/report', async (req, res) => {
    try {
      const includeSelfTest = req.query.includeSelfTest !== 'false' && req.query.includeSelfTest !== '0';
      const download = req.query.download === 'true' || req.query.download === '1';
      const report = await buildCalibrationReport({ includeSelfTest });
      const json = JSON.stringify(report, null, 2);
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      if (download) {
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 16);
        res.setHeader(
          'Content-Disposition',
          `attachment; filename="gaia-sentinel-calibration-report-${stamp}.json"`
        );
      }
      res.send(json);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/api/stats', (_req, res) => {
    res.json({
      ...getDashboardStats(),
      archiveTransport: getArchiveTransportStatus(),
    });
  });

  app.post('/api/storage/prune', (req, res) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const removeQuietCandidates = body.removeQuietCandidates !== false;
      const result = pruneAndCompactDatabase({ removeQuietCandidates });
      res.json(result);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Database compaction failed' });
    }
  });

  // --- Scan Jobs & Resumable Checkpoints ---
  app.get('/api/scans', (_req, res) => {
    res.json({ jobs: listScanJobs() });
  });

  app.post('/api/scans', (req, res) => {
    try {
      const config = sanitizeScanConfig((req.body ?? {}) as Record<string, unknown>);
      const id = `scan-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      const job = createScanJob(id, config);
      res.status(201).json({ job });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid scan configuration' });
    }
  });

  app.get('/api/scans/:id', (req, res) => {
    const job = getScanJob(req.params.id);
    if (!job) {
      res.status(404).json({ error: 'Scan job not found' });
      return;
    }
    res.json({
      job,
      checkpoints: listJobCheckpoints(job.id),
      isActive: scanOrchestrator.isJobRunning(job.id),
    });
  });

  app.post('/api/scans/:id/start', (req, res) => {
    try {
      const job = scanOrchestrator.startJob(req.params.id);
      res.json({ job });
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Unable to start scan' });
    }
  });

  app.post('/api/scans/:id/pause', (req, res) => {
    try {
      const job = scanOrchestrator.pauseJob(req.params.id);
      res.json({ job });
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Unable to pause scan' });
    }
  });

  app.post('/api/scans/:id/reset', (req, res) => {
    try {
      const job = scanOrchestrator.resetJobCursor(req.params.id);
      res.json({ job });
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : 'Unable to reset scan cursor' });
    }
  });

  app.get('/api/scans/:id/stream', (req, res) => {
    const jobId = req.params.id;
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    const listener = (event: ScanStreamEvent) => {
      res.write(`data: ${JSON.stringify(event)}\n\n`);
    };

    const channel = jobId === 'all' ? 'all' : `job:${jobId}`;
    scanOrchestrator.on(channel, listener);

    const keepAlive = setInterval(() => {
      res.write(': ping\n\n');
    }, 15000);

    req.on('close', () => {
      clearInterval(keepAlive);
      scanOrchestrator.off(channel, listener);
    });
  });

  // --- Curated Discoveries & Candidate Inspector ---
  app.get('/api/candidates', (req, res) => {
    const minScoreParam = req.query.minScore ? Number(req.query.minScore) : undefined;
    const minConfParam = req.query.minConfidence ? Number(req.query.minConfidence) : undefined;
    const minMultParam = req.query.minMultiplicity ? Number(req.query.minMultiplicity) : undefined;
    const multiHitOnly = req.query.multiHitOnly === 'true' || req.query.multiHitOnly === '1';
    const candidates = listCandidates({
      primaryClass: req.query.primaryClass ? String(req.query.primaryClass) : undefined,
      release: req.query.release ? String(req.query.release) : undefined,
      noveltyStatus: req.query.noveltyStatus ? String(req.query.noveltyStatus) : undefined,
      triageStatus: req.query.triageStatus ? String(req.query.triageStatus) : undefined,
      minScore: minScoreParam,
      minConfidence: minConfParam,
      minMultiplicity: minMultParam,
      multiHitOnly,
      search: req.query.search ? String(req.query.search) : undefined,
      sortBy: req.query.sortBy ? String(req.query.sortBy) : 'confidence',
      limit: req.query.limit ? Number(req.query.limit) : 250,
    });
    res.json({ candidates });
  });

  app.get('/api/candidates/export', (req, res) => {
    const format = String(req.query.format ?? 'csv').toLowerCase();
    const candidates = listCandidates({
      primaryClass: req.query.primaryClass ? String(req.query.primaryClass) : undefined,
      release: req.query.release ? String(req.query.release) : undefined,
      noveltyStatus: req.query.noveltyStatus ? String(req.query.noveltyStatus) : undefined,
      triageStatus: req.query.triageStatus ? String(req.query.triageStatus) : undefined,
      minConfidence: req.query.minConfidence ? Number(req.query.minConfidence) : undefined,
      minMultiplicity: req.query.minMultiplicity ? Number(req.query.minMultiplicity) : undefined,
      multiHitOnly: req.query.multiHitOnly === 'true' || req.query.multiHitOnly === '1',
      limit: 1000,
    });

    if (format === 'json') {
      res.setHeader('Content-Type', 'application/json');
      res.setHeader('Content-Disposition', 'attachment; filename="gaia-sentinel-discoveries.json"');
      res.send(JSON.stringify(candidates, null, 2));
      return;
    }

    const headers = [
      'id',
      'sourceId',
      'release',
      'primaryClass',
      'detectedCategories',
      'multiplicityOrder',
      'multiplicityLabel',
      'noveltyStatus',
      'triageStatus',
      'confidencePercent',
      'confidenceTier',
      'confidenceBasis',
      'combinedScore',
      'dspScore',
      'mlScore',
      'blsSnr',
      'orbitalPeriodDays',
      'transitDepthPpm',
      'planetRadiusEarth',
      'companionMinMassSolar',
      'spectralType',
      'photGMeanMag',
      'teffK',
      'distanceLy',
      'distancePc',
      'ra',
      'dec',
      'nasaPlanetName',
      'summaryHypothesis',
    ];
    const lines = [
      headers.join(','),
      ...candidates.map((c) =>
        headers.map((h) => escapeCsvCell((c as unknown as Record<string, unknown>)[h])).join(',')
      ),
    ];

    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="gaia-sentinel-discoveries.csv"');
    res.send(lines.join('\n'));
  });

  app.get('/api/candidates/:id', (req, res) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: 'Invalid candidate ID' });
      return;
    }
    const detail = getCandidateDetail(id);
    if (!detail) {
      res.status(404).json({ error: 'Candidate not found' });
      return;
    }
    res.json({ candidate: detail });
  });

  app.patch('/api/candidates/:id', (req, res) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: 'Invalid candidate ID' });
      return;
    }
    const body = (req.body ?? {}) as Record<string, unknown>;
    let triageStatus: TriageStatus | undefined;
    if (body.triageStatus !== undefined) {
      const s = String(body.triageStatus);
      if (s === 'unreviewed' || s === 'watchlist' || s === 'dismissed') {
        triageStatus = s;
      }
    }
    const userNotes = typeof body.userNotes === 'string' ? body.userNotes.slice(0, 4000) : undefined;
    const updated = updateCandidateTriage(id, { triageStatus, userNotes });
    if (!updated) {
      res.status(404).json({ error: 'Candidate not found' });
      return;
    }
    res.json({ candidate: updated });
  });

  // Real-time interactive re-detrending & BLS parameter override on cached star telemetry
  app.post('/api/candidates/:id/reanalyze', (req, res) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: 'Invalid candidate ID' });
      return;
    }
    const detail = getCandidateDetail(id);
    if (!detail) {
      res.status(404).json({ error: 'Candidate not found' });
      return;
    }
    const body = (req.body ?? {}) as Record<string, unknown>;
    const dsp = runMultiModalDsp(detail.star, {
      detrendSigma: Math.min(Math.max(Number(body.detrendSigma ?? 3.5), 1.5), 8),
      detrendWindow: Math.min(Math.max(Number(body.detrendWindow ?? 35), 5), 120),
      blsMinPeriodDays: Math.min(Math.max(Number(body.blsMinPeriodDays ?? 0.4), 0.25), 20),
      blsMaxPeriodDays: Math.min(Math.max(Number(body.blsMaxPeriodDays ?? 20), 1), 60),
      channels: {
        photometry: true,
        rvAndOrbits: true,
        spectra: true,
        compactBinaries: true,
        multipleSystems: true,
      },
    });
    const mlScore = predictWithActiveModel(dsp.featureVector);
    upsertCandidate({
      star: detail.star,
      jobId: detail.jobId,
      dsp,
      nasaMatch: detail.nasaMatch,
      mlScore,
      noveltyStatus: detail.noveltyStatus,
    });
    const refreshed = getCandidateDetail(id);
    res.json({ candidate: refreshed });
  });

  app.post('/api/candidates/:id/ai-review', async (req, res) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: 'Invalid candidate ID' });
      return;
    }
    const detail = getCandidateDetail(id);
    if (!detail) {
      res.status(404).json({ error: 'Candidate not found' });
      return;
    }
    try {
      const dossier = await generateAstrophysicalReview(detail);
      saveCandidateGeminiDossier(id, dossier);
      res.json({ dossier });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Gemini astrophysical review failed';
      res.status(502).json({ error: msg });
    }
  });

  // --- Trainable Neural Classifier (MLP + WebGPU RTX Acceleration) ---
  app.get('/api/ml/status', (_req, res) => {
    const poolSummary = getMlPoolSummary();
    const samples = listMlTrainingSamplesPreview(150);
    const active = getActiveMlModel();
    res.json({
      featureNames: ML_FEATURE_NAMES,
      poolSummary,
      samples,
      activeModel: active?.record ?? null,
      models: listMlModels(),
      seedProgress: scanOrchestrator.getSeedProgress(),
      trainProgress: getMlTrainProgress(),
    });
  });

  app.get('/api/ml/dataset', (_req, res) => {
    const samples = listMlTrainingSamples();
    const active = getActiveMlModel();
    let activeWeights: Record<string, unknown> | null = null;
    if (active) {
      try {
        activeWeights = JSON.parse(active.weightsJson) as Record<string, unknown>;
      } catch {
        activeWeights = null;
      }
    }
    res.json({
      featureNames: ML_FEATURE_NAMES,
      samples,
      activeModelName: active?.record.name ?? null,
      activeWeights,
    });
  });

  app.get('/api/ml/seed-status', (_req, res) => {
    res.json({
      progress: scanOrchestrator.getSeedProgress(),
      poolSummary: getMlPoolSummary(),
    });
  });

  app.post('/api/ml/seed-dataset', (req, res) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const rawMode = String(body.mode ?? 'expanded');
      const mode =
        rawMode === 'standard' || rawMode === 'expanded' || rawMode === 'deep' || rawMode === 'custom'
          ? rawMode
          : 'expanded';
      const parsedTarget = Number(body.targetCount);
      const targetCount =
        Number.isFinite(parsedTarget) && parsedTarget > 0
          ? Math.min(Math.max(Math.round(parsedTarget), 24), 25000)
          : undefined;
      const replaceSeeded = Boolean(body.replaceSeeded);
      const release = validateRelease(String(body.release ?? 'gaiadr4'));

      const progress = scanOrchestrator.startSeedLiveMlTrainingDataset({
        mode,
        targetCount,
        replaceSeeded,
        release,
      });
      res.status(202).json({ started: true, progress });
    } catch (err) {
      res.status(409).json({
        error: err instanceof Error ? err.message : 'Unable to start Gaia training harvest',
      });
    }
  });

  app.post('/api/ml/seed-stop', (_req, res) => {
    const progress = scanOrchestrator.stopSeedHarvest();
    res.json({ progress });
  });

  app.post('/api/ml/samples', (req, res) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const candidateId = Number(body.candidateId);
    const label = String(body.label);
    if (
      !Number.isInteger(candidateId) ||
      (label !== 'planet_or_exotic' && label !== 'false_positive_or_quiet')
    ) {
      res.status(400).json({ error: 'Provide a valid candidateId and label.' });
      return;
    }
    const detail = getCandidateDetail(candidateId);
    if (!detail) {
      res.status(404).json({ error: 'Candidate not found.' });
      return;
    }
    upsertMlTrainingSample({
      sourceId: detail.sourceId,
      label,
      subCategory: detail.primaryClass,
      provenance: 'Analyst Manual Label',
      features: detail.dsp.featureVector,
    });
    res.json({
      poolSummary: getMlPoolSummary(),
      samples: listMlTrainingSamplesPreview(150),
    });
  });

  app.get('/api/ml/train-status', (_req, res) => {
    res.json({ progress: getMlTrainProgress() });
  });

  app.post('/api/ml/train', (req, res) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const rawCap = body.maxTrainingSamples;
      const parsedCap =
        rawCap === null || rawCap === undefined || rawCap === '' ? null : Number(rawCap);
      const maxTrainingSamples =
        parsedCap !== null && Number.isFinite(parsedCap) && parsedCap >= 6
          ? Math.min(50000, Math.round(parsedCap))
          : null;
      const continueFromActiveModel = Boolean(body.continueFromActiveModel);

      const progress = startNeuralTrainingJob({
        name: typeof body.name === 'string' ? body.name.slice(0, 80) : undefined,
        epochs: Number.isFinite(Number(body.epochs)) ? Number(body.epochs) : undefined,
        trainingRounds: Number.isFinite(Number(body.trainingRounds))
          ? Number(body.trainingRounds)
          : undefined,
        learningRate: Number.isFinite(Number(body.learningRate)) ? Number(body.learningRate) : undefined,
        ensembleSize: Number.isFinite(Number(body.ensembleSize)) ? Number(body.ensembleSize) : undefined,
        dropoutRate: Number.isFinite(Number(body.dropoutRate)) ? Number(body.dropoutRate) : undefined,
        maxTrainingSamples,
        continueFromActiveModel,
      });
      res.status(202).json({ started: true, progress });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Training failed' });
    }
  });

  app.post('/api/ml/train-stop', (_req, res) => {
    const progress = stopMlTrainingJob();
    res.json({ progress });
  });

  app.post('/api/ml/import-trained-model', (req, res) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const weights = body.weights as Record<string, unknown> | undefined;
      const metrics = body.metrics as MlModelMetrics | undefined;
      if (
        !weights ||
        weights.version !== 2 ||
        !Array.isArray(weights.members) ||
        weights.members.length === 0 ||
        !metrics ||
        typeof metrics.accuracy !== 'number'
      ) {
        res.status(400).json({ error: 'Invalid GPU model payload.' });
        return;
      }

      const model = saveTrainedMlModel({
        name: String(body.name ?? 'Gaia-WebGPU-MLP').slice(0, 80),
        architecture: String(body.architecture ?? 'WebGPU MLP Ensemble').slice(0, 140),
        sampleCount: Math.max(6, Math.round(Number(body.sampleCount ?? 0))),
        epochs: Math.max(1, Math.round(Number(body.epochs ?? 100))),
        learningRate: Number.isFinite(Number(body.learningRate)) ? Number(body.learningRate) : 0.01,
        weightsJson: JSON.stringify(weights),
        metrics,
      });
      const rescoredCount = rescoreAllCandidatesWithActiveModel();
      res.json({ model, rescoredCount, models: listMlModels() });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to save GPU model' });
    }
  });

  app.post('/api/ml/rescore', (_req, res) => {
    const rescoredCount = rescoreAllCandidatesWithActiveModel();
    res.json({ rescoredCount });
  });

  // --- Ground-Truth Benchmark Calibration ---
  app.get('/api/benchmark/runs', (_req, res) => {
    res.json({ runs: listBenchmarkRuns() });
  });

  app.post('/api/benchmark/run', async (_req, res) => {
    try {
      const run = await scanOrchestrator.runBenchmarkVerification();
      res.json({ run });
    } catch (err) {
      res.status(502).json({
        error: err instanceof Error ? err.message : 'Benchmark verification failed against ESA Gaia Archive',
      });
    }
  });

  // --- Vite Dev Middleware or Production Static Bundle ---
  const isProd = process.env.NODE_ENV === 'production';
  const distDir = path.resolve(process.cwd(), 'dist');

  if (!isProd || !fs.existsSync(distDir)) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Gaia Sentinel server running at http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Gaia Sentinel server:', err);
  process.exit(1);
});

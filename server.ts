import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import {
  appendStolasMessage,
  createScanJob,
  createStolasThread,
  deleteCandidate,
  deleteCandidatesBulk,
  deleteDismissedCandidates,
  deleteStolasThread,
  findLatestStolasThreadForCandidate,
  getActiveMlModel,
  getCachedStar,
  getCandidateDetail,
  getDashboardStats,
  getLatestCursorForCohort,
  getMlPoolSummary,
  getScanJob,
  getStolasThreadDetail,
  listBenchmarkRuns,
  listCandidates,
  listJobCheckpoints,
  listMlModels,
  listMlTrainingSamples,
  listMlTrainingSamplesPreview,
  listScanJobs,
  listStolasThreads,
  pruneAndCompactDatabase,
  saveCandidateGeminiDossier,
  saveTrainedMlModel,
  updateCandidateTriage,
  upsertCandidate,
  upsertMlTrainingSample,
} from './src/server/db.ts';
import { ML_FEATURE_NAMES, runMultiModalDsp } from './src/server/dspEngine.ts';
import { getArchiveTransportStatus, validateRelease } from './src/server/gaiaClient.ts';
import {
  chatWithStolas,
  generateAstrophysicalReview,
  probeLocalOllamaStatus,
  sanitizeLocalOllamaUrl,
} from './src/server/geminiTriage.ts';
import {
  getMlTrainProgress,
  predictWithActiveModel,
  rescoreAllCandidatesWithActiveModel,
  startNeuralTrainingJob,
  stopMlTrainingJob,
} from './src/server/mlEngine.ts';
import { scanOrchestrator } from './src/server/scanManager.ts';
import {
  annotateBodiesWithCatalogMatches,
  crossMatchNasaExoplanetArchive,
  deriveNoveltyStatus,
  mergeGaiaCatalogHits,
} from './src/server/nasaClient.ts';
import { runObservatoryCrossCheck } from './src/server/observatoryCrossCheck.ts';
import { enrichCandidateFromAllSources } from './src/server/deepEnrich.ts';
import { buildCalibrationReport } from './src/server/calibrationReport.ts';
import { runGaiaSelfTest } from './src/server/selfTest.ts';
import {
  SOLAR_TO_JUPITER_MASS,
  buildExternalArchiveUrls,
  buildVotableDocument,
  computeFollowUpFeasibility,
  formatDecColon,
  formatRaColon,
  icrsToGalactic,
  normalizeToBjdTcb,
  type VotableFieldSpec,
} from './src/shared/astro.ts';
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
      ? Math.min(Math.max(Number(body.blsMinPeriodDays), 0.25), 450)
      : 0.4,
    blsMaxPeriodDays: Number.isFinite(Number(body.blsMaxPeriodDays))
      ? Math.min(Math.max(Number(body.blsMaxPeriodDays), 1), 600)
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
    continueFromLastCursor: body.continueFromLastCursor !== false,
    startSourceId:
      typeof body.startSourceId === 'string' && /^\d{1,20}$/.test(body.startSourceId.trim())
        ? body.startSourceId.trim()
        : '',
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

  // Instant readiness probe used by start-windows.bat before opening browser
  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, status: 'online' });
  });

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

  app.get('/api/scans/cursor', (req, res) => {
    const release = validateRelease(String(req.query.release ?? 'gaiadr4'));
    const cohort = String(req.query.cohort ?? 'multi_sweep');
    res.json(getLatestCursorForCohort(release, cohort));
  });

  app.post('/api/scans', (req, res) => {
    try {
      const config = sanitizeScanConfig((req.body ?? {}) as Record<string, unknown>);
      const id = `scan-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      let initialSourceId = '0';
      if (config.startSourceId && /^\d{1,20}$/.test(config.startSourceId)) {
        initialSourceId = config.startSourceId;
      } else if (config.continueFromLastCursor !== false && config.cohort !== 'custom_ids') {
        initialSourceId = getLatestCursorForCohort(config.release, config.cohort).lastSourceId;
      }
      const job = createScanJob(id, config, initialSourceId);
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

  app.delete('/api/scans/inactive', (_req, res) => {
    const deletedCount = scanOrchestrator.deleteInactiveJobs();
    res.json({ deletedCount });
  });

  app.delete('/api/scans/:id', (req, res) => {
    const deleted = scanOrchestrator.deleteJob(req.params.id);
    if (!deleted) {
      res.status(404).json({ error: 'Scan job not found' });
      return;
    }
    res.json({ deleted: true, id: req.params.id });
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
    const multiPlanetOnly = req.query.multiPlanetOnly === 'true' || req.query.multiPlanetOnly === '1';
    const candidates = listCandidates({
      primaryClass: req.query.primaryClass ? String(req.query.primaryClass) : undefined,
      release: req.query.release ? String(req.query.release) : undefined,
      noveltyStatus: req.query.noveltyStatus ? String(req.query.noveltyStatus) : undefined,
      triageStatus: req.query.triageStatus ? String(req.query.triageStatus) : undefined,
      minScore: minScoreParam,
      minConfidence: minConfParam,
      minMultiplicity: minMultParam,
      multiHitOnly,
      multiPlanetOnly,
      search: req.query.search ? String(req.query.search) : undefined,
      sortBy: req.query.sortBy ? String(req.query.sortBy) : 'confidence',
      sortDir: req.query.sortDir === 'asc' ? 'asc' : req.query.sortDir === 'desc' ? 'desc' : undefined,
      limit: req.query.limit ? Number(req.query.limit) : 1000,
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
      multiPlanetOnly: req.query.multiPlanetOnly === 'true' || req.query.multiPlanetOnly === '1',
      sortBy: req.query.sortBy ? String(req.query.sortBy) : 'confidence',
      sortDir: req.query.sortDir === 'asc' ? 'asc' : req.query.sortDir === 'desc' ? 'desc' : undefined,
      limit: 5000,
    });

    // Hydrate every row with full Gaia astrometry, uncertainties, ephemeris, and follow-up observables
    const enriched = candidates.map((c) => {
      const star = getCachedStar(c.sourceId);
      const gal = icrsToGalactic(c.ra, c.dec);
      const raHms = formatRaColon(c.ra);
      const decDms = formatDecColon(c.dec);
      const urls = buildExternalArchiveUrls(c.sourceId, c.ra, c.dec, c.release);
      const m2Jup =
        c.companionMinMassSolar !== null && Number.isFinite(c.companionMinMassSolar)
          ? Number((c.companionMinMassSolar * SOLAR_TO_JUPITER_MASS).toFixed(3))
          : null;
      const periodDays = c.orbitalPeriodDays ?? star?.nssOrbit?.periodDays ?? null;
      const semiMajorAu =
        periodDays && periodDays > 0
          ? Number(
              Math.cbrt(
                Math.pow(periodDays / 365.25, 2) *
                  ((star?.massSolar && star.massSolar > 0.08 ? star.massSolar : 1.0) +
                    (c.companionMinMassSolar ?? 0))
              ).toFixed(4)
            )
          : null;
      const epochT0Bjd = normalizeToBjdTcb(star?.gaiaTransitHint?.transitReferenceTime ?? null);
      const feas = computeFollowUpFeasibility({
        ra: c.ra,
        dec: c.dec,
        photGMeanMag: c.photGMeanMag,
        distancePc: c.distancePc,
        hostMassSolar: star?.massSolar ?? null,
        primaryClass: c.primaryClass,
        periodDays,
        semiMajorAxisAu: semiMajorAu,
        eccentricity: star?.nssOrbit?.eccentricity ?? null,
        transitDepthPpm: c.transitDepthPpm,
        planetRadiusEarth: c.planetRadiusEarth,
        companionMinMassSolar: c.companionMinMassSolar,
        measuredRvSemiAmpKmS: star?.nssOrbit?.semiAmplitudeKmS ?? null,
      });
      const catalogCrossmatch =
        (c.catalogHits?.length ?? 0) > 0
          ? c.catalogHits!
              .map((h) =>
                `${h.catalog}:${h.identifier}${h.separationArcsec !== null && h.separationArcsec !== undefined ? `(${h.separationArcsec.toFixed(1)}")` : ''}`
              )
              .join('; ')
          : c.nasaPlanetName
            ? `NASA:${c.nasaPlanetName}`
            : '';

      return {
        source_id: c.sourceId,
        release: c.release,
        ra: Number(c.ra.toFixed(7)),
        dec: Number(c.dec.toFixed(7)),
        ra_hms: raHms,
        dec_dms: decDms,
        gal_l: gal.lDeg,
        gal_b: gal.bDeg,
        parallax_mas: star?.parallaxMas ?? null,
        parallax_error_mas: star?.parallaxErrorMas ?? null,
        distance_pc: c.distancePc,
        pmra_mas_yr: star?.pmRaMasYr ?? null,
        pmra_error_mas_yr: star?.pmRaErrorMasYr ?? null,
        pmdec_mas_yr: star?.pmDecMasYr ?? null,
        pmdec_error_mas_yr: star?.pmDecErrorMasYr ?? null,
        phot_g_mean_mag: c.photGMeanMag,
        bp_rp: star?.bpRp ?? null,
        ruwe: star?.ruwe ?? null,
        teff_k: c.teffK,
        logg: star?.logg ?? null,
        feh: star?.feh ?? null,
        radius_solar: star?.radiusSolar ?? null,
        mass_solar: star?.massSolar ?? null,
        radial_velocity_km_s: star?.radialVelocityKmS ?? null,
        radial_velocity_error_km_s: star?.radialVelocityErrorKmS ?? null,
        spectral_type: c.spectralType ?? '',
        primary_class: c.primaryClass,
        detected_categories: c.detectedCategories.join(';'),
        multiplicity_order: c.multiplicityOrder,
        multiplicity_label: c.multiplicityLabel,
        novelty_status: c.noveltyStatus,
        triage_status: c.triageStatus,
        detection_count: c.detectionCount ?? 1,
        orbital_period_days: periodDays,
        epoch_t0_bjd_tcb: epochT0Bjd !== null ? Number(epochT0Bjd.toFixed(5)) : null,
        eccentricity: star?.nssOrbit?.eccentricity ?? null,
        semi_major_axis_au: semiMajorAu,
        transit_depth_ppm: c.transitDepthPpm,
        bls_snr: Number(c.blsSnr.toFixed(2)),
        planet_radius_earth: c.planetRadiusEarth,
        companion_mass_mjup: m2Jup,
        companion_mass_msun: c.companionMinMassSolar,
        rv_semi_amp_ms: feas.rvSemiAmpMs,
        projected_sep_mas: feas.projectedSepMas,
        hemisphere: feas.hemisphere,
        best_observing_months: feas.bestObservingMonths,
        confidence_pct: c.confidencePercent,
        ml_score: c.mlScore !== null ? Number(c.mlScore.toFixed(4)) : null,
        catalog_crossmatch: catalogCrossmatch,
        simbad_url: urls.simbad,
        aladin_url: urls.aladin,
        summary_hypothesis: c.summaryHypothesis,
      };
    });

    if (format === 'json') {
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Content-Disposition', 'attachment; filename="gaia-sentinel-targets.json"');
      res.send(
        JSON.stringify(
          {
            schema: 'gaia-sentinel-target-catalog/v2',
            coord_system: 'ICRS J2016.0',
            generated_at_utc: new Date().toISOString(),
            count: enriched.length,
            targets: enriched,
          },
          null,
          2
        )
      );
      return;
    }

    const colSpecs: Array<{
      key: keyof (typeof enriched)[number];
      datatype: VotableFieldSpec['datatype'];
      ecsvType: string;
      unit?: string;
      ucd?: string;
      arraysize?: string;
    }> = [
      { key: 'source_id', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.id;meta.main' },
      { key: 'release', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.dataset' },
      { key: 'ra', datatype: 'double', ecsvType: 'float64', unit: 'deg', ucd: 'pos.eq.ra;meta.main' },
      { key: 'dec', datatype: 'double', ecsvType: 'float64', unit: 'deg', ucd: 'pos.eq.dec;meta.main' },
      { key: 'ra_hms', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'pos.eq.ra' },
      { key: 'dec_dms', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'pos.eq.dec' },
      { key: 'gal_l', datatype: 'double', ecsvType: 'float64', unit: 'deg', ucd: 'pos.galactic.lon' },
      { key: 'gal_b', datatype: 'double', ecsvType: 'float64', unit: 'deg', ucd: 'pos.galactic.lat' },
      { key: 'parallax_mas', datatype: 'double', ecsvType: 'float64', unit: 'mas', ucd: 'pos.parallax' },
      { key: 'parallax_error_mas', datatype: 'double', ecsvType: 'float64', unit: 'mas', ucd: 'stat.error;pos.parallax' },
      { key: 'distance_pc', datatype: 'double', ecsvType: 'float64', unit: 'pc', ucd: 'pos.distance' },
      { key: 'pmra_mas_yr', datatype: 'double', ecsvType: 'float64', unit: 'mas/yr', ucd: 'pos.pm;pos.eq.ra' },
      { key: 'pmra_error_mas_yr', datatype: 'double', ecsvType: 'float64', unit: 'mas/yr', ucd: 'stat.error;pos.pm;pos.eq.ra' },
      { key: 'pmdec_mas_yr', datatype: 'double', ecsvType: 'float64', unit: 'mas/yr', ucd: 'pos.pm;pos.eq.dec' },
      { key: 'pmdec_error_mas_yr', datatype: 'double', ecsvType: 'float64', unit: 'mas/yr', ucd: 'stat.error;pos.pm;pos.eq.dec' },
      { key: 'phot_g_mean_mag', datatype: 'float', ecsvType: 'float32', unit: 'mag', ucd: 'phot.mag;em.opt.G' },
      { key: 'bp_rp', datatype: 'float', ecsvType: 'float32', unit: 'mag', ucd: 'phot.color;em.opt.B;em.opt.R' },
      { key: 'ruwe', datatype: 'float', ecsvType: 'float32', ucd: 'stat.error' },
      { key: 'teff_k', datatype: 'float', ecsvType: 'float32', unit: 'K', ucd: 'phys.temperature.effective' },
      { key: 'logg', datatype: 'float', ecsvType: 'float32', unit: 'dex', ucd: 'phys.gravity' },
      { key: 'feh', datatype: 'float', ecsvType: 'float32', unit: 'dex', ucd: 'phys.abund.Fe' },
      { key: 'radius_solar', datatype: 'float', ecsvType: 'float32', unit: 'solRad', ucd: 'phys.size.radius' },
      { key: 'mass_solar', datatype: 'float', ecsvType: 'float32', unit: 'solMass', ucd: 'phys.mass' },
      { key: 'radial_velocity_km_s', datatype: 'float', ecsvType: 'float32', unit: 'km/s', ucd: 'spect.dopplerVeloc' },
      { key: 'radial_velocity_error_km_s', datatype: 'float', ecsvType: 'float32', unit: 'km/s', ucd: 'stat.error;spect.dopplerVeloc' },
      { key: 'spectral_type', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'src.spType' },
      { key: 'primary_class', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'src.class' },
      { key: 'detected_categories', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'src.class' },
      { key: 'multiplicity_order', datatype: 'int', ecsvType: 'int16', ucd: 'meta.number' },
      { key: 'multiplicity_label', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.note' },
      { key: 'novelty_status', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.code.status' },
      { key: 'triage_status', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.code.qual' },
      { key: 'detection_count', datatype: 'int', ecsvType: 'int16', ucd: 'meta.number' },
      { key: 'orbital_period_days', datatype: 'double', ecsvType: 'float64', unit: 'd', ucd: 'time.period' },
      { key: 'epoch_t0_bjd_tcb', datatype: 'double', ecsvType: 'float64', unit: 'd', ucd: 'time.epoch' },
      { key: 'eccentricity', datatype: 'float', ecsvType: 'float32', ucd: 'src.orbital.eccentricity' },
      { key: 'semi_major_axis_au', datatype: 'double', ecsvType: 'float64', unit: 'AU', ucd: 'phys.angSize.smajAxis' },
      { key: 'transit_depth_ppm', datatype: 'float', ecsvType: 'float32', ucd: 'phot.flux;arith.ratio' },
      { key: 'bls_snr', datatype: 'float', ecsvType: 'float32', ucd: 'stat.snr' },
      { key: 'planet_radius_earth', datatype: 'float', ecsvType: 'float32', unit: 'geoRad', ucd: 'phys.size.radius' },
      { key: 'companion_mass_mjup', datatype: 'double', ecsvType: 'float64', unit: 'jupiterMass', ucd: 'phys.mass' },
      { key: 'companion_mass_msun', datatype: 'double', ecsvType: 'float64', unit: 'solMass', ucd: 'phys.mass' },
      { key: 'rv_semi_amp_ms', datatype: 'double', ecsvType: 'float64', unit: 'm/s', ucd: 'phys.veloc.amplitude' },
      { key: 'projected_sep_mas', datatype: 'double', ecsvType: 'float64', unit: 'mas', ucd: 'pos.angDistance' },
      { key: 'hemisphere', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.note' },
      { key: 'best_observing_months', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'time.interval' },
      { key: 'confidence_pct', datatype: 'int', ecsvType: 'int16', unit: '%', ucd: 'stat.probability' },
      { key: 'ml_score', datatype: 'float', ecsvType: 'float32', ucd: 'stat.probability' },
      { key: 'catalog_crossmatch', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.id.cross' },
      { key: 'simbad_url', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.ref.url' },
      { key: 'aladin_url', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.ref.url' },
      { key: 'summary_hypothesis', datatype: 'char', arraysize: '*', ecsvType: 'string', ucd: 'meta.note' },
    ];

    if (format === 'votable' || format === 'vot' || format === 'xml') {
      const xml = buildVotableDocument({
        resourceName: 'gaia_sentinel_targets',
        description: `Gaia Sentinel observatory follow-up target list (${enriched.length} sources, ICRS J2016.0)`,
        tables: [
          {
            name: 'targets',
            description: 'Curated Gaia exoplanet, brown dwarf, compact binary, multiple system, and spectral anomaly targets',
            fields: colSpecs.map((col) => ({
              name: String(col.key),
              datatype: col.datatype,
              arraysize: col.arraysize,
              unit: col.unit,
              ucd: col.ucd,
            })),
            rows: enriched.map((row) =>
              colSpecs.map((col) => {
                const v = row[col.key];
                return v === '' ? null : (v as string | number | null);
              })
            ),
          },
        ],
      });
      res.setHeader('Content-Type', 'application/x-votable+xml; charset=utf-8');
      res.setHeader('Content-Disposition', 'attachment; filename="gaia-sentinel-targets.vot"');
      res.send(xml);
      return;
    }

    if (format === 'ecsv') {
      const headerLines = [
        '# %ECSV 1.0',
        '# ---',
        '# datatype:',
        ...colSpecs.map((col) => {
          const parts = [`name: ${String(col.key)}`, `datatype: ${col.ecsvType}`];
          if (col.unit) parts.push(`unit: ${col.unit}`);
          return `# - {${parts.join(', ')}}`;
        }),
        '# delimiter: ","',
        '# meta: !!omap',
        `# - {creator: "Gaia Sentinel Observatory Workstation"}`,
        `# - {coord_system: "ICRS J2016.0"}`,
        `# - {generated_at_utc: ${JSON.stringify(new Date().toISOString())}}`,
        `# - {target_count: ${enriched.length}}`,
        '# schema: astropy-2.0',
      ];
      const csvRows = [
        colSpecs.map((c) => String(c.key)).join(','),
        ...enriched.map((row) => colSpecs.map((c) => escapeCsvCell(row[c.key])).join(',')),
      ];
      res.setHeader('Content-Type', 'text/plain; charset=utf-8');
      res.setHeader('Content-Disposition', 'attachment; filename="gaia-sentinel-targets.ecsv"');
      res.send([...headerLines, ...csvRows].join('\n') + '\n');
      return;
    }

    const headers = colSpecs.map((c) => String(c.key));
    const lines = [
      headers.join(','),
      ...enriched.map((row) => colSpecs.map((c) => escapeCsvCell(row[c.key])).join(',')),
    ];

    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="gaia-sentinel-targets.csv"');
    res.send(lines.join('\n'));
  });

  app.get('/api/candidates/:id', async (req, res) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: 'Invalid candidate ID' });
      return;
    }
    let detail = getCandidateDetail(id);
    if (!detail) {
      res.status(404).json({ error: 'Candidate not found' });
      return;
    }
    // Automatically upgrade legacy discoveries that predate Gaia DR4 BH/Compact + SIMBAD designation lookup
    if (!detail.nasaMatch.gaiaDr4Checked || !Array.isArray(detail.nasaMatch.designations)) {
      try {
        const rawRefreshed = await crossMatchNasaExoplanetArchive(
          detail.sourceId,
          detail.star.ra,
          detail.star.dec,
          { persistCache: true, forceRefresh: true }
        );
        const refreshedMatch = mergeGaiaCatalogHits(rawRefreshed, detail.star);
        const updatedNovelty = deriveNoveltyStatus(detail.primaryClass, refreshedMatch, detail.star);
        detail.dsp.detectedBodies = annotateBodiesWithCatalogMatches(
          detail.dsp.detectedBodies,
          refreshedMatch,
          detail.star
        );
        upsertCandidate({
          star: detail.star,
          jobId: detail.jobId,
          dsp: detail.dsp,
          nasaMatch: refreshedMatch,
          mlScore: detail.mlScore,
          noveltyStatus: updatedNovelty,
        });
        detail = getCandidateDetail(id) ?? detail;
      } catch {
        // Non-fatal: return existing record if external catalog lookup is unavailable
      }
    }
    res.json({ candidate: detail });
  });

  app.post('/api/candidates/:id/refresh-catalogs', async (req, res) => {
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
      const rawRefreshed = await crossMatchNasaExoplanetArchive(
        detail.sourceId,
        detail.star.ra,
        detail.star.dec,
        { persistCache: true, forceRefresh: true }
      );
      const refreshedMatch = mergeGaiaCatalogHits(rawRefreshed, detail.star);
      const updatedNovelty = deriveNoveltyStatus(detail.primaryClass, refreshedMatch, detail.star);
      detail.dsp.detectedBodies = annotateBodiesWithCatalogMatches(
        detail.dsp.detectedBodies,
        refreshedMatch,
        detail.star
      );
      upsertCandidate({
        star: detail.star,
        jobId: detail.jobId,
        dsp: detail.dsp,
        nasaMatch: refreshedMatch,
        mlScore: detail.mlScore,
        noveltyStatus: updatedNovelty,
      });
      const updated = getCandidateDetail(id);
      res.json({ candidate: updated });
    } catch (err) {
      res.status(502).json({
        error: err instanceof Error ? err.message : 'Failed to refresh external catalogues.',
      });
    }
  });

  app.post('/api/candidates/:id/observatory-crosscheck', async (req, res) => {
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
      const result = await runObservatoryCrossCheck({
        sourceId: detail.sourceId,
        ra: detail.star.ra,
        dec: detail.star.dec,
        gaiaTeffK: detail.star.teffK,
        gaiaPrimaryClass: detail.primaryClass,
      });
      res.json({ crossCheck: result });
    } catch (err) {
      res.status(502).json({
        error: err instanceof Error ? err.message : 'Multi-observatory cross-check failed.',
      });
    }
  });

  // Deep multi-source data acquisition & full DSP/ML re-analysis
  app.post('/api/candidates/:id/enrich', async (req, res) => {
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
      const result = await enrichCandidateFromAllSources(detail);
      upsertCandidate({
        star: result.enrichedStar,
        jobId: detail.jobId,
        dsp: result.dsp,
        nasaMatch: result.nasaMatch,
        mlScore: result.mlScore,
        noveltyStatus: result.noveltyStatus,
      });
      const updated = getCandidateDetail(id);
      res.json({
        candidate: updated,
        crossCheck: result.crossCheck,
        sourcesQueried: result.sourcesQueried,
        addedItems: result.addedItems,
      });
    } catch (err) {
      res.status(502).json({
        error: err instanceof Error ? err.message : 'Deep multi-source data fetch failed.',
      });
    }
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

  app.delete('/api/candidates/dismissed', (_req, res) => {
    const deletedCount = deleteDismissedCandidates();
    res.json({ deletedCount });
  });

  app.post('/api/candidates/bulk-delete', (req, res) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const ids = Array.isArray(body.ids)
      ? body.ids.map((v) => Number(v)).filter((n) => Number.isInteger(n) && n > 0)
      : [];
    if (ids.length === 0) {
      res.status(400).json({ error: 'Provide one or more valid candidate IDs to remove.' });
      return;
    }
    const deletedCount = deleteCandidatesBulk(ids.slice(0, 500));
    res.json({ deletedCount });
  });

  app.delete('/api/candidates/:id', (req, res) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: 'Invalid candidate ID' });
      return;
    }
    const deleted = deleteCandidate(id);
    if (!deleted) {
      res.status(404).json({ error: 'Candidate not found' });
      return;
    }
    res.json({ deleted: true, id });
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
      blsMinPeriodDays: Math.min(Math.max(Number(body.blsMinPeriodDays ?? 0.4), 0.25), 450),
      blsMaxPeriodDays: Math.min(Math.max(Number(body.blsMaxPeriodDays ?? 20), 1), 600),
      channels: {
        photometry: true,
        rvAndOrbits: true,
        spectra: true,
        compactBinaries: true,
        multipleSystems: true,
      },
    });
    const mergedMatch = mergeGaiaCatalogHits(detail.nasaMatch, detail.star);
    dsp.detectedBodies = annotateBodiesWithCatalogMatches(dsp.detectedBodies, mergedMatch, detail.star);
    const mlScore = predictWithActiveModel(dsp.featureVector);
    const updatedNovelty = deriveNoveltyStatus(dsp.primaryClass, mergedMatch, detail.star);
    upsertCandidate({
      star: detail.star,
      jobId: detail.jobId,
      dsp,
      nasaMatch: mergedMatch,
      mlScore,
      noveltyStatus: updatedNovelty,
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
    const body = (req.body ?? {}) as Record<string, unknown>;
    const engine = body.engine === 'local_ollama' ? 'local_ollama' : 'gemini';
    const localModel = typeof body.localModel === 'string' ? body.localModel.slice(0, 80) : undefined;
    const localBaseUrl = typeof body.localBaseUrl === 'string' ? body.localBaseUrl.slice(0, 120) : undefined;
    try {
      const dossier = await generateAstrophysicalReview(detail, { engine, localModel, localBaseUrl });
      saveCandidateGeminiDossier(id, dossier);
      res.json({ dossier });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'STOLAS astrophysical prognosis failed';
      res.status(502).json({ error: msg });
    }
  });

  // --- STOLAS Persistent Multi-Turn Astrophysical Advisor ---
  app.get('/api/stolas/local-status', async (req, res) => {
    const baseUrl = req.query.baseUrl ? String(req.query.baseUrl) : undefined;
    const status = await probeLocalOllamaStatus(baseUrl);
    res.json(status);
  });

  app.get('/api/stolas/threads', (_req, res) => {
    res.json({ threads: listStolasThreads(80) });
  });

  // Strictly manual, opt-in local Ollama model download (localhost-only, never triggered automatically)
  app.post('/api/stolas/local-pull', async (req, res) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const rawModel = typeof body.model === 'string' ? body.model.trim() : '';
    if (!rawModel || !/^[a-zA-Z0-9._:/-]{2,80}$/.test(rawModel)) {
      res.status(400).json({ error: 'Invalid Ollama model tag (e.g. qwen2.5:7b-instruct-q4_K_M).' });
      return;
    }
    const baseUrl = sanitizeLocalOllamaUrl(typeof body.baseUrl === 'string' ? body.baseUrl : undefined);
    try {
      const upstream = await fetch(`${baseUrl}/api/pull`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: rawModel, stream: true }),
      });
      if (!upstream.ok || !upstream.body) {
        const text = await upstream.text().catch(() => '');
        res.status(502).json({
          error: `Local Ollama refused pull (${upstream.status}). Ensure Ollama is installed and running locally.${text ? ` ${text.slice(0, 160)}` : ''}`,
        });
        return;
      }
      res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache');
      const reader = upstream.body.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) res.write(Buffer.from(value));
      }
      res.end();
    } catch (err) {
      if (!res.headersSent) {
        res.status(502).json({
          error:
            err instanceof Error
              ? `Could not connect to local Ollama at ${baseUrl}: ${err.message}`
              : `Could not connect to local Ollama at ${baseUrl}.`,
        });
      } else {
        res.end();
      }
    }
  });

  app.post('/api/stolas/threads', (req, res) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const candidateId =
      body.candidateId !== undefined && body.candidateId !== null && Number.isInteger(Number(body.candidateId))
        ? Number(body.candidateId)
        : null;
    const reuseExisting = body.reuseExisting !== false;
    const engine = body.engine === 'local_ollama' ? 'local_ollama' : 'gemini';

    if (candidateId !== null) {
      const detail = getCandidateDetail(candidateId);
      if (!detail) {
        res.status(404).json({ error: 'Linked candidate not found' });
        return;
      }
      if (reuseExisting) {
        const existing = findLatestStolasThreadForCandidate(candidateId);
        if (existing) {
          const full = getStolasThreadDetail(existing.id);
          if (full) {
            res.json({ thread: full, candidate: detail });
            return;
          }
        }
      }
      const title =
        typeof body.title === 'string' && body.title.trim()
          ? body.title.trim()
          : `Gaia ${detail.release.toUpperCase()} ${detail.sourceId} · ${detail.primaryClass.replace(/_/g, ' ')}`;
      const thread = createStolasThread({
        title,
        candidateId: detail.id,
        sourceId: detail.sourceId,
        engine,
      });

      // Seed prior STOLAS prognosis into the fresh thread so the user can immediately interrogate it
      if (detail.geminiDossier) {
        const d = detail.geminiDossier;
        const seedText = [
          `**Initial STOLAS Prognosis (${d.classificationConfidence} Confidence)**`,
          '',
          d.primaryHypothesis,
          '',
          `**Physical Interpretation:** ${d.physicalInterpretation}`,
          '',
          `**False-Positive Assessment:** ${d.binaryFalsePositiveAssessment}`,
          d.recommendedFollowUp.length > 0
            ? `\n**Recommended Follow-Up:**\n${d.recommendedFollowUp.map((f) => `- ${f}`).join('\n')}`
            : '',
          '',
          '_You can now ask follow-up questions about any measurement, spectral feature, or verification plan for this target._',
        ]
          .filter(Boolean)
          .join('\n');
        const msg = appendStolasMessage({
          threadId: thread.id,
          role: 'assistant',
          content: seedText,
          modelUsed: d.modelUsed,
          engine,
        });
        thread.messages.push(msg);
        thread.messageCount = 1;
        thread.lastMessagePreview = msg.content.slice(0, 140);
      }

      res.status(201).json({ thread, candidate: detail });
      return;
    }

    const title =
      typeof body.title === 'string' && body.title.trim()
        ? body.title.trim()
        : `STOLAS Observatory Consultation · ${new Date().toISOString().slice(0, 10)}`;
    const thread = createStolasThread({ title, engine });
    res.status(201).json({ thread, candidate: null });
  });

  app.get('/api/stolas/threads/:id', (req, res) => {
    const thread = getStolasThreadDetail(req.params.id);
    if (!thread) {
      res.status(404).json({ error: 'STOLAS thread not found' });
      return;
    }
    const candidate = thread.candidateId ? getCandidateDetail(thread.candidateId) : null;
    res.json({ thread, candidate });
  });

  app.post('/api/stolas/threads/:id/messages', async (req, res) => {
    const thread = getStolasThreadDetail(req.params.id);
    if (!thread) {
      res.status(404).json({ error: 'STOLAS thread not found' });
      return;
    }
    const body = (req.body ?? {}) as Record<string, unknown>;
    const content = typeof body.content === 'string' ? body.content.trim().slice(0, 6000) : '';
    if (!content) {
      res.status(400).json({ error: 'Message content cannot be empty' });
      return;
    }
    const engine = body.engine === 'local_ollama' ? 'local_ollama' : 'gemini';
    const localModel = typeof body.localModel === 'string' ? body.localModel.slice(0, 80) : undefined;
    const localBaseUrl = typeof body.localBaseUrl === 'string' ? body.localBaseUrl.slice(0, 120) : undefined;
    const candidate = thread.candidateId ? getCandidateDetail(thread.candidateId) : null;

    const userMsg = appendStolasMessage({
      threadId: thread.id,
      role: 'user',
      content,
      engine,
    });

    try {
      const { reply, modelUsed } = await chatWithStolas({
        history: thread.messages,
        userMessage: content,
        candidate,
        engine,
        localModel,
        localBaseUrl,
      });
      const assistantMsg = appendStolasMessage({
        threadId: thread.id,
        role: 'assistant',
        content: reply,
        modelUsed,
        engine,
      });
      const updated = getStolasThreadDetail(thread.id);
      res.json({ userMessage: userMsg, assistantMessage: assistantMsg, thread: updated });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'STOLAS consultation failed';
      res.status(502).json({ error: msg, userMessage: userMsg });
    }
  });

  app.delete('/api/stolas/threads/:id', (req, res) => {
    deleteStolasThread(req.params.id);
    res.json({ deleted: true });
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

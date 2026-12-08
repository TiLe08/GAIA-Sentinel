import { EventEmitter } from 'events';
import {
  clearSeededMlTrainingSamples,
  createScanJob,
  getCandidateDetail,
  getScanJob,
  listMlTrainingSamples,
  listScanJobs,
  recordBatchCheckpoint,
  saveBenchmarkRun,
  saveCandidateGeminiDossier,
  saveScanJobState,
  upsertCandidate,
  deleteSeededMlTrainingSample,
  upsertMlTrainingSample,
} from './db.ts';
import { runMultiModalDsp, type DspParams } from './dspEngine.ts';
import {
  BENCHMARK_SPECS,
  enrichStarWithDataLink,
  fetchGaiaBatchMetadata,
  fetchLiveEclipsingBinarySample,
  fetchStarsBySourceIds,
  getLastTapError,
  prefetchDataLinkBatch,
  runGaiaTapQuery,
} from './gaiaClient.ts';
import { generateAstrophysicalReview } from './geminiTriage.ts';
import { predictWithActiveModel } from './mlEngine.ts';
import { crossMatchNasaExoplanetArchive, fetchConfirmedPlanetGaiaIds } from './nasaClient.ts';
import type {
  BenchmarkRunRecord,
  BenchmarkTargetResult,
  CandidateSummary,
  GaiaStarRecord,
  ScanConfig,
  ScanJobRecord,
  ScanStreamEvent,
} from '../shared/types.ts';

class ScanOrchestrator extends EventEmitter {
  private activeLoops = new Map<string, { abortRequested: boolean }>();

  constructor() {
    super();
    this.setMaxListeners(50);
    // Recover cleanly on server restart: any job left in 'running' state is cleanly paused at its SQLite checkpoint
    for (const job of listScanJobs()) {
      if (job.status === 'running') {
        job.status = 'paused';
        job.lastError = null;
        saveScanJobState(job);
      }
    }
  }

  private emitEvent(event: ScanStreamEvent): void {
    this.emit(`job:${event.jobId}`, event);
    this.emit('all', event);
  }

  public isJobRunning(jobId: string): boolean {
    return this.activeLoops.has(jobId);
  }

  public startJob(jobId: string): ScanJobRecord {
    const job = getScanJob(jobId);
    if (!job) {
      throw new Error(`Scan job ${jobId} not found.`);
    }
    if (this.activeLoops.has(jobId)) {
      return job;
    }

    const handle = { abortRequested: false };
    this.activeLoops.set(jobId, handle);

    job.status = 'running';
    job.lastError = null;
    saveScanJobState(job);

    this.emitEvent({
      type: 'status',
      jobId,
      timestamp: new Date().toISOString(),
      message: `Resuming scan from Gaia cursor ${job.lastSourceId} (batch ${job.batchIndex + 1}).`,
      batchIndex: job.batchIndex,
      processedCount: job.processedCount,
      anomaliesFound: job.anomaliesFound,
      knownMatches: job.knownMatches,
      lastSourceId: job.lastSourceId,
    });

    void this.runBatchLoop(jobId, handle);
    return job;
  }

  public pauseJob(jobId: string): ScanJobRecord {
    const job = getScanJob(jobId);
    if (!job) {
      throw new Error(`Scan job ${jobId} not found.`);
    }
    const handle = this.activeLoops.get(jobId);
    if (handle) {
      handle.abortRequested = true;
    }
    job.status = 'paused';
    saveScanJobState(job);

    this.emitEvent({
      type: 'status',
      jobId,
      timestamp: new Date().toISOString(),
      message: `Scan paused and checkpointed at source_id ${job.lastSourceId}.`,
      batchIndex: job.batchIndex,
      processedCount: job.processedCount,
      anomaliesFound: job.anomaliesFound,
      knownMatches: job.knownMatches,
      lastSourceId: job.lastSourceId,
    });
    return job;
  }

  public resetJobCursor(jobId: string): ScanJobRecord {
    if (this.activeLoops.has(jobId)) {
      this.pauseJob(jobId);
    }
    const job = getScanJob(jobId);
    if (!job) {
      throw new Error(`Scan job ${jobId} not found.`);
    }
    job.status = 'idle';
    job.lastSourceId = '0';
    job.batchIndex = 0;
    job.processedCount = 0;
    job.anomaliesFound = 0;
    job.knownMatches = 0;
    job.failedCount = 0;
    job.lastError = null;
    saveScanJobState(job);
    return job;
  }

  private async processSingleStar(
    starBase: GaiaStarRecord,
    jobId: string,
    config: ScanConfig
  ): Promise<{
    candidateId: number;
    primaryClass: CandidateSummary['primaryClass'];
    detectedCategories: CandidateSummary['detectedCategories'];
    multiplicityOrder: number;
    multiplicityLabel: string;
    noveltyStatus: CandidateSummary['noveltyStatus'];
    combinedScore: number;
    nasaMatched: boolean;
  }> {
    const enriched = await enrichStarWithDataLink(starBase, {
      fetchPhotometry: config.channels.photometry,
      fetchSpectra: config.channels.spectra,
      fetchCompanions: config.channels.multipleSystems !== false,
    });

    const dspParams: DspParams = {
      detrendSigma: config.detrendSigma,
      detrendWindow: config.detrendWindow,
      blsMinPeriodDays: config.blsMinPeriodDays,
      blsMaxPeriodDays: config.blsMaxPeriodDays,
      channels: config.channels,
    };

    const dsp = runMultiModalDsp(enriched, dspParams);
    const nasaMatch = await crossMatchNasaExoplanetArchive(enriched.sourceId, enriched.ra, enriched.dec);
    const mlScore = predictWithActiveModel(dsp.featureVector);

    let noveltyStatus: CandidateSummary['noveltyStatus'] = 'novel';
    if (nasaMatch.matched) {
      noveltyStatus = 'known_planet';
    } else if (dsp.primaryClass === 'eclipsing_binary') {
      noveltyStatus = 'known_binary';
    }

    const candidateId = upsertCandidate({
      star: enriched,
      jobId,
      dsp,
      nasaMatch,
      mlScore,
      noveltyStatus,
    });

    const combinedScore =
      mlScore !== null ? Number((dsp.dspAnomalyScore * 0.6 + mlScore * 100 * 0.4).toFixed(2)) : dsp.dspAnomalyScore;

    // Optional automatic Gemini triage on very high-scoring novel candidates
    if (config.autoGeminiTopScore && combinedScore >= 78 && dsp.primaryClass !== 'quiet_star') {
      const detail = getCandidateDetail(candidateId);
      if (detail && !detail.geminiDossier) {
        try {
          const dossier = await generateAstrophysicalReview(detail);
          saveCandidateGeminiDossier(candidateId, dossier);
        } catch {
          // Non-fatal during batch scanning; user can trigger manual Gemini review in Inspector
        }
      }
    }

    return {
      candidateId,
      primaryClass: dsp.primaryClass,
      detectedCategories: dsp.detectedCategories,
      multiplicityOrder: dsp.multipleSystem.multiplicityOrder,
      multiplicityLabel: dsp.multipleSystem.multiplicityLabel,
      noveltyStatus,
      combinedScore,
      nasaMatched: nasaMatch.matched,
    };
  }

  private async runBatchLoop(jobId: string, handle: { abortRequested: boolean }): Promise<void> {
    try {
      while (!handle.abortRequested) {
        const job = getScanJob(jobId);
        if (!job || job.status !== 'running') break;

        if (job.processedCount >= job.config.maxStars) {
          job.status = 'completed';
          saveScanJobState(job);
          this.emitEvent({
            type: 'completed',
            jobId,
            timestamp: new Date().toISOString(),
            message: `Completed target scan quota (${job.processedCount} stars processed, ${job.anomaliesFound} anomalies curated).`,
            batchIndex: job.batchIndex,
            processedCount: job.processedCount,
            anomaliesFound: job.anomaliesFound,
            knownMatches: job.knownMatches,
            lastSourceId: job.lastSourceId,
          });
          break;
        }

        const remaining = job.config.maxStars - job.processedCount;
        const effectiveBatchSize = Math.min(job.config.batchSize, remaining);
        const batchNumber = job.batchIndex + 1;

        this.emitEvent({
          type: 'batch_start',
          jobId,
          timestamp: new Date().toISOString(),
          message: `Querying ESA ${job.config.release.toUpperCase()} TAP for batch #${batchNumber} (${effectiveBatchSize} stars after cursor ${job.lastSourceId})...`,
          batchIndex: batchNumber,
          processedCount: job.processedCount,
          anomaliesFound: job.anomaliesFound,
          knownMatches: job.knownMatches,
          lastSourceId: job.lastSourceId,
        });

        let batchStars: GaiaStarRecord[] = [];
        try {
          batchStars = await fetchGaiaBatchMetadata(
            { ...job.config, batchSize: effectiveBatchSize },
            job.lastSourceId
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'ESA Gaia TAP query failed';
          job.status = 'error';
          job.lastError = msg;
          saveScanJobState(job);
          recordBatchCheckpoint({
            jobId,
            batchIndex: batchNumber,
            lastSourceId: job.lastSourceId,
            starsInBatch: 0,
            anomaliesInBatch: 0,
            errorMessage: msg,
          });
          this.emitEvent({
            type: 'error',
            jobId,
            timestamp: new Date().toISOString(),
            message: `Batch #${batchNumber} archive error: ${msg}`,
            batchIndex: batchNumber,
            lastSourceId: job.lastSourceId,
          });
          break;
        }

        if (batchStars.length === 0) {
          job.status = 'completed';
          saveScanJobState(job);
          this.emitEvent({
            type: 'completed',
            jobId,
            timestamp: new Date().toISOString(),
            message: `Reached end of Gaia ${job.config.cohort} cohort (${job.processedCount} stars scanned).`,
            batchIndex: job.batchIndex,
            processedCount: job.processedCount,
            anomaliesFound: job.anomaliesFound,
            knownMatches: job.knownMatches,
            lastSourceId: job.lastSourceId,
          });
          break;
        }

        let batchAnomalies = 0;
        let starsProcessedInBatch = 0;

        // One DataLink request per product for the whole batch instead of ~3 per star
        await prefetchDataLinkBatch(batchStars, {
          fetchPhotometry: job.config.channels.photometry,
          fetchSpectra: job.config.channels.spectra,
        });

        for (const star of batchStars) {
          if (handle.abortRequested) break;

          try {
            const res = await this.processSingleStar(star, jobId, job.config);
            starsProcessedInBatch++;
            job.processedCount++;
            job.lastSourceId = star.sourceId;

            if (res.primaryClass !== 'quiet_star' && res.primaryClass !== 'eclipsing_binary') {
              job.anomaliesFound++;
              batchAnomalies++;
            }
            if (res.nasaMatched) {
              job.knownMatches++;
            }

            saveScanJobState(job);

            const catsStr =
              res.detectedCategories.length > 0
                ? res.detectedCategories.map((c) => c.replace(/_/g, ' ')).join(' + ')
                : res.primaryClass.replace(/_/g, ' ');
            const multNote = res.multiplicityOrder >= 3 ? ` · ${res.multiplicityLabel} (${res.multiplicityOrder}★)` : '';
            this.emitEvent({
              type: 'star_processed',
              jobId,
              timestamp: new Date().toISOString(),
              message: `Gaia ${star.sourceId} -> ${catsStr}${multNote} (score ${res.combinedScore.toFixed(1)}${res.nasaMatched ? ', NASA match' : ''})`,
              sourceId: star.sourceId,
              batchIndex: batchNumber,
              processedCount: job.processedCount,
              anomaliesFound: job.anomaliesFound,
              knownMatches: job.knownMatches,
              lastSourceId: job.lastSourceId,
              candidateClass: res.primaryClass,
              detectedCategories: res.detectedCategories,
              multiplicityOrder: res.multiplicityOrder,
              combinedScore: res.combinedScore,
            });
          } catch (starErr) {
            job.failedCount++;
            job.lastSourceId = star.sourceId;
            saveScanJobState(job);
            const msg = starErr instanceof Error ? starErr.message : 'Star analysis error';
            this.emitEvent({
              type: 'error',
              jobId,
              timestamp: new Date().toISOString(),
              message: `Skipped Gaia ${star.sourceId}: ${msg}`,
              sourceId: star.sourceId,
              batchIndex: batchNumber,
              lastSourceId: job.lastSourceId,
            });
          }

          // Polite inter-star delay to respect ESA DataLink rate limits
          await new Promise((r) => setTimeout(r, 180));
        }

        job.batchIndex = batchNumber;
        saveScanJobState(job);
        recordBatchCheckpoint({
          jobId,
          batchIndex: batchNumber,
          lastSourceId: job.lastSourceId,
          starsInBatch: starsProcessedInBatch,
          anomaliesInBatch: batchAnomalies,
        });

        this.emitEvent({
          type: 'checkpoint_saved',
          jobId,
          timestamp: new Date().toISOString(),
          message: `SQLite checkpoint saved after batch #${batchNumber} (cursor ${job.lastSourceId}, ${starsProcessedInBatch} stars).`,
          batchIndex: batchNumber,
          processedCount: job.processedCount,
          anomaliesFound: job.anomaliesFound,
          knownMatches: job.knownMatches,
          lastSourceId: job.lastSourceId,
        });

        if (!handle.abortRequested) {
          await new Promise((r) => setTimeout(r, 350));
        }
      }
    } finally {
      this.activeLoops.delete(jobId);
      const current = getScanJob(jobId);
      if (current && current.status === 'running' && handle.abortRequested) {
        current.status = 'paused';
        saveScanJobState(current);
      }
    }
  }

  public async runBenchmarkVerification(): Promise<BenchmarkRunRecord> {
    const runId = `bench-${Date.now()}`;
    const benchConfig: ScanConfig = {
      name: `Ground-Truth Benchmark ${new Date().toISOString().slice(0, 16)}`,
      release: 'gaiadr3',
      cohort: 'benchmark',
      batchSize: 10,
      maxStars: 10,
      raDeg: 290.667,
      decDeg: 44.5,
      radiusDeg: 0.5,
      minMag: 5,
      maxMag: 17,
      customSourceIds: BENCHMARK_SPECS.map((s) => s.sourceId),
      detrendSigma: 3.5,
      detrendWindow: 35,
      blsMinPeriodDays: 0.4,
      blsMaxPeriodDays: 15,
      channels: {
        photometry: true,
        rvAndOrbits: true,
        spectra: true,
        compactBinaries: true,
        multipleSystems: true,
      },
      autoGeminiTopScore: false,
    };

    const job = createScanJob(runId, benchConfig);
    job.status = 'running';
    saveScanJobState(job);

    const benchStars = await fetchStarsBySourceIds(
      BENCHMARK_SPECS.map((s) => s.sourceId),
      'gaiadr3'
    );
    const ebDecoys = await fetchLiveEclipsingBinarySample(2).catch(() => []);

    await prefetchDataLinkBatch(benchStars, { fetchPhotometry: true, fetchSpectra: true });
    await prefetchDataLinkBatch(ebDecoys, { fetchPhotometry: true, fetchSpectra: false });

    const starById = new Map<string, GaiaStarRecord>();
    for (const s of benchStars) {
      starById.set(s.sourceId, s);
    }

    const results: BenchmarkTargetResult[] = [];
    const dspParams: DspParams = {
      detrendSigma: benchConfig.detrendSigma,
      detrendWindow: benchConfig.detrendWindow,
      blsMinPeriodDays: benchConfig.blsMinPeriodDays,
      blsMaxPeriodDays: benchConfig.blsMaxPeriodDays,
      channels: benchConfig.channels,
    };

    for (const spec of BENCHMARK_SPECS) {
      const base = starById.get(spec.sourceId);
      if (!base) {
        results.push({
          sourceId: spec.sourceId,
          labelName: spec.labelName,
          expectedCategory: spec.expectedCategory,
          publishedPeriodDays: spec.publishedPeriodDays,
          publishedRadiusEarth: spec.publishedRadiusEarth,
          publishedCompanionMassSolar: spec.publishedCompanionMassSolar,
          recoveredClass: 'quiet_star',
          recoveredPeriodDays: null,
          recoveredRadiusEarth: null,
          recoveredCompanionMassSolar: null,
          periodErrorPercent: null,
          nasaMatched: false,
          nasaPlanetName: null,
          dspScore: 0,
          mlScore: null,
          passed: false,
          diagnosticNote: getLastTapError()
            ? `Target not returned by ESA Gaia TAP query. Last Gaia error: ${getLastTapError()?.slice(0, 220)}`
            : 'Target not returned by ESA Gaia TAP query.',
          candidateId: null,
        });
        continue;
      }

      const enriched = await enrichStarWithDataLink(base, {
        fetchPhotometry: true,
        fetchSpectra: true,
        fetchCompanions: true,
      });
      const dsp = runMultiModalDsp(enriched, dspParams);
      const nasaMatch = await crossMatchNasaExoplanetArchive(enriched.sourceId, enriched.ra, enriched.dec);
      const mlScore = predictWithActiveModel(dsp.featureVector);

      const candidateId = upsertCandidate({
        star: enriched,
        jobId: 'benchmark-calibration',
        dsp,
        nasaMatch,
        mlScore,
        noveltyStatus: nasaMatch.matched ? 'known_planet' : 'novel',
      });

      const recP = dsp.physicalEstimates.orbitalPeriodDays;
      let periodErrPct: number | null = null;
      if (recP !== null && spec.publishedPeriodDays && spec.publishedPeriodDays > 0) {
        // Check fundamental or 2x/0.5x harmonic period error
        const err1 = Math.abs(recP - spec.publishedPeriodDays) / spec.publishedPeriodDays;
        const errHalf = Math.abs(recP * 2 - spec.publishedPeriodDays) / spec.publishedPeriodDays;
        const errDouble = Math.abs(recP * 0.5 - spec.publishedPeriodDays) / spec.publishedPeriodDays;
        periodErrPct = Number((Math.min(err1, errHalf, errDouble) * 100).toFixed(2));
      }

      let passed = false;
      let note = '';
      if (spec.expectedCategory === 'known_transiting_planet') {
        const transitRecovered =
          dsp.primaryClass === 'transit_planet' || dsp.detectedCategories.includes('transit_planet');
        const periodAccurate = periodErrPct !== null && periodErrPct < 12;
        passed = transitRecovered && (periodAccurate || (nasaMatch.matched && dsp.blsSnr >= 8.2));
        note = transitRecovered
          ? nasaMatch.matched
            ? `Recovered transit planet (P = ${recP?.toFixed(4) ?? 'N/A'} d, SNR ${dsp.blsSnr.toFixed(1)}) & cross-matched NASA ${nasaMatch.planetName}.`
            : `Recovered transit planet (P = ${recP?.toFixed(4) ?? 'N/A'} d, SNR ${dsp.blsSnr.toFixed(1)}).`
          : `Missed transit recovery (classified as ${dsp.primaryClass.replace(/_/g, ' ')}, BLS SNR ${dsp.blsSnr.toFixed(1)}).`;
      } else if (spec.expectedCategory === 'known_compact_binary') {
        passed = dsp.primaryClass === 'compact_binary' || dsp.binaryVetting.compactObjectCandidate;
        note = `Derived dark companion M2 >= ${dsp.physicalEstimates.companionMinMassSolar?.toFixed(2) ?? 'N/A'} M_sun via Gaia NSS astrometric orbit.`;
      } else if (spec.expectedCategory === 'known_rv_or_nss_orbit') {
        passed =
          dsp.primaryClass === 'rv_astrometric_planet' ||
          dsp.detectedCategories.includes('rv_astrometric_planet');
        note = nasaMatch.matched
          ? `Matched NASA ${nasaMatch.planetName} and recovered NSS period ${recP?.toFixed(1) ?? 'N/A'} d.`
          : `Recovered NSS period ${recP?.toFixed(1) ?? 'N/A'} d.`;
      }

      if (!passed) {
        const lcPoints = enriched.epochPhotometry.length;
        note += enriched.hasEpochPhotometry && lcPoints === 0
          ? ' No Gaia light curve was downloaded (see "[gaia-datalink]" in the server console or open /api/self-test).'
          : ` Light curve: ${lcPoints} points; BLS SNR ${dsp.blsSnr.toFixed(1)}; NSS orbit: ${enriched.nssOrbit ? `${enriched.nssOrbit.nssSolutionType}, P=${enriched.nssOrbit.periodDays?.toFixed(1) ?? "?"} d` : 'none'}.`;
      }

      results.push({
        sourceId: spec.sourceId,
        labelName: spec.labelName,
        expectedCategory: spec.expectedCategory,
        publishedPeriodDays: spec.publishedPeriodDays,
        publishedRadiusEarth: spec.publishedRadiusEarth,
        publishedCompanionMassSolar: spec.publishedCompanionMassSolar,
        recoveredClass: dsp.primaryClass,
        recoveredPeriodDays: recP,
        recoveredRadiusEarth: dsp.physicalEstimates.planetRadiusEarth,
        recoveredCompanionMassSolar: dsp.physicalEstimates.companionMinMassSolar,
        periodErrorPercent: periodErrPct,
        nasaMatched: nasaMatch.matched,
        nasaPlanetName: nasaMatch.planetName,
        dspScore: dsp.dspAnomalyScore,
        mlScore,
        passed,
        diagnosticNote: note,
        candidateId,
      });

      job.processedCount++;
      if (nasaMatch.matched) job.knownMatches++;
      if (dsp.primaryClass !== 'quiet_star' && dsp.primaryClass !== 'eclipsing_binary') {
        job.anomaliesFound++;
      }
    }

    // Add live ESA Gaia DR3 Eclipsing Binary decoys to prove binary rejection
    for (const eb of ebDecoys) {
      const enriched = await enrichStarWithDataLink(eb, { fetchPhotometry: true, fetchSpectra: false });
      const dsp = runMultiModalDsp(enriched, dspParams);
      const nasaMatch = await crossMatchNasaExoplanetArchive(enriched.sourceId, enriched.ra, enriched.dec);
      const mlScore = predictWithActiveModel(dsp.featureVector);

      const candidateId = upsertCandidate({
        star: enriched,
        jobId: 'benchmark-calibration',
        dsp,
        nasaMatch,
        mlScore,
        noveltyStatus: 'known_binary',
      });

      const passed = dsp.primaryClass !== 'transit_planet';
      results.push({
        sourceId: eb.sourceId,
        labelName: `Gaia EB Decoy (${eb.sourceId.slice(-6)})`,
        expectedCategory: 'ordinary_eclipsing_binary',
        publishedPeriodDays: null,
        publishedRadiusEarth: null,
        publishedCompanionMassSolar: null,
        recoveredClass: dsp.primaryClass,
        recoveredPeriodDays: dsp.physicalEstimates.orbitalPeriodDays,
        recoveredRadiusEarth: dsp.physicalEstimates.planetRadiusEarth,
        recoveredCompanionMassSolar: dsp.physicalEstimates.companionMinMassSolar,
        periodErrorPercent: null,
        nasaMatched: nasaMatch.matched,
        nasaPlanetName: nasaMatch.planetName,
        dspScore: dsp.dspAnomalyScore,
        mlScore,
        passed,
        diagnosticNote: passed
          ? `Correctly rejected as ${dsp.primaryClass.replace(/_/g, ' ')} (not misclassified as planet).`
          : 'False positive: eclipsing binary triggered transit_planet flag.',
        candidateId,
      });
      job.processedCount++;
    }

    job.status = 'completed';
    saveScanJobState(job);

    const passedCount = results.filter((r) => r.passed).length;
    const recoveryRatePercent = Number(((passedCount / Math.max(1, results.length)) * 100).toFixed(1));

    const runRecord: BenchmarkRunRecord = {
      id: runId,
      createdAt: new Date().toISOString(),
      totalTargets: results.length,
      passedCount,
      recoveryRatePercent,
      results,
    };
    saveBenchmarkRun(runRecord);
    return runRecord;
  }

  private seedProgress: {
    active: boolean;
    phase: string;
    detail: string;
    targetCount: number;
    completedShards: number;
    totalShards: number;
    matchedStars: number;
    processedStars: number;
    totalTasks: number;
    startedAtMs: number;
  } = {
    active: false,
    phase: 'idle',
    detail: '',
    targetCount: 0,
    completedShards: 0,
    totalShards: 0,
    matchedStars: 0,
    processedStars: 0,
    totalTasks: 0,
    startedAtMs: 0,
  };

  public getSeedProgress() {
    return {
      ...this.seedProgress,
      elapsedSec:
        this.seedProgress.active && this.seedProgress.startedAtMs > 0
          ? Number(((Date.now() - this.seedProgress.startedAtMs) / 1000).toFixed(1))
          : 0,
    };
  }

  public async seedLiveMlTrainingDataset(
    options:
      | 'standard'
      | 'expanded'
      | {
          mode?: 'standard' | 'expanded' | 'deep' | 'custom';
          targetCount?: number;
          replaceSeeded?: boolean;
        } = 'expanded'
  ): Promise<{
    addedCount: number;
    positiveCount: number;
    negativeCount: number;
    withLightCurveCount: number;
    skippedNoLightCurveCount: number;
    clearedCount: number;
    breakdown: {
      confirmedPlanets: number;
      compactBinaries: number;
      eclipsingBinaries: number;
      variableDecoys: number;
      ordinaryBinaries: number;
      quietControls: number;
    };
  }> {
    if (this.seedProgress.active) {
      throw new Error('A Gaia DR3 training harvest is already in progress. Wait for it to complete.');
    }

    const opts = typeof options === 'string' ? { mode: options } : options;
    const mode = opts.mode ?? 'expanded';
    const defaultTotal = mode === 'standard' ? 48 : mode === 'deep' ? 180 : 120;
    const targetTotal = Math.min(Math.max(Math.round(opts.targetCount ?? defaultTotal), 24), 240);
    const replaceSeeded = Boolean(opts.replaceSeeded);

    this.seedProgress = {
      active: true,
      phase: 'querying_catalogs',
      detail: 'Querying ESA Gaia DR3 & NASA Exoplanet Archive catalogs...',
      targetCount: targetTotal,
      completedShards: 0,
      totalShards: 0,
      matchedStars: 0,
      processedStars: 0,
      totalTasks: 0,
      startedAtMs: Date.now(),
    };

    try {
      const dspParams: DspParams = {
        detrendSigma: 3.5,
        detrendWindow: 35,
        blsMinPeriodDays: 0.4,
        blsMaxPeriodDays: 20,
        channels: {
          photometry: true,
          rvAndOrbits: true,
          spectra: false,
          compactBinaries: true,
          multipleSystems: false,
        },
      };

      let clearedCount = 0;
      if (replaceSeeded) {
        clearedCount = clearSeededMlTrainingSamples();
      }

      // Track already-stored IDs so incremental harvests pull genuinely fresh unseen Gaia DR3 stars
      const existingIds = new Set(listMlTrainingSamples().map((s) => s.sourceId));

      // Balanced ~50/50 split across all 7 real astronomical classes, optimized for tight HEALPix8
      // shard clustering so 120 stars download in ~20-35 seconds instead of scattering across 40+ shards:
      // - Keep all 7 core benchmarks + up to 6 extra NASA transits (scattered across sky)
      // - Scale transiting positives via source_id-ordered vari_planetary_transit (packs 30-80 planets into 2-4 shards!)
      // - Scale astrometric planets & ordinary binaries via NSS TAP tables (instant, 0 CDN downloads needed!)
      const half = Math.max(12, Math.round(targetTotal / 2));
      const targetNasaCount = Math.min(6, Math.max(4, Math.round(half * 0.12)));
      const targetNssPlanetCount = Math.max(5, Math.round(half * 0.24));
      const targetVptCount = Math.max(8, half - targetNasaCount - targetNssPlanetCount);

      const targetEbCount = Math.max(6, Math.round(half * 0.28));
      const targetRrCount = Math.max(4, Math.round(half * 0.16));
      const targetRotModCount = Math.max(5, Math.round(half * 0.20));
      const targetOrdBinCount = Math.max(5, Math.round(half * 0.18));
      const targetQuietCount = Math.max(6, Math.round(half * 0.22));

      // 1. Core ground-truth positive benchmarks (verified Gaia DR3 IDs with light curves or NSS orbits)
      const coreBenchmarks: Array<{
        sourceId: string;
        subCategory: string;
        provenance: string;
        bucket: 'confirmedPlanets' | 'compactBinaries';
      }> = [
        { sourceId: '5411736896952029568', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (WASP-19 b)', bucket: 'confirmedPlanets' },
        { sourceId: '4955371367334610048', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (WASP-18 b)', bucket: 'confirmedPlanets' },
        { sourceId: '1827242816201846144', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (HD 189733 b)', bucket: 'confirmedPlanets' },
        { sourceId: '2129256395211984000', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (HAT-P-7 b)', bucket: 'confirmedPlanets' },
        { sourceId: '637329067477530368', subCategory: 'rv_astrometric_planet', provenance: 'NASA Confirmed (HD 81040 b)', bucket: 'confirmedPlanets' },
        { sourceId: '4373465352415301632', subCategory: 'compact_binary_bh', provenance: 'Gaia DR3 BH1 (Black Hole)', bucket: 'compactBinaries' },
        { sourceId: '5870569352746779008', subCategory: 'compact_binary_bh', provenance: 'Gaia DR3 BH2 (Black Hole)', bucket: 'compactBinaries' },
      ];

      const seedErrors: string[] = [];
      const noteSeedError = (what: string, err: unknown): [] => {
        const msg = err instanceof Error ? err.message : String(err);
        seedErrors.push(`${what}: ${msg.slice(0, 200)}`);
        console.warn(`[gaia-seed] ${what} failed: ${msg}`);
        return [];
      };

      // Oversize candidate pools when appending so we can pick unseen stars beyond what is already in SQLite
      const poolBoost = Math.min(240, existingIds.size + 40);
      const pickFresh = (rows: Array<Record<string, unknown>>, want: number, alreadyUsed: Set<string>): string[] => {
        const out: string[] = [];
        for (const r of rows) {
          const id = String(r.source_id ?? '');
          if (!id || alreadyUsed.has(id) || existingIds.has(id)) continue;
          alreadyUsed.add(id);
          out.push(id);
          if (out.length >= want) break;
        }
        // If all rows were already present (fresh reseed or saturated small table), backfill cleanly
        if (out.length < want) {
          for (const r of rows) {
            const id = String(r.source_id ?? '');
            if (!id || alreadyUsed.has(id)) continue;
            alreadyUsed.add(id);
            out.push(id);
            if (out.length >= want) break;
          }
        }
        return out;
      };

      // 2. Fetch lightweight ID lists across all 7 real Gaia DR3 + NASA classes in parallel
      const nasaPromise = fetchConfirmedPlanetGaiaIds(Math.min(40, targetNasaCount + 15)).catch((err) =>
        noteSeedError('NASA list', err)
      );

      const [vptRows, nssPlanetRows, ebRows, rrRows, rotModRows, ordBinRows, quietRows] = await Promise.all([
        runGaiaTapQuery(
          `SELECT TOP ${Math.min(250, targetVptCount + poolBoost)} source_id FROM gaiadr3.vari_planetary_transit WHERE num_in_transit >= 4 ORDER BY source_id ASC`
        ).catch((err) => noteSeedError('vari_planetary_transit', err)),
        runGaiaTapQuery(
          `SELECT TOP ${Math.min(120, targetNssPlanetCount + poolBoost)} source_id FROM gaiadr3.nss_two_body_orbit WHERE nss_solution_type = 'OrbitalTargetedSearchValidated' ORDER BY source_id ASC`
        ).catch((err) => noteSeedError('nss_validated_planets', err)),
        runGaiaTapQuery(
          `SELECT TOP ${Math.min(250, targetEbCount + poolBoost)} source_id FROM gaiadr3.vari_eclipsing_binary WHERE frequency BETWEEN 0.2 AND 3.0 ORDER BY source_id ASC`
        ).catch((err) => noteSeedError('vari_eclipsing_binary', err)),
        runGaiaTapQuery(
          `SELECT TOP ${Math.min(200, targetRrCount + poolBoost)} source_id FROM gaiadr3.vari_rrlyrae ORDER BY source_id ASC`
        ).catch((err) => noteSeedError('vari_rrlyrae', err)),
        runGaiaTapQuery(
          `SELECT TOP ${Math.min(250, targetRotModCount + poolBoost)} source_id FROM gaiadr3.vari_rotation_modulation WHERE best_rotation_period BETWEEN 1.2 AND 25 ORDER BY source_id ASC`
        ).catch((err) => noteSeedError('vari_rotation_modulation', err)),
        runGaiaTapQuery(
          `SELECT TOP ${Math.min(200, targetOrdBinCount + poolBoost)} source_id FROM gaiadr3.nss_two_body_orbit WHERE nss_solution_type = 'SB1' AND semi_amplitude_primary BETWEEN 20 AND 65 AND period BETWEEN 5 AND 120 ORDER BY source_id ASC`
        ).catch((err) => noteSeedError('ordinary_nss_binaries', err)),
        runGaiaTapQuery(
          `SELECT TOP ${Math.min(250, targetQuietCount + poolBoost)} source_id FROM gaiadr3.gaia_source WHERE has_epoch_photometry = 'true' AND phot_variable_flag = 'NOT_AVAILABLE' AND ruwe < 1.15 AND phot_g_mean_mag BETWEEN 10.5 AND 15.5 ORDER BY source_id ASC`
        ).catch((err) => noteSeedError('quiet_controls_gaps', err)),
      ]);

      const nasaConfirmedList = await nasaPromise;
      const usedIds = new Set<string>();
      const coreTargets = coreBenchmarks.filter((b) => replaceSeeded || !existingIds.has(b.sourceId));
      for (const b of coreTargets) usedIds.add(b.sourceId);

      // Sort NASA stars by source_id so nearby stars share CDN77 shards whenever possible
      const nasaSorted = [...nasaConfirmedList].sort((a, b) =>
        BigInt(a.sourceId) < BigInt(b.sourceId) ? -1 : 1
      );
      const nasaMetaById = new Map(nasaSorted.map((item) => [item.sourceId, item]));
      const nasaPickedIds: string[] = [];
      for (const item of nasaSorted) {
        if (usedIds.has(item.sourceId) || existingIds.has(item.sourceId)) continue;
        usedIds.add(item.sourceId);
        nasaPickedIds.push(item.sourceId);
        if (nasaPickedIds.length >= targetNasaCount) break;
      }

      const vptIdSet = new Set(pickFresh(vptRows, targetVptCount, usedIds));
      const nssPlanetIdSet = new Set(pickFresh(nssPlanetRows, targetNssPlanetCount, usedIds));
      const ebIdSet = new Set(pickFresh(ebRows, targetEbCount, usedIds));
      const rrIdSet = new Set(pickFresh(rrRows, targetRrCount, usedIds));
      const rotModIdSet = new Set(pickFresh(rotModRows, targetRotModCount, usedIds));
      const ordBinIdSet = new Set(pickFresh(ordBinRows, targetOrdBinCount, usedIds));
      const quietIdSet = new Set(pickFresh(quietRows, targetQuietCount, usedIds));

      const allTargetIds = [
        ...coreTargets.map((b) => b.sourceId),
        ...nasaPickedIds,
        ...Array.from(vptIdSet),
        ...Array.from(nssPlanetIdSet),
        ...Array.from(ebIdSet),
        ...Array.from(rrIdSet),
        ...Array.from(rotModIdSet),
        ...Array.from(ordBinIdSet),
        ...Array.from(quietIdSet),
      ];

      this.seedProgress.phase = 'hydrating_metadata';
      this.seedProgress.detail = `Fetching Gaia DR3 astrometry & NSS orbits for ${allTargetIds.length} stars...`;

      // Chunk TAP metadata lookup into batches of 55 IDs in parallel
      const hydratedStars: GaiaStarRecord[] = [];
      const lookupChunkSize = 55;
      const chunkPromises: Array<Promise<GaiaStarRecord[]>> = [];
      for (let i = 0; i < allTargetIds.length; i += lookupChunkSize) {
        const slice = allTargetIds.slice(i, i + lookupChunkSize);
        const chunkNum = Math.floor(i / lookupChunkSize) + 1;
        chunkPromises.push(
          fetchStarsBySourceIds(slice, 'gaiadr3').catch((err) =>
            noteSeedError(`star lookup chunk ${chunkNum}`, err)
          )
        );
      }
      const chunkResults = await Promise.all(chunkPromises);
      for (const batch of chunkResults) hydratedStars.push(...batch);

      interface SeedTask {
        star: GaiaStarRecord;
        label: 'planet_or_exotic' | 'false_positive_or_quiet';
        subCategory: string;
        provenance: string;
        orbitBased: boolean;
        bucket:
          | 'confirmedPlanets'
          | 'compactBinaries'
          | 'eclipsingBinaries'
          | 'variableDecoys'
          | 'ordinaryBinaries'
          | 'quietControls';
      }

      const tasks: SeedTask[] = [];
      const seenIds = new Set<string>();
      const coreById = new Map(coreBenchmarks.map((b) => [b.sourceId, b]));

      for (const star of hydratedStars) {
        if (seenIds.has(star.sourceId)) continue;
        const core = coreById.get(star.sourceId);
        if (core) {
          seenIds.add(star.sourceId);
          tasks.push({
            star,
            label: 'planet_or_exotic',
            subCategory: core.subCategory,
            provenance: core.provenance,
            orbitBased: core.subCategory === 'compact_binary_bh' || core.subCategory === 'rv_astrometric_planet',
            bucket: core.bucket,
          });
          continue;
        }

        const nasaMeta = nasaMetaById.get(star.sourceId);
        if (nasaMeta && (star.hasEpochPhotometry || star.nssOrbit !== null)) {
          seenIds.add(star.sourceId);
          const isRv = nasaMeta.discoveryMethod.toLowerCase().includes('radial');
          tasks.push({
            star,
            label: 'planet_or_exotic',
            subCategory: isRv ? 'rv_astrometric_planet' : 'confirmed_transiting_planet',
            provenance: `NASA Confirmed (${nasaMeta.planetName})`,
            orbitBased: isRv || (!star.hasEpochPhotometry && star.nssOrbit !== null),
            bucket: 'confirmedPlanets',
          });
          continue;
        }

        if (vptIdSet.has(star.sourceId)) {
          seenIds.add(star.sourceId);
          tasks.push({
            star,
            label: 'planet_or_exotic',
            subCategory: 'gaia_vari_planetary_transit',
            provenance: 'Gaia DR3 vari_planetary_transit',
            orbitBased: false,
            bucket: 'confirmedPlanets',
          });
          continue;
        }

        if (nssPlanetIdSet.has(star.sourceId) && star.nssOrbit !== null) {
          seenIds.add(star.sourceId);
          tasks.push({
            star,
            label: 'planet_or_exotic',
            subCategory: 'rv_astrometric_planet',
            provenance: 'Gaia DR3 OrbitalTargetedSearchValidated',
            orbitBased: true,
            bucket: 'confirmedPlanets',
          });
          continue;
        }

        if (ebIdSet.has(star.sourceId)) {
          seenIds.add(star.sourceId);
          tasks.push({
            star,
            label: 'false_positive_or_quiet',
            subCategory: 'eclipsing_binary',
            provenance: 'Gaia DR3 vari_eclipsing_binary',
            orbitBased: false,
            bucket: 'eclipsingBinaries',
          });
          continue;
        }

        if (rrIdSet.has(star.sourceId)) {
          seenIds.add(star.sourceId);
          tasks.push({
            star,
            label: 'false_positive_or_quiet',
            subCategory: 'variable_decoy_rr_lyrae',
            provenance: 'Gaia DR3 Variable Decoy (RR Lyrae)',
            orbitBased: false,
            bucket: 'variableDecoys',
          });
          continue;
        }

        if (rotModIdSet.has(star.sourceId)) {
          seenIds.add(star.sourceId);
          tasks.push({
            star,
            label: 'false_positive_or_quiet',
            subCategory: 'variable_decoy_rotmod',
            provenance: 'Gaia DR3 Starspot Rotator (vari_rotation_modulation)',
            orbitBased: false,
            bucket: 'variableDecoys',
          });
          continue;
        }

        if (ordBinIdSet.has(star.sourceId) && star.nssOrbit !== null) {
          seenIds.add(star.sourceId);
          tasks.push({
            star,
            label: 'false_positive_or_quiet',
            subCategory: 'ordinary_nss_binary',
            provenance: 'Gaia DR3 Ordinary SB1 Binary (nss_two_body_orbit)',
            orbitBased: true,
            bucket: 'ordinaryBinaries',
          });
          continue;
        }

        if (quietIdSet.has(star.sourceId)) {
          seenIds.add(star.sourceId);
          tasks.push({
            star,
            label: 'false_positive_or_quiet',
            subCategory: 'quiet_control_star',
            provenance: 'Gaia DR3 Quiet Control (GAPS Constant Star)',
            orbitBased: false,
            bucket: 'quietControls',
          });
        }
      }

      if (tasks.length === 0) {
        const tapError = getLastTapError();
        if (tapError) seedErrors.push(`star lookup: ${tapError.slice(0, 200)}`);
        throw new Error(
          seedErrors.length > 0
            ? `ESA Gaia Archive returned no new training stars. Errors: ${seedErrors.join(' | ')}`
            : 'No new training stars found (all fetched IDs may already be in your pool).'
        );
      }

      this.seedProgress.totalTasks = tasks.length;
      this.seedProgress.phase = 'downloading_photometry';
      this.seedProgress.detail = `Streaming Gaia DR3 epoch photometry for ${tasks.length} stars...`;

      // Batch-download light curves ONLY (skip giant 100 MB XP/RVS spectral shards during ML seeding!)
      const lcStars = tasks.filter((t) => !t.orbitBased || t.star.hasEpochPhotometry).map((t) => t.star);
      await prefetchDataLinkBatch(lcStars, {
        fetchPhotometry: true,
        fetchSpectra: false,
        onProgress: (info) => {
          this.seedProgress.completedShards = info.completedShards;
          this.seedProgress.totalShards = info.totalShards;
          this.seedProgress.matchedStars = info.matchedStars;
          this.seedProgress.detail = `Streaming ESA CDN77 light curves: ${info.completedShards}/${info.totalShards} shards (${info.matchedStars}/${info.totalStars} stars)...`;
        },
      });

      this.seedProgress.phase = 'extracting_features';
      this.seedProgress.detail = `Running multi-modal DSP feature extraction on ${tasks.length} stars...`;

      let added = 0;
      let skippedNoLightCurve = 0;
      let withLightCurve = 0;
      let positives = 0;
      let negatives = 0;
      const breakdown = {
        confirmedPlanets: 0,
        compactBinaries: 0,
        eclipsingBinaries: 0,
        variableDecoys: 0,
        ordinaryBinaries: 0,
        quietControls: 0,
      };

      let idx = 0;
      const worker = async () => {
        while (idx < tasks.length) {
          const myIdx = idx++;
          const task = tasks[myIdx];
          try {
            const enriched = await enrichStarWithDataLink(task.star, {
              fetchPhotometry: !task.orbitBased || task.star.hasEpochPhotometry,
              fetchSpectra: false,
              fetchCompanions: false,
            });
            if (!task.orbitBased && enriched.epochPhotometry.length < 12) {
              skippedNoLightCurve++;
              deleteSeededMlTrainingSample(task.star.sourceId);
              continue;
            }
            // Yield event loop so Express & /api/ml/seed-status remain responsive between CPU-bound BLS runs
            await new Promise<void>((resolve) => setImmediate(resolve));
            const dsp = runMultiModalDsp(enriched, dspParams);
            upsertMlTrainingSample({
              sourceId: task.star.sourceId,
              label: task.label,
              subCategory: task.subCategory,
              provenance: task.provenance,
              features: dsp.featureVector,
            });
            added++;
            if (enriched.epochPhotometry.length >= 12) withLightCurve++;
            if (task.label === 'planet_or_exotic') positives++;
            else negatives++;
            breakdown[task.bucket]++;
          } catch {
            // Skip individual transient error without aborting batch
          } finally {
            this.seedProgress.processedStars++;
            this.seedProgress.detail = `Extracting DSP features: ${this.seedProgress.processedStars}/${tasks.length} stars...`;
          }
        }
      };

      await worker();

      return {
        addedCount: added,
        positiveCount: positives,
        negativeCount: negatives,
        withLightCurveCount: withLightCurve,
        skippedNoLightCurveCount: skippedNoLightCurve,
        clearedCount,
        breakdown,
      };
    } finally {
      this.seedProgress.active = false;
      this.seedProgress.phase = 'idle';
    }
  }
}

export const scanOrchestrator = new ScanOrchestrator();

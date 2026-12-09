import { EventEmitter } from 'events';
import {
  clearSeededMlTrainingSamples,
  createScanJob,
  deleteInactiveScanJobs,
  deleteScanJob,
  deleteSeededMlTrainingSample,
  getCandidateDetail,
  getScanJob,
  listMlSampleSourceIds,
  listScanJobs,
  recordBatchCheckpoint,
  saveBenchmarkRun,
  saveCachedNasaMatch,
  saveCachedStar,
  saveCandidateGeminiDossier,
  saveScanJobState,
  upsertCandidate,
  upsertMlTrainingSample,
} from './db.ts';
import { runMultiModalDsp, type DspParams } from './dspEngine.ts';
import {
  BENCHMARK_SPECS,
  enrichStarWithDataLink,
  fetchGaiaBatchMetadata,
  fetchLiveEclipsingBinarySample,
  fetchStarsBySourceIds,
  getActiveTapMirrorLabel,
  getLastTapError,
  isDataLinkCircuitOpen,
  prefetchDataLinkBatch,
  runGaiaTapQuery,
} from './gaiaClient.ts';
import { generateAstrophysicalReview } from './geminiTriage.ts';
import { predictWithActiveModel } from './mlEngine.ts';
import {
  annotateBodiesWithCatalogMatches,
  crossMatchNasaExoplanetArchive,
  deriveNoveltyStatus,
  fetchConfirmedPlanetGaiaIds,
  mergeGaiaCatalogHits,
} from './nasaClient.ts';
import type {
  BenchmarkRunRecord,
  BenchmarkTargetResult,
  CandidateSummary,
  GaiaRelease,
  GaiaStarRecord,
  MlSeedProgress,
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

  public deleteJob(jobId: string): boolean {
    const handle = this.activeLoops.get(jobId);
    if (handle) {
      handle.abortRequested = true;
      this.activeLoops.delete(jobId);
    }
    return deleteScanJob(jobId);
  }

  public deleteInactiveJobs(): number {
    return deleteInactiveScanJobs();
  }

  private async processSingleStar(
    starBase: GaiaStarRecord,
    jobId: string,
    config: ScanConfig
  ): Promise<{
    candidateId: number;
    persisted: boolean;
    primaryClass: CandidateSummary['primaryClass'];
    detectedCategories: CandidateSummary['detectedCategories'];
    multiplicityOrder: number;
    multiplicityLabel: string;
    noveltyStatus: CandidateSummary['noveltyStatus'];
    combinedScore: number;
    nasaMatched: boolean;
  }> {
    const storeOnlyInteresting = config.storeOnlyInteresting !== false;
    const forcePersist =
      !storeOnlyInteresting || config.cohort === 'custom_ids' || config.cohort === 'benchmark';

    const enriched = await enrichStarWithDataLink(starBase, {
      fetchPhotometry: config.channels.photometry,
      fetchSpectra: config.channels.spectra,
      fetchCompanions: config.channels.multipleSystems !== false,
      persistToStarCache: false,
    });

    const dspParams: DspParams = {
      detrendSigma: config.detrendSigma,
      detrendWindow: config.detrendWindow,
      blsMinPeriodDays: config.blsMinPeriodDays,
      blsMaxPeriodDays: config.blsMaxPeriodDays,
      channels: config.channels,
    };

    const dsp = runMultiModalDsp(enriched, dspParams);
    const rawNasaMatch = await crossMatchNasaExoplanetArchive(enriched.sourceId, enriched.ra, enriched.dec, {
      persistCache: false,
    });
    const nasaMatch = mergeGaiaCatalogHits(rawNasaMatch, enriched);
    dsp.detectedBodies = annotateBodiesWithCatalogMatches(dsp.detectedBodies, nasaMatch, enriched);
    const mlScore = predictWithActiveModel(dsp.featureVector);

    const noveltyStatus = deriveNoveltyStatus(dsp.primaryClass, nasaMatch, enriched);

    const combinedScore =
      mlScore !== null ? Number((dsp.dspAnomalyScore * 0.6 + mlScore * 100 * 0.4).toFixed(2)) : dsp.dspAnomalyScore;

    const isInteresting =
      nasaMatch.matched ||
      noveltyStatus === 'known_compact' ||
      dsp.multipleSystem.multiplicityOrder >= 3 ||
      (dsp.primaryClass !== 'quiet_star' &&
        (dsp.primaryClass !== 'eclipsing_binary' || combinedScore >= 55)) ||
      (mlScore !== null && mlScore >= 0.65);

    const shouldPersist = forcePersist || isInteresting;
    let candidateId = 0;

    if (shouldPersist) {
      saveCachedStar(enriched);
      saveCachedNasaMatch(enriched.sourceId, nasaMatch);
      candidateId = upsertCandidate({
        star: enriched,
        jobId,
        dsp,
        nasaMatch,
        mlScore,
        noveltyStatus,
      });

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
    }

    return {
      candidateId,
      persisted: shouldPersist,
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

        const activeMirror = getActiveTapMirrorLabel(job.config.release);
        this.emitEvent({
          type: 'batch_start',
          jobId,
          timestamp: new Date().toISOString(),
          message: `Querying ${activeMirror} for batch #${batchNumber} (${effectiveBatchSize} stars after cursor ${job.lastSourceId})...`,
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
          if (handle.abortRequested || !getScanJob(jobId)) break;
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

        if (handle.abortRequested || !getScanJob(jobId)) break;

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

        // Hydrate light curves/spectra in RAM only; boring quiet stars are discarded without touching disk
        await prefetchDataLinkBatch(batchStars, {
          fetchPhotometry: job.config.channels.photometry,
          fetchSpectra: job.config.channels.spectra,
          persistToStarCache: false,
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
            const storageNote = res.persisted ? '' : ' [discarded — quiet]';
            this.emitEvent({
              type: 'star_processed',
              jobId,
              timestamp: new Date().toISOString(),
              message: `Gaia ${star.sourceId} -> ${catsStr}${multNote} (score ${res.combinedScore.toFixed(1)}${res.nasaMatched ? ', NASA match' : ''})${storageNote}`,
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

          // Fast pacing when ESA DataLink is bypassed via CDN77 edge; polite delay when hitting live DataLink
          await new Promise((r) => setTimeout(r, isDataLinkCircuitOpen() ? 15 : 180));
        }

        if (handle.abortRequested || !getScanJob(jobId)) break;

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
      const rawNasaMatch = await crossMatchNasaExoplanetArchive(enriched.sourceId, enriched.ra, enriched.dec);
      const nasaMatch = mergeGaiaCatalogHits(rawNasaMatch, enriched);
      dsp.detectedBodies = annotateBodiesWithCatalogMatches(dsp.detectedBodies, nasaMatch, enriched);
      const mlScore = predictWithActiveModel(dsp.featureVector);
      const benchNovelty = deriveNoveltyStatus(dsp.primaryClass, nasaMatch, enriched);

      const candidateId = upsertCandidate({
        star: enriched,
        jobId: 'benchmark-calibration',
        dsp,
        nasaMatch,
        mlScore,
        noveltyStatus: benchNovelty,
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

  private seedProgress: MlSeedProgress = {
    active: false,
    stopRequested: false,
    phase: 'idle',
    detail: '',
    targetCount: 0,
    wave: 0,
    totalAdded: 0,
    positiveAdded: 0,
    negativeAdded: 0,
    skippedNoLightCurve: 0,
    completedShards: 0,
    totalShards: 0,
    matchedStars: 0,
    processedStars: 0,
    totalTasks: 0,
    startedAtMs: 0,
    elapsedSec: 0,
    lastError: null,
    lastSummary: null,
  };

  public getSeedProgress(): MlSeedProgress {
    return {
      ...this.seedProgress,
      elapsedSec:
        this.seedProgress.active && this.seedProgress.startedAtMs > 0
          ? Number(((Date.now() - this.seedProgress.startedAtMs) / 1000).toFixed(1))
          : this.seedProgress.elapsedSec,
    };
  }

  public stopSeedHarvest(): MlSeedProgress {
    if (this.seedProgress.active) {
      this.seedProgress.stopRequested = true;
      this.seedProgress.detail =
        'Stop requested — finishing current star and keeping all waves saved to SQLite...';
    }
    return this.getSeedProgress();
  }

  public startSeedLiveMlTrainingDataset(
    options:
      | 'standard'
      | 'expanded'
      | {
          mode?: 'standard' | 'expanded' | 'deep' | 'custom';
          targetCount?: number;
          replaceSeeded?: boolean;
          release?: GaiaRelease;
        } = 'expanded'
  ): MlSeedProgress {
    if (this.seedProgress.active) {
      throw new Error('A Gaia training harvest is already in progress. Stop it or wait for completion.');
    }

    const opts = typeof options === 'string' ? { mode: options } : options;
    const mode = opts.mode ?? 'expanded';
    const release: GaiaRelease = opts.release === 'gaiadr3' ? 'gaiadr3' : 'gaiadr4';
    const relTag = release === 'gaiadr4' ? 'DR4' : 'DR3';
    const defaultTotal = mode === 'standard' ? 120 : mode === 'deep' ? 2000 : 500;
    const targetTotal = Math.min(Math.max(Math.round(opts.targetCount ?? defaultTotal), 24), 25000);

    this.seedProgress = {
      active: true,
      stopRequested: false,
      phase: 'querying_catalogs',
      detail: `Initializing multi-wave Gaia ${relTag} harvest for ${targetTotal.toLocaleString()} stars (zero raw-cache bloat)...`,
      targetCount: targetTotal,
      wave: 0,
      totalAdded: 0,
      positiveAdded: 0,
      negativeAdded: 0,
      skippedNoLightCurve: 0,
      completedShards: 0,
      totalShards: 0,
      matchedStars: 0,
      processedStars: 0,
      totalTasks: targetTotal,
      startedAtMs: Date.now(),
      elapsedSec: 0,
      lastError: null,
      lastSummary: null,
    };

    void this.runSeedHarvestBackground({
      mode,
      targetCount: targetTotal,
      replaceSeeded: Boolean(opts.replaceSeeded),
      release,
    });

    return this.getSeedProgress();
  }

  public async seedLiveMlTrainingDataset(
    options:
      | 'standard'
      | 'expanded'
      | {
          mode?: 'standard' | 'expanded' | 'deep' | 'custom';
          targetCount?: number;
          replaceSeeded?: boolean;
          release?: GaiaRelease;
        } = 'expanded'
  ): Promise<NonNullable<MlSeedProgress['lastSummary']>> {
    const opts = typeof options === 'string' ? { mode: options } : options;
    const mode = opts.mode ?? 'expanded';
    const release: GaiaRelease = opts.release === 'gaiadr3' ? 'gaiadr3' : 'gaiadr4';
    const relTag = release === 'gaiadr4' ? 'DR4' : 'DR3';
    const defaultTotal = mode === 'standard' ? 120 : mode === 'deep' ? 2000 : 500;
    const targetTotal = Math.min(Math.max(Math.round(opts.targetCount ?? defaultTotal), 24), 25000);

    if (this.seedProgress.active) {
      throw new Error('A Gaia training harvest is already in progress. Stop it or wait for completion.');
    }

    this.seedProgress = {
      active: true,
      stopRequested: false,
      phase: 'querying_catalogs',
      detail: `Initializing multi-wave Gaia ${relTag} harvest for ${targetTotal.toLocaleString()} stars...`,
      targetCount: targetTotal,
      wave: 0,
      totalAdded: 0,
      positiveAdded: 0,
      negativeAdded: 0,
      skippedNoLightCurve: 0,
      completedShards: 0,
      totalShards: 0,
      matchedStars: 0,
      processedStars: 0,
      totalTasks: targetTotal,
      startedAtMs: Date.now(),
      elapsedSec: 0,
      lastError: null,
      lastSummary: null,
    };

    const summary = await this.runSeedHarvestBackground({
      mode,
      targetCount: targetTotal,
      replaceSeeded: Boolean(opts.replaceSeeded),
      release,
    });
    if (!summary) {
      throw new Error(this.seedProgress.lastError || 'Harvest ended without adding samples.');
    }
    return summary;
  }

  private async runSeedHarvestBackground(opts: {
    mode: 'standard' | 'expanded' | 'deep' | 'custom';
    targetCount: number;
    replaceSeeded: boolean;
    release: GaiaRelease;
  }): Promise<NonNullable<MlSeedProgress['lastSummary']> | null> {
    const targetTotal = opts.targetCount;
    const release: GaiaRelease = opts.release === 'gaiadr3' ? 'gaiadr3' : 'gaiadr4';
    const relTag = release === 'gaiadr4' ? 'DR4' : 'DR3';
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
      if (opts.replaceSeeded) {
        clearedCount = clearSeededMlTrainingSamples();
      }

      // Lightweight ID-only query (scales effortlessly to 25,000+ stored stars)
      const existingIds = listMlSampleSourceIds();

      // Core 8 ground-truth benchmarks (always prioritized on wave 1 if missing)
      const coreBenchmarks: Array<{
        sourceId: string;
        subCategory: string;
        provenance: string;
        bucket: 'confirmedPlanets' | 'compactBinaries';
        isMultiPlanet?: boolean;
      }> = [
        { sourceId: '5411736896952029568', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (WASP-19 b)', bucket: 'confirmedPlanets' },
        { sourceId: '4955371367334610048', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (WASP-18 b)', bucket: 'confirmedPlanets' },
        { sourceId: '1827242816201846144', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (HD 189733 b)', bucket: 'confirmedPlanets' },
        { sourceId: '2129256395211984000', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (HAT-P-7 b)', bucket: 'confirmedPlanets' },
        { sourceId: '637329067477530368', subCategory: 'rv_astrometric_planet', provenance: 'NASA Confirmed (HD 81040 b)', bucket: 'confirmedPlanets' },
        // Verified multi-planet benchmark systems (confirmed live in ESA Gaia DR3 LC / NSS + NASA Archive)
        { sourceId: '2413596935442139520', subCategory: 'confirmed_multi_planet', provenance: 'NASA Multi-Planet (K2-138 · 6 planets · resonant)', bucket: 'confirmedPlanets', isMultiPlanet: true },
        { sourceId: '2603090003484152064', subCategory: 'confirmed_multi_planet', provenance: 'NASA Multi-Planet (GJ 876 · 4 planets · Gaia NSS)', bucket: 'confirmedPlanets', isMultiPlanet: true },
        { sourceId: '1546352569189373952', subCategory: 'confirmed_multi_planet', provenance: 'NASA Multi-Planet (TOI-5624 · 5 planets · TTV)', bucket: 'confirmedPlanets', isMultiPlanet: true },
        { sourceId: '2078515170549178880', subCategory: 'confirmed_multi_planet', provenance: 'NASA Multi-Planet (Kepler-289 · 4 planets · TTV)', bucket: 'confirmedPlanets', isMultiPlanet: true },
        { sourceId: '2100243616248608896', subCategory: 'confirmed_multi_planet', provenance: 'NASA Multi-Planet (Kepler-30 · 3 planets · TTV)', bucket: 'confirmedPlanets', isMultiPlanet: true },
        { sourceId: '4373465352415301632', subCategory: 'compact_binary_bh', provenance: 'Confirmed Black Hole (Gaia BH1)', bucket: 'compactBinaries' },
        { sourceId: '5870569352746779008', subCategory: 'compact_binary_bh', provenance: 'Confirmed Black Hole (Gaia BH2)', bucket: 'compactBinaries' },
        { sourceId: '4318465066420528000', subCategory: 'compact_binary_bh', provenance: 'Confirmed Black Hole (Gaia BH3 · 33 M☉)', bucket: 'compactBinaries' },
      ];
      const coreById = new Map(coreBenchmarks.map((b) => [b.sourceId, b]));

      const seedErrors: string[] = [];
      const noteSeedError = (what: string, err: unknown): [] => {
        const msg = err instanceof Error ? err.message : String(err);
        seedErrors.push(`${what}: ${msg.slice(0, 160)}`);
        console.warn(`[gaia-seed] ${what} failed: ${msg}`);
        return [];
      };

      // Pre-fetch NASA Exoplanet Archive confirmed planets FIRST (interleaved multi-planet sy_pnum >= 2
      // + single-planet hosts, hydrated with live Gaia DR4/DR3 photometry & astrometry!)
      const nasaFetchLimit = Math.min(4000, Math.max(60, Math.round(targetTotal * 0.6)));
      this.seedProgress.detail = `Fetching confirmed single & multi-planet hosts from NASA Exoplanet Archive (up to ${nasaFetchLimit.toLocaleString()} hosts)...`;
      const nasaRawList = await fetchConfirmedPlanetGaiaIds(nasaFetchLimit).catch((err) =>
        noteSeedError('NASA confirmed list', err)
      );
      // Preserve multi/single interleaved order so every harvest wave includes verified multi-planet systems!
      const nasaSorted = nasaRawList.filter((item) => !existingIds.has(item.sourceId));
      const nasaMetaById = new Map(nasaSorted.map((item) => [item.sourceId, item]));
      let nasaCursorIdx = 0;

      // Per-catalog Gaia source_id cursors so consecutive waves march monotonically across the sky
      // without ever re-fetching or repeating already-scanned IDs
      const cursors = {
        vpt: '0',
        nssValidated: '0',
        nssSearch: '0',
        nssCompact: '0',
        eb: '0',
        rr: '0',
        rotMod: '0',
        ordBin: '0',
        quiet: '0',
      };
      const exhausted = {
        vpt: false,
        nssValidated: false,
        nssSearch: false,
        nssCompact: false,
        eb: false,
        rr: false,
        rotMod: false,
        ordBin: false,
        quiet: false,
      };

      let totalAdded = 0;
      let totalPositives = 0;
      let totalNegatives = 0;
      let totalWithLightCurve = 0;
      let totalSkippedNoLc = 0;
      const breakdown = {
        confirmedPlanets: 0,
        multiPlanetHosts: 0,
        compactBinaries: 0,
        eclipsingBinaries: 0,
        variableDecoys: 0,
        ordinaryBinaries: 0,
        quietControls: 0,
      };

      const maxWaves = Math.min(180, Math.ceil(targetTotal / 120) + 12);
      let emptyWaveStreak = 0;

      for (let wave = 1; wave <= maxWaves; wave++) {
        if (this.seedProgress.stopRequested || totalAdded >= targetTotal) break;

        this.seedProgress.wave = wave;
        const remainingTotal = targetTotal - totalAdded;
        // Adaptive wave size: 160-260 stars per wave keeps memory tiny and persists progress frequently
        const waveTarget = Math.min(Math.max(40, remainingTotal), targetTotal >= 1000 ? 260 : 180);

        // Balance each wave to keep overall positive/negative ratio right around 50/50
        const idealPosSoFar = Math.round((totalAdded + waveTarget) / 2);
        const wavePosTarget = Math.max(8, Math.min(waveTarget - 8, idealPosSoFar - totalPositives));
        const waveNegTarget = Math.max(8, waveTarget - wavePosTarget);

        this.seedProgress.phase = 'querying_catalogs';
        this.seedProgress.detail = `Wave ${wave}: pairing confirmed NASA/DR3 labels with Gaia ${relTag} catalogs (${totalAdded.toLocaleString()}/${targetTotal.toLocaleString()} harvested)...`;

        // Reserve primary positive budget for externally confirmed NASA Exoplanet Archive hosts first
        const remainingNasa = Math.max(0, nasaSorted.length - nasaCursorIdx);
        const plannedNasaPos = Math.min(remainingNasa, Math.round(wavePosTarget * 0.5));
        const supplementalPosTarget = Math.max(12, wavePosTarget - plannedNasaPos);

        const wantVpt = exhausted.vpt ? 0 : Math.max(6, Math.round(supplementalPosTarget * 0.28));
        const wantNssVal = exhausted.nssValidated ? 0 : Math.max(6, Math.round(supplementalPosTarget * 0.30));
        const wantNssSearch = exhausted.nssSearch ? 0 : Math.max(6, Math.round(supplementalPosTarget * 0.24));
        const wantNssCompact = exhausted.nssCompact ? 0 : Math.max(4, Math.round(supplementalPosTarget * 0.18));

        const wantEb = exhausted.eb ? 0 : Math.max(6, Math.round(waveNegTarget * 0.24));
        const wantRr = exhausted.rr ? 0 : Math.max(4, Math.round(waveNegTarget * 0.16));
        const wantRotMod = exhausted.rotMod ? 0 : Math.max(6, Math.round(waveNegTarget * 0.20));
        const wantOrdBin = exhausted.ordBin ? 0 : Math.max(8, Math.round(waveNegTarget * 0.22));
        const wantQuiet = exhausted.quiet ? 0 : Math.max(6, Math.round(waveNegTarget * 0.20));

        const queryPaged = async (
          key: keyof typeof cursors,
          want: number,
          sqlBuilder: (topN: number, cursor: string) => string,
          label: string
        ): Promise<string[]> => {
          if (want <= 0 || exhausted[key]) return [];
          const topN = Math.min(450, Math.max(want * 2 + 25, 60));
          const rows = await runGaiaTapQuery(sqlBuilder(topN, cursors[key])).catch((err) =>
            noteSeedError(label, err)
          );
          if (rows.length === 0) {
            exhausted[key] = true;
            return [];
          }
          const lastRowId = String(rows[rows.length - 1]?.source_id ?? '');
          if (lastRowId && /^\d+$/.test(lastRowId)) {
            cursors[key] = lastRowId;
          }
          if (rows.length < Math.min(topN, 15)) {
            exhausted[key] = true;
          }
          const picked: string[] = [];
          for (const r of rows) {
            const id = String(r.source_id ?? '');
            if (!id || existingIds.has(id)) continue;
            picked.push(id);
            if (picked.length >= want) break;
          }
          return picked;
        };

        const isDr4 = release === 'gaiadr4';
        const solCol = isDr4 ? 'solution_type' : 'nss_solution_type';

        const [
          vptPicked,
          nssValPicked,
          nssSearchPicked,
          nssCompactPicked,
          ebPicked,
          rrPicked,
          rotModPicked,
          ordBinPicked,
          quietPicked,
        ] = await Promise.all([
          queryPaged(
            'vpt',
            wantVpt,
            (topN, cur) =>
              isDr4
                ? `SELECT TOP ${topN} source_id FROM gaiadr4.vari_planetary_transit WHERE source_id > ${cur} ORDER BY source_id ASC`
                : `SELECT TOP ${topN} source_id FROM gaiadr3.vari_planetary_transit WHERE source_id > ${cur} AND num_in_transit >= 4 ORDER BY source_id ASC`,
            `${release}.vari_planetary_transit`
          ),
          queryPaged(
            'nssValidated',
            wantNssVal,
            (topN, cur) =>
              isDr4
                ? `SELECT TOP ${topN} source_id FROM gaiadr4.nss_masses WHERE source_id > ${cur} AND exoplanet_candidate_hrd_proba >= 0.85 ORDER BY source_id ASC`
                : `SELECT TOP ${topN} source_id FROM gaiadr3.nss_two_body_orbit WHERE source_id > ${cur} AND nss_solution_type = 'OrbitalTargetedSearchValidated' ORDER BY source_id ASC`,
            isDr4 ? 'gaiadr4.nss_masses_high_prob_exoplanets' : 'gaiadr3.nss_validated_planets'
          ),
          queryPaged(
            'nssSearch',
            wantNssSearch,
            (topN, cur) =>
              isDr4
                ? `SELECT TOP ${topN} source_id FROM gaiadr3.nss_two_body_orbit WHERE source_id > ${cur} AND nss_solution_type = 'OrbitalTargetedSearchValidated' ORDER BY source_id ASC`
                : `SELECT TOP ${topN} source_id FROM gaiadr3.nss_two_body_orbit WHERE source_id > ${cur} AND ((${solCol} IN ('OrbitalTargetedSearch', 'OrbitalTargetedSearchValidated', 'OrbitalAlternativeValidated')) OR (${solCol} = 'AstroSpectroSB1' AND semi_amplitude_primary BETWEEN 0.3 AND 9.0 AND period BETWEEN 15 AND 1200)) ORDER BY source_id ASC`,
            isDr4 ? 'gaiadr3.nss_validated_planets_for_dr4' : 'gaiadr3.nss_substellar_orbits'
          ),
          queryPaged(
            'nssCompact',
            wantNssCompact,
            (topN, cur) =>
              isDr4
                ? `SELECT TOP ${topN} source_id FROM gaiadr4.vari_compact_companion WHERE source_id > ${cur} AND mod_min_mass_ratio >= 1.5 ORDER BY source_id ASC`
                : `SELECT TOP ${topN} source_id FROM gaiadr3.nss_two_body_orbit WHERE source_id > ${cur} AND semi_amplitude_primary > 75 AND period BETWEEN 2 AND 800 ORDER BY source_id ASC`,
            isDr4 ? 'gaiadr4.vari_compact_companion' : 'gaiadr3.nss_compact_candidates'
          ),
          queryPaged(
            'eb',
            wantEb,
            (topN, cur) =>
              isDr4
                ? `SELECT TOP ${topN} source_id FROM gaiadr4.vari_eclipsing_binary WHERE source_id > ${cur} ORDER BY source_id ASC`
                : `SELECT TOP ${topN} source_id FROM gaiadr3.vari_eclipsing_binary WHERE source_id > ${cur} AND frequency BETWEEN 0.2 AND 3.0 ORDER BY source_id ASC`,
            `${release}.vari_eclipsing_binary`
          ),
          queryPaged(
            'rr',
            wantRr,
            (topN, cur) =>
              `SELECT TOP ${topN} source_id FROM ${release}.vari_rrlyrae WHERE source_id > ${cur} ORDER BY source_id ASC`,
            `${release}.vari_rrlyrae`
          ),
          queryPaged(
            'rotMod',
            wantRotMod,
            (topN, cur) =>
              isDr4
                ? `SELECT TOP ${topN} source_id FROM gaiadr4.vari_rotation_modulation WHERE source_id > ${cur} ORDER BY source_id ASC`
                : `SELECT TOP ${topN} source_id FROM gaiadr3.vari_rotation_modulation WHERE source_id > ${cur} AND best_rotation_period BETWEEN 1.2 AND 25 ORDER BY source_id ASC`,
            `${release}.vari_rotation_modulation`
          ),
          queryPaged(
            'ordBin',
            wantOrdBin,
            (topN, cur) =>
              `SELECT TOP ${topN} source_id FROM ${release}.nss_two_body_orbit WHERE source_id > ${cur} AND ${solCol} = 'SB1' AND semi_amplitude_primary BETWEEN 20 AND 65 AND period BETWEEN 5 AND 120 ORDER BY source_id ASC`,
            `${release}.ordinary_nss_binaries`
          ),
          queryPaged(
            'quiet',
            wantQuiet,
            (topN, cur) =>
              isDr4
                ? `SELECT TOP ${topN} source_id FROM gaiadr4.gaia_source WHERE source_id > ${cur} AND phot_variable_flag = 'NOT_AVAILABLE' AND ruwe < 1.15 AND phot_g_mean_mag BETWEEN 10.5 AND 15.5 ORDER BY source_id ASC`
                : `SELECT TOP ${topN} source_id FROM gaiadr3.gaia_source WHERE source_id > ${cur} AND has_epoch_photometry = 'true' AND phot_variable_flag = 'NOT_AVAILABLE' AND ruwe < 1.15 AND phot_g_mean_mag BETWEEN 10.5 AND 15.5 ORDER BY source_id ASC`,
            `${release}.quiet_controls`
          ),
        ]);

        if (this.seedProgress.stopRequested) break;

        const usedInWave = new Set<string>();
        const dedupeWave = (ids: string[]) => {
          const out: string[] = [];
          for (const id of ids) {
            if (usedInWave.has(id) || existingIds.has(id)) continue;
            usedInWave.add(id);
            out.push(id);
          }
          return out;
        };

        const coreWave = wave === 1
          ? coreBenchmarks.filter((b) => !existingIds.has(b.sourceId)).map((b) => b.sourceId)
          : [];
        for (const id of coreWave) usedInWave.add(id);

        // Prioritize externally confirmed NASA Exoplanet Archive hosts FIRST in every wave!
        const nasaPickedIds: string[] = [];
        const nasaQuota = Math.max(plannedNasaPos, wave === 1 ? 12 : 0);
        while (nasaCursorIdx < nasaSorted.length && nasaPickedIds.length < nasaQuota) {
          const item = nasaSorted[nasaCursorIdx++];
          if (usedInWave.has(item.sourceId) || existingIds.has(item.sourceId)) continue;
          usedInWave.add(item.sourceId);
          nasaPickedIds.push(item.sourceId);
        }

        const vptIdSet = new Set(dedupeWave(vptPicked));
        const nssValIdSet = new Set(dedupeWave(nssValPicked));
        const nssSearchIdSet = new Set(dedupeWave(nssSearchPicked));
        const nssCompactIdSet = new Set(dedupeWave(nssCompactPicked));

        // Top up any shortfall with additional NASA confirmed hosts if available
        const currentPosInWave =
          coreWave.length + nasaPickedIds.length + vptIdSet.size + nssValIdSet.size + nssSearchIdSet.size + nssCompactIdSet.size;
        const extraNasa = Math.max(0, wavePosTarget - currentPosInWave);
        while (nasaCursorIdx < nasaSorted.length && nasaPickedIds.length < nasaQuota + extraNasa) {
          const item = nasaSorted[nasaCursorIdx++];
          if (usedInWave.has(item.sourceId) || existingIds.has(item.sourceId)) continue;
          usedInWave.add(item.sourceId);
          nasaPickedIds.push(item.sourceId);
        }

        const ebIdSet = new Set(dedupeWave(ebPicked));
        const rrIdSet = new Set(dedupeWave(rrPicked));
        const rotModIdSet = new Set(dedupeWave(rotModPicked));
        const ordBinIdSet = new Set(dedupeWave(ordBinPicked));
        const quietIdSet = new Set(dedupeWave(quietPicked));

        const allWaveIds = [
          ...coreWave,
          ...nasaPickedIds,
          ...Array.from(vptIdSet),
          ...Array.from(nssValIdSet),
          ...Array.from(nssSearchIdSet),
          ...Array.from(nssCompactIdSet),
          ...Array.from(ebIdSet),
          ...Array.from(rrIdSet),
          ...Array.from(rotModIdSet),
          ...Array.from(ordBinIdSet),
          ...Array.from(quietIdSet),
        ];

        if (allWaveIds.length === 0) {
          emptyWaveStreak++;
          if (emptyWaveStreak >= 2) break;
          continue;
        }
        emptyWaveStreak = 0;

        this.seedProgress.phase = 'hydrating_metadata';
        this.seedProgress.detail = `Wave ${wave}: hydrating ${allWaveIds.length} confirmed & catalog stars with Gaia ${relTag} astrometry (${totalAdded.toLocaleString()}/${targetTotal.toLocaleString()} stored)...`;

        const hydratedStars: GaiaStarRecord[] = [];
        const lookupChunkSize = 60;
        const chunkPromises: Array<Promise<GaiaStarRecord[]>> = [];
        for (let i = 0; i < allWaveIds.length; i += lookupChunkSize) {
          const slice = allWaveIds.slice(i, i + lookupChunkSize);
          chunkPromises.push(
            fetchStarsBySourceIds(slice, release).catch((err) =>
              noteSeedError(`wave ${wave} lookup`, err)
            )
          );
        }
        const chunkResults = await Promise.all(chunkPromises);
        for (const batch of chunkResults) hydratedStars.push(...batch);

        if (this.seedProgress.stopRequested) break;

        interface SeedTask {
          star: GaiaStarRecord;
          label: 'planet_or_exotic' | 'false_positive_or_quiet';
          subCategory: string;
          provenance: string;
          orbitBased: boolean;
          isMultiPlanet?: boolean;
          bucket:
            | 'confirmedPlanets'
            | 'compactBinaries'
            | 'eclipsingBinaries'
            | 'variableDecoys'
            | 'ordinaryBinaries'
            | 'quietControls';
        }

        const tasks: SeedTask[] = [];
        const seenWave = new Set<string>();

        for (const star of hydratedStars) {
          if (seenWave.has(star.sourceId) || existingIds.has(star.sourceId)) continue;
          const core = coreById.get(star.sourceId);
          if (core) {
            seenWave.add(star.sourceId);
            const coreOrbitBased =
              core.subCategory === 'compact_binary_bh' ||
              core.subCategory === 'rv_astrometric_planet' ||
              (!star.hasEpochPhotometry && (star.nssOrbit !== null || (star.ruwe ?? 1) >= 1.3 || (star.rvAmplitudeRobustKmS ?? 0) >= 1.2));
            tasks.push({
              star,
              label: 'planet_or_exotic',
              subCategory: core.subCategory,
              provenance: core.provenance,
              orbitBased: coreOrbitBased,
              isMultiPlanet: core.isMultiPlanet,
              bucket: core.bucket,
            });
            continue;
          }

          const nasaMeta = nasaMetaById.get(star.sourceId);
          if (nasaMeta) {
            const isTransit = nasaMeta.discoveryMethod.toLowerCase().includes('transit');
            const isMulti = nasaMeta.planetCount >= 2;
            const hasGaiaOrbitSignal =
              star.nssOrbit !== null ||
              (star.dr4ExoplanetProba !== null && star.dr4ExoplanetProba !== undefined && star.dr4ExoplanetProba >= 0.5) ||
              (star.ruwe !== null && star.ruwe >= 1.35) ||
              (star.rvAmplitudeRobustKmS !== null && star.rvAmplitudeRobustKmS >= 1.5);
            // Keep confirmed transiting hosts with Gaia photometry, and confirmed RV/astrometric
            // or multi-planet hosts that exhibit a real Gaia orbital/RV/RUWE or photometric signature
            if (star.hasEpochPhotometry || hasGaiaOrbitSignal) {
              seenWave.add(star.sourceId);
              const ttvTag = nasaMeta.hasTtv ? ' · TTV' : '';
              tasks.push({
                star,
                label: 'planet_or_exotic',
                subCategory: isMulti
                  ? 'confirmed_multi_planet'
                  : isTransit
                    ? 'confirmed_transiting_planet'
                    : 'rv_astrometric_planet',
                provenance: isMulti
                  ? `NASA Multi-Planet (${nasaMeta.hostName} · ${nasaMeta.planetCount}p${ttvTag}) · ${relTag}`
                  : `NASA Confirmed (${nasaMeta.planetName}) · ${relTag}`,
                orbitBased: !star.hasEpochPhotometry,
                isMultiPlanet: isMulti,
                bucket: 'confirmedPlanets',
              });
              continue;
            }
          }

          if (vptIdSet.has(star.sourceId)) {
            seenWave.add(star.sourceId);
            tasks.push({
              star,
              label: 'planet_or_exotic',
              subCategory: 'gaia_vari_planetary_transit',
              provenance: `Gaia ${relTag} vari_planetary_transit`,
              orbitBased: false,
              bucket: 'confirmedPlanets',
            });
            continue;
          }

          if (nssValIdSet.has(star.sourceId) && (star.nssOrbit !== null || (star.dr4ExoplanetProba !== null && star.dr4ExoplanetProba !== undefined))) {
            seenWave.add(star.sourceId);
            tasks.push({
              star,
              label: 'planet_or_exotic',
              subCategory: 'rv_astrometric_planet',
              provenance: isDr4
                ? 'Gaia DR4 nss_masses High-Prob Exoplanet (P≥0.85)'
                : 'Gaia DR3 OrbitalTargetedSearchValidated',
              orbitBased: true,
              bucket: 'confirmedPlanets',
            });
            continue;
          }

          if (nssSearchIdSet.has(star.sourceId) && star.nssOrbit !== null) {
            seenWave.add(star.sourceId);
            tasks.push({
              star,
              label: 'planet_or_exotic',
              subCategory: 'rv_astrometric_planet',
              provenance: `Gaia ${relTag} ${star.nssOrbit.nssSolutionType}`,
              orbitBased: true,
              bucket: 'confirmedPlanets',
            });
            continue;
          }

          if (nssCompactIdSet.has(star.sourceId) && (star.nssOrbit !== null || star.dr4CompactMassRatio !== null)) {
            seenWave.add(star.sourceId);
            tasks.push({
              star,
              label: 'planet_or_exotic',
              subCategory: 'compact_binary_candidate',
              provenance: isDr4
                ? 'Gaia DR4 vari_compact_companion'
                : 'Gaia DR3 High-Amplitude NSS Dark Companion',
              orbitBased: true,
              bucket: 'compactBinaries',
            });
            continue;
          }

          if (ebIdSet.has(star.sourceId)) {
            seenWave.add(star.sourceId);
            tasks.push({
              star,
              label: 'false_positive_or_quiet',
              subCategory: 'eclipsing_binary',
              provenance: `Gaia ${relTag} vari_eclipsing_binary`,
              orbitBased: false,
              bucket: 'eclipsingBinaries',
            });
            continue;
          }

          if (rrIdSet.has(star.sourceId)) {
            seenWave.add(star.sourceId);
            tasks.push({
              star,
              label: 'false_positive_or_quiet',
              subCategory: 'variable_decoy_rr_lyrae',
              provenance: `Gaia ${relTag} Variable Decoy (RR Lyrae)`,
              orbitBased: false,
              bucket: 'variableDecoys',
            });
            continue;
          }

          if (rotModIdSet.has(star.sourceId)) {
            seenWave.add(star.sourceId);
            tasks.push({
              star,
              label: 'false_positive_or_quiet',
              subCategory: 'variable_decoy_rotmod',
              provenance: `Gaia ${relTag} Starspot Rotator (vari_rotation_modulation)`,
              orbitBased: false,
              bucket: 'variableDecoys',
            });
            continue;
          }

          if (ordBinIdSet.has(star.sourceId) && star.nssOrbit !== null) {
            seenWave.add(star.sourceId);
            tasks.push({
              star,
              label: 'false_positive_or_quiet',
              subCategory: 'ordinary_nss_binary',
              provenance: `Gaia ${relTag} Ordinary SB1 Binary (nss_two_body_orbit)`,
              orbitBased: true,
              bucket: 'ordinaryBinaries',
            });
            continue;
          }

          if (quietIdSet.has(star.sourceId)) {
            seenWave.add(star.sourceId);
            tasks.push({
              star,
              label: 'false_positive_or_quiet',
              subCategory: 'quiet_control_star',
              provenance: `Gaia ${relTag} Quiet Control (Constant Star)`,
              orbitBased: false,
              bucket: 'quietControls',
            });
          }
        }

        if (tasks.length === 0) continue;

        this.seedProgress.phase = 'downloading_photometry';
        this.seedProgress.completedShards = 0;
        this.seedProgress.totalShards = 0;
        this.seedProgress.matchedStars = 0;

        // Hydrate light curves in RAM ONLY (persistToStarCache: false -> 0 bytes written to gaia_stars!)
        const lcStars = tasks
          .filter((t) => !t.orbitBased && t.star.hasEpochPhotometry)
          .map((t) => t.star);

        if (lcStars.length > 0) {
          this.seedProgress.detail = `Wave ${wave}: streaming Gaia ${relTag} light curves in memory for ${lcStars.length} stars...`;
          await prefetchDataLinkBatch(lcStars, {
            fetchPhotometry: true,
            fetchSpectra: false,
            persistToStarCache: false,
            onProgress: (info) => {
              this.seedProgress.completedShards = info.completedShards;
              this.seedProgress.totalShards = info.totalShards;
              this.seedProgress.matchedStars = info.matchedStars;
              this.seedProgress.detail = `Wave ${wave}: ESA CDN77 shards ${info.completedShards}/${info.totalShards} (${info.matchedStars}/${info.totalStars} curves) · ${totalAdded.toLocaleString()}/${targetTotal.toLocaleString()} stored`;
            },
          });
        }

        if (this.seedProgress.stopRequested) break;

        this.seedProgress.phase = 'extracting_features';
        for (let i = 0; i < tasks.length; i++) {
          if (this.seedProgress.stopRequested || totalAdded >= targetTotal) break;
          const task = tasks[i];
          try {
            const enriched = task.orbitBased
              ? task.star
              : await enrichStarWithDataLink(task.star, {
                  fetchPhotometry: task.star.hasEpochPhotometry,
                  fetchSpectra: false,
                  fetchCompanions: false,
                  persistToStarCache: false,
                });

            if (!task.orbitBased && enriched.epochPhotometry.length < 12) {
              totalSkippedNoLc++;
              this.seedProgress.skippedNoLightCurve = totalSkippedNoLc;
              deleteSeededMlTrainingSample(task.star.sourceId);
              continue;
            }

            // Yield event loop cleanly so API polling & UI remain responsive
            await new Promise<void>((resolve) => setImmediate(resolve));
            const dsp = runMultiModalDsp(enriched, dspParams);
            // Store ONLY the compact 36-dim ML feature vector; drop raw light curve from RAM immediately
            upsertMlTrainingSample({
              sourceId: task.star.sourceId,
              label: task.label,
              subCategory: task.subCategory,
              provenance: task.provenance,
              features: dsp.featureVector,
            });
            enriched.epochPhotometry = [];
            existingIds.add(task.star.sourceId);

            totalAdded++;
            if (task.label === 'planet_or_exotic') totalPositives++;
            else totalNegatives++;
            if (!task.orbitBased) totalWithLightCurve++;
            breakdown[task.bucket]++;
            if (task.isMultiPlanet) breakdown.multiPlanetHosts++;

            this.seedProgress.totalAdded = totalAdded;
            this.seedProgress.positiveAdded = totalPositives;
            this.seedProgress.negativeAdded = totalNegatives;
          } catch {
            // Skip individual transient error cleanly
          } finally {
            this.seedProgress.processedStars++;
            this.seedProgress.detail = `Wave ${wave}: extracted ${totalAdded.toLocaleString()}/${targetTotal.toLocaleString()} stars (+${totalPositives.toLocaleString()} / -${totalNegatives.toLocaleString()})`;
          }
        }
      }

      if (totalAdded === 0 && !this.seedProgress.stopRequested) {
        const tapError = getLastTapError();
        if (tapError) seedErrors.push(`star lookup: ${tapError.slice(0, 160)}`);
        const errMsg =
          seedErrors.length > 0
            ? `ESA Gaia Archive returned no new training stars. Errors: ${seedErrors.slice(0, 3).join(' | ')}`
            : 'No new unseen training stars found in this range.';
        this.seedProgress.lastError = errMsg;
        return null;
      }

      const summary = {
        addedCount: totalAdded,
        positiveCount: totalPositives,
        negativeCount: totalNegatives,
        withLightCurveCount: totalWithLightCurve,
        skippedNoLightCurveCount: totalSkippedNoLc,
        clearedCount,
        stoppedEarly: this.seedProgress.stopRequested,
        breakdown,
      };
      this.seedProgress.lastSummary = summary;
      this.seedProgress.detail = this.seedProgress.stopRequested
        ? `Harvest stopped cleanly after ${totalAdded.toLocaleString()} stars saved to SQLite.`
        : `Completed harvest of ${totalAdded.toLocaleString()} real Gaia ${relTag} stars (+${totalPositives.toLocaleString()} / -${totalNegatives.toLocaleString()}).`;
      return summary;
    } catch (err) {
      this.seedProgress.lastError = err instanceof Error ? err.message : String(err);
      return null;
    } finally {
      this.seedProgress.elapsedSec =
        this.seedProgress.startedAtMs > 0
          ? Number(((Date.now() - this.seedProgress.startedAtMs) / 1000).toFixed(1))
          : 0;
      this.seedProgress.active = false;
      this.seedProgress.stopRequested = false;
      this.seedProgress.phase = 'idle';
    }
  }
}

export const scanOrchestrator = new ScanOrchestrator();

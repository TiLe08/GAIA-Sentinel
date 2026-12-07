import { EventEmitter } from 'events';
import {
  createScanJob,
  getCandidateDetail,
  getScanJob,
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
import { ensureStorageHeadroom } from './storage.ts';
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

        // Disk guard: clean up if space is short, and pause (instead of filling the drive) if it still is.
        const storageBlock = await ensureStorageHeadroom();
        if (storageBlock) {
          job.status = 'paused';
          job.lastError = storageBlock;
          saveScanJobState(job);
          this.emitEvent({
            type: 'error',
            jobId,
            timestamp: new Date().toISOString(),
            message: storageBlock,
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
        jobId: runId,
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
        passed = (dsp.primaryClass === 'transit_planet' || nasaMatch.matched) && (periodErrPct === null || periodErrPct < 12 || nasaMatch.matched);
        note = nasaMatch.matched
          ? `Recovered ${dsp.primaryClass.replace(/_/g, ' ')} & cross-matched NASA ${nasaMatch.planetName}.`
          : `Recovered ${dsp.primaryClass.replace(/_/g, ' ')} (SNR ${dsp.blsSnr.toFixed(1)}).`;
      } else if (spec.expectedCategory === 'known_compact_binary') {
        passed = dsp.primaryClass === 'compact_binary' || dsp.binaryVetting.compactObjectCandidate;
        note = `Derived dark companion M2 >= ${dsp.physicalEstimates.companionMinMassSolar?.toFixed(2) ?? 'N/A'} M_sun via Gaia NSS astrometric orbit.`;
      } else if (spec.expectedCategory === 'known_rv_or_nss_orbit') {
        passed = dsp.primaryClass === 'rv_astrometric_planet' || nasaMatch.matched;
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
        jobId: runId,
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

  public async seedLiveMlTrainingDataset(mode: 'standard' | 'expanded' = 'expanded'): Promise<{
    addedCount: number;
    positiveCount: number;
    negativeCount: number;
    withLightCurveCount: number;
    skippedNoLightCurveCount: number;
    breakdown: {
      confirmedPlanets: number;
      compactBinaries: number;
      eclipsingBinaries: number;
      variableDecoys: number;
      quietControls: number;
    };
  }> {
    const dspParams: DspParams = {
      detrendSigma: 3.5,
      detrendWindow: 35,
      blsMinPeriodDays: 0.4,
      blsMaxPeriodDays: 20,
      channels: {
        photometry: true,
        rvAndOrbits: true,
        spectra: true,
        compactBinaries: true,
        multipleSystems: false,
      },
    };

    const isExpanded = mode === 'expanded';
    const targetEbCount = isExpanded ? 12 : 5;
    const targetVarCount = isExpanded ? 10 : 4;
    const targetQuietCount = isExpanded ? 10 : 5;
    const targetVptCount = isExpanded ? 14 : 5;
    const targetNasaCount = isExpanded ? 18 : 6;

    // 1. Core ground-truth positive benchmarks (confirmed transiting planets, RV/NSS planet, Gaia BH1 & BH2)
    const coreBenchmarks: Array<{
      sourceId: string;
      subCategory: string;
      provenance: string;
      bucket: 'confirmedPlanets' | 'compactBinaries';
    }> = [
      { sourceId: '5411736896952029568', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (WASP-19 b)', bucket: 'confirmedPlanets' },
      { sourceId: '4955371367334610048', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (WASP-18 b)', bucket: 'confirmedPlanets' },
      { sourceId: '2098964849867337856', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (TrES-1 b)', bucket: 'confirmedPlanets' },
      { sourceId: '1827242816201846144', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (HD 189733 b)', bucket: 'confirmedPlanets' },
      { sourceId: '2129256395211984000', subCategory: 'confirmed_transiting_planet', provenance: 'NASA Confirmed (HAT-P-7 b)', bucket: 'confirmedPlanets' },
      { sourceId: '3822101134263286400', subCategory: 'rv_astrometric_planet', provenance: 'NASA Confirmed (HD 81040 b)', bucket: 'confirmedPlanets' },
      { sourceId: '4373465352415301632', subCategory: 'compact_binary_bh', provenance: 'Gaia DR3 BH1 (Black Hole)', bucket: 'compactBinaries' },
      { sourceId: '5870569352746779008', subCategory: 'compact_binary_bh', provenance: 'Gaia DR3 BH2 (Black Hole)', bucket: 'compactBinaries' },
    ];

    // 2. Fetch lightweight ID lists (NASA in parallel with fast no-join ESA TAP ID queries)
    // Remember why each Gaia/NASA request failed instead of silently treating it as "no stars"
    const seedErrors: string[] = [];
    const noteSeedError = (what: string, err: unknown): [] => {
      const msg = err instanceof Error ? err.message : String(err);
      seedErrors.push(`${what}: ${msg.slice(0, 200)}`);
      console.warn(`[gaia-seed] ${what} failed: ${msg}`);
      return [];
    };
    const nasaPromise = fetchConfirmedPlanetGaiaIds(targetNasaCount).catch((err) => noteSeedError('NASA list', err));
    const vptRows = await runGaiaTapQuery(
      `SELECT TOP ${targetVptCount} source_id FROM gaiadr3.vari_planetary_transit WHERE num_in_transit >= 4`
    ).catch((err) => noteSeedError('vari_planetary_transit', err));
    const ebRows = await runGaiaTapQuery(
      `SELECT TOP ${targetEbCount} source_id FROM gaiadr3.vari_eclipsing_binary WHERE frequency BETWEEN 0.3 AND 2.5`
    ).catch((err) => noteSeedError('vari_eclipsing_binary', err));
    const rrRows = await runGaiaTapQuery(
      `SELECT TOP ${targetVarCount} source_id FROM gaiadr3.vari_rrlyrae`
    ).catch((err) => noteSeedError('vari_rrlyrae', err));
    const quietRows = await runGaiaTapQuery(`
      SELECT TOP ${targetQuietCount} source_id
      FROM gaiadr3.gaia_source
      WHERE source_id BETWEEN 4000000000000000000 AND 4002000000000000000
        AND has_epoch_photometry = 'True'
        AND phot_g_mean_mag BETWEEN 10.2 AND 13.2
        AND ruwe < 1.08
        AND phot_variable_flag = 'NOT_AVAILABLE'
    `).catch((err) => noteSeedError('quiet controls', err));

    const nasaConfirmedList = await nasaPromise;
    const coreIdSet = new Set(coreBenchmarks.map((b) => b.sourceId));
    const nasaMetaById = new Map(nasaConfirmedList.map((item) => [item.sourceId, item]));
    const vptIdSet = new Set(vptRows.map((r) => String(r.source_id)));
    const ebIdSet = new Set(ebRows.map((r) => String(r.source_id)));
    const rrIdSet = new Set(rrRows.map((r) => String(r.source_id)));
    const quietIdSet = new Set(quietRows.map((r) => String(r.source_id)));

    const allTargetIds = [
      ...coreBenchmarks.map((b) => b.sourceId),
      ...nasaConfirmedList.map((item) => item.sourceId).filter((id) => !coreIdSet.has(id)),
      ...Array.from(vptIdSet),
      ...Array.from(ebIdSet),
      ...Array.from(rrIdSet),
      ...Array.from(quietIdSet),
    ];

    const hydratedStars = await fetchStarsBySourceIds(allTargetIds, 'gaiadr3').catch((err) =>
      noteSeedError('star lookup', err)
    );

    interface SeedTask {
      star: GaiaStarRecord;
      label: 'planet_or_exotic' | 'false_positive_or_quiet';
      subCategory: string;
      provenance: string;
      fetchSpectra: boolean;
      bucket: 'confirmedPlanets' | 'compactBinaries' | 'eclipsingBinaries' | 'variableDecoys' | 'quietControls';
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
          fetchSpectra: true,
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
          fetchSpectra: false,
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
          fetchSpectra: false,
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
          fetchSpectra: false,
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
          fetchSpectra: false,
          bucket: 'variableDecoys',
        });
        continue;
      }

      if (quietIdSet.has(star.sourceId)) {
        seenIds.add(star.sourceId);
        tasks.push({
          star,
          label: 'false_positive_or_quiet',
          subCategory: 'quiet_control_star',
          provenance: 'Gaia DR3 Quiet Control',
          fetchSpectra: false,
          bucket: 'quietControls',
        });
      }
    }

    if (tasks.length === 0) {
      const tapError = getLastTapError();
      if (tapError) seedErrors.push(`star lookup: ${tapError.slice(0, 200)}`);
      throw new Error(
        seedErrors.length > 0
          ? `ESA Gaia Archive returned no training stars. Errors: ${seedErrors.join(' | ')}`
          : 'ESA Gaia Archive returned no training stars (service may be temporarily busy). Please retry in a moment.'
      );
    }

    // Batch-download light curves for every training star (and spectra for the core
    // benchmarks) before the per-star loop, so ESA gets a handful of requests, not hundreds.
    await prefetchDataLinkBatch(
      tasks.map((t) => t.star),
      { fetchPhotometry: true, fetchSpectra: false }
    );
    await prefetchDataLinkBatch(
      tasks.filter((t) => t.fetchSpectra).map((t) => t.star),
      { fetchPhotometry: false, fetchSpectra: true }
    );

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
      quietControls: 0,
    };

    // Polite bounded concurrency (2 parallel ESA DataLink requests) to stay cleanly within ESA rate limits
    const concurrency = 2;
    let idx = 0;
    const worker = async () => {
      while (idx < tasks.length) {
        const myIdx = idx++;
        const task = tasks[myIdx];
        try {
          const enriched = await enrichStarWithDataLink(task.star, {
            fetchPhotometry: true,
            fetchSpectra: task.fetchSpectra,
            fetchCompanions: false,
          });
          // A star that should have a light curve but whose download failed would teach the
          // model that "no data" looks like this class. Leave it out rather than poison training.
          // (Black-hole and astrometric-planet examples are recognised from their orbit, not photometry.)
          const orbitBased = task.subCategory === 'compact_binary_bh' || task.subCategory === 'rv_astrometric_planet';
          if (!orbitBased && enriched.hasEpochPhotometry && enriched.epochPhotometry.length < 12) {
            skippedNoLightCurve++;
            // Also drop an older copy of this sample that was saved with an empty light curve
            deleteSeededMlTrainingSample(task.star.sourceId);
            continue;
          }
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
          // Skip individual transient DataLink timeout without aborting the seed batch
        }
        await new Promise((r) => setTimeout(r, 80));
      }
    };

    await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, tasks.length)) }, () => worker()));

    return {
      addedCount: added,
      positiveCount: positives,
      negativeCount: negatives,
      withLightCurveCount: withLightCurve,
      skippedNoLightCurveCount: skippedNoLightCurve,
      breakdown,
    };
  }
}

export const scanOrchestrator = new ScanOrchestrator();

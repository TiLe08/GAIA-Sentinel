// Builds a compact, self-contained Calibration & Diagnostics Report JSON
// capturing archive mirror health, live benchmark recovery, neural ML metrics,
// candidate distributions, scan job outcomes, and optional live self-test probes.
import {
  getActiveMlModel,
  getCachedStarCoverage,
  getDashboardStats,
  listBenchmarkRuns,
  listCandidates,
  listJobCheckpoints,
  listMlModels,
  listMlTrainingSamples,
  listScanJobs,
} from './db.ts';
import { ML_FEATURE_NAMES } from './dspEngine.ts';
import { getArchiveTransportStatus, getLastTapError } from './gaiaClient.ts';
import { runGaiaSelfTest, SELF_TEST_VERSION } from './selfTest.ts';
import type { CandidateSummary } from '../shared/types.ts';

function compactCandidate(c: CandidateSummary) {
  return {
    id: c.id,
    sourceId: c.sourceId,
    release: c.release,
    primaryClass: c.primaryClass,
    detectedCategories: c.detectedCategories,
    multiplicityOrder: c.multiplicityOrder,
    multiplicityLabel: c.multiplicityLabel,
    noveltyStatus: c.noveltyStatus,
    triageStatus: c.triageStatus,
    combinedScore: c.combinedScore,
    dspScore: c.dspScore,
    mlScore: c.mlScore,
    blsSnr: c.blsSnr,
    orbitalPeriodDays: c.orbitalPeriodDays,
    transitDepthPpm: c.transitDepthPpm,
    planetRadiusEarth: c.planetRadiusEarth,
    companionMinMassSolar: c.companionMinMassSolar,
    photGMeanMag: c.photGMeanMag,
    teffK: c.teffK,
    distancePc: c.distancePc,
    nasaPlanetName: c.nasaPlanetName,
    summaryHypothesis: c.summaryHypothesis,
    userNotes: c.userNotes || undefined,
  };
}

export async function buildCalibrationReport(options?: {
  includeSelfTest?: boolean;
}): Promise<Record<string, unknown>> {
  const includeSelfTest = options?.includeSelfTest !== false;

  const liveSelfTest = includeSelfTest ? await runGaiaSelfTest() : null;

  const stats = getDashboardStats();
  const cachedStarCoverage = getCachedStarCoverage();
  const benchmarkRuns = listBenchmarkRuns();
  const mlSamples = listMlTrainingSamples();
  const activeMl = getActiveMlModel();
  const allMlModels = listMlModels();
  const scanJobs = listScanJobs().slice(0, 10);
  const allCandidates = listCandidates({ limit: 1000, sortBy: 'score' });

  // ML dataset distribution
  const samplesByLabel: Record<string, number> = {};
  const samplesBySubCategory: Record<string, number> = {};
  const samplesByProvenance: Record<string, number> = {};
  for (const s of mlSamples) {
    samplesByLabel[s.label] = (samplesByLabel[s.label] ?? 0) + 1;
    samplesBySubCategory[s.subCategory] = (samplesBySubCategory[s.subCategory] ?? 0) + 1;
    samplesByProvenance[s.provenance] = (samplesByProvenance[s.provenance] ?? 0) + 1;
  }

  // Candidate distributions
  const byPrimaryClass: Record<
    string,
    { count: number; avgDspScore: number; avgMlScore: number | null }
  > = {};
  const classAgg = new Map<
    string,
    { count: number; dspSum: number; mlSum: number; mlCount: number }
  >();
  const byNoveltyStatus: Record<string, number> = {};
  const byTriageStatus: Record<string, number> = {};
  const byMultiplicityOrder: Record<string, number> = {};

  for (const c of allCandidates) {
    const agg = classAgg.get(c.primaryClass) ?? { count: 0, dspSum: 0, mlSum: 0, mlCount: 0 };
    agg.count++;
    agg.dspSum += c.dspScore;
    if (c.mlScore !== null && Number.isFinite(c.mlScore)) {
      agg.mlSum += c.mlScore;
      agg.mlCount++;
    }
    classAgg.set(c.primaryClass, agg);

    byNoveltyStatus[c.noveltyStatus] = (byNoveltyStatus[c.noveltyStatus] ?? 0) + 1;
    byTriageStatus[c.triageStatus] = (byTriageStatus[c.triageStatus] ?? 0) + 1;
    const mKey = String(c.multiplicityOrder);
    byMultiplicityOrder[mKey] = (byMultiplicityOrder[mKey] ?? 0) + 1;
  }

  for (const [cls, agg] of classAgg.entries()) {
    byPrimaryClass[cls] = {
      count: agg.count,
      avgDspScore: Number((agg.dspSum / agg.count).toFixed(2)),
      avgMlScore: agg.mlCount > 0 ? Number((agg.mlSum / agg.mlCount).toFixed(4)) : null,
    };
  }

  // Recent scan jobs + latest checkpoints with error tracking
  const scanJobsSummary = scanJobs.map((job) => {
    const cps = listJobCheckpoints(job.id);
    const errors = cps
      .filter((cp) => cp.errorMessage)
      .slice(-5)
      .map((cp) => ({ batchIndex: cp.batchIndex, error: cp.errorMessage, at: cp.createdAt }));
    return {
      id: job.id,
      name: job.config.name,
      status: job.status,
      release: job.config.release,
      cohort: job.config.cohort,
      channels: job.config.channels,
      blsRangeDays: [job.config.blsMinPeriodDays, job.config.blsMaxPeriodDays],
      detrend: { sigma: job.config.detrendSigma, window: job.config.detrendWindow },
      processedCount: job.processedCount,
      maxStars: job.config.maxStars,
      anomaliesFound: job.anomaliesFound,
      knownMatches: job.knownMatches,
      failedCount: job.failedCount,
      lastError: job.lastError,
      checkpointCount: cps.length,
      recentCheckpointErrors: errors,
      createdAt: job.createdAt,
      updatedAt: job.updatedAt,
    };
  });

  const reviewedCandidates = allCandidates
    .filter((c) => c.triageStatus !== 'unreviewed' || (c.userNotes && c.userNotes.trim().length > 0))
    .slice(0, 20)
    .map(compactCandidate);

  const activeModelCompact = activeMl?.record
    ? {
        ...activeMl.record,
        metrics: {
          ...activeMl.record.metrics,
          finalLoss:
            activeMl.record.metrics.lossHistory.length > 0
              ? activeMl.record.metrics.lossHistory[activeMl.record.metrics.lossHistory.length - 1]
              : null,
          lossHistory: undefined,
        },
      }
    : null;

  return {
    meta: {
      reportSchema: 'gaia-sentinel-calibration-report/v1',
      generatedAt: new Date().toISOString(),
      appVersion: SELF_TEST_VERSION,
      nodeVersion: process.version,
      platform: `${process.platform}/${process.arch}`,
      includesLiveSelfTest: includeSelfTest,
    },
    archiveHealth: {
      transport: getArchiveTransportStatus(),
      lastTapError: getLastTapError(),
      liveSelfTest,
    },
    databaseSummary: {
      totalCachedStars: stats.totalCachedStars,
      totalCandidates: stats.totalCandidates,
      novelAnomalies: stats.novelAnomalies,
      knownPlanetsMatched: stats.knownPlanetsMatched,
      compactBinaryCandidates: stats.compactBinaryCandidates,
      multipleSystemsFound: stats.multipleSystemsFound,
      maxMultiplicityOrder: stats.maxMultiplicityOrder,
      watchlistCount: stats.watchlistCount,
      activeJobs: stats.activeJobs,
      cachedStarCoverage,
    },
    benchmarkCalibration: {
      totalRuns: benchmarkRuns.length,
      latestRun: benchmarkRuns[0] ?? null,
      history: benchmarkRuns.slice(0, 5).map((r) => ({
        id: r.id,
        createdAt: r.createdAt,
        passedCount: r.passedCount,
        totalTargets: r.totalTargets,
        recoveryRatePercent: r.recoveryRatePercent,
      })),
    },
    mlCalibration: {
      featureCount: ML_FEATURE_NAMES.length,
      featureNames: ML_FEATURE_NAMES,
      datasetSummary: {
        totalSamples: mlSamples.length,
        byLabel: samplesByLabel,
        bySubCategory: samplesBySubCategory,
        byProvenance: samplesByProvenance,
      },
      activeModel: activeModelCompact,
      recentModels: allMlModels.slice(0, 5).map((m) => ({
        id: m.id,
        name: m.name,
        architecture: m.architecture,
        sampleCount: m.sampleCount,
        epochs: m.epochs,
        learningRate: m.learningRate,
        active: m.active,
        accuracy: m.metrics.accuracy,
        precision: m.metrics.precision,
        recall: m.metrics.recall,
        f1: m.metrics.f1,
        rocAuc: m.metrics.rocAuc ?? null,
        createdAt: m.createdAt,
      })),
    },
    scanJobsSummary,
    candidateDistribution: {
      totalExported: allCandidates.length,
      byPrimaryClass,
      byNoveltyStatus,
      byTriageStatus,
      byMultiplicityOrder,
      topCandidates: allCandidates.slice(0, 15).map(compactCandidate),
      reviewedCandidates,
    },
  };
}

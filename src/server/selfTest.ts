// One-click self-test for the Gaia data path. Open http://localhost:3000/api/self-test
// and paste the result when reporting a problem. It checks, step by step:
//   1. that the ESA Gaia TAP service answers at all,
//   2. that the full star lookup (with NSS orbit / transit joins) works,
//   3. that a light curve can be downloaded through DataLink and parsed,
//   4. what the detector makes of two known benchmark stars.
// Nothing is written to the database and the local star cache is bypassed.
import { runMultiModalDsp, type DspParams } from './dspEngine.ts';
import {
  fetchDataLinkCsvDetailed,
  fetchStarsBySourceIds,
  getArchiveTransportStatus,
  getLastTapError,
  parseEpochPhotometryRows,
  runGaiaTapQuery,
} from './gaiaClient.ts';
import type { GaiaStarRecord } from '../shared/types.ts';

export const SELF_TEST_VERSION = '2026-12-08a';

const WASP19 = '5411736896952029568';
const GAIA_BH1 = '4373465352415301632';

async function timed<T>(fn: () => Promise<T>): Promise<{ ok: boolean; ms: number; value?: T; error?: string }> {
  const t0 = Date.now();
  try {
    const value = await fn();
    return { ok: true, ms: Date.now() - t0, value };
  } catch (err) {
    return { ok: false, ms: Date.now() - t0, error: err instanceof Error ? err.message : String(err) };
  }
}

const dspParams: DspParams = {
  detrendSigma: 3.5,
  detrendWindow: 35,
  blsMinPeriodDays: 0.4,
  blsMaxPeriodDays: 15,
  channels: { photometry: true, rvAndOrbits: true, spectra: false, compactBinaries: true, multipleSystems: false },
};

function summarizeStar(star: GaiaStarRecord) {
  return {
    sourceId: star.sourceId,
    gMag: star.photGMeanMag,
    parallaxMas: star.parallaxMas,
    ruwe: star.ruwe,
    massSolar: star.massSolar,
    hasEpochPhotometry: star.hasEpochPhotometry,
    hasXpSampled: star.hasXpSampled,
    nssOrbit: star.nssOrbit,
    gaiaTransitHint: star.gaiaTransitHint,
  };
}

export async function runGaiaSelfTest() {
  const report: Record<string, unknown> = {
    version: SELF_TEST_VERSION,
    node: process.version,
    time: new Date().toISOString(),
  };

  // 1. Bare DR3 TAP ping + DR4 ARI mirror ping
  report.tapPing = await timed(() => runGaiaTapQuery('SELECT TOP 1 source_id FROM gaiadr3.gaia_source'));
  report.dr4TapPing = await timed(() => runGaiaTapQuery('SELECT TOP 1 source_id FROM gaiadr4.gaia_source'));

  // 2. Full lookup used by the scanner and benchmark
  const lookup = await timed(() => fetchStarsBySourceIds([WASP19, GAIA_BH1], 'gaiadr3', { bypassCache: true }));
  const stars = lookup.value ?? [];
  report.starLookup = {
    ok: lookup.ok && stars.length === 2,
    ms: lookup.ms,
    error:
      lookup.error ??
      (stars.length < 2
        ? `only ${stars.length} of 2 stars returned. Last Gaia error: ${getLastTapError() ?? 'none'}`
        : undefined),
    stars: stars.map(summarizeStar),
  };

  // 3. Epoch Photometry & XP Sampled Spectrum downloads for WASP-19 (DataLink -> CDN77 failover)
  const dl = await timed(() => fetchDataLinkCsvDetailed(WASP19, 'gaiadr3', 'EPOCH_PHOTOMETRY'));
  const points = dl.value ? parseEpochPhotometryRows(dl.value.rows) : [];
  report.lightCurveDownload = {
    ok: points.length > 0,
    ms: dl.ms,
    error: dl.error,
    csvRows: dl.value?.rows.length ?? 0,
    parsedPoints: points.length,
    gBandPoints: points.filter((p) => p.band === 'G').length,
    attempts: dl.value?.attempts ?? [],
  };

  const xp = await timed(() => fetchDataLinkCsvDetailed(WASP19, 'gaiadr3', 'XP_SAMPLED'));
  const xpRows = xp.value?.rows ?? [];
  report.xpSpectrumDownload = {
    ok: xpRows.length > 0,
    ms: xp.ms,
    error: xp.error,
    csvRows: xpRows.length,
    attempts: xp.value?.attempts ?? [],
  };

  // 4. Detector on the two known stars
  const detections: Record<string, unknown> = {};
  for (const star of stars) {
    const withLc = star.sourceId === WASP19 ? { ...star, epochPhotometry: points } : star;
    const dsp = runMultiModalDsp(withLc, dspParams);
    detections[
      star.sourceId === WASP19
        ? 'WASP-19 b (expect transit_planet, P=0.789 d)'
        : 'Gaia BH1 (expect compact_binary)'
    ] = {
      primaryClass: dsp.primaryClass,
      detectedCategories: dsp.detectedCategories,
      dspScore: dsp.dspAnomalyScore,
      blsSnr: dsp.blsSnr,
      blsPeriodDays: dsp.blsPeriodDays,
      blsDepthPpm: dsp.blsDepthPpm,
      oddEvenDepthSigma: dsp.binaryVetting.oddEvenDepthSigma,
      vShapeRatio: dsp.binaryVetting.vShapeRatio,
      planetRadiusEarth: dsp.physicalEstimates.planetRadiusEarth,
      companionMinMassSolar: dsp.physicalEstimates.companionMinMassSolar,
      vetting: dsp.binaryVetting.verdict,
      notes: dsp.binaryVetting.notes,
      summaryHypothesis: dsp.summaryHypothesis,
    };
  }
  report.detector = detections;
  report.archiveTransport = getArchiveTransportStatus();
  return report;
}

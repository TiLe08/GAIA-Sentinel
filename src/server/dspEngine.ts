import type {
  AnomalyClass,
  BinaryVettingMetrics,
  BodyDetectionMechanism,
  DetectedPlanetaryBody,
  DetrendedPoint,
  DspAnalysisResult,
  GaiaStarRecord,
  MultipleSystemAnalysis,
  NssOrbitData,
  PeriodogramPeak,
  PhotometryPoint,
  PhysicalEstimates,
  SpectralAnalysisResult,
  SpectrumPoint,
  StellarCompanionComponent,
  TtvAnalysisResult,
} from '../shared/types.ts';
import { isExpectedPhotosphericAbsorption } from '../shared/astro.ts';

export interface DspParams {
  detrendSigma: number;
  detrendWindow: number;
  blsMinPeriodDays: number;
  blsMaxPeriodDays: number;
  channels: {
    photometry: boolean;
    rvAndOrbits: boolean;
    spectra: boolean;
    compactBinaries: boolean;
    multipleSystems?: boolean;
  };
}

export const ML_FEATURE_NAMES: string[] = [
  'BLS Transit SNR',
  'Transit Depth (log ppm)',
  'Orbital Period (log d)',
  'V-Shape Ratio',
  'Odd-Even Depth Sigma',
  'Secondary Eclipse SNR',
  'Lomb-Scargle Power',
  'Aperiodic Dip Score',
  'Dip Asymmetry Index',
  'RUWE Astrometric Excess',
  'RV Scatter Ratio',
  'Dark Companion Mass (log Msun)',
  'Binary Mass Function',
  'Spectral Max Residual Sigma',
  'Infrared Excess Index',
  'Stellar Radius (Rsun)',
  'Fold Bin 1 (Pre-Ingress)',
  'Fold Bin 2 (Ingress)',
  'Fold Bin 3 (Center Left)',
  'Fold Bin 4 (Transit Core)',
  'Fold Bin 5 (Transit Core)',
  'Fold Bin 6 (Center Right)',
  'Fold Bin 7 (Egress)',
  'Fold Bin 8 (Post-Egress)',
  'Light-Curve RMS (log ppm)',
  'Light-Curve Flux Skewness',
  'BLS / Lomb-Scargle Ratio',
  'NSS Semi-Amplitude K (log km/s)',
  'NSS Orbit Significance (log)',
  'NSS Orbital Eccentricity',
  'Host Color (BP-RP)',
  'Host Abs Mag (M_G)',
  'Detected Planetary Bodies (norm)',
  'Secondary BLS Transit SNR',
  'TTV Perturber Significance',
  'Multi-Mechanism Concordance',
];

const SOLAR_RADIUS_IN_EARTH = 109.076;
const JUPITER_RADIUS_IN_EARTH = 11.209;
const SOLAR_MASS_IN_JUPITER = 1047.56;
const SOLAR_MASS_IN_EARTH = 332946;

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) * 0.5 : sorted[mid];
}

function mad(values: number[], med?: number): number {
  if (values.length === 0) return 0;
  const m = med ?? median(values);
  const diffs = values.map((v) => Math.abs(v - m));
  return median(diffs) * 1.4826;
}

function estimateStellarMassFromTeff(teffK: number | null): number {
  if (!teffK || teffK < 2500) return 1.0;
  if (teffK >= 7500) return 1.75;
  if (teffK >= 6200) return 1.25;
  if (teffK >= 5400) return 1.0;
  if (teffK >= 4500) return 0.78;
  return 0.52;
}

function estimateStellarRadiusFromTeff(teffK: number | null, logg: number | null, massSolar: number): number {
  if (logg !== null && logg > 0.5 && logg < 5.5) {
    const r = Math.sqrt(massSolar / Math.pow(10, logg - 4.438));
    if (Number.isFinite(r) && r > 0.08 && r < 200) return r;
  }
  if (!teffK) return 1.0;
  if (teffK >= 7000) return 1.6;
  if (teffK >= 6000) return 1.15;
  if (teffK >= 5300) return 0.98;
  if (teffK >= 4400) return 0.76;
  return 0.52;
}

function getMultiplicityLabel(order: number): string {
  if (order >= 8) return order === 8 ? 'Octuple' : `${order}-tuple (Octuple+)`;
  const labels = ['', 'Single', 'Binary', 'Triple', 'Quadruple', 'Quintuple', 'Sextuple', 'Septuple'];
  return labels[Math.max(1, Math.min(7, order))] ?? 'Single';
}

// --- 1. Photometric Detrending & Sigma Clipping ---

function detrendLightCurve(
  rawPoints: PhotometryPoint[],
  sigmaClip: number,
  windowDays: number
): DetrendedPoint[] {
  const gPoints = rawPoints.filter(
    (p) => p.band === 'G' && !p.rejectedByPhotometry && !p.rejectedByVariability
  );
  const working =
    gPoints.length >= 12
      ? gPoints
      : rawPoints.filter((p) => !p.rejectedByPhotometry && !p.rejectedByVariability);

  if (working.length === 0) return [];

  // Ensure chronological order for baseline & asymmetry computations
  const sorted = [...working].sort((a, b) => a.time - b.time);

  const fluxes = sorted.map((p) => p.flux);
  const globalMed = median(fluxes);
  if (globalMed <= 0) return [];

  const normFluxes = sorted.map((p) => p.flux / globalMed);
  const globalScatter = Math.max(mad(normFluxes, 1.0), 0.0005);

  const baselineSpan = Math.max(1, sorted[sorted.length - 1].time - sorted[0].time);
  // Auto-adapt detrending window to the actual observing baseline so short baselines are not over-smoothed
  const effectiveWindow =
    baselineSpan >= 20
      ? Math.max(8, Math.min(windowDays, baselineSpan * 0.28))
      : Math.max(4, Math.min(windowDays, baselineSpan * 0.45));
  const halfWin = Math.max(effectiveWindow * 0.5, 4.5);

  // Gaia observes stars in short scanning-law visits (~6–24 h clusters spaced ~30–60 d apart).
  // A ±3 d visit baseline strips slow starspot rotation on active stars while preserving 1–3 h
  // planetary transits. Crucially, if an entire ±3 d visit sits deep inside a multi-day dust clump
  // (>2.5% & >4σ below the broader window baseline), we fall back to the wider window baseline so
  // genuine multi-day dust dimming events are never detrended away.
  const visitHalfWinDays = 3.0;
  const result: DetrendedPoint[] = [];

  for (let i = 0; i < sorted.length; i++) {
    const t = sorted[i].time;
    const f = normFluxes[i];
    const isUpwardOutlier = f - 1.0 > sigmaClip * globalScatter;
    // Flag only extreme unphysical instrumental dropouts (>95% flux loss) as bad points, never real eclipses/dust dips
    const isInstrumentalDropout = !Number.isFinite(f) || f < 0.05;
    const isOutlier = isUpwardOutlier || isInstrumentalDropout;

    const visitNeighbors: number[] = [];
    const windowNeighbors: number[] = [];
    for (let j = 0; j < sorted.length; j++) {
      const dt = Math.abs(sorted[j].time - t);
      const nf = normFluxes[j];
      if (!Number.isFinite(nf) || nf < 0.05 || nf > 1.0 + sigmaClip * globalScatter) continue;
      if (dt <= visitHalfWinDays) {
        visitNeighbors.push(nf);
      }
      if (dt <= halfWin) {
        windowNeighbors.push(nf);
      }
    }

    let wideBaseline = 1.0;
    if (windowNeighbors.length >= 4) {
      const wMed = median(windowNeighbors);
      const wClean = windowNeighbors.filter((v) => v >= wMed - 3.5 * globalScatter);
      wideBaseline = wClean.length >= 3 ? median(wClean) : wMed;
    }

    let baseline = wideBaseline;
    if (visitNeighbors.length >= 3) {
      const vMed = median(visitNeighbors);
      const vClean = visitNeighbors.filter((v) => v >= vMed - 3.5 * globalScatter);
      const visitBaseline = vClean.length >= 2 ? median(vClean) : vMed;
      // Preserve genuine multi-day dimming events (dust clumps / long eclipses) that depress an entire ±3 d visit
      const visitIsDepressed =
        wideBaseline - visitBaseline > Math.max(0.025, 4.0 * globalScatter);
      baseline = visitIsDepressed ? wideBaseline : visitBaseline;
    }

    const detrended = baseline > 0 ? f / baseline : f;

    result.push({
      time: t,
      rawFluxNorm: Number(f.toFixed(6)),
      detrendedFlux: Number(detrended.toFixed(6)),
      baselineFlux: Number(baseline.toFixed(6)),
      phase: 0,
      isOutlier,
      band: sorted[i].band,
    });
  }

  // Re-normalize detrended flux on non-outlier points so the out-of-transit continuum sits strictly at 1.000000
  const validDet = result.filter((r) => !r.isOutlier).map((r) => r.detrendedFlux);
  const detMed = validDet.length > 0 ? median(validDet) : 1.0;
  if (detMed > 0 && Math.abs(detMed - 1.0) > 1e-6) {
    for (const r of result) {
      r.detrendedFlux = Number((r.detrendedFlux / detMed).toFixed(6));
    }
  }

  return result;
}

// --- 2. Box Least Squares (BLS) & Lomb-Scargle ---

interface BlsOutcome {
  bestPeriod: number | null;
  bestEpoch: number | null;
  bestDepth: number;
  bestDurationDays: number;
  bestSnr: number;
  periodogram: PeriodogramPeak[];
  vShapeRatio: number;
  oddEvenSigma: number;
  secondarySnr: number;
  foldProfile8: number[];
}

// Minimum evidence a box must contain before it can count as a periodic transit.
// Gaia epoch photometry is very sparse (~40-80 points over ~1000 days), so a box
// holding one or two low points from a single visit is noise, not a transit.
const BLS_MIN_IN_TRANSIT_POINTS = 3;
const BLS_MIN_DISTINCT_TRANSITS = 2;
const BLS_PHASE_BINS = 40;
const BLS_MAX_WIDTH_BINS = 5;
// Box SNR a periodic transit must reach to count as a detection. Because the search
// tries ~100k trial periods, pure noise regularly reaches SNR 5-7 by chance. Calibrated
// on visit-detrended Gaia-cadence light curves: quiet stars stay below ~8.5, while real
// hot Jupiters with 2+ distinct deep transits reach SNR 10-30.
export const BLS_DETECTION_SNR = 9.0;

// Scratch buffers reused across the (up to ~150k) trial periods to avoid allocation churn
const blsBinSum = new Float64Array(BLS_PHASE_BINS);
const blsBinCount = new Int32Array(BLS_PHASE_BINS);
const blsBinMinCycle = new Float64Array(BLS_PHASE_BINS);
const blsBinMaxCycle = new Float64Array(BLS_PHASE_BINS);

function evaluateTrialPeriodBls(
  times: number[],
  fluxes: number[],
  scatter: number,
  period: number
): {
  snr: number;
  depth: number;
  epoch: number;
  durationFrac: number;
  centerPhase: number;
} {
  const n = times.length;
  const numBins = BLS_PHASE_BINS;
  const binSum = blsBinSum;
  const binCount = blsBinCount;
  // Track which orbital cycles land in each bin so that a "transit" seen during a
  // single Gaia visit (one event) is not mistaken for a repeating signal.
  const binMinCycle = blsBinMinCycle;
  const binMaxCycle = blsBinMaxCycle;
  binSum.fill(0);
  binCount.fill(0);
  binMinCycle.fill(Number.POSITIVE_INFINITY);
  binMaxCycle.fill(Number.NEGATIVE_INFINITY);

  const t0Ref = times[0];
  let totalDiffSum = 0;
  for (let i = 0; i < n; i++) {
    const cyc = (times[i] - t0Ref) / period;
    const cycleIdx = Math.floor(cyc);
    const ph = cyc - cycleIdx;
    const b = Math.min(numBins - 1, Math.floor(ph * numBins));
    const df = fluxes[i] - 1.0;
    binSum[b] += df;
    totalDiffSum += df;
    binCount[b] += 1;
    if (cycleIdx < binMinCycle[b]) binMinCycle[b] = cycleIdx;
    if (cycleIdx > binMaxCycle[b]) binMaxCycle[b] = cycleIdx;
  }

  let bestSnr = 0;
  let bestDepth = 0;
  let bestStartBin = 0;
  let bestWidthBins = 2;

  // Cap transit box width physically by orbital period: Keplerian transit duty cycle scales as ~P^(-2/3),
  // so long-period orbits (>15 d or >50 d) must not fit multi-week starspot troughs as wide "transits".
  const maxWidthBins = period > 50 ? 1 : period > 15 ? 2 : BLS_MAX_WIDTH_BINS;

  for (let start = 0; start < numBins; start++) {
    let inSum = 0;
    let inCnt = 0;
    let minCyc = Number.POSITIVE_INFINITY;
    let maxCyc = Number.NEGATIVE_INFINITY;
    // Grow the box one bin at a time from this start bin (widths 1..maxWidthBins)
    for (let w = 1; w <= maxWidthBins; w++) {
      const idx = (start + w - 1) % numBins;
      inSum += binSum[idx];
      inCnt += binCount[idx];
      if (binCount[idx] > 0) {
        if (binMinCycle[idx] < minCyc) minCyc = binMinCycle[idx];
        if (binMaxCycle[idx] > maxCyc) maxCyc = binMaxCycle[idx];
      }
      if (inCnt < 2) continue;
      // Require at least 2 distinct orbital cycles so a single Gaia visit never fakes a period
      if (BLS_MIN_DISTINCT_TRANSITS > 1 && !(maxCyc > minCyc)) continue;
      const outCnt = n - inCnt;
      if (outCnt < 6) continue;

      const meanIn = inSum / inCnt;
      const meanOut = (totalDiffSum - inSum) / outCnt;
      const depth = meanOut - meanIn;
      if (depth <= 0.0004) continue;

      // For sparse Gaia light curves that only catch 2 distinct in-transit points (e.g. HD 189733 b),
      // require each point to be deeply significant (mean depth >= 8*scatter & >= 1.5%) so Gaussian
      // noise never triggers a 2-point false positive.
      if (inCnt < BLS_MIN_IN_TRANSIT_POINTS) {
        if (depth < Math.max(0.015, 8.0 * scatter)) continue;
      }

      const snr = depth / (scatter * Math.sqrt(1 / inCnt + 1 / outCnt));
      if (snr > bestSnr) {
        bestSnr = snr;
        bestDepth = depth;
        bestStartBin = start;
        bestWidthBins = w;
      }
    }
  }

  const centerPhase = ((bestStartBin + bestWidthBins * 0.5) / numBins) % 1;
  const epoch = t0Ref + centerPhase * period;
  return {
    snr: bestSnr,
    depth: bestDepth,
    epoch,
    durationFrac: bestWidthBins / numBins,
    centerPhase,
  };
}

function isPeriodHarmonicMatch(pA: number, pB: number, tol = 0.035): boolean {
  if (pA <= 0 || pB <= 0) return false;
  const ratio = pA / pB;
  const harmonics = [1, 2, 0.5, 3, 1 / 3, 4, 0.25];
  for (const h of harmonics) {
    if (Math.abs(ratio - h) / h <= tol) return true;
  }
  return false;
}

function runBlsSearch(
  points: DetrendedPoint[],
  minP: number,
  maxP: number,
  hintPeriod: number | null,
  excludedPeriods: number[] = []
): BlsOutcome {
  const clean = points.filter((p) => !p.isOutlier);
  if (clean.length < 12) {
    return {
      bestPeriod: null,
      bestEpoch: null,
      bestDepth: 0,
      bestDurationDays: 0,
      bestSnr: 0,
      periodogram: [],
      vShapeRatio: 0,
      oddEvenSigma: 0,
      secondarySnr: 0,
      foldProfile8: [0, 0, 0, 0, 0, 0, 0, 0],
    };
  }

  const times = clean.map((p) => p.time);
  const fluxes = clean.map((p) => p.detrendedFlux);
  const scatter = Math.max(mad(fluxes, median(fluxes)), 0.0008);

  const baseline = Math.max(1, times[times.length - 1] - times[0]);
  const pMin = Math.max(0.25, Math.min(minP, 450));
  // Cap searchable period to 600 d and 75% of the star's observing baseline so at least 2 cycles can occur
  const baselineCap = Math.max(pMin + 0.5, baseline * 0.75);
  const pMax = Math.max(pMin + 0.5, Math.min(maxP, 600, baselineCap));

  const fMin = 1 / pMax;
  const fMax = 1 / pMin;
  // The frequency step must be fine enough that, across the whole observing baseline,
  // a real transit does not drift out of its phase bin. With Gaia's ~1000-day baseline
  // the old fixed 260-step grid was ~100x too coarse, so real periods fell *between*
  // grid points and were never found. Step = (half a phase bin) / baseline.
  const idealDf = (0.5 / BLS_PHASE_BINS) / baseline;
  const maxGrid = excludedPeriods.length > 0 ? 75000 : 150000;
  const numGrid = Math.max(260, Math.min(maxGrid, Math.ceil((fMax - fMin) / idealDf)));
  const df = (fMax - fMin) / numGrid;

  const candidatePeriods: number[] = [];
  for (let i = 0; i <= numGrid; i++) {
    candidatePeriods.push(1 / (fMin + i * df));
  }

  if (hintPeriod && hintPeriod >= 0.15 && hintPeriod <= 600) {
    for (let k = -20; k <= 20; k++) {
      const p = hintPeriod * (1 + k * 0.0008);
      if (p > 0.1) candidatePeriods.push(p);
    }
  }

  let best = { snr: 0, depth: 0, epoch: times[0], durationFrac: 0.05, centerPhase: 0.5, period: pMin };
  const rawPeaks: PeriodogramPeak[] = [];
  const hasExclusions = excludedPeriods.length > 0;

  for (const period of candidatePeriods) {
    if (hasExclusions && excludedPeriods.some((ep) => isPeriodHarmonicMatch(period, ep, 0.035))) {
      continue;
    }
    const res = evaluateTrialPeriodBls(times, fluxes, scatter, period);
    rawPeaks.push({ periodDays: period, power: res.snr });
    if (res.snr > best.snr) {
      best = { ...res, period };
    }
  }

  // Stage-1 & Stage-2 automatic optimal period refinement (1/10 then 1/50 of grid step)
  if (best.snr > 0) {
    const coarseFreq = 1 / best.period;
    for (let k = -20; k <= 20; k++) {
      const f = coarseFreq + k * df * 0.1;
      if (f <= 0) continue;
      const p = 1 / f;
      if (p <= 0.1) continue;
      if (hasExclusions && excludedPeriods.some((ep) => isPeriodHarmonicMatch(p, ep, 0.035))) continue;
      const res = evaluateTrialPeriodBls(times, fluxes, scatter, p);
      if (res.snr > best.snr) {
        best = { ...res, period: p };
      }
    }
    const fineFreq = 1 / best.period;
    for (let k = -15; k <= 15; k++) {
      const f = fineFreq + k * df * 0.02;
      if (f <= 0) continue;
      const p = 1 / f;
      if (p <= 0.1) continue;
      if (hasExclusions && excludedPeriods.some((ep) => isPeriodHarmonicMatch(p, ep, 0.035))) continue;
      const res = evaluateTrialPeriodBls(times, fluxes, scatter, p);
      if (res.snr > best.snr) {
        best = { ...res, period: p };
      }
    }

    // Sub-bin optimal phase-fold epoch centering: align mid-transit flux centroid precisely to phase = 0.000
    const coarseHalfDur = Math.max(best.durationFrac * 0.65, 0.025);
    let weightedPhaseSum = 0;
    let weightSum = 0;
    for (let i = 0; i < clean.length; i++) {
      const cyc = (clean[i].time - best.epoch) / best.period;
      let ph = cyc - Math.round(cyc);
      if (ph > 0.5) ph -= 1;
      if (ph < -0.5) ph += 1;
      if (Math.abs(ph) <= coarseHalfDur) {
        const drop = 1.0 - clean[i].detrendedFlux;
        if (drop > Math.max(best.depth * 0.25, scatter * 1.5)) {
          const w = drop * drop;
          weightedPhaseSum += ph * w;
          weightSum += w;
        }
      }
    }
    if (weightSum > 0) {
      const phaseOffset = weightedPhaseSum / weightSum;
      if (Math.abs(phaseOffset) <= coarseHalfDur * 0.6) {
        best.epoch = best.epoch + phaseOffset * best.period;
      }
    }
  }

  rawPeaks.sort((a, b) => a.periodDays - b.periodDays);
  const periodogram: PeriodogramPeak[] = [];
  const stride = Math.max(1, Math.floor(rawPeaks.length / 110));
  for (let i = 0; i < rawPeaks.length; i += stride) {
    let localMax = rawPeaks[i];
    for (let j = i; j < Math.min(i + stride, rawPeaks.length); j++) {
      if (rawPeaks[j].power > localMax.power) localMax = rawPeaks[j];
    }
    periodogram.push({
      periodDays: Number(localMax.periodDays.toFixed(5)),
      power: Number(localMax.power.toFixed(3)),
    });
  }

  const durationDays = Math.max(best.period * best.durationFrac, 0.02);
  const halfDurPhase = Math.max(best.durationFrac * 0.5, 0.02);

  const inCoreFlux: number[] = [];
  const inWingFlux: number[] = [];
  const oddDepths: number[] = [];
  const evenDepths: number[] = [];
  const secondaryFlux: number[] = [];

  const foldWindow = Math.min(0.25, Math.max(halfDurPhase * 2.5, 0.08));
  const foldSum = new Float64Array(8);
  const foldCnt = new Int32Array(8);

  for (let i = 0; i < clean.length; i++) {
    const cycles = (clean[i].time - best.epoch) / best.period;
    const cycleIdx = Math.round(cycles);
    let phaseCentered = cycles - cycleIdx;
    if (phaseCentered > 0.5) phaseCentered -= 1;
    if (phaseCentered < -0.5) phaseCentered += 1;

    const absPh = Math.abs(phaseCentered);
    const drop = 1.0 - clean[i].detrendedFlux;

    if (absPh <= halfDurPhase * 0.45) {
      inCoreFlux.push(drop);
    } else if (absPh <= halfDurPhase) {
      inWingFlux.push(drop);
    }

    if (absPh <= halfDurPhase) {
      if (Math.abs(cycleIdx) % 2 === 0) {
        evenDepths.push(drop);
      } else {
        oddDepths.push(drop);
      }
    }

    if (Math.abs(absPh - 0.5) <= halfDurPhase) {
      secondaryFlux.push(drop);
    }

    if (absPh <= foldWindow) {
      const normPos = (phaseCentered + foldWindow) / (2 * foldWindow);
      const bin = Math.min(7, Math.max(0, Math.floor(normPos * 8)));
      foldSum[bin] += clean[i].detrendedFlux - 1.0;
      foldCnt[bin] += 1;
    }
  }

  const coreMean = inCoreFlux.length > 0 ? median(inCoreFlux) : best.depth;
  const wingMean = inWingFlux.length > 0 ? median(inWingFlux) : coreMean * 0.7;
  const vShapeRatio = coreMean > 0.0005 ? Math.min(1, Math.max(0, 1 - wingMean / coreMean)) : 0;

  // Odd/even depth test. With sparse Gaia sampling the transit window also catches points
  // on the shoulders of the transit, so the in-window depths vary far more than the
  // photometric noise alone. Using only `scatter` as the error made real planets look like
  // binaries (odd/even > 8 sigma). Use the measured spread of the depths instead.
  let oddEvenSigma = 0;
  if (oddDepths.length >= 3 && evenDepths.length >= 3) {
    const mean = (arr: number[]) => arr.reduce((acc, v) => acc + v, 0) / arr.length;
    const variance = (arr: number[], m: number) =>
      arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / Math.max(1, arr.length - 1);
    const mOdd = mean(oddDepths);
    const mEven = mean(evenDepths);
    const varOdd = Math.max(variance(oddDepths, mOdd), scatter * scatter);
    const varEven = Math.max(variance(evenDepths, mEven), scatter * scatter);
    const se = Math.sqrt(varOdd / oddDepths.length + varEven / evenDepths.length);
    oddEvenSigma = se > 0 ? Math.abs(mOdd - mEven) / se : 0;
  }

  let secondarySnr = 0;
  if (secondaryFlux.length >= 2) {
    const secDepth = median(secondaryFlux);
    if (secDepth > 0) {
      secondarySnr = secDepth / (scatter / Math.sqrt(secondaryFlux.length));
    }
  }

  const foldProfile8 = Array.from({ length: 8 }, (_, idx) => {
    if (foldCnt[idx] === 0) return 0;
    return Number((foldSum[idx] / foldCnt[idx] / Math.max(best.depth, 0.005)).toFixed(4));
  });

  return {
    bestPeriod: best.snr > 0 ? Number(best.period.toFixed(6)) : null,
    bestEpoch: best.snr > 0 ? Number(best.epoch.toFixed(5)) : null,
    bestDepth: best.depth,
    bestDurationDays: durationDays,
    bestSnr: Number(best.snr.toFixed(2)),
    periodogram,
    vShapeRatio: Number(vShapeRatio.toFixed(3)),
    oddEvenSigma: Number(oddEvenSigma.toFixed(2)),
    secondarySnr: Number(secondarySnr.toFixed(2)),
    foldProfile8,
  };
}

/**
 * Masks in-transit phases of a detected periodic signal so subsequent BLS passes
 * and aperiodic dust-dip searches analyze clean out-of-transit residuals.
 */
function maskTransitPhases(
  points: DetrendedPoint[],
  periodDays: number,
  epochBjd: number,
  durationDays: number
): DetrendedPoint[] {
  const halfDurPhase = Math.min(0.14, Math.max((durationDays / Math.max(0.1, periodDays)) * 0.85, 0.035));
  return points.filter((pt) => {
    const cycles = (pt.time - epochBjd) / periodDays;
    let ph = cycles - Math.round(cycles);
    if (ph > 0.5) ph -= 1;
    if (ph < -0.5) ph += 1;
    return Math.abs(ph) > halfDurPhase;
  });
}

function isBlsOutcomePlanetLike(outcome: BlsOutcome, rStarSolar: number, minSnr: number): boolean {
  if (!outcome.bestPeriod || outcome.bestSnr < minSnr) return false;
  if (outcome.bestDepth <= 0.0002 || outcome.bestDepth > 0.08) return false;
  const rpEarth = rStarSolar * Math.sqrt(outcome.bestDepth) * SOLAR_RADIUS_IN_EARTH;
  if (rpEarth > 27) return false;
  if (outcome.secondarySnr > 3.8 || outcome.oddEvenSigma > 3.4) return false;
  if (outcome.bestDepth > 0.045 && outcome.vShapeRatio > 0.55) return false;
  return true;
}

/**
 * Iterative Multi-Pass BLS Transit Search (up to 4 transiting planets per host star).
 * Pass 1 searches the full light curve; each validated planet is phase-masked and its
 * period harmonics (0.5x, 1x, 2x, 3x) are excluded before searching the residuals.
 */
function runMultiPassBlsSearch(
  points: DetrendedPoint[],
  minP: number,
  maxP: number,
  hintPeriod: number | null,
  rStarSolar: number
): {
  primary: BlsOutcome;
  additionalPasses: Array<BlsOutcome & { passIndex: number }>;
  residualPoints: DetrendedPoint[];
} {
  const primary = runBlsSearch(points, minP, maxP, hintPeriod);
  const additionalPasses: Array<BlsOutcome & { passIndex: number }> = [];
  let residualPoints = points;

  if (!primary.bestPeriod || primary.bestEpoch === null || primary.bestSnr < BLS_DETECTION_SNR) {
    return { primary, additionalPasses, residualPoints };
  }

  // Mask Pass 1 transits from residuals (also cleans dust-dipper analysis)
  residualPoints = maskTransitPhases(
    points,
    primary.bestPeriod,
    primary.bestEpoch,
    primary.bestDurationDays
  );

  // Only continue multi-pass planetary transit search if Pass 1 is not a deep eclipsing binary
  if (!isBlsOutcomePlanetLike(primary, rStarSolar, BLS_DETECTION_SNR)) {
    return { primary, additionalPasses, residualPoints };
  }

  const excludedPeriods: number[] = [primary.bestPeriod];
  const SECONDARY_PASS_MIN_SNR = 8.8;

  for (let pass = 2; pass <= 4; pass++) {
    const cleanRemaining = residualPoints.filter((p) => !p.isOutlier);
    if (cleanRemaining.length < 18) break;

    const nextBls = runBlsSearch(residualPoints, minP, maxP, null, excludedPeriods);
    if (!nextBls.bestPeriod || nextBls.bestEpoch === null) break;
    if (!isBlsOutcomePlanetLike(nextBls, rStarSolar, SECONDARY_PASS_MIN_SNR)) break;

    additionalPasses.push({ ...nextBls, passIndex: pass });
    excludedPeriods.push(nextBls.bestPeriod);
    residualPoints = maskTransitPhases(
      residualPoints,
      nextBls.bestPeriod,
      nextBls.bestEpoch,
      nextBls.bestDurationDays
    );
  }

  return { primary, additionalPasses, residualPoints };
}

/**
 * Transit Timing Variations (TTV) Perturber Detector:
 * Measures per-epoch transit center O-C timing offsets on a validated transiting planet.
 * Coherent timing scatter exceeding sampling noise flags an unseen dynamically perturbing planet.
 */
function analyzeTransitTimingVariations(
  points: DetrendedPoint[],
  bls: BlsOutcome,
  rStarSolar: number,
  mStarSolar: number
): TtvAnalysisResult {
  if (!bls.bestPeriod || bls.bestEpoch === null || bls.bestSnr < BLS_DETECTION_SNR) {
    return {
      analyzed: false,
      transitEpochsMeasured: 0,
      ttvRmsMinutes: null,
      maxOminusCMinutes: null,
      significanceSigma: 0,
      perturberFlagged: false,
      note: 'No validated periodic transit available for TTV residual analysis.',
    };
  }

  const clean = points.filter((p) => !p.isOutlier);
  if (clean.length < 18) {
    return {
      analyzed: false,
      transitEpochsMeasured: 0,
      ttvRmsMinutes: null,
      maxOminusCMinutes: null,
      significanceSigma: 0,
      perturberFlagged: false,
      note: 'Insufficient photometric epochs for multi-transit timing analysis.',
    };
  }

  const scatter = Math.max(mad(clean.map((p) => p.detrendedFlux), 1.0), 0.0008);
  // Physical equatorial Keplerian transit duration T_14 = (P / pi) * (R* / a)
  const pYr = bls.bestPeriod / 365.25;
  const aAu = Math.cbrt(Math.max(0.08, mStarSolar) * pYr * pYr);
  const rStarAu = Math.max(0.1, rStarSolar) * 0.00465047;
  const physicalDurDays = Math.min(
    bls.bestPeriod * 0.16,
    Math.max(0.02, (bls.bestPeriod / Math.PI) * Math.min(0.5, rStarAu / Math.max(rStarAu * 1.2, aAu)))
  );
  const halfDurDays = Math.max(bls.bestDurationDays * 0.5, physicalDurDays * 0.5, 0.015);
  const searchHalfDays = Math.min(bls.bestPeriod * 0.22, Math.max(halfDurDays * 2.4, 0.06));
  const dropFloor = Math.max(bls.bestDepth * 0.25, scatter * 1.8);

  const byCycle = new Map<number, Array<{ time: number; weight: number }>>();
  for (const pt of clean) {
    const cycleIdx = Math.round((pt.time - bls.bestEpoch) / bls.bestPeriod);
    const expectedTime = bls.bestEpoch + cycleIdx * bls.bestPeriod;
    const dt = pt.time - expectedTime;
    if (Math.abs(dt) > searchHalfDays) continue;
    const drop = 1.0 - pt.detrendedFlux;
    if (drop < dropFloor) continue;
    const list = byCycle.get(cycleIdx) ?? [];
    list.push({ time: pt.time, weight: drop * drop });
    byCycle.set(cycleIdx, list);
  }

  const rawEpochs: Array<{
    epochIndex: number;
    expectedTime: number;
    oMinusCMin: number;
    pointCount: number;
    observedSpanMin: number | null;
  }> = [];
  for (const [cycleIdx, pts] of Array.from(byCycle.entries()).sort((a, b) => a[0] - b[0])) {
    const wSum = pts.reduce((a, p) => a + p.weight, 0);
    if (wSum <= 0) continue;
    const tObs = pts.reduce((a, p) => a + p.time * p.weight, 0) / wSum;
    const expectedTime = bls.bestEpoch + cycleIdx * bls.bestPeriod;
    let spanMin: number | null = null;
    if (pts.length >= 3) {
      let minT = pts[0].time;
      let maxT = pts[0].time;
      for (const p of pts) {
        if (p.time < minT) minT = p.time;
        if (p.time > maxT) maxT = p.time;
      }
      spanMin = Math.max(15, (maxT - minT) * 1440);
    }
    rawEpochs.push({
      epochIndex: cycleIdx,
      expectedTime,
      oMinusCMin: (tObs - expectedTime) * 1440,
      pointCount: pts.length,
      observedSpanMin: spanMin,
    });
  }

  if (rawEpochs.length < 3) {
    return {
      analyzed: true,
      transitEpochsMeasured: rawEpochs.length,
      ttvRmsMinutes: null,
      maxOminusCMinutes: null,
      significanceSigma: 0,
      perturberFlagged: false,
      note: `Only ${rawEpochs.length} distinct transit epoch(s) captured; >= 3 distinct transits required to measure O-C timing variations.`,
    };
  }

  // Remove linear ephemeris mean + drift (ordinary least squares on cycleIdx -> oMinusCMin)
  const n = rawEpochs.length;
  const meanX = rawEpochs.reduce((a, r) => a + r.epochIndex, 0) / n;
  const meanY = rawEpochs.reduce((a, r) => a + r.oMinusCMin, 0) / n;
  let sxx = 0;
  let sxy = 0;
  for (const r of rawEpochs) {
    sxx += (r.epochIndex - meanX) ** 2;
    sxy += (r.epochIndex - meanX) * (r.oMinusCMin - meanY);
  }
  const slope = sxx > 1e-6 ? sxy / sxx : 0;
  const intercept = meanY - slope * meanX;

  const residuals = rawEpochs.map((r) => ({
    epochIndex: r.epochIndex,
    expectedTime: Number(r.expectedTime.toFixed(4)),
    oMinusCMinutes: Number((r.oMinusCMin - (intercept + slope * r.epochIndex)).toFixed(1)),
  }));

  const rmsMin = Math.sqrt(
    residuals.reduce((a, r) => a + r.oMinusCMinutes * r.oMinusCMinutes, 0) / Math.max(1, n - 2)
  );
  const maxAbsMin = Math.max(...residuals.map((r) => Math.abs(r.oMinusCMinutes)));
  // Use empirical per-epoch transit chord width when >= 3 points per transit are measured;
  // otherwise cap at physical equatorial T_14 so TTV smearing in folded BLS cannot inflate its own error floor.
  const empiricalSpans = rawEpochs.map((r) => r.observedSpanMin).filter((v): v is number => v !== null);
  const effectiveDurMin =
    empiricalSpans.length >= 3
      ? Math.min(median(empiricalSpans) * 1.25, physicalDurDays * 1440)
      : Math.min(bls.bestDurationDays * 1440, physicalDurDays * 1440);
  const medianPtsPerEpoch = Math.max(1, median(rawEpochs.map((r) => r.pointCount)));
  const samplingFloorMin = Math.max(12, effectiveDurMin / Math.sqrt(12 * medianPtsPerEpoch));
  const sig = rmsMin / samplingFloorMin;
  // Require at least 2 distinct epochs with clear O-C deviation so a single outlier epoch never triggers a false TTV
  const significantEpochs = residuals.filter((r) => Math.abs(r.oMinusCMinutes) >= samplingFloorMin * 1.8).length;
  const perturberFlagged = n >= 4 && rmsMin >= 22 && sig >= 2.8 && significantEpochs >= 2;

  return {
    analyzed: true,
    transitEpochsMeasured: n,
    ttvRmsMinutes: Number(rmsMin.toFixed(1)),
    maxOminusCMinutes: Number(maxAbsMin.toFixed(1)),
    significanceSigma: Number(sig.toFixed(2)),
    perturberFlagged,
    epochResiduals: residuals.slice(0, 24),
    note: perturberFlagged
      ? `Significant O-C transit timing scatter (${rmsMin.toFixed(1)} min RMS, ${sig.toFixed(1)}σ across ${n} epochs) suggests gravitational perturbation by an unseen companion planet.`
      : `Measured ${n} transit epochs (O-C RMS ${rmsMin.toFixed(1)} min, ${sig.toFixed(1)}σ) — consistent with a linear Keplerian ephemeris.`,
  };
}

function runLombScargle(points: DetrendedPoint[], minP: number, maxP: number): { period: number | null; power: number } {
  const clean = points.filter((p) => !p.isOutlier);
  if (clean.length < 12) return { period: null, power: 0 };

  const times = clean.map((p) => p.time);
  const ys = clean.map((p) => p.detrendedFlux);
  const meanY = ys.reduce((a, b) => a + b, 0) / ys.length;
  const centered = ys.map((y) => y - meanY);
  const variance = centered.reduce((acc, v) => acc + v * v, 0);
  if (variance <= 1e-12) return { period: null, power: 0 };

  const fMin = 1 / Math.max(maxP, 2);
  const fMax = 1 / Math.max(minP, 0.25);
  const steps = 140;
  const df = (fMax - fMin) / steps;

  let bestPower = 0;
  let bestPeriod = minP;

  for (let s = 0; s <= steps; s++) {
    const omega = 2 * Math.PI * (fMin + s * df);
    let sin2 = 0;
    let cos2 = 0;
    for (let i = 0; i < times.length; i++) {
      sin2 += Math.sin(2 * omega * times[i]);
      cos2 += Math.cos(2 * omega * times[i]);
    }
    const tau = Math.atan2(sin2, cos2) / (2 * omega);

    let yc = 0;
    let ysSum = 0;
    let cc = 0;
    let ss = 0;
    for (let i = 0; i < times.length; i++) {
      const angle = omega * (times[i] - tau);
      const c = Math.cos(angle);
      const sn = Math.sin(angle);
      yc += centered[i] * c;
      ysSum += centered[i] * sn;
      cc += c * c;
      ss += sn * sn;
    }
    const power = ((cc > 1e-9 ? (yc * yc) / cc : 0) + (ss > 1e-9 ? (ysSum * ysSum) / ss : 0)) / variance;
    if (power > bestPower) {
      bestPower = power;
      bestPeriod = (2 * Math.PI) / omega;
    }
  }

  return {
    period: Number(bestPeriod.toFixed(5)),
    power: Number(Math.min(1, bestPower).toFixed(3)),
  };
}

// --- 3. Aperiodic / Dust-Cloud Dipper Detector ---

function analyzeAperiodicDips(points: DetrendedPoint[]): {
  dipScore: number;
  dipCount: number;
  deepestDipPercent: number;
  asymmetryIndex: number;
} {
  const clean = points.filter((p) => !p.isOutlier);
  if (clean.length < 10) {
    return { dipScore: 0, dipCount: 0, deepestDipPercent: 0, asymmetryIndex: 0 };
  }

  const fluxes = clean.map((p) => p.detrendedFlux);
  const scatter = Math.max(mad(fluxes, 1.0), 0.002);

  let dipCount = 0;
  let deepestDrop = 0;
  let deepestIdx = -1;

  for (let i = 0; i < clean.length; i++) {
    const drop = 1.0 - clean[i].detrendedFlux;
    if (drop > Math.max(0.015, 3.8 * scatter)) {
      dipCount++;
      if (drop > deepestDrop) {
        deepestDrop = drop;
        deepestIdx = i;
      }
    }
  }

  let asymmetryIndex = 0;
  if (deepestIdx > 0 && deepestIdx < clean.length - 1) {
    const dtIn = Math.max(0.01, clean[deepestIdx].time - clean[deepestIdx - 1].time);
    const dtOut = Math.max(0.01, clean[deepestIdx + 1].time - clean[deepestIdx].time);
    const slopeIn = Math.abs(clean[deepestIdx - 1].detrendedFlux - clean[deepestIdx].detrendedFlux) / dtIn;
    const slopeOut = Math.abs(clean[deepestIdx + 1].detrendedFlux - clean[deepestIdx].detrendedFlux) / dtOut;
    const denom = slopeIn + slopeOut;
    if (denom > 1e-9) {
      asymmetryIndex = Math.abs(slopeIn - slopeOut) / denom;
    }
  }

  const deepestDipPercent = Number((deepestDrop * 100).toFixed(2));
  const rawScore = Math.min(100, dipCount * 10 + deepestDipPercent * 8 + (asymmetryIndex > 0.35 ? 18 : 0));

  return {
    dipScore: Number(rawScore.toFixed(1)),
    dipCount,
    deepestDipPercent,
    asymmetryIndex: Number(asymmetryIndex.toFixed(3)),
  };
}

// --- 4. NSS Orbital & Compact-Object Mass Function Engine ---

function solveDarkCompanionMassSolar(m1Solar: number, massFuncSolar: number): number | null {
  if (!Number.isFinite(massFuncSolar) || massFuncSolar <= 0) return null;
  let m2 = Math.max(Math.cbrt(massFuncSolar * m1Solar * m1Solar), massFuncSolar);
  for (let iter = 0; iter < 40; iter++) {
    const denom = m1Solar + m2;
    const val = (m2 * m2 * m2) / (denom * denom) - massFuncSolar;
    const deriv = (3 * m2 * m2 * denom - 2 * m2 * m2 * m2) / (denom * denom * denom);
    if (Math.abs(deriv) < 1e-18) break;
    const next = m2 - val / deriv;
    if (next <= 0) {
      m2 *= 0.5;
    } else {
      if (Math.abs(next - m2) < 1e-10) {
        m2 = next;
        break;
      }
      m2 = next;
    }
  }
  return Number.isFinite(m2) && m2 > 0 ? m2 : null;
}

function computeSingleNssOrbitMass(
  nss: NssOrbitData,
  parallaxMas: number | null,
  m1Solar: number
): {
  massFunctionSolar: number | null;
  companionMinMassSolar: number | null;
  method: 'rv_nss_orbit' | 'astrometric_nss' | 'none';
} {
  if (!nss.periodDays || nss.periodDays <= 0) {
    return { massFunctionSolar: null, companionMinMassSolar: null, method: 'none' };
  }
  if (nss.semiAmplitudeKmS !== null && nss.semiAmplitudeKmS > 0) {
    const ecc = nss.eccentricity !== null ? Math.min(Math.max(nss.eccentricity, 0), 0.96) : 0;
    const fM =
      1.0361e-7 * Math.pow(1 - ecc * ecc, 1.5) * Math.pow(nss.semiAmplitudeKmS, 3) * nss.periodDays;
    const m2 = solveDarkCompanionMassSolar(m1Solar, fM);
    return {
      massFunctionSolar: Number(fM.toExponential(4)),
      companionMinMassSolar: m2 !== null ? Number(m2.toFixed(5)) : null,
      method: 'rv_nss_orbit',
    };
  }
  if (
    nss.aThieleInnes !== null &&
    nss.bThieleInnes !== null &&
    nss.fThieleInnes !== null &&
    nss.gThieleInnes !== null &&
    parallaxMas !== null &&
    parallaxMas > 0.1
  ) {
    const A = nss.aThieleInnes;
    const B = nss.bThieleInnes;
    const F = nss.fThieleInnes;
    const G = nss.gThieleInnes;

    const u = 0.5 * (A * A + B * B + F * F + G * G);
    const v = A * G - B * F;
    const disc = Math.sqrt(Math.max(0, u * u - v * v));
    const a0Mas = Math.sqrt(Math.max(0, u + disc));
    const a0Au = a0Mas / parallaxMas;
    const pYears = nss.periodDays / 365.25;

    const fM = (a0Au * a0Au * a0Au) / (pYears * pYears);
    const m2 = solveDarkCompanionMassSolar(m1Solar, fM);
    return {
      massFunctionSolar: Number(fM.toExponential(4)),
      companionMinMassSolar: m2 !== null ? Number(m2.toFixed(5)) : null,
      method: 'astrometric_nss',
    };
  }
  return { massFunctionSolar: null, companionMinMassSolar: null, method: 'none' };
}

function computeNssMassFunction(star: GaiaStarRecord, m1Solar: number): {
  massFunctionSolar: number | null;
  companionMinMassSolar: number | null;
  method: 'rv_nss_orbit' | 'astrometric_nss' | 'none';
} {
  const nss = star.nssOrbit;
  const rvOrAstro = nss
    ? computeSingleNssOrbitMass(nss, star.parallaxMas, m1Solar)
    : { massFunctionSolar: null, companionMinMassSolar: null, method: 'none' as const };

  // Gaia DR4 nss_masses provides direct primary/secondary dynamical mass solutions (m1, m2)
  if (star.dr4Mass2Solar !== null && star.dr4Mass2Solar !== undefined && star.dr4Mass2Solar > 0) {
    if (
      rvOrAstro.companionMinMassSolar === null ||
      (star.dr4ExoplanetProba !== null && star.dr4ExoplanetProba !== undefined && star.dr4ExoplanetProba >= 0.3)
    ) {
      return {
        massFunctionSolar: rvOrAstro.massFunctionSolar,
        companionMinMassSolar: Number(star.dr4Mass2Solar.toFixed(5)),
        method: rvOrAstro.method !== 'none' ? rvOrAstro.method : 'astrometric_nss',
      };
    }
  }

  // Gaia DR4 vari_compact_companion provides ellipsoidal minimum mass ratio q = M2 / M1
  if (
    rvOrAstro.companionMinMassSolar === null &&
    star.dr4CompactMassRatio !== null &&
    star.dr4CompactMassRatio !== undefined &&
    star.dr4CompactMassRatio >= 0.8
  ) {
    const m1Eff = star.dr4Mass1Solar ?? m1Solar;
    return {
      massFunctionSolar: null,
      companionMinMassSolar: Number((m1Eff * star.dr4CompactMassRatio).toFixed(4)),
      method: 'rv_nss_orbit',
    };
  }

  return rvOrAstro;
}

// --- 5. Spectroscopic Anomaly Engine (XP_SAMPLED & RVS) ---

const KNOWN_SPECTRAL_LINES: Array<{ nm: number; tol: number; name: string }> = [
  { nm: 395.0, tol: 7, name: 'Ca II H&K' },
  { nm: 430.5, tol: 6, name: 'CH G-band' },
  { nm: 434.0, tol: 5, name: 'H-gamma' },
  { nm: 486.1, tol: 7, name: 'H-beta' },
  { nm: 500.7, tol: 6, name: '[O III]' },
  { nm: 517.5, tol: 14, name: 'Mg I b / MgH' },
  { nm: 589.3, tol: 7, name: 'Na I D' },
  { nm: 622.0, tol: 10, name: 'TiO Band' },
  { nm: 656.3, tol: 8, name: 'H-alpha' },
  { nm: 705.0, tol: 14, name: 'TiO Band' },
  { nm: 770.0, tol: 14, name: 'TiO / K I Band' },
  { nm: 849.8, tol: 3, name: 'Ca II IRT 850' },
  { nm: 854.2, tol: 3, name: 'Ca II IRT 854' },
  { nm: 866.2, tol: 3, name: 'Ca II IRT 866' },
];

function identifySpectralSpecies(nm: number): string {
  for (const line of KNOWN_SPECTRAL_LINES) {
    if (Math.abs(nm - line.nm) <= line.tol) return line.name;
  }
  if (nm > 880) return 'NIR Continuum / Dust';
  if (nm < 410) return 'Near-UV Excess';
  return 'Unidentified Feature';
}

function analyzeSpectra(
  xp: SpectrumPoint[],
  rvs: SpectrumPoint[],
  teffK?: number | null
): SpectralAnalysisResult {
  const isXp = xp.length >= 12;
  const rawActive = isXp ? xp : rvs;
  // Gaia DR3 XP prism calibration exhibits strong basis-function ringing and low SNR
  // below 410 nm (BP edge) and above 930 nm (RP edge). Trim to the well-calibrated interior
  // so normal FGK stars do not produce false 12-sigma "Near-UV Excess" alarms.
  const active = isXp
    ? rawActive.filter((p) => p.wavelengthNm >= 410 && p.wavelengthNm <= 930)
    : rawActive;

  if (active.length < 16) {
    return {
      pointsAnalyzed: active.length,
      continuumRms: 0,
      maxDeviationSigma: 0,
      emissionLinesDetected: [],
      absorptionAnomalies: [],
      infraredExcessIndex: 0,
      spectralAnomalyScore: 0,
      continuumModel: [],
    };
  }

  const fluxes = active.map((p) => p.flux);
  const peakFlux = Math.max(...fluxes.map((v) => Math.abs(v)), 1e-22);
  const norm = fluxes.map((f) => f / peakFlux);
  const normErr = active.map((p) => Math.abs(p.fluxError) / peakFlux);

  // Local symmetric two-sided continuum (average of left-wing & right-wing medians)
  // cancels out linear Wien/Rayleigh-Jeans slopes without absorbing narrow spectral lines.
  const innerGuard = isXp ? 3 : 2;
  const outerWing = isXp ? 12 : 7;
  const continuum: number[] = new Array(norm.length);
  for (let i = 0; i < norm.length; i++) {
    const leftSlice = norm.slice(Math.max(0, i - outerWing), Math.max(0, i - innerGuard));
    const rightSlice = norm.slice(
      Math.min(norm.length, i + innerGuard + 1),
      Math.min(norm.length, i + outerWing + 1)
    );
    if (leftSlice.length >= 3 && rightSlice.length >= 3) {
      continuum[i] = 0.5 * (median(leftSlice) + median(rightSlice));
    } else if (leftSlice.length >= 3) {
      continuum[i] = median(leftSlice);
    } else if (rightSlice.length >= 3) {
      continuum[i] = median(rightSlice);
    } else {
      continuum[i] = norm[i];
    }
  }

  const interiorStart = outerWing;
  const interiorEnd = norm.length - outerWing;
  const residuals = norm.map((f, i) => f - continuum[i]);
  const interiorResiduals =
    interiorEnd > interiorStart ? residuals.slice(interiorStart, interiorEnd) : residuals;
  // Photospheric floor of 2.4% on XP spectra absorbs normal FGK metal bands (Mg b, Ca II)
  const scatterFloor = isXp ? 0.024 : 0.015;
  const scatter = Math.max(mad(interiorResiduals, 0), scatterFloor);

  const sigmas = norm.map((_, i) => {
    if (i < interiorStart || i >= interiorEnd) return 0;
    const ptNoise = Math.max(scatter, normErr[i] * 1.5, scatterFloor);
    return residuals[i] / ptNoise;
  });

  const emission: SpectralAnalysisResult['emissionLinesDetected'] = [];
  const absorption: SpectralAnalysisResult['absorptionAnomalies'] = [];
  let maxSigma = 0;

  const continuumModel = active.map((pt, i) => {
    const sigma = sigmas[i];
    // Require multi-bin coherence (adjacent bin >= 60% of threshold) to reject single-bin prism ringing
    const prevSig = i > 0 ? sigmas[i - 1] : 0;
    const nextSig = i < sigmas.length - 1 ? sigmas[i + 1] : 0;
    const hasCoherentNeighborPos = prevSig > 2.6 || nextSig > 2.6;
    const hasCoherentNeighborNeg = prevSig < -3.2 || nextSig < -3.2;

    if (sigma > 4.2 && hasCoherentNeighborPos) {
      if (sigma > maxSigma) maxSigma = sigma;
      emission.push({
        wavelengthNm: Number(pt.wavelengthNm.toFixed(1)),
        sigma: Number(sigma.toFixed(2)),
        likelySpecies: identifySpectralSpecies(pt.wavelengthNm),
      });
    } else if (sigma < -5.2 && hasCoherentNeighborNeg) {
      if (Math.abs(sigma) > maxSigma) maxSigma = Math.abs(sigma);
      absorption.push({
        wavelengthNm: Number(pt.wavelengthNm.toFixed(1)),
        sigma: Number(Math.abs(sigma).toFixed(2)),
        likelySpecies: identifySpectralSpecies(pt.wavelengthNm),
      });
    } else if (Math.abs(sigma) > maxSigma && Math.abs(sigma) <= 4.2) {
      maxSigma = Math.abs(sigma);
    }

    return {
      wavelengthNm: Number(pt.wavelengthNm.toFixed(1)),
      modelFlux: Number((continuum[i] * peakFlux).toExponential(4)),
      residualSigma: Number(sigma.toFixed(2)),
    };
  });

  const compactFeatures = <T extends { wavelengthNm: number; sigma: number }>(items: T[]): T[] => {
    const out: T[] = [];
    for (const item of items.sort((a, b) => b.sigma - a.sigma)) {
      if (!out.some((o) => Math.abs(o.wavelengthNm - item.wavelengthNm) < 18)) {
        out.push(item);
      }
      if (out.length >= 4) break;
    }
    return out;
  };

  const topEmission = compactFeatures(emission);
  const topAbsorption = compactFeatures(absorption);

  const midPts = norm.filter((_, i) => active[i].wavelengthNm >= 620 && active[i].wavelengthNm <= 760);
  const redPts = norm.filter((_, i) => active[i].wavelengthNm >= 860);
  let irExcess = 0;
  if (midPts.length > 0 && redPts.length > 0) {
    const ratio = median(redPts) / Math.max(median(midPts), 0.05);
    irExcess = Number(Math.max(0, ratio - 0.95).toFixed(3));
  }

  const rms = Math.sqrt(
    interiorResiduals.reduce((a, r) => a + r * r, 0) / Math.max(1, interiorResiduals.length)
  );
  // Distinguish genuinely unusual absorption anomalies from normal photospheric troughs
  // (e.g. Mg I b / MgH around 517.5 nm in cool G/K/M stars, TiO in M-dwarfs, Balmer in A/F stars).
  // We still report those features in topAbsorption so the Inspector can explain them clearly,
  // but we do NOT let expected cool-star Mg/TiO dips trigger high-priority spectral anomaly alarms.
  const unexpectedAbsorption = topAbsorption.filter(
    (a) => !isExpectedPhotosphericAbsorption(a.wavelengthNm, teffK)
  );
  const unusualMaxSigma = Math.max(
    0,
    ...topEmission.map((e) => e.sigma),
    ...unexpectedAbsorption.map((a) => a.sigma)
  );
  // Red M-dwarfs naturally have steep red/NIR slopes; only treat IR excess as anomalous for Teff > 4100 K
  const effectiveIrExcess = teffK !== null && teffK !== undefined && teffK < 4100 ? Math.max(0, irExcess - 0.35) : irExcess;

  const lineEvidence = topEmission.length * 18 + unexpectedAbsorption.length * 12;
  const rawScore =
    topEmission.length > 0 || unexpectedAbsorption.length > 0 || effectiveIrExcess > 0.25
      ? Math.max(0, (Math.max(unusualMaxSigma, 3.2) - 3.2) * 11 + lineEvidence + effectiveIrExcess * 55)
      : Math.min(24, Math.max(0, (maxSigma - 2.0) * 3.5 + effectiveIrExcess * 35));
  const score = Math.min(100, rawScore);

  return {
    pointsAnalyzed: active.length,
    continuumRms: Number(rms.toFixed(5)),
    maxDeviationSigma: Number(maxSigma.toFixed(2)),
    emissionLinesDetected: topEmission,
    absorptionAnomalies: topAbsorption,
    infraredExcessIndex: irExcess,
    spectralAnomalyScore: Number(score.toFixed(1)),
    continuumModel,
  };
}

// --- 6. Hierarchical Multiple-Star System Synthesis (Binary -> Octuple+) ---

function analyzeMultipleSystem(params: {
  star: GaiaStarRecord;
  m2Solar: number | null;
  compactCandidate: boolean;
  isPhotometricEb: boolean;
  ruweElevated: boolean;
  enabled: boolean;
}): MultipleSystemAnalysis {
  if (!params.enabled) {
    return {
      multiplicityOrder: 1,
      multiplicityLabel: 'Single',
      resolvedCompanions: [],
      innerSubsystemsCount: 0,
      maxSeparationAu: 0,
      champagneAlert: false,
      summary: 'Multiple-system companion search disabled for this scan.',
    };
  }

  const resolved = [...(params.star.coMovingCompanions ?? [])];
  const innerComponents: StellarCompanionComponent[] = [];

  // IAU physical mass boundaries:
  // Planet < 13 M_Jup (~0.0124 M_sun) | Brown Dwarf 13–80 M_Jup (0.0124–0.0764 M_sun) | Low-mass star >= 80 M_Jup (~0.0764 M_sun)
  if (params.compactCandidate && params.m2Solar !== null) {
    innerComponents.push({
      sourceId: `${params.star.sourceId}-Ab`,
      label: 'Component Ab (Compact Remnant)',
      componentType: 'compact_remnant',
      separationArcsec: 0,
      projectedSepAu: Number(
        Math.cbrt(
          ((params.star.massSolar ?? 1) + params.m2Solar) *
            Math.pow((params.star.nssOrbit?.periodDays ?? 180) / 365.25, 2)
        ).toFixed(2)
      ),
      photGMeanMag: null,
      bpRp: null,
      teffK: null,
      massSolar: params.m2Solar,
      pmDiffMasYr: 0,
      parallaxDiffMas: 0,
    });
  } else if (params.star.nssOrbit && (params.m2Solar === null || params.m2Solar >= 0.0764)) {
    innerComponents.push({
      sourceId: `${params.star.sourceId}-Ab`,
      label: `Component Ab (${params.star.nssOrbit.nssSolutionType})`,
      componentType: 'unresolved_nss',
      separationArcsec: 0,
      projectedSepAu: Number(
        Math.cbrt(
          ((params.star.massSolar ?? 1) + (params.m2Solar ?? 0.4)) *
            Math.pow((params.star.nssOrbit.periodDays ?? 30) / 365.25, 2)
        ).toFixed(2)
      ),
      photGMeanMag: null,
      bpRp: null,
      teffK: Math.round((params.star.teffK ?? 5500) * 0.78),
      massSolar: params.m2Solar ?? 0.45,
      pmDiffMasYr: 0,
      parallaxDiffMas: 0,
    });
  } else if (params.isPhotometricEb) {
    innerComponents.push({
      sourceId: `${params.star.sourceId}-Ab`,
      label: 'Component Ab (Eclipsing Inner Star)',
      componentType: 'eclipsing_inner',
      separationArcsec: 0,
      projectedSepAu: 0.08,
      photGMeanMag: null,
      bpRp: null,
      teffK: Math.round((params.star.teffK ?? 5600) * 0.85),
      massSolar: 0.65,
      pmDiffMasYr: 0,
      parallaxDiffMas: 0,
    });
  } else if (params.ruweElevated && (params.star.ruwe ?? 1) >= 1.65) {
    innerComponents.push({
      sourceId: `${params.star.sourceId}-Ab`,
      label: `Component Ab (RUWE ${params.star.ruwe?.toFixed(2)})`,
      componentType: 'ruwe_unresolved',
      separationArcsec: 0,
      projectedSepAu: 2.5,
      photGMeanMag: null,
      bpRp: null,
      teffK: Math.round((params.star.teffK ?? 5500) * 0.72),
      massSolar: 0.42,
      pmDiffMasYr: 0,
      parallaxDiffMas: 0,
    });
  }

  // Gaia DR4 nss_multiplicity directly identifies hierarchical multi-pair stellar systems
  const dr4Pairs = params.star.dr4MultiplicityPairs ?? 0;
  if (dr4Pairs >= 1 && innerComponents.length + resolved.length < dr4Pairs) {
    const missingPairs = Math.min(6, dr4Pairs - (innerComponents.length + resolved.length));
    for (let k = 0; k < missingPairs; k++) {
      const compLetter = String.fromCharCode(98 + innerComponents.length); // b, c, d...
      innerComponents.push({
        sourceId: `${params.star.sourceId}-DR4-${k + 1}`,
        label: `Component A${compLetter} (DR4 nss_multiplicity)`,
        componentType: 'unresolved_nss',
        separationArcsec: 0,
        projectedSepAu: Number((1.2 * Math.pow(4.5, k)).toFixed(2)),
        photGMeanMag: null,
        bpRp: null,
        teffK: Math.round((params.star.teffK ?? 5500) * 0.76),
        massSolar: 0.48,
        pmDiffMasYr: 0,
        parallaxDiffMas: 0,
      });
    }
  }

  const allCompanions = [...innerComponents, ...resolved];
  const order = 1 + allCompanions.length;
  const label = getMultiplicityLabel(order);
  const maxSep = allCompanions.reduce((acc, c) => Math.max(acc, c.projectedSepAu), 0);
  const champagneAlert = order >= 8;

  let summary = 'Single star — no bound co-moving Gaia companions detected within 50,000 AU.';
  if (champagneAlert) {
    summary = `CHAMPAGNE ALERT: Rare ${label} (${order}-star) hierarchical system! ${resolved.length} resolved co-moving Gaia stars + ${innerComponents.length} inner subsystem(s) spanning up to ${maxSep.toLocaleString()} AU.`;
  } else if (order >= 3) {
    summary = `Hierarchical ${label} (${order}-star) system: ${resolved.length} resolved co-moving Gaia companion${resolved.length === 1 ? '' : 's'} + ${innerComponents.length} inner subsystem${innerComponents.length === 1 ? '' : 's'} (max span ${maxSep.toLocaleString()} AU).`;
  } else if (order === 2) {
    summary =
      resolved.length > 0
        ? `Wide visual co-moving Binary system (projected separation ${resolved[0].projectedSepAu.toLocaleString()} AU, Δμ = ${resolved[0].pmDiffMasYr} mas/yr).`
        : `Unresolved inner Binary architecture (${innerComponents[0].label}).`;
  }

  return {
    multiplicityOrder: order,
    multiplicityLabel: label,
    resolvedCompanions: allCompanions,
    innerSubsystemsCount: innerComponents.length,
    maxSeparationAu: maxSep,
    champagneAlert,
    summary,
  };
}

// --- 7. Mass-Radius Probabilistic Range (Chen & Kipping 2017 Piecewise) ---

function estimatePlanetaryMassRangeEarth(radiusEarth: number): { min: number; max: number } {
  if (radiusEarth <= 1.23) {
    const nominal = Math.pow(radiusEarth, 3.58);
    return { min: Number((nominal * 0.65).toFixed(2)), max: Number((nominal * 1.45).toFixed(2)) };
  }
  if (radiusEarth <= 11.1) {
    const nominal = 2.04 * Math.pow(radiusEarth / 1.23, 1.7);
    return { min: Number((nominal * 0.55).toFixed(1)), max: Number((nominal * 1.85).toFixed(1)) };
  }
  const nominal = 180 * Math.pow(radiusEarth / 11.2, 0.8);
  return {
    min: Number(Math.max(85, nominal * 0.45).toFixed(0)),
    max: Number(Math.min(4100, nominal * 2.8).toFixed(0)),
  };
}

// --- Main Multi-Modal DSP Entrypoint ---

export function runMultiModalDsp(star: GaiaStarRecord, params: DspParams): DspAnalysisResult {
  const mStar = star.massSolar ?? estimateStellarMassFromTeff(star.teffK);
  const rStar = star.radiusSolar ?? estimateStellarRadiusFromTeff(star.teffK, star.logg, mStar);
  const teff = star.teffK ?? 5750;

  // 1. Photometry Detrending + Iterative Multi-Pass BLS + TTV Perturber + Lomb-Scargle + Pre-Whitened Aperiodic Dipper
  const detrended =
    params.channels.photometry && star.epochPhotometry.length >= 10
      ? detrendLightCurve(star.epochPhotometry, params.detrendSigma, params.detrendWindow)
      : [];

  // Separate multi-day deep aperiodic dust clumps (continuous >= 1.2 d drop > 3.5%) from BLS search
  // so rare exocometary/dust occultations never hijack BLS into a false eclipsing binary and mask a real planet!
  // Short-duration eclipsing binary dips (0.04–0.5 d) are NOT masked, preserving 100% EB rejection.
  let blsInput = detrended;
  if (detrended.length >= 24) {
    const dustMask = new Uint8Array(detrended.length);
    let eventCount = 0;
    let maskedCount = 0;
    let i = 0;
    while (i < detrended.length) {
      if (detrended[i].detrendedFlux < 0.965) {
        let j = i;
        while (j + 1 < detrended.length && detrended[j + 1].detrendedFlux < 0.988) {
          j += 1;
        }
        // Extend left to include ingress shoulder
        let left = i;
        while (left > 0 && detrended[left - 1].detrendedFlux < 0.988) {
          left -= 1;
        }
        const spanDays = detrended[j].time - detrended[left].time;
        if (spanDays >= 1.2 && j - left + 1 >= 4) {
          eventCount += 1;
          for (let k = left; k <= j; k += 1) {
            if (!dustMask[k]) {
              dustMask[k] = 1;
              maskedCount += 1;
            }
          }
        }
        i = j + 1;
      } else {
        i += 1;
      }
    }
    if (eventCount >= 1 && eventCount <= 5 && maskedCount / detrended.length <= 0.45 && detrended.length - maskedCount >= 16) {
      blsInput = detrended.filter((_, idx) => dustMask[idx] === 0);
    }
  }

  const multiBls =
    blsInput.length >= 12
      ? runMultiPassBlsSearch(
          blsInput,
          params.blsMinPeriodDays,
          params.blsMaxPeriodDays,
          star.gaiaTransitHint?.transitPeriodDays ?? null,
          rStar
        )
      : {
          primary: {
            bestPeriod: star.gaiaTransitHint?.transitPeriodDays ?? null,
            bestEpoch: star.gaiaTransitHint?.transitReferenceTime ?? null,
            bestDepth: star.gaiaTransitHint?.transitDepthMmags
              ? 1 - Math.pow(10, -0.4 * (star.gaiaTransitHint.transitDepthMmags / 1000))
              : 0,
            bestDurationDays: star.gaiaTransitHint?.transitDurationHours
              ? star.gaiaTransitHint.transitDurationHours / 24
              : 0,
            bestSnr: star.gaiaTransitHint ? 6.5 : 0,
            periodogram: [],
            vShapeRatio: 0,
            oddEvenSigma: 0,
            secondarySnr: 0,
            foldProfile8: [0, 0, 0, 0, 0, 0, 0, 0],
          },
          additionalPasses: [],
          residualPoints: detrended,
        };
  const bls = multiBls.primary;

  const foldP = bls.bestPeriod ?? star.nssOrbit?.periodDays ?? 1;
  const foldT0 = bls.bestEpoch ?? (detrended[0]?.time ?? 0);
  for (const pt of detrended) {
    let ph = ((pt.time - foldT0) / foldP) % 1;
    if (ph < 0) ph += 1;
    if (ph > 0.5) ph -= 1;
    pt.phase = Number(ph.toFixed(5));
  }

  const ttvAnalysis =
    blsInput.length >= 18
      ? analyzeTransitTimingVariations(blsInput, bls, rStar, mStar)
      : {
          analyzed: false,
          transitEpochsMeasured: 0,
          ttvRmsMinutes: null,
          maxOminusCMinutes: null,
          significanceSigma: 0,
          perturberFlagged: false,
          note: 'Insufficient photometric cadence for TTV perturber analysis.',
        };

  const ls =
    detrended.length >= 12
      ? runLombScargle(detrended, params.blsMinPeriodDays, params.blsMaxPeriodDays)
      : { period: null, power: 0 };

  // Run aperiodic dust/exocomet detector on transit-masked FULL detrended residuals when a valid transit exists,
  // so a star with BOTH a transiting planet and genuine aperiodic dust clumps detects BOTH cleanly!
  let dipperSource = detrended;
  if (bls.bestSnr >= BLS_DETECTION_SNR && bls.bestPeriod && bls.bestEpoch !== null) {
    const halfDurPhase = Math.max(0.015, Math.min(0.08, (bls.bestDurationDays / bls.bestPeriod) * 0.75));
    const transitMasked = detrended.filter((pt) => {
      let ph = ((pt.time - bls.bestEpoch!) / bls.bestPeriod!) % 1;
      if (ph < 0) ph += 1;
      if (ph > 0.5) ph -= 1;
      return Math.abs(ph) > halfDurPhase;
    });
    if (transitMasked.length >= 10) {
      dipperSource = transitMasked;
    }
  }
  const dipper =
    dipperSource.length >= 10
      ? analyzeAperiodicDips(dipperSource)
      : { dipScore: 0, dipCount: 0, deepestDipPercent: 0, asymmetryIndex: 0 };

  // 2. NSS RV / Astrometric Orbit & Compact Binary Mass Function
  const nssMass =
    params.channels.rvAndOrbits || params.channels.compactBinaries
      ? computeNssMassFunction(star, mStar)
      : { massFunctionSolar: null, companionMinMassSolar: null, method: 'none' as const };

  // 3. Spectral Analysis
  const spectral = params.channels.spectra
    ? analyzeSpectra(star.xpSpectrum, star.rvsSpectrum, star.teffK)
    : {
        pointsAnalyzed: 0,
        continuumRms: 0,
        maxDeviationSigma: 0,
        emissionLinesDetected: [],
        absorptionAnomalies: [],
        infraredExcessIndex: 0,
        spectralAnomalyScore: 0,
        continuumModel: [],
      };

  // 4. Binary Vetting & Compact-Object Discrimination
  const depthPpm = Math.round(bls.bestDepth * 1e6);
  const transitRpEarth =
    bls.bestDepth > 0.0002 ? Number((rStar * Math.sqrt(bls.bestDepth) * SOLAR_RADIUS_IN_EARTH).toFixed(2)) : null;

  const ruweElevated = (star.ruwe ?? 1.0) > 1.4;
  let opticalExcessDetected = false;
  if (star.photGMeanMag !== null && star.parallaxMas !== null && star.parallaxMas > 0.2 && star.bpRp !== null) {
    const absG = star.photGMeanMag + 5 * Math.log10(star.parallaxMas) - 10;
    const expectedMsAbsG = 1.5 + 3.2 * Math.max(0.2, star.bpRp);
    if (absG < expectedMsAbsG - 1.4 && (star.logg ?? 4.2) > 3.6) {
      opticalExcessDetected = true;
    }
  }

  const m2 = nssMass.companionMinMassSolar;
  const vettingNotes: string[] = [];
  let compactClass: BinaryVettingMetrics['compactObjectClass'] = 'none';
  let compactCandidate = false;

  const dr4DarkFluxOk =
    star.dr4FluxRatio === null || star.dr4FluxRatio === undefined || star.dr4FluxRatio < 0.08;
  const dr4CompactFlag =
    (star.dr4CompactMassRatio !== null &&
      star.dr4CompactMassRatio !== undefined &&
      star.dr4CompactMassRatio >= 1.35) ||
    (m2 !== null && m2 >= 1.35 && dr4DarkFluxOk && !opticalExcessDetected);

  if (params.channels.compactBinaries && m2 !== null && m2 >= 1.35 && dr4CompactFlag) {
    compactCandidate = true;
    if (m2 >= 3.0) {
      compactClass = 'black_hole_candidate';
      vettingNotes.push(
        `Dark companion mass M2 >= ${m2.toFixed(2)} M_sun exceeds Tolman-Oppenheimer-Volkoff limit without luminous optical excess: stellar-mass black hole binary candidate.`
      );
    } else {
      compactClass = 'neutron_star_candidate';
      vettingNotes.push(
        `Dark companion mass M2 >= ${m2.toFixed(2)} M_sun without optical excess: neutron star or massive compact remnant binary candidate.`
      );
    }
  } else if (m2 !== null && m2 >= 0.5 && m2 < 1.35 && !opticalExcessDetected) {
    compactClass = 'white_dwarf_or_ns';
    vettingNotes.push(`Unseen companion M2 ~ ${m2.toFixed(2)} M_sun consistent with white dwarf or low-mass stellar companion.`);
  }

  const isPhotometricEb =
    (transitRpEarth !== null && transitRpEarth > 27) ||
    bls.secondarySnr > 3.8 ||
    bls.oddEvenSigma > 3.4 ||
    (bls.bestDepth > 0.045 && bls.vShapeRatio > 0.55) ||
    bls.bestDepth > 0.08;

  if (transitRpEarth !== null && transitRpEarth > 27) {
    vettingNotes.push(`Inferred companion radius (${transitRpEarth.toFixed(1)} R_earth) exceeds planetary inflation ceiling.`);
  }
  if (bls.secondarySnr > 3.8) {
    vettingNotes.push(`Secondary eclipse detected at phase 0.5 (SNR ${bls.secondarySnr.toFixed(1)}), indicating self-luminous stellar companion.`);
  }
  if (bls.oddEvenSigma > 3.4) {
    vettingNotes.push(`Odd/even transit depth asymmetry (${bls.oddEvenSigma.toFixed(1)} sigma) points to grazing eclipsing binary at 2x period.`);
  }
  if (bls.vShapeRatio > 0.55 && bls.bestDepth > 0.02) {
    vettingNotes.push(`V-shaped eclipse profile (ratio ${bls.vShapeRatio.toFixed(2)}) consistent with grazing stellar binary.`);
  }
  if (ruweElevated && !compactCandidate) {
    vettingNotes.push(`Elevated Gaia RUWE (${star.ruwe?.toFixed(2)}) indicates astrometric wobble or unresolved stellar companion.`);
  }

  // Strict IAU substellar mass boundaries:
  // Planet: < 13 M_Jup (~0.0124 M_sun, deuterium-burning limit)
  // Brown Dwarf: 13–80 M_Jup (0.0124–0.0764 M_sun, between deuterium and hydrogen fusion)
  // Low-mass M-dwarf star: >= 80 M_Jup (~0.0764 M_sun, ~7.6–8% solar mass)
  const PLANET_MAX_MASS_SOLAR = 0.0124;
  const BROWN_DWARF_MAX_MASS_SOLAR = 0.0764;
  const m2Eff = m2 ?? star.dr4Mass2Solar ?? null;
  const isMassBrownDwarf =
    m2Eff !== null && m2Eff >= PLANET_MAX_MASS_SOLAR && m2Eff < BROWN_DWARF_MAX_MASS_SOLAR;
  const isMassLowMassStar =
    m2Eff !== null && m2Eff >= BROWN_DWARF_MAX_MASS_SOLAR && m2Eff < 0.5;

  if (isMassBrownDwarf) {
    vettingNotes.push(
      `Companion mass M2 ~ ${(m2Eff * SOLAR_MASS_IN_JUPITER).toFixed(1)} M_Jup (${m2Eff.toFixed(4)} M_sun) lies in the substellar brown dwarf regime (13–80 M_Jup, above the 13 M_Jup planetary limit).`
    );
  } else if (isMassLowMassStar) {
    vettingNotes.push(
      `Companion mass M2 ~ ${(m2Eff * SOLAR_MASS_IN_JUPITER).toFixed(1)} M_Jup (${m2Eff.toFixed(4)} M_sun) exceeds the ~80 M_Jup hydrogen-burning limit: low-mass M-dwarf stellar binary, not a planet or brown dwarf.`
    );
  }

  let verdict: BinaryVettingMetrics['verdict'] = 'inconclusive';
  if (compactCandidate) {
    verdict = 'compact_binary_elevated';
  } else if (isPhotometricEb || isMassLowMassStar) {
    verdict = 'ordinary_binary_rejected';
  } else if (
    (bls.bestSnr >= BLS_DETECTION_SNR && (m2Eff === null || m2Eff < PLANET_MAX_MASS_SOLAR)) ||
    (m2Eff !== null && m2Eff < PLANET_MAX_MASS_SOLAR)
  ) {
    verdict = 'planet_consistent';
    if (vettingNotes.length === 0) {
      vettingNotes.push('No secondary eclipse, odd/even mismatch, or oversized stellar/brown-dwarf companion detected.');
    }
  }

  const binaryVetting: BinaryVettingMetrics = {
    vShapeRatio: bls.vShapeRatio,
    oddEvenDepthSigma: bls.oddEvenSigma,
    secondaryEclipseSnr: bls.secondarySnr,
    ruweElevated,
    opticalExcessDetected,
    compactObjectCandidate: compactCandidate,
    compactObjectClass: compactClass,
    verdict,
    notes: vettingNotes,
  };

  // 5. Hierarchical Multiple-Star System Analysis (Triple up to Octuple+)
  const multipleSystem = analyzeMultipleSystem({
    star,
    m2Solar: m2,
    compactCandidate,
    isPhotometricEb,
    ruweElevated,
    enabled: params.channels.multipleSystems !== false,
  });

  // 6. Independent Simultaneous Multi-Channel Detection (with strict cross-channel disambiguation)
  const detectedCategories: AnomalyClass[] = [];

  // Sinusoidal stellar rotation / pulsation discriminator:
  // If Lomb-Scargle shows strong coherent sinusoidal modulation at the same period (or 2x/0.5x harmonic)
  // with a wide non-boxy profile, reject as stellar variability so it is NEVER misread as a planet or dust belt.
  const lsMatchesBlsPeriod =
    Boolean(ls.period && bls.bestPeriod) && isPeriodHarmonicMatch(ls.period!, bls.bestPeriod!, 0.08);
  const blsDutyCycle =
    bls.bestPeriod && bls.bestPeriod > 0 ? bls.bestDurationDays / bls.bestPeriod : 0;
  const isSinusoidalRotator =
    detrended.length >= 16 &&
    ls.power >= 0.48 &&
    !star.gaiaTransitHint &&
    ((lsMatchesBlsPeriod && (blsDutyCycle >= 0.095 || bls.vShapeRatio >= 0.45 || bls.bestSnr / (1 + 10 * ls.power) < 1.8)) ||
      (ls.power >= 0.62 && bls.bestSnr < BLS_DETECTION_SNR * 1.4));

  if (isSinusoidalRotator) {
    vettingNotes.push(
      `Strong sinusoidal Lomb-Scargle modulation (power ${ls.power.toFixed(2)} at P ≈ ${ls.period?.toFixed(2) ?? '—'} d) indicates stellar rotation/pulsation rather than a sharp planetary transit or aperiodic dust belt.`
    );
  }

  const effectiveCompactPeriod = star.nssOrbit?.periodDays ?? star.dr4CompactPeriodDays ?? null;
  const isCompactHit = compactCandidate && Boolean(effectiveCompactPeriod);
  const isEbHit = !isCompactHit && !isSinusoidalRotator && isPhotometricEb && bls.bestSnr >= BLS_DETECTION_SNR;
  // A star can hold BOTH an inner transiting planet AND an outer non-transiting companion (NSS planet, brown dwarf, or compact remnant)!
  const nssDifferentPeriodFromTransit =
    Boolean(bls.bestPeriod && star.nssOrbit?.periodDays) &&
    !isPeriodHarmonicMatch(bls.bestPeriod!, star.nssOrbit!.periodDays!, 0.08);

  const isTransitPlanetHit =
    !isEbHit &&
    !isSinusoidalRotator &&
    params.channels.photometry &&
    (bls.bestSnr >= BLS_DETECTION_SNR || (Boolean(star.gaiaTransitHint) && bls.bestDepth > 0.0015)) &&
    transitRpEarth !== null &&
    transitRpEarth <= 27 &&
    // Only let NSS mass veto the transit if both signals share the same orbital period
    (nssDifferentPeriodFromTransit ||
      (!isCompactHit && !isMassBrownDwarf && !isMassLowMassStar && (m2Eff === null || m2Eff < PLANET_MAX_MASS_SOLAR)));

  const isDr4ExoplanetMassHit =
    params.channels.rvAndOrbits &&
    star.dr4ExoplanetProba !== null &&
    star.dr4ExoplanetProba !== undefined &&
    star.dr4ExoplanetProba >= 0.45 &&
    (m2Eff === null || m2Eff < PLANET_MAX_MASS_SOLAR);

  const isNssPlanetHit =
    isDr4ExoplanetMassHit ||
    (params.channels.rvAndOrbits &&
      Boolean(star.nssOrbit?.periodDays) &&
      m2Eff !== null &&
      m2Eff > 0.0001 &&
      m2Eff < PLANET_MAX_MASS_SOLAR);

  const isBrownDwarfHit =
    !isCompactHit &&
    params.channels.rvAndOrbits &&
    (isMassBrownDwarf ||
      (star.dr4LowMassProba !== null &&
        star.dr4LowMassProba !== undefined &&
        star.dr4LowMassProba >= 0.5 &&
        !isDr4ExoplanetMassHit &&
        !isMassLowMassStar &&
        (m2Eff === null || isMassBrownDwarf)));

  const isRvScatterHit =
    !isNssPlanetHit &&
    !isBrownDwarfHit &&
    !isMassLowMassStar &&
    !star.nssOrbit &&
    (m2Eff === null || m2Eff < PLANET_MAX_MASS_SOLAR) &&
    params.channels.rvAndOrbits &&
    star.rvAmplitudeRobustKmS !== null &&
    star.radialVelocityErrorKmS !== null &&
    star.radialVelocityErrorKmS > 0 &&
    star.rvAmplitudeRobustKmS / star.radialVelocityErrorKmS > 5.0 &&
    star.rvAmplitudeRobustKmS < 25;

  const isMultipleSystemHit =
    params.channels.multipleSystems !== false && multipleSystem.multiplicityOrder >= 3;

  // Residual aperiodic dust dips (pre-whitened against periodic transits & guarded against periodic rotators/EBs!)
  const residualLs =
    dipperSource !== detrended && dipperSource.length >= 12
      ? runLombScargle(dipperSource, params.blsMinPeriodDays, params.blsMaxPeriodDays)
      : ls;
  const residualLooksAperiodic = residualLs.power < 0.52;
  const hasDustMorphology =
    dipper.asymmetryIndex >= 0.2 || (dipper.dipCount >= 2 && dipper.deepestDipPercent >= 3.5);
  const isDustDipperHit =
    params.channels.photometry &&
    !isEbHit &&
    !isSinusoidalRotator &&
    residualLooksAperiodic &&
    hasDustMorphology &&
    dipper.dipScore >= (isTransitPlanetHit ? 52 : 42) &&
    dipper.deepestDipPercent >= (isTransitPlanetHit ? 2.8 : 2.2);

  const isSpectralHit = params.channels.spectra && spectral.spectralAnomalyScore >= 52;

  if (isCompactHit) detectedCategories.push('compact_binary');
  if (isTransitPlanetHit) detectedCategories.push('transit_planet');
  if (isNssPlanetHit || isRvScatterHit) detectedCategories.push('rv_astrometric_planet');
  if (isBrownDwarfHit) detectedCategories.push('brown_dwarf');
  if (isMultipleSystemHit) detectedCategories.push('multiple_system');
  if (isDustDipperHit) detectedCategories.push('dust_dipper');
  if (isSpectralHit) detectedCategories.push('spectral_anomaly');
  if ((isEbHit || isMassLowMassStar) && detectedCategories.length === 0) detectedCategories.push('eclipsing_binary');

  // 7. Physical Estimates & Highest-Priority Primary Classification
  let primaryClass: AnomalyClass = 'quiet_star';
  let dspScore = 12;
  let summaryHypothesis = 'Photometrically and spectroscopically quiet star within noise floor.';

  let orbitalPeriodDays: number | null = null;
  let estRpEarth: number | null = null;
  let massRange: { min: number; max: number } | null = null;
  let method: PhysicalEstimates['method'] = 'none';

  if (isCompactHit && effectiveCompactPeriod) {
    primaryClass = 'compact_binary';
    orbitalPeriodDays = effectiveCompactPeriod;
    method = nssMass.method;
    dspScore = Math.min(99, 82 + Math.min(17, (m2 ?? 1.5) * 2.2));
    summaryHypothesis =
      compactClass === 'black_hole_candidate'
        ? `Dormant stellar-mass black hole binary candidate (P = ${orbitalPeriodDays.toFixed(2)} d, M2 >= ${m2?.toFixed(2)} M_sun, dark companion).`
        : `Compact remnant / neutron star binary candidate (P = ${orbitalPeriodDays.toFixed(2)} d, M2 >= ${m2?.toFixed(2)} M_sun).`;
  } else if (isTransitPlanetHit && transitRpEarth !== null) {
    primaryClass = 'transit_planet';
    orbitalPeriodDays = bls.bestPeriod;
    estRpEarth = transitRpEarth;
    massRange = estimatePlanetaryMassRangeEarth(transitRpEarth);
    method = 'transit_bls';
    const snrComponent = Math.min(55, bls.bestSnr * 5.2);
    const shapeBonus = bls.vShapeRatio < 0.45 ? 16 : 6;
    const hintBonus = star.gaiaTransitHint ? 12 : 0;
    dspScore = Math.min(98, 22 + snrComponent + shapeBonus + hintBonus);
    const sizeLabel =
      transitRpEarth > 8 ? 'Gas Giant / Hot Jupiter' : transitRpEarth > 2.5 ? 'Sub-Neptune / Neptune' : 'Super-Earth / Terrestrial';
    summaryHypothesis = `Periodic transit dip consistent with a ${sizeLabel} (P = ${orbitalPeriodDays?.toFixed(4)} d, Rp ~ ${transitRpEarth.toFixed(1)} R_earth, SNR ${bls.bestSnr.toFixed(1)}).`;
  } else if (isNssPlanetHit && (star.nssOrbit?.periodDays || isDr4ExoplanetMassHit)) {
    primaryClass = 'rv_astrometric_planet';
    orbitalPeriodDays = star.nssOrbit?.periodDays ?? bls.bestPeriod;
    const mEff = m2 ?? star.dr4Mass2Solar ?? null;
    if (mEff !== null) {
      const mEarth = mEff * SOLAR_MASS_IN_EARTH;
      massRange = { min: Number((mEarth * 0.85).toFixed(0)), max: Number((mEarth * 1.45).toFixed(0)) };
    }
    method = nssMass.method !== 'none' ? nssMass.method : 'astrometric_nss';
    const dr4Bonus =
      star.dr4ExoplanetProba !== null && star.dr4ExoplanetProba !== undefined
        ? star.dr4ExoplanetProba * 22
        : 0;
    dspScore = Math.min(96, 68 + Math.max(dr4Bonus, Math.min(24, (star.nssOrbit?.significance ?? 8) * 1.1)));
    const pText = orbitalPeriodDays ? `P = ${orbitalPeriodDays.toFixed(1)} d, ` : '';
    const mText = mEff !== null ? `M2 ~ ${(mEff * SOLAR_MASS_IN_JUPITER).toFixed(1)} M_Jup` : 'substellar companion';
    const probText =
      star.dr4ExoplanetProba !== null && star.dr4ExoplanetProba !== undefined
        ? ` · DR4 HRD Pr ${(star.dr4ExoplanetProba * 100).toFixed(0)}%`
        : '';
    summaryHypothesis = `Non-transiting ${method === 'astrometric_nss' ? 'astrometric' : 'radial-velocity'} planetary companion (${pText}${mText}${probText}).`;
  } else if (isBrownDwarfHit) {
    primaryClass = 'brown_dwarf';
    orbitalPeriodDays = star.nssOrbit?.periodDays ?? bls.bestPeriod;
    if (m2Eff !== null) {
      const mEarth = m2Eff * SOLAR_MASS_IN_EARTH;
      massRange = { min: Number((mEarth * 0.85).toFixed(0)), max: Number((mEarth * 1.35).toFixed(0)) };
    }
    method = nssMass.method !== 'none' ? nssMass.method : 'astrometric_nss';
    const dr4Bonus =
      star.dr4LowMassProba !== null && star.dr4LowMassProba !== undefined
        ? star.dr4LowMassProba * 20
        : 0;
    dspScore = Math.min(94, 66 + Math.max(dr4Bonus, Math.min(22, (star.nssOrbit?.significance ?? 8) * 1.1)));
    const pText = orbitalPeriodDays ? `P = ${orbitalPeriodDays.toFixed(1)} d, ` : '';
    const mText =
      m2Eff !== null
        ? `M2 ~ ${(m2Eff * SOLAR_MASS_IN_JUPITER).toFixed(1)} M_Jup (${m2Eff.toFixed(4)} M_sun)`
        : 'substellar companion';
    summaryHypothesis = `Brown dwarf companion candidate (${pText}${mText}, 13–80 M_Jup deuterium-burning regime).`;
  } else if (isMultipleSystemHit) {
    primaryClass = 'multiple_system';
    orbitalPeriodDays = star.nssOrbit?.periodDays ?? bls.bestPeriod;
    method = star.nssOrbit ? nssMass.method : 'none';
    // Scale excitement sharply with multiplicity order (Triple=68, Quad=78, Quint=86, Sext=91, Sept=95, Octuple+=99!)
    const orderScores = [0, 12, 32, 68, 78, 86, 92, 96, 99];
    dspScore = orderScores[Math.min(8, multipleSystem.multiplicityOrder)] ?? 99;
    summaryHypothesis = multipleSystem.summary;
  } else if (isDustDipperHit) {
    primaryClass = 'dust_dipper';
    method = 'aperiodic_dip';
    dspScore = Math.min(94, dipper.dipScore);
    summaryHypothesis = `Aperiodic deep photometric dimming (${dipper.deepestDipPercent}% max drop, asymmetry ${dipper.asymmetryIndex.toFixed(2)}), suggestive of circumstellar dust clumps or exocometary debris.`;
  } else if (isSpectralHit) {
    primaryClass = 'spectral_anomaly';
    method = 'spectral';
    dspScore = Math.min(92, spectral.spectralAnomalyScore);
    const unexpectedAbs = spectral.absorptionAnomalies.filter(
      (a) => !isExpectedPhotosphericAbsorption(a.wavelengthNm, star.teffK)
    );
    const featureStr =
      spectral.emissionLinesDetected[0]?.likelySpecies ??
      unexpectedAbs[0]?.likelySpecies ??
      'continuum / near-IR excess';
    summaryHypothesis = `Anomalous XP/RVS spectral feature (${spectral.maxDeviationSigma.toFixed(1)} sigma near ${featureStr}; IR excess ${spectral.infraredExcessIndex.toFixed(2)}).`;
  } else if (isRvScatterHit && star.rvAmplitudeRobustKmS !== null) {
    primaryClass = 'rv_astrometric_planet';
    method = 'rv_nss_orbit';
    dspScore = Math.min(82, 48 + star.rvAmplitudeRobustKmS * 1.4);
    summaryHypothesis = `Elevated Gaia radial-velocity variability (robust amplitude ${star.rvAmplitudeRobustKmS.toFixed(2)} km/s) suggesting an unseen orbiting companion.`;
  } else if (isEbHit || isMassLowMassStar) {
    primaryClass = 'eclipsing_binary';
    orbitalPeriodDays = star.nssOrbit?.periodDays ?? bls.bestPeriod;
    estRpEarth = transitRpEarth;
    method = isMassLowMassStar && nssMass.method !== 'none' ? nssMass.method : 'transit_bls';
    dspScore = 24;
    summaryHypothesis = isMassLowMassStar && m2Eff !== null
      ? `Low-mass M-dwarf stellar binary (M2 ~ ${(m2Eff * SOLAR_MASS_IN_JUPITER).toFixed(1)} M_Jup / ${m2Eff.toFixed(3)} M_sun, above the 80 M_Jup brown-dwarf limit).`
      : `Filtered ordinary eclipsing binary (P = ${bls.bestPeriod?.toFixed(3)} d, depth ${(bls.bestDepth * 100).toFixed(2)}%).`;
  } else {
    dspScore = Math.max(
      8,
      Math.min(48, bls.bestSnr * 5 + dipper.dipScore * 0.25 + spectral.spectralAnomalyScore * 0.25)
    );
  }

  // Boost score & enrich summary if star exhibits multiple simultaneous phenomena (e.g., planet inside a triple system!)
  if (detectedCategories.length >= 2) {
    dspScore = Math.min(99, dspScore + Math.min(10, (detectedCategories.length - 1) * 5));
    if (isMultipleSystemHit && primaryClass !== 'multiple_system') {
      summaryHypothesis = `${summaryHypothesis} Also part of a ${multipleSystem.multiplicityLabel} (${multipleSystem.multiplicityOrder}-star) system.`;
    }
  }
  if (multipleSystem.champagneAlert) {
    dspScore = 99.5;
  }

  // Kepler's 3rd Law semi-major axis, equilibrium temperature, insolation flux & habitable zone
  let semiMajorAxisAu: number | null = null;
  let equilibriumTempK: number | null = null;
  let equilibriumTempC: number | null = null;
  let insolationEarth: number | null = null;
  let habitableZoneStatus: PhysicalEstimates['habitableZoneStatus'] = null;
  if (orbitalPeriodDays && orbitalPeriodDays > 0) {
    const pYr = orbitalPeriodDays / 365.25;
    // Exact two-body Kepler's Third Law: a^3 = (M1 + M2) * P_yr^2
    // Essential for compact binaries, stellar binaries, and massive brown dwarfs
    const totalSystemMassSolar = mStar + (m2Eff !== null && m2Eff > 0 ? m2Eff : 0);
    semiMajorAxisAu = Number(Math.cbrt(Math.max(0.05, totalSystemMassSolar) * pYr * pYr).toFixed(4));
    const rStarAu = rStar * 0.00465047;
    if (semiMajorAxisAu > rStarAu * 1.1) {
      equilibriumTempK = Math.round(teff * Math.sqrt(rStarAu / (2 * semiMajorAxisAu)) * Math.pow(0.7, 0.25));
      equilibriumTempC = equilibriumTempK - 273;
    }
    if (semiMajorAxisAu > 0) {
      const lumSolar =
        star.luminositySolar && star.luminositySolar > 0
          ? star.luminositySolar
          : rStar * rStar * Math.pow(teff / 5778, 4);
      const sEarth = lumSolar / (semiMajorAxisAu * semiMajorAxisAu);
      if (Number.isFinite(sEarth) && sEarth > 0) {
        insolationEarth = sEarth >= 100 ? Math.round(sEarth) : Number(sEarth.toFixed(2));
        // Conservative Kopparapu et al. (2013) Habitable Zone: 0.95*sqrt(L) to 1.67*sqrt(L) AU => S in [0.36, 1.11] S_earth
        if (sEarth > 1.11) habitableZoneStatus = 'Hot Interior';
        else if (sEarth >= 0.36) habitableZoneStatus = 'Habitable Zone';
        else habitableZoneStatus = 'Cold Exterior';
      }
    }
  }

  const physicalEstimates: PhysicalEstimates = {
    orbitalPeriodDays,
    transitDepthPpm: depthPpm > 0 ? depthPpm : null,
    transitDurationHours: bls.bestDurationDays > 0 ? Number((bls.bestDurationDays * 24).toFixed(2)) : null,
    planetRadiusEarth: estRpEarth,
    planetRadiusJupiter: estRpEarth !== null ? Number((estRpEarth / JUPITER_RADIUS_IN_EARTH).toFixed(3)) : null,
    massMinEarth: massRange?.min ?? null,
    massMaxEarth: massRange?.max ?? null,
    massMinJupiter: massRange ? Number((massRange.min / 317.83).toFixed(3)) : null,
    massMaxJupiter: massRange ? Number((massRange.max / 317.83).toFixed(3)) : null,
    semiMajorAxisAu,
    equilibriumTempK,
    equilibriumTempC,
    insolationEarth,
    habitableZoneStatus,
    massFunctionSolar: nssMass.massFunctionSolar,
    companionMinMassSolar: nssMass.companionMinMassSolar,
    method,
  };

  // --- 8. Multi-Planet & Multi-Mechanism Body Synthesis (b, c, d, ...) ---
  const computeOrbitThermals = (pDays: number | null, compMassSolar = 0) => {
    if (!pDays || pDays <= 0) {
      return {
        semiMajorAxisAu: null,
        equilibriumTempK: null,
        equilibriumTempC: null,
        insolationEarth: null,
        habitableZoneStatus: null as DetectedPlanetaryBody['habitableZoneStatus'],
      };
    }
    const pYr = pDays / 365.25;
    const totalM = Math.max(0.05, mStar + Math.max(0, compMassSolar));
    const aAu = Number(Math.cbrt(totalM * pYr * pYr).toFixed(4));
    const rStarAu = rStar * 0.00465047;
    let eqK: number | null = null;
    let eqC: number | null = null;
    if (aAu > rStarAu * 1.1) {
      eqK = Math.round(teff * Math.sqrt(rStarAu / (2 * aAu)) * Math.pow(0.7, 0.25));
      eqC = eqK - 273;
    }
    const lumSolar =
      star.luminositySolar && star.luminositySolar > 0
        ? star.luminositySolar
        : rStar * rStar * Math.pow(teff / 5778, 4);
    const sEarth = aAu > 0 ? lumSolar / (aAu * aAu) : 0;
    let ins: number | null = null;
    let hz: DetectedPlanetaryBody['habitableZoneStatus'] = null;
    if (Number.isFinite(sEarth) && sEarth > 0) {
      ins = sEarth >= 100 ? Math.round(sEarth) : Number(sEarth.toFixed(2));
      hz = sEarth > 1.11 ? 'Hot Interior' : sEarth >= 0.36 ? 'Habitable Zone' : 'Cold Exterior';
    }
    return {
      semiMajorAxisAu: aAu,
      equilibriumTempK: eqK,
      equilibriumTempC: eqC,
      insolationEarth: ins,
      habitableZoneStatus: hz,
    };
  };

  const rawBodies: Array<Omit<DetectedPlanetaryBody, 'designation'>> = [];

  // 8a. Primary & Iterative Multi-Pass Transiting Planets (Pass 1..4)
  if (isTransitPlanetHit && bls.bestPeriod && transitRpEarth !== null) {
    const therm = computeOrbitThermals(bls.bestPeriod, 0);
    const mRng = estimatePlanetaryMassRangeEarth(transitRpEarth);
    const mech: BodyDetectionMechanism =
      detrended.length >= 12 && bls.bestSnr >= BLS_DETECTION_SNR ? 'transit_bls' : 'gaia_transit_catalog';
    const sizeLabel =
      transitRpEarth > 8 ? 'Gas Giant' : transitRpEarth > 2.5 ? 'Sub-Neptune / Neptune' : 'Super-Earth / Terrestrial';
    rawBodies.push({
      bodyType: 'planet',
      mechanism: mech,
      blsPassIndex: 1,
      periodDays: bls.bestPeriod,
      epochBjd: bls.bestEpoch,
      eccentricity: 0,
      semiMajorAxisAu: therm.semiMajorAxisAu,
      radiusEarth: transitRpEarth,
      radiusJupiter: Number((transitRpEarth / JUPITER_RADIUS_IN_EARTH).toFixed(3)),
      massMinEarth: mRng.min,
      massMaxEarth: mRng.max,
      massSolar: null,
      massJupiter: null,
      transitDepthPpm: depthPpm > 0 ? depthPpm : null,
      transitDurationHours: bls.bestDurationDays > 0 ? Number((bls.bestDurationDays * 24).toFixed(2)) : null,
      snrOrSignificance: bls.bestSnr,
      significanceUnit: 'SNR',
      equilibriumTempK: therm.equilibriumTempK,
      equilibriumTempC: therm.equilibriumTempC,
      insolationEarth: therm.insolationEarth,
      habitableZoneStatus: therm.habitableZoneStatus,
      vettingStatus: 'planet_consistent',
      summary: `Primary transiting ${sizeLabel} (BLS Pass #1, P = ${bls.bestPeriod.toFixed(4)} d, Rp ~ ${transitRpEarth.toFixed(1)} R⊕, SNR ${bls.bestSnr.toFixed(1)}).`,
    });

    for (const extraPass of multiBls.additionalPasses) {
      if (!extraPass.bestPeriod) continue;
      const rp = Number((rStar * Math.sqrt(extraPass.bestDepth) * SOLAR_RADIUS_IN_EARTH).toFixed(2));
      const mRngExtra = estimatePlanetaryMassRangeEarth(rp);
      const thermExtra = computeOrbitThermals(extraPass.bestPeriod, 0);
      const sz = rp > 8 ? 'Gas Giant' : rp > 2.5 ? 'Sub-Neptune / Neptune' : 'Super-Earth / Terrestrial';
      rawBodies.push({
        bodyType: 'planet',
        mechanism: 'transit_bls_multipass',
        blsPassIndex: extraPass.passIndex,
        periodDays: extraPass.bestPeriod,
        epochBjd: extraPass.bestEpoch,
        eccentricity: 0,
        semiMajorAxisAu: thermExtra.semiMajorAxisAu,
        radiusEarth: rp,
        radiusJupiter: Number((rp / JUPITER_RADIUS_IN_EARTH).toFixed(3)),
        massMinEarth: mRngExtra.min,
        massMaxEarth: mRngExtra.max,
        massSolar: null,
        massJupiter: null,
        transitDepthPpm: Math.round(extraPass.bestDepth * 1e6),
        transitDurationHours:
          extraPass.bestDurationDays > 0 ? Number((extraPass.bestDurationDays * 24).toFixed(2)) : null,
        snrOrSignificance: extraPass.bestSnr,
        significanceUnit: 'SNR',
        equilibriumTempK: thermExtra.equilibriumTempK,
        equilibriumTempC: thermExtra.equilibriumTempC,
        insolationEarth: thermExtra.insolationEarth,
        habitableZoneStatus: thermExtra.habitableZoneStatus,
        vettingStatus: 'planet_consistent',
        summary: `Additional transiting ${sz} recovered in transit-masked residuals (BLS Pass #${extraPass.passIndex}, P = ${extraPass.bestPeriod.toFixed(4)} d, Rp ~ ${rp.toFixed(1)} R⊕, SNR ${extraPass.bestSnr.toFixed(1)}).`,
      });
    }
  }

  // 8b. Multi-Orbit Gaia NSS Astrometric / RV Solutions (and DR4 nss_masses / compact companions)
  const candidateNssOrbits: NssOrbitData[] =
    star.nssOrbits && star.nssOrbits.length > 0
      ? star.nssOrbits
      : star.nssOrbit
        ? [star.nssOrbit]
        : [];

  if (params.channels.rvAndOrbits || params.channels.compactBinaries) {
    for (let oi = 0; oi < candidateNssOrbits.length; oi++) {
      const orb = candidateNssOrbits[oi];
      if (!orb.periodDays || orb.periodDays <= 0) continue;
      const orbMass = computeSingleNssOrbitMass(orb, star.parallaxMas, mStar);
      let m2Orb = orbMass.companionMinMassSolar;
      let orbMech: BodyDetectionMechanism =
        orbMass.method === 'rv_nss_orbit' ? 'rv_nss_orbit' : 'astrometric_nss';

      if (oi === 0 && star.dr4Mass2Solar && star.dr4Mass2Solar > 0) {
        if (m2Orb === null || (star.dr4ExoplanetProba ?? 0) >= 0.3) {
          m2Orb = Number(star.dr4Mass2Solar.toFixed(5));
        }
      }
      if (m2Orb === null || m2Orb <= 0) continue;

      const isOrbCompact =
        params.channels.compactBinaries && m2Orb >= 1.35 && dr4DarkFluxOk && !opticalExcessDetected;
      const isOrbPlanet =
        params.channels.rvAndOrbits && m2Orb > 0.0001 && m2Orb < PLANET_MAX_MASS_SOLAR;
      const isOrbBd =
        params.channels.rvAndOrbits && m2Orb >= PLANET_MAX_MASS_SOLAR && m2Orb < BROWN_DWARF_MAX_MASS_SOLAR;

      if (!isOrbCompact && !isOrbPlanet && !isOrbBd) continue; // Ordinary stellar binary belongs in multipleSystem

      const m2Jup = Number((m2Orb * SOLAR_MASS_IN_JUPITER).toFixed(2));
      const m2Earth = Number((m2Orb * SOLAR_MASS_IN_EARTH).toFixed(0));
      const therm = computeOrbitThermals(orb.periodDays, m2Orb);

      // Check if this NSS orbit matches an existing transiting planet's period -> FUSE into Multi-Mechanism Confirmed!
      const matchingTransit = isOrbPlanet
        ? rawBodies.find(
            (b) =>
              b.bodyType === 'planet' &&
              b.periodDays !== null &&
              Math.abs(b.periodDays - orb.periodDays!) / Math.max(0.1, b.periodDays) <= 0.08
          )
        : undefined;

      if (matchingTransit) {
        const prevMech = matchingTransit.mechanism;
        matchingTransit.mechanism = 'multi_mechanism';
        matchingTransit.corroboratingMechanisms = Array.from(
          new Set([prevMech, orbMech, ...(matchingTransit.corroboratingMechanisms ?? [])])
        );
        matchingTransit.massSolar = m2Orb;
        matchingTransit.massJupiter = m2Jup;
        matchingTransit.massMinEarth = Number((m2Earth * 0.85).toFixed(0));
        matchingTransit.massMaxEarth = Number((m2Earth * 1.35).toFixed(0));
        matchingTransit.eccentricity = orb.eccentricity ?? matchingTransit.eccentricity;
        if (matchingTransit.radiusEarth && matchingTransit.radiusEarth > 0) {
          // Earth mean density = 5.514 g/cm^3 -> rho = 5.514 * (M/M_earth) / (R/R_earth)^3
          const rho = (5.514 * m2Earth) / Math.pow(matchingTransit.radiusEarth, 3);
          if (Number.isFinite(rho) && rho > 0 && rho < 50) {
            matchingTransit.bulkDensityGCm3 = Number(rho.toFixed(2));
          }
        }
        matchingTransit.summary = `Multi-mechanism planet confirmed in BOTH transit photometry & Gaia ${orbMech === 'rv_nss_orbit' ? 'RV' : 'astrometry'} (P = ${matchingTransit.periodDays?.toFixed(3)} d, Rp ~ ${matchingTransit.radiusEarth?.toFixed(1)} R⊕, M ~ ${m2Jup} M_Jup${matchingTransit.bulkDensityGCm3 ? `, ρ ~ ${matchingTransit.bulkDensityGCm3} g/cm³` : ''}).`;
        continue;
      }

      const bodyType: DetectedPlanetaryBody['bodyType'] = isOrbCompact
        ? 'compact_remnant'
        : isOrbBd
          ? 'brown_dwarf'
          : 'planet';
      const vettingStatus: DetectedPlanetaryBody['vettingStatus'] = isOrbCompact
        ? 'compact_remnant'
        : isOrbBd
          ? 'brown_dwarf'
          : 'planet_consistent';
      rawBodies.push({
        bodyType,
        mechanism: orbMech,
        periodDays: orb.periodDays,
        epochBjd: null,
        eccentricity: orb.eccentricity ?? 0,
        semiMajorAxisAu: therm.semiMajorAxisAu,
        radiusEarth: null,
        radiusJupiter: null,
        massMinEarth: Number((m2Earth * 0.85).toFixed(0)),
        massMaxEarth: Number((m2Earth * 1.45).toFixed(0)),
        massSolar: m2Orb,
        massJupiter: m2Jup,
        transitDepthPpm: null,
        transitDurationHours: null,
        snrOrSignificance: Number((orb.significance ?? 10).toFixed(1)),
        significanceUnit: 'NSS_sig',
        equilibriumTempK: therm.equilibriumTempK,
        equilibriumTempC: therm.equilibriumTempC,
        insolationEarth: therm.insolationEarth,
        habitableZoneStatus: therm.habitableZoneStatus,
        vettingStatus,
        summary: isOrbCompact
          ? `Dark compact remnant (${m2Orb >= 3 ? 'Black Hole' : 'Neutron Star'} candidate, ${orb.nssSolutionType}, P = ${orb.periodDays.toFixed(1)} d, M2 >= ${m2Orb.toFixed(2)} M☉).`
          : isOrbBd
            ? `Substellar Brown Dwarf (${orb.nssSolutionType}, P = ${orb.periodDays.toFixed(1)} d, M2 ~ ${m2Jup} M_Jup).`
            : `Non-transiting ${orbMech === 'astrometric_nss' ? 'astrometric' : 'radial-velocity'} planet (${orb.nssSolutionType}, P = ${orb.periodDays.toFixed(1)} d, M2 ~ ${m2Jup} M_Jup).`,
      });
    }

    // DR4 compact companion without an NSS row
    if (isCompactHit && rawBodies.every((b) => b.bodyType !== 'compact_remnant') && effectiveCompactPeriod && m2) {
      const therm = computeOrbitThermals(effectiveCompactPeriod, m2);
      rawBodies.push({
        bodyType: 'compact_remnant',
        mechanism: 'rv_nss_orbit',
        periodDays: effectiveCompactPeriod,
        epochBjd: null,
        eccentricity: 0,
        semiMajorAxisAu: therm.semiMajorAxisAu,
        radiusEarth: null,
        radiusJupiter: null,
        massMinEarth: null,
        massMaxEarth: null,
        massSolar: m2,
        massJupiter: Number((m2 * SOLAR_MASS_IN_JUPITER).toFixed(1)),
        transitDepthPpm: null,
        transitDurationHours: null,
        snrOrSignificance: Number((star.dr4CompactMassRatio ?? 1.5).toFixed(2)),
        significanceUnit: 'NSS_sig',
        equilibriumTempK: therm.equilibriumTempK,
        equilibriumTempC: therm.equilibriumTempC,
        insolationEarth: therm.insolationEarth,
        habitableZoneStatus: therm.habitableZoneStatus,
        vettingStatus: 'compact_remnant',
        summary: `Gaia DR4 ellipsoidal compact binary candidate (P = ${effectiveCompactPeriod.toFixed(2)} d, M2 >= ${m2.toFixed(2)} M☉).`,
      });
    }

    // DR4 exoplanet probability hit without an NSS row
    if (isDr4ExoplanetMassHit && rawBodies.every((b) => b.mechanism !== 'astrometric_nss' && b.mechanism !== 'rv_nss_orbit')) {
      const mDr4 = star.dr4Mass2Solar ?? null;
      const pDr4 = star.nssOrbit?.periodDays ?? null;
      const therm = computeOrbitThermals(pDr4, mDr4 ?? 0);
      rawBodies.push({
        bodyType: 'planet',
        mechanism: 'astrometric_nss',
        periodDays: pDr4,
        epochBjd: null,
        eccentricity: star.nssOrbit?.eccentricity ?? 0,
        semiMajorAxisAu: therm.semiMajorAxisAu,
        radiusEarth: null,
        radiusJupiter: null,
        massMinEarth: mDr4 ? Math.round(mDr4 * SOLAR_MASS_IN_EARTH * 0.85) : null,
        massMaxEarth: mDr4 ? Math.round(mDr4 * SOLAR_MASS_IN_EARTH * 1.45) : null,
        massSolar: mDr4,
        massJupiter: mDr4 ? Number((mDr4 * SOLAR_MASS_IN_JUPITER).toFixed(2)) : null,
        transitDepthPpm: null,
        transitDurationHours: null,
        snrOrSignificance: Number(((star.dr4ExoplanetProba ?? 0.5) * 100).toFixed(0)),
        significanceUnit: 'NSS_sig',
        equilibriumTempK: therm.equilibriumTempK,
        equilibriumTempC: therm.equilibriumTempC,
        insolationEarth: therm.insolationEarth,
        habitableZoneStatus: therm.habitableZoneStatus,
        vettingStatus: 'planet_consistent',
        summary: `Gaia DR4 HRD astrometric exoplanet candidate (Pr = ${((star.dr4ExoplanetProba ?? 0) * 100).toFixed(0)}%${mDr4 ? `, M2 ~ ${(mDr4 * SOLAR_MASS_IN_JUPITER).toFixed(1)} M_Jup` : ''}).`,
      });
    }
  }

  // 8c. TTV Unseen Perturber Companion (when primary transiting planet exhibits significant O-C scatter)
  if (isTransitPlanetHit && ttvAnalysis.perturberFlagged && bls.bestPeriod) {
    const estResonantP = Number((bls.bestPeriod * 2.0).toFixed(2));
    const alreadyNearResonance = rawBodies.some(
      (b) => b.periodDays !== null && Math.abs(b.periodDays - estResonantP) / estResonantP < 0.25
    );
    if (!alreadyNearResonance) {
      const therm = computeOrbitThermals(estResonantP, 0);
      rawBodies.push({
        bodyType: 'planet',
        mechanism: 'ttv_perturber',
        periodDays: estResonantP,
        epochBjd: null,
        eccentricity: 0.05,
        semiMajorAxisAu: therm.semiMajorAxisAu,
        radiusEarth: null,
        radiusJupiter: null,
        massMinEarth: 2,
        massMaxEarth: 350,
        massSolar: null,
        massJupiter: null,
        transitDepthPpm: null,
        transitDurationHours: null,
        snrOrSignificance: ttvAnalysis.significanceSigma,
        significanceUnit: 'TTV_sigma',
        equilibriumTempK: therm.equilibriumTempK,
        equilibriumTempC: therm.equilibriumTempC,
        insolationEarth: therm.insolationEarth,
        habitableZoneStatus: therm.habitableZoneStatus,
        vettingStatus: 'tentative_perturber',
        summary: `Inferred non-transiting perturber from O-C TTV scatter (${ttvAnalysis.ttvRmsMinutes} min RMS, ${ttvAnalysis.significanceSigma}σ across ${ttvAnalysis.transitEpochsMeasured} transits; nominal 2:1 MMR orbit ~${estResonantP} d).`,
      });
    }
  }

  // 8d. Residual Outer Companion Signals (Unexplained RV Scatter or Astrometric RUWE Wobble)
  // Guard: Any resolved Gaia NSS orbit (SB1 planet, brown dwarf, or astrometric binary) ALREADY accounts
  // for Gaia peak-to-peak RV scatter up to ~3.8 * K1 and elevated RUWE — never spawn a phantom extra planet!
  const hasAnyPlanetOrTransit = rawBodies.some((b) => b.bodyType === 'planet');
  const hasAnyNssOrbit = candidateNssOrbits.length > 0;
  const totalNssK1KmS = candidateNssOrbits.reduce((acc, o) => acc + Math.max(0, o.semiAmplitudeKmS ?? 0), 0);
  const rvErrKmS = star.radialVelocityErrorKmS ?? 0;
  const rvExplainedByNss =
    hasAnyNssOrbit &&
    (star.rvAmplitudeRobustKmS === null ||
      totalNssK1KmS <= 0 ||
      star.rvAmplitudeRobustKmS <= Math.max(3.8 * totalNssK1KmS, 2.5 * totalNssK1KmS + 3.0 * rvErrKmS));
  const hasLongPeriodNss = rawBodies.some((b) => b.periodDays !== null && b.periodDays >= 60);
  const rvSigRatio =
    star.rvAmplitudeRobustKmS !== null && star.radialVelocityErrorKmS && star.radialVelocityErrorKmS > 0
      ? star.rvAmplitudeRobustKmS / star.radialVelocityErrorKmS
      : 0;

  if (
    params.channels.rvAndOrbits &&
    !hasLongPeriodNss &&
    !rvExplainedByNss &&
    !isBrownDwarfHit &&
    !isMassLowMassStar &&
    !isCompactHit &&
    star.rvAmplitudeRobustKmS !== null &&
    star.rvAmplitudeRobustKmS < 25 &&
    ((hasAnyPlanetOrTransit && rvSigRatio > 5.8 && star.rvAmplitudeRobustKmS > 1.2) ||
      (!hasAnyPlanetOrTransit && isRvScatterHit))
  ) {
    const estOuterP = hasAnyPlanetOrTransit ? 180 : null;
    const therm = computeOrbitThermals(estOuterP, 0);
    rawBodies.push({
      bodyType: 'planet',
      mechanism: 'rv_excess_outer',
      periodDays: estOuterP,
      epochBjd: null,
      eccentricity: 0.1,
      semiMajorAxisAu: therm.semiMajorAxisAu,
      radiusEarth: null,
      radiusJupiter: null,
      massMinEarth: null,
      massMaxEarth: null,
      massSolar: null,
      massJupiter: null,
      transitDepthPpm: null,
      transitDurationHours: null,
      snrOrSignificance: Number(rvSigRatio.toFixed(1)),
      significanceUnit: 'RV_sigma',
      equilibriumTempK: therm.equilibriumTempK,
      equilibriumTempC: therm.equilibriumTempC,
      insolationEarth: therm.insolationEarth,
      habitableZoneStatus: therm.habitableZoneStatus,
      vettingStatus: hasAnyPlanetOrTransit ? 'tentative_perturber' : 'planet_consistent',
      summary: hasAnyPlanetOrTransit
        ? `Unexplained Gaia RV excess (${star.rvAmplitudeRobustKmS.toFixed(2)} km/s, ${rvSigRatio.toFixed(1)}σ) beyond inner transiting planet suggests an outer massive planet or substellar companion.`
        : `Elevated Gaia RV scatter (${star.rvAmplitudeRobustKmS.toFixed(2)} km/s, ${rvSigRatio.toFixed(1)}σ) consistent with an unseen orbiting companion.`,
    });
  } else if (
    params.channels.rvAndOrbits &&
    isTransitPlanetHit &&
    !hasLongPeriodNss &&
    !hasAnyNssOrbit &&
    !isBrownDwarfHit &&
    !isMassLowMassStar &&
    !isCompactHit &&
    (star.ruwe ?? 1.0) >= 1.55 &&
    !multipleSystem.resolvedCompanions.some((c) => c.projectedSepAu > 0 && c.projectedSepAu < 100)
  ) {
    // Inner transiting planet cannot produce RUWE >= 1.55; astrometric excess points to an outer companion at ~1–3 AU
    const estOuterP = 420;
    const therm = computeOrbitThermals(estOuterP, 0);
    rawBodies.push({
      bodyType: 'planet',
      mechanism: 'astrometric_ruwe_outer',
      periodDays: estOuterP,
      epochBjd: null,
      eccentricity: 0.15,
      semiMajorAxisAu: therm.semiMajorAxisAu,
      radiusEarth: null,
      radiusJupiter: null,
      massMinEarth: null,
      massMaxEarth: null,
      massSolar: null,
      massJupiter: null,
      transitDepthPpm: null,
      transitDurationHours: null,
      snrOrSignificance: Number((star.ruwe ?? 1.55).toFixed(2)),
      significanceUnit: 'RUWE',
      equilibriumTempK: therm.equilibriumTempK,
      equilibriumTempC: therm.equilibriumTempC,
      insolationEarth: therm.insolationEarth,
      habitableZoneStatus: therm.habitableZoneStatus,
      vettingStatus: 'tentative_perturber',
      summary: `Elevated Gaia RUWE (${star.ruwe?.toFixed(2)}) alongside inner transiting planet indicates an outer astrometric perturber (~1–3 AU cold giant or unresolved companion).`,
    });
  }

  // 8e. Circumstellar Dust Clump / Exocomet Belt
  if (isDustDipperHit) {
    rawBodies.push({
      bodyType: 'dust_clump',
      mechanism: 'dust_clump',
      periodDays: null,
      epochBjd: null,
      eccentricity: null,
      semiMajorAxisAu: 0.35,
      radiusEarth: null,
      radiusJupiter: null,
      massMinEarth: null,
      massMaxEarth: null,
      massSolar: null,
      massJupiter: null,
      transitDepthPpm: Math.round(dipper.deepestDipPercent * 10000),
      transitDurationHours: null,
      snrOrSignificance: dipper.dipScore,
      significanceUnit: 'Dip_score',
      equilibriumTempK: null,
      equilibriumTempC: null,
      insolationEarth: null,
      habitableZoneStatus: null,
      vettingStatus: 'dust_structure',
      summary: `Aperiodic asymmetric dimming (${dipper.deepestDipPercent}% max drop, ${dipper.dipCount} dip(s), asymmetry ${dipper.asymmetryIndex.toFixed(2)}) from circumstellar dust clumps or exocometary debris.`,
    });
  }

  // Sort innermost -> outermost by orbital period (periodless dust/scatter bodies last) and assign letters b, c, d...
  rawBodies.sort((a, b) => {
    const pa = a.periodDays ?? (a.bodyType === 'dust_clump' ? 1e10 : 1e9);
    const pb = b.periodDays ?? (b.bodyType === 'dust_clump' ? 1e10 : 1e9);
    return pa - pb;
  });

  const detectedBodies: DetectedPlanetaryBody[] = rawBodies.slice(0, 8).map((body, idx) => ({
    ...body,
    designation: body.bodyType === 'dust_clump' ? 'dust' : String.fromCharCode(98 + idx), // 'b', 'c', 'd'...
  }));

  const planetaryBodyCount = detectedBodies.filter((b) => b.bodyType !== 'dust_clump').length;
  if (planetaryBodyCount >= 2) {
    dspScore = Math.min(99.2, dspScore + Math.min(8, (planetaryBodyCount - 1) * 4));
    const letters = detectedBodies
      .filter((b) => b.bodyType !== 'dust_clump')
      .map((b) => `${b.designation}${b.periodDays ? ` (${b.periodDays.toFixed(1)}d)` : ''}`)
      .join(', ');
    summaryHypothesis = `Multi-body system (${planetaryBodyCount} orbiting companions: ${letters}). ${summaryHypothesis}`;
  }

  // Build 36-dimensional bounded astrophysical ML feature vector (indices 0..31 preserved 100% for backward compatibility!)
  const rvRatio =
    star.rvAmplitudeRobustKmS !== null && star.radialVelocityErrorKmS && star.radialVelocityErrorKmS > 0
      ? Math.min(20, star.rvAmplitudeRobustKmS / star.radialVelocityErrorKmS)
      : 0;

  const universalPeriodDays =
    orbitalPeriodDays ?? star.nssOrbit?.periodDays ?? star.dr4CompactPeriodDays ?? bls.bestPeriod ?? ls.period ?? null;
  const effectiveM2 = m2 ?? star.dr4Mass2Solar ?? null;

  // Photometric distribution moments (RMS scatter & flux skewness separate transits, EBs, RR Lyrae & rotators)
  let lcRmsNorm = 0;
  let lcSkewNorm = 0;
  if (detrended.length >= 10) {
    let meanF = 0;
    for (const p of detrended) meanF += p.detrendedFlux;
    meanF /= detrended.length;
    let varF = 0;
    let m3F = 0;
    for (const p of detrended) {
      const d = p.detrendedFlux - meanF;
      varF += d * d;
      m3F += d * d * d;
    }
    const stdF = Math.sqrt(varF / detrended.length);
    const rmsPpm = stdF * 1e6;
    lcRmsNorm = Math.min(1, Math.log10(Math.max(10, rmsPpm)) / 6);
    if (stdF > 1e-6) {
      const skew = m3F / detrended.length / (stdF * stdF * stdF);
      lcSkewNorm = Math.max(-1, Math.min(1, skew / 4));
    }
  }

  const blsToLsRatio = Math.min(1, bls.bestSnr / (1 + 10 * ls.power) / 10);
  const nssSemiAmpNorm =
    star.nssOrbit?.semiAmplitudeKmS !== null && star.nssOrbit?.semiAmplitudeKmS !== undefined
      ? Math.min(1, Math.log10(1 + Math.max(0, star.nssOrbit.semiAmplitudeKmS)) / 2.5)
      : 0;
  const nssSigNorm =
    star.nssOrbit?.significance !== null && star.nssOrbit?.significance !== undefined
      ? Math.min(1, Math.log10(1 + Math.max(0, star.nssOrbit.significance)) / 3.5)
      : 0;
  const nssEccNorm =
    star.nssOrbit?.eccentricity !== null && star.nssOrbit?.eccentricity !== undefined
      ? Math.max(0, Math.min(1, star.nssOrbit.eccentricity))
      : 0;
  const bpRpNorm =
    star.bpRp !== null && Number.isFinite(star.bpRp) ? Math.max(-0.5, Math.min(1.5, star.bpRp / 3.0)) : 0.35;
  const absMagG =
    star.photGMeanMag !== null && star.distancePc !== null && star.distancePc > 0
      ? star.photGMeanMag - 5 * Math.log10(star.distancePc / 10)
      : null;
  const absMagNorm =
    absMagG !== null && Number.isFinite(absMagG) ? Math.max(-0.5, Math.min(1.5, absMagG / 12.0)) : 0.4;

  const secondaryBlsSnr = multiBls.additionalPasses[0]?.bestSnr ?? 0;
  const distinctMechanisms = new Set<string>();
  for (const b of detectedBodies) {
    distinctMechanisms.add(b.mechanism);
    if (b.corroboratingMechanisms) {
      for (const cm of b.corroboratingMechanisms) distinctMechanisms.add(cm);
    }
  }

  const featureVector: number[] = [
    Math.min(20, bls.bestSnr) / 20,
    Math.log10(Math.max(10, depthPpm)) / 6,
    universalPeriodDays && universalPeriodDays > 0 ? Math.log10(Math.max(0.2, universalPeriodDays)) / 3.5 : 0,
    bls.vShapeRatio,
    Math.min(10, bls.oddEvenSigma) / 10,
    Math.min(10, bls.secondarySnr) / 10,
    ls.power,
    dipper.dipScore / 100,
    dipper.asymmetryIndex,
    Math.min(10, star.ruwe ?? 1) / 10,
    rvRatio / 20,
    effectiveM2 !== null ? Math.log10(Math.max(0.0005, effectiveM2) * 1000) / 5 : 0,
    nssMass.massFunctionSolar !== null ? Math.min(1, Math.log10(Math.max(1e-8, nssMass.massFunctionSolar) * 1e8) / 10) : 0,
    Math.min(15, spectral.maxDeviationSigma) / 15,
    Math.min(2, spectral.infraredExcessIndex) / 2,
    Math.min(10, rStar) / 10,
    ...bls.foldProfile8.map((v) => Math.max(-2, Math.min(2, v))),
    lcRmsNorm,
    lcSkewNorm,
    blsToLsRatio,
    nssSemiAmpNorm,
    nssSigNorm,
    nssEccNorm,
    bpRpNorm,
    absMagNorm,
    // New multi-body & multi-mechanism features (indices 32..35)
    Math.min(5, planetaryBodyCount) / 5,
    Math.min(20, secondaryBlsSnr) / 20,
    Math.min(10, ttvAnalysis.significanceSigma) / 10,
    Math.min(4, distinctMechanisms.size) / 4,
  ];

  return {
    detrendedPoints: detrended,
    periodogram: bls.periodogram,
    blsPeriodDays: bls.bestPeriod,
    blsEpoch: bls.bestEpoch,
    blsDepthPpm: depthPpm > 0 ? depthPpm : null,
    blsDurationHours: bls.bestDurationDays > 0 ? Number((bls.bestDurationDays * 24).toFixed(2)) : null,
    blsSnr: bls.bestSnr,
    lombScarglePeriodDays: ls.period,
    lombScarglePower: ls.power,
    aperiodicDipScore: dipper.dipScore,
    aperiodicDipCount: dipper.dipCount,
    deepestDipPercent: dipper.deepestDipPercent,
    dipAsymmetryIndex: dipper.asymmetryIndex,
    binaryVetting,
    spectralAnalysis: spectral,
    multipleSystem,
    physicalEstimates,
    detectedBodies,
    ttvAnalysis,
    dspAnomalyScore: Number(dspScore.toFixed(2)),
    primaryClass,
    detectedCategories,
    summaryHypothesis,
    featureVector,
  };
}

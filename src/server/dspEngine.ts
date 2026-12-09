import type {
  AnomalyClass,
  BinaryVettingMetrics,
  DetrendedPoint,
  DspAnalysisResult,
  GaiaStarRecord,
  MultipleSystemAnalysis,
  PeriodogramPeak,
  PhotometryPoint,
  PhysicalEstimates,
  SpectralAnalysisResult,
  SpectrumPoint,
  StellarCompanionComponent,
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

  const fluxes = working.map((p) => p.flux);
  const globalMed = median(fluxes);
  if (globalMed <= 0) return [];

  const normFluxes = working.map((p) => p.flux / globalMed);
  const globalScatter = Math.max(mad(normFluxes, 1.0), 0.0005);

  const result: DetrendedPoint[] = [];
  const halfWin = Math.max(windowDays * 0.5, 5);
  // Gaia observes stars in short scanning-law visits (~6–24 h clusters spaced ~30–60 d apart).
  // Taking the upper-quartile (70th pct) of a ±3 d visit removes multi-day starspot modulation
  // on active stars (e.g. WASP-19, HD 189733) while leaving 1–3 h planetary transits intact.
  const visitHalfWinDays = 3.0;

  for (let i = 0; i < working.length; i++) {
    const t = working[i].time;
    const f = normFluxes[i];
    const isUpwardOutlier = f - 1.0 > sigmaClip * globalScatter;

    const visitNeighbors: number[] = [];
    const windowNeighbors: number[] = [];
    for (let j = 0; j < working.length; j++) {
      const dt = Math.abs(working[j].time - t);
      const nf = normFluxes[j];
      if (nf > 1.0 + sigmaClip * globalScatter) continue;
      if (dt <= visitHalfWinDays) {
        visitNeighbors.push(nf);
      }
      if (dt <= halfWin) {
        windowNeighbors.push(nf);
      }
    }

    let baseline = 1.0;
    if (visitNeighbors.length >= 3) {
      // Compute visit median excluding deep downward transit outliers (> 3.5 * globalScatter below visit median)
      // so a 1-2 h transit never drags down the visit baseline, without introducing any upper-quantile bias on quiet stars.
      const vMed = median(visitNeighbors);
      const vClean = visitNeighbors.filter((v) => v >= vMed - 3.5 * globalScatter);
      baseline = vClean.length >= 2 ? median(vClean) : vMed;
    } else if (windowNeighbors.length >= 4) {
      const wMed = median(windowNeighbors);
      const wClean = windowNeighbors.filter((v) => v >= wMed - 3.5 * globalScatter);
      baseline = wClean.length >= 3 ? median(wClean) : wMed;
    }
    const detrended = baseline > 0 ? f / baseline : f;

    result.push({
      time: t,
      rawFluxNorm: Number(f.toFixed(6)),
      detrendedFlux: Number(detrended.toFixed(6)),
      baselineFlux: Number(baseline.toFixed(6)),
      phase: 0,
      isOutlier: isUpwardOutlier,
      band: working[i].band,
    });
  }

  // Re-normalize detrended flux so global median is strictly 1.000000 (zero baseline bias)
  const detMed = median(result.map((r) => r.detrendedFlux));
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

function runBlsSearch(
  points: DetrendedPoint[],
  minP: number,
  maxP: number,
  hintPeriod: number | null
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
  const maxGrid = 150000;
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

  for (const period of candidatePeriods) {
    const res = evaluateTrialPeriodBls(times, fluxes, scatter, period);
    rawPeaks.push({ periodDays: period, power: res.snr });
    if (res.snr > best.snr) {
      best = { ...res, period };
    }
  }

  // Refine around the best peak at 1/10 of the grid step
  const coarseFreq = 1 / best.period;
  for (let k = -20; k <= 20; k++) {
    const f = coarseFreq + k * df * 0.1;
    if (f <= 0) continue;
    const p = 1 / f;
    if (p <= 0.1) continue;
    const res = evaluateTrialPeriodBls(times, fluxes, scatter, p);
    if (res.snr > best.snr) {
      best = { ...res, period: p };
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
    bestPeriod: Number(best.period.toFixed(6)),
    bestEpoch: Number(best.epoch.toFixed(5)),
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
    if (Math.abs(deriv) < 1e-12) break;
    const next = m2 - val / deriv;
    if (next <= 0) {
      m2 *= 0.5;
    } else {
      if (Math.abs(next - m2) < 1e-7) {
        m2 = next;
        break;
      }
      m2 = next;
    }
  }
  return Number.isFinite(m2) && m2 > 0 ? m2 : null;
}

function computeNssMassFunction(star: GaiaStarRecord, m1Solar: number): {
  massFunctionSolar: number | null;
  companionMinMassSolar: number | null;
  method: 'rv_nss_orbit' | 'astrometric_nss' | 'none';
} {
  const nss = star.nssOrbit;
  let rvOrAstro: {
    massFunctionSolar: number | null;
    companionMinMassSolar: number | null;
    method: 'rv_nss_orbit' | 'astrometric_nss' | 'none';
  } = { massFunctionSolar: null, companionMinMassSolar: null, method: 'none' };

  if (nss && nss.periodDays && nss.periodDays > 0) {
    if (nss.semiAmplitudeKmS !== null && nss.semiAmplitudeKmS > 0) {
      const ecc = nss.eccentricity !== null ? Math.min(Math.max(nss.eccentricity, 0), 0.96) : 0;
      const fM =
        1.0361e-7 * Math.pow(1 - ecc * ecc, 1.5) * Math.pow(nss.semiAmplitudeKmS, 3) * nss.periodDays;
      const m2 = solveDarkCompanionMassSolar(m1Solar, fM);
      rvOrAstro = {
        massFunctionSolar: Number(fM.toExponential(4)),
        companionMinMassSolar: m2 !== null ? Number(m2.toFixed(4)) : null,
        method: 'rv_nss_orbit',
      };
    } else if (
      nss.aThieleInnes !== null &&
      nss.bThieleInnes !== null &&
      nss.fThieleInnes !== null &&
      nss.gThieleInnes !== null &&
      star.parallaxMas !== null &&
      star.parallaxMas > 0.1
    ) {
      const A = nss.aThieleInnes;
      const B = nss.bThieleInnes;
      const F = nss.fThieleInnes;
      const G = nss.gThieleInnes;

      const u = 0.5 * (A * A + B * B + F * F + G * G);
      const v = A * G - B * F;
      const disc = Math.sqrt(Math.max(0, u * u - v * v));
      const a0Mas = Math.sqrt(Math.max(0, u + disc));
      const a0Au = a0Mas / star.parallaxMas;
      const pYears = nss.periodDays / 365.25;

      const fM = (a0Au * a0Au * a0Au) / (pYears * pYears);
      const m2 = solveDarkCompanionMassSolar(m1Solar, fM);
      rvOrAstro = {
        massFunctionSolar: Number(fM.toExponential(4)),
        companionMinMassSolar: m2 !== null ? Number(m2.toFixed(4)) : null,
        method: 'astrometric_nss',
      };
    }
  }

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

  // 1. Photometry Detrending + BLS + Lomb-Scargle + Aperiodic Dipper
  const detrended =
    params.channels.photometry && star.epochPhotometry.length >= 10
      ? detrendLightCurve(star.epochPhotometry, params.detrendSigma, params.detrendWindow)
      : [];

  const bls =
    detrended.length >= 12
      ? runBlsSearch(
          detrended,
          params.blsMinPeriodDays,
          params.blsMaxPeriodDays,
          star.gaiaTransitHint?.transitPeriodDays ?? null
        )
      : {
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
        };

  const foldP = bls.bestPeriod ?? star.nssOrbit?.periodDays ?? 1;
  const foldT0 = bls.bestEpoch ?? (detrended[0]?.time ?? 0);
  for (const pt of detrended) {
    let ph = ((pt.time - foldT0) / foldP) % 1;
    if (ph < 0) ph += 1;
    if (ph > 0.5) ph -= 1;
    pt.phase = Number(ph.toFixed(5));
  }

  const ls =
    detrended.length >= 12
      ? runLombScargle(detrended, params.blsMinPeriodDays, params.blsMaxPeriodDays)
      : { period: null, power: 0 };

  const dipper =
    detrended.length >= 10
      ? analyzeAperiodicDips(detrended)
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

  // 6. Independent Simultaneous Multi-Channel Detection
  const detectedCategories: AnomalyClass[] = [];

  const effectiveCompactPeriod = star.nssOrbit?.periodDays ?? star.dr4CompactPeriodDays ?? null;
  const isCompactHit = compactCandidate && Boolean(effectiveCompactPeriod);
  const isEbHit = !isCompactHit && isPhotometricEb && bls.bestSnr >= BLS_DETECTION_SNR;
  const isTransitPlanetHit =
    !isCompactHit &&
    !isEbHit &&
    !isMassBrownDwarf &&
    !isMassLowMassStar &&
    (m2Eff === null || m2Eff < PLANET_MAX_MASS_SOLAR) &&
    params.channels.photometry &&
    (bls.bestSnr >= BLS_DETECTION_SNR || (Boolean(star.gaiaTransitHint) && bls.bestDepth > 0.0015)) &&
    transitRpEarth !== null &&
    transitRpEarth <= 27;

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
    (m2Eff === null || m2Eff < PLANET_MAX_MASS_SOLAR) &&
    params.channels.rvAndOrbits &&
    star.rvAmplitudeRobustKmS !== null &&
    star.radialVelocityErrorKmS !== null &&
    star.radialVelocityErrorKmS > 0 &&
    star.rvAmplitudeRobustKmS / star.radialVelocityErrorKmS > 5.0 &&
    star.rvAmplitudeRobustKmS < 25;

  const isMultipleSystemHit =
    params.channels.multipleSystems !== false && multipleSystem.multiplicityOrder >= 3;

  // Dips that a periodic eclipse or transit already explains are not aperiodic dust dips
  const isDustDipperHit =
    params.channels.photometry &&
    !isEbHit &&
    !isTransitPlanetHit &&
    dipper.dipScore >= 42 &&
    dipper.deepestDipPercent >= 2.0;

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

  // Build 32-dimensional bounded astrophysical ML feature vector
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
    dspAnomalyScore: Number(dspScore.toFixed(2)),
    primaryClass,
    detectedCategories,
    summaryHypothesis,
    featureVector,
  };
}

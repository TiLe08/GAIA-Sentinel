import type {
  AnomalyClass,
  BinaryVettingMetrics,
  ConfidenceTier,
  GaiaStarRecord,
  NoveltyStatus,
} from './types.ts';

export const PC_TO_LY = 3.261563777;

export interface DistanceTelemetry {
  distancePc: number | null;
  distanceLy: number | null;
  distanceErrorPc: number | null;
  distanceErrorLy: number | null;
}

export function computeDistanceTelemetry(
  parallaxMas: number | null | undefined,
  parallaxErrorMas?: number | null,
  fallbackDistancePc?: number | null
): DistanceTelemetry {
  let distancePc: number | null = null;
  if (parallaxMas !== null && parallaxMas !== undefined && Number.isFinite(parallaxMas) && parallaxMas > 0.02) {
    distancePc = 1000 / parallaxMas;
  } else if (
    fallbackDistancePc !== null &&
    fallbackDistancePc !== undefined &&
    Number.isFinite(fallbackDistancePc) &&
    fallbackDistancePc > 0
  ) {
    distancePc = fallbackDistancePc;
  }

  if (distancePc === null) {
    return { distancePc: null, distanceLy: null, distanceErrorPc: null, distanceErrorLy: null };
  }

  const distanceLy = distancePc * PC_TO_LY;
  let distanceErrorPc: number | null = null;
  let distanceErrorLy: number | null = null;

  if (
    parallaxMas !== null &&
    parallaxMas !== undefined &&
    parallaxMas > 0.02 &&
    parallaxErrorMas !== null &&
    parallaxErrorMas !== undefined &&
    Number.isFinite(parallaxErrorMas) &&
    parallaxErrorMas > 0
  ) {
    const frac = Math.min(0.85, parallaxErrorMas / parallaxMas);
    distanceErrorPc = distancePc * frac;
    distanceErrorLy = distanceLy * frac;
  }

  return {
    distancePc: Number(distancePc.toFixed(2)),
    distanceLy: Number(distanceLy.toFixed(1)),
    distanceErrorPc: distanceErrorPc !== null ? Number(distanceErrorPc.toFixed(2)) : null,
    distanceErrorLy: distanceErrorLy !== null ? Number(distanceErrorLy.toFixed(1)) : null,
  };
}

export function formatDistanceCompact(distancePc: number | null | undefined): {
  lyText: string;
  pcText: string;
} {
  if (distancePc === null || distancePc === undefined || !Number.isFinite(distancePc) || distancePc <= 0) {
    return { lyText: '—', pcText: '—' };
  }
  const ly = distancePc * PC_TO_LY;
  const lyText =
    ly >= 10000
      ? `${(ly / 1000).toFixed(1)}k ly`
      : ly >= 100
        ? `${Math.round(ly).toLocaleString()} ly`
        : `${ly.toFixed(1)} ly`;
  const pcText =
    distancePc >= 1000 ? `${Math.round(distancePc).toLocaleString()} pc` : `${distancePc.toFixed(1)} pc`;
  return { lyText, pcText };
}

/**
 * Estimates MK spectral + luminosity classification (e.g. G2V, K4V, M1V, K1III, DA/WD)
 * from Gaia Teff, log g, and optional BP-RP color fallback.
 */
export function deriveSpectralType(
  teffK: number | null | undefined,
  logg?: number | null,
  bpRp?: number | null
): string | null {
  let effTeff: number | null =
    teffK !== null && teffK !== undefined && Number.isFinite(teffK) && teffK >= 2000 ? teffK : null;

  // Fallback empirical Gaia BP-RP -> Teff estimate when GSP-Phot Teff is unavailable
  if (effTeff === null && bpRp !== null && bpRp !== undefined && Number.isFinite(bpRp)) {
    const c = Math.max(-0.4, Math.min(4.2, bpRp));
    if (c < 0.0) effTeff = 10500 + (-c) * 18000;
    else if (c < 0.5) effTeff = 10500 - c * 6200;
    else if (c < 1.5) effTeff = 7400 - (c - 0.5) * 2900;
    else if (c < 2.8) effTeff = 4500 - (c - 1.5) * 1100;
    else effTeff = Math.max(2400, 3070 - (c - 2.8) * 450);
  }

  if (effTeff === null) return null;

  const brackets: Array<{ letter: string; hi: number; lo: number }> = [
    { letter: 'O', hi: 50000, lo: 30000 },
    { letter: 'B', hi: 30000, lo: 10000 },
    { letter: 'A', hi: 10000, lo: 7500 },
    { letter: 'F', hi: 7500, lo: 6000 },
    { letter: 'G', hi: 6000, lo: 5200 },
    { letter: 'K', hi: 5200, lo: 3700 },
    { letter: 'M', hi: 3700, lo: 2000 },
  ];

  const b = brackets.find((item) => effTeff! >= item.lo) ?? brackets[brackets.length - 1];
  const frac = Math.min(0.99, Math.max(0, (b.hi - effTeff) / Math.max(1, b.hi - b.lo)));
  const subClass = Math.min(9, Math.max(0, Math.floor(frac * 10)));

  let lumClass = 'V';
  if (logg !== null && logg !== undefined && Number.isFinite(logg)) {
    if (logg > 6.5) return `${b.letter}${subClass} WD`;
    if (logg < 1.8) lumClass = 'I';
    else if (logg < 3.3) lumClass = 'III';
    else if (logg < 3.95) lumClass = 'IV';
  }
  return `${b.letter}${subClass}${lumClass}`;
}

/**
 * Plain-English stellar classification label from an MK spectral type (e.g. K2III -> Red/Orange Giant).
 */
export function describeSpectralType(mk: string | null | undefined): string {
  if (!mk) return 'Unclassified Star';
  const trimmed = mk.trim().toUpperCase();
  if (trimmed.includes('WD')) return 'White Dwarf';
  const letter = trimmed[0];
  const colorName: Record<string, string> = {
    O: 'Blue',
    B: 'Blue-White',
    A: 'White',
    F: 'Yellow-White',
    G: 'Solar-Type Yellow',
    K: 'Orange',
    M: 'Red',
  };
  const prefix = colorName[letter] ?? '';
  if (trimmed.endsWith('III')) return `${prefix ? `${prefix} ` : ''}Giant`;
  if (trimmed.endsWith('IV')) return `${prefix ? `${prefix} ` : ''}Subgiant`;
  if (trimmed.endsWith('I')) return `${prefix ? `${prefix} ` : ''}Supergiant`;
  if (letter === 'M') return 'Red Dwarf (M-Type)';
  if (letter === 'K') return 'Orange Dwarf (K-Type)';
  if (letter === 'G') return 'Solar-Type Dwarf (G-Type)';
  return `${prefix ? `${prefix} ` : ''}Main-Sequence Star`;
}

/**
 * Exact J2000 ICRS (ra, dec) to Galactic (l, b) degrees.
 */
export function icrsToGalactic(raDeg: number, decDeg: number): { lDeg: number; bDeg: number } {
  const rad = Math.PI / 180;
  const ra = raDeg * rad;
  const dec = decDeg * rad;
  const x = Math.cos(dec) * Math.cos(ra);
  const y = Math.cos(dec) * Math.sin(ra);
  const z = Math.sin(dec);

  // Hipparcos / Gaia ICRS-to-Galactic rotation matrix
  const gx = -0.0548755604 * x - 0.8734370902 * y - 0.4838350155 * z;
  const gy = 0.4941094279 * x - 0.44482963 * y + 0.7469822445 * z;
  const gz = -0.867666149 * x - 0.1980763734 * y + 0.4559837762 * z;

  let lDeg = Math.atan2(gy, gx) / rad;
  if (lDeg < 0) lDeg += 360;
  const bDeg = Math.asin(Math.max(-1, Math.min(1, gz))) / rad;
  return { lDeg: Number(lDeg.toFixed(2)), bDeg: Number(bDeg.toFixed(2)) };
}

export function formatRaHms(raDeg: number): string {
  const norm = ((raDeg % 360) + 360) % 360;
  const totalSec = (norm / 15) * 3600;
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  return `${String(h).padStart(2, '0')}h ${String(m).padStart(2, '0')}m ${s.toFixed(1).padStart(4, '0')}s`;
}

export function formatDecDms(decDeg: number): string {
  const sign = decDeg >= 0 ? '+' : '−';
  const abs = Math.abs(decDeg);
  const d = Math.floor(abs);
  const mFloat = (abs - d) * 60;
  const m = Math.floor(mFloat);
  const s = (mFloat - m) * 60;
  return `${sign}${String(d).padStart(2, '0')}° ${String(m).padStart(2, '0')}' ${s.toFixed(1).padStart(4, '0')}"`;
}

export function computeKinematics(
  distancePc: number | null | undefined,
  pmRaMasYr: number | null | undefined,
  pmDecMasYr: number | null | undefined,
  rvKmS: number | null | undefined
): {
  totalPmMasYr: number | null;
  vTanKmS: number | null;
  vTotalKmS: number | null;
} {
  let totalPmMasYr: number | null = null;
  if (
    pmRaMasYr !== null &&
    pmRaMasYr !== undefined &&
    pmDecMasYr !== null &&
    pmDecMasYr !== undefined &&
    Number.isFinite(pmRaMasYr) &&
    Number.isFinite(pmDecMasYr)
  ) {
    totalPmMasYr = Number(Math.hypot(pmRaMasYr, pmDecMasYr).toFixed(2));
  }

  let vTanKmS: number | null = null;
  if (totalPmMasYr !== null && distancePc !== null && distancePc !== undefined && distancePc > 0) {
    // v_tan (km/s) = 4.74047 * mu (arcsec/yr) * d (pc) = 0.00474047 * mu(mas/yr) * d(pc)
    vTanKmS = Number((0.00474047 * totalPmMasYr * distancePc).toFixed(1));
  }

  let vTotalKmS: number | null = null;
  if (vTanKmS !== null && rvKmS !== null && rvKmS !== undefined && Number.isFinite(rvKmS)) {
    vTotalKmS = Number(Math.hypot(vTanKmS, rvKmS).toFixed(1));
  }

  return { totalPmMasYr, vTanKmS, vTotalKmS };
}

export function computeAbsoluteMagG(
  photGMeanMag: number | null | undefined,
  distancePc: number | null | undefined
): number | null {
  if (
    photGMeanMag === null ||
    photGMeanMag === undefined ||
    distancePc === null ||
    distancePc === undefined ||
    !Number.isFinite(photGMeanMag) ||
    !Number.isFinite(distancePc) ||
    distancePc <= 0
  ) {
    return null;
  }
  return Number((photGMeanMag - 5 * (Math.log10(distancePc) - 1)).toFixed(2));
}

export function confidenceTierFromPercent(pct: number, nasaMatched: boolean): ConfidenceTier {
  if (nasaMatched && pct >= 95) return 'Confirmed';
  if (pct >= 88) return 'Very High';
  if (pct >= 72) return 'High';
  if (pct >= 52) return 'Moderate';
  if (pct >= 32) return 'Tentative';
  return 'Low';
}

export interface ConfidenceEvaluation {
  confidencePercent: number;
  confidenceTier: ConfidenceTier;
  confidenceBasis: string;
}

/**
 * Calibrated 0–100% certainty score answering: "How certain is Gaia Sentinel that this target
 * represents a genuine astrophysical discovery (planet, multiple system, compact remnant, or anomaly)?"
 */
export function computeDiscoveryConfidence(input: {
  primaryClass: AnomalyClass;
  noveltyStatus: NoveltyStatus;
  dspScore: number;
  mlScore: number | null;
  blsSnr: number;
  multiplicityOrder: number;
  nasaMatched: boolean;
  binaryVetting?: BinaryVettingMetrics | null;
  star?: Pick<
    GaiaStarRecord,
    'dr4ExoplanetProba' | 'dr4LowMassProba' | 'dr4CompactMassRatio' | 'dr4MultiplicityPairs' | 'nssOrbit' | 'gaiaTransitHint' | 'epochPhotometry'
  > | null;
}): ConfidenceEvaluation {
  const reasons: string[] = [];

  if (input.nasaMatched) {
    const pct = input.blsSnr >= 5 || input.dspScore >= 55 ? 99 : 96;
    reasons.push('NASA Archive Confirmed');
    if (input.blsSnr >= 5) reasons.push(`BLS SNR ${input.blsSnr.toFixed(1)}`);
    if (input.mlScore !== null) reasons.push(`ML ${(input.mlScore * 100).toFixed(0)}%`);
    return {
      confidencePercent: pct,
      confidenceTier: 'Confirmed',
      confidenceBasis: reasons.join(' · '),
    };
  }

  if (input.noveltyStatus === 'known_compact') {
    const pct = input.dspScore >= 55 ? 97 : 92;
    reasons.push('Catalogued Dormant BH / Compact Object');
    if (input.mlScore !== null) reasons.push(`ML ${(input.mlScore * 100).toFixed(0)}%`);
    return {
      confidencePercent: pct,
      confidenceTier: 'Confirmed',
      confidenceBasis: reasons.join(' · '),
    };
  }

  if (input.primaryClass === 'quiet_star') {
    const quietPct = Math.round(
      Math.min(35, Math.max(4, input.mlScore !== null ? input.mlScore * 35 : input.dspScore * 0.45))
    );
    return {
      confidencePercent: quietPct,
      confidenceTier: confidenceTierFromPercent(quietPct, false),
      confidenceBasis: 'No significant transit, orbital, or spectral anomaly above noise floor',
    };
  }

  if (input.primaryClass === 'eclipsing_binary') {
    const ebPct = Math.round(Math.min(38, Math.max(12, 18 + (input.mlScore ?? 0.15) * 20)));
    return {
      confidencePercent: ebPct,
      confidenceTier: 'Low',
      confidenceBasis: 'Vetted as ordinary eclipsing stellar binary (false positive for planets)',
    };
  }

  // Start with a physically calibrated base probability from DSP score
  let prob = Math.min(0.92, Math.max(0.2, input.dspScore / 105));

  // Strong physical evidence adjustments
  if (input.primaryClass === 'compact_binary') {
    if (input.star?.dr4CompactMassRatio && input.star.dr4CompactMassRatio >= 1.5) {
      prob = Math.max(prob, 0.86);
      reasons.push(`DR4 Compact Ratio ${input.star.dr4CompactMassRatio.toFixed(2)}`);
    } else if (input.binaryVetting?.compactObjectClass === 'black_hole_candidate') {
      prob = Math.max(prob, 0.88);
      reasons.push('Dark M2 > 3 M☉ (TOV)');
    } else {
      reasons.push('Dark NSS Companion');
    }
  } else if (input.primaryClass === 'multiple_system') {
    const orderBase =
      input.multiplicityOrder >= 6
        ? 0.94
        : input.multiplicityOrder >= 4
          ? 0.88
          : input.multiplicityOrder >= 3
            ? 0.8
            : 0.55;
    prob = Math.max(prob, orderBase);
    reasons.push(`${input.multiplicityOrder}★ Co-Moving Hierarchy`);
    if (input.star?.dr4MultiplicityPairs && input.star.dr4MultiplicityPairs >= 2) {
      prob = Math.min(0.97, prob + 0.06);
      reasons.push(`DR4 ${input.star.dr4MultiplicityPairs} NSS Pairs`);
    }
  } else if (input.primaryClass === 'transit_planet') {
    if (input.blsSnr >= 10) {
      prob = Math.max(prob, 0.82);
      reasons.push(`BLS SNR ${input.blsSnr.toFixed(1)}`);
    } else if (input.blsSnr >= 6.5) {
      prob = Math.max(prob, 0.68);
      reasons.push(`BLS SNR ${input.blsSnr.toFixed(1)}`);
    } else if (input.star?.gaiaTransitHint) {
      prob = Math.max(prob, 0.64);
      reasons.push('Gaia Transit Catalog');
    }
  } else if (input.primaryClass === 'rv_astrometric_planet') {
    if (input.star?.dr4ExoplanetProba !== null && input.star?.dr4ExoplanetProba !== undefined) {
      const p = Math.min(0.98, Math.max(0.1, input.star.dr4ExoplanetProba));
      prob = 0.55 * prob + 0.45 * p;
      reasons.push(`DR4 Exoplanet Pr ${(p * 100).toFixed(0)}%`);
    } else if (input.star?.nssOrbit?.significance && input.star.nssOrbit.significance >= 10) {
      prob = Math.max(prob, 0.78);
      reasons.push(`NSS Sig ${input.star.nssOrbit.significance.toFixed(1)}`);
    }
  } else if (input.primaryClass === 'brown_dwarf') {
    if (input.star?.dr4LowMassProba !== null && input.star?.dr4LowMassProba !== undefined) {
      const p = Math.min(0.95, Math.max(0.2, input.star.dr4LowMassProba));
      prob = 0.55 * prob + 0.45 * p;
      reasons.push(`DR4 Substellar Pr ${(p * 100).toFixed(0)}%`);
    } else if (input.star?.nssOrbit?.significance && input.star.nssOrbit.significance >= 8) {
      prob = Math.max(prob, 0.78);
      reasons.push(`NSS BD Sig ${input.star.nssOrbit.significance.toFixed(1)}`);
    } else {
      reasons.push(`Brown Dwarf (13–80 M_Jup)`);
    }
  } else if (input.primaryClass === 'dust_dipper') {
    reasons.push(`Dipper DSP ${input.dspScore.toFixed(0)}`);
  } else if (input.primaryClass === 'spectral_anomaly') {
    reasons.push(`Spectral DSP ${input.dspScore.toFixed(0)}`);
  }

  // Blend neural ensemble certainty (when trained model is active)
  if (input.mlScore !== null && Number.isFinite(input.mlScore)) {
    const weight = input.primaryClass === 'multiple_system' ? 0.2 : 0.42;
    prob = prob * (1 - weight) + input.mlScore * weight;
    reasons.push(`ML ${(input.mlScore * 100).toFixed(0)}%`);
  }

  // Binary vetting confidence adjustments
  if (input.binaryVetting) {
    if (input.binaryVetting.verdict === 'planet_consistent') {
      prob = Math.min(0.96, prob + 0.04);
      reasons.push('Clean Vetting');
    } else if (input.binaryVetting.verdict === 'ordinary_binary_rejected') {
      prob *= 0.45;
      reasons.push('EB Vetting Warning');
    } else if (input.binaryVetting.ruweElevated && input.primaryClass === 'transit_planet') {
      prob *= 0.88;
      reasons.push('Elevated RUWE');
    }
  }

  // Uncataloged discoveries cap at 97% (reserved 98-100% for confirmed NASA Archive hits)
  const confidencePercent = Math.round(Math.min(97, Math.max(5, prob * 100)));
  const confidenceTier = confidenceTierFromPercent(confidencePercent, false);
  const confidenceBasis =
    reasons.length > 0 ? reasons.slice(0, 3).join(' · ') : `DSP Score ${input.dspScore.toFixed(0)}`;

  return { confidencePercent, confidenceTier, confidenceBasis };
}

// ============================================================================
// Observational Follow-Up, Ephemeris & Standard Astronomical Export Utilities
// ============================================================================

export const SOLAR_TO_JUPITER_MASS = 1047.348644;
export const EARTH_TO_JUPITER_RADIUS = 1 / 11.20898;
export const GAIA_JD_OFFSET = 2455197.5; // Gaia BJD_TCB reference epoch (J2010.0)
const UNIX_EPOCH_JD = 2440587.5;

/**
 * Standard IAU/ESO/SIMBAD colon-delimited sexagesimal Right Ascension (HH:MM:SS.ss).
 */
export function formatRaColon(raDeg: number): string {
  const norm = ((raDeg % 360) + 360) % 360;
  const totalSec = (norm / 15) * 3600;
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`;
}

/**
 * Standard IAU/ESO/SIMBAD colon-delimited sexagesimal Declination (+DD:MM:SS.s, ASCII minus).
 */
export function formatDecColon(decDeg: number): string {
  const sign = decDeg >= 0 ? '+' : '-';
  const abs = Math.abs(decDeg);
  const d = Math.floor(abs);
  const mFloat = (abs - d) * 60;
  const m = Math.floor(mFloat);
  const s = (mFloat - m) * 60;
  return `${sign}${String(d).padStart(2, '0')}:${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`;
}

/**
 * Normalizes a Gaia epoch timestamp (either Gaia offset days JD-2455197.5 or full JD/BJD)
 * into full BJD_TCB.
 */
export function normalizeToBjdTcb(rawEpoch: number | null | undefined): number | null {
  if (rawEpoch === null || rawEpoch === undefined || !Number.isFinite(rawEpoch)) return null;
  if (rawEpoch > 2400000) return rawEpoch;
  if (rawEpoch > 50000 && rawEpoch < 100000) return rawEpoch + 2400000.5;
  return rawEpoch + GAIA_JD_OFFSET;
}

/**
 * Converts a BJD / JD timestamp to an ISO-like UTC string (YYYY-MM-DD HH:MM UTC).
 */
export function bjdToUtcString(bjd: number | null | undefined): string {
  if (bjd === null || bjd === undefined || !Number.isFinite(bjd)) return 'N/A';
  const ms = (bjd - UNIX_EPOCH_JD) * 86400 * 1000;
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return 'N/A';
  return `${d.toISOString().slice(0, 16).replace('T', ' ')} UTC`;
}

export interface PredictedEphemerisEvent {
  cycleIndex: number;
  bjdTcb: number;
  utcString: string;
}

/**
 * Propagates a measured transit mid-time or periastron epoch forward to the next N upcoming
 * observable windows after `nowDate`.
 */
export function predictUpcomingEphemeris(
  rawEpoch: number | null | undefined,
  periodDays: number | null | undefined,
  count = 4,
  nowDate: Date = new Date()
): PredictedEphemerisEvent[] {
  const t0 = normalizeToBjdTcb(rawEpoch);
  if (t0 === null || !periodDays || !Number.isFinite(periodDays) || periodDays <= 0.05) {
    return [];
  }
  const nowJd = nowDate.getTime() / 86400000 + UNIX_EPOCH_JD;
  const firstCycle = Math.ceil((nowJd - t0) / periodDays);
  const events: PredictedEphemerisEvent[] = [];
  for (let i = 0; i < count; i++) {
    const cycleIndex = firstCycle + i;
    const bjdTcb = t0 + cycleIndex * periodDays;
    events.push({
      cycleIndex,
      bjdTcb: Number(bjdTcb.toFixed(5)),
      utcString: bjdToUtcString(bjdTcb),
    });
  }
  return events;
}

/**
 * Estimates RV semi-amplitude K1 (m/s) for an edge-on companion (sin i = 1).
 * Uses standard Keplerian expression:
 *   K1 = (28.4329 / sqrt(1 - e^2)) * (M2 / M_Jup) * (M1 + M2)^(-2/3) * (P / yr)^(-1/3)
 */
export function estimateRvSemiAmplitudeMs(params: {
  periodDays: number | null | undefined;
  hostMassSolar: number | null | undefined;
  companionMassSolar?: number | null;
  planetRadiusEarth?: number | null;
  eccentricity?: number | null;
  measuredSemiAmpKmS?: number | null;
}): { k1Ms: number | null; source: 'measured_nss' | 'keplerian_est' | null } {
  if (
    params.measuredSemiAmpKmS !== null &&
    params.measuredSemiAmpKmS !== undefined &&
    Number.isFinite(params.measuredSemiAmpKmS) &&
    params.measuredSemiAmpKmS > 0
  ) {
    return { k1Ms: Number((params.measuredSemiAmpKmS * 1000).toFixed(1)), source: 'measured_nss' };
  }
  const P = params.periodDays;
  if (!P || !Number.isFinite(P) || P <= 0.05) return { k1Ms: null, source: null };
  const m1 = params.hostMassSolar && params.hostMassSolar > 0.08 ? params.hostMassSolar : 1.0;

  let m2Solar = params.companionMassSolar ?? null;
  if (
    (m2Solar === null || !Number.isFinite(m2Solar) || m2Solar <= 0) &&
    params.planetRadiusEarth &&
    params.planetRadiusEarth > 0
  ) {
    // Chen & Kipping (2017) piecewise M-R approximation for transit follow-up RV budget
    const rE = params.planetRadiusEarth;
    let mEarth: number;
    if (rE < 1.23) {
      mEarth = Math.pow(rE, 3.58);
    } else if (rE < 11.0) {
      mEarth = Math.pow(rE / 1.23, 1.7) * 2.1;
    } else {
      mEarth = 318.0 * Math.pow(rE / 11.2, 1.2);
    }
    m2Solar = mEarth / 332946.0;
  }

  if (!m2Solar || !Number.isFinite(m2Solar) || m2Solar <= 0) return { k1Ms: null, source: null };

  const e = Math.min(0.92, Math.max(0, params.eccentricity ?? 0));
  const m2Jup = m2Solar * SOLAR_TO_JUPITER_MASS;
  const pYr = P / 365.25;
  const k1 =
    (28.4329 / Math.sqrt(Math.max(0.05, 1 - e * e))) *
    m2Jup *
    Math.pow(m1 + m2Solar, -2 / 3) *
    Math.pow(pYr, -1 / 3);
  if (!Number.isFinite(k1) || k1 <= 0) return { k1Ms: null, source: null };
  return { k1Ms: Number(k1.toFixed(1)), source: 'keplerian_est' };
}

/**
 * Computes optimal observing season (opposition month when target transits local midnight)
 * and observatory hemisphere visibility from ICRS coordinates.
 */
export function computeSkyObservability(raDeg: number, decDeg: number): {
  hemisphere: 'Northern' | 'Equatorial (Both)' | 'Southern';
  bestObservingMonths: string;
  observatorySuggestions: string;
} {
  const hemisphere: 'Northern' | 'Equatorial (Both)' | 'Southern' =
    decDeg > 20 ? 'Northern' : decDeg < -20 ? 'Southern' : 'Equatorial (Both)';

  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const raHours = (((raDeg % 360) + 360) % 360) / 15;
  const peakIdx = Math.round((raHours / 2 + 8.5) % 12) % 12;
  const prev = months[(peakIdx + 11) % 12];
  const peak = months[peakIdx];
  const next = months[(peakIdx + 1) % 12];
  const bestObservingMonths = `${prev}-${next} (peak ${peak})`;

  const observatorySuggestions =
    hemisphere === 'Northern'
      ? 'Keck / Maunakea, Roque de los Muchachos (TNG/NOT), Calar Alto, Palomar'
      : hemisphere === 'Southern'
        ? 'ESO Paranal (VLT), La Silla (HARPS/NTT), Las Campanas (Magellan), Gemini-S'
        : 'Accessible from both Northern & Southern facilities (VLT, Keck, Gemini, LCO)';

  return { hemisphere, bestObservingMonths, observatorySuggestions };
}

export interface FollowUpFeasibility {
  hemisphere: 'Northern' | 'Equatorial (Both)' | 'Southern';
  bestObservingMonths: string;
  observatorySuggestions: string;
  rvSemiAmpMs: number | null;
  rvSource: 'measured_nss' | 'keplerian_est' | null;
  projectedSepMas: number | null;
  astrometricReflexMas: number | null;
  recommendedProgram: string;
  photometryFeasibility: string;
  spectroscopyFeasibility: string;
  imagingFeasibility: string;
}

export function computeFollowUpFeasibility(input: {
  ra: number;
  dec: number;
  photGMeanMag: number | null;
  distancePc: number | null;
  hostMassSolar: number | null;
  primaryClass: AnomalyClass;
  periodDays: number | null;
  semiMajorAxisAu: number | null;
  eccentricity: number | null;
  transitDepthPpm: number | null;
  planetRadiusEarth: number | null;
  companionMinMassSolar: number | null;
  measuredRvSemiAmpKmS: number | null;
}): FollowUpFeasibility {
  const sky = computeSkyObservability(input.ra, input.dec);
  const rv = estimateRvSemiAmplitudeMs({
    periodDays: input.periodDays,
    hostMassSolar: input.hostMassSolar,
    companionMassSolar: input.companionMinMassSolar,
    planetRadiusEarth: input.planetRadiusEarth,
    eccentricity: input.eccentricity,
    measuredSemiAmpKmS: input.measuredRvSemiAmpKmS,
  });

  let projectedSepMas: number | null = null;
  let astrometricReflexMas: number | null = null;
  if (input.semiMajorAxisAu && input.semiMajorAxisAu > 0 && input.distancePc && input.distancePc > 0) {
    projectedSepMas = Number(((input.semiMajorAxisAu / input.distancePc) * 1000).toFixed(2));
    if (input.companionMinMassSolar && input.companionMinMassSolar > 0) {
      const m1 = input.hostMassSolar && input.hostMassSolar > 0.08 ? input.hostMassSolar : 1.0;
      astrometricReflexMas = Number(
        ((input.companionMinMassSolar / (m1 + input.companionMinMassSolar)) * projectedSepMas).toFixed(3)
      );
    }
  }

  const gMag = input.photGMeanMag;
  const depthPpm = input.transitDepthPpm;

  let photometryFeasibility =
    'No periodic transit ephemeris; time-series photometry optional for rotation period or eclipse check.';
  if (depthPpm && depthPpm > 0) {
    if (depthPpm >= 3000) {
      photometryFeasibility = `Deep dip (${Math.round(depthPpm)} ppm / ${(depthPpm / 921).toFixed(1)} mmag): readily detectable with 0.4-1.0m ground photometers (LCOGT, MuSCAT) for chromaticity check.`;
    } else if (depthPpm >= 800) {
      photometryFeasibility = `Moderate depth (${Math.round(depthPpm)} ppm): requires 1-2m ground-based diffuser photometry or TESS/CHEOPS verification.`;
    } else {
      photometryFeasibility = `Shallow signal (${Math.round(depthPpm)} ppm): space-based photometry (CHEOPS, TESS) required for confirmation.`;
    }
  }

  let spectroscopyFeasibility = 'Insufficient orbital parameters to size RV campaign.';
  if (gMag !== null) {
    if (rv.k1Ms !== null && rv.k1Ms >= 500) {
      spectroscopyFeasibility =
        gMag <= 14.5
          ? `High RV amplitude (~${(rv.k1Ms / 1000).toFixed(2)} km/s) at G=${gMag.toFixed(1)}: 2-4 epochs on 2-4m medium/high-res spectrograph (FIES, FEROS, TRES, CHIRON) confirm orbit.`
          : `High RV amplitude (~${(rv.k1Ms / 1000).toFixed(2)} km/s) on faint target (G=${gMag.toFixed(1)}): 4-8m class spectrograph (X-Shooter, MagE, ESI) recommended.`;
    } else if (rv.k1Ms !== null && rv.k1Ms >= 10) {
      spectroscopyFeasibility =
        gMag <= 12.5
          ? `Precision RV regime (~${rv.k1Ms.toFixed(1)} m/s) at G=${gMag.toFixed(1)}: well suited for HARPS, HARPS-N, NEID, MAROON-X, or PFS.`
          : `Precision RV regime (~${rv.k1Ms.toFixed(1)} m/s) at G=${gMag.toFixed(1)}: requires 8-10m EPRV facility (ESPRESSO, Keck/HIRES, KPF).`;
    } else if (rv.k1Ms !== null) {
      spectroscopyFeasibility = `Sub-10 m/s RV amplitude (~${rv.k1Ms.toFixed(1)} m/s) at G=${gMag.toFixed(1)}: extreme-precision RV (ESPRESSO / EXPRES / KPF) needed.`;
    } else {
      spectroscopyFeasibility = `Reconnaissance spectrum at G=${gMag.toFixed(1)} recommended to measure v sin i, Teff, [Fe/H], and rule out SB2 contamination.`;
    }
  }

  let imagingFeasibility =
    'High-resolution speckle imaging (Zorro/Alopeke, SAI, NESSI) recommended to constrain sub-arcsecond stellar blends.';
  if (projectedSepMas !== null) {
    if (projectedSepMas >= 100) {
      imagingFeasibility = `Projected separation ~${projectedSepMas.toFixed(0)} mas: directly resolvable via Adaptive Optics (VLT/SPHERE, Keck/NIRC2) or speckle interferometry.`;
    } else if (projectedSepMas >= 5) {
      imagingFeasibility = `Projected separation ~${projectedSepMas.toFixed(1)} mas: within reach of optical/NIR interferometry (VLTI/GRAVITY, CHARA) if flux contrast permits.`;
    }
  }

  let recommendedProgram = 'Reconnaissance spectroscopy + speckle imaging to rule out unresolved stellar blends.';
  if (input.primaryClass === 'compact_binary') {
    recommendedProgram =
      'Multi-epoch RV + X-ray/UV archival check (eROSITA, XMM-Newton, GALEX) to verify dark compact companion mass function.';
  } else if (input.primaryClass === 'brown_dwarf') {
    recommendedProgram =
      '2-4 epoch RV orbit confirmation + NIR spectroscopy/AO to constrain substellar companion mass (13-80 M_Jup) and rule out diluted binary.';
  } else if (input.primaryClass === 'transit_planet') {
    recommendedProgram =
      'Multi-band transit photometry (chromaticity test) + speckle imaging + EPRV mass measurement.';
  } else if (input.primaryClass === 'rv_astrometric_planet') {
    recommendedProgram =
      'Precision radial-velocity monitoring across orbital phase to verify astrometric/RV companion mass and sin i.';
  } else if (input.primaryClass === 'multiple_system') {
    recommendedProgram =
      'High-resolution spectroscopy of resolved components to confirm common radial velocity, metallicity, and dynamical binding.';
  } else if (input.primaryClass === 'dust_dipper') {
    recommendedProgram =
      'Multi-band (g/r/i/z + NIR) photometric monitoring + WISE/2MASS SED check for circumstellar dust reddening.';
  } else if (input.primaryClass === 'spectral_anomaly') {
    recommendedProgram =
      'Medium/high-resolution optical spectroscopy (R > 10,000) to confirm emission/absorption anomalies and check radial-velocity variability.';
  }

  return {
    ...sky,
    rvSemiAmpMs: rv.k1Ms,
    rvSource: rv.source,
    projectedSepMas,
    astrometricReflexMas,
    recommendedProgram,
    photometryFeasibility,
    spectroscopyFeasibility,
    imagingFeasibility,
  };
}

/**
 * Generates an exact ESA Gaia TAP ADQL query to independently reproduce & inspect this target.
 */
export function buildGaiaAdqlQuery(sourceId: string, release: 'gaiadr3' | 'gaiadr4'): string {
  const cleanId = sourceId.replace(/[^0-9]/g, '');
  const schema = release === 'gaiadr4' ? 'gaiadr4' : 'gaiadr3';
  return [
    `SELECT g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.pmra, g.pmdec,`,
    `       g.phot_g_mean_mag, g.bp_rp, g.ruwe, g.radial_velocity, g.radial_velocity_error,`,
    `       nss.nss_solution_type, nss.period, nss.eccentricity, nss.semi_amplitude_primary, nss.significance`,
    `FROM ${schema}.gaia_source AS g`,
    `LEFT JOIN ${schema}.nss_two_body_orbit AS nss ON g.source_id = nss.source_id`,
    `WHERE g.source_id = ${cleanId}`,
  ].join('\n');
}

export interface ExternalArchiveUrls {
  simbad: string;
  aladin: string;
  vizier: string;
  exofop: string;
  esaArchive: string;
}

export function buildExternalArchiveUrls(
  sourceId: string,
  raDeg: number,
  decDeg: number,
  release: 'gaiadr3' | 'gaiadr4'
): ExternalArchiveUrls {
  const raStr = raDeg.toFixed(6);
  const decStr = decDeg.toFixed(6);
  const coord = encodeURIComponent(`${raStr} ${decStr}`);
  const idEnc = encodeURIComponent(`Gaia ${release === 'gaiadr4' ? 'DR4' : 'DR3'} ${sourceId}`);
  return {
    simbad: `https://simbad.cds.unistra.fr/simbad/sim-coo?Coord=${coord}&Radius=5&Radius.unit=arcsec`,
    aladin: `https://aladin.cds.unistra.fr/AladinLite/?target=${coord}&fov=0.05&survey=P%2FDSS2%2Fcolor`,
    vizier: `https://vizier.cds.unistra.fr/viz-bin/VizieR-4?-c=${coord}&-c.rs=5`,
    exofop: `https://exofop.ipac.caltech.edu/tess/gototicid.php?target=${idEnc}`,
    esaArchive: `https://gea.esac.esa.int/archive/`,
  };
}

export function escapeXml(val: unknown): string {
  if (val === null || val === undefined) return '';
  return String(val)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

export interface VotableFieldSpec {
  name: string;
  datatype: 'char' | 'double' | 'float' | 'int' | 'long';
  arraysize?: string;
  unit?: string;
  ucd?: string;
  description?: string;
}

/**
 * Builds an IVOA VOTable 1.4 compliant XML document readable by TOPCAT, Aladin, and Astropy.
 */
export function buildVotableDocument(params: {
  resourceName: string;
  description: string;
  tables: Array<{
    name: string;
    description: string;
    fields: VotableFieldSpec[];
    rows: Array<Array<string | number | null | undefined>>;
  }>;
}): string {
  const lines: string[] = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">`,
    `  <DESCRIPTION>${escapeXml(params.description)}</DESCRIPTION>`,
    `  <RESOURCE name="${escapeXml(params.resourceName)}">`,
    `    <COOSYS ID="J2016" system="ICRS" epoch="J2016.0"/>`,
    `    <INFO name="CREATOR" value="Gaia Sentinel Observatory Workstation"/>`,
    `    <INFO name="TIMESTAMP_UTC" value="${new Date().toISOString()}"/>`,
  ];

  for (const tbl of params.tables) {
    lines.push(`    <TABLE name="${escapeXml(tbl.name)}">`);
    lines.push(`      <DESCRIPTION>${escapeXml(tbl.description)}</DESCRIPTION>`);
    for (const f of tbl.fields) {
      const attrs = [
        `name="${escapeXml(f.name)}"`,
        `datatype="${f.datatype}"`,
        f.arraysize ? `arraysize="${escapeXml(f.arraysize)}"` : '',
        f.unit ? `unit="${escapeXml(f.unit)}"` : '',
        f.ucd ? `ucd="${escapeXml(f.ucd)}"` : '',
        f.name === 'ra' || f.name === 'dec' ? `ref="J2016"` : '',
      ]
        .filter(Boolean)
        .join(' ');
      if (f.description) {
        lines.push(`      <FIELD ${attrs}><DESCRIPTION>${escapeXml(f.description)}</DESCRIPTION></FIELD>`);
      } else {
        lines.push(`      <FIELD ${attrs}/>`);
      }
    }
    lines.push(`      <DATA>`);
    lines.push(`        <TABLEDATA>`);
    for (const row of tbl.rows) {
      const cells = row
        .map((v) => {
          if (v === null || v === undefined || (typeof v === 'number' && !Number.isFinite(v))) {
            return '<TD/>';
          }
          return `<TD>${escapeXml(v)}</TD>`;
        })
        .join('');
      lines.push(`          <TR>${cells}</TR>`);
    }
    lines.push(`        </TABLEDATA>`);
    lines.push(`      </DATA>`);
    lines.push(`    </TABLE>`);
  }

  lines.push(`  </RESOURCE>`);
  lines.push(`</VOTABLE>`);
  return lines.join('\n');
}

// ============================================================================
// Astrophysical Spectral Feature Interpreter (Gaia XP & RVS Diagnostics)
// ============================================================================

export interface SpectralFeatureExplanation {
  wavelengthNm: number;
  sigma: number;
  polarity: 'emission' | 'absorption';
  species: string;
  verdict: 'expected_photospheric' | 'calibration_caution' | 'genuinely_unusual';
  shortLabel: string;
  explanation: string;
}

export function isExpectedPhotosphericAbsorption(
  wavelengthNm: number,
  teffK: number | null | undefined
): boolean {
  const t = teffK ?? null;
  // Mg I b triplet (516.7-518.4 nm) + MgH molecular band (505-525 nm) + TiO alpha band (516.7 nm):
  // Normal deep broad photospheric trough in cool G/K/M stars (Teff < 5600 K)
  if (wavelengthNm >= 502 && wavelengthNm <= 534 && (t === null || t < 5650)) {
    return true;
  }
  // TiO molecular absorption troughs in M-type and late-K stars
  if (
    ((wavelengthNm >= 610 && wavelengthNm <= 635) ||
      (wavelengthNm >= 695 && wavelengthNm <= 730) ||
      (wavelengthNm >= 755 && wavelengthNm <= 795)) &&
    t !== null &&
    t < 4100
  ) {
    return true;
  }
  // Na I D doublet (589.3 nm) in cool K/M stars
  if (wavelengthNm >= 580 && wavelengthNm <= 598 && t !== null && t < 5000) {
    return true;
  }
  // Strong Balmer H-beta / H-alpha absorption in hot A/F stars
  if (
    ((wavelengthNm >= 478 && wavelengthNm <= 494) || (wavelengthNm >= 648 && wavelengthNm <= 664)) &&
    t !== null &&
    t > 6000
  ) {
    return true;
  }
  // Ca II Infrared Triplet (849.8, 854.2, 866.2 nm) absorption in FGK stars
  if (wavelengthNm >= 845 && wavelengthNm <= 872 && (t === null || t < 6800)) {
    return true;
  }
  // G-band CH (~430 nm) in G/K stars
  if (wavelengthNm >= 422 && wavelengthNm <= 438 && t !== null && t >= 4200 && t <= 6100) {
    return true;
  }
  return false;
}

export function explainSpectralFeature(params: {
  wavelengthNm: number;
  sigma: number;
  polarity: 'emission' | 'absorption';
  species: string;
  teffK: number | null | undefined;
  logg?: number | null;
  galLatDeg?: number | null;
  isXpSpectrum?: boolean;
}): SpectralFeatureExplanation {
  const { wavelengthNm: wl, sigma, polarity, species, teffK, logg, galLatDeg, isXpSpectrum = true } = params;
  const t = teffK ?? null;

  // 1. Mg I b / MgH / TiO alpha trough (~502-534 nm)
  if (wl >= 502 && wl <= 534) {
    if (polarity === 'absorption') {
      if (t === null || t < 5650) {
        const gravityNote =
          logg !== null && logg !== undefined
            ? logg >= 4.2
              ? ' High surface gravity (dwarf log g) further strengthens the broad MgH wings.'
              : logg < 3.5
                ? ' Lower giant-star gravity narrows MgH while keeping strong metal-line blanketing.'
                : ''
            : '';
        return {
          wavelengthNm: wl,
          sigma,
          polarity,
          species: 'Mg I b / MgH Band',
          verdict: 'expected_photospheric',
          shortLabel: 'Normal cool-star photospheric trough',
          explanation: `A deep, broad dip around 517.5 nm is the classic Mg I b triplet + Magnesium Hydride (MgH) molecular bandhead (and TiO alpha band in M stars). In cool stars${t ? ` (Teff ~${Math.round(t)} K)` : ''}, this is one of the strongest normal optical absorption troughs—especially prominent in Gaia XP prism spectra.${gravityNote}`,
        };
      }
      return {
        wavelengthNm: wl,
        sigma,
        polarity,
        species: 'Mg I b / MgH Band',
        verdict: 'genuinely_unusual',
        shortLabel: 'Unusually strong Mg dip for hot star',
        explanation: `Strong Mg b / MgH absorption at 517 nm is unexpected in a warm/hot star (Teff ~${Math.round(t)} K). Possible causes include a composite binary with a cooler K/M companion, chemical peculiarity, or an inaccurate Gaia Teff estimate.`,
      };
    }
    return {
      wavelengthNm: wl,
      sigma,
      polarity,
      species: 'Mg I b / [Fe II] Region',
      verdict: 'genuinely_unusual',
      shortLabel: 'Emission near 517 nm',
      explanation: `Apparent emission near 517 nm is uncommon in normal photospheres; verify against Gaia XP basis-function ringing or consider active accretion / [O III] 500.7 nm nebular contamination.`,
    };
  }

  // 2. Gaia XP BP/RP crossover & H-alpha (~625-672 nm)
  if (wl >= 648 && wl <= 665) {
    if (polarity === 'emission') {
      return {
        wavelengthNm: wl,
        sigma,
        polarity,
        species: 'H-alpha (656.3 nm)',
        verdict: isXpSpectrum && sigma < 5.5 ? 'calibration_caution' : 'genuinely_unusual',
        shortLabel: isXpSpectrum ? 'H-alpha emission (check XP splice)' : 'H-alpha emission',
        explanation: `Flux excess near H-alpha (656.3 nm) can indicate chromospheric magnetic activity (flaring K/M dwarf), a Be star decretion disk, T Tauri accretion, or an interacting binary.${isXpSpectrum ? ' Caution: Gaia BP and RP prisms overlap near 635-665 nm, so moderate XP bumps should be verified with slit spectroscopy.' : ''}`,
      };
    }
    if (t !== null && t > 6000) {
      return {
        wavelengthNm: wl,
        sigma,
        polarity,
        species: 'H-alpha (656.3 nm)',
        verdict: 'expected_photospheric',
        shortLabel: 'Normal Balmer absorption (A/F star)',
        explanation: `Strong H-alpha absorption at 656.3 nm is completely normal in hot A- and F-type stars (Teff ~${Math.round(t)} K), where hydrogen Balmer lines peak in strength.`,
      };
    }
    return {
      wavelengthNm: wl,
      sigma,
      polarity,
      species: 'H-alpha / XP Splice',
      verdict: isXpSpectrum ? 'calibration_caution' : 'expected_photospheric',
      shortLabel: isXpSpectrum ? 'BP/RP prism overlap region' : 'H-alpha absorption',
      explanation: `An absorption dip near 656 nm in a cooler star is commonly either normal H-alpha absorption or a Gaia BP/RP prism splice artifact in the 635-665 nm overlap zone.`,
    };
  }

  // 3. H-beta (486.1 nm)
  if (wl >= 478 && wl <= 494) {
    if (polarity === 'emission') {
      return {
        wavelengthNm: wl,
        sigma,
        polarity,
        species: 'H-beta (486.1 nm)',
        verdict: 'genuinely_unusual',
        shortLabel: 'Balmer H-beta emission',
        explanation: `H-beta emission indicates hot circumstellar gas, chromospheric flaring, an accreting young star (T Tauri / Herbig Ae/Be), or a cataclysmic/symbiotic binary.`,
      };
    }
    if (t !== null && t > 6000) {
      return {
        wavelengthNm: wl,
        sigma,
        polarity,
        species: 'H-beta (486.1 nm)',
        verdict: 'expected_photospheric',
        shortLabel: 'Normal Balmer absorption (A/F star)',
        explanation: `Deep H-beta absorption (486.1 nm) is standard in A- and F-type atmospheres (Teff ~${Math.round(t)} K).`,
      };
    }
  }

  // 4. Na I D Doublet (~580-598 nm)
  if (wl >= 580 && wl <= 598) {
    if (polarity === 'absorption') {
      const lowGalLat = galLatDeg !== null && galLatDeg !== undefined && Math.abs(galLatDeg) < 15;
      if (t !== null && t < 5000) {
        return {
          wavelengthNm: wl,
          sigma,
          polarity,
          species: 'Na I D (589.3 nm)',
          verdict: 'expected_photospheric',
          shortLabel: 'Normal cool-star Na D trough',
          explanation: `Strong Na I D resonance absorption around 589.3 nm is expected in cool K- and M-type dwarfs (Teff ~${Math.round(t)} K)${lowGalLat ? ', and can be further deepened by interstellar sodium along this low Galactic-latitude sightline.' : '.'}`,
        };
      }
      return {
        wavelengthNm: wl,
        sigma,
        polarity,
        species: 'Na I D (589.3 nm)',
        verdict: lowGalLat ? 'expected_photospheric' : 'genuinely_unusual',
        shortLabel: lowGalLat ? 'Likely interstellar Na D absorption' : 'Strong Na D in warm star',
        explanation: lowGalLat
          ? `At Galactic latitude b = ${galLatDeg?.toFixed(1)}°, a strong Na I D dip in a warm star is typically caused by foreground interstellar gas and dust clouds.`
          : `Strong Na I D absorption in a warmer star away from the Galactic plane can indicate circumstellar gas/dust or an unresolved cool companion.`,
      };
    }
  }

  // 5. TiO Molecular Bands (~610-635, 695-730, 755-795 nm)
  if (
    (wl >= 610 && wl <= 635) ||
    (wl >= 695 && wl <= 730) ||
    (wl >= 755 && wl <= 795)
  ) {
    if (polarity === 'absorption') {
      if (t !== null && t < 4100) {
        return {
          wavelengthNm: wl,
          sigma,
          polarity,
          species: 'TiO Molecular Band',
          verdict: 'expected_photospheric',
          shortLabel: 'Normal M-dwarf TiO molecular band',
          explanation: `Deep Titanium Oxide (TiO) molecular bands near ${wl.toFixed(0)} nm are the defining photospheric signature of cool M-type stars (Teff ~${Math.round(t)} K), not an anomaly.`,
        };
      }
      return {
        wavelengthNm: wl,
        sigma,
        polarity,
        species: 'TiO / Telluric Band',
        verdict: 'genuinely_unusual',
        shortLabel: 'Cool molecular band in warm star',
        explanation: `A broad TiO-like trough near ${wl.toFixed(0)} nm in a star with Teff ${t ? `~${Math.round(t)} K` : 'above 4100 K'} can reveal a composite binary (hot primary + unseen M-dwarf/giant) or misestimated temperature.`,
      };
    }
  }

  // 6. Ca II Infrared Triplet (849.8, 854.2, 866.2 nm)
  if (wl >= 845 && wl <= 872) {
    if (polarity === 'emission') {
      return {
        wavelengthNm: wl,
        sigma,
        polarity,
        species: 'Ca II IRT (850-866 nm)',
        verdict: 'genuinely_unusual',
        shortLabel: 'Chromospheric Ca II emission',
        explanation: `Emission or core-reversal in the Ca II Infrared Triplet is a strong indicator of active chromospheres, stellar youth (pre-main-sequence), or tidal spin-up in a close binary.`,
      };
    }
    return {
      wavelengthNm: wl,
      sigma,
      polarity,
      species: 'Ca II IRT (850-866 nm)',
      verdict: 'expected_photospheric',
      shortLabel: 'Normal Ca II triplet absorption',
      explanation: `The Ca II Infrared Triplet (849.8 / 854.2 / 866.2 nm) is the strongest normal absorption feature in Gaia RVS and red XP spectra of FGK stars.`,
    };
  }

  // 7. Gaia XP BP/RP Overlap Zone generic caution (625-675 nm)
  if (isXpSpectrum && wl >= 625 && wl <= 675) {
    return {
      wavelengthNm: wl,
      sigma,
      polarity,
      species,
      verdict: 'calibration_caution',
      shortLabel: 'Gaia XP BP/RP splice zone',
      explanation: `Feature at ${wl.toFixed(1)} nm lies inside the Gaia BP/RP prism overlap region (625-675 nm), where Hermite basis-function ringing frequently produces artificial dips/bumps. Confirm with RVS or ground spectroscopy.`,
    };
  }

  // Default fallback
  return {
    wavelengthNm: wl,
    sigma,
    polarity,
    species,
    verdict: polarity === 'emission' ? 'genuinely_unusual' : 'calibration_caution',
    shortLabel: polarity === 'emission' ? 'Unidentified emission excess' : 'Unidentified absorption residual',
    explanation:
      polarity === 'emission'
        ? `Coherent +${sigma.toFixed(1)}σ excess at ${wl.toFixed(1)} nm (${species}). Verify whether this persists in slit spectroscopy (possible emission line, flare, or XP basis ringing).`
        : `Coherent -${sigma.toFixed(1)}σ absorption trough at ${wl.toFixed(1)} nm (${species}). Could represent blended metal/molecular bands, C2 Swan bands (carbon star if ~473/516/563 nm), or XP continuum ringing.`,
  };
}



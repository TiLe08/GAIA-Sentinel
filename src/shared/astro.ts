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
 * Estimates MK spectral classification (e.g. G2V, K4V, M1V, K1III) from Gaia Teff & log g.
 */
export function deriveSpectralType(teffK: number | null | undefined, logg?: number | null): string | null {
  if (teffK === null || teffK === undefined || !Number.isFinite(teffK) || teffK < 2000) return null;

  const brackets: Array<{ letter: string; hi: number; lo: number }> = [
    { letter: 'O', hi: 50000, lo: 30000 },
    { letter: 'B', hi: 30000, lo: 10000 },
    { letter: 'A', hi: 10000, lo: 7500 },
    { letter: 'F', hi: 7500, lo: 6000 },
    { letter: 'G', hi: 6000, lo: 5200 },
    { letter: 'K', hi: 5200, lo: 3700 },
    { letter: 'M', hi: 3700, lo: 2000 },
  ];

  const b = brackets.find((item) => teffK >= item.lo) ?? brackets[brackets.length - 1];
  const frac = Math.min(0.99, Math.max(0, (b.hi - teffK) / Math.max(1, b.hi - b.lo)));
  const subClass = Math.min(9, Math.max(0, Math.floor(frac * 10)));

  let lumClass = 'V';
  if (logg !== null && logg !== undefined && Number.isFinite(logg)) {
    if (logg < 1.8) lumClass = 'I';
    else if (logg < 3.3) lumClass = 'III';
    else if (logg < 3.95) lumClass = 'IV';
    else if (logg > 6.5) lumClass = 'WD';
  }
  return `${b.letter}${subClass}${lumClass}`;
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
    'dr4ExoplanetProba' | 'dr4CompactMassRatio' | 'dr4MultiplicityPairs' | 'nssOrbit' | 'gaiaTransitHint' | 'epochPhotometry'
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

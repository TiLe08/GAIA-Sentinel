import { jsPDF } from 'jspdf';
import { GIFEncoder, quantize, applyPalette } from 'gifenc';
import type { CandidateDetail } from '../shared/types.ts';
import {
  SOLAR_TO_JUPITER_MASS,
  EARTH_TO_JUPITER_RADIUS,
  bjdToUtcString,
  buildExternalArchiveUrls,
  buildGaiaAdqlQuery,
  buildVotableDocument,
  computeAbsoluteMagG,
  computeDistanceTelemetry,
  computeFollowUpFeasibility,
  computeKinematics,
  deriveSpectralType,
  formatDecColon,
  formatRaColon,
  icrsToGalactic,
  normalizeToBjdTcb,
  predictUpcomingEphemeris,
  type VotableFieldSpec,
} from '../shared/astro.ts';
import { formatClassLabel, formatNoveltyLabel } from './api.ts';

function triggerDownload(blobOrUrl: Blob | string, filename: string): void {
  const url = typeof blobOrUrl === 'string' ? blobOrUrl : URL.createObjectURL(blobOrUrl);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  if (typeof blobOrUrl !== 'string') {
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

/**
 * Sanitizes text for jsPDF standard Type1 fonts (Helvetica / Courier) which only support
 * Latin-1 (WinAnsi) glyphs and garble Unicode astrophysics symbols like ☉, ⊕, ★, σ, μ, ≥.
 */
function pdfSafe(text: string | null | undefined): string {
  if (!text) return '';
  return text
    .replace(/M☉/g, 'M_sun')
    .replace(/R☉/g, 'R_sun')
    .replace(/L☉/g, 'L_sun')
    .replace(/R⊕/g, 'R_earth')
    .replace(/M⊕/g, 'M_earth')
    .replace(/★/g, ' stars')
    .replace(/±/g, '+/-')
    .replace(/σ/g, 'sigma')
    .replace(/μ/g, 'mu')
    .replace(/ϖ/g, 'plx')
    .replace(/α/g, 'alpha')
    .replace(/δ/g, 'delta')
    .replace(/ω/g, 'omega')
    .replace(/ρ/g, 'rho')
    .replace(/φ/g, 'phi')
    .replace(/≥/g, '>=')
    .replace(/≤/g, '<=')
    .replace(/≈/g, '~')
    .replace(/×/g, 'x')
    .replace(/−/g, '-')
    .replace(/–|—/g, '-')
    .replace(/·/g, '|')
    .replace(/•/g, '-')
    .replace(/[^\x20-\x7E\xA0-\xFF\n]/g, '');
}

function fmtNum(val: number | null | undefined, digits = 2, suffix = ''): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return 'N/A';
  return `${val.toFixed(digits)}${suffix}`;
}

function fmtWithErr(
  val: number | null | undefined,
  err: number | null | undefined,
  digits = 2,
  unit = ''
): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return 'N/A';
  const base = val.toFixed(digits);
  if (err !== null && err !== undefined && Number.isFinite(err) && err > 0) {
    return `${base} +/- ${err.toFixed(digits)}${unit ? ` ${unit}` : ''}`;
  }
  return `${base}${unit ? ` ${unit}` : ''}`;
}

function formatMassPair(massSolar: number | null | undefined): string {
  if (massSolar === null || massSolar === undefined || !Number.isFinite(massSolar) || massSolar <= 0) {
    return 'N/A';
  }
  const mJup = massSolar * SOLAR_TO_JUPITER_MASS;
  if (massSolar < 0.08) {
    return `${mJup.toFixed(2)} M_Jup (${massSolar.toFixed(4)} M_sun)`;
  }
  return `${massSolar.toFixed(3)} M_sun (${mJup.toFixed(0)} M_Jup)`;
}

function getPrimaryEpochRaw(detail: CandidateDetail): { raw: number | null; kind: 'Transit Mid-Time (T0)' | 'Reference Epoch' } {
  if (detail.dsp.blsEpoch !== null && Number.isFinite(detail.dsp.blsEpoch)) {
    return { raw: detail.dsp.blsEpoch, kind: 'Transit Mid-Time (T0)' };
  }
  if (detail.star.gaiaTransitHint?.transitReferenceTime) {
    return { raw: detail.star.gaiaTransitHint.transitReferenceTime, kind: 'Transit Mid-Time (T0)' };
  }
  return { raw: null, kind: 'Reference Epoch' };
}

function getTargetContext(detail: CandidateDetail) {
  const star = detail.star;
  const dist = computeDistanceTelemetry(star.parallaxMas, star.parallaxErrorMas, star.distancePc);
  const kin = computeKinematics(dist.distancePc, star.pmRaMasYr, star.pmDecMasYr, star.radialVelocityKmS);
  const gal = icrsToGalactic(star.ra, star.dec);
  const absMagG = computeAbsoluteMagG(star.photGMeanMag, dist.distancePc);
  const specType = detail.spectralType ?? deriveSpectralType(star.teffK, star.logg) ?? 'Unclassified';
  const raColon = formatRaColon(star.ra);
  const decColon = formatDecColon(star.dec);
  const periodDays = detail.dsp.physicalEstimates.orbitalPeriodDays ?? star.nssOrbit?.periodDays ?? null;
  const ecc = star.nssOrbit?.eccentricity ?? 0;
  const epochInfo = getPrimaryEpochRaw(detail);
  const t0Bjd = normalizeToBjdTcb(epochInfo.raw);
  const upcoming = predictUpcomingEphemeris(epochInfo.raw, periodDays, 4);
  const feasibility = computeFollowUpFeasibility({
    ra: star.ra,
    dec: star.dec,
    photGMeanMag: star.photGMeanMag,
    distancePc: dist.distancePc,
    hostMassSolar: star.massSolar,
    primaryClass: detail.primaryClass,
    periodDays,
    semiMajorAxisAu: detail.dsp.physicalEstimates.semiMajorAxisAu,
    eccentricity: star.nssOrbit?.eccentricity ?? null,
    transitDepthPpm: detail.dsp.blsDepthPpm,
    planetRadiusEarth: detail.dsp.physicalEstimates.planetRadiusEarth,
    companionMinMassSolar: detail.dsp.physicalEstimates.companionMinMassSolar,
    measuredRvSemiAmpKmS: star.nssOrbit?.semiAmplitudeKmS ?? null,
  });
  const adql = buildGaiaAdqlQuery(detail.sourceId, detail.release);
  const urls = buildExternalArchiveUrls(detail.sourceId, star.ra, star.dec, detail.release);
  const releaseLabel = detail.release === 'gaiadr4' ? 'DR4' : 'DR3';

  return {
    dist,
    kin,
    gal,
    absMagG,
    specType,
    raColon,
    decColon,
    periodDays,
    ecc,
    epochInfo,
    t0Bjd,
    upcoming,
    feasibility,
    adql,
    urls,
    releaseLabel,
  };
}

// ============================================================================
// Publication-Grade Light-Background Scientific Plot Renderers (ApJ / A&A Style)
// ============================================================================

/**
 * Panel (a): Phase-folded epoch photometry on a crisp white publication canvas,
 * OR if no epoch photometry exists, the Keplerian RV phase curve from Gaia NSS elements.
 */
function renderPublicationLightCurveOrRv(detail: CandidateDetail, width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;

  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, width, height);

  const padL = 74;
  const padR = 22;
  const padT = 36;
  const padB = 46;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const pts = detail.dsp.detrendedPoints.filter((p) => !p.isOutlier);

  if (pts.length > 0) {
    const ys = pts.map((p) => p.detrendedFlux);
    const depthFrac = detail.dsp.blsDepthPpm ? detail.dsp.blsDepthPpm / 1e6 : 0;
    const rawMin = Math.min(...ys, 1.0 - depthFrac, 0.994);
    const rawMax = Math.max(...ys, 1.004);
    const span = Math.max(0.008, rawMax - rawMin);
    const yMin = rawMin - span * 0.14;
    const yMax = rawMax + span * 0.16;

    const mapX = (ph: number) => padL + ((ph + 0.5) / 1.0) * plotW;
    const mapY = (f: number) => padT + ((yMax - f) / Math.max(1e-6, yMax - yMin)) * plotH;

    // Title
    ctx.fillStyle = '#0F172A';
    ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
    ctx.fillText(
      `(a) Phase-Folded Gaia G-Band Photometry (N = ${pts.length} epochs)`,
      padL,
      20
    );

    // Subtle gridlines
    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 0.8;
    for (let i = 1; i < 4; i++) {
      const gy = padT + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();
    }

    // Unity baseline
    const baseY = mapY(1.0);
    if (baseY >= padT && baseY <= padT + plotH) {
      ctx.strokeStyle = '#94A3B8';
      ctx.lineWidth = 1;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, baseY);
      ctx.lineTo(padL + plotW, baseY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Individual epochs (muted grey)
    ctx.fillStyle = 'rgba(100, 116, 139, 0.45)';
    for (const p of pts) {
      ctx.beginPath();
      ctx.arc(mapX(p.phase), mapY(p.detrendedFlux), 2.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Phase-binned points with 1-sigma error bars
    if (pts.length >= 8) {
      const bins = Math.min(20, Math.max(8, Math.floor(pts.length / 3)));
      for (let b = 0; b < bins; b++) {
        const x0 = -0.5 + b / bins;
        const x1 = x0 + 1 / bins;
        const bp = pts.filter((p) => p.phase >= x0 && (b === bins - 1 ? p.phase <= x1 : p.phase < x1));
        if (bp.length === 0) continue;
        const mx = bp.reduce((a, p) => a + p.phase, 0) / bp.length;
        const my = bp.reduce((a, p) => a + p.detrendedFlux, 0) / bp.length;
        const sd =
          bp.length > 1
            ? Math.sqrt(bp.reduce((a, p) => a + (p.detrendedFlux - my) ** 2, 0) / (bp.length - 1)) /
              Math.sqrt(bp.length)
            : 0.001;
        const cx = mapX(mx);
        const cy = mapY(my);
        ctx.strokeStyle = '#0F172A';
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(cx, Math.max(padT, mapY(my + sd)));
        ctx.lineTo(cx, Math.min(padT + plotH, mapY(my - sd)));
        ctx.stroke();

        // Error bar caps
        ctx.beginPath();
        ctx.moveTo(cx - 2.5, Math.max(padT, mapY(my + sd)));
        ctx.lineTo(cx + 2.5, Math.max(padT, mapY(my + sd)));
        ctx.moveTo(cx - 2.5, Math.min(padT + plotH, mapY(my - sd)));
        ctx.lineTo(cx + 2.5, Math.min(padT + plotH, mapY(my - sd)));
        ctx.stroke();

        ctx.fillStyle = '#0F172A';
        ctx.beginPath();
        ctx.arc(cx, cy, 3.1, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Trapezoid transit model curve (crimson)
    if (detail.dsp.blsPeriodDays && detail.dsp.blsDepthPpm && detail.dsp.blsDepthPpm > 100 && detail.dsp.blsDurationHours) {
      const halfDur = Math.min(
        0.16,
        Math.max(0.012, (detail.dsp.blsDurationHours / 24 / detail.dsp.blsPeriodDays) * 0.5)
      );
      const dropF = 1.0 - detail.dsp.blsDepthPpm / 1e6;
      ctx.strokeStyle = '#B91C1C';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(mapX(-0.5), mapY(1.0));
      ctx.lineTo(mapX(-halfDur), mapY(1.0));
      ctx.lineTo(mapX(-halfDur * 0.78), mapY(dropF));
      ctx.lineTo(mapX(halfDur * 0.78), mapY(dropF));
      ctx.lineTo(mapX(halfDur), mapY(1.0));
      ctx.lineTo(mapX(0.5), mapY(1.0));
      ctx.stroke();
    }

    // Publication 4-sided axes & inward ticks
    drawPublicationAxes(ctx, padL, padT, plotW, plotH, {
      xTicks: ['-0.50', '-0.25', '0.00', '+0.25', '+0.50'],
      yMin,
      yMax,
      yDigits: 4,
      xLabel: 'Orbital Phase (phi)',
      yLabel: 'Relative Detrended Flux',
    });

    // Clean legend box (top right inside frame)
    const periodStr = detail.dsp.blsPeriodDays ? `P = ${detail.dsp.blsPeriodDays.toFixed(4)} d` : 'Unfolded';
    const depthStr = detail.dsp.blsDepthPpm ? `depth = ${Math.round(detail.dsp.blsDepthPpm)} ppm` : '';
    const snrStr = `SNR = ${detail.dsp.blsSnr.toFixed(1)}`;
    const legendText = [periodStr, depthStr, snrStr].filter(Boolean).join('  |  ');
    ctx.font = '11px monospace';
    const lw = Math.min(plotW - 16, ctx.measureText(legendText).width + 16);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
    ctx.fillRect(padL + plotW - lw - 8, padT + 8, lw, 20);
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 0.8;
    ctx.strokeRect(padL + plotW - lw - 8, padT + 8, lw, 20);
    ctx.fillStyle = '#1E293B';
    ctx.fillText(legendText, padL + plotW - lw, padT + 22);

    return canvas;
  }

  // Fallback when no epoch photometry exists: render Keplerian RV phase curve from NSS / estimated K1
  const ctxInfo = getTargetContext(detail);
  const k1KmS = ctxInfo.feasibility.rvSemiAmpMs !== null ? ctxInfo.feasibility.rvSemiAmpMs / 1000 : null;
  const gamma = detail.star.radialVelocityKmS ?? 0;
  const e = Math.min(0.88, Math.max(0, detail.star.nssOrbit?.eccentricity ?? 0));
  let omegaRad = Math.PI / 2;
  const nss = detail.star.nssOrbit;
  if (
    nss &&
    nss.aThieleInnes !== null &&
    nss.bThieleInnes !== null &&
    nss.fThieleInnes !== null &&
    nss.gThieleInnes !== null
  ) {
    const sumAngle = Math.atan2(nss.bThieleInnes - nss.fThieleInnes, nss.aThieleInnes + nss.gThieleInnes);
    const diffAngle = Math.atan2(-nss.bThieleInnes - nss.fThieleInnes, nss.aThieleInnes - nss.gThieleInnes);
    omegaRad = 0.5 * (sumAngle + diffAngle);
  }

  ctx.fillStyle = '#0F172A';
  ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText(
    k1KmS !== null
      ? `(a) Keplerian Radial Velocity Phase Model (${ctxInfo.feasibility.rvSource === 'measured_nss' ? 'Gaia NSS' : 'Keplerian Est.'})`
      : `(a) Photometric / RV Phase Telemetry`,
    padL,
    20
  );

  if (k1KmS !== null && k1KmS > 0 && ctxInfo.periodDays) {
    // Solve Kepler's equation across orbital phase [0, 1]
    const samples: Array<{ phase: number; rv: number }> = [];
    for (let i = 0; i <= 160; i++) {
      const phase = i / 160;
      const M = phase * 2 * Math.PI;
      let E = M;
      for (let it = 0; it < 6; it++) {
        E = E - (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
      }
      const nu = 2 * Math.atan2(Math.sqrt(1 + e) * Math.sin(E / 2), Math.sqrt(1 - e) * Math.cos(E / 2));
      const rv = gamma + k1KmS * (Math.cos(nu + omegaRad) + e * Math.cos(omegaRad));
      samples.push({ phase, rv });
    }
    const rvs = samples.map((s) => s.rv);
    const rvMin = Math.min(...rvs);
    const rvMax = Math.max(...rvs);
    const pad = Math.max(0.05, (rvMax - rvMin) * 0.18);
    const yMin = rvMin - pad;
    const yMax = rvMax + pad;

    const mapX = (ph: number) => padL + ph * plotW;
    const mapY = (v: number) => padT + ((yMax - v) / Math.max(1e-6, yMax - yMin)) * plotH;

    // Systemic velocity dashed line
    const gY = mapY(gamma);
    ctx.strokeStyle = '#94A3B8';
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, gY);
    ctx.lineTo(padL + plotW, gY);
    ctx.stroke();
    ctx.setLineDash([]);

    // RV curve
    ctx.strokeStyle = '#1D4ED8';
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    samples.forEach((s, idx) => {
      const x = mapX(s.phase);
      const y = mapY(s.rv);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    drawPublicationAxes(ctx, padL, padT, plotW, plotH, {
      xTicks: ['0.00', '0.25', '0.50', '0.75', '1.00'],
      yMin,
      yMax,
      yDigits: k1KmS >= 1 ? 1 : 3,
      xLabel: 'Orbital Phase from Periastron',
      yLabel: 'Radial Velocity (km/s)',
    });

    const legendText = `P = ${ctxInfo.periodDays.toFixed(3)} d  |  e = ${e.toFixed(3)}  |  K1 = ${k1KmS >= 0.5 ? `${k1KmS.toFixed(2)} km/s` : `${(k1KmS * 1000).toFixed(1)} m/s`}`;
    ctx.font = '11px monospace';
    const lw = Math.min(plotW - 16, ctx.measureText(legendText).width + 16);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
    ctx.fillRect(padL + plotW - lw - 8, padT + 8, lw, 20);
    ctx.strokeStyle = '#CBD5E1';
    ctx.strokeRect(padL + plotW - lw - 8, padT + 8, lw, 20);
    ctx.fillStyle = '#1E293B';
    ctx.fillText(legendText, padL + plotW - lw, padT + 22);
    return canvas;
  }

  // Clean scientific note when neither photometry nor NSS orbit exists
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(padL, padT, plotW, plotH);
  ctx.fillStyle = '#475569';
  ctx.font = '12px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText('No Gaia epoch photometry or NSS two-body RV solution available for this source.', padL + 16, padT + plotH / 2 - 6);
  ctx.font = '11px monospace';
  ctx.fillStyle = '#64748B';
  ctx.fillText('Follow-up reconnaissance spectroscopy or time-series photometry recommended.', padL + 16, padT + plotH / 2 + 14);
  return canvas;
}

/**
 * Panel (b): BLS Periodogram power spectrum OR Gaia XP/RVS spectrum with astrophysical line markers
 * on a crisp white publication canvas.
 */
function renderPublicationSpectrumOrPeriodogram(
  detail: CandidateDetail,
  width: number,
  height: number
): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;

  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, width, height);

  const padL = 68;
  const padR = 22;
  const padT = 36;
  const padB = 46;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const spectrum = detail.star.rvsSpectrum.length > 0 ? detail.star.rvsSpectrum : detail.star.xpSpectrum;
  const peaks = detail.dsp.periodogram;

  // Prefer BLS periodogram for transit/dipper targets if available; otherwise show XP/RVS spectrum
  const preferPeriodogram =
    peaks.length >= 6 &&
    (detail.primaryClass === 'transit_planet' ||
      detail.primaryClass === 'dust_dipper' ||
      detail.primaryClass === 'eclipsing_binary' ||
      spectrum.length === 0);

  if (preferPeriodogram && peaks.length >= 4) {
    const sorted = [...peaks].sort((a, b) => a.periodDays - b.periodDays);
    const pMin = sorted[0].periodDays;
    const pMax = sorted[sorted.length - 1].periodDays;
    const maxPow = Math.max(...sorted.map((p) => p.power), 1);

    const mapX = (p: number) => padL + ((p - pMin) / Math.max(1e-6, pMax - pMin)) * plotW;
    const mapY = (pw: number) => padT + ((maxPow * 1.12 - pw) / (maxPow * 1.12)) * plotH;

    ctx.fillStyle = '#0F172A';
    ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
    ctx.fillText('(b) Box Least Squares (BLS) Periodogram', padL, 20);

    // Gridlines
    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 0.8;
    for (let i = 1; i < 4; i++) {
      const gy = padT + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();
    }

    // Power curve
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    sorted.forEach((pt, idx) => {
      const x = mapX(pt.periodDays);
      const y = mapY(pt.power);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Mark peak period
    if (detail.dsp.blsPeriodDays && detail.dsp.blsPeriodDays >= pMin && detail.dsp.blsPeriodDays <= pMax) {
      const bx = mapX(detail.dsp.blsPeriodDays);
      ctx.strokeStyle = '#B91C1C';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(bx, padT);
      ctx.lineTo(bx, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#B91C1C';
      ctx.font = '600 10.5px monospace';
      const lbl = `P = ${detail.dsp.blsPeriodDays.toFixed(4)} d`;
      const lx = bx + 6 + ctx.measureText(lbl).width < padL + plotW ? bx + 6 : bx - ctx.measureText(lbl).width - 6;
      ctx.fillText(lbl, lx, padT + 16);
    }

    const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => (pMin + t * (pMax - pMin)).toFixed(1));
    drawPublicationAxes(ctx, padL, padT, plotW, plotH, {
      xTicks,
      yMin: 0,
      yMax: maxPow * 1.12,
      yDigits: 1,
      xLabel: 'Trial Period (days)',
      yLabel: 'BLS Power (SNR)',
    });

    return canvas;
  }

  if (spectrum.length >= 6) {
    const isRvs = detail.star.rvsSpectrum.length > 0;
    const sorted = [...spectrum].sort((a, b) => a.wavelengthNm - b.wavelengthNm);
    const wMin = sorted[0].wavelengthNm;
    const wMax = sorted[sorted.length - 1].wavelengthNm;
    const fluxes = sorted.map((s) => s.flux);
    const fMin = Math.min(...fluxes);
    const fMax = Math.max(...fluxes);
    const pad = Math.max(0.05, (fMax - fMin) * 0.14);
    const yMin = fMin - pad;
    const yMax = fMax + pad;

    const mapX = (w: number) => padL + ((w - wMin) / Math.max(1e-6, wMax - wMin)) * plotW;
    const mapY = (f: number) => padT + ((yMax - f) / Math.max(1e-6, yMax - yMin)) * plotH;

    ctx.fillStyle = '#0F172A';
    ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
    ctx.fillText(
      isRvs
        ? `(b) Gaia RVS Spectrum (${wMin.toFixed(0)}-${wMax.toFixed(0)} nm)`
        : `(b) Gaia BP/RP (XP) Low-Resolution Spectrum`,
      padL,
      20
    );

    // Astrophysical reference lines
    const refLines = [
      { wl: 486.1, label: 'H-beta' },
      { wl: 517.5, label: 'Mg b' },
      { wl: 589.3, label: 'Na D' },
      { wl: 656.3, label: 'H-alpha' },
      { wl: 849.8, label: 'Ca II' },
      { wl: 854.2, label: 'Ca II' },
      { wl: 866.2, label: 'Ca II' },
    ];
    for (const rl of refLines) {
      if (rl.wl >= wMin && rl.wl <= wMax) {
        const lx = mapX(rl.wl);
        ctx.strokeStyle = 'rgba(185, 28, 28, 0.35)';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(lx, padT);
        ctx.lineTo(lx, padT + plotH);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#991B1B';
        ctx.font = '9.5px monospace';
        ctx.fillText(rl.label, lx + 3, padT + 13);
      }
    }

    // Spectrum curve
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    sorted.forEach((pt, idx) => {
      const x = mapX(pt.wavelengthNm);
      const y = mapY(pt.flux);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => (wMin + t * (wMax - wMin)).toFixed(0));
    drawPublicationAxes(ctx, padL, padT, plotW, plotH, {
      xTicks,
      yMin,
      yMax,
      yDigits: yMax - yMin > 10 ? 0 : 2,
      xLabel: 'Wavelength (nm)',
      yLabel: isRvs ? 'Normalized Flux' : 'Flux (W m^-2 nm^-1)',
    });

    return canvas;
  }

  // Fallback: Co-Moving / Astrometric Sky & Multiplicity Diagram
  ctx.fillStyle = '#0F172A';
  ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText('(b) Astrometric & Spectral Diagnostic Summary', padL, 20);
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(padL, padT, plotW, plotH);

  const lines = [
    `Gaia RUWE: ${fmtNum(detail.star.ruwe, 3)}  (> 1.4 indicates astrometric excess noise)`,
    `Parallax: ${fmtWithErr(detail.star.parallaxMas, detail.star.parallaxErrorMas, 3, 'mas')}`,
    `Proper Motion: pmRA = ${fmtNum(detail.star.pmRaMasYr, 2)}, pmDec = ${fmtNum(detail.star.pmDecMasYr, 2)} mas/yr`,
    `Spectral Max Dev: ${detail.dsp.spectralAnalysis.maxDeviationSigma.toFixed(2)} sigma  |  IR Excess: ${detail.dsp.spectralAnalysis.infraredExcessIndex.toFixed(3)}`,
    `Resolved Companions: ${detail.dsp.multipleSystem?.resolvedCompanions.length ?? 0}  |  Multiplicity: ${detail.multiplicityLabel} (${detail.multiplicityOrder})`,
  ];
  ctx.fillStyle = '#1E293B';
  ctx.font = '12px monospace';
  lines.forEach((ln, idx) => {
    ctx.fillText(ln, padL + 16, padT + 34 + idx * 24);
  });

  return canvas;
}

function drawPublicationAxes(
  ctx: CanvasRenderingContext2D,
  padL: number,
  padT: number,
  plotW: number,
  plotH: number,
  opts: {
    xTicks: string[];
    yMin: number;
    yMax: number;
    yDigits: number;
    xLabel: string;
    yLabel: string;
  }
) {
  // 4-sided solid black frame
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(padL, padT, plotW, plotH);

  // Y-axis ticks & labels
  ctx.fillStyle = '#334155';
  ctx.font = '10.5px monospace';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (i / 4) * plotH;
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + 5, gy);
    ctx.moveTo(padL + plotW - 5, gy);
    ctx.lineTo(padL + plotW, gy);
    ctx.stroke();

    const val = opts.yMax - (i / 4) * (opts.yMax - opts.yMin);
    ctx.fillText(val.toFixed(opts.yDigits), padL - 7, gy + 3.5);
  }

  // X-axis ticks & labels
  ctx.textAlign = 'center';
  opts.xTicks.forEach((lbl, idx) => {
    const gx = padL + (idx / Math.max(1, opts.xTicks.length - 1)) * plotW;
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(gx, padT);
    ctx.lineTo(gx, padT + 5);
    ctx.moveTo(gx, padT + plotH - 5);
    ctx.lineTo(gx, padT + plotH);
    ctx.stroke();
    ctx.fillText(lbl, gx, padT + plotH + 16);
  });

  // Axis Titles
  ctx.fillStyle = '#0F172A';
  ctx.font = '600 11.5px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(opts.xLabel, padL + plotW / 2, padT + plotH + 35);

  ctx.save();
  ctx.translate(16, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(opts.yLabel, 0, 0);
  ctx.restore();

  ctx.textAlign = 'left';
}

// ============================================================================
// 1. Publication-Grade Observatory Target Dossier (A4 PDF)
// ============================================================================

export async function exportCandidatePdf(
  detail: CandidateDetail,
  capture3dPng: () => string | null
): Promise<void> {
  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  const pageW = 210;
  const pageH = 297;
  const margin = 14;
  const contentW = pageW - margin * 2;
  const ctxInfo = getTargetContext(detail);
  const generatedIso = new Date().toISOString().slice(0, 19).replace('T', ' ') + ' UTC';

  const ensureSpace = (neededMm: number, currentY: number): number => {
    if (currentY + neededMm > pageH - 18) {
      doc.addPage();
      // Running header on continuation pages
      doc.setDrawColor(148, 163, 184);
      doc.setLineWidth(0.3);
      doc.line(margin, 13, pageW - margin, 13);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(8);
      doc.setTextColor(51, 65, 85);
      doc.text(`GAIA ${ctxInfo.releaseLabel} ${detail.sourceId} - OBSERVATORY FOLLOW-UP DOSSIER`, margin, 11);
      doc.setFont('courier', 'normal');
      doc.text(`ICRS ${ctxInfo.raColon} ${ctxInfo.decColon}`, pageW - margin, 11, { align: 'right' });
      return 19;
    }
    return currentY;
  };

  // --- Clean Journal / Technical Memo Masthead (White Paper) ---
  doc.setDrawColor(15, 23, 42);
  doc.setLineWidth(0.8);
  doc.line(margin, 12, pageW - margin, 12);

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8);
  doc.setTextColor(71, 85, 105);
  doc.text('OBSERVATORY TARGET BRIEF & FOLLOW-UP FEASIBILITY DOSSIER', margin, 17);
  doc.setFont('courier', 'normal');
  doc.text(`GENERATED ${generatedIso}`, pageW - margin, 17, { align: 'right' });

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(17);
  doc.setTextColor(15, 23, 42);
  doc.text(`Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}`, margin, 25);

  const catsText = pdfSafe(
    detail.detectedCategories.length > 0
      ? detail.detectedCategories.map(formatClassLabel).join(' / ')
      : formatClassLabel(detail.primaryClass)
  );
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  doc.setTextColor(51, 65, 85);
  doc.text(
    pdfSafe(
      `Classification: ${catsText}  |  ${detail.multiplicityLabel} (${detail.multiplicityOrder}-component)  |  ${formatNoveltyLabel(detail.noveltyStatus)}`
    ),
    margin,
    30.5
  );

  // Key identification strip (unboxed, clean horizontal hairline)
  doc.setDrawColor(203, 213, 225);
  doc.setLineWidth(0.35);
  doc.line(margin, 33.5, pageW - margin, 33.5);
  doc.setFont('courier', 'normal');
  doc.setFontSize(8.2);
  doc.setTextColor(15, 23, 42);
  doc.text(
    pdfSafe(
      `ICRS (J2016.0): ${ctxInfo.raColon}  ${ctxInfo.decColon}  (${detail.star.ra.toFixed(6)} deg, ${detail.star.dec.toFixed(6)} deg)   |   Gal (l, b): ${ctxInfo.gal.lDeg.toFixed(2)} deg, ${ctxInfo.gal.bDeg.toFixed(2)} deg`
    ),
    margin,
    38.2
  );
  doc.text(
    pdfSafe(
      `G = ${fmtNum(detail.star.photGMeanMag, 2)} mag  |  Spectral Est.: ${ctxInfo.specType}  |  d = ${fmtWithErr(ctxInfo.dist.distancePc, ctxInfo.dist.distanceErrorPc, 1, 'pc')}  |  Window: ${ctxInfo.feasibility.hemisphere}, ${ctxInfo.feasibility.bestObservingMonths}`
    ),
    margin,
    42.8
  );
  doc.setDrawColor(15, 23, 42);
  doc.setLineWidth(0.4);
  doc.line(margin, 45.2, pageW - margin, 45.2);

  let y = 50;

  // Helper: clean journal section header
  const drawSectionHeading = (num: string, title: string, curY: number): number => {
    const ny = ensureSpace(16, curY);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text(`${num}. ${title.toUpperCase()}`, margin, ny);
    doc.setDrawColor(148, 163, 184);
    doc.setLineWidth(0.35);
    doc.line(margin, ny + 1.6, pageW - margin, ny + 1.6);
    return ny + 6;
  };

  // Helper: 2-column scientific parameter table with alternating subtle row shading
  const drawParamTable = (rows: Array<[string, string]>, curY: number): number => {
    let ry = curY;
    doc.setFontSize(8);
    for (let i = 0; i < rows.length; i += 2) {
      ry = ensureSpace(6, ry);
      const rowIdx = Math.floor(i / 2);
      if (rowIdx % 2 === 0) {
        doc.setFillColor(248, 250, 252);
        doc.rect(margin, ry - 3.6, contentW, 5.0, 'F');
      }
      const left = rows[i];
      const right = rows[i + 1];

      doc.setFont('helvetica', 'bold');
      doc.setTextColor(71, 85, 105);
      doc.text(pdfSafe(left[0]), margin + 1.5, ry);
      doc.setFont('courier', 'normal');
      doc.setTextColor(15, 23, 42);
      doc.text(pdfSafe(left[1]).slice(0, 34), margin + 35, ry);

      if (right) {
        doc.setFont('helvetica', 'bold');
        doc.setTextColor(71, 85, 105);
        doc.text(pdfSafe(right[0]), margin + 93, ry);
        doc.setFont('courier', 'normal');
        doc.setTextColor(15, 23, 42);
        doc.text(pdfSafe(right[1]).slice(0, 34), margin + 127, ry);
      }
      ry += 5.0;
    }
    return ry + 3;
  };

  // --- Section 1: Astrometry, Photometry & Stellar Parameters ---
  y = drawSectionHeading('1', 'Astrometry, Photometry & Stellar Parameters', y);
  const plxSnr =
    detail.star.parallaxMas && detail.star.parallaxErrorMas && detail.star.parallaxErrorMas > 0
      ? (detail.star.parallaxMas / detail.star.parallaxErrorMas).toFixed(1)
      : 'N/A';

  y = drawParamTable(
    [
      ['ICRS RA (deg / HMS)', `${detail.star.ra.toFixed(6)} / ${ctxInfo.raColon}`],
      ['ICRS Dec (deg / DMS)', `${detail.star.dec.toFixed(6)} / ${ctxInfo.decColon}`],
      ['Parallax (mas)', `${fmtWithErr(detail.star.parallaxMas, detail.star.parallaxErrorMas, 3)} (SNR ${plxSnr})`],
      ['Distance (pc / ly)', `${fmtWithErr(ctxInfo.dist.distancePc, ctxInfo.dist.distanceErrorPc, 1, 'pc')} (${fmtNum(ctxInfo.dist.distanceLy, 0, ' ly')})`],
      ['pmRA* (mas/yr)', fmtWithErr(detail.star.pmRaMasYr, detail.star.pmRaErrorMasYr, 3)],
      ['pmDec (mas/yr)', fmtWithErr(detail.star.pmDecMasYr, detail.star.pmDecErrorMasYr, 3)],
      ['v_tan / Total PM', `${fmtNum(ctxInfo.kin.vTanKmS, 1, ' km/s')} / ${fmtNum(ctxInfo.kin.totalPmMasYr, 2, ' mas/yr')}`],
      ['Systemic RV (km/s)', fmtWithErr(detail.star.radialVelocityKmS, detail.star.radialVelocityErrorKmS, 2)],
      ['G / M_G (mag)', `${fmtNum(detail.star.photGMeanMag, 3)} / ${fmtNum(ctxInfo.absMagG, 2)}`],
      ['BP - RP / RUWE', `${fmtNum(detail.star.bpRp, 3, ' mag')} / ${fmtNum(detail.star.ruwe, 3)}`],
      ['Teff / Spectral Est.', `${fmtNum(detail.star.teffK, 0, ' K')} / ${ctxInfo.specType}`],
      ['log g / [Fe/H]', `${fmtNum(detail.star.logg, 2, ' cgs')} / ${fmtNum(detail.star.feh, 2, ' dex')}`],
      ['Host Radius / Mass', `${fmtNum(detail.star.radiusSolar, 2, ' R_sun')} / ${fmtNum(detail.star.massSolar, 2, ' M_sun')}`],
      ['Host Lum. / RV Amp', `${fmtNum(detail.star.luminositySolar, 2, ' L_sun')} / ${fmtNum(detail.star.rvAmplitudeRobustKmS, 2, ' km/s')}`],
    ],
    y
  );

  // --- Section 2: Multi-Panel Diagnostic Figures ---
  y = drawSectionHeading('2', 'Diagnostic Telemetry & Orbital Geometry', y);
  y = ensureSpace(62, y);

  const figA = renderPublicationLightCurveOrRv(detail, 760, 440).toDataURL('image/png');
  const figB = renderPublicationSpectrumOrPeriodogram(detail, 760, 440).toDataURL('image/png');
  const halfW = (contentW - 4) / 2;
  const figH = 52;

  doc.setDrawColor(203, 213, 225);
  doc.setLineWidth(0.25);
  doc.addImage(figA, 'PNG', margin, y, halfW, figH);
  doc.rect(margin, y, halfW, figH);
  doc.addImage(figB, 'PNG', margin + halfW + 4, y, halfW, figH);
  doc.rect(margin + halfW + 4, y, halfW, figH);
  y += figH + 3.5;

  // Pipeline physical summary caption
  doc.setFont('helvetica', 'italic');
  doc.setFontSize(8);
  doc.setTextColor(51, 65, 85);
  const figCaption = doc.splitTextToSize(
    pdfSafe(`Figure 1. Diagnostic telemetry for Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}. ${detail.summaryHypothesis}`),
    contentW
  );
  doc.text(figCaption, margin, y);
  y += figCaption.length * 3.7 + 3;

  // --- Section 3: Orbital / Transit Ephemeris & Physical Parameters ---
  y = drawSectionHeading('3', 'Orbital / Transit Ephemeris & Companion Parameters', y);
  const estR = detail.dsp.physicalEstimates.planetRadiusEarth;
  const radiusStr =
    estR !== null && Number.isFinite(estR)
      ? `${estR.toFixed(2)} R_earth (${(estR * EARTH_TO_JUPITER_RADIUS).toFixed(2)} R_Jup)`
      : 'N/A';

  y = drawParamTable(
    [
      ['Orbital Period P', detail.star.nssOrbit?.periodError ? fmtWithErr(ctxInfo.periodDays, detail.star.nssOrbit.periodError, 5, 'd') : fmtNum(ctxInfo.periodDays, 5, ' d')],
      ['Semi-Major Axis a', fmtNum(detail.dsp.physicalEstimates.semiMajorAxisAu, 4, ' AU')],
      [ctxInfo.epochInfo.kind, ctxInfo.t0Bjd ? `BJD ${ctxInfo.t0Bjd.toFixed(5)}` : 'N/A'],
      ['Epoch (UTC)', ctxInfo.t0Bjd ? bjdToUtcString(ctxInfo.t0Bjd) : 'N/A'],
      ['Transit Depth / Dur.', detail.dsp.blsDepthPpm ? `${Math.round(detail.dsp.blsDepthPpm)} ppm / ${fmtNum(detail.dsp.blsDurationHours, 2, ' hr')}` : 'N/A'],
      ['BLS Detection SNR', detail.dsp.blsSnr > 0 ? `${detail.dsp.blsSnr.toFixed(2)}` : 'N/A'],
      ['Eccentricity e', detail.star.nssOrbit ? fmtNum(detail.star.nssOrbit.eccentricity, 4) : '0.000 (assumed)'],
      ['RV Semi-Amp K1', ctxInfo.feasibility.rvSemiAmpMs !== null ? `${ctxInfo.feasibility.rvSemiAmpMs >= 500 ? `${(ctxInfo.feasibility.rvSemiAmpMs / 1000).toFixed(2)} km/s` : `${ctxInfo.feasibility.rvSemiAmpMs.toFixed(1)} m/s`} (${ctxInfo.feasibility.rvSource === 'measured_nss' ? 'NSS' : 'est.'})` : 'N/A'],
      ['Companion Mass M2', formatMassPair(detail.dsp.physicalEstimates.companionMinMassSolar)],
      ['Est. Radius Rp', radiusStr],
      ['Equilibrium Temp Teq', detail.dsp.physicalEstimates.equilibriumTempK ? `${detail.dsp.physicalEstimates.equilibriumTempK} K` : 'N/A'],
      ['NSS Solution / Sig.', detail.star.nssOrbit ? `${detail.star.nssOrbit.nssSolutionType} (${fmtNum(detail.star.nssOrbit.significance, 1)})` : 'None'],
    ],
    y
  );

  // Predicted Upcoming Transit / Periastron Windows (Directly usable by observers!)
  if (ctxInfo.upcoming.length > 0) {
    y = ensureSpace(24, y);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.5);
    doc.setTextColor(15, 23, 42);
    doc.text(
      `Predicted Next ${ctxInfo.upcoming.length} ${ctxInfo.epochInfo.kind.includes('Transit') ? 'Transit Mid-Time' : 'Periastron'} Windows (Linear Ephemeris):`,
      margin,
      y
    );
    y += 4.5;
    doc.setFont('courier', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(30, 41, 59);
    for (const ev of ctxInfo.upcoming) {
      doc.text(
        `  Epoch E = +${String(ev.cycleIndex).padEnd(6)}   BJD_TCB ${ev.bjdTcb.toFixed(5)}   |   ${ev.utcString}`,
        margin,
        y
      );
      y += 4.2;
    }
    y += 2.5;
  }

  // --- Section 4: False-Positive Vetting & Follow-Up Feasibility ---
  y = drawSectionHeading('4', 'False-Positive Vetting & Follow-Up Strategy', y);
  y = drawParamTable(
    [
      ['Binary Vetting', detail.dsp.binaryVetting.verdict.replace(/_/g, ' ')],
      ['Compact Remnant Class', detail.dsp.binaryVetting.compactObjectClass.replace(/_/g, ' ')],
      ['V-Shape / Odd-Even', `${detail.dsp.binaryVetting.vShapeRatio.toFixed(3)} / ${detail.dsp.binaryVetting.oddEvenDepthSigma.toFixed(2)} sigma`],
      ['Secondary Eclipse SNR', detail.dsp.binaryVetting.secondaryEclipseSnr.toFixed(2)],
      ['Proj. Ang. Sep. rho', ctxInfo.feasibility.projectedSepMas !== null ? `${ctxInfo.feasibility.projectedSepMas.toFixed(2)} mas` : 'N/A'],
      ['Astrometric Reflex', ctxInfo.feasibility.astrometricReflexMas !== null ? `${ctxInfo.feasibility.astrometricReflexMas.toFixed(3)} mas` : 'N/A'],
      ['Hemisphere / Season', `${ctxInfo.feasibility.hemisphere} | ${ctxInfo.feasibility.bestObservingMonths}`],
      ['Pipeline Assessment', `${detail.confidencePercent}% (${detail.confidenceTier}) | ML ${detail.mlScore !== null ? `${(detail.mlScore * 100).toFixed(0)}%` : 'N/A'}`],
    ],
    y
  );

  // Concrete Observatory Follow-Up Guidance
  const followUpBullets: Array<[string, string]> = [
    ['Recommended Program', ctxInfo.feasibility.recommendedProgram],
    ['Spectroscopy / RV', ctxInfo.feasibility.spectroscopyFeasibility],
    ['Photometry', ctxInfo.feasibility.photometryFeasibility],
    ['High-Res Imaging', ctxInfo.feasibility.imagingFeasibility],
    ['Candidate Facilities', ctxInfo.feasibility.observatorySuggestions],
  ];
  doc.setFontSize(8.2);
  for (const [label, body] of followUpBullets) {
    const wrapped = doc.splitTextToSize(pdfSafe(`${label}: ${body}`), contentW - 2);
    y = ensureSpace(wrapped.length * 4 + 2, y);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(15, 23, 42);
    doc.text(`${label}:`, margin, y);
    const labelW = doc.getTextWidth(`${label}: `);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(51, 65, 85);
    const bodyLines = doc.splitTextToSize(pdfSafe(body), contentW - labelW - 1);
    doc.text(bodyLines[0] ?? '', margin + labelW, y);
    if (bodyLines.length > 1) {
      const rest = doc.splitTextToSize(bodyLines.slice(1).join(' '), contentW - 4);
      doc.text(rest, margin + 3, y + 3.9);
      y += 3.9 * rest.length;
    }
    y += 4.3;
  }
  y += 2;

  // --- Section 5: Multi-Catalogue Cross-Match & Hierarchical Companions ---
  y = drawSectionHeading('5', 'Catalogue Cross-Match & Co-Moving Architecture', y);
  const hits = detail.nasaMatch.catalogHits ?? [];
  if (hits.length > 0 || detail.nasaMatch.matched) {
    y = ensureSpace(16, y);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8);
    doc.setTextColor(71, 85, 105);
    doc.text('Catalogue', margin, y);
    doc.text('Identifier', margin + 36, y);
    doc.text('Object / Feature Type', margin + 84, y);
    doc.text('Sep (")', margin + 165, y);
    y += 4.2;

    doc.setFont('courier', 'normal');
    doc.setTextColor(15, 23, 42);
    const rowsToPrint =
      hits.length > 0
        ? hits
        : [
            {
              catalog: 'NASA pscomppars',
              identifier: detail.nasaMatch.planetName ?? 'Matched',
              objectType: detail.nasaMatch.discoveryMethod ?? 'Confirmed Exoplanet',
              separationArcsec: detail.nasaMatch.separationArcsec ?? 0,
              summary: '',
            },
          ];
    for (const h of rowsToPrint.slice(0, 10)) {
      y = ensureSpace(5, y);
      doc.text(pdfSafe(h.catalog).slice(0, 20), margin, y);
      doc.text(pdfSafe(h.identifier).slice(0, 26), margin + 36, y);
      doc.text(pdfSafe(h.objectType).slice(0, 44), margin + 84, y);
      doc.text(
        h.separationArcsec !== null && h.separationArcsec !== undefined ? h.separationArcsec.toFixed(2) : '-',
        margin + 165,
        y
      );
      y += 4.2;
    }
    y += 2.5;
  } else {
    y = ensureSpace(8, y);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.2);
    doc.setTextColor(51, 65, 85);
    doc.text(
      'No counterparts within search cone in NASA Exoplanet Archive (pscomppars), TESS TOI, Kepler KOI, or SIMBAD.',
      margin,
      y
    );
    y += 5.5;
  }

  // Resolved / NSS Companions Table
  const companions = detail.dsp.multipleSystem?.resolvedCompanions ?? [];
  if (companions.length > 0) {
    y = ensureSpace(18, y);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.2);
    doc.setTextColor(15, 23, 42);
    doc.text(
      pdfSafe(`Bound / Co-Moving Components (${detail.multiplicityLabel}, ${detail.multiplicityOrder} components):`),
      margin,
      y
    );
    y += 4.5;

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(7.6);
    doc.setTextColor(71, 85, 105);
    doc.text('Component / Gaia ID', margin, y);
    doc.text('Type', margin + 52, y);
    doc.text('Sep (")', margin + 84, y);
    doc.text('Proj. AU', margin + 102, y);
    doc.text('G mag', margin + 124, y);
    doc.text('dPM', margin + 142, y);
    doc.text('Mass', margin + 160, y);
    y += 4;

    doc.setFont('courier', 'normal');
    doc.setFontSize(7.5);
    doc.setTextColor(15, 23, 42);
    for (const c of companions.slice(0, 10)) {
      y = ensureSpace(4.6, y);
      doc.text(pdfSafe(c.sourceId || c.label).slice(0, 26), margin, y);
      doc.text(pdfSafe(c.componentType.replace(/_/g, ' ')).slice(0, 16), margin + 52, y);
      doc.text(c.separationArcsec > 0 ? c.separationArcsec.toFixed(2) : '<0.1', margin + 84, y);
      doc.text(c.projectedSepAu > 0 ? String(Math.round(c.projectedSepAu)) : '<1', margin + 102, y);
      doc.text(fmtNum(c.photGMeanMag, 2), margin + 124, y);
      doc.text(fmtNum(c.pmDiffMasYr, 2), margin + 142, y);
      doc.text(c.massSolar ? `${c.massSolar.toFixed(2)} Msun` : 'N/A', margin + 160, y);
      y += 4.2;
    }
    y += 2.5;
  }

  // Optional compact 3D orbital geometry inset (cleanly framed with scale note)
  const img3d = capture3dPng();
  if (img3d) {
    y = ensureSpace(58, y);
    const imgW = 104;
    const imgH = 48;
    doc.addImage(img3d, 'PNG', margin, y, imgW, imgH);
    doc.setDrawColor(148, 163, 184);
    doc.setLineWidth(0.3);
    doc.rect(margin, y, imgW, imgH);

    // Explanatory model notes to the right of the 3D viewport
    const noteX = margin + imgW + 5;
    const noteW = contentW - imgW - 5;
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.5);
    doc.setTextColor(15, 23, 42);
    doc.text('Figure 2. Schematic Orbital Architecture', noteX, y + 4);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7.8);
    doc.setTextColor(51, 65, 85);
    const modelNotes = doc.splitTextToSize(
      pdfSafe(
        `3D Keplerian visualization reconstructed from Gaia ${ctxInfo.releaseLabel} stellar parameters, NSS orbital elements (where available), and co-moving astrometric neighbors. Kopparapu et al. (2013) conservative Habitable Zone bounds are indicated when within orbital scale. Note: visual radii and logarithmic AU spacing are scaled for legibility unless Real Scale mode was active during capture.`
      ),
      noteW
    );
    doc.text(modelNotes, noteX, y + 9.5);
    y += imgH + 5;
  }

  // --- Section 6: Reproducibility, ADQL Query & Archive Links ---
  y = drawSectionHeading('6', 'Data Provenance, Verification Links & Reproducible ADQL', y);
  y = ensureSpace(44, y);

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8);
  doc.setTextColor(15, 23, 42);
  doc.text('Direct Observatory Verification URLs:', margin, y);
  y += 4.2;

  const linkItems: Array<[string, string]> = [
    ['SIMBAD (5" cone)', ctxInfo.urls.simbad],
    ['Aladin Lite DSS2', ctxInfo.urls.aladin],
    ['VizieR Catalogues', ctxInfo.urls.vizier],
    ['ExoFOP-TESS', ctxInfo.urls.exofop],
  ];
  doc.setFont('courier', 'normal');
  doc.setFontSize(7.3);
  for (const [lbl, url] of linkItems) {
    y = ensureSpace(4.2, y);
    doc.setTextColor(71, 85, 105);
    doc.text(`${lbl.padEnd(20)}`, margin, y);
    doc.setTextColor(29, 78, 216);
    doc.textWithLink(url.slice(0, 92), margin + 34, y, { url });
    y += 3.9;
  }
  y += 2;

  // ADQL Box
  const adqlLines = ctxInfo.adql.split('\n');
  const adqlBoxH = adqlLines.length * 3.8 + 6;
  y = ensureSpace(adqlBoxH + 6, y);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8);
  doc.setTextColor(15, 23, 42);
  doc.text('ESA Gaia TAP ADQL Verification Query:', margin, y);
  y += 3.2;

  doc.setFillColor(248, 250, 252);
  doc.setDrawColor(203, 213, 225);
  doc.rect(margin, y, contentW, adqlBoxH, 'FD');
  doc.setFont('courier', 'normal');
  doc.setFontSize(7.2);
  doc.setTextColor(15, 23, 42);
  adqlLines.forEach((ln, idx) => {
    doc.text(ln, margin + 2.5, y + 4.5 + idx * 3.8);
  });
  y += adqlBoxH + 4;

  // Optional Analyst Notes & AI Astrophysical Review
  if (detail.userNotes && detail.userNotes.trim().length > 0) {
    y = drawSectionHeading('7', 'Observer Triage Notes', y);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.2);
    doc.setTextColor(30, 41, 59);
    const notesWrapped = doc.splitTextToSize(pdfSafe(detail.userNotes.trim()), contentW);
    y = ensureSpace(notesWrapped.length * 4 + 4, y);
    doc.text(notesWrapped, margin, y);
    y += notesWrapped.length * 4 + 4;
  }

  if (detail.geminiDossier) {
    const secNum = detail.userNotes?.trim() ? '8' : '7';
    y = drawSectionHeading(
      secNum,
      `Automated Astrophysical Review (${detail.geminiDossier.classificationConfidence} Confidence)`,
      y
    );
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.5);
    doc.setTextColor(15, 23, 42);
    const pHyp = doc.splitTextToSize(pdfSafe(detail.geminiDossier.primaryHypothesis), contentW);
    y = ensureSpace(pHyp.length * 4.2 + 4, y);
    doc.text(pHyp, margin, y);
    y += pHyp.length * 4.2 + 2;

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.1);
    doc.setTextColor(51, 65, 85);
    const interp = doc.splitTextToSize(
      pdfSafe(`Physical Interpretation: ${detail.geminiDossier.physicalInterpretation}`),
      contentW
    );
    y = ensureSpace(interp.length * 3.9 + 2, y);
    doc.text(interp, margin, y);
    y += interp.length * 3.9 + 2;

    const fp = doc.splitTextToSize(
      pdfSafe(`False-Positive Assessment: ${detail.geminiDossier.binaryFalsePositiveAssessment}`),
      contentW
    );
    y = ensureSpace(fp.length * 3.9 + 2, y);
    doc.text(fp, margin, y);
    y += fp.length * 3.9 + 2;
  }

  // Stamp running page numbers & clean footer on every page
  const totalPages = doc.getNumberOfPages();
  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);
    doc.setDrawColor(203, 213, 225);
    doc.setLineWidth(0.3);
    doc.line(margin, pageH - 13, pageW - margin, pageH - 13);
    doc.setFont('courier', 'normal');
    doc.setFontSize(7.2);
    doc.setTextColor(100, 116, 139);
    doc.text(
      `Gaia Sentinel Observatory Brief  |  ESA Gaia ${ctxInfo.releaseLabel} + NASA / TESS / Kepler / SIMBAD  |  ${generatedIso}`,
      margin,
      pageH - 8.5
    );
    doc.text(`Page ${p} / ${totalPages}`, pageW - margin, pageH - 8.5, { align: 'right' });
  }

  doc.save(`gaia-${detail.release}-${detail.sourceId}-dossier.pdf`);
}

// ============================================================================
// 2. Publication-Grade Multi-Panel Figure Sheet (1800x1120 PNG, ApJ / A&A Style)
// ============================================================================

export async function exportPublicationFigurePng(
  detail: CandidateDetail,
  capture3dPng: () => string | null
): Promise<void> {
  const W = 1800;
  const H = 1120;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context unavailable.');

  const ctxInfo = getTargetContext(detail);

  // Clean white journal paper canvas
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, W, H);

  // Top publication rule
  ctx.fillStyle = '#0F172A';
  ctx.fillRect(48, 34, W - 96, 3);

  // Masthead
  ctx.fillStyle = '#475569';
  ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText(
    `GAIA ${ctxInfo.releaseLabel} OBSERVATORY TARGET SUMMARY  |  MULTI-MODAL DIAGNOSTIC FIGURE`,
    48,
    58
  );
  ctx.textAlign = 'right';
  ctx.font = '13px monospace';
  ctx.fillText(`UTC ${new Date().toISOString().slice(0, 16).replace('T', ' ')}`, W - 48, 58);
  ctx.textAlign = 'left';

  ctx.fillStyle = '#0F172A';
  ctx.font = '700 30px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText(`Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}`, 48, 96);

  const cats =
    detail.detectedCategories.length > 0
      ? detail.detectedCategories.map(formatClassLabel).join(' / ')
      : formatClassLabel(detail.primaryClass);

  ctx.fillStyle = '#334155';
  ctx.font = '500 15px monospace';
  ctx.fillText(
    `ICRS ${ctxInfo.raColon}  ${ctxInfo.decColon}  (${detail.star.ra.toFixed(5)}°, ${detail.star.dec.toFixed(5)}°)   |   Gal (${ctxInfo.gal.lDeg.toFixed(2)}°, ${ctxInfo.gal.bDeg.toFixed(2)}°)   |   ${cats}   |   ${detail.multiplicityLabel}`,
    48,
    122
  );

  ctx.fillStyle = '#CBD5E1';
  ctx.fillRect(48, 136, W - 96, 1.5);

  // 2x2 Panel Grid
  const gap = 28;
  const colW = (W - 96 - gap) / 2;
  const topRowY = 156;
  const topRowH = 430;
  const botRowY = topRowY + topRowH + 26;
  const botRowH = 420;

  // Panel (a) Top-Left: Phase-Folded Light Curve or RV Model
  const panelA = renderPublicationLightCurveOrRv(detail, colW, topRowH);
  ctx.drawImage(panelA, 48, topRowY);

  // Panel (b) Top-Right: BLS Periodogram or Gaia XP/RVS Spectrum
  const panelB = renderPublicationSpectrumOrPeriodogram(detail, colW, topRowH);
  ctx.drawImage(panelB, 48 + colW + gap, topRowY);

  // Panel (c) Bottom-Left: 3D Keplerian Orbital Architecture
  const p3x = 48;
  ctx.fillStyle = '#0F172A';
  ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText('(c) Reconstructed 3D Keplerian System Geometry', p3x, botRowY + 14);

  const imgBoxY = botRowY + 26;
  const imgBoxH = botRowH - 46;
  ctx.fillStyle = '#05070A';
  ctx.fillRect(p3x, imgBoxY, colW, imgBoxH);
  const imgUrl = capture3dPng();
  if (imgUrl) {
    const img = await loadImage(imgUrl);
    ctx.drawImage(img, p3x + 1, imgBoxY + 1, colW - 2, imgBoxH - 2);
  }
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(p3x, imgBoxY, colW, imgBoxH);

  ctx.fillStyle = '#475569';
  ctx.font = '11px monospace';
  ctx.fillText(
    `P = ${fmtNum(ctxInfo.periodDays, 4, ' d')}  |  a = ${fmtNum(detail.dsp.physicalEstimates.semiMajorAxisAu, 4, ' AU')}  |  e = ${fmtNum(detail.star.nssOrbit?.eccentricity ?? 0, 3)}  |  ${detail.multiplicityLabel} (${detail.multiplicityOrder} components)`,
    p3x,
    botRowY + botRowH - 4
  );

  // Panel (d) Bottom-Right: Structured Observatory Parameter & Follow-Up Table
  const tx = 48 + colW + gap;
  ctx.fillStyle = '#0F172A';
  ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText('(d) Astrometry, Ephemeris & Follow-Up Parameters', tx, botRowY + 14);

  const tableY = botRowY + 26;
  ctx.fillStyle = '#F8FAFC';
  ctx.fillRect(tx, tableY, colW, imgBoxH);
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(tx, tableY, colW, imgBoxH);

  const hitsSummary =
    (detail.nasaMatch.catalogHits?.length ?? 0) > 0
      ? detail.nasaMatch.catalogHits!.map((h) => `${h.catalog}: ${h.identifier}`).slice(0, 2).join('; ')
      : detail.nasaMatch.matched
        ? `NASA: ${detail.nasaMatch.planetName}`
        : 'Uncataloged (NASA/TESS/Kepler/SIMBAD)';

  const tableRows: Array<[string, string]> = [
    ['ICRS (J2016.0)', `${ctxInfo.raColon}  ${ctxInfo.decColon}`],
    ['Parallax / Distance', `${fmtWithErr(detail.star.parallaxMas, detail.star.parallaxErrorMas, 3, 'mas')}  |  ${fmtNum(ctxInfo.dist.distancePc, 1, ' pc')}`],
    ['Proper Motion', `pmRA* ${fmtNum(detail.star.pmRaMasYr, 2)}, pmDec ${fmtNum(detail.star.pmDecMasYr, 2)} mas/yr`],
    ['G Mag / BP-RP / RUWE', `${fmtNum(detail.star.photGMeanMag, 2)} mag  |  ${fmtNum(detail.star.bpRp, 2)}  |  RUWE ${fmtNum(detail.star.ruwe, 2)}`],
    ['Stellar Params', `${ctxInfo.specType}  |  Teff ${fmtNum(detail.star.teffK, 0, ' K')}  |  M* ${fmtNum(detail.star.massSolar, 2, ' Msun')}  |  R* ${fmtNum(detail.star.radiusSolar, 2, ' Rsun')}`],
    ['Period / Epoch T0', `${fmtNum(ctxInfo.periodDays, 5, ' d')}  |  ${ctxInfo.t0Bjd ? `BJD ${ctxInfo.t0Bjd.toFixed(4)}` : 'T0 N/A'}`],
    ['Companion Mass / Rad', `${formatMassPair(detail.dsp.physicalEstimates.companionMinMassSolar)}  |  Rp ${fmtNum(detail.dsp.physicalEstimates.planetRadiusEarth, 2, ' Re')}`],
    ['RV K1 / Ang. Sep.', `${ctxInfo.feasibility.rvSemiAmpMs !== null ? `${ctxInfo.feasibility.rvSemiAmpMs >= 500 ? `${(ctxInfo.feasibility.rvSemiAmpMs / 1000).toFixed(2)} km/s` : `${ctxInfo.feasibility.rvSemiAmpMs.toFixed(1)} m/s`}` : 'N/A'}  |  rho ${ctxInfo.feasibility.projectedSepMas !== null ? `${ctxInfo.feasibility.projectedSepMas.toFixed(1)} mas` : 'N/A'}`],
    ['Next Event Window', ctxInfo.upcoming[0] ? `${ctxInfo.upcoming[0].utcString} (BJD ${ctxInfo.upcoming[0].bjdTcb.toFixed(3)})` : 'N/A'],
    ['Vetting / Novelty', `${detail.dsp.binaryVetting.verdict.replace(/_/g, ' ')}  |  ${formatNoveltyLabel(detail.noveltyStatus)}`],
    ['Catalogue Cross-Match', hitsSummary],
    ['Observing Window', `${ctxInfo.feasibility.hemisphere}  |  ${ctxInfo.feasibility.bestObservingMonths}`],
  ];

  const rowStep = (imgBoxH - 18) / tableRows.length;
  tableRows.forEach(([k, v], idx) => {
    const ry = tableY + 12 + idx * rowStep;
    if (idx % 2 === 1) {
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(tx + 1, ry - 12, colW - 2, rowStep);
    }
    ctx.fillStyle = '#475569';
    ctx.font = '600 12px "Helvetica Neue", Helvetica, Arial, sans-serif';
    ctx.fillText(k, tx + 14, ry + 5);

    ctx.fillStyle = '#0F172A';
    ctx.font = '12.5px monospace';
    ctx.fillText(v.slice(0, 62), tx + 215, ry + 5);
  });

  // Footer caption bar
  ctx.fillStyle = '#CBD5E1';
  ctx.fillRect(48, H - 64, W - 96, 1.2);
  ctx.fillStyle = '#475569';
  ctx.font = '12px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText(
    `Data provenance: ESA Gaia ${ctxInfo.releaseLabel} Archive (ICRS J2016.0) cross-matched against NASA Exoplanet Archive (pscomppars), TESS TOI, Kepler KOI, and CDS/CfA SIMBAD.`,
    48,
    H - 38
  );
  ctx.textAlign = 'right';
  ctx.font = '600 12px monospace';
  ctx.fillStyle = '#0F172A';
  ctx.fillText(`Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}`, W - 48, H - 38);
  ctx.textAlign = 'left';

  const pngUrl = canvas.toDataURL('image/png');
  triggerDownload(pngUrl, `gaia-${detail.release}-${detail.sourceId}-figure.png`);
}

// ============================================================================
// 3. IVOA VOTable 1.4 XML Export (TOPCAT / Aladin / Astropy)
// ============================================================================

export function exportTargetVotable(detail: CandidateDetail): void {
  const ctxInfo = getTargetContext(detail);
  const s = detail.star;
  const phys = detail.dsp.physicalEstimates;
  const m2Jup =
    phys.companionMinMassSolar !== null && Number.isFinite(phys.companionMinMassSolar)
      ? Number((phys.companionMinMassSolar * SOLAR_TO_JUPITER_MASS).toFixed(3))
      : null;

  const summaryFields: VotableFieldSpec[] = [
    { name: 'source_id', datatype: 'char', arraysize: '*', ucd: 'meta.id;meta.main', description: 'Gaia source_id' },
    { name: 'release', datatype: 'char', arraysize: '*', ucd: 'meta.dataset', description: 'Gaia data release' },
    { name: 'ra', datatype: 'double', unit: 'deg', ucd: 'pos.eq.ra;meta.main', description: 'ICRS Right Ascension (J2016.0)' },
    { name: 'dec', datatype: 'double', unit: 'deg', ucd: 'pos.eq.dec;meta.main', description: 'ICRS Declination (J2016.0)' },
    { name: 'ra_hms', datatype: 'char', arraysize: '*', ucd: 'pos.eq.ra', description: 'Sexagesimal RA (HH:MM:SS.ss)' },
    { name: 'dec_dms', datatype: 'char', arraysize: '*', ucd: 'pos.eq.dec', description: 'Sexagesimal Dec (+DD:MM:SS.s)' },
    { name: 'gal_l', datatype: 'double', unit: 'deg', ucd: 'pos.galactic.lon', description: 'Galactic longitude' },
    { name: 'gal_b', datatype: 'double', unit: 'deg', ucd: 'pos.galactic.lat', description: 'Galactic latitude' },
    { name: 'parallax', datatype: 'double', unit: 'mas', ucd: 'pos.parallax', description: 'Parallax' },
    { name: 'parallax_error', datatype: 'double', unit: 'mas', ucd: 'stat.error;pos.parallax', description: 'Parallax uncertainty' },
    { name: 'distance_pc', datatype: 'double', unit: 'pc', ucd: 'pos.distance', description: 'Distance' },
    { name: 'pmra', datatype: 'double', unit: 'mas/yr', ucd: 'pos.pm;pos.eq.ra', description: 'Proper motion RA*' },
    { name: 'pmra_error', datatype: 'double', unit: 'mas/yr', ucd: 'stat.error;pos.pm;pos.eq.ra' },
    { name: 'pmdec', datatype: 'double', unit: 'mas/yr', ucd: 'pos.pm;pos.eq.dec', description: 'Proper motion Dec' },
    { name: 'pmdec_error', datatype: 'double', unit: 'mas/yr', ucd: 'stat.error;pos.pm;pos.eq.dec' },
    { name: 'phot_g_mean_mag', datatype: 'float', unit: 'mag', ucd: 'phot.mag;em.opt.G' },
    { name: 'bp_rp', datatype: 'float', unit: 'mag', ucd: 'phot.color;em.opt.B;em.opt.R' },
    { name: 'ruwe', datatype: 'float', ucd: 'stat.error' },
    { name: 'teff_k', datatype: 'float', unit: 'K', ucd: 'phys.temperature.effective' },
    { name: 'logg', datatype: 'float', unit: 'dex', ucd: 'phys.gravity' },
    { name: 'feh', datatype: 'float', unit: 'dex', ucd: 'phys.abund.Fe' },
    { name: 'radius_solar', datatype: 'float', unit: 'solRad', ucd: 'phys.size.radius' },
    { name: 'mass_solar', datatype: 'float', unit: 'solMass', ucd: 'phys.mass' },
    { name: 'radial_velocity', datatype: 'float', unit: 'km/s', ucd: 'spect.dopplerVeloc' },
    { name: 'radial_velocity_error', datatype: 'float', unit: 'km/s', ucd: 'stat.error;spect.dopplerVeloc' },
    { name: 'primary_class', datatype: 'char', arraysize: '*', ucd: 'src.class' },
    { name: 'multiplicity_order', datatype: 'int', ucd: 'meta.number' },
    { name: 'novelty_status', datatype: 'char', arraysize: '*', ucd: 'meta.code.status' },
    { name: 'orbital_period_days', datatype: 'double', unit: 'd', ucd: 'time.period' },
    { name: 'epoch_t0_bjd_tcb', datatype: 'double', unit: 'd', ucd: 'time.epoch' },
    { name: 'eccentricity', datatype: 'float', ucd: 'src.orbital.eccentricity' },
    { name: 'semi_major_axis_au', datatype: 'double', unit: 'AU', ucd: 'phys.angSize.smajAxis' },
    { name: 'transit_depth_ppm', datatype: 'float', ucd: 'phot.flux;arith.ratio' },
    { name: 'transit_duration_hr', datatype: 'float', unit: 'h', ucd: 'time.duration' },
    { name: 'bls_snr', datatype: 'float', ucd: 'stat.snr' },
    { name: 'planet_radius_earth', datatype: 'float', unit: 'geoRad', ucd: 'phys.size.radius' },
    { name: 'companion_mass_mjup', datatype: 'double', unit: 'jupiterMass', ucd: 'phys.mass' },
    { name: 'companion_mass_msun', datatype: 'double', unit: 'solMass', ucd: 'phys.mass' },
    { name: 'rv_semi_amp_ms', datatype: 'double', unit: 'm/s', ucd: 'phys.veloc.amplitude' },
    { name: 'projected_sep_mas', datatype: 'double', unit: 'mas', ucd: 'pos.angDistance' },
    { name: 'vetting_verdict', datatype: 'char', arraysize: '*', ucd: 'meta.code.qual' },
    { name: 'simbad_url', datatype: 'char', arraysize: '*', ucd: 'meta.ref.url' },
  ];

  const tables: Array<{
    name: string;
    description: string;
    fields: VotableFieldSpec[];
    rows: Array<Array<string | number | null | undefined>>;
  }> = [
    {
      name: 'target_summary',
      description: `Astrometric, stellar, and orbital summary for Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}`,
      fields: summaryFields,
      rows: [
        [
          detail.sourceId,
          detail.release,
          s.ra,
          s.dec,
          ctxInfo.raColon,
          ctxInfo.decColon,
          ctxInfo.gal.lDeg,
          ctxInfo.gal.bDeg,
          s.parallaxMas,
          s.parallaxErrorMas ?? null,
          ctxInfo.dist.distancePc,
          s.pmRaMasYr ?? null,
          s.pmRaErrorMasYr ?? null,
          s.pmDecMasYr ?? null,
          s.pmDecErrorMasYr ?? null,
          s.photGMeanMag,
          s.bpRp,
          s.ruwe,
          s.teffK,
          s.logg,
          s.feh,
          s.radiusSolar,
          s.massSolar,
          s.radialVelocityKmS,
          s.radialVelocityErrorKmS,
          detail.primaryClass,
          detail.multiplicityOrder,
          detail.noveltyStatus,
          ctxInfo.periodDays,
          ctxInfo.t0Bjd,
          s.nssOrbit?.eccentricity ?? null,
          phys.semiMajorAxisAu,
          detail.dsp.blsDepthPpm,
          detail.dsp.blsDurationHours,
          detail.dsp.blsSnr,
          phys.planetRadiusEarth,
          m2Jup,
          phys.companionMinMassSolar,
          ctxInfo.feasibility.rvSemiAmpMs,
          ctxInfo.feasibility.projectedSepMas,
          detail.dsp.binaryVetting.verdict,
          ctxInfo.urls.simbad,
        ],
      ],
    },
  ];

  // Table 2: Epoch Photometry (if present)
  if (detail.dsp.detrendedPoints.length > 0) {
    tables.push({
      name: 'epoch_photometry',
      description: 'Gaia detrended & phase-folded epoch photometry time series',
      fields: [
        { name: 'bjd_tcb', datatype: 'double', unit: 'd', ucd: 'time.epoch' },
        { name: 'raw_flux_norm', datatype: 'double', ucd: 'phot.flux;arith.ratio' },
        { name: 'detrended_flux', datatype: 'double', ucd: 'phot.flux;arith.ratio' },
        { name: 'orbital_phase', datatype: 'double', ucd: 'time.phase' },
        { name: 'band', datatype: 'char', arraysize: '*', ucd: 'instr.bandpass' },
        { name: 'is_outlier', datatype: 'int', ucd: 'meta.code.qual' },
      ],
      rows: detail.dsp.detrendedPoints.map((p) => [
        normalizeToBjdTcb(p.time) ?? p.time,
        p.rawFluxNorm,
        p.detrendedFlux,
        p.phase,
        p.band,
        p.isOutlier ? 1 : 0,
      ]),
    });
  }

  // Table 3: Resolved / Co-Moving Companions (if any)
  const comps = detail.dsp.multipleSystem?.resolvedCompanions ?? [];
  if (comps.length > 0) {
    tables.push({
      name: 'companions',
      description: 'Bound / co-moving or unresolved NSS stellar companions',
      fields: [
        { name: 'source_id', datatype: 'char', arraysize: '*', ucd: 'meta.id' },
        { name: 'label', datatype: 'char', arraysize: '*', ucd: 'meta.id.assoc' },
        { name: 'component_type', datatype: 'char', arraysize: '*', ucd: 'src.class' },
        { name: 'separation_arcsec', datatype: 'double', unit: 'arcsec', ucd: 'pos.angDistance' },
        { name: 'projected_sep_au', datatype: 'double', unit: 'AU', ucd: 'pos.distance' },
        { name: 'phot_g_mean_mag', datatype: 'float', unit: 'mag', ucd: 'phot.mag;em.opt.G' },
        { name: 'teff_k', datatype: 'float', unit: 'K', ucd: 'phys.temperature.effective' },
        { name: 'mass_solar', datatype: 'float', unit: 'solMass', ucd: 'phys.mass' },
        { name: 'pm_diff_mas_yr', datatype: 'float', unit: 'mas/yr', ucd: 'pos.pm;arith.diff' },
        { name: 'parallax_diff_mas', datatype: 'float', unit: 'mas', ucd: 'pos.parallax;arith.diff' },
      ],
      rows: comps.map((c) => [
        c.sourceId,
        c.label,
        c.componentType,
        c.separationArcsec,
        c.projectedSepAu,
        c.photGMeanMag,
        c.teffK,
        c.massSolar,
        c.pmDiffMasYr,
        c.parallaxDiffMas,
      ]),
    });
  }

  // Table 4: External Catalogue Cross-Matches (if any)
  const catHits = detail.nasaMatch.catalogHits ?? [];
  if (catHits.length > 0) {
    tables.push({
      name: 'catalogue_crossmatch',
      description: 'Cross-matches against NASA Exoplanet Archive, TESS TOI, Kepler KOI, and SIMBAD',
      fields: [
        { name: 'catalog', datatype: 'char', arraysize: '*', ucd: 'meta.dataset' },
        { name: 'identifier', datatype: 'char', arraysize: '*', ucd: 'meta.id.cross' },
        { name: 'object_type', datatype: 'char', arraysize: '*', ucd: 'src.class' },
        { name: 'separation_arcsec', datatype: 'double', unit: 'arcsec', ucd: 'pos.angDistance' },
        { name: 'summary', datatype: 'char', arraysize: '*', ucd: 'meta.note' },
      ],
      rows: catHits.map((h) => [
        h.catalog,
        h.identifier,
        h.objectType,
        h.separationArcsec ?? null,
        h.details ?? h.disposition ?? null,
      ]),
    });
  }

  const xml = buildVotableDocument({
    resourceName: `gaia_${detail.release}_${detail.sourceId}`,
    description: `Gaia Sentinel observatory follow-up VOTable for Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}`,
    tables,
  });

  const blob = new Blob([xml], { type: 'application/x-votable+xml;charset=utf-8' });
  triggerDownload(blob, `gaia-${detail.release}-${detail.sourceId}.vot`);
}

// ============================================================================
// 4. Astropy ECSV 1.0 Data Pack Export (astropy.table.Table.read() compatible)
// ============================================================================

function yamlScalar(val: string | number | boolean | null | undefined): string {
  if (val === null || val === undefined || (typeof val === 'number' && !Number.isFinite(val))) {
    return 'null';
  }
  if (typeof val === 'number' || typeof val === 'boolean') return String(val);
  return JSON.stringify(val);
}

export function exportTargetEcsv(detail: CandidateDetail): void {
  const ctxInfo = getTargetContext(detail);
  const s = detail.star;
  const phys = detail.dsp.physicalEstimates;
  const m2Jup =
    phys.companionMinMassSolar !== null && Number.isFinite(phys.companionMinMassSolar)
      ? Number((phys.companionMinMassSolar * SOLAR_TO_JUPITER_MASS).toFixed(4))
      : null;

  const hasPhot = detail.dsp.detrendedPoints.length > 0;
  const spectrum = s.rvsSpectrum.length > 0 ? s.rvsSpectrum : s.xpSpectrum;
  const hasSpec = !hasPhot && spectrum.length > 0;

  const lines: string[] = [
    '# %ECSV 1.0',
    '# ---',
    '# datatype:',
  ];

  if (hasPhot) {
    lines.push(
      '# - {name: bjd_tcb, unit: d, datatype: float64, description: Barycentric Julian Date (TCB)}',
      '# - {name: raw_flux_norm, datatype: float64, description: Normalized raw Gaia flux}',
      '# - {name: detrended_flux, datatype: float64, description: Detrended relative flux}',
      '# - {name: baseline_flux, datatype: float64, description: Detrending baseline flux}',
      '# - {name: orbital_phase, datatype: float64, description: Folded orbital phase [-0.5, 0.5]}',
      '# - {name: band, datatype: string, description: Gaia photometric band}',
      '# - {name: is_outlier, datatype: int8, description: 1 if sigma-clipped outlier else 0}'
    );
  } else if (hasSpec) {
    lines.push(
      '# - {name: wavelength_nm, unit: nm, datatype: float64, description: Wavelength in nanometers}',
      '# - {name: flux, datatype: float64, description: Spectral flux}',
      '# - {name: flux_error, datatype: float64, description: Flux uncertainty}'
    );
  } else {
    lines.push(
      '# - {name: source_id, datatype: string}',
      '# - {name: ra_deg, unit: deg, datatype: float64}',
      '# - {name: dec_deg, unit: deg, datatype: float64}',
      '# - {name: parallax_mas, unit: mas, datatype: float64}',
      '# - {name: phot_g_mean_mag, unit: mag, datatype: float64}',
      '# - {name: orbital_period_days, unit: d, datatype: float64}',
      '# - {name: companion_mass_mjup, unit: jupiterMass, datatype: float64}'
    );
  }

  lines.push(
    '# delimiter: ","',
    '# meta: !!omap',
    `# - {target_designation: ${yamlScalar(`Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}`)}}`,
    `# - {source_id: ${yamlScalar(detail.sourceId)}}`,
    `# - {release: ${yamlScalar(detail.release)}}`,
    `# - {coord_system: "ICRS J2016.0"}`,
    `# - {ra_deg: ${yamlScalar(s.ra)}}`,
    `# - {dec_deg: ${yamlScalar(s.dec)}}`,
    `# - {ra_hms: ${yamlScalar(ctxInfo.raColon)}}`,
    `# - {dec_dms: ${yamlScalar(ctxInfo.decColon)}}`,
    `# - {gal_l_deg: ${yamlScalar(ctxInfo.gal.lDeg)}}`,
    `# - {gal_b_deg: ${yamlScalar(ctxInfo.gal.bDeg)}}`,
    `# - {parallax_mas: ${yamlScalar(s.parallaxMas)}}`,
    `# - {parallax_error_mas: ${yamlScalar(s.parallaxErrorMas ?? null)}}`,
    `# - {distance_pc: ${yamlScalar(ctxInfo.dist.distancePc)}}`,
    `# - {pmra_mas_yr: ${yamlScalar(s.pmRaMasYr ?? null)}}`,
    `# - {pmdec_mas_yr: ${yamlScalar(s.pmDecMasYr ?? null)}}`,
    `# - {phot_g_mean_mag: ${yamlScalar(s.photGMeanMag)}}`,
    `# - {bp_rp_mag: ${yamlScalar(s.bpRp)}}`,
    `# - {ruwe: ${yamlScalar(s.ruwe)}}`,
    `# - {teff_k: ${yamlScalar(s.teffK)}}`,
    `# - {logg_cgs: ${yamlScalar(s.logg)}}`,
    `# - {feh_dex: ${yamlScalar(s.feh)}}`,
    `# - {host_radius_solar: ${yamlScalar(s.radiusSolar)}}`,
    `# - {host_mass_solar: ${yamlScalar(s.massSolar)}}`,
    `# - {radial_velocity_km_s: ${yamlScalar(s.radialVelocityKmS)}}`,
    `# - {primary_class: ${yamlScalar(detail.primaryClass)}}`,
    `# - {multiplicity_order: ${yamlScalar(detail.multiplicityOrder)}}`,
    `# - {novelty_status: ${yamlScalar(detail.noveltyStatus)}}`,
    `# - {orbital_period_days: ${yamlScalar(ctxInfo.periodDays)}}`,
    `# - {epoch_t0_bjd_tcb: ${yamlScalar(ctxInfo.t0Bjd)}}`,
    `# - {eccentricity: ${yamlScalar(s.nssOrbit?.eccentricity ?? null)}}`,
    `# - {semi_major_axis_au: ${yamlScalar(phys.semiMajorAxisAu)}}`,
    `# - {transit_depth_ppm: ${yamlScalar(detail.dsp.blsDepthPpm)}}`,
    `# - {transit_duration_hr: ${yamlScalar(detail.dsp.blsDurationHours)}}`,
    `# - {bls_snr: ${yamlScalar(detail.dsp.blsSnr)}}`,
    `# - {planet_radius_earth: ${yamlScalar(phys.planetRadiusEarth)}}`,
    `# - {companion_mass_mjup: ${yamlScalar(m2Jup)}}`,
    `# - {companion_mass_msun: ${yamlScalar(phys.companionMinMassSolar)}}`,
    `# - {rv_semi_amp_ms: ${yamlScalar(ctxInfo.feasibility.rvSemiAmpMs)}}`,
    `# - {projected_sep_mas: ${yamlScalar(ctxInfo.feasibility.projectedSepMas)}}`,
    `# - {vetting_verdict: ${yamlScalar(detail.dsp.binaryVetting.verdict)}}`,
    `# - {next_event_utc: ${yamlScalar(ctxInfo.upcoming[0]?.utcString ?? null)}}`,
    `# - {next_event_bjd_tcb: ${yamlScalar(ctxInfo.upcoming[0]?.bjdTcb ?? null)}}`,
    `# - {hemisphere: ${yamlScalar(ctxInfo.feasibility.hemisphere)}}`,
    `# - {best_observing_months: ${yamlScalar(ctxInfo.feasibility.bestObservingMonths)}}`,
    `# - {simbad_url: ${yamlScalar(ctxInfo.urls.simbad)}}`,
    `# - {aladin_url: ${yamlScalar(ctxInfo.urls.aladin)}}`,
    `# - {gaia_tap_adql: ${yamlScalar(ctxInfo.adql.replace(/\n/g, ' '))}}`,
    '# schema: astropy-2.0'
  );

  if (hasPhot) {
    lines.push('bjd_tcb,raw_flux_norm,detrended_flux,baseline_flux,orbital_phase,band,is_outlier');
    for (const p of detail.dsp.detrendedPoints) {
      const bjd = normalizeToBjdTcb(p.time) ?? p.time;
      lines.push(
        `${bjd.toFixed(6)},${p.rawFluxNorm.toFixed(6)},${p.detrendedFlux.toFixed(6)},${p.baselineFlux.toFixed(6)},${p.phase.toFixed(6)},${p.band},${p.isOutlier ? 1 : 0}`
      );
    }
  } else if (hasSpec) {
    lines.push('wavelength_nm,flux,flux_error');
    for (const pt of spectrum) {
      lines.push(`${pt.wavelengthNm.toFixed(4)},${pt.flux.toExponential(6)},${(pt.fluxError ?? 0).toExponential(6)}`);
    }
  } else {
    lines.push('source_id,ra_deg,dec_deg,parallax_mas,phot_g_mean_mag,orbital_period_days,companion_mass_mjup');
    lines.push(
      [
        detail.sourceId,
        s.ra.toFixed(7),
        s.dec.toFixed(7),
        s.parallaxMas ?? '',
        s.photGMeanMag ?? '',
        ctxInfo.periodDays ?? '',
        m2Jup ?? '',
      ].join(',')
    );
  }

  const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/plain;charset=utf-8' });
  triggerDownload(blob, `gaia-${detail.release}-${detail.sourceId}.ecsv`);
}

// ============================================================================
// 5. Animated 3D Orbital Geometry Loop (GIF) — Restrained Scientific Caption
// ============================================================================

export async function exportSystemGif(
  detail: CandidateDetail,
  captureGifFrames: (
    frameCount: number,
    width: number,
    height: number,
    onProgress?: (pct: number) => void
  ) => Promise<ImageData[]>,
  onProgress?: (pct: number) => void
): Promise<void> {
  const width = 520;
  const height = 320;
  const frameCount = 32;
  const ctxInfo = getTargetContext(detail);

  onProgress?.(4);
  const rawFrames = await captureGifFrames(frameCount, width, height, onProgress);
  if (rawFrames.length === 0) {
    throw new Error('3D renderer is not ready to capture GIF frames.');
  }

  const stampCanvas = document.createElement('canvas');
  stampCanvas.width = width;
  stampCanvas.height = height;
  const sCtx = stampCanvas.getContext('2d', { willReadFrequently: true });
  if (!sCtx) throw new Error('Canvas 2D context unavailable.');

  const gif = GIFEncoder();

  for (let i = 0; i < rawFrames.length; i++) {
    sCtx.putImageData(rawFrames[i], 0, 0);

    // Restrained scientific telemetry footer bar
    sCtx.fillStyle = 'rgba(7, 10, 15, 0.90)';
    sCtx.fillRect(0, height - 28, width, 28);
    sCtx.fillStyle = '#334155';
    sCtx.fillRect(0, height - 28, width, 1);

    sCtx.fillStyle = '#F8FAFC';
    sCtx.font = '600 10.5px monospace';
    sCtx.fillText(`Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}`, 10, height - 10);

    sCtx.fillStyle = '#CBD5E1';
    sCtx.font = '10px monospace';
    const orbitInfo = `P=${fmtNum(ctxInfo.periodDays, 3, 'd')}  a=${fmtNum(detail.dsp.physicalEstimates.semiMajorAxisAu, 3, 'AU')}  ${formatClassLabel(detail.primaryClass)}`;
    sCtx.textAlign = 'right';
    sCtx.fillText(orbitInfo.slice(0, 44), width - 10, height - 10);
    sCtx.textAlign = 'left';

    const framePixels = sCtx.getImageData(0, 0, width, height).data;
    const palette = quantize(framePixels, 192);
    const index = applyPalette(framePixels, palette);
    gif.writeFrame(index, width, height, { palette, delay: 90 });

    onProgress?.(70 + Math.round(((i + 1) / rawFrames.length) * 28));
    if (i % 4 === 0) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  gif.finish();
  const bytes = gif.bytes();
  const blob = new Blob([new Uint8Array(bytes)], { type: 'image/gif' });
  onProgress?.(100);
  triggerDownload(blob, `gaia-${detail.release}-${detail.sourceId}-orbit.gif`);
}

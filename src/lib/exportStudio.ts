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

  // Fallback when neither epoch photometry nor NSS RV orbit exists: render Gaia HR / Color-Magnitude Diagram
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, width, padT);
  ctx.fillStyle = '#0F172A';
  ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText('(a) Gaia Color-Magnitude (HR) Evolutionary Placement', padL, 20);

  const xMin = -0.5;
  const xMax = 4.0;
  const yMin = -3.5; // brighter (top)
  const yMax = 16.0; // fainter (bottom)
  const mapX = (c: number) => padL + ((c - xMin) / (xMax - xMin)) * plotW;
  const mapY = (mg: number) => padT + ((mg - yMin) / (yMax - yMin)) * plotH;

  const msTrack: Array<[number, number]> = [
    [-0.3, -2.0], [0.0, 0.7], [0.35, 2.2], [0.65, 3.6], [0.82, 4.65],
    [1.05, 5.75], [1.35, 6.85], [1.85, 8.6], [2.4, 10.6], [3.0, 12.6], [3.6, 14.5],
  ];
  const giantTrack: Array<[number, number]> = [
    [0.95, 3.3], [1.15, 2.1], [1.25, 0.55], [1.45, -0.35], [1.75, -1.2], [2.25, -2.0], [2.85, -2.4],
  ];
  const wdTrack: Array<[number, number]> = [
    [-0.35, 9.8], [0.0, 11.4], [0.45, 13.0], [0.95, 14.7], [1.35, 15.6],
  ];

  // Subtle horizontal grid
  ctx.strokeStyle = '#E2E8F0';
  ctx.lineWidth = 0.8;
  for (let i = 1; i < 4; i++) {
    const gy = padT + (i / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + plotW, gy);
    ctx.stroke();
  }

  const strokeTrack = (pts: Array<[number, number]>, color: string, lw: number, dash: number[] = [], dy = 0) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash);
    ctx.beginPath();
    pts.forEach(([c, mg], idx) => {
      const px = mapX(c);
      const py = mapY(mg + dy);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  };

  strokeTrack(msTrack, '#64748B', 1.6);
  strokeTrack(msTrack, '#0284C7', 1.1, [4, 3], -0.75);
  strokeTrack(giantTrack, '#D97706', 1.5);
  strokeTrack(wdTrack, '#7C3AED', 1.3, [3, 3]);

  ctx.font = '9.5px monospace';
  ctx.fillStyle = '#B45309';
  ctx.fillText('Red Giants', mapX(1.85), mapY(-1.7));
  ctx.fillStyle = '#475569';
  ctx.fillText('Main Sequence', mapX(2.4), mapY(12.2));
  ctx.fillStyle = '#6D28D9';
  ctx.fillText('White Dwarfs', mapX(0.05), mapY(14.5));

  const s = detail.star;
  const hostBpRp =
    s.bpRp ?? (s.teffK && s.teffK > 0 ? Math.max(-0.3, Math.min(3.8, (5600 / s.teffK - 0.62) / 0.36)) : 0.82);
  const hostAbsG =
    ctxInfo.absMagG ??
    (s.luminositySolar && s.luminositySolar > 0 ? 4.68 - 2.5 * Math.log10(s.luminositySolar) : 4.65);

  // Resolved companions on CMD
  const comps = (detail.dsp.multipleSystem?.resolvedCompanions ?? []).filter(
    (c) => c.componentType !== 'compact_remnant' && c.photGMeanMag !== null && (c.bpRp !== null || c.teffK !== null)
  );
  comps.slice(0, 6).forEach((c, idx) => {
    const cBpRp = c.bpRp ?? (c.teffK && c.teffK > 0 ? (5600 / c.teffK - 0.62) / 0.36 : null);
    const cAbsG = computeAbsoluteMagG(c.photGMeanMag, ctxInfo.dist.distancePc);
    if (cBpRp === null || cAbsG === null) return;
    const cx = mapX(Math.max(xMin + 0.05, Math.min(xMax - 0.05, cBpRp)));
    const cy = mapY(Math.max(yMin + 0.3, Math.min(yMax - 0.3, cAbsG)));
    ctx.fillStyle = '#D97706';
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#92400E';
    ctx.font = '600 9.5px monospace';
    ctx.fillText(`Comp ${String.fromCharCode(66 + idx)}`, cx + 6, cy + 3);
  });

  // Host star marker
  const hx = mapX(Math.max(xMin + 0.05, Math.min(xMax - 0.05, hostBpRp)));
  const hy = mapY(Math.max(yMin + 0.3, Math.min(yMax - 0.3, hostAbsG)));
  ctx.fillStyle = '#059669';
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(hx, hy, 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = '#047857';
  ctx.font = '700 10.5px monospace';
  ctx.fillText(`Host A (${ctxInfo.specType})`, hx + (hx > padL + plotW - 120 ? -110 : 8), hy - 6);

  // Inverted Y-axis ticks (brighter magnitude at top)
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(padL, padT, plotW, plotH);
  ctx.fillStyle = '#334155';
  ctx.font = '10.5px monospace';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (i / 4) * plotH;
    const val = yMin + (i / 4) * (yMax - yMin);
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + 5, gy);
    ctx.moveTo(padL + plotW - 5, gy);
    ctx.lineTo(padL + plotW, gy);
    ctx.stroke();
    ctx.fillText(val.toFixed(1), padL - 7, gy + 3.5);
  }
  ctx.textAlign = 'center';
  ['-0.5', '0.6', '1.8', '2.9', '4.0'].forEach((lbl, idx) => {
    const gx = padL + (idx / 4) * plotW;
    ctx.beginPath();
    ctx.moveTo(gx, padT);
    ctx.lineTo(gx, padT + 5);
    ctx.moveTo(gx, padT + plotH - 5);
    ctx.lineTo(gx, padT + plotH);
    ctx.stroke();
    ctx.fillText(lbl, gx, padT + plotH + 16);
  });
  ctx.fillStyle = '#0F172A';
  ctx.font = '600 11.5px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText('Gaia Color BP - RP (mag)', padL + plotW / 2, padT + plotH + 35);
  ctx.save();
  ctx.translate(16, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('Absolute Mag M_G', 0, 0);
  ctx.restore();
  ctx.textAlign = 'left';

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
    let lastRefLabelRight = -1e9;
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
        const lblW = ctx.measureText(rl.label).width;
        if (lx + 3 > lastRefLabelRight + 4 && lx + 3 + lblW < padL + plotW - 4) {
          ctx.fillText(rl.label, lx + 3, padT + 13);
          lastRefLabelRight = lx + 3 + lblW;
        }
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

// Print-safe blackbody star colors with strong contrast on white paper
function starPrintColors(teffK: number | null, bpRp: number | null): {
  core: string;
  edge: string;
  halo: string;
} {
  const t =
    teffK ??
    (bpRp !== null ? 5600 / (0.62 + 0.36 * Math.max(-0.25, bpRp)) : 5778);
  if (t >= 9500) {
    return { core: '#DBEAFE', edge: '#2563EB', halo: 'rgba(37, 99, 235, 0.16)' };
  }
  if (t >= 7200) {
    return { core: '#EFF6FF', edge: '#3B82F6', halo: 'rgba(59, 130, 246, 0.15)' };
  }
  if (t >= 6000) {
    return { core: '#FEF9C3', edge: '#EAB308', halo: 'rgba(234, 179, 8, 0.18)' };
  }
  if (t >= 5200) {
    return { core: '#FDE68A', edge: '#D97706', halo: 'rgba(217, 119, 6, 0.18)' };
  }
  if (t >= 3900) {
    return { core: '#FED7AA', edge: '#EA580C', halo: 'rgba(234, 88, 12, 0.18)' };
  }
  return { core: '#FECACA', edge: '#DC2626', halo: 'rgba(220, 38, 38, 0.18)' };
}

function fmtAuTick(au: number): string {
  if (au >= 100) return `${Math.round(au)} AU`;
  if (au >= 1) return `${Number(au.toFixed(1))} AU`;
  if (au >= 0.05) return `${Number(au.toFixed(2))} AU`;
  return `${Number(au.toFixed(3))} AU`;
}

/**
 * Renders a crisp, publication-grade white-background top-down (polar XY orbital plane)
 * system schematic with high-contrast stars, eccentric Keplerian orbits, Kopparapu HZ annulus,
 * hierarchical companions, AU range rings, and a clean non-overlapping legend panel.
 */
function renderPublicationTopDownSchematic(
  detail: CandidateDetail,
  width = 1120,
  height = 580
): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  const ctxInfo = getTargetContext(detail);

  // Pure white print canvas
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, width, height);

  // Split layout: left 67% polar orbital plane, right 33% clean architectural legend
  const splitX = Math.round(width * 0.67);
  const cx = Math.round(splitX * 0.5);
  const cy = Math.round(height * 0.51);
  const maxPlotR = Math.min(cx - 48, cy - 44);

  // Deterministic orientation seed per source_id
  let seed = 0;
  for (let i = 0; i < detail.sourceId.length; i++) {
    seed = (seed * 31 + detail.sourceId.charCodeAt(i)) % 100000;
  }

  // Stellar & HZ physical parameters (matches SystemPreview3D)
  const m1 = Math.max(0.15, detail.star.massSolar ?? 1.0);
  const estHostRadiusSolar =
    detail.star.radiusSolar && detail.star.radiusSolar > 0
      ? detail.star.radiusSolar
      : Math.pow(m1, 0.8);
  const teffForLum = detail.star.teffK ?? 5778;
  const lum = Math.max(
    0.005,
    detail.star.luminositySolar && detail.star.luminositySolar > 0
      ? detail.star.luminositySolar
      : estHostRadiusSolar * estHostRadiusSolar * Math.pow(teffForLum / 5778, 4)
  );
  const hzInnerAu = Math.max(0.02, 0.95 * Math.sqrt(lum));
  const hzOuterAu = Math.max(hzInnerAu * 1.45, 1.67 * Math.sqrt(lum));

  const isCompact =
    detail.primaryClass === 'compact_binary' ||
    detail.dsp.binaryVetting.compactObjectCandidate ||
    detail.detectedCategories.includes('compact_binary');
  const isBrownDwarf =
    !isCompact &&
    (detail.primaryClass === 'brown_dwarf' ||
      detail.detectedCategories.includes('brown_dwarf'));
  const isPlanet =
    !isBrownDwarf &&
    (detail.primaryClass === 'transit_planet' ||
      detail.primaryClass === 'rv_astrometric_planet' ||
      detail.detectedCategories.includes('transit_planet') ||
      detail.detectedCategories.includes('rv_astrometric_planet') ||
      detail.nasaMatch.matched);
  const isEclipsingBinary =
    !isCompact &&
    !isBrownDwarf &&
    !isPlanet &&
    detail.primaryClass === 'eclipsing_binary';
  const isTransit =
    detail.primaryClass === 'transit_planet' ||
    detail.primaryClass === 'eclipsing_binary' ||
    detail.detectedCategories.includes('transit_planet');
  const isDust =
    detail.primaryClass === 'dust_dipper' ||
    detail.detectedCategories.includes('dust_dipper') ||
    (detail.dsp.detectedBodies ?? []).some((b) => b.bodyType === 'dust_clump') ||
    (!isBrownDwarf && !isCompact && detail.dsp.spectralAnalysis.infraredExcessIndex > 0.45);

  const ecc = Math.min(0.82, Math.max(0, detail.star.nssOrbit?.eccentricity ?? 0));
  const argPeri = ((seed % 180) - 90) * (Math.PI / 180) * 0.45; // keep periapsis nicely oriented
  const physA = detail.dsp.physicalEstimates.semiMajorAxisAu;
  const primaryAu =
    physA && Number.isFinite(physA) && physA > 0
      ? physA
      : isCompact
        ? 1.2
        : isBrownDwarf
          ? 0.35
          : isPlanet || isEclipsingBinary
            ? 0.08
            : null;

  const companions = (detail.dsp.multipleSystem?.resolvedCompanions ?? [])
    .filter((c) => c.componentType !== 'compact_remnant')
    .sort((a, b) => (a.projectedSepAu || 999) - (b.projectedSepAu || 999))
    .slice(0, 7);

  // Collect all AU scales so Log-AU mapping frames the entire architecture clearly
  const auSamples: number[] = [hzInnerAu, hzOuterAu];
  if (primaryAu !== null) {
    auSamples.push(primaryAu * Math.max(0.2, 1 - ecc), primaryAu * (1 + ecc));
  }
  if (isDust) {
    const dustBase = Math.max(0.05, (primaryAu ?? 0.25) * 0.85);
    auSamples.push(dustBase, dustBase * 2.4);
  }
  for (const c of companions) {
    const sep = c.projectedSepAu && c.projectedSepAu > 0 ? c.projectedSepAu : (primaryAu ?? 0.5) * 5;
    auSamples.push(sep);
  }

  const rawMinAu = Math.max(0.005, Math.min(...auSamples));
  const rawMaxAu = Math.max(rawMinAu * 6, Math.max(...auSamples));
  const logMin = Math.log10(rawMinAu) - 0.35;
  const logMax = Math.log10(rawMaxAu) + 0.28;
  const logSpan = Math.max(1.2, logMax - logMin);

  const hostVisualR = Math.min(18, Math.max(12, Math.round(12 + Math.pow(estHostRadiusSolar, 0.28) * 3.2)));
  const rInnerFloor = hostVisualR + 28;
  const rOuterCeil = maxPlotR * 0.90;

  const auToPx = (au: number): number => {
    const clamped = Math.max(0.003, au);
    const t = (Math.log10(clamped) - logMin) / logSpan;
    return rInnerFloor + Math.min(1.04, Math.max(0.02, t)) * (rOuterCeil - rInnerFloor);
  };

  // Helper to draw a top-down Keplerian ellipse focused at (cx, cy)
  const keplerPt = (aPx: number, eVal: number, E: number, omega: number): [number, number] => {
    const bPx = aPx * Math.sqrt(Math.max(0.05, 1 - eVal * eVal));
    const xOrb = aPx * (Math.cos(E) - eVal);
    const yOrb = bPx * Math.sin(E);
    const cw = Math.cos(omega);
    const sw = Math.sin(omega);
    return [cx + xOrb * cw - yOrb * sw, cy + xOrb * sw + yOrb * cw];
  };

  const drawKeplerEllipse = (
    aPx: number,
    eVal: number,
    omega: number,
    strokeStyle: string,
    lineWidth: number,
    dash: number[] = []
  ) => {
    ctx.save();
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.setLineDash(dash);
    ctx.beginPath();
    const steps = 140;
    for (let i = 0; i <= steps; i++) {
      const E = (i / steps) * Math.PI * 2;
      const [px, py] = keplerPt(aPx, eVal, E, omega);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.stroke();
    ctx.restore();
  };

  const drawStarDisk = (
    x: number,
    y: number,
    r: number,
    teff: number | null,
    bpRp: number | null
  ) => {
    const pal = starPrintColors(teff, bpRp);
    // Subtle translucent corona halo
    const halo = ctx.createRadialGradient(x, y, r * 0.6, x, y, r * 1.9);
    halo.addColorStop(0, pal.halo);
    halo.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(x, y, r * 1.9, 0, Math.PI * 2);
    ctx.fill();

    // Rich radial photosphere disk + bold dark outline so it stands out sharply on white paper
    const grad = ctx.createRadialGradient(x - r * 0.25, y - r * 0.25, r * 0.12, x, y, r);
    grad.addColorStop(0, '#FFFFFF');
    grad.addColorStop(0.35, pal.core);
    grad.addColorStop(1, pal.edge);
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1.9;
    ctx.stroke();
  };

  const fitCanvasText = (text: string, maxPx: number): string => {
    if (ctx.measureText(text).width <= maxPx) return text;
    let lo = 0;
    let hi = text.length;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (ctx.measureText(`${text.slice(0, mid)}...`).width <= maxPx) lo = mid;
      else hi = mid - 1;
    }
    return lo > 0 ? `${text.slice(0, lo)}...` : '';
  };

  const placedCallouts: Array<{ x: number; y: number; w: number; h: number }> = [];
  const drawCalloutTag = (
    x: number,
    y: number,
    text: string,
    accentColor = '#0F172A',
    align: CanvasTextAlign = 'left'
  ) => {
    ctx.save();
    ctx.font = '600 11.5px "Helvetica Neue", Helvetica, Arial, sans-serif';
    const maxTagW = Math.min(220, splitX - 24);
    const safeText = fitCanvasText(text, maxTagW - 10);
    const tw = ctx.measureText(safeText).width;
    const padX = 5;
    const boxW = tw + padX * 2;
    const boxH = 17;
    let bx = align === 'right' ? x - boxW : align === 'center' ? x - boxW / 2 : x;
    let by = y - 12;

    // Clamp strictly inside the polar plot viewport (never bleed into legend or borders)
    const minBx = 10;
    const maxBx = splitX - boxW - 10;
    const minBy = 52;
    const maxBy = height - 28 - boxH;
    bx = Math.max(minBx, Math.min(maxBx, bx));
    by = Math.max(minBy, Math.min(maxBy, by));

    // Avoid overlapping any previously placed callout tag
    const overlaps = (ax: number, ay: number) =>
      placedCallouts.some(
        (b) => ax < b.x + b.w + 3 && ax + boxW + 3 > b.x && ay < b.y + b.h + 2 && ay + boxH + 2 > b.y
      );
    if (overlaps(bx, by)) {
      const shifts = [20, -20, 40, -40, 60, -60];
      for (const dy of shifts) {
        const candY = Math.max(minBy, Math.min(maxBy, by + dy));
        if (!overlaps(bx, candY)) {
          by = candY;
          break;
        }
      }
    }
    placedCallouts.push({ x: bx, y: by, w: boxW, h: boxH });

    ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
    ctx.fillRect(bx, by, boxW, boxH);
    ctx.strokeStyle = '#CBD5E1';
    ctx.lineWidth = 0.8;
    ctx.strokeRect(bx, by, boxW, boxH);

    ctx.fillStyle = accentColor;
    ctx.textAlign = 'left';
    ctx.fillText(safeText, bx + padX, by + 12.2);
    ctx.restore();
  };

  // --- 1. Top-Down Polar Coordinate Grid & AU Scale Rings ---
  // Cardinal axes
  ctx.save();
  ctx.strokeStyle = '#E2E8F0';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - maxPlotR - 10, cy);
  ctx.lineTo(cx + maxPlotR + 10, cy);
  ctx.moveTo(cx, cy - maxPlotR - 10);
  ctx.lineTo(cx, cy + maxPlotR + 10);
  ctx.stroke();

  // Outer astrometric bezel ring
  ctx.strokeStyle = '#CBD5E1';
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.arc(cx, cy, maxPlotR, 0, Math.PI * 2);
  ctx.stroke();

  // Concentric AU scale rings at clean round logarithmic steps
  const candidateTicks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000];
  let lastTickR = rInnerFloor - 26;
  for (const auTick of candidateTicks) {
    const r = auToPx(auTick);
    if (r < rInnerFloor - 8 || r > maxPlotR - 10) continue;
    if (r - lastTickR < 26) continue;
    lastTickR = r;

    ctx.strokeStyle = '#E2E8F0';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Crisp AU label along upper-left diagonal (-135 deg)
    const lx = cx - r * 0.707;
    const ly = cy - r * 0.707;
    ctx.fillStyle = 'rgba(255,255,255,0.88)';
    ctx.font = '500 10px monospace';
    const lbl = fmtAuTick(auTick);
    const lw = ctx.measureText(lbl).width;
    ctx.fillRect(lx - lw / 2 - 2, ly - 8, lw + 4, 12);
    ctx.fillStyle = '#64748B';
    ctx.textAlign = 'center';
    ctx.fillText(lbl, lx, ly + 1);
  }
  ctx.restore();

  // --- 2. Conservative Kopparapu Habitable Zone Annulus ---
  const hzInPx = auToPx(hzInnerAu);
  const hzOutPx = Math.max(hzInPx + 12, auToPx(hzOuterAu));
  if (hzOutPx <= maxPlotR + 2 && hzInPx >= hostVisualR + 8) {
    ctx.save();
    ctx.fillStyle = 'rgba(16, 185, 129, 0.13)';
    ctx.beginPath();
    ctx.arc(cx, cy, Math.min(maxPlotR, hzOutPx), 0, Math.PI * 2);
    ctx.arc(cx, cy, hzInPx, 0, Math.PI * 2, true);
    ctx.fill();

    ctx.strokeStyle = '#059669';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.arc(cx, cy, hzInPx, 0, Math.PI * 2);
    ctx.stroke();
    if (hzOutPx <= maxPlotR) {
      ctx.beginPath();
      ctx.arc(cx, cy, hzOutPx, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Subtle HZ label on top right arc
    const hzMidR = (hzInPx + Math.min(maxPlotR, hzOutPx)) * 0.5;
    const hzx = cx + hzMidR * 0.68;
    const hzy = cy - hzMidR * 0.73;
    ctx.fillStyle = '#047857';
    ctx.font = '700 10.5px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('HZ', hzx, hzy);
    ctx.restore();
  }

  // --- 3. Circumstellar Dust / Debris Belt (if dust_dipper / IR excess) ---
  if (isDust) {
    const dustIn = auToPx(Math.max(0.05, (primaryAu ?? 0.25) * 0.85));
    const dustOut = Math.min(maxPlotR - 6, Math.max(dustIn + 22, auToPx(Math.max(0.12, (primaryAu ?? 0.25) * 2.1))));
    ctx.save();
    ctx.fillStyle = 'rgba(217, 119, 6, 0.13)';
    ctx.beginPath();
    ctx.arc(cx, cy, dustOut, 0, Math.PI * 2);
    ctx.arc(cx, cy, dustIn, 0, Math.PI * 2, true);
    ctx.fill();

    ctx.strokeStyle = '#B45309';
    ctx.lineWidth = 1.1;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.arc(cx, cy, dustIn, 0, Math.PI * 2);
    ctx.arc(cx, cy, dustOut, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Deterministic stippled dust particles for print clarity
    let rng = (seed + 7919) % 233280;
    const nextR = () => {
      rng = (rng * 9301 + 49297) % 233280;
      return rng / 233280;
    };
    ctx.fillStyle = 'rgba(146, 64, 14, 0.55)';
    for (let i = 0; i < 160; i++) {
      const ang = nextR() * Math.PI * 2;
      const rr = dustIn + nextR() * (dustOut - dustIn);
      ctx.fillRect(cx + Math.cos(ang) * rr, cy + Math.sin(ang) * rr, 1.8, 1.8);
    }
    ctx.restore();
  }

  // Track legend entries dynamically so legend always matches what's drawn
  const legendItems: Array<{ kind: 'star' | 'planet' | 'bd' | 'bh' | 'ns' | 'comp' | 'hz' | 'dust'; label: string; sub: string; color: string }> = [];
  const hostPal = starPrintColors(detail.star.teffK, detail.star.bpRp);
  legendItems.push({
    kind: 'star',
    label: `Host Star (${ctxInfo.specType})`,
    sub: `M*=${fmtNum(detail.star.massSolar, 2, ' M_sun')}, Teff=${fmtNum(detail.star.teffK, 0, ' K')}`,
    color: hostPal.edge,
  });

  // Track host position (defaults to barycenter unless two-body reflex binary)
  let hostX = cx;
  let hostY = cy;
  let occupiedOuterPx = hostVisualR + 14;

  // --- 4. Primary Companion (Compact Remnant, Brown Dwarf, Exoplanet, or Inner Binary) ---
  if (isCompact) {
    const isBh =
      detail.dsp.binaryVetting.compactObjectClass === 'black_hole_candidate' ||
      (detail.dsp.physicalEstimates.companionMinMassSolar ?? 0) >= 3.0;
    const m2 = Math.max(1.4, detail.dsp.physicalEstimates.companionMinMassSolar ?? (isBh ? 8.0 : 1.6));
    const totalSepPx = Math.min(maxPlotR * 0.78, Math.max(rInnerFloor + 26, auToPx(primaryAu ?? 1.2)));
    const hostFrac = Math.min(0.68, Math.max(0.24, m2 / (m1 + m2)));
    const hostReflexA = totalSepPx * hostFrac;
    const remA = totalSepPx * (1 - hostFrac);

    // Draw both barycentric orbits
    drawKeplerEllipse(hostReflexA, ecc, argPeri + Math.PI, '#475569', 1.6, []);
    drawKeplerEllipse(remA, ecc, argPeri, isBh ? '#B45309' : '#0284C7', 2.0, [6, 4]);

    // Position both bodies cleanly at opposing orbital phases (E = 0.75 rad)
    const E0 = 0.75;
    const [hx, hy] = keplerPt(hostReflexA, ecc, E0, argPeri + Math.PI);
    const [rx, ry] = keplerPt(remA, ecc, E0, argPeri);
    hostX = hx;
    hostY = hy;

    // Connecting radius line through barycenter
    ctx.save();
    ctx.strokeStyle = 'rgba(100, 116, 139, 0.55)';
    ctx.lineWidth = 1.1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hostX, hostY);
    ctx.lineTo(rx, ry);
    ctx.stroke();
    ctx.restore();

    // Draw Compact Remnant with unmistakable high-contrast styling on white
    if (isBh) {
      // Dashed ISCO / lensing ring
      ctx.save();
      ctx.strokeStyle = '#D97706';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.arc(rx, ry, 13.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = '#92400E';
      ctx.lineWidth = 1.1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(rx, ry, 18.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      // Event horizon solid black core
      ctx.fillStyle = '#090D14';
      ctx.beginPath();
      ctx.arc(rx, ry, 10.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    } else {
      ctx.save();
      ctx.strokeStyle = '#0284C7';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(rx, ry, 11.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#1E3A8A';
      ctx.beginPath();
      ctx.arc(rx, ry, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    const remTag = isBh ? `Black Hole (${m2.toFixed(1)} M_sun)` : `Neutron Star (${m2.toFixed(2)} M_sun)`;
    drawCalloutTag(rx + 20, ry - 6, remTag, isBh ? '#92400E' : '#0369A1');
    occupiedOuterPx = Math.max(occupiedOuterPx, Math.max(hostReflexA, remA) * (1 + ecc));

    legendItems.push({
      kind: isBh ? 'bh' : 'ns',
      label: isBh ? 'Dark Compact Remnant (BH)' : 'Neutron Star / Compact',
      sub: `M2 >= ${m2.toFixed(2)} M_sun, a = ${fmtNum(primaryAu, 3, ' AU')}`,
      color: isBh ? '#B45309' : '#0284C7',
    });
  } else if (isBrownDwarf) {
    const aPx = Math.min(maxPlotR * 0.78, auToPx(primaryAu ?? 0.35));
    drawKeplerEllipse(aPx, ecc, argPeri, '#C2410C', 2.0, []);
    const [bx, by] = keplerPt(aPx, ecc, 0.62, argPeri);

    // Subtle radius vector
    ctx.save();
    ctx.strokeStyle = 'rgba(194, 65, 12, 0.45)';
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(bx, by);
    ctx.stroke();
    ctx.restore();

    // Rich burnt-sienna brown dwarf disk + dark outline + equatorial band
    const bdR = 10.5;
    ctx.save();
    const grad = ctx.createRadialGradient(bx - 3, by - 3, 1.5, bx, by, bdR);
    grad.addColorStop(0, '#FDBA74');
    grad.addColorStop(0.45, '#C2410C');
    grad.addColorStop(1, '#7C2D12');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(bx, by, bdR, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.restore();

    const mJup =
      detail.dsp.physicalEstimates.companionMinMassSolar !== null
        ? `${(detail.dsp.physicalEstimates.companionMinMassSolar * SOLAR_TO_JUPITER_MASS).toFixed(1)} M_Jup`
        : '13-80 M_Jup';
    drawCalloutTag(bx + 15, by - 4, `Brown Dwarf (${mJup})`, '#9A3412');
    occupiedOuterPx = Math.max(occupiedOuterPx, aPx * (1 + ecc));

    legendItems.push({
      kind: 'bd',
      label: 'Substellar Brown Dwarf',
      sub: `${mJup}, a = ${fmtNum(primaryAu, 3, ' AU')}`,
      color: '#C2410C',
    });
  } else if (isPlanet) {
    const aPx = Math.min(maxPlotR * 0.76, auToPx(primaryAu ?? 0.08));
    const rpEarth =
      detail.dsp.physicalEstimates.planetRadiusEarth ??
      detail.nasaMatch.planetRadiusEarth ??
      (detail.primaryClass === 'rv_astrometric_planet' ? 10.5 : 5.5);
    const eqTemp =
      detail.dsp.physicalEstimates.equilibriumTempK ??
      detail.nasaMatch.equilibriumTempK ??
      780;

    const pColor = eqTemp > 1050 ? '#D97706' : rpEarth > 5.0 ? '#1D4ED8' : '#059669';
    const pCore = eqTemp > 1050 ? '#FDE68A' : rpEarth > 5.0 ? '#93C5FD' : '#6EE7B7';

    drawKeplerEllipse(aPx, ecc, argPeri, pColor, 2.0, []);
    const [px, py] = keplerPt(aPx, ecc, isTransit ? 0.85 : 0.65, argPeri);

    // Direction of motion chevron along orbit
    const [pxNext, pyNext] = keplerPt(aPx, ecc, (isTransit ? 0.85 : 0.65) + 0.12, argPeri);
    const ang = Math.atan2(pyNext - py, pxNext - px);
    ctx.save();
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(px, py);
    ctx.stroke();

    // Cool giant subtle ring
    if (rpEarth > 5.0 && eqTemp < 520) {
      ctx.strokeStyle = '#64748B';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.ellipse(px, py, 16, 6.5, ang, 0, Math.PI * 2);
      ctx.stroke();
    }

    const pR = Math.min(11, Math.max(8, 7.2 + Math.pow(rpEarth, 0.3) * 1.4));
    const pGrad = ctx.createRadialGradient(px - pR * 0.3, py - pR * 0.3, 1, px, py, pR);
    pGrad.addColorStop(0, pCore);
    pGrad.addColorStop(1, pColor);
    ctx.fillStyle = pGrad;
    ctx.beginPath();
    ctx.arc(px, py, pR, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1.8;
    ctx.stroke();
    ctx.restore();

    const pLabel = detail.nasaMatch.planetName
      ? `${detail.nasaMatch.planetName} (${fmtNum(primaryAu, 3, ' AU')})`
      : detail.dsp.physicalEstimates.planetRadiusEarth !== null
        ? `Planet b (${detail.dsp.physicalEstimates.planetRadiusEarth.toFixed(1)} R_e)`
        : detail.dsp.physicalEstimates.companionMinMassSolar !== null
          ? `Planet b (${(detail.dsp.physicalEstimates.companionMinMassSolar * SOLAR_TO_JUPITER_MASS).toFixed(1)} M_Jup)`
          : `Planet b (${fmtNum(primaryAu, 3, ' AU')})`;
    drawCalloutTag(px + 15, py - 5, pLabel, pColor);
    occupiedOuterPx = Math.max(occupiedOuterPx, aPx * (1 + ecc));

    legendItems.push({
      kind: 'planet',
      label: detail.nasaMatch.planetName ?? 'Exoplanet Candidate (b)',
      sub: `Rp=${fmtNum(detail.dsp.physicalEstimates.planetRadiusEarth, 1, ' R_e')}, a=${fmtNum(primaryAu, 3, ' AU')}`,
      color: pColor,
    });
  } else if (isEclipsingBinary) {
    const aPx = Math.min(maxPlotR * 0.65, Math.max(rInnerFloor + 18, auToPx(primaryAu ?? 0.08)));
    const m2 = Math.max(0.2, detail.dsp.physicalEstimates.companionMinMassSolar ?? m1 * 0.65);
    const hostFrac = Math.min(0.48, Math.max(0.18, m2 / (m1 + m2)));
    const hostA = aPx * hostFrac;
    const secA = aPx * (1 - hostFrac);

    drawKeplerEllipse(hostA, ecc, argPeri + Math.PI, '#64748B', 1.4, [4, 3]);
    drawKeplerEllipse(secA, ecc, argPeri, '#DC2626', 1.8, []);

    const [hx, hy] = keplerPt(hostA, ecc, 0.7, argPeri + Math.PI);
    const [sx, sy] = keplerPt(secA, ecc, 0.7, argPeri);
    hostX = hx;
    hostY = hy;

    drawStarDisk(sx, sy, Math.max(9, hostVisualR * 0.72), (detail.star.teffK ?? 5500) * 0.85, null);
    drawCalloutTag(sx + 15, sy - 4, `Comp B (${m2.toFixed(2)} M_sun)`, '#B91C1C');
    occupiedOuterPx = Math.max(occupiedOuterPx, secA * (1 + ecc));

    legendItems.push({
      kind: 'comp',
      label: 'Eclipsing Stellar Companion (B)',
      sub: `M2 ~ ${m2.toFixed(2)} M_sun, P=${fmtNum(ctxInfo.periodDays, 3, ' d')}`,
      color: '#DC2626',
    });
  }

  // Draw Periastron (q) & Apastron (Q) ticks when primary orbit has noticeable eccentricity
  if (ecc > 0.04 && primaryAu !== null && (isCompact || isBrownDwarf || isPlanet || isEclipsingBinary)) {
    const aRef = Math.min(maxPlotR * 0.78, auToPx(primaryAu));
    const [qx, qy] = keplerPt(aRef, ecc, 0, argPeri);
    const [Qx, Qy] = keplerPt(aRef, ecc, Math.PI, argPeri);
    ctx.save();
    ctx.strokeStyle = 'rgba(217, 119, 6, 0.5)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(qx, qy);
    ctx.lineTo(Qx, Qy);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#B45309';
    ctx.font = '700 10px monospace';
    ctx.fillText('q', qx + 5, qy - 4);
    ctx.fillStyle = '#64748B';
    ctx.fillText('Q', Qx - 12, Qy + 4);
    ctx.restore();
  }

  // --- 5. Hierarchical Multiple-Star Companions (strictly non-crossing & clearly labeled) ---
  let prevCompR = Math.max(occupiedOuterPx + 18, rInnerFloor + 16);
  const compLetters = ['B', 'C', 'D', 'E', 'F', 'G', 'H'];
  companions.forEach((comp, idx) => {
    const sepAu = comp.projectedSepAu && comp.projectedSepAu > 0 ? comp.projectedSepAu : (primaryAu ?? 0.5) * (4 + idx * 3);
    const naturalR = auToPx(sepAu);
    const compOrbitR = Math.min(maxPlotR - 14 - (companions.length - 1 - idx) * 6, Math.max(prevCompR, naturalR));
    prevCompR = compOrbitR + 22;
    const compEcc = comp.componentType === 'unresolved_nss' ? Math.min(0.45, ecc) : 0.08 + (idx % 3) * 0.05;
    const compOmega = argPeri + (idx + 1) * 0.85;
    // Place companions well-spaced around azimuth so callouts never collide
    const compE = 2.15 + idx * 1.35;

    drawKeplerEllipse(
      compOrbitR,
      compEcc,
      compOmega,
      comp.componentType === 'unresolved_nss' ? '#7C3AED' : '#475569',
      1.5,
      comp.componentType === 'resolved_comoving' ? [6, 4] : []
    );

    const [cxPos, cyPos] = keplerPt(compOrbitR, compEcc, compE, compOmega);
    const compMass = Math.max(0.08, comp.massSolar ?? 0.6);
    const compR = Math.min(13, Math.max(8, 7.5 + Math.pow(compMass, 0.35) * 4.2));
    drawStarDisk(cxPos, cyPos, compR, comp.teffK, comp.bpRp);

    const letter = compLetters[idx] ?? `C${idx + 2}`;
    const sepLabel = sepAu >= 1 ? `${Math.round(sepAu)} AU` : `${sepAu.toFixed(2)} AU`;
    const tagAlign: CanvasTextAlign = cxPos < cx ? 'right' : 'left';
    const tagDx = cxPos < cx ? -(compR + 6) : compR + 6;
    drawCalloutTag(cxPos + tagDx, cyPos + 3, `Star ${letter} (${sepLabel})`, '#1E293B', tagAlign);

    if (idx < 3) {
      legendItems.push({
        kind: 'comp',
        label: `Companion ${letter} (${comp.componentType.replace(/_/g, ' ')})`,
        sub: `Sep ~ ${sepLabel}${comp.massSolar ? `, M ~ ${comp.massSolar.toFixed(2)} M_sun` : ''}`,
        color: starPrintColors(comp.teffK, comp.bpRp).edge,
      });
    }
  });

  // --- 6. Draw Host Star & Barycenter Crosshair on top so always crisp ---
  drawStarDisk(hostX, hostY, hostVisualR, detail.star.teffK, detail.star.bpRp);

  // Barycenter crosshair '+' at (cx, cy)
  ctx.save();
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(cx - 5, cy);
  ctx.lineTo(cx + 5, cy);
  ctx.moveTo(cx, cy - 5);
  ctx.lineTo(cx, cy + 5);
  ctx.stroke();
  ctx.restore();

  // Host star label cleanly offset below-left
  drawCalloutTag(
    hostX - hostVisualR - 6,
    hostY + hostVisualR + 10,
    `Host A (${ctxInfo.specType})`,
    '#0F172A',
    'right'
  );

  // --- 7. Observer Line-of-Sight Vector (Bottom of Polar Plot) ---
  const losY1 = cy + maxPlotR - 8;
  const losY2 = height - 18;
  ctx.save();
  ctx.strokeStyle = '#0284C7';
  ctx.fillStyle = '#0284C7';
  ctx.lineWidth = 1.8;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(cx, losY1);
  ctx.lineTo(cx, losY2 - 5);
  ctx.stroke();
  ctx.setLineDash([]);
  // Arrowhead pointing down toward observer
  ctx.beginPath();
  ctx.moveTo(cx, losY2);
  ctx.lineTo(cx - 5, losY2 - 8);
  ctx.lineTo(cx + 5, losY2 - 8);
  ctx.closePath();
  ctx.fill();
  ctx.font = '600 10.5px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(isTransit ? 'To Observer (Edge-On Transit LOS)' : 'To Observer / Earth', cx + 10, losY2 - 2);
  ctx.restore();

  // Top-left polar title stamp
  ctx.fillStyle = '#0F172A';
  ctx.font = '700 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText('Top-Down Orbital Plane (Polar XY)', 18, 26);
  ctx.fillStyle = '#64748B';
  ctx.font = '500 10.5px monospace';
  ctx.fillText('Log-AU radial scale  |  Body radii enlarged for legibility', 18, 42);

  // --- 8. Right-Side Clean Legend & System Architecture Summary ---
  ctx.fillStyle = '#F8FAFC';
  ctx.fillRect(splitX, 0, width - splitX, height);
  ctx.strokeStyle = '#CBD5E1';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, height);
  ctx.stroke();

  if (hzOutPx <= maxPlotR + 2 && hzInPx >= hostVisualR + 8) {
    legendItems.push({
      kind: 'hz',
      label: 'Conservative Habitable Zone',
      sub: `${hzInnerAu.toFixed(2)} - ${hzOuterAu.toFixed(2)} AU (Kopparapu+13)`,
      color: '#059669',
    });
  }
  if (isDust) {
    legendItems.push({
      kind: 'dust',
      label: 'Circumstellar Dust / Debris Belt',
      sub: `IR excess idx ${detail.dsp.spectralAnalysis.infraredExcessIndex.toFixed(2)}`,
      color: '#B45309',
    });
  }

  const compactLayout = height < 440;
  const metrics: Array<[string, string]> = [
    ['Multiplicity', `${detail.multiplicityLabel} (${detail.multiplicityOrder} comp)`],
    ['Period P', fmtNum(ctxInfo.periodDays, 4, ' d')],
    ['Semi-Major a', fmtNum(primaryAu, 4, ' AU')],
    ['Eccentricity e', fmtNum(ecc, 3)],
    ['Barycenter (+)', 'Origin (0, 0)'],
  ];
  const metricRowH = compactLayout ? 18 : 23;
  const metricsBoxH = metrics.length * metricRowH + (compactLayout ? 14 : 20);
  const boxY = height - metricsBoxH - 14;
  const legendTopY = compactLayout ? 24 : 30;
  const lx = splitX + 16;
  const panelInnerW = width - splitX - 32;

  let ly = legendTopY;
  ctx.fillStyle = '#0F172A';
  ctx.font = compactLayout
    ? '700 11.5px "Helvetica Neue", Helvetica, Arial, sans-serif'
    : '700 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText('System Legend', lx, ly);
  ly += 8;
  ctx.strokeStyle = '#CBD5E1';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(lx, ly);
  ctx.lineTo(width - 16, ly);
  ctx.stroke();
  ly += compactLayout ? 16 : 20;

  // Dynamically budget legend row height so items never collide with the bottom metrics box
  const availLegendH = Math.max(40, boxY - ly - 6);
  const maxItems = Math.max(2, Math.floor(availLegendH / (compactLayout ? 24 : 30)));
  const visibleLegend = legendItems.slice(0, maxItems);
  const itemStep = Math.min(compactLayout ? 28 : 34, availLegendH / Math.max(1, visibleLegend.length));
  const labelMaxW = Math.max(80, panelInnerW - 26);

  for (const item of visibleLegend) {
    ctx.save();
    if (item.kind === 'hz' || item.kind === 'dust') {
      ctx.fillStyle = item.kind === 'hz' ? 'rgba(16,185,129,0.22)' : 'rgba(217,119,6,0.22)';
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([3, 2]);
      ctx.fillRect(lx, ly - 9, 15, 11);
      ctx.strokeRect(lx, ly - 9, 15, 11);
    } else if (item.kind === 'bh') {
      ctx.strokeStyle = '#D97706';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(lx + 7.5, ly - 3.5, 6.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#090D14';
      ctx.beginPath();
      ctx.arc(lx + 7.5, ly - 3.5, 4.5, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = item.color;
      ctx.strokeStyle = '#0F172A';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(lx + 7.5, ly - 3.5, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();

    ctx.fillStyle = '#0F172A';
    ctx.font = compactLayout
      ? '600 10.5px "Helvetica Neue", Helvetica, Arial, sans-serif'
      : '600 11.5px "Helvetica Neue", Helvetica, Arial, sans-serif';
    ctx.fillText(fitCanvasText(item.label, labelMaxW), lx + 22, ly - 2);
    ctx.fillStyle = '#475569';
    ctx.font = compactLayout ? '9.5px monospace' : '10.2px monospace';
    ctx.fillText(fitCanvasText(item.sub, labelMaxW), lx + 22, ly + (compactLayout ? 9.5 : 11));
    ly += itemStep;
  }

  // Key Orbital Metrics Box anchored cleanly at bottom of Legend Panel
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(lx, boxY, panelInnerW, metricsBoxH);
  ctx.strokeStyle = '#CBD5E1';
  ctx.lineWidth = 1;
  ctx.strokeRect(lx, boxY, panelInnerW, metricsBoxH);

  let my = boxY + (compactLayout ? 16 : 20);
  const valMaxW = panelInnerW * 0.56;
  for (const [k, v] of metrics) {
    ctx.fillStyle = '#64748B';
    ctx.font = compactLayout
      ? '600 9.5px "Helvetica Neue", Helvetica, Arial, sans-serif'
      : '600 10.5px "Helvetica Neue", Helvetica, Arial, sans-serif';
    ctx.fillText(k, lx + 10, my);
    ctx.fillStyle = '#0F172A';
    ctx.font = compactLayout ? '600 9.8px monospace' : '600 10.8px monospace';
    ctx.textAlign = 'right';
    ctx.fillText(fitCanvasText(v, valMaxW), width - 24, my);
    ctx.textAlign = 'left';
    my += metricRowH;
  }

  // Crisp outer publication border
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.6;
  ctx.strokeRect(0.8, 0.8, width - 1.6, height - 1.6);

  return canvas;
}

// ============================================================================
// 1. Publication-Grade Observatory Target Dossier (A4 PDF)
// ============================================================================

export async function exportCandidatePdf(
  detail: CandidateDetail,
  _capture3dPng?: () => string | null,
  options?: { includeStolas?: boolean }
): Promise<void> {
  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  const pageW = 210;
  const pageH = 297;
  const margin = 14;
  const contentW = pageW - margin * 2; // 182 mm
  const footerRuleY = pageH - 14.5;
  const bottomSafeY = pageH - 19; // 4.5 mm clear buffer above footer rule
  const ctxInfo = getTargetContext(detail);
  const generatedIso = new Date().toISOString().slice(0, 19).replace('T', ' ') + ' UTC';

  type FontSpec = {
    family: 'helvetica' | 'courier';
    style: 'normal' | 'bold' | 'italic';
    size: number;
    color: [number, number, number];
  };

  let activeFont: FontSpec = {
    family: 'helvetica',
    style: 'normal',
    size: 8.5,
    color: [15, 23, 42],
  };

  const applyFont = (spec: FontSpec) => {
    activeFont = spec;
    doc.setFont(spec.family, spec.style);
    doc.setFontSize(spec.size);
    doc.setTextColor(spec.color[0], spec.color[1], spec.color[2]);
  };

  const fitPdfText = (rawText: string, maxWidthMm: number): string => {
    const text = pdfSafe(rawText);
    if (doc.getTextWidth(text) <= maxWidthMm) return text;
    let lo = 0;
    let hi = text.length;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (doc.getTextWidth(`${text.slice(0, mid)}...`) <= maxWidthMm) lo = mid;
      else hi = mid - 1;
    }
    return lo > 0 ? `${text.slice(0, lo)}...` : '';
  };

  const ensureSpace = (neededMm: number, currentY: number, onNewPage?: () => number): number => {
    if (currentY + neededMm > bottomSafeY) {
      const saved = { ...activeFont };
      doc.addPage();
      // Running header on continuation pages
      doc.setDrawColor(148, 163, 184);
      doc.setLineWidth(0.3);
      doc.line(margin, 13.5, pageW - margin, 13.5);
      applyFont({ family: 'helvetica', style: 'bold', size: 7.6, color: [51, 65, 85] });
      const leftHdr = fitPdfText(
        `GAIA ${ctxInfo.releaseLabel} ${detail.sourceId} - OBSERVATORY FOLLOW-UP DOSSIER`,
        contentW - 56
      );
      doc.text(leftHdr, margin, 11);
      applyFont({ family: 'courier', style: 'normal', size: 7.5, color: [51, 65, 85] });
      doc.text(pdfSafe(`ICRS ${ctxInfo.raColon} ${ctxInfo.decColon}`), pageW - margin, 11, {
        align: 'right',
      });
      applyFont(saved);
      let nextY = 19.5;
      if (onNewPage) {
        nextY = onNewPage();
        applyFont(saved);
      }
      return nextY;
    }
    return currentY;
  };

  // Draws wrapped text strictly within maxWidth, paginating line-by-line so text can never hit the footer
  const drawWrappedText = (
    rawText: string,
    x: number,
    startY: number,
    maxWidthMm: number,
    lineH: number,
    spec: FontSpec
  ): number => {
    applyFont(spec);
    const paragraphs = pdfSafe(rawText).split('\n');
    let cy = startY;
    for (let pIdx = 0; pIdx < paragraphs.length; pIdx++) {
      const para = paragraphs[pIdx];
      if (!para.trim()) {
        cy = ensureSpace(lineH * 0.7, cy);
        cy += lineH * 0.7;
        continue;
      }
      const lines = doc.splitTextToSize(para, maxWidthMm) as string[];
      for (const ln of lines) {
        cy = ensureSpace(lineH + 0.5, cy);
        applyFont(spec);
        doc.text(ln, x, cy);
        cy += lineH;
      }
    }
    return cy;
  };

  // --- Clean Journal / Technical Memo Masthead (White Paper, Dynamic Flow) ---
  doc.setDrawColor(15, 23, 42);
  doc.setLineWidth(0.8);
  doc.line(margin, 12, pageW - margin, 12);

  applyFont({ family: 'helvetica', style: 'bold', size: 7.8, color: [71, 85, 105] });
  doc.text('OBSERVATORY TARGET BRIEF & FOLLOW-UP FEASIBILITY DOSSIER', margin, 16.8);
  applyFont({ family: 'courier', style: 'normal', size: 7.5, color: [71, 85, 105] });
  doc.text(`GENERATED ${generatedIso}`, pageW - margin, 16.8, { align: 'right' });

  let y = 24.5;
  applyFont({ family: 'helvetica', style: 'bold', size: 16.5, color: [15, 23, 42] });
  doc.text(fitPdfText(`Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}`, contentW), margin, y);
  y += 5.4;

  const catsText =
    detail.detectedCategories.length > 0
      ? detail.detectedCategories.map(formatClassLabel).join(' / ')
      : formatClassLabel(detail.primaryClass);
  const desigList = detail.nasaMatch.designations ?? detail.designations ?? [];
  const desigSuffix =
    desigList.length > 0 ? `  |  Also: ${desigList.slice(0, 5).join(', ')}` : '';
  y = drawWrappedText(
    `Classification: ${catsText}  |  ${detail.multiplicityLabel} (${detail.multiplicityOrder}-component)  |  ${formatNoveltyLabel(detail.noveltyStatus)}${desigSuffix}`,
    margin,
    y,
    contentW,
    4.0,
    { family: 'helvetica', style: 'normal', size: 8.8, color: [51, 65, 85] }
  );

  // Key identification strip (dynamically wrapped so long coordinates/windows never spill margins)
  y += 0.8;
  doc.setDrawColor(203, 213, 225);
  doc.setLineWidth(0.35);
  doc.line(margin, y, pageW - margin, y);
  y += 4.3;

  y = drawWrappedText(
    `ICRS (J2016.0): ${ctxInfo.raColon}  ${ctxInfo.decColon} (${detail.star.ra.toFixed(6)} deg, ${detail.star.dec.toFixed(6)} deg)  |  Gal (l, b): ${ctxInfo.gal.lDeg.toFixed(2)} deg, ${ctxInfo.gal.bDeg.toFixed(2)} deg`,
    margin,
    y,
    contentW,
    3.9,
    { family: 'courier', style: 'normal', size: 7.6, color: [15, 23, 42] }
  );
  y = drawWrappedText(
    `G = ${fmtNum(detail.star.photGMeanMag, 2)} mag  |  Spectral Est.: ${ctxInfo.specType}  |  d = ${fmtWithErr(ctxInfo.dist.distancePc, ctxInfo.dist.distanceErrorPc, 1, 'pc')}  |  Window: ${ctxInfo.feasibility.hemisphere}, ${ctxInfo.feasibility.bestObservingMonths}`,
    margin,
    y,
    contentW,
    3.9,
    { family: 'courier', style: 'normal', size: 7.6, color: [15, 23, 42] }
  );

  doc.setDrawColor(15, 23, 42);
  doc.setLineWidth(0.4);
  doc.line(margin, y - 0.5, pageW - margin, y - 0.5);
  y += 5.0;

  // Helper: clean journal section header (always reserves room for heading + at least 12mm of content below)
  const drawSectionHeading = (num: string, title: string, curY: number): number => {
    const ny = ensureSpace(18, curY);
    applyFont({ family: 'helvetica', style: 'bold', size: 9.6, color: [15, 23, 42] });
    doc.text(fitPdfText(`${num}. ${title.toUpperCase()}`, contentW), margin, ny);
    doc.setDrawColor(148, 163, 184);
    doc.setLineWidth(0.35);
    doc.line(margin, ny + 1.6, pageW - margin, ny + 1.6);
    return ny + 6.0;
  };

  // Helper: 2-column scientific parameter table with dynamic multi-line wrapping & zero column collisions
  const drawParamTable = (rows: Array<[string, string]>, curY: number): number => {
    let ry = curY;
    const labelSpec: FontSpec = { family: 'helvetica', style: 'bold', size: 7.4, color: [71, 85, 105] };
    const valueSpec: FontSpec = { family: 'courier', style: 'normal', size: 7.4, color: [15, 23, 42] };
    const lineH = 3.5;

    const leftLabelX = margin + 1.5;
    const leftLabelW = 33.0;
    const leftValX = margin + 36.0;
    const leftValW = 53.0; // ends at margin + 89 (3mm clean gutter before right col)

    const rightLabelX = margin + 92.0;
    const rightLabelW = 33.5;
    const rightValX = margin + 127.0;
    const rightValW = contentW - 128.5; // 53.5mm, ends at margin + 180.5 (1.5mm inside right border)

    for (let i = 0; i < rows.length; i += 2) {
      const left = rows[i];
      const right = rows[i + 1];

      applyFont(labelSpec);
      const lLblLines = doc.splitTextToSize(pdfSafe(left[0]), leftLabelW) as string[];
      const rLblLines = right ? (doc.splitTextToSize(pdfSafe(right[0]), rightLabelW) as string[]) : [];

      applyFont(valueSpec);
      const lValLines = doc.splitTextToSize(pdfSafe(left[1]), leftValW) as string[];
      const rValLines = right ? (doc.splitTextToSize(pdfSafe(right[1]), rightValW) as string[]) : [];

      const maxLines = Math.max(1, lLblLines.length, lValLines.length, rLblLines.length, rValLines.length);
      const rowH = maxLines * lineH + 1.8;

      ry = ensureSpace(rowH + 0.5, ry);
      const rowIdx = Math.floor(i / 2);
      if (rowIdx % 2 === 0) {
        doc.setFillColor(248, 250, 252);
        doc.rect(margin, ry - 3.3, contentW, rowH, 'F');
      }

      applyFont(labelSpec);
      lLblLines.forEach((ln, idx) => doc.text(ln, leftLabelX, ry + idx * lineH));
      if (right) {
        rLblLines.forEach((ln, idx) => doc.text(ln, rightLabelX, ry + idx * lineH));
      }

      applyFont(valueSpec);
      lValLines.forEach((ln, idx) => doc.text(ln, leftValX, ry + idx * lineH));
      if (right) {
        rValLines.forEach((ln, idx) => doc.text(ln, rightValX, ry + idx * lineH));
      }

      ry += rowH;
    }
    return ry + 3.0;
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
  const figA = renderPublicationLightCurveOrRv(detail, 760, 440).toDataURL('image/png');
  const figB = renderPublicationSpectrumOrPeriodogram(detail, 760, 440).toDataURL('image/png');
  const halfW = (contentW - 4) / 2;
  const figH = 52;

  const fig1CaptionSpec: FontSpec = { family: 'helvetica', style: 'italic', size: 7.8, color: [51, 65, 85] };
  applyFont(fig1CaptionSpec);
  const figCaptionLines = doc.splitTextToSize(
    pdfSafe(`Figure 1. Diagnostic telemetry for Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}. ${detail.summaryHypothesis}`),
    contentW
  ) as string[];
  const fig1TotalNeeded = figH + 4.0 + figCaptionLines.length * 3.7 + 3.0;
  y = ensureSpace(fig1TotalNeeded, y);

  doc.setDrawColor(203, 213, 225);
  doc.setLineWidth(0.25);
  doc.addImage(figA, 'PNG', margin, y, halfW, figH);
  doc.rect(margin, y, halfW, figH);
  doc.addImage(figB, 'PNG', margin + halfW + 4, y, halfW, figH);
  doc.rect(margin + halfW + 4, y, halfW, figH);
  y += figH + 4.0;

  y = drawWrappedText(
    `Figure 1. Diagnostic telemetry for Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}. ${detail.summaryHypothesis}`,
    margin,
    y,
    contentW,
    3.7,
    fig1CaptionSpec
  );
  y += 2.5;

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

  // Multi-Body Architecture Table (when >= 2 orbiting bodies detected across mechanisms, or TTV perturber flagged)
  const pdfBodies = detail.dsp.detectedBodies ?? [];
  if (pdfBodies.length >= 2 || detail.dsp.ttvAnalysis?.perturberFlagged) {
    y = ensureSpace(14 + Math.min(pdfBodies.length, 6) * 4.4, y);
    y = drawWrappedText(
      `Detected Multi-Body System Architecture (${pdfBodies.length} bodies across all mechanisms):`,
      margin,
      y,
      contentW,
      4.2,
      { family: 'helvetica', style: 'bold', size: 8.2, color: [15, 23, 42] }
    );
    const bodyRowSpec: FontSpec = { family: 'courier', style: 'normal', size: 7.3, color: [30, 41, 59] };
    for (const b of pdfBodies.slice(0, 8)) {
      y = ensureSpace(4.6, y);
      const bLbl = b.designation === 'dust' ? 'Dust' : `Pl.${b.designation}`;
      const bPer = b.periodDays !== null ? `${b.periodDays.toFixed(2)}d` : 'N/A';
      const bAu = b.semiMajorAxisAu !== null ? `${b.semiMajorAxisAu.toFixed(3)}AU` : 'N/A';
      const bSize =
        b.radiusEarth !== null
          ? `Rp=${b.radiusEarth.toFixed(1)}Re`
          : b.massJupiter !== null
            ? `M=${b.massJupiter.toFixed(1)}Mj`
            : b.massSolar !== null
              ? `M=${b.massSolar.toFixed(2)}Ms`
              : 'Est.';
      const bStatus = b.matchedCatalogName ? `Known:${b.matchedCatalogName}` : 'Novel';
      applyFont(bodyRowSpec);
      doc.text(
        fitPdfText(
          `  ${bLbl.padEnd(5)} | ${b.mechanism.replace(/_/g, ' ').slice(0, 20).padEnd(20)} | P=${bPer.padEnd(9)} | a=${bAu.padEnd(9)} | ${bSize.padEnd(11)} | ${b.snrOrSignificance} ${b.significanceUnit} | ${bStatus}`,
          contentW
        ),
        margin,
        y
      );
      y += 4.1;
    }
    if (detail.dsp.ttvAnalysis?.analyzed && detail.dsp.ttvAnalysis.ttvRmsMinutes !== null) {
      y = ensureSpace(5.0, y);
      y = drawWrappedText(
        `TTV O-C Diagnostics: ${detail.dsp.ttvAnalysis.note}`,
        margin,
        y,
        contentW,
        3.8,
        { family: 'helvetica', style: 'italic', size: 7.5, color: [71, 85, 105] }
      );
    }
    y += 2.2;
  }

  // Predicted Upcoming Transit / Periastron Windows (Directly usable by observers!)
  if (ctxInfo.upcoming.length > 0) {
    y = ensureSpace(8 + ctxInfo.upcoming.length * 4.2 + 3, y);
    y = drawWrappedText(
      `Predicted Next ${ctxInfo.upcoming.length} ${ctxInfo.epochInfo.kind.includes('Transit') ? 'Transit Mid-Time' : 'Periastron'} Windows (Linear Ephemeris):`,
      margin,
      y,
      contentW,
      4.2,
      { family: 'helvetica', style: 'bold', size: 8.2, color: [15, 23, 42] }
    );
    const evSpec: FontSpec = { family: 'courier', style: 'normal', size: 7.6, color: [30, 41, 59] };
    for (const ev of ctxInfo.upcoming) {
      y = ensureSpace(4.4, y);
      applyFont(evSpec);
      doc.text(
        fitPdfText(
          `  Epoch E = +${String(ev.cycleIndex).padEnd(6)}   BJD_TCB ${ev.bjdTcb.toFixed(5)}   |   ${ev.utcString}`,
          contentW
        ),
        margin,
        y
      );
      y += 4.1;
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

  // Concrete Observatory Follow-Up Guidance (exact wrapped geometry, zero overlap/spill)
  const followUpBullets: Array<[string, string]> = [
    ['Recommended Program', ctxInfo.feasibility.recommendedProgram],
    ['Spectroscopy / RV', ctxInfo.feasibility.spectroscopyFeasibility],
    ['Photometry', ctxInfo.feasibility.photometryFeasibility],
    ['High-Res Imaging', ctxInfo.feasibility.imagingFeasibility],
    ['Candidate Facilities', ctxInfo.feasibility.observatorySuggestions],
  ];
  const bulletLblSpec: FontSpec = { family: 'helvetica', style: 'bold', size: 8.0, color: [15, 23, 42] };
  const bulletBodySpec: FontSpec = { family: 'helvetica', style: 'normal', size: 8.0, color: [51, 65, 85] };
  for (const [label, body] of followUpBullets) {
    applyFont(bulletLblSpec);
    const labelStr = `${pdfSafe(label)}: `;
    const labelW = Math.min(48, doc.getTextWidth(labelStr));
    applyFont(bulletBodySpec);
    const firstChunkLines = doc.splitTextToSize(pdfSafe(body), Math.max(40, contentW - labelW - 1)) as string[];
    const firstLine = firstChunkLines[0] ?? '';
    const remainingText = firstChunkLines.slice(1).join(' ').trim();
    const restLines = remainingText ? (doc.splitTextToSize(remainingText, contentW - 3.5) as string[]) : [];

    // Ensure at least the first line + second line (if any) stay together on the same page
    y = ensureSpace(restLines.length > 0 ? 8.2 : 4.5, y);
    applyFont(bulletLblSpec);
    doc.text(labelStr, margin, y);
    applyFont(bulletBodySpec);
    doc.text(firstLine, margin + labelW, y);
    y += 3.9;
    for (const rLn of restLines) {
      y = ensureSpace(4.2, y);
      applyFont(bulletBodySpec);
      doc.text(rLn, margin + 3.5, y);
      y += 3.9;
    }
    y += 0.8;
  }
  y += 2.0;

  // --- Section 5: Multi-Catalogue Cross-Match & Hierarchical Companions ---
  y = drawSectionHeading('5', 'Catalogue Cross-Match, Designations & Architecture', y);
  const allDesigs = detail.nasaMatch.designations ?? detail.designations ?? [];
  if (allDesigs.length > 0) {
    y = drawWrappedText(
      `Existing Designations: ${allDesigs.join('  |  ')}`,
      margin,
      y,
      contentW,
      3.8,
      { family: 'courier', style: 'normal', size: 7.5, color: [15, 23, 42] }
    );
    y += 2.0;
  }

  const hits = detail.nasaMatch.catalogHits ?? [];
  if (hits.length > 0 || detail.nasaMatch.matched) {
    const catHdrSpec: FontSpec = { family: 'helvetica', style: 'bold', size: 7.6, color: [71, 85, 105] };
    const catCellSpec: FontSpec = { family: 'courier', style: 'normal', size: 7.3, color: [15, 23, 42] };
    const colCatX = margin;
    const colCatW = 33;
    const colIdX = margin + 35;
    const colIdW = 46;
    const colTypeX = margin + 83;
    const colTypeW = 81;
    const colSepRightX = pageW - margin; // right-aligned inside margin

    const drawCatHeader = (hy: number): number => {
      applyFont(catHdrSpec);
      doc.text('Catalogue', colCatX, hy);
      doc.text('Identifier', colIdX, hy);
      doc.text('Object / Feature Type', colTypeX, hy);
      doc.text('Sep (")', colSepRightX, hy, { align: 'right' });
      doc.setDrawColor(203, 213, 225);
      doc.setLineWidth(0.25);
      doc.line(margin, hy + 1.3, pageW - margin, hy + 1.3);
      return hy + 4.4;
    };

    y = ensureSpace(13, y);
    y = drawCatHeader(y);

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

    for (const h of rowsToPrint.slice(0, 12)) {
      applyFont(catCellSpec);
      const cLines = doc.splitTextToSize(pdfSafe(h.catalog), colCatW) as string[];
      const iLines = doc.splitTextToSize(pdfSafe(h.identifier), colIdW) as string[];
      const tLines = doc.splitTextToSize(pdfSafe(h.objectType), colTypeW) as string[];
      const rowLines = Math.max(1, cLines.length, iLines.length, tLines.length);
      const rowH = rowLines * 3.5 + 1.1;

      y = ensureSpace(rowH + 0.5, y, () => drawCatHeader(19.5));
      applyFont(catCellSpec);
      cLines.forEach((ln, idx) => doc.text(ln, colCatX, y + idx * 3.5));
      iLines.forEach((ln, idx) => doc.text(ln, colIdX, y + idx * 3.5));
      tLines.forEach((ln, idx) => doc.text(ln, colTypeX, y + idx * 3.5));
      doc.text(
        h.separationArcsec !== null && h.separationArcsec !== undefined ? h.separationArcsec.toFixed(2) : '-',
        colSepRightX,
        y,
        { align: 'right' }
      );
      y += rowH;
    }
    y += 2.5;
  } else {
    y = drawWrappedText(
      'No counterparts in NASA pscomppars, Gaia DR4 BH/Compact/Planet tables, TESS TOI, Kepler KOI, or SIMBAD.',
      margin,
      y,
      contentW,
      4.0,
      { family: 'helvetica', style: 'normal', size: 8.0, color: [51, 65, 85] }
    );
    y += 2.0;
  }

  // Resolved / NSS Companions Table (clean right-aligned numeric columns, zero overlap)
  const companions = detail.dsp.multipleSystem?.resolvedCompanions ?? [];
  if (companions.length > 0) {
    const compHdrSpec: FontSpec = { family: 'helvetica', style: 'bold', size: 7.4, color: [71, 85, 105] };
    const compCellSpec: FontSpec = { family: 'courier', style: 'normal', size: 7.2, color: [15, 23, 42] };

    const drawCompHeader = (hy: number): number => {
      applyFont(compHdrSpec);
      doc.text('Component / Gaia ID', margin, hy);
      doc.text('Type', margin + 50, hy);
      doc.text('Sep (")', margin + 97, hy, { align: 'right' });
      doc.text('Proj. AU', margin + 118, hy, { align: 'right' });
      doc.text('G mag', margin + 137, hy, { align: 'right' });
      doc.text('dPM', margin + 156, hy, { align: 'right' });
      doc.text('Mass', pageW - margin, hy, { align: 'right' });
      doc.setDrawColor(203, 213, 225);
      doc.setLineWidth(0.25);
      doc.line(margin, hy + 1.3, pageW - margin, hy + 1.3);
      return hy + 4.3;
    };

    y = ensureSpace(16, y);
    y = drawWrappedText(
      `Bound / Co-Moving Components (${detail.multiplicityLabel}, ${detail.multiplicityOrder} components):`,
      margin,
      y,
      contentW,
      4.0,
      { family: 'helvetica', style: 'bold', size: 8.0, color: [15, 23, 42] }
    );
    y += 0.5;
    y = drawCompHeader(y);

    for (const c of companions.slice(0, 10)) {
      applyFont(compCellSpec);
      const idLines = doc.splitTextToSize(pdfSafe(c.sourceId || c.label), 48) as string[];
      const typeLines = doc.splitTextToSize(pdfSafe(c.componentType.replace(/_/g, ' ')), 34) as string[];
      const maxL = Math.max(1, idLines.length, typeLines.length);
      const rowH = maxL * 3.4 + 1.0;

      y = ensureSpace(rowH + 0.5, y, () => drawCompHeader(19.5));
      applyFont(compCellSpec);
      idLines.forEach((ln, idx) => doc.text(ln, margin, y + idx * 3.4));
      typeLines.forEach((ln, idx) => doc.text(ln, margin + 50, y + idx * 3.4));
      doc.text(c.separationArcsec > 0 ? c.separationArcsec.toFixed(2) : '<0.1', margin + 97, y, { align: 'right' });
      doc.text(c.projectedSepAu > 0 ? String(Math.round(c.projectedSepAu)) : '<1', margin + 118, y, { align: 'right' });
      doc.text(fmtNum(c.photGMeanMag, 2), margin + 137, y, { align: 'right' });
      doc.text(fmtNum(c.pmDiffMasYr, 2), margin + 156, y, { align: 'right' });
      doc.text(c.massSolar ? `${c.massSolar.toFixed(2)} Msun` : 'N/A', pageW - margin, y, { align: 'right' });
      y += rowH;
    }
    y += 2.5;
  }

  // White-background top-down (polar XY) publication orbital schematic + caption kept together atomically
  const schematicCanvas = renderPublicationTopDownSchematic(detail, 1160, 600);
  const schematicUrl = schematicCanvas.toDataURL('image/png');
  const imgW = contentW;
  const imgH = Number(((contentW * 600) / 1160).toFixed(1)); // ~94.1 mm

  const fig2NoteSpec: FontSpec = { family: 'helvetica', style: 'normal', size: 7.5, color: [51, 65, 85] };
  const fig2NoteText = `Face-on polar orbital-plane projection reconstructed from Gaia ${ctxInfo.releaseLabel} stellar parameters, NSS orbital elements (where available), and co-moving astrometric companions. Eccentricity (e), periastron/apastron (q/Q), Kopparapu et al. (2013) conservative Habitable Zone bounds, and barycenter (+) are indicated on a monotonic Log-AU radial scale with body radii enlarged for print legibility.`;
  applyFont(fig2NoteSpec);
  const modelNotesLines = doc.splitTextToSize(pdfSafe(fig2NoteText), contentW) as string[];
  const fig2TotalH = imgH + 4.2 + 4.0 + modelNotesLines.length * 3.5 + 3.5;

  y = ensureSpace(fig2TotalH, y);
  doc.addImage(schematicUrl, 'PNG', margin, y, imgW, imgH);
  y += imgH + 4.2;

  applyFont({ family: 'helvetica', style: 'bold', size: 8.1, color: [15, 23, 42] });
  doc.text('Figure 2. Top-Down (Polar XY) Orbital Architecture Schematic', margin, y);
  y += 3.8;
  y = drawWrappedText(fig2NoteText, margin, y, contentW, 3.5, fig2NoteSpec);
  y += 3.5;

  // --- Section 6: Reproducibility, ADQL Query & Archive Links ---
  y = drawSectionHeading('6', 'Data Provenance, Verification Links & Reproducible ADQL', y);

  y = ensureSpace(24, y);
  applyFont({ family: 'helvetica', style: 'bold', size: 8.0, color: [15, 23, 42] });
  doc.text('Direct Observatory Verification URLs:', margin, y);
  y += 4.2;

  const linkItems: Array<[string, string]> = [
    ['SIMBAD (5" cone)', ctxInfo.urls.simbad],
    ['Aladin Lite DSS2', ctxInfo.urls.aladin],
    ['VizieR Catalogues', ctxInfo.urls.vizier],
    ['ExoFOP-TESS', ctxInfo.urls.exofop],
  ];
  const linkLblSpec: FontSpec = { family: 'courier', style: 'normal', size: 7.2, color: [71, 85, 105] };
  const linkUrlSpec: FontSpec = { family: 'courier', style: 'normal', size: 7.2, color: [29, 78, 216] };
  const urlColX = margin + 35;
  const urlMaxW = contentW - 35.5;
  for (const [lbl, url] of linkItems) {
    y = ensureSpace(4.2, y);
    applyFont(linkLblSpec);
    doc.text(fitPdfText(lbl, 33), margin, y);
    applyFont(linkUrlSpec);
    doc.textWithLink(fitPdfText(url, urlMaxW), urlColX, y, { url });
    y += 3.9;
  }
  y += 2.2;

  // ADQL Box (every line strictly wrapped inside box width)
  const adqlSpec: FontSpec = { family: 'courier', style: 'normal', size: 7.1, color: [15, 23, 42] };
  applyFont(adqlSpec);
  const wrappedAdqlLines: string[] = [];
  for (const rawLine of ctxInfo.adql.split('\n')) {
    const split = doc.splitTextToSize(pdfSafe(rawLine), contentW - 6) as string[];
    wrappedAdqlLines.push(...(split.length > 0 ? split : ['']));
  }
  const adqlLineH = 3.6;
  const adqlBoxH = wrappedAdqlLines.length * adqlLineH + 5.0;
  y = ensureSpace(Math.min(adqlBoxH + 10, bottomSafeY - 22), y);

  applyFont({ family: 'helvetica', style: 'bold', size: 8.0, color: [15, 23, 42] });
  doc.text('ESA Gaia TAP ADQL Verification Query:', margin, y);
  y += 3.0;

  // Render ADQL box (splitting cleanly across pages if extraordinarily long)
  let adqlIdx = 0;
  while (adqlIdx < wrappedAdqlLines.length) {
    const availH = bottomSafeY - y - 5.0;
    const maxLinesHere = Math.max(3, Math.floor(availH / adqlLineH));
    const slice = wrappedAdqlLines.slice(adqlIdx, adqlIdx + maxLinesHere);
    const sliceBoxH = slice.length * adqlLineH + 4.8;
    if (y + sliceBoxH > bottomSafeY) {
      y = ensureSpace(sliceBoxH + 1, y);
    }
    doc.setFillColor(248, 250, 252);
    doc.setDrawColor(203, 213, 225);
    doc.setLineWidth(0.3);
    doc.rect(margin, y, contentW, sliceBoxH, 'FD');
    applyFont(adqlSpec);
    slice.forEach((ln, idx) => {
      doc.text(ln, margin + 2.8, y + 4.1 + idx * adqlLineH);
    });
    y += sliceBoxH + 3.5;
    adqlIdx += slice.length;
  }

  // Optional Analyst Notes & STOLAS Astrophysical Review
  if (detail.userNotes && detail.userNotes.trim().length > 0) {
    y = drawSectionHeading('7', 'Observer Triage Notes', y);
    y = drawWrappedText(detail.userNotes.trim(), margin, y, contentW, 4.0, {
      family: 'helvetica',
      style: 'normal',
      size: 8.1,
      color: [30, 41, 59],
    });
    y += 3.0;
  }

  const includeStolas = options?.includeStolas ?? true;
  if (includeStolas && detail.geminiDossier) {
    const secNum = detail.userNotes?.trim() ? '8' : '7';
    y = drawSectionHeading(
      secNum,
      `STOLAS Astrophysical Evaluation (${detail.geminiDossier.classificationConfidence} Confidence)`,
      y
    );
    y = drawWrappedText(
      `Model: ${detail.geminiDossier.modelUsed}  |  Evaluated: ${detail.geminiDossier.generatedAt.slice(0, 19).replace('T', ' ')} UTC`,
      margin,
      y,
      contentW,
      3.8,
      { family: 'courier', style: 'normal', size: 7.3, color: [100, 116, 139] }
    );
    y += 1.4;

    y = drawWrappedText(detail.geminiDossier.primaryHypothesis, margin, y, contentW, 4.1, {
      family: 'helvetica',
      style: 'bold',
      size: 8.4,
      color: [15, 23, 42],
    });
    y += 1.6;

    const stolasBodySpec: FontSpec = { family: 'helvetica', style: 'normal', size: 8.0, color: [51, 65, 85] };
    y = drawWrappedText(
      `Physical Interpretation: ${detail.geminiDossier.physicalInterpretation}`,
      margin,
      y,
      contentW,
      3.9,
      stolasBodySpec
    );
    y += 1.6;

    y = drawWrappedText(
      `False-Positive Assessment: ${detail.geminiDossier.binaryFalsePositiveAssessment}`,
      margin,
      y,
      contentW,
      3.9,
      stolasBodySpec
    );
    y += 1.6;

    if (detail.geminiDossier.alternativeExplanations.length > 0) {
      y = drawWrappedText(
        `Alternative Hypotheses: ${detail.geminiDossier.alternativeExplanations.join(' | ')}`,
        margin,
        y,
        contentW,
        3.9,
        stolasBodySpec
      );
      y += 1.6;
    }

    if (detail.geminiDossier.recommendedFollowUp.length > 0) {
      y = drawWrappedText(
        `Recommended Follow-Up: ${detail.geminiDossier.recommendedFollowUp.join(' | ')}`,
        margin,
        y,
        contentW,
        3.9,
        stolasBodySpec
      );
      y += 1.6;
    }
  }

  // Stamp running page numbers & clean footer on every page (strictly non-overlapping)
  const totalPages = doc.getNumberOfPages();
  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);
    doc.setDrawColor(203, 213, 225);
    doc.setLineWidth(0.3);
    doc.line(margin, footerRuleY, pageW - margin, footerRuleY);
    applyFont({ family: 'courier', style: 'normal', size: 6.9, color: [100, 116, 139] });
    const leftFoot = fitPdfText(
      `Gaia Sentinel Observatory Brief  |  Gaia ${ctxInfo.releaseLabel} + NASA / TESS / Kepler / SIMBAD  |  ${generatedIso}`,
      contentW - 24
    );
    doc.text(leftFoot, margin, pageH - 9.2);
    doc.text(`Page ${p} / ${totalPages}`, pageW - margin, pageH - 9.2, { align: 'right' });
  }

  doc.save(`gaia-${detail.release}-${detail.sourceId}-dossier.pdf`);
}

// ============================================================================
// 2. Publication-Grade Multi-Panel Figure Sheet (1800x1120 PNG, ApJ / A&A Style)
// ============================================================================

export async function exportPublicationFigurePng(
  detail: CandidateDetail,
  _capture3dPng?: () => string | null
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

  const pngDesigs = (detail.nasaMatch.designations ?? detail.designations ?? []).slice(0, 3);
  const pngTitle =
    pngDesigs.length > 0
      ? `Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}  (${pngDesigs.join(' · ')})`
      : `Gaia ${ctxInfo.releaseLabel} ${detail.sourceId}`;
  ctx.fillStyle = '#0F172A';
  ctx.font = '700 28px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText(pngTitle, 48, 96);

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

  // Panel (c) Bottom-Left: Top-Down Polar Orbital Schematic (white print background)
  const p3x = 48;
  ctx.fillStyle = '#0F172A';
  ctx.font = '600 13px "Helvetica Neue", Helvetica, Arial, sans-serif';
  ctx.fillText('(c) Top-Down Polar Orbital Architecture (Log-AU Schematic)', p3x, botRowY + 14);

  const imgBoxY = botRowY + 26;
  const imgBoxH = botRowH - 46;
  const topDownPanel = renderPublicationTopDownSchematic(detail, Math.round(colW), Math.round(imgBoxH));
  ctx.drawImage(topDownPanel, p3x, imgBoxY, colW, imgBoxH);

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

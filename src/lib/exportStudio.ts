import { jsPDF } from 'jspdf';
import { GIFEncoder, quantize, applyPalette } from 'gifenc';
import type { CandidateDetail } from '../shared/types.ts';
import { fmt, formatClassLabel, formatNoveltyLabel } from './api.ts';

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

// High-resolution offscreen Canvas phase-folded light curve plot for PDF & Twitter JPEG cards
function renderLightCurveCanvas(detail: CandidateDetail, width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;

  ctx.fillStyle = '#06090E';
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = '#1C2633';
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, width - 1, height - 1);

  const padL = 50;
  const padR = 14;
  const padT = 24;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  ctx.fillStyle = '#94A3B8';
  ctx.font = '600 10.5px monospace';
  ctx.fillText(
    detail.dsp.detrendedPoints.length > 0
      ? `PHASE-FOLDED PHOTOMETRY · P = ${fmt(detail.dsp.blsPeriodDays, 4, ' d')} · SNR ${detail.dsp.blsSnr.toFixed(1)}`
      : 'PHOTOMETRIC TIME-SERIES (NO EPOCH PHOTOMETRY)',
    12,
    15
  );

  const pts = detail.dsp.detrendedPoints.filter((p) => !p.isOutlier);
  if (pts.length === 0) {
    ctx.fillStyle = '#64748B';
    ctx.font = '11px monospace';
    ctx.fillText('Astrometric / spectroscopic target (no epoch photometry)', padL + 10, padT + plotH / 2);
    return canvas;
  }

  const ys = pts.map((p) => p.detrendedFlux);
  const depthFrac = detail.dsp.blsDepthPpm ? detail.dsp.blsDepthPpm / 1e6 : 0;
  const yMin = Math.min(...ys, 1.0 - depthFrac, 0.992) - 0.003;
  const yMax = Math.max(...ys, 1.006) + 0.003;

  const mapX = (ph: number) => padL + ((ph + 0.5) / 1.0) * plotW;
  const mapY = (f: number) => padT + ((yMax - f) / Math.max(1e-5, yMax - yMin)) * plotH;

  // Grid lines & inward major ticks
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (i / 4) * plotH;
    ctx.strokeStyle = '#111923';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(width - padR, gy);
    ctx.stroke();

    ctx.strokeStyle = '#475569';
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + 4, gy);
    ctx.moveTo(width - padR - 4, gy);
    ctx.lineTo(width - padR, gy);
    ctx.stroke();

    const val = yMax - (i / 4) * (yMax - yMin);
    ctx.fillStyle = '#94A3B8';
    ctx.font = '9.5px monospace';
    ctx.fillText(val.toFixed(4), 4, gy + 3);
  }

  // Baseline y = 1.0
  const baseY = mapY(1.0);
  ctx.strokeStyle = '#334155';
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, baseY);
  ctx.lineTo(width - padR, baseY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Unbinned epochs (muted slate)
  for (const p of pts) {
    ctx.fillStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.beginPath();
    ctx.arc(mapX(p.phase), mapY(p.detrendedFlux), 2.0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Phase-binned weighted averages with error bars
  if (pts.length >= 8) {
    const bins = Math.min(18, Math.max(8, Math.floor(pts.length / 3)));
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
      ctx.strokeStyle = 'rgba(234, 179, 8, 0.78)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx, Math.max(padT, mapY(my + sd)));
      ctx.lineTo(cx, Math.min(padT + plotH, mapY(my - sd)));
      ctx.stroke();
      ctx.fillStyle = '#F8FAFC';
      ctx.beginPath();
      ctx.arc(cx, cy, 2.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // Trapezoid transit model curve
  if (detail.dsp.blsPeriodDays && detail.dsp.blsDepthPpm && detail.dsp.blsDepthPpm > 100 && detail.dsp.blsDurationHours) {
    const halfDur = Math.min(0.16, Math.max(0.012, (detail.dsp.blsDurationHours / 24 / detail.dsp.blsPeriodDays) * 0.5));
    const dropF = 1.0 - detail.dsp.blsDepthPpm / 1e6;
    ctx.strokeStyle = '#10B981';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(mapX(-0.5), mapY(1.0));
    ctx.lineTo(mapX(-halfDur), mapY(1.0));
    ctx.lineTo(mapX(-halfDur * 0.78), mapY(dropF));
    ctx.lineTo(mapX(halfDur * 0.78), mapY(dropF));
    ctx.lineTo(mapX(halfDur), mapY(1.0));
    ctx.lineTo(mapX(0.5), mapY(1.0));
    ctx.stroke();
  }

  // 4-sided scientific frame
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 1.1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  // Phase axis ticks
  ctx.fillStyle = '#94A3B8';
  ctx.font = '9.5px monospace';
  ['-0.50', '-0.25', '0.00', '+0.25', '+0.50'].forEach((lbl, idx) => {
    const x = padL + (idx / 4) * plotW;
    ctx.beginPath();
    ctx.moveTo(x, padT + plotH - 4);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.fillText(lbl, x - 14, height - 8);
  });

  return canvas;
}

function wrapTextLines(ctx: CanvasRenderingContext2D, text: string, maxWidth: number, maxLines: number): string[] {
  const words = text.split(/\s+/);
  const lines: string[] = [];
  let line = '';
  for (const w of words) {
    const test = line ? `${line} ${w}` : w;
    if (ctx.measureText(test).width > maxWidth && line) {
      lines.push(line);
      line = w;
      if (lines.length >= maxLines) break;
    } else {
      line = test;
    }
  }
  if (line && lines.length < maxLines) lines.push(line);
  return lines;
}

// --- 1. Twitter / X 1200x675 Discovery Card (JPEG) ---

export async function exportTwitterJpeg(
  detail: CandidateDetail,
  capture3dPng: () => string | null
): Promise<void> {
  const W = 1200;
  const H = 675;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context unavailable.');

  // Base jet-black instrument HUD backdrop
  ctx.fillStyle = '#05070A';
  ctx.fillRect(0, 0, W, H);

  // Subtle architectural grid
  ctx.strokeStyle = '#0D141D';
  ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
  }
  for (let y = 0; y < H; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  }

  // Outer emerald top accent bar
  ctx.fillStyle = '#10B981';
  ctx.fillRect(0, 0, W, 4);

  // Left 3D Preview Panel
  const p3dX = 32;
  const p3dY = 36;
  const p3dW = 636;
  const p3dH = 540;

  ctx.fillStyle = '#04070B';
  ctx.fillRect(p3dX, p3dY, p3dW, p3dH);
  ctx.strokeStyle = '#1C2633';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(p3dX, p3dY, p3dW, p3dH);

  const imgUrl = capture3dPng();
  if (imgUrl) {
    const img = await loadImage(imgUrl);
    ctx.drawImage(img, p3dX + 1, p3dY + 1, p3dW - 2, p3dH - 2);
  }

  // Subtle corner overlay tag on 3D frame
  ctx.fillStyle = 'rgba(5,7,10,0.88)';
  ctx.fillRect(p3dX + 12, p3dY + 12, 270, 28);
  ctx.strokeStyle = '#1C2633';
  ctx.strokeRect(p3dX + 12, p3dY + 12, 270, 28);
  ctx.fillStyle = '#10B981';
  ctx.font = '600 11.5px monospace';
  ctx.fillText('KEPLERIAN ORBITAL & ASTROMETRIC MODEL', p3dX + 20, p3dY + 30);

  if (detail.multiplicityOrder >= 3) {
    const label = `${detail.multiplicityLabel.toUpperCase()} (${detail.multiplicityOrder}-STAR SYSTEM)`;
    ctx.fillStyle = 'rgba(234,179,8,0.92)';
    ctx.fillRect(p3dX + 12, p3dY + p3dH - 42, 280, 30);
    ctx.fillStyle = '#05070A';
    ctx.font = '700 13px monospace';
    ctx.fillText(label, p3dX + 22, p3dY + p3dH - 22);
  }

  // Right Telemetry Column
  const rx = 696;
  const rw = W - rx - 32;

  ctx.fillStyle = '#10B981';
  ctx.font = '700 13px monospace';
  ctx.fillText(`GAIA SENTINEL · ${detail.release.toUpperCase()} DISCOVERY CARD`, rx, 54);

  ctx.fillStyle = '#F8FAFC';
  ctx.font = '700 28px sans-serif';
  ctx.fillText(`Gaia ${detail.sourceId}`, rx, 90);

  const categoriesText =
    detail.detectedCategories.length > 0
      ? detail.detectedCategories.map(formatClassLabel).join(' · ')
      : formatClassLabel(detail.primaryClass);

  ctx.fillStyle = '#EAB308';
  ctx.font = '600 14px monospace';
  ctx.fillText(categoriesText.slice(0, 56), rx, 116);

  ctx.fillStyle = '#94A3B8';
  ctx.font = '13px monospace';
  ctx.fillText(
    `${formatNoveltyLabel(detail.noveltyStatus)} · ${detail.nasaMatch.matched ? `NASA: ${detail.nasaMatch.planetName}` : 'Uncataloged in NASA pscomppars'}`,
    rx,
    138
  );

  // 2x3 KPI Grid
  const kpis: Array<{ label: string; value: string; color: string }> = [
    { label: 'COMBINED SCORE', value: `${detail.combinedScore.toFixed(1)} / 100`, color: '#10B981' },
    { label: 'MULTIPLICITY', value: `${detail.multiplicityLabel} (${detail.multiplicityOrder}★)`, color: detail.multiplicityOrder >= 3 ? '#EAB308' : '#F1F5F9' },
    { label: 'ORBITAL PERIOD', value: fmt(detail.dsp.physicalEstimates.orbitalPeriodDays, 4, ' d'), color: '#F1F5F9' },
    {
      label: detail.dsp.physicalEstimates.companionMinMassSolar ? 'DARK MASS M2' : 'EST. RADIUS',
      value: detail.dsp.physicalEstimates.companionMinMassSolar
        ? `${detail.dsp.physicalEstimates.companionMinMassSolar.toFixed(2)} M☉`
        : fmt(detail.dsp.physicalEstimates.planetRadiusEarth, 2, ' R⊕'),
      color: '#EAB308',
    },
    { label: 'HOST STAR Teff', value: fmt(detail.star.teffK, 0, ' K'), color: '#F1F5F9' },
    { label: 'DISTANCE / G MAG', value: `${fmt(detail.star.distancePc, 1, ' pc')} · ${fmt(detail.star.photGMeanMag, 1)}m`, color: '#CBD5E1' },
  ];

  const cardW = (rw - 12) / 2;
  const cardH = 58;
  kpis.forEach((k, idx) => {
    const col = idx % 2;
    const row = Math.floor(idx / 2);
    const cx = rx + col * (cardW + 12);
    const cy = 158 + row * (cardH + 10);
    ctx.fillStyle = '#0B1016';
    ctx.fillRect(cx, cy, cardW, cardH);
    ctx.strokeStyle = '#1C2633';
    ctx.strokeRect(cx, cy, cardW, cardH);

    ctx.fillStyle = '#64748B';
    ctx.font = '600 10px monospace';
    ctx.fillText(k.label, cx + 12, cy + 20);

    ctx.fillStyle = k.color;
    ctx.font = '700 17px monospace';
    ctx.fillText(k.value, cx + 12, cy + 44);
  });

  // Mini Phase-Folded Light Curve Plot
  const lcCanvas = renderLightCurveCanvas(detail, rw, 152);
  ctx.drawImage(lcCanvas, rx, 366);

  // Hypothesis Summary Box
  ctx.fillStyle = '#0B1016';
  ctx.fillRect(rx, 528, rw, 48);
  ctx.strokeStyle = '#1C2633';
  ctx.strokeRect(rx, 528, rw, 48);
  ctx.fillStyle = '#CBD5E1';
  ctx.font = '12px sans-serif';
  const hypLines = wrapTextLines(ctx, detail.summaryHypothesis, rw - 20, 2);
  hypLines.forEach((line, i) => {
    ctx.fillText(line, rx + 10, 548 + i * 17);
  });

  // Footer Bar
  ctx.fillStyle = '#0B1016';
  ctx.fillRect(0, H - 56, W, 56);
  ctx.strokeStyle = '#1C2633';
  ctx.beginPath();
  ctx.moveTo(0, H - 56);
  ctx.lineTo(W, H - 56);
  ctx.stroke();

  ctx.fillStyle = '#94A3B8';
  ctx.font = '12px monospace';
  ctx.fillText(
    `ICRS RA ${detail.star.ra.toFixed(5)}°  DEC ${detail.star.dec.toFixed(5)}°  ·  ESA GAIA ARCHIVE + NASA EXOPLANET CROSS-MATCH`,
    32,
    H - 24
  );
  ctx.fillStyle = '#10B981';
  ctx.font = '700 13px monospace';
  ctx.fillText('GAIA SENTINEL', W - 148, H - 24);

  const jpegUrl = canvas.toDataURL('image/jpeg', 0.93);
  triggerDownload(jpegUrl, `gaia-sentinel-${detail.sourceId}-card.jpg`);
}

// --- 2. Multi-Section Scientific Dossier PDF ---

export async function exportCandidatePdf(
  detail: CandidateDetail,
  capture3dPng: () => string | null
): Promise<void> {
  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  const pageW = 210;
  const margin = 14;
  const contentW = pageW - margin * 2;

  // Header Banner
  doc.setFillColor(5, 7, 10);
  doc.rect(0, 0, pageW, 34, 'F');
  doc.setFillColor(16, 185, 129);
  doc.rect(0, 34, pageW, 1.2, 'F');

  doc.setTextColor(16, 185, 129);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(9);
  doc.text('GAIA SENTINEL · MULTI-MODAL ASTROPHYSICAL DISCOVERY DOSSIER', margin, 11);

  doc.setTextColor(248, 250, 252);
  doc.setFontSize(17);
  doc.text(`Gaia ${detail.release.toUpperCase()} ${detail.sourceId}`, margin, 20);

  doc.setTextColor(203, 213, 225);
  doc.setFont('courier', 'normal');
  doc.setFontSize(8.5);
  const cats =
    detail.detectedCategories.length > 0
      ? detail.detectedCategories.map(formatClassLabel).join(' | ')
      : formatClassLabel(detail.primaryClass);
  doc.text(
    `${cats}  ·  ${detail.multiplicityLabel} (${detail.multiplicityOrder}★)  ·  ${formatNoveltyLabel(detail.noveltyStatus)}`,
    margin,
    28
  );

  let y = 42;

  // Visual Strip: 3D Simulation (left) + Phase-Folded Light Curve (right)
  const img3d = capture3dPng();
  const lcCanvas = renderLightCurveCanvas(detail, 540, 320);
  const lcPng = lcCanvas.toDataURL('image/png');

  const boxW = (contentW - 4) / 2;
  const boxH = 52;
  if (img3d) {
    doc.addImage(img3d, 'PNG', margin, y, boxW, boxH);
  }
  doc.addImage(lcPng, 'PNG', margin + boxW + 4, y, boxW, boxH);
  y += boxH + 6;

  // Hypothesis Summary
  doc.setFillColor(241, 245, 249);
  doc.rect(margin, y, contentW, 14, 'F');
  doc.setTextColor(15, 23, 42);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(9);
  doc.text('Automated Pipeline Hypothesis:', margin + 3, y + 5);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  const hypWrap = doc.splitTextToSize(detail.summaryHypothesis, contentW - 6);
  doc.text(hypWrap.slice(0, 2), margin + 3, y + 10);
  y += 19;

  // Helper to draw key-value section table
  const drawTable = (title: string, rows: Array<[string, string]>) => {
    if (y > 258) {
      doc.addPage();
      y = 18;
    }
    doc.setTextColor(15, 23, 42);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10.5);
    doc.text(title, margin, y);
    doc.setDrawColor(203, 213, 225);
    doc.line(margin, y + 1.5, margin + contentW, y + 1.5);
    y += 5.5;

    doc.setFontSize(8.5);
    for (let i = 0; i < rows.length; i += 2) {
      const left = rows[i];
      const right = rows[i + 1];
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(71, 85, 105);
      doc.text(left[0], margin, y);
      doc.setFont('courier', 'normal');
      doc.setTextColor(15, 23, 42);
      doc.text(left[1], margin + 38, y);

      if (right) {
        doc.setFont('helvetica', 'bold');
        doc.setTextColor(71, 85, 105);
        doc.text(right[0], margin + 94, y);
        doc.setFont('courier', 'normal');
        doc.setTextColor(15, 23, 42);
        doc.text(right[1], margin + 132, y);
      }
      y += 5.2;
    }
    y += 3.5;
  };

  drawTable('1. Host Star & Orbital Telemetry', [
    ['ICRS RA / Dec', `${detail.star.ra.toFixed(5)}°, ${detail.star.dec.toFixed(5)}°`],
    ['Combined / DSP', `${detail.combinedScore.toFixed(1)} / ${detail.dspScore.toFixed(1)}`],
    ['Distance / G Mag', `${fmt(detail.star.distancePc, 1, ' pc')} · ${fmt(detail.star.photGMeanMag, 2)} m`],
    ['Host Teff / log g', `${fmt(detail.star.teffK, 0, ' K')} / ${fmt(detail.star.logg, 2)}`],
    ['Host Radius / Mass', `${fmt(detail.star.radiusSolar, 2, ' Rsun')} / ${fmt(detail.star.massSolar, 2, ' Msun')}`],
    ['Gaia RUWE / RV Amp', `${fmt(detail.star.ruwe, 2)} / ${fmt(detail.star.rvAmplitudeRobustKmS, 2, ' km/s')}`],
    ['Orbital Period', fmt(detail.dsp.physicalEstimates.orbitalPeriodDays, 5, ' d')],
    ['Semi-Major Axis', fmt(detail.dsp.physicalEstimates.semiMajorAxisAu, 4, ' AU')],
    ['Est. Planet Radius', fmt(detail.dsp.physicalEstimates.planetRadiusEarth, 2, ' R_earth')],
    ['Dark Companion M2', fmt(detail.dsp.physicalEstimates.companionMinMassSolar, 4, ' M_sun')],
    ['Equilibrium Temp', detail.dsp.physicalEstimates.equilibriumTempK ? `${detail.dsp.physicalEstimates.equilibriumTempK} K` : '—'],
    ['NASA Exoplanet', detail.nasaMatch.matched ? `${detail.nasaMatch.planetName} (${detail.nasaMatch.discoveryMethod})` : 'None (Uncataloged)'],
  ]);

  drawTable('2. Binary Vetting & Spectroscopy', [
    ['Vetting Verdict', detail.dsp.binaryVetting.verdict.replace(/_/g, ' ')],
    ['Compact Class', detail.dsp.binaryVetting.compactObjectClass.replace(/_/g, ' ')],
    ['V-Shape Ratio', detail.dsp.binaryVetting.vShapeRatio.toFixed(3)],
    ['Odd/Even Sigma', `${detail.dsp.binaryVetting.oddEvenDepthSigma.toFixed(2)} sigma`],
    ['Secondary SNR', detail.dsp.binaryVetting.secondaryEclipseSnr.toFixed(2)],
    ['Dipper Asymmetry', detail.dsp.dipAsymmetryIndex.toFixed(3)],
    ['Spectral Max Dev', `${detail.dsp.spectralAnalysis.maxDeviationSigma.toFixed(2)} sigma`],
    ['Infrared Excess', detail.dsp.spectralAnalysis.infraredExcessIndex.toFixed(3)],
  ]);

  // Hierarchical Multiple System Architecture
  if (detail.dsp.multipleSystem && detail.dsp.multipleSystem.multiplicityOrder >= 2) {
    if (y > 240) {
      doc.addPage();
      y = 18;
    }
    doc.setTextColor(15, 23, 42);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10.5);
    doc.text(
      `3. Hierarchical Multiple-Star Architecture (${detail.dsp.multipleSystem.multiplicityLabel} · ${detail.dsp.multipleSystem.multiplicityOrder} Stars)`,
      margin,
      y
    );
    doc.setDrawColor(203, 213, 225);
    doc.line(margin, y + 1.5, margin + contentW, y + 1.5);
    y += 5.5;

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.5);
    const multLines = doc.splitTextToSize(detail.dsp.multipleSystem.summary, contentW);
    doc.text(multLines, margin, y);
    y += multLines.length * 4.2 + 2;

    doc.setFont('courier', 'normal');
    doc.setFontSize(8);
    for (const c of detail.dsp.multipleSystem.resolvedCompanions.slice(0, 8)) {
      doc.text(
        `${c.label.padEnd(28)}  Sep: ${String(c.projectedSepAu).padStart(6)} AU   Teff: ${fmt(c.teffK, 0, ' K').padStart(7)}   M: ${fmt(c.massSolar, 2, ' Msun')}`,
        margin,
        y
      );
      y += 4.5;
    }
    y += 3;
  }

  // Gemini AI Astrophysical Triage Dossier
  if (detail.geminiDossier) {
    if (y > 228) {
      doc.addPage();
      y = 18;
    }
    doc.setTextColor(15, 23, 42);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10.5);
    doc.text(
      `4. Gemini Astrophysical Triage Dossier (${detail.geminiDossier.classificationConfidence} Confidence)`,
      margin,
      y
    );
    doc.setDrawColor(203, 213, 225);
    doc.line(margin, y + 1.5, margin + contentW, y + 1.5);
    y += 5.5;

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.8);
    const pHyp = doc.splitTextToSize(detail.geminiDossier.primaryHypothesis, contentW);
    doc.text(pHyp, margin, y);
    y += pHyp.length * 4.4 + 2;

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.3);
    const interp = doc.splitTextToSize(
      `Physical Interpretation: ${detail.geminiDossier.physicalInterpretation}`,
      contentW
    );
    doc.text(interp, margin, y);
    y += interp.length * 4 + 2;

    const fp = doc.splitTextToSize(
      `Binary Vetting Assessment: ${detail.geminiDossier.binaryFalsePositiveAssessment}`,
      contentW
    );
    doc.text(fp, margin, y);
    y += fp.length * 4 + 2;

    if (detail.geminiDossier.recommendedFollowUp.length > 0) {
      doc.setFont('helvetica', 'bold');
      doc.text('Recommended Follow-Up:', margin, y);
      y += 4;
      doc.setFont('helvetica', 'normal');
      for (const item of detail.geminiDossier.recommendedFollowUp) {
        const fl = doc.splitTextToSize(`• ${item}`, contentW - 4);
        doc.text(fl, margin + 2, y);
        y += fl.length * 4;
      }
    }
  }

  // Footer
  doc.setFont('courier', 'normal');
  doc.setFontSize(7.5);
  doc.setTextColor(100, 116, 139);
  doc.text(
    `Generated by Gaia Sentinel · ${new Date().toISOString()} · ESA Gaia Archive & NASA Exoplanet Archive`,
    margin,
    289
  );

  doc.save(`gaia-sentinel-${detail.sourceId}-dossier.pdf`);
}

// --- 3. Animated 3D Orbital Loop GIF ---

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
  const width = 480;
  const height = 300;
  const frameCount = 32;

  onProgress?.(4);
  const rawFrames = await captureGifFrames(frameCount, width, height, onProgress);
  if (rawFrames.length === 0) {
    throw new Error('3D renderer is not ready to capture GIF frames.');
  }

  // Stamp crisp telemetry banner on each frame via scratch canvas
  const stampCanvas = document.createElement('canvas');
  stampCanvas.width = width;
  stampCanvas.height = height;
  const sCtx = stampCanvas.getContext('2d', { willReadFrequently: true });
  if (!sCtx) throw new Error('Canvas 2D context unavailable.');

  const gif = GIFEncoder();

  for (let i = 0; i < rawFrames.length; i++) {
    sCtx.putImageData(rawFrames[i], 0, 0);

    // Bottom crisp dark HUD ribbon
    sCtx.fillStyle = 'rgba(5, 7, 10, 0.86)';
    sCtx.fillRect(0, height - 30, width, 30);
    sCtx.fillStyle = '#10B981';
    sCtx.fillRect(0, height - 30, width, 1.5);

    sCtx.fillStyle = '#F8FAFC';
    sCtx.font = 'bold 11px monospace';
    sCtx.fillText(`Gaia ${detail.sourceId}`, 10, height - 11);

    sCtx.fillStyle = '#EAB308';
    sCtx.font = '11px monospace';
    const meta = `${formatClassLabel(detail.primaryClass)} · ${detail.multiplicityLabel} (${detail.multiplicityOrder}★)`;
    sCtx.fillText(meta.slice(0, 42), 166, height - 11);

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
  triggerDownload(blob, `gaia-sentinel-${detail.sourceId}-system.gif`);
}

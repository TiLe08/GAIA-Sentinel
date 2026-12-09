import React, { useMemo, useState } from 'react';
import type {
  CandidateDetail,
  DetrendedPoint,
  ObservatoryCrossCheckResult,
  PeriodogramPeak,
  PhotometryPoint,
  SpectralAnalysisResult,
  SpectrumPoint,
} from '../shared/types.ts';
import {
  computeAbsoluteMagG,
  computeDistanceTelemetry,
  computeFollowUpFeasibility,
  deriveSpectralType,
} from '../shared/astro.ts';

// --- Scientific Axis Tick Generator (Nice 1-2-5 intervals) ---
function computeNiceTicks(min: number, max: number, targetCount = 5): number[] {
  const span = max - min;
  if (!Number.isFinite(span) || span <= 0) return [min];
  const rawStep = span / Math.max(1, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const residual = rawStep / mag;
  const niceStep =
    residual <= 1.2 ? 1 * mag : residual <= 2.4 ? 2 * mag : residual <= 5.5 ? 5 * mag : 10 * mag;

  const start = Math.ceil(min / niceStep - 1e-9) * niceStep;
  const ticks: number[] = [];
  for (let v = start; v <= max + niceStep * 1e-6; v += niceStep) {
    const clean = Math.abs(v) < niceStep * 1e-9 ? 0 : Number(v.toPrecision(10));
    ticks.push(clean);
    if (ticks.length > 14) break;
  }
  return ticks.length >= 2 ? ticks : [min, (min + max) / 2, max];
}

function formatTickVal(val: number, decimals: number): string {
  if (Math.abs(val) < 1e-9) return (0).toFixed(decimals);
  return val.toFixed(decimals);
}

// Evaluate trapezoidal limb-darkened transit model at orbital phase in [-0.5, 0.5]
function evaluateTransitModel(
  phase: number,
  blsPeriodDays: number | null,
  blsDepthPpm: number | null,
  blsDurationHours: number | null
): number {
  if (!blsPeriodDays || !blsDepthPpm || blsDepthPpm <= 100 || !blsDurationHours) return 1.0;
  const halfDur = Math.min(0.16, Math.max(0.012, (blsDurationHours / 24 / blsPeriodDays) * 0.5));
  const flatHalf = halfDur * 0.78;
  const depth = blsDepthPpm / 1e6;
  const ap = Math.abs(phase);
  if (ap >= halfDur) return 1.0;
  if (ap <= flatHalf) return 1.0 - depth;
  const frac = (halfDur - ap) / Math.max(1e-6, halfDur - flatHalf);
  return 1.0 - depth * frac;
}

// Canonical optical & NIR laboratory rest wavelengths (nm) for Gaia XP & RVS reference overlays
const REFERENCE_SPECTRAL_LINES: Array<{ nm: number; label: string }> = [
  { nm: 410.2, label: 'Hδ' },
  { nm: 434.0, label: 'Hγ' },
  { nm: 486.1, label: 'Hβ' },
  { nm: 517.5, label: 'Mg b' },
  { nm: 589.3, label: 'Na D' },
  { nm: 656.3, label: 'Hα' },
  { nm: 849.8, label: 'Ca II' },
  { nm: 854.2, label: 'Ca II' },
  { nm: 866.2, label: 'Ca II' },
];

// ============================================================================
// 1. Publication-Grade Photometric Time-Series, Phase-Fold & BLS Periodogram
// ============================================================================

interface LightCurvePlotProps {
  mode: 'folded' | 'detrended' | 'raw' | 'periodogram';
  detrended: DetrendedPoint[];
  rawPhotometry: PhotometryPoint[];
  periodogram: PeriodogramPeak[];
  blsPeriodDays: number | null;
  blsDepthPpm: number | null;
  blsDurationHours: number | null;
}

interface PlotSeriesPoint {
  x: number;
  y: number;
  err?: number;
  isOutlier?: boolean;
  meta: string;
}

export const LightCurvePlot: React.FC<LightCurvePlotProps> = ({
  mode,
  detrended,
  rawPhotometry,
  periodogram,
  blsPeriodDays,
  blsDepthPpm,
  blsDurationHours,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const hasTransitModel =
    mode === 'folded' &&
    Boolean(blsPeriodDays && blsDepthPpm && blsDepthPpm > 100 && blsDurationHours);

  const width = 840;
  const mainH = hasTransitModel ? 245 : 300;
  const residH = hasTransitModel ? 78 : 0;
  const panelGap = hasTransitModel ? 8 : 0;
  const pad = { top: 24, right: mode === 'folded' || mode === 'detrended' ? 66 : 24, bottom: 40, left: 68 };
  const totalHeight = pad.top + mainH + panelGap + residH + pad.bottom;
  const plotW = width - pad.left - pad.right;

  const series = useMemo<PlotSeriesPoint[]>(() => {
    if (mode === 'periodogram') {
      return periodogram.map((p) => ({ x: p.periodDays, y: p.power, meta: 'BLS SNR' }));
    }
    if (mode === 'folded') {
      return detrended
        .filter((d) => !d.isOutlier)
        .map((d) => ({ x: d.phase, y: d.detrendedFlux, meta: `TBJD ${d.time.toFixed(2)}` }))
        .sort((a, b) => a.x - b.x);
    }
    if (mode === 'raw') {
      const gOnly = rawPhotometry.filter((p) => p.band === 'G');
      const usePts = gOnly.length >= 6 ? gOnly : rawPhotometry;
      return usePts.map((p) => {
        const magErr =
          p.flux > 0 && p.fluxError > 0 ? Math.min(0.25, (p.fluxError / p.flux) * 1.0857) : 0;
        return { x: p.time, y: p.mag, err: magErr, meta: `${p.band} band` };
      });
    }
    return detrended.map((d) => ({
      x: d.time,
      y: d.detrendedFlux,
      isOutlier: d.isOutlier,
      meta: d.isOutlier ? 'σ-clipped flare' : `${d.band} band`,
    }));
  }, [mode, detrended, rawPhotometry, periodogram]);

  // Compute RMS scatter for detrended baseline envelope
  const rmsScatter = useMemo(() => {
    if (mode !== 'detrended' && mode !== 'folded') return 0;
    const vals = series.filter((s) => !s.isOutlier).map((s) => s.y);
    if (vals.length < 3) return 0;
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const variance = vals.reduce((a, b) => a + (b - mean) * (b - mean), 0) / vals.length;
    return Math.sqrt(variance);
  }, [series, mode]);

  // Phase-binned weighted averages with +-1 sigma error bars for folded transit plots
  const binnedFolded = useMemo(() => {
    if (mode !== 'folded' || series.length < 8) return [];
    const binCount = Math.min(24, Math.max(10, Math.floor(series.length / 3)));
    const binW = 1.0 / binCount;
    const bins: Array<{ x: number; y: number; err: number; n: number }> = [];
    for (let b = 0; b < binCount; b++) {
      const x0 = -0.5 + b * binW;
      const x1 = x0 + binW;
      const pts = series.filter((p) => p.x >= x0 && (b === binCount - 1 ? p.x <= x1 : p.x < x1));
      if (pts.length === 0) continue;
      const meanY = pts.reduce((a, p) => a + p.y, 0) / pts.length;
      const meanX = pts.reduce((a, p) => a + p.x, 0) / pts.length;
      const sd =
        pts.length > 1
          ? Math.sqrt(pts.reduce((a, p) => a + (p.y - meanY) * (p.y - meanY), 0) / (pts.length - 1)) /
            Math.sqrt(pts.length)
          : rmsScatter * 0.6;
      bins.push({ x: meanX, y: meanY, err: sd, n: pts.length });
    }
    return bins;
  }, [mode, series, rmsScatter]);

  const bounds = useMemo(() => {
    if (series.length === 0) return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;
    for (const pt of series) {
      if (pt.x < xMin) xMin = pt.x;
      if (pt.x > xMax) xMax = pt.x;
      const e = pt.err ?? 0;
      if (pt.y - e < yMin) yMin = pt.y - e;
      if (pt.y + e > yMax) yMax = pt.y + e;
    }
    if (hasTransitModel && blsDepthPpm) {
      yMin = Math.min(yMin, 1.0 - blsDepthPpm / 1e6);
      yMax = Math.max(yMax, 1.0);
    }
    const ySpan = Math.max(yMax - yMin, mode === 'periodogram' ? 1.5 : 0.006);
    const xSpan = Math.max(xMax - xMin, 0.01);
    return {
      xMin: mode === 'folded' ? -0.5 : xMin - xSpan * 0.02,
      xMax: mode === 'folded' ? 0.5 : xMax + xSpan * 0.02,
      yMin: mode === 'periodogram' ? 0 : yMin - ySpan * 0.16,
      yMax: yMax + ySpan * 0.18,
    };
  }, [series, mode, hasTransitModel, blsDepthPpm]);

  // Residuals (O - C) in ppm for phase-folded transit view
  const residuals = useMemo(() => {
    if (!hasTransitModel) return { pts: [], maxAbsPpm: 1000 };
    const pts = series.map((pt) => {
      const mod = evaluateTransitModel(pt.x, blsPeriodDays, blsDepthPpm, blsDurationHours);
      return { x: pt.x, residPpm: (pt.y - mod) * 1e6 };
    });
    const maxAbs = Math.max(
      500,
      ...pts.map((p) => Math.abs(p.residPpm))
    ) * 1.25;
    return { pts, maxAbsPpm: maxAbs };
  }, [hasTransitModel, series, blsPeriodDays, blsDepthPpm, blsDurationHours]);

  if (series.length === 0) {
    return (
      <div className="flex h-[300px] items-center justify-center border border-[#1C2633] bg-[#06090E] font-mono text-xs text-slate-400">
        No Gaia epoch photometry archived for this target in the selected view.
      </div>
    );
  }

  const mapX = (x: number) => pad.left + ((x - bounds.xMin) / (bounds.xMax - bounds.xMin)) * plotW;
  const mapY = (y: number) => {
    const frac = (y - bounds.yMin) / (bounds.yMax - bounds.yMin);
    return mode === 'raw' ? pad.top + frac * mainH : pad.top + (1 - frac) * mainH;
  };
  const residTop = pad.top + mainH + panelGap;
  const mapResidY = (ppm: number) =>
    residTop + (0.5 - ppm / (2 * residuals.maxAbsPpm)) * residH;

  const yTicks = computeNiceTicks(bounds.yMin, bounds.yMax, 5);
  const xTicks =
    mode === 'folded'
      ? [-0.5, -0.25, 0, 0.25, 0.5]
      : computeNiceTicks(bounds.xMin, bounds.xMax, 6);

  // Transit model polyline
  let modelPath = '';
  let transitHalfDur = 0;
  if (hasTransitModel && blsPeriodDays && blsDurationHours) {
    transitHalfDur = Math.min(0.16, Math.max(0.012, (blsDurationHours / 24 / blsPeriodDays) * 0.5));
    const samplePhases = [
      -0.5,
      -transitHalfDur,
      -transitHalfDur * 0.78,
      transitHalfDur * 0.78,
      transitHalfDur,
      0.5,
    ];
    modelPath = samplePhases
      .map((ph, i) => {
        const y = evaluateTransitModel(ph, blsPeriodDays, blsDepthPpm, blsDurationHours);
        return `${i === 0 ? 'M' : 'L'} ${mapX(ph).toFixed(1)} ${mapY(y).toFixed(1)}`;
      })
      .join(' ');
  }

  const periodogramPath =
    mode === 'periodogram'
      ? series.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapX(pt.x).toFixed(1)} ${mapY(pt.y).toFixed(1)}`).join(' ')
      : '';

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    let bestI = 0;
    let bestDist = Infinity;
    for (let i = 0; i < series.length; i++) {
      const dist = Math.abs(mapX(series[i].x) - svgX);
      if (dist < bestDist) {
        bestDist = dist;
        bestI = i;
      }
    }
    setHoverIdx(bestI);
  };

  const hovered = hoverIdx !== null ? series[hoverIdx] : null;
  const xLabel =
    mode === 'folded'
      ? 'Orbital Phase φ (cycles, T₀ = 0)'
      : mode === 'periodogram'
        ? 'Trial Orbital Period P (days)'
        : 'Gaia Barycentric Julian Date (TBJD − 2455197.5 d)';
  const yLabel =
    mode === 'periodogram'
      ? 'BLS Signal-to-Noise (SNR)'
      : mode === 'raw'
        ? 'Gaia G Magnitude (mag, brighter ↑)'
        : 'Normalized Relative Flux (F / F₀)';

  return (
    <div className="relative border border-[#1C2633] bg-[#06090E]">
      {/* Compact Top-Left Publication Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#141D28] bg-[#090E14] px-3 py-1.5 font-mono text-[10px] text-slate-400">
        <div className="flex flex-wrap items-center gap-3">
          {mode === 'folded' && (
            <>
              <span className="text-slate-300">● Epochs (N={series.length})</span>
              {binnedFolded.length > 0 && <span className="text-amber-300">◆ Phase-Binned (±1σ)</span>}
              {hasTransitModel && <span className="text-emerald-400">━ Trapezoid Model</span>}
            </>
          )}
          {mode === 'detrended' && (
            <>
              <span className="text-emerald-400">● Detrended Flux</span>
              <span className="text-slate-400">--- ±1σ RMS ({(rmsScatter * 1e6).toFixed(0)} ppm)</span>
              <span className="text-rose-400">× Clipped Flare</span>
            </>
          )}
          {mode === 'raw' && (
            <>
              <span className="text-emerald-400">● Gaia G Photometry (±1σ)</span>
              <span className="text-slate-500">N = {series.length} epochs</span>
            </>
          )}
          {mode === 'periodogram' && (
            <>
              <span className="text-emerald-400">━ BLS Spectrum</span>
              {blsPeriodDays && <span className="text-amber-400">┆ P₀ = {blsPeriodDays.toFixed(4)} d</span>}
              <span className="text-slate-500">--- 5σ Threshold</span>
            </>
          )}
        </div>

        {/* Live Crosshair Numeric Readout */}
        <div className="tabular-nums text-slate-300">
          {hovered ? (
            <>
              <span>
                {mode === 'folded' ? 'φ' : mode === 'periodogram' ? 'P' : 'TBJD'} ={' '}
                <strong className="text-emerald-400">
                  {hovered.x.toFixed(mode === 'folded' ? 4 : 3)}
                </strong>
              </span>
              <span className="mx-2 text-slate-600">·</span>
              <span>
                {mode === 'periodogram' ? 'SNR' : mode === 'raw' ? 'G' : 'F/F₀'} ={' '}
                <strong className="text-amber-300">
                  {hovered.y.toFixed(mode === 'periodogram' ? 2 : mode === 'raw' ? 4 : 5)}
                </strong>
              </span>
              {(mode === 'folded' || mode === 'detrended') && (
                <>
                  <span className="mx-2 text-slate-600">·</span>
                  <span>
                    ΔF ={' '}
                    <strong className="text-slate-200">
                      {((hovered.y - 1) * 1e6 >= 0 ? '+' : '')}
                      {((hovered.y - 1) * 1e6).toFixed(0)} ppm
                    </strong>
                  </span>
                </>
              )}
              <span className="mx-2 text-slate-600">·</span>
              <span className="text-slate-500">{hovered.meta}</span>
            </>
          ) : (
            <span className="text-slate-500">Hover plot for calibrated cursor readout</span>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${totalHeight}`}
        className="w-full cursor-crosshair select-none"
        style={{ height: `${totalHeight}px` }}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Transit Window Subtle Shaded Band */}
        {hasTransitModel && transitHalfDur > 0 && (
          <rect
            x={mapX(-transitHalfDur)}
            y={pad.top}
            width={Math.max(2, mapX(transitHalfDur) - mapX(-transitHalfDur))}
            height={mainH}
            fill="#10B981"
            fillOpacity={0.055}
          />
        )}

        {/* Detrended +/- 1 sigma RMS Band */}
        {mode === 'detrended' && rmsScatter > 0 && (
          <rect
            x={pad.left}
            y={Math.max(pad.top, mapY(1.0 + rmsScatter))}
            width={plotW}
            height={Math.max(1, Math.min(pad.top + mainH, mapY(1.0 - rmsScatter)) - Math.max(pad.top, mapY(1.0 + rmsScatter)))}
            fill="#64748B"
            fillOpacity={0.07}
          />
        )}

        {/* Horizontal Hairline Grid & Left/Right Ticks */}
        {yTicks.map((val, i) => {
          const y = mapY(val);
          if (y < pad.top - 1 || y > pad.top + mainH + 1) return null;
          const ppm = Math.round((val - 1.0) * 1e6);
          return (
            <g key={`y-${i}`}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#111923" strokeWidth={1} />
              {/* Inward Major Ticks (left & right frame walls) */}
              <line x1={pad.left} y1={y} x2={pad.left + 5} y2={y} stroke="#475569" strokeWidth={1} />
              <line x1={width - pad.right - 5} y1={y} x2={width - pad.right} y2={y} stroke="#475569" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {formatTickVal(val, mode === 'periodogram' ? 1 : mode === 'raw' ? 2 : 4)}
              </text>
              {(mode === 'folded' || mode === 'detrended') && (
                <text
                  x={width - pad.right + 7}
                  y={y + 3.5}
                  textAnchor="start"
                  fill="#64748B"
                  fontSize="9"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {ppm > 0 ? `+${ppm}` : ppm}
                </text>
              )}
            </g>
          );
        })}

        {/* Vertical Hairline Grid & Top/Bottom Inward Ticks */}
        {xTicks.map((val, i) => {
          const x = mapX(val);
          if (x < pad.left - 1 || x > width - pad.right + 1) return null;
          const labelY = hasTransitModel ? residTop + residH + 16 : pad.top + mainH + 16;
          return (
            <g key={`x-${i}`}>
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + mainH} stroke="#101821" strokeWidth={1} />
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + 5} stroke="#475569" strokeWidth={1} />
              <line x1={x} y1={pad.top + mainH - 5} x2={x} y2={pad.top + mainH} stroke="#475569" strokeWidth={1} />
              {hasTransitModel && (
                <>
                  <line x1={x} y1={residTop} x2={x} y2={residTop + residH} stroke="#101821" strokeWidth={1} />
                  <line x1={x} y1={residTop + residH - 4} x2={x} y2={residTop + residH} stroke="#475569" strokeWidth={1} />
                </>
              )}
              <text
                x={x}
                y={labelY}
                textAnchor="middle"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {mode === 'folded' ? (val > 0 ? `+${val.toFixed(2)}` : val.toFixed(2)) : formatTickVal(val, 1)}
              </text>
            </g>
          );
        })}

        {/* Continuum 1.0000 Reference Line */}
        {(mode === 'folded' || mode === 'detrended') && (
          <line
            x1={pad.left}
            y1={mapY(1.0)}
            x2={width - pad.right}
            y2={mapY(1.0)}
            stroke="#334155"
            strokeDasharray="4 4"
            strokeWidth={1}
          />
        )}

        {/* Periodogram Threshold (5 sigma) & Peak + Harmonic Alias Guides */}
        {mode === 'periodogram' && (
          <>
            {5.0 >= bounds.yMin && 5.0 <= bounds.yMax && (
              <g>
                <line
                  x1={pad.left}
                  y1={mapY(5.0)}
                  x2={width - pad.right}
                  y2={mapY(5.0)}
                  stroke="#475569"
                  strokeDasharray="4 3"
                  strokeWidth={1}
                />
                <text
                  x={width - pad.right - 6}
                  y={mapY(5.0) - 4}
                  textAnchor="end"
                  fill="#64748B"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  5σ detection floor
                </text>
              </g>
            )}
            {blsPeriodDays &&
              [
                { p: blsPeriodDays, lbl: `P₀`, col: '#EAB308', dash: '3 2' },
                { p: blsPeriodDays * 0.5, lbl: 'P₀/2', col: '#475569', dash: '2 4' },
                { p: blsPeriodDays * 2.0, lbl: '2P₀', col: '#475569', dash: '2 4' },
              ].map(
                (m) =>
                  m.p >= bounds.xMin &&
                  m.p <= bounds.xMax && (
                    <g key={m.lbl}>
                      <line
                        x1={mapX(m.p)}
                        y1={pad.top}
                        x2={mapX(m.p)}
                        y2={pad.top + mainH}
                        stroke={m.col}
                        strokeDasharray={m.dash}
                        strokeWidth={m.lbl === 'P₀' ? 1.2 : 1}
                      />
                      <text
                        x={mapX(m.p) + 4}
                        y={pad.top + 12}
                        fill={m.col}
                        fontSize="9"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {m.lbl}
                      </text>
                    </g>
                  )
              )}
            <path d={periodogramPath} fill="none" stroke="#10B981" strokeWidth={1.35} />
          </>
        )}

        {/* Unbinned Photometric Epochs */}
        {mode !== 'periodogram' &&
          series.map((pt, idx) => {
            const cx = mapX(pt.x);
            const cy = mapY(pt.y);
            const isHov = hoverIdx === idx;
            if (pt.isOutlier) {
              return (
                <g key={idx} stroke={isHov ? '#FDE047' : '#F43F5E'} strokeWidth={1.3}>
                  <line x1={cx - 3} y1={cy - 3} x2={cx + 3} y2={cy + 3} />
                  <line x1={cx - 3} y1={cy + 3} x2={cx + 3} y2={cy - 3} />
                </g>
              );
            }
            return (
              <g key={idx}>
                {/* Raw G Magnitude +/- 1 sigma error bars */}
                {mode === 'raw' && pt.err && pt.err > 0 && (
                  <line
                    x1={cx}
                    y1={Math.max(pad.top, mapY(pt.y - pt.err))}
                    x2={cx}
                    y2={Math.min(pad.top + mainH, mapY(pt.y + pt.err))}
                    stroke="#334155"
                    strokeWidth={1}
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={isHov ? 4.0 : mode === 'folded' && binnedFolded.length > 0 ? 2.0 : 2.5}
                  fill={isHov ? '#EAB308' : mode === 'folded' && binnedFolded.length > 0 ? '#64748B' : '#10B981'}
                  fillOpacity={isHov ? 1 : mode === 'folded' && binnedFolded.length > 0 ? 0.55 : 0.82}
                />
              </g>
            );
          })}

        {/* Phase-Binned Mean Points with +/- 1 sigma Error Bars (Folded View) */}
        {mode === 'folded' &&
          binnedFolded.map((b, idx) => {
            const cx = mapX(b.x);
            const cy = mapY(b.y);
            const yTop = Math.max(pad.top, mapY(b.y + b.err));
            const yBot = Math.min(pad.top + mainH, mapY(b.y - b.err));
            return (
              <g key={`bin-${idx}`}>
                <line x1={cx} y1={yTop} x2={cx} y2={yBot} stroke="#EAB308" strokeOpacity={0.7} strokeWidth={1.2} />
                <line x1={cx - 2.5} y1={yTop} x2={cx + 2.5} y2={yTop} stroke="#EAB308" strokeOpacity={0.7} strokeWidth={1} />
                <line x1={cx - 2.5} y1={yBot} x2={cx + 2.5} y2={yBot} stroke="#EAB308" strokeOpacity={0.7} strokeWidth={1} />
                <rect
                  x={cx - 2.6}
                  y={cy - 2.6}
                  width={5.2}
                  height={5.2}
                  transform={`rotate(45 ${cx} ${cy})`}
                  fill="#F8FAFC"
                  stroke="#EAB308"
                  strokeWidth={1.1}
                />
              </g>
            );
          })}

        {/* Trapezoid Transit Model Curve */}
        {modelPath && <path d={modelPath} fill="none" stroke="#10B981" strokeWidth={1.9} />}

        {/* Main 4-Sided ApJ Axis Frame */}
        <rect
          x={pad.left}
          y={pad.top}
          width={plotW}
          height={mainH}
          fill="none"
          stroke="#334155"
          strokeWidth={1.1}
        />

        {/* Integrated O - C Residual Sub-Panel (Phase-Folded Transit View) */}
        {hasTransitModel && (
          <g>
            <line
              x1={pad.left}
              y1={mapResidY(0)}
              x2={width - pad.right}
              y2={mapResidY(0)}
              stroke="#334155"
              strokeDasharray="3 3"
              strokeWidth={1}
            />
            {residuals.pts.map((rp, i) => (
              <circle
                key={`res-${i}`}
                cx={mapX(rp.x)}
                cy={Math.max(residTop + 2, Math.min(residTop + residH - 2, mapResidY(rp.residPpm)))}
                r={hoverIdx === i ? 3.2 : 1.7}
                fill={hoverIdx === i ? '#EAB308' : '#64748B'}
                fillOpacity={0.75}
              />
            ))}
            <rect
              x={pad.left}
              y={residTop}
              width={plotW}
              height={residH}
              fill="none"
              stroke="#334155"
              strokeWidth={1.1}
            />
            <text
              x={pad.left - 8}
              y={mapResidY(0) + 3}
              textAnchor="end"
              fill="#64748B"
              fontSize="9"
              fontFamily="JetBrains Mono, monospace"
            >
              0
            </text>
            <text
              x={15}
              y={residTop + residH / 2}
              textAnchor="middle"
              fill="#64748B"
              fontSize="9"
              fontFamily="JetBrains Mono, monospace"
              transform={`rotate(-90 15 ${residTop + residH / 2})`}
            >
              O−C (ppm)
            </text>
            <text
              x={width - pad.right + 7}
              y={residTop + 12}
              textAnchor="start"
              fill="#64748B"
              fontSize="8.5"
              fontFamily="JetBrains Mono, monospace"
            >
              +{Math.round(residuals.maxAbsPpm)}
            </text>
            <text
              x={width - pad.right + 7}
              y={residTop + residH - 4}
              textAnchor="start"
              fill="#64748B"
              fontSize="8.5"
              fontFamily="JetBrains Mono, monospace"
            >
              -{Math.round(residuals.maxAbsPpm)}
            </text>
          </g>
        )}

        {/* Calibrated Hairline Crosshair */}
        {hovered && (
          <>
            <line
              x1={mapX(hovered.x)}
              y1={pad.top}
              x2={mapX(hovered.x)}
              y2={hasTransitModel ? residTop + residH : pad.top + mainH}
              stroke="#475569"
              strokeWidth={1}
              strokeDasharray="2 2"
            />
            <line
              x1={pad.left}
              y1={mapY(hovered.y)}
              x2={width - pad.right}
              y2={mapY(hovered.y)}
              stroke="#475569"
              strokeWidth={1}
              strokeDasharray="2 2"
            />
          </>
        )}

        {/* Primary Axis Titles */}
        <text
          x={pad.left + plotW / 2}
          y={totalHeight - 8}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          {xLabel}
        </text>
        <text
          x={15}
          y={pad.top + mainH / 2}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
          transform={`rotate(-90 15 ${pad.top + mainH / 2})`}
        >
          {yLabel}
        </text>
        {(mode === 'folded' || mode === 'detrended') && (
          <text
            x={width - 12}
            y={pad.top + mainH / 2}
            textAnchor="middle"
            fill="#64748B"
            fontSize="9.5"
            fontFamily="JetBrains Mono, monospace"
            transform={`rotate(90 ${width - 12} ${pad.top + mainH / 2})`}
          >
            ΔF (ppm)
          </text>
        )}
      </svg>
    </div>
  );
};

// ============================================================================
// 2. Two-Panel ApJ Spectroscopy Figure (Normalized Flux + Residual Significance)
// ============================================================================

interface SpectrumPlotProps {
  points: SpectrumPoint[];
  analysis: SpectralAnalysisResult;
  titleLabel: string;
}

export const SpectrumPlot: React.FC<SpectrumPlotProps> = ({ points, analysis, titleLabel }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 840;
  const mainH = 190;
  const residH = 74;
  const panelGap = 8;
  const pad = { top: 22, right: 24, bottom: 38, left: 66 };
  const totalHeight = pad.top + mainH + panelGap + residH + pad.bottom;
  const plotW = width - pad.left - pad.right;

  const normalized = useMemo(() => {
    if (points.length === 0) return [];
    const peak = Math.max(...points.map((p) => Math.abs(p.flux)), 1e-22);
    return points.map((p, i) => ({
      nm: p.wavelengthNm,
      fluxNorm: p.flux / peak,
      errNorm: Math.min(0.25, Math.max(0, p.fluxError / peak)),
      modelNorm: analysis.continuumModel[i] ? analysis.continuumModel[i].modelFlux / peak : p.flux / peak,
      sigma: analysis.continuumModel[i]?.residualSigma ?? 0,
    }));
  }, [points, analysis]);

  if (normalized.length === 0) {
    return (
      <div className="flex h-[240px] items-center justify-center border border-[#1C2633] bg-[#06090E] font-mono text-xs text-slate-400">
        No {titleLabel} spectrum archived for this source.
      </div>
    );
  }

  const xMin = normalized[0].nm;
  const xMax = normalized[normalized.length - 1].nm;
  const yVals = normalized.map((n) => n.fluxNorm);
  const yMin = Math.min(...yVals, 0);
  const yMax = Math.max(...yVals, 1) * 1.12;
  const maxAbsSigma = Math.max(4.5, ...normalized.map((n) => Math.abs(n.sigma))) * 1.15;

  const mapX = (nm: number) => pad.left + ((nm - xMin) / Math.max(xMax - xMin, 1)) * plotW;
  const mapY = (v: number) => pad.top + (1 - (v - yMin) / Math.max(yMax - yMin, 0.05)) * mainH;
  const residTop = pad.top + mainH + panelGap;
  const mapSigY = (sig: number) => residTop + (0.5 - sig / (2 * maxAbsSigma)) * residH;

  const fluxPath = normalized
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.nm).toFixed(1)} ${mapY(p.fluxNorm).toFixed(1)}`)
    .join(' ');
  const modelPath = normalized
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.nm).toFixed(1)} ${mapY(p.modelNorm).toFixed(1)}`)
    .join(' ');
  const sigmaPath = normalized
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.nm).toFixed(1)} ${mapSigY(p.sigma).toFixed(1)}`)
    .join(' ');

  // +/- 1 sigma uncertainty ribbon polygon
  const errPoly =
    normalized.some((n) => n.errNorm > 0.002)
      ? [
          ...normalized.map((p) => `${mapX(p.nm).toFixed(1)},${mapY(Math.min(yMax, p.fluxNorm + p.errNorm)).toFixed(1)}`),
          ...normalized
            .slice()
            .reverse()
            .map((p) => `${mapX(p.nm).toFixed(1)},${mapY(Math.max(yMin, p.fluxNorm - p.errNorm)).toFixed(1)}`),
        ].join(' ')
      : '';

  const xTicks = computeNiceTicks(xMin, xMax, 6);
  const yTicks = computeNiceTicks(yMin, yMax, 4);
  const visibleRefLines = REFERENCE_SPECTRAL_LINES.filter((l) => l.nm >= xMin + 4 && l.nm <= xMax - 4);
  const hovered = hoverIdx !== null ? normalized[hoverIdx] : null;

  const handleMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    let bestI = 0;
    let bestD = Infinity;
    for (let i = 0; i < normalized.length; i++) {
      const d = Math.abs(mapX(normalized[i].nm) - svgX);
      if (d < bestD) {
        bestD = d;
        bestI = i;
      }
    }
    setHoverIdx(bestI);
  };

  return (
    <div className="relative border border-[#1C2633] bg-[#06090E]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#141D28] bg-[#090E14] px-3 py-1.5 font-mono text-[10px] text-slate-400">
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-emerald-400">━ Observed F_λ</span>
          <span className="text-slate-400">--- Continuum Fit</span>
          <span className="text-sky-400/80">┆ Rest Lines</span>
          <span className="text-amber-400">┆ Detected Anomaly</span>
        </div>

        <div className="tabular-nums text-slate-300">
          {hovered ? (
            <>
              <span>
                λ = <strong className="text-emerald-400">{hovered.nm.toFixed(1)} nm</strong>
              </span>
              <span className="mx-2 text-slate-600">·</span>
              <span>
                F/F_max = <strong className="text-slate-100">{hovered.fluxNorm.toFixed(4)}</strong>
              </span>
              <span className="mx-2 text-slate-600">·</span>
              <span>
                Residual ={' '}
                <strong className={Math.abs(hovered.sigma) >= 3 ? 'text-amber-400' : 'text-slate-300'}>
                  {hovered.sigma >= 0 ? '+' : ''}
                  {hovered.sigma.toFixed(2)}σ
                </strong>
              </span>
            </>
          ) : (
            <span className="text-slate-500">Hover spectrum for wavelength &amp; residual readout</span>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${totalHeight}`}
        className="w-full cursor-crosshair select-none"
        style={{ height: `${totalHeight}px` }}
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Y Grid & Ticks (Upper Flux Panel) */}
        {yTicks.map((val, i) => {
          const y = mapY(val);
          if (y < pad.top - 1 || y > pad.top + mainH + 1) return null;
          return (
            <g key={`sy-${i}`}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#111923" strokeWidth={1} />
              <line x1={pad.left} y1={y} x2={pad.left + 5} y2={y} stroke="#475569" strokeWidth={1} />
              <line x1={width - pad.right - 5} y1={y} x2={width - pad.right} y2={y} stroke="#475569" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* X Grid & Ticks */}
        {xTicks.map((val, i) => {
          const x = mapX(val);
          if (x < pad.left - 1 || x > width - pad.right + 1) return null;
          return (
            <g key={`sx-${i}`}>
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + mainH} stroke="#101821" strokeWidth={1} />
              <line x1={x} y1={residTop} x2={x} y2={residTop + residH} stroke="#101821" strokeWidth={1} />
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + 5} stroke="#475569" strokeWidth={1} />
              <line x1={x} y1={residTop + residH - 4} x2={x} y2={residTop + residH} stroke="#475569" strokeWidth={1} />
              <text
                x={x}
                y={residTop + residH + 16}
                textAnchor="middle"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(0)}
              </text>
            </g>
          );
        })}

        {/* Rest-Wavelength Reference Markers */}
        {visibleRefLines.map((rl, idx) => {
          const x = mapX(rl.nm);
          return (
            <g key={`ref-${rl.nm}`}>
              <line
                x1={x}
                y1={pad.top}
                x2={x}
                y2={pad.top + mainH}
                stroke="#38BDF8"
                strokeOpacity={0.22}
                strokeDasharray="2 3"
                strokeWidth={1}
              />
              <text
                x={x + 2}
                y={pad.top + mainH - 5 - (idx % 2) * 10}
                fill="#38BDF8"
                fillOpacity={0.62}
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {rl.label}
              </text>
            </g>
          );
        })}

        {/* Detected Spectral Anomalies */}
        {[...analysis.emissionLinesDetected, ...analysis.absorptionAnomalies].map((feat, idx) => (
          <g key={`feat-${idx}`}>
            <line
              x1={mapX(feat.wavelengthNm)}
              y1={pad.top}
              x2={mapX(feat.wavelengthNm)}
              y2={residTop + residH}
              stroke="#EAB308"
              strokeOpacity={0.75}
              strokeDasharray="3 2"
              strokeWidth={1}
            />
            <text
              x={mapX(feat.wavelengthNm) + 3}
              y={pad.top + 11 + (idx % 2) * 11}
              fill="#EAB308"
              fontSize="9"
              fontFamily="JetBrains Mono, monospace"
            >
              {feat.likelySpecies}
            </text>
          </g>
        ))}

        {/* +/- 1 sigma Flux Uncertainty Envelope */}
        {errPoly && <polygon points={errPoly} fill="#10B981" fillOpacity={0.14} />}

        {/* Continuum Model & Observed Flux */}
        <path d={modelPath} fill="none" stroke="#64748B" strokeDasharray="4 3" strokeWidth={1.2} />
        <path d={fluxPath} fill="none" stroke="#10B981" strokeWidth={1.55} />

        {/* Upper Frame */}
        <rect
          x={pad.left}
          y={pad.top}
          width={plotW}
          height={mainH}
          fill="none"
          stroke="#334155"
          strokeWidth={1.1}
        />

        {/* Lower Residual Significance Panel (Delta F / sigma) */}
        <line
          x1={pad.left}
          y1={mapSigY(0)}
          x2={width - pad.right}
          y2={mapSigY(0)}
          stroke="#334155"
          strokeWidth={1}
        />
        {[-3, 3].map((sig) => (
          <line
            key={`sig-${sig}`}
            x1={pad.left}
            y1={mapSigY(sig)}
            x2={width - pad.right}
            y2={mapSigY(sig)}
            stroke="#EAB308"
            strokeOpacity={0.32}
            strokeDasharray="3 3"
            strokeWidth={1}
          />
        ))}
        <path d={sigmaPath} fill="none" stroke="#94A3B8" strokeWidth={1.2} />
        <rect
          x={pad.left}
          y={residTop}
          width={plotW}
          height={residH}
          fill="none"
          stroke="#334155"
          strokeWidth={1.1}
        />

        {/* Residual Y Labels */}
        {[-3, 0, 3].map((s) => (
          <text
            key={`slbl-${s}`}
            x={pad.left - 8}
            y={mapSigY(s) + 3}
            textAnchor="end"
            fill={s === 0 ? '#94A3B8' : '#64748B'}
            fontSize="8.5"
            fontFamily="JetBrains Mono, monospace"
          >
            {s > 0 ? `+${s}σ` : `${s}σ`}
          </text>
        ))}

        {/* Hover Crosshair */}
        {hovered && (
          <>
            <line
              x1={mapX(hovered.nm)}
              y1={pad.top}
              x2={mapX(hovered.nm)}
              y2={residTop + residH}
              stroke="#475569"
              strokeDasharray="2 2"
              strokeWidth={1}
            />
            <circle cx={mapX(hovered.nm)} cy={mapY(hovered.fluxNorm)} r={3.5} fill="#EAB308" />
            <circle cx={mapX(hovered.nm)} cy={mapSigY(hovered.sigma)} r={3} fill="#EAB308" />
          </>
        )}

        {/* Axis Titles */}
        <text
          x={pad.left + plotW / 2}
          y={totalHeight - 8}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          Vacuum Wavelength λ (nm) — {titleLabel}
        </text>
        <text
          x={15}
          y={pad.top + mainH / 2}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10"
          fontFamily="Plus Jakarta Sans, sans-serif"
          transform={`rotate(-90 15 ${pad.top + mainH / 2})`}
        >
          Norm. Flux
        </text>
        <text
          x={15}
          y={residTop + residH / 2}
          textAnchor="middle"
          fill="#64748B"
          fontSize="9"
          fontFamily="JetBrains Mono, monospace"
          transform={`rotate(-90 15 ${residTop + residH / 2})`}
        >
          ΔF / σ
        </text>
      </svg>
    </div>
  );
};

// ============================================================================
// 3. Publication-Grade Neural Convergence & Generalization Loss Curve
// ============================================================================

interface LossCurvePlotProps {
  history: Array<{ epoch: number; trainLoss: number; valLoss: number }>;
}

export const LossCurvePlot: React.FC<LossCurvePlotProps> = ({ history }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 680;
  const height = 225;
  const pad = { top: 18, right: 20, bottom: 38, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  if (history.length < 2) {
    return (
      <div className="flex h-[225px] items-center justify-center border border-[#1C2633] bg-[#06090E] font-mono text-xs text-slate-400">
        Train a neural classifier to inspect training and validation cross-entropy convergence.
      </div>
    );
  }

  const maxEpoch = history[history.length - 1].epoch;
  const maxLoss = Math.max(...history.flatMap((h) => [h.trainLoss, h.valLoss]), 0.4) * 1.1;

  // Locate best validation epoch (minimum valLoss)
  let bestIdx = 0;
  for (let i = 1; i < history.length; i++) {
    if (history[i].valLoss < history[bestIdx].valLoss) bestIdx = i;
  }
  const bestPt = history[bestIdx];

  const mapX = (ep: number) => pad.left + ((ep - history[0].epoch) / Math.max(1, maxEpoch - history[0].epoch)) * plotW;
  const mapY = (loss: number) => pad.top + (1 - loss / maxLoss) * plotH;

  const yTicks = computeNiceTicks(0, maxLoss, 5);
  const xTicks = computeNiceTicks(history[0].epoch, maxEpoch, 6);

  const trainPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${mapX(h.epoch).toFixed(1)} ${mapY(h.trainLoss).toFixed(1)}`)
    .join(' ');
  const valPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${mapX(h.epoch).toFixed(1)} ${mapY(h.valLoss).toFixed(1)}`)
    .join(' ');

  const hovered = hoverIdx !== null ? history[hoverIdx] : null;

  const handleMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    let bestI = 0;
    let bestD = Infinity;
    for (let i = 0; i < history.length; i++) {
      const d = Math.abs(mapX(history[i].epoch) - svgX);
      if (d < bestD) {
        bestD = d;
        bestI = i;
      }
    }
    setHoverIdx(bestI);
  };

  return (
    <div className="border border-[#1C2633] bg-[#06090E]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#141D28] bg-[#090E14] px-3 py-1.5 font-mono text-[10px] text-slate-400">
        <div className="flex items-center gap-3">
          <span className="text-emerald-400">━ Train BCE</span>
          <span className="text-amber-400">--- Val BCE</span>
          <span className="text-sky-400">┆ Best Val (ep {bestPt.epoch}: {bestPt.valLoss.toFixed(3)})</span>
        </div>
        <div className="tabular-nums text-slate-300">
          {hovered ? (
            <>
              <span>Ep {hovered.epoch}</span>
              <span className="mx-1.5 text-slate-600">·</span>
              <span className="text-emerald-400">Train {hovered.trainLoss.toFixed(4)}</span>
              <span className="mx-1.5 text-slate-600">·</span>
              <span className="text-amber-400">Val {hovered.valLoss.toFixed(4)}</span>
            </>
          ) : (
            <span className="text-slate-500">Binary Cross-Entropy Convergence</span>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-[225px] w-full cursor-crosshair select-none"
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {yTicks.map((val, i) => {
          const y = mapY(val);
          if (y < pad.top - 1 || y > pad.top + plotH + 1) return null;
          return (
            <g key={`ly-${i}`}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#111923" strokeWidth={1} />
              <line x1={pad.left} y1={y} x2={pad.left + 4} y2={y} stroke="#475569" strokeWidth={1} />
              <line x1={width - pad.right - 4} y1={y} x2={width - pad.right} y2={y} stroke="#475569" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {xTicks.map((val, i) => {
          const x = mapX(val);
          if (x < pad.left - 1 || x > width - pad.right + 1) return null;
          return (
            <g key={`lx-${i}`}>
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + plotH} stroke="#101821" strokeWidth={1} />
              <line x1={x} y1={pad.top + plotH - 4} x2={x} y2={pad.top + plotH} stroke="#475569" strokeWidth={1} />
              <text
                x={x}
                y={pad.top + plotH + 15}
                textAnchor="middle"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {Math.round(val)}
              </text>
            </g>
          );
        })}

        {/* Best Validation Epoch Vertical Marker */}
        <line
          x1={mapX(bestPt.epoch)}
          y1={pad.top}
          x2={mapX(bestPt.epoch)}
          y2={pad.top + plotH}
          stroke="#38BDF8"
          strokeOpacity={0.45}
          strokeDasharray="3 3"
          strokeWidth={1}
        />

        <path d={trainPath} fill="none" stroke="#10B981" strokeWidth={1.7} />
        <path d={valPath} fill="none" stroke="#EAB308" strokeDasharray="4 3" strokeWidth={1.6} />

        {hovered && (
          <>
            <line
              x1={mapX(hovered.epoch)}
              y1={pad.top}
              x2={mapX(hovered.epoch)}
              y2={pad.top + plotH}
              stroke="#475569"
              strokeDasharray="2 2"
              strokeWidth={1}
            />
            <circle cx={mapX(hovered.epoch)} cy={mapY(hovered.trainLoss)} r={3} fill="#10B981" />
            <circle cx={mapX(hovered.epoch)} cy={mapY(hovered.valLoss)} r={3} fill="#EAB308" />
          </>
        )}

        {/* 4-Sided Scientific Plot Frame */}
        <rect
          x={pad.left}
          y={pad.top}
          width={plotW}
          height={plotH}
          fill="none"
          stroke="#334155"
          strokeWidth={1.1}
        />

        <text
          x={pad.left + plotW / 2}
          y={height - 7}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          Training Epoch
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10"
          fontFamily="Plus Jakarta Sans, sans-serif"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
        >
          BCE Loss
        </text>
      </svg>
    </div>
  );
};

// ============================================================================
// 4. Keplerian Radial Velocity & Orbital Separation Phase Plot (NSS / Dynamic)
// ============================================================================

interface KeplerianRvPlotProps {
  detail: CandidateDetail;
}

export const KeplerianRvPlot: React.FC<KeplerianRvPlotProps> = ({ detail }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 840;
  const mainH = 220;
  const sepH = 74;
  const panelGap = 8;
  const pad = { top: 24, right: 64, bottom: 40, left: 68 };
  const totalHeight = pad.top + mainH + panelGap + sepH + pad.bottom;
  const plotW = width - pad.left - pad.right;

  const model = useMemo(() => {
    const star = detail.star;
    const nss = star.nssOrbit;
    const dist = computeDistanceTelemetry(star.parallaxMas, star.parallaxErrorMas, star.distancePc);
    const periodDays = detail.dsp.physicalEstimates.orbitalPeriodDays ?? nss?.periodDays ?? null;
    const ecc = Math.min(0.92, Math.max(0, nss?.eccentricity ?? 0));
    const gamma = star.radialVelocityKmS ?? 0;

    const feas = computeFollowUpFeasibility({
      ra: star.ra,
      dec: star.dec,
      photGMeanMag: star.photGMeanMag,
      distancePc: dist.distancePc,
      hostMassSolar: star.massSolar,
      primaryClass: detail.primaryClass,
      periodDays,
      semiMajorAxisAu: detail.dsp.physicalEstimates.semiMajorAxisAu,
      eccentricity: nss?.eccentricity ?? null,
      transitDepthPpm: detail.dsp.blsDepthPpm,
      planetRadiusEarth: detail.dsp.physicalEstimates.planetRadiusEarth,
      companionMinMassSolar: detail.dsp.physicalEstimates.companionMinMassSolar,
      measuredRvSemiAmpKmS: nss?.semiAmplitudeKmS ?? null,
    });

    const k1KmS = feas.rvSemiAmpMs !== null ? feas.rvSemiAmpMs / 1000 : null;
    const aAu =
      detail.dsp.physicalEstimates.semiMajorAxisAu ??
      (periodDays && periodDays > 0
        ? Math.cbrt(
            Math.max(0.15, (star.massSolar ?? 1.0) + (detail.dsp.physicalEstimates.companionMinMassSolar ?? 0)) *
              Math.pow(periodDays / 365.25, 2)
          )
        : null);

    let omegaRad = Math.PI / 3;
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

    if (!periodDays || !k1KmS || k1KmS <= 0) return null;

    const samples: Array<{ phase: number; rv: number; deltaRv: number; rAu: number }> = [];
    const steps = 160;
    for (let i = 0; i <= steps; i++) {
      const phase = i / steps;
      const M = phase * 2 * Math.PI;
      let E = M;
      for (let it = 0; it < 7; it++) {
        E = E - (E - ecc * Math.sin(E) - M) / Math.max(1e-6, 1 - ecc * Math.cos(E));
      }
      const nu = 2 * Math.atan2(Math.sqrt(1 + ecc) * Math.sin(E / 2), Math.sqrt(1 - ecc) * Math.cos(E / 2));
      const deltaRv = k1KmS * (Math.cos(nu + omegaRad) + ecc * Math.cos(omegaRad));
      const rAu = (aAu ?? 1.0) * (1 - ecc * Math.cos(E));
      samples.push({ phase, rv: gamma + deltaRv, deltaRv, rAu });
    }

    const rvs = samples.map((s) => s.rv);
    const rvMin = Math.min(...rvs);
    const rvMax = Math.max(...rvs);
    const rvSpan = Math.max(0.02, rvMax - rvMin);
    const rMin = Math.min(...samples.map((s) => s.rAu));
    const rMax = Math.max(...samples.map((s) => s.rAu));
    const rSpan = Math.max(rMax * 0.12, rMax - rMin);

    return {
      periodDays,
      ecc,
      gamma,
      k1KmS,
      rvSource: feas.rvSource,
      aAu: aAu ?? 1.0,
      omegaDeg: ((omegaRad * 180) / Math.PI + 360) % 360,
      samples,
      yMin: rvMin - rvSpan * 0.16,
      yMax: rvMax + rvSpan * 0.18,
      rYMin: Math.max(0, rMin - rSpan * 0.18),
      rYMax: rMax + rSpan * 0.2,
    };
  }, [detail]);

  if (!model) {
    return <GaiaHrCmdPlot detail={detail} />;
  }

  const mapX = (ph: number) => pad.left + ph * plotW;
  const mapY = (rv: number) => pad.top + (1 - (rv - model.yMin) / Math.max(1e-6, model.yMax - model.yMin)) * mainH;
  const sepTop = pad.top + mainH + panelGap;
  const mapSepY = (r: number) =>
    sepTop + (1 - (r - model.rYMin) / Math.max(1e-6, model.rYMax - model.rYMin)) * sepH;

  const rvPath = model.samples
    .map((s, i) => `${i === 0 ? 'M' : 'L'} ${mapX(s.phase).toFixed(1)} ${mapY(s.rv).toFixed(1)}`)
    .join(' ');
  const sepPath = model.samples
    .map((s, i) => `${i === 0 ? 'M' : 'L'} ${mapX(s.phase).toFixed(1)} ${mapSepY(s.rAu).toFixed(1)}`)
    .join(' ');

  const yTicks = computeNiceTicks(model.yMin, model.yMax, 5);
  const xTicks = [0, 0.25, 0.5, 0.75, 1.0];
  const yDigits = model.k1KmS >= 1 ? 1 : 3;
  const hovered = hoverIdx !== null ? model.samples[hoverIdx] : null;

  const handleMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    const ph = Math.max(0, Math.min(1, (svgX - pad.left) / plotW));
    setHoverIdx(Math.round(ph * (model.samples.length - 1)));
  };

  return (
    <div className="relative border border-[#1C2633] bg-[#06090E]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#141D28] bg-[#090E14] px-3 py-1.5 font-mono text-[10px] text-slate-400">
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-sky-400">
            ━ Keplerian RV ({model.rvSource === 'measured_nss' ? 'Gaia NSS Solution' : 'Keplerian Reflex'})
          </span>
          <span className="text-slate-400">--- γ = {model.gamma.toFixed(1)} km/s</span>
          <span className="text-amber-400">
            K₁ = {model.k1KmS >= 0.5 ? `${model.k1KmS.toFixed(2)} km/s` : `${(model.k1KmS * 1000).toFixed(1)} m/s`}
          </span>
          <span className="text-emerald-400">
            P = {model.periodDays.toFixed(3)} d · e = {model.ecc.toFixed(3)}
          </span>
        </div>

        <div className="tabular-nums text-slate-300">
          {hovered ? (
            <>
              <span>
                φ = <strong className="text-sky-400">{hovered.phase.toFixed(3)}</strong>
              </span>
              <span className="mx-1.5 text-slate-600">·</span>
              <span>
                RV = <strong className="text-amber-300">{hovered.rv.toFixed(yDigits)} km/s</strong>
              </span>
              <span className="mx-1.5 text-slate-600">·</span>
              <span>
                r(φ) = <strong className="text-emerald-400">{hovered.rAu.toFixed(3)} AU</strong>
              </span>
            </>
          ) : (
            <span className="text-slate-500">Hover orbital phase for RV &amp; separation readout</span>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${totalHeight}`}
        className="w-full cursor-crosshair select-none"
        style={{ height: `${totalHeight}px` }}
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {yTicks.map((val, i) => {
          const y = mapY(val);
          if (y < pad.top - 1 || y > pad.top + mainH + 1) return null;
          return (
            <g key={`rvy-${i}`}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#111923" strokeWidth={1} />
              <line x1={pad.left} y1={y} x2={pad.left + 5} y2={y} stroke="#475569" strokeWidth={1} />
              <line x1={width - pad.right - 5} y1={y} x2={width - pad.right} y2={y} stroke="#475569" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(yDigits)}
              </text>
              <text
                x={width - pad.right + 7}
                y={y + 3.5}
                textAnchor="start"
                fill="#64748B"
                fontSize="8.8"
                fontFamily="JetBrains Mono, monospace"
              >
                {val - model.gamma >= 0 ? '+' : ''}
                {(val - model.gamma).toFixed(yDigits)}
              </text>
            </g>
          );
        })}

        {xTicks.map((val, i) => {
          const x = mapX(val);
          return (
            <g key={`rvx-${i}`}>
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + mainH} stroke="#101821" strokeWidth={1} />
              <line x1={x} y1={sepTop} x2={x} y2={sepTop + sepH} stroke="#101821" strokeWidth={1} />
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + 5} stroke="#475569" strokeWidth={1} />
              <line x1={x} y1={sepTop + sepH - 4} x2={x} y2={sepTop + sepH} stroke="#475569" strokeWidth={1} />
              <text
                x={x}
                y={sepTop + sepH + 16}
                textAnchor="middle"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* Systemic velocity line */}
        {model.gamma >= model.yMin && model.gamma <= model.yMax && (
          <line
            x1={pad.left}
            y1={mapY(model.gamma)}
            x2={width - pad.right}
            y2={mapY(model.gamma)}
            stroke="#475569"
            strokeDasharray="4 4"
            strokeWidth={1}
          />
        )}

        {/* Periastron & Apastron markers */}
        <line
          x1={mapX(0.5)}
          y1={pad.top}
          x2={mapX(0.5)}
          y2={sepTop + sepH}
          stroke="#EAB308"
          strokeOpacity={0.28}
          strokeDasharray="3 3"
          strokeWidth={1}
        />
        <text x={mapX(0.015)} y={pad.top + 12} fill="#EAB308" fontSize="8.5" fontFamily="JetBrains Mono, monospace">
          Periastron (q = {(model.aAu * (1 - model.ecc)).toFixed(2)} AU)
        </text>
        <text x={mapX(0.5) + 5} y={pad.top + 12} fill="#94A3B8" fontSize="8.5" fontFamily="JetBrains Mono, monospace">
          Apastron (Q = {(model.aAu * (1 + model.ecc)).toFixed(2)} AU)
        </text>

        {/* Main RV Curve */}
        <path d={rvPath} fill="none" stroke="#38BDF8" strokeWidth={2.0} />
        <rect x={pad.left} y={pad.top} width={plotW} height={mainH} fill="none" stroke="#334155" strokeWidth={1.1} />

        {/* Lower Panel: Orbital Separation r(phi) */}
        <path d={sepPath} fill="none" stroke="#10B981" strokeWidth={1.6} />
        <rect x={pad.left} y={sepTop} width={plotW} height={sepH} fill="none" stroke="#334155" strokeWidth={1.1} />
        <text
          x={pad.left - 8}
          y={sepTop + 12}
          textAnchor="end"
          fill="#64748B"
          fontSize="8.5"
          fontFamily="JetBrains Mono, monospace"
        >
          {model.rYMax.toFixed(2)}
        </text>
        <text
          x={pad.left - 8}
          y={sepTop + sepH - 3}
          textAnchor="end"
          fill="#64748B"
          fontSize="8.5"
          fontFamily="JetBrains Mono, monospace"
        >
          {model.rYMin.toFixed(2)}
        </text>

        {hovered && (
          <>
            <line
              x1={mapX(hovered.phase)}
              y1={pad.top}
              x2={mapX(hovered.phase)}
              y2={sepTop + sepH}
              stroke="#64748B"
              strokeDasharray="2 2"
              strokeWidth={1}
            />
            <circle cx={mapX(hovered.phase)} cy={mapY(hovered.rv)} r={4} fill="#EAB308" />
            <circle cx={mapX(hovered.phase)} cy={mapSepY(hovered.rAu)} r={3.2} fill="#10B981" />
          </>
        )}

        <text
          x={pad.left + plotW / 2}
          y={totalHeight - 8}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          Orbital Phase from Periastron φ (P = {model.periodDays.toFixed(4)} d, ω = {model.omegaDeg.toFixed(0)}°)
        </text>
        <text
          x={15}
          y={pad.top + mainH / 2}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
          transform={`rotate(-90 15 ${pad.top + mainH / 2})`}
        >
          Radial Velocity (km/s)
        </text>
        <text
          x={15}
          y={sepTop + sepH / 2}
          textAnchor="middle"
          fill="#64748B"
          fontSize="9"
          fontFamily="JetBrains Mono, monospace"
          transform={`rotate(-90 15 ${sepTop + sepH / 2})`}
        >
          r (AU)
        </text>
        <text
          x={width - 12}
          y={pad.top + mainH / 2}
          textAnchor="middle"
          fill="#64748B"
          fontSize="9.5"
          fontFamily="JetBrains Mono, monospace"
          transform={`rotate(90 ${width - 12} ${pad.top + mainH / 2})`}
        >
          ΔRV (km/s)
        </text>
      </svg>
    </div>
  );
};

// ============================================================================
// 5. Gaia Hertzsprung-Russell / Color-Magnitude Diagram (M_G vs BP - RP)
// ============================================================================

// Empirical Gaia DR3/DR4 evolutionary tracks in (BP-RP, M_G)
const GAIA_MAIN_SEQUENCE: Array<[number, number]> = [
  [-0.3, -2.0],
  [0.0, 0.7],
  [0.35, 2.2],
  [0.65, 3.6],
  [0.82, 4.65], // Solar G2V
  [1.05, 5.75],
  [1.35, 6.85],
  [1.85, 8.6],
  [2.4, 10.6],
  [3.0, 12.6],
  [3.6, 14.5],
];

const GAIA_GIANT_BRANCH: Array<[number, number]> = [
  [0.95, 3.3],
  [1.15, 2.1],
  [1.25, 0.55], // Red Clump
  [1.45, -0.35],
  [1.75, -1.2],
  [2.25, -2.0],
  [2.85, -2.4],
];

const GAIA_WD_SEQUENCE: Array<[number, number]> = [
  [-0.35, 9.8],
  [0.0, 11.4],
  [0.45, 13.0],
  [0.95, 14.7],
  [1.35, 15.8],
];

interface HrStarPoint {
  label: string;
  bpRp: number;
  absG: number;
  gMag: number | null;
  teffK: number | null;
  isHost: boolean;
  isEstimated: boolean;
  color: string;
}

interface GaiaHrCmdPlotProps {
  detail: CandidateDetail;
}

export const GaiaHrCmdPlot: React.FC<GaiaHrCmdPlotProps> = ({ detail }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 840;
  const height = 340;
  const pad = { top: 34, right: 28, bottom: 42, left: 66 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const stars = useMemo<HrStarPoint[]>(() => {
    const s = detail.star;
    const dist = computeDistanceTelemetry(s.parallaxMas, s.parallaxErrorMas, s.distancePc);
    const out: HrStarPoint[] = [];

    const hostBpRp =
      s.bpRp ??
      (s.teffK !== null && s.teffK > 0 ? Math.max(-0.3, Math.min(3.8, (5600 / s.teffK - 0.62) / 0.36)) : 0.82);
    const absGDirect = computeAbsoluteMagG(s.photGMeanMag, dist.distancePc);
    const hostAbsG =
      absGDirect ??
      (s.luminositySolar && s.luminositySolar > 0
        ? 4.68 - 2.5 * Math.log10(s.luminositySolar)
        : 4.65);

    const spec = detail.spectralType ?? deriveSpectralType(s.teffK, s.logg, s.bpRp) ?? 'Host';
    out.push({
      label: `Host A (${spec})`,
      bpRp: Math.max(-0.45, Math.min(4.0, hostBpRp)),
      absG: Math.max(-3.8, Math.min(16.2, hostAbsG)),
      gMag: s.photGMeanMag,
      teffK: s.teffK,
      isHost: true,
      isEstimated: s.bpRp === null || absGDirect === null,
      color: '#10B981',
    });

    const letters = ['B', 'C', 'D', 'E', 'F', 'G', 'H'];
    const comps = (detail.dsp.multipleSystem?.resolvedCompanions ?? []).filter(
      (c) => c.componentType !== 'compact_remnant' && (c.bpRp !== null || c.teffK !== null) && c.photGMeanMag !== null
    );
    comps.slice(0, 7).forEach((c, idx) => {
      const cBpRp =
        c.bpRp ??
        (c.teffK !== null && c.teffK > 0 ? Math.max(-0.3, Math.min(3.8, (5600 / c.teffK - 0.62) / 0.36)) : null);
      const cAbsG = computeAbsoluteMagG(c.photGMeanMag, dist.distancePc);
      if (cBpRp === null || cAbsG === null) return;
      out.push({
        label: `Comp ${letters[idx] ?? idx + 2}`,
        bpRp: Math.max(-0.45, Math.min(4.0, cBpRp)),
        absG: Math.max(-3.8, Math.min(16.2, cAbsG)),
        gMag: c.photGMeanMag,
        teffK: c.teffK,
        isHost: false,
        isEstimated: c.bpRp === null,
        color: '#F59E0B',
      });
    });

    return out;
  }, [detail]);

  const xMin = -0.5;
  const xMax = 4.0;
  const yMin = -3.8; // Brighter (top)
  const yMax = 16.5; // Fainter (bottom)

  const mapX = (c: number) => pad.left + ((c - xMin) / (xMax - xMin)) * plotW;
  const mapY = (mg: number) => pad.top + ((mg - yMin) / (yMax - yMin)) * plotH;

  const trackPath = (pts: Array<[number, number]>, dy = 0) =>
    pts.map(([cx, cy], i) => `${i === 0 ? 'M' : 'L'} ${mapX(cx).toFixed(1)} ${mapY(cy + dy).toFixed(1)}`).join(' ');

  // Main-sequence shaded ribbon (+-0.45 mag)
  const msRibbon = [
    ...GAIA_MAIN_SEQUENCE.map(([cx, cy]) => `${mapX(cx).toFixed(1)},${mapY(cy - 0.45).toFixed(1)}`),
    ...GAIA_MAIN_SEQUENCE
      .slice()
      .reverse()
      .map(([cx, cy]) => `${mapX(cx).toFixed(1)},${mapY(cy + 0.45).toFixed(1)}`),
  ].join(' ');

  const xTicks = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
  const yTicks = [-2, 0, 2, 4, 6, 8, 10, 12, 14, 16];
  const spectralTopTicks: Array<[number, string]> = [
    [-0.2, 'O/B'],
    [0.1, 'A'],
    [0.52, 'F'],
    [0.82, 'G'],
    [1.3, 'K'],
    [2.5, 'M'],
  ];

  const hovered = hoverIdx !== null ? stars[hoverIdx] : stars[0];

  const handleMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    const svgY = ((e.clientY - rect.top) / rect.height) * height;
    let bestI = 0;
    let bestD = Infinity;
    stars.forEach((st, idx) => {
      const d = Math.hypot(mapX(st.bpRp) - svgX, mapY(st.absG) - svgY);
      if (d < bestD) {
        bestD = d;
        bestI = idx;
      }
    });
    setHoverIdx(bestD < 70 ? bestI : null);
  };

  return (
    <div className="relative border border-[#1C2633] bg-[#06090E]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#141D28] bg-[#090E14] px-3 py-1.5 font-mono text-[10px] text-slate-400">
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-emerald-400">● Host Star (Gaia CMD)</span>
          {stars.length > 1 && <span className="text-amber-400">◆ Co-Moving Companions ({stars.length - 1})</span>}
          <span className="text-slate-400">━ Main Sequence</span>
          <span className="text-sky-400/80">--- Equal-Mass Binary (+0.75 mag)</span>
        </div>
        <div className="tabular-nums text-slate-300">
          {hovered && (
            <>
              <strong className={hovered.isHost ? 'text-emerald-400' : 'text-amber-300'}>{hovered.label}</strong>
              <span className="mx-1.5 text-slate-600">·</span>
              <span>BP−RP = {hovered.bpRp.toFixed(3)}</span>
              <span className="mx-1.5 text-slate-600">·</span>
              <span>M_G = {hovered.absG.toFixed(2)} mag</span>
              {hovered.teffK && (
                <>
                  <span className="mx-1.5 text-slate-600">·</span>
                  <span>Teff {Math.round(hovered.teffK)} K</span>
                </>
              )}
            </>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full cursor-crosshair select-none"
        style={{ height: `${height}px` }}
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Grid & Ticks */}
        {yTicks.map((mg) => {
          const y = mapY(mg);
          return (
            <g key={`hry-${mg}`}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#111923" strokeWidth={1} />
              <line x1={pad.left} y1={y} x2={pad.left + 5} y2={y} stroke="#475569" strokeWidth={1} />
              <line x1={width - pad.right - 5} y1={y} x2={width - pad.right} y2={y} stroke="#475569" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {mg}
              </text>
            </g>
          );
        })}

        {xTicks.map((c) => {
          const x = mapX(c);
          return (
            <g key={`hrx-${c}`}>
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + plotH} stroke="#101821" strokeWidth={1} />
              <line x1={x} y1={pad.top + plotH - 5} x2={x} y2={pad.top + plotH} stroke="#475569" strokeWidth={1} />
              <text
                x={x}
                y={pad.top + plotH + 16}
                textAnchor="middle"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {c.toFixed(1)}
              </text>
            </g>
          );
        })}

        {/* Top Spectral Type Reference Axis */}
        {spectralTopTicks.map(([c, sp]) => (
          <g key={`sp-${sp}`}>
            <line x1={mapX(c)} y1={pad.top} x2={mapX(c)} y2={pad.top + 5} stroke="#64748B" strokeWidth={1} />
            <text
              x={mapX(c)}
              y={pad.top - 7}
              textAnchor="middle"
              fill="#94A3B8"
              fontSize="9"
              fontFamily="JetBrains Mono, monospace"
            >
              {sp}
            </text>
          </g>
        ))}

        {/* Evolutionary Loci */}
        <polygon points={msRibbon} fill="#64748B" fillOpacity={0.14} />
        <path d={trackPath(GAIA_MAIN_SEQUENCE)} fill="none" stroke="#94A3B8" strokeOpacity={0.6} strokeWidth={1.3} />
        <path
          d={trackPath(GAIA_MAIN_SEQUENCE, -0.75)}
          fill="none"
          stroke="#38BDF8"
          strokeOpacity={0.42}
          strokeDasharray="4 3"
          strokeWidth={1.1}
        />
        <path d={trackPath(GAIA_GIANT_BRANCH)} fill="none" stroke="#F97316" strokeOpacity={0.55} strokeWidth={1.4} />
        <path
          d={trackPath(GAIA_WD_SEQUENCE)}
          fill="none"
          stroke="#A78BFA"
          strokeOpacity={0.55}
          strokeDasharray="3 3"
          strokeWidth={1.3}
        />

        {/* Track Region Labels */}
        <text x={mapX(1.95)} y={mapY(-2.05)} fill="#FB923C" fillOpacity={0.8} fontSize="9" fontFamily="JetBrains Mono, monospace">
          Red Giant Branch
        </text>
        <text x={mapX(2.65)} y={mapY(12.2)} fill="#94A3B8" fillOpacity={0.85} fontSize="9" fontFamily="JetBrains Mono, monospace">
          Main Sequence
        </text>
        <text x={mapX(0.1)} y={mapY(14.5)} fill="#C4B5FD" fillOpacity={0.8} fontSize="9" fontFamily="JetBrains Mono, monospace">
          White Dwarfs
        </text>

        {/* Sun reference marker */}
        <g>
          <circle cx={mapX(0.82)} cy={mapY(4.65)} r={3} fill="none" stroke="#EAB308" strokeOpacity={0.65} strokeWidth={1} />
          <circle cx={mapX(0.82)} cy={mapY(4.65)} r={0.8} fill="#EAB308" fillOpacity={0.8} />
          <text x={mapX(0.82) + 5} y={mapY(4.65) + 3} fill="#EAB308" fillOpacity={0.6} fontSize="8" fontFamily="JetBrains Mono, monospace">
            Sun
          </text>
        </g>

        {/* Plotted System Stars (Companions then Host on top) */}
        {stars
          .slice()
          .reverse()
          .map((st) => {
            const cx = mapX(st.bpRp);
            const cy = mapY(st.absG);
            const isSelected = hovered?.label === st.label;
            return (
              <g key={st.label}>
                {st.isHost && (
                  <>
                    <line x1={pad.left} y1={cy} x2={width - pad.right} y2={cy} stroke="#10B981" strokeOpacity={0.2} strokeDasharray="2 3" />
                    <line x1={cx} y1={pad.top} x2={cx} y2={pad.top + plotH} stroke="#10B981" strokeOpacity={0.2} strokeDasharray="2 3" />
                    <circle cx={cx} cy={cy} r={11} fill="#10B981" fillOpacity={0.18} />
                  </>
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={st.isHost ? 5.5 : isSelected ? 4.8 : 4}
                  fill={st.color}
                  stroke="#F8FAFC"
                  strokeWidth={st.isHost ? 1.5 : 1}
                />
                <text
                  x={cx + (cx > width - 170 ? -8 : 9)}
                  y={cy + (st.isHost ? -7 : 4)}
                  textAnchor={cx > width - 170 ? 'end' : 'start'}
                  fill={st.isHost ? '#34D399' : '#FBBF24'}
                  fontSize={st.isHost ? '10' : '9'}
                  fontWeight={st.isHost ? '600' : '500'}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {st.label}
                </text>
              </g>
            );
          })}

        <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="none" stroke="#334155" strokeWidth={1.1} />

        <text
          x={pad.left + plotW / 2}
          y={height - 8}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          Gaia Color Index G_BP − G_RP (mag, blue ← → red)
        </text>
        <text
          x={15}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
          transform={`rotate(-90 15 ${pad.top + plotH / 2})`}
        >
          Absolute Magnitude M_G (brighter ↑)
        </text>
      </svg>
    </div>
  );
};

// ============================================================================
// 6. Multi-Band Spectral Energy Distribution (Gaia + TIC + AllWISE vs Planck)
// ============================================================================

interface SedBandPoint {
  band: string;
  source: 'Gaia' | 'TIC/2MASS' | 'AllWISE';
  lambdaUm: number;
  mag: number;
  logNuFnu: number; // relative log10(lambda * F_lambda) in W/m^2
  color: string;
}

// Effective wavelengths (um) and Vega zero-point flux F_lambda0 (W m^-2 um^-1)
const BAND_CALIBRATION: Record<string, { lambdaUm: number; zpF: number }> = {
  BP: { lambdaUm: 0.505, zpF: 4.08e-8 },
  V: { lambdaUm: 0.551, zpF: 3.63e-8 },
  G: { lambdaUm: 0.623, zpF: 2.50e-8 },
  RP: { lambdaUm: 0.773, zpF: 1.27e-8 },
  T: { lambdaUm: 0.786, zpF: 1.33e-8 },
  J: { lambdaUm: 1.235, zpF: 3.13e-9 },
  H: { lambdaUm: 1.662, zpF: 1.13e-9 },
  K: { lambdaUm: 2.159, zpF: 4.28e-10 },
  W1: { lambdaUm: 3.353, zpF: 8.18e-11 },
  W2: { lambdaUm: 4.603, zpF: 2.42e-11 },
  W3: { lambdaUm: 11.56, zpF: 6.52e-13 },
  W4: { lambdaUm: 22.09, zpF: 5.09e-14 },
};

function magToLogLambdaFLambda(band: string, mag: number): number {
  const cal = BAND_CALIBRATION[band];
  const fLam = cal.zpF * Math.pow(10, -0.4 * mag);
  return Math.log10(Math.max(1e-30, cal.lambdaUm * fLam));
}

function planckLogLambdaFLambda(lambdaUm: number, teffK: number): number {
  // Proportional to lambda^-4 / (exp(hc / lambda k T) - 1)
  const x = 14387.77 / Math.max(100, lambdaUm * teffK);
  const denom = x > 80 ? Math.exp(80) : Math.max(1e-12, Math.exp(x) - 1);
  return Math.log10(Math.pow(lambdaUm, -4) / denom);
}

interface PhotometricSedPlotProps {
  detail: CandidateDetail;
  obsCheck?: ObservatoryCrossCheckResult | null;
}

export const PhotometricSedPlot: React.FC<PhotometricSedPlotProps> = ({ detail, obsCheck }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 840;
  const height = 315;
  const pad = { top: 24, right: 28, bottom: 42, left: 68 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const { points, bbCurve, teffUsed, xMin, xMax, yMin, yMax } = useMemo(() => {
    const s = detail.star;
    const pts: SedBandPoint[] = [];
    const pushBand = (band: string, source: SedBandPoint['source'], mag: number | null | undefined, color: string) => {
      if (mag === null || mag === undefined || !Number.isFinite(mag)) return;
      const cal = BAND_CALIBRATION[band];
      if (!cal) return;
      pts.push({
        band,
        source,
        lambdaUm: cal.lambdaUm,
        mag,
        logNuFnu: magToLogLambdaFLambda(band, mag),
        color,
      });
    };

    // Real Gaia G + BP/RP photometric bands
    if (s.photGMeanMag !== null) {
      pushBand('G', 'Gaia', s.photGMeanMag, '#10B981');
      if (s.bpRp !== null) {
        // Empirical Gaia DR3 relation: BP - G ~ 0.45 * (BP - RP), G - RP ~ 0.55 * (BP - RP)
        pushBand('BP', 'Gaia', s.photGMeanMag + 0.45 * s.bpRp, '#38BDF8');
        pushBand('RP', 'Gaia', s.photGMeanMag - 0.55 * s.bpRp, '#FB7185');
      }
    }

    // Real TIC / 2MASS bands when observatory cross-check has been executed
    if (obsCheck?.tic.matched) {
      pushBand('V', 'TIC/2MASS', obsCheck.tic.vmag, '#A78BFA');
      pushBand('T', 'TIC/2MASS', obsCheck.tic.tmag, '#A78BFA');
      pushBand('J', 'TIC/2MASS', obsCheck.tic.jmag, '#F59E0B');
      pushBand('H', 'TIC/2MASS', obsCheck.tic.hmag, '#F59E0B');
      pushBand('K', 'TIC/2MASS', obsCheck.tic.kmag, '#F59E0B');
    }

    // Real IRSA AllWISE Mid-IR bands when observatory cross-check has been executed
    if (obsCheck?.allWise.matched) {
      pushBand('W1', 'AllWISE', obsCheck.allWise.w1, '#F43F5E');
      pushBand('W2', 'AllWISE', obsCheck.allWise.w2, '#F43F5E');
      pushBand('W3', 'AllWISE', obsCheck.allWise.w3, '#F43F5E');
      pushBand('W4', 'AllWISE', obsCheck.allWise.w4, '#F43F5E');
    }

    pts.sort((a, b) => a.lambdaUm - b.lambdaUm);

    const teff =
      s.teffK ??
      (s.bpRp !== null ? Math.max(2600, Math.min(25000, 5600 / (0.62 + 0.36 * Math.max(-0.25, s.bpRp)))) : 5778);

    // Anchor Planck blackbody at Gaia G (or optical mean)
    const anchor = pts.find((p) => p.band === 'G') ?? pts[0];
    const offset = anchor ? anchor.logNuFnu - planckLogLambdaFLambda(anchor.lambdaUm, teff) : -12;

    const maxLam = pts.length > 0 ? Math.max(3.5, Math.max(...pts.map((p) => p.lambdaUm)) * 1.35) : 5.0;
    const minLogX = Math.log10(0.35);
    const maxLogX = Math.log10(maxLam);

    const bb: Array<{ logX: number; logY: number }> = [];
    for (let i = 0; i <= 100; i++) {
      const lx = minLogX + (i / 100) * (maxLogX - minLogX);
      const lam = Math.pow(10, lx);
      bb.push({ logX: lx, logY: planckLogLambdaFLambda(lam, teff) + offset });
    }

    const allY = [...pts.map((p) => p.logNuFnu), ...bb.map((b) => b.logY)];
    const rawYMin = allY.length > 0 ? Math.min(...allY) : -15;
    const rawYMax = allY.length > 0 ? Math.max(...allY) : -11;
    const span = Math.max(1.5, rawYMax - rawYMin);

    return {
      points: pts,
      bbCurve: bb,
      teffUsed: teff,
      xMin: minLogX,
      xMax: maxLogX,
      yMin: rawYMin - span * 0.14,
      yMax: rawYMax + span * 0.16,
    };
  }, [detail, obsCheck]);

  const mapX = (lamUm: number) => pad.left + ((Math.log10(lamUm) - xMin) / Math.max(0.2, xMax - xMin)) * plotW;
  const mapY = (ly: number) => pad.top + (1 - (ly - yMin) / Math.max(0.2, yMax - yMin)) * plotH;

  const bbPath = bbCurve
    .map((b, i) => `${i === 0 ? 'M' : 'L'} ${mapX(Math.pow(10, b.logX)).toFixed(1)} ${mapY(b.logY).toFixed(1)}`)
    .join(' ');

  const xTickVals = [0.4, 0.6, 1.0, 2.0, 4.0, 10.0, 22.0].filter(
    (v) => Math.log10(v) >= xMin && Math.log10(v) <= xMax
  );
  const yTicks = computeNiceTicks(yMin, yMax, 5);
  const hovered = hoverIdx !== null ? points[hoverIdx] : null;

  const handleMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (points.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    let bestI = 0;
    let bestD = Infinity;
    points.forEach((p, idx) => {
      const d = Math.abs(mapX(p.lambdaUm) - svgX);
      if (d < bestD) {
        bestD = d;
        bestI = idx;
      }
    });
    setHoverIdx(bestD < 60 ? bestI : null);
  };

  return (
    <div className="relative border border-[#1C2633] bg-[#06090E]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#141D28] bg-[#090E14] px-3 py-1.5 font-mono text-[10px] text-slate-400">
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-emerald-400">● Gaia (BP/G/RP)</span>
          {obsCheck?.tic.matched && <span className="text-amber-400">● 2MASS/TIC</span>}
          {obsCheck?.allWise.matched && <span className="text-rose-400">● AllWISE Mid-IR</span>}
          <span className="text-slate-400">--- Planck Blackbody ({Math.round(teffUsed)} K)</span>
        </div>
        <div className="tabular-nums text-slate-300">
          {hovered ? (
            <>
              <strong className="text-emerald-400">{hovered.band}</strong> ({hovered.source})
              <span className="mx-1.5 text-slate-600">·</span>
              <span>λ = {hovered.lambdaUm.toFixed(2)} μm</span>
              <span className="mx-1.5 text-slate-600">·</span>
              <span>mag = {hovered.mag.toFixed(2)}</span>
            </>
          ) : (
            <span className="text-slate-500">
              {obsCheck ? 'Hover band for calibrated flux' : 'Run Cross-Check Observatories to overlay 2MASS & WISE IR'}
            </span>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full cursor-crosshair select-none"
        style={{ height: `${height}px` }}
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {yTicks.map((val, i) => {
          const y = mapY(val);
          if (y < pad.top - 1 || y > pad.top + plotH + 1) return null;
          return (
            <g key={`sedy-${i}`}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#111923" strokeWidth={1} />
              <line x1={pad.left} y1={y} x2={pad.left + 5} y2={y} stroke="#475569" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(1)}
              </text>
            </g>
          );
        })}

        {xTickVals.map((lam) => {
          const x = mapX(lam);
          return (
            <g key={`sedx-${lam}`}>
              <line x1={x} y1={pad.top} x2={x} y2={pad.top + plotH} stroke="#101821" strokeWidth={1} />
              <line x1={x} y1={pad.top + plotH - 5} x2={x} y2={pad.top + plotH} stroke="#475569" strokeWidth={1} />
              <text
                x={x}
                y={pad.top + plotH + 16}
                textAnchor="middle"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {lam < 1 ? lam.toFixed(1) : lam.toFixed(0)} μm
              </text>
            </g>
          );
        })}

        {/* Blackbody Curve */}
        <path d={bbPath} fill="none" stroke="#64748B" strokeDasharray="4 3" strokeWidth={1.4} />

        {/* Photometric Points */}
        {points.map((pt, idx) => {
          const cx = mapX(pt.lambdaUm);
          const cy = mapY(pt.logNuFnu);
          const isHov = hoverIdx === idx;
          return (
            <g key={`${pt.band}-${idx}`}>
              <circle
                cx={cx}
                cy={cy}
                r={isHov ? 5.5 : 4.2}
                fill={pt.color}
                stroke="#F8FAFC"
                strokeWidth={isHov ? 1.5 : 1}
              />
              <text
                x={cx}
                y={cy - 8}
                textAnchor="middle"
                fill={pt.color}
                fontSize="9"
                fontWeight="600"
                fontFamily="JetBrains Mono, monospace"
              >
                {pt.band}
              </text>
            </g>
          );
        })}

        <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="none" stroke="#334155" strokeWidth={1.1} />

        <text
          x={pad.left + plotW / 2}
          y={height - 8}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          Wavelength λ (μm, logarithmic optical → mid-infrared)
        </text>
        <text
          x={15}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
          transform={`rotate(-90 15 ${pad.top + plotH / 2})`}
        >
          log₁₀(λ F_λ) [W m⁻²]
        </text>
      </svg>
    </div>
  );
};


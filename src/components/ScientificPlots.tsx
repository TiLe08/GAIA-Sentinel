import React, { useMemo, useState } from 'react';
import type {
  DetrendedPoint,
  PeriodogramPeak,
  PhotometryPoint,
  SpectralAnalysisResult,
  SpectrumPoint,
} from '../shared/types.ts';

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

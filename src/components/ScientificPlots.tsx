import React, { useMemo, useState } from 'react';
import type {
  DetrendedPoint,
  PeriodogramPeak,
  PhotometryPoint,
  SpectralAnalysisResult,
  SpectrumPoint,
} from '../shared/types.ts';

interface LightCurvePlotProps {
  mode: 'folded' | 'detrended' | 'raw' | 'periodogram';
  detrended: DetrendedPoint[];
  rawPhotometry: PhotometryPoint[];
  periodogram: PeriodogramPeak[];
  blsPeriodDays: number | null;
  blsDepthPpm: number | null;
  blsDurationHours: number | null;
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

  const width = 820;
  const height = 290;
  const pad = { top: 20, right: 22, bottom: 38, left: 62 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const series = useMemo(() => {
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
      return usePts.map((p) => ({ x: p.time, y: p.mag, meta: `${p.band} band` }));
    }
    return detrended.map((d) => ({
      x: d.time,
      y: d.detrendedFlux,
      meta: d.isOutlier ? 'Clipped Flare' : `${d.band} band`,
    }));
  }, [mode, detrended, rawPhotometry, periodogram]);

  const bounds = useMemo(() => {
    if (series.length === 0) {
      return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
    }
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;
    for (const pt of series) {
      if (pt.x < xMin) xMin = pt.x;
      if (pt.x > xMax) xMax = pt.x;
      if (pt.y < yMin) yMin = pt.y;
      if (pt.y > yMax) yMax = pt.y;
    }
    if (mode === 'folded') {
      xMin = -0.5;
      xMax = 0.5;
    }
    const ySpan = Math.max(yMax - yMin, mode === 'periodogram' ? 1 : 0.01);
    const xSpan = Math.max(xMax - xMin, 0.01);
    return {
      xMin: mode === 'folded' ? -0.5 : xMin - xSpan * 0.02,
      xMax: mode === 'folded' ? 0.5 : xMax + xSpan * 0.02,
      yMin: mode === 'periodogram' ? 0 : yMin - ySpan * 0.14,
      yMax: yMax + ySpan * 0.14,
    };
  }, [series, mode]);

  if (series.length === 0) {
    return (
      <div className="flex h-[290px] items-center justify-center border border-[#1C2633] bg-[#070B10] text-sm text-slate-400">
        No Gaia epoch photometry available for this target in the selected view.
      </div>
    );
  }

  const mapX = (x: number) => pad.left + ((x - bounds.xMin) / (bounds.xMax - bounds.xMin)) * plotW;
  // Raw magnitude axis is inverted in astronomy (brighter = lower mag = higher on plot)
  const mapY = (y: number) => {
    const frac = (y - bounds.yMin) / (bounds.yMax - bounds.yMin);
    return mode === 'raw' ? pad.top + frac * plotH : pad.top + (1 - frac) * plotH;
  };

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

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => bounds.yMin + t * (bounds.yMax - bounds.yMin));
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => bounds.xMin + t * (bounds.xMax - bounds.xMin));

  // Box-transit model overlay on Phase-Folded view
  let boxPath = '';
  if (mode === 'folded' && blsPeriodDays && blsDepthPpm && blsDepthPpm > 100 && blsDurationHours) {
    const halfDurPhase = Math.min(0.15, Math.max(0.015, (blsDurationHours / 24 / blsPeriodDays) * 0.5));
    const dropFlux = 1.0 - blsDepthPpm / 1e6;
    const pts: Array<[number, number]> = [
      [-0.5, 1.0],
      [-halfDurPhase, 1.0],
      [-halfDurPhase * 0.88, dropFlux],
      [halfDurPhase * 0.88, dropFlux],
      [halfDurPhase, 1.0],
      [0.5, 1.0],
    ];
    boxPath = pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${mapX(x).toFixed(1)} ${mapY(y).toFixed(1)}`).join(' ');
  }

  const linePath =
    mode === 'periodogram'
      ? series.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${mapX(pt.x).toFixed(1)} ${mapY(pt.y).toFixed(1)}`).join(' ')
      : '';

  const hovered = hoverIdx !== null ? series[hoverIdx] : null;
  const xLabel =
    mode === 'folded'
      ? 'Orbital Phase (Cycles)'
      : mode === 'periodogram'
        ? 'Trial Period (Days)'
        : 'Gaia Barycentric Time (TBJD)';
  const yLabel =
    mode === 'periodogram'
      ? 'BLS SNR'
      : mode === 'raw'
        ? 'G Magnitude (mag)'
        : 'Relative Flux';

  return (
    <div className="relative border border-[#1C2633] bg-[#070B10]">
      {hovered && (
        <div className="pointer-events-none absolute right-3 top-2 z-10 border border-[#1C2633] bg-[#05070A]/95 px-2.5 py-1 font-mono text-xs tabular-nums text-slate-200">
          <span>
            {mode === 'folded' ? 'Phase' : mode === 'periodogram' ? 'P' : 'TBJD'}:{' '}
            <strong className="text-emerald-400">
              {hovered.x.toFixed(mode === 'folded' ? 4 : 3)}
            </strong>
          </span>
          <span className="mx-2 text-slate-600">·</span>
          <span>
            {mode === 'periodogram' ? 'SNR' : mode === 'raw' ? 'Mag' : 'Flux'}:{' '}
            <strong className="text-amber-400">
              {hovered.y.toFixed(mode === 'periodogram' ? 2 : 5)}
            </strong>
          </span>
          <span className="mx-2 text-slate-600">·</span>
          <span className="text-slate-400">{hovered.meta}</span>
        </div>
      )}

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-[290px] w-full cursor-crosshair select-none"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Horizontal Grid */}
        {yTicks.map((val, i) => {
          const y = mapY(val);
          return (
            <g key={`y-${i}`}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#161E29" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#64748B"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(mode === 'periodogram' ? 1 : mode === 'raw' ? 2 : 4)}
              </text>
            </g>
          );
        })}

        {/* Vertical Grid */}
        {xTicks.map((val, i) => {
          const x = mapX(val);
          return (
            <g key={`x-${i}`}>
              <line x1={x} y1={pad.top} x2={x} y2={height - pad.bottom} stroke="#131B24" strokeWidth={1} />
              <text
                x={x}
                y={height - pad.bottom + 15}
                textAnchor="middle"
                fill="#64748B"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(mode === 'folded' ? 2 : 1)}
              </text>
            </g>
          );
        })}

        {/* Baseline 1.0 reference */}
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

        {/* BLS Peak Marker on Periodogram */}
        {mode === 'periodogram' && blsPeriodDays && blsPeriodDays >= bounds.xMin && blsPeriodDays <= bounds.xMax && (
          <line
            x1={mapX(blsPeriodDays)}
            y1={pad.top}
            x2={mapX(blsPeriodDays)}
            y2={height - pad.bottom}
            stroke="#EAB308"
            strokeDasharray="3 3"
            strokeWidth={1.2}
          />
        )}

        {/* Periodogram Curve */}
        {mode === 'periodogram' && (
          <path d={linePath} fill="none" stroke="#10B981" strokeWidth={1.6} />
        )}

        {/* Transit Box Model Overlay */}
        {boxPath && <path d={boxPath} fill="none" stroke="#EAB308" strokeWidth={2} />}

        {/* Scatter Epochs */}
        {mode !== 'periodogram' &&
          series.map((pt, idx) => (
            <circle
              key={idx}
              cx={mapX(pt.x)}
              cy={mapY(pt.y)}
              r={hoverIdx === idx ? 4.5 : 2.6}
              fill={
                pt.meta === 'Clipped Flare'
                  ? '#F43F5E'
                  : hoverIdx === idx
                    ? '#EAB308'
                    : '#10B981'
              }
              fillOpacity={hoverIdx === idx ? 1 : 0.82}
            />
          ))}

        {/* Crosshair */}
        {hovered && (
          <>
            <line
              x1={mapX(hovered.x)}
              y1={pad.top}
              x2={mapX(hovered.x)}
              y2={height - pad.bottom}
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

        {/* Axes Labels */}
        <text
          x={pad.left + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
        >
          {xLabel}
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
          fontFamily="Plus Jakarta Sans, sans-serif"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
        >
          {yLabel}
        </text>
      </svg>
    </div>
  );
};

interface SpectrumPlotProps {
  points: SpectrumPoint[];
  analysis: SpectralAnalysisResult;
  titleLabel: string;
}

export const SpectrumPlot: React.FC<SpectrumPlotProps> = ({ points, analysis, titleLabel }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 820;
  const height = 240;
  const pad = { top: 20, right: 22, bottom: 36, left: 62 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const normalized = useMemo(() => {
    if (points.length === 0) return [];
    const peak = Math.max(...points.map((p) => Math.abs(p.flux)), 1e-22);
    return points.map((p, i) => ({
      nm: p.wavelengthNm,
      fluxNorm: p.flux / peak,
      modelNorm: analysis.continuumModel[i] ? analysis.continuumModel[i].modelFlux / peak : p.flux / peak,
      sigma: analysis.continuumModel[i]?.residualSigma ?? 0,
    }));
  }, [points, analysis]);

  if (normalized.length === 0) {
    return (
      <div className="flex h-[240px] items-center justify-center border border-[#1C2633] bg-[#070B10] text-sm text-slate-400">
        No {titleLabel} spectrum archived for this source.
      </div>
    );
  }

  const xMin = normalized[0].nm;
  const xMax = normalized[normalized.length - 1].nm;
  const yVals = normalized.map((n) => n.fluxNorm);
  const yMin = Math.min(...yVals, 0);
  const yMax = Math.max(...yVals, 1) * 1.1;

  const mapX = (nm: number) => pad.left + ((nm - xMin) / Math.max(xMax - xMin, 1)) * plotW;
  const mapY = (v: number) => pad.top + (1 - (v - yMin) / Math.max(yMax - yMin, 0.05)) * plotH;

  const fluxPath = normalized
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.nm).toFixed(1)} ${mapY(p.fluxNorm).toFixed(1)}`)
    .join(' ');
  const modelPath = normalized
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p.nm).toFixed(1)} ${mapY(p.modelNorm).toFixed(1)}`)
    .join(' ');

  const hovered = hoverIdx !== null ? normalized[hoverIdx] : null;
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => xMin + t * (xMax - xMin));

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
    <div className="relative border border-[#1C2633] bg-[#070B10]">
      {hovered && (
        <div className="pointer-events-none absolute right-3 top-2 z-10 border border-[#1C2633] bg-[#05070A]/95 px-2.5 py-1 font-mono text-xs tabular-nums text-slate-200">
          <span>
            λ: <strong className="text-emerald-400">{hovered.nm.toFixed(1)} nm</strong>
          </span>
          <span className="mx-2 text-slate-600">·</span>
          <span>
            Norm Flux: <strong className="text-slate-100">{hovered.fluxNorm.toFixed(3)}</strong>
          </span>
          <span className="mx-2 text-slate-600">·</span>
          <span>
            Residual: <strong className="text-amber-400">{hovered.sigma.toFixed(2)}σ</strong>
          </span>
        </div>
      )}

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-[240px] w-full cursor-crosshair select-none"
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {[0, 0.5, 1].map((f, i) => {
          const val = yMin + f * (yMax - yMin);
          const y = mapY(val);
          return (
            <g key={`sy-${i}`}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#161E29" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#64748B"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {xTicks.map((val, i) => {
          const x = mapX(val);
          return (
            <g key={`sx-${i}`}>
              <line x1={x} y1={pad.top} x2={x} y2={height - pad.bottom} stroke="#131B24" strokeWidth={1} />
              <text
                x={x}
                y={height - pad.bottom + 15}
                textAnchor="middle"
                fill="#64748B"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(0)} nm
              </text>
            </g>
          );
        })}

        {/* Detected emission/absorption spike markers */}
        {[...analysis.emissionLinesDetected, ...analysis.absorptionAnomalies].map((feat, idx) => (
          <g key={`feat-${idx}`}>
            <line
              x1={mapX(feat.wavelengthNm)}
              y1={pad.top}
              x2={mapX(feat.wavelengthNm)}
              y2={height - pad.bottom}
              stroke="#EAB308"
              strokeDasharray="2 3"
              strokeWidth={1}
            />
            <text
              x={mapX(feat.wavelengthNm) + 3}
              y={pad.top + 12 + (idx % 2) * 12}
              fill="#EAB308"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              {feat.likelySpecies}
            </text>
          </g>
        ))}

        {/* Continuum Model */}
        <path d={modelPath} fill="none" stroke="#475569" strokeDasharray="4 3" strokeWidth={1.3} />

        {/* Observed Flux */}
        <path d={fluxPath} fill="none" stroke="#10B981" strokeWidth={1.7} />

        {hovered && (
          <circle cx={mapX(hovered.nm)} cy={mapY(hovered.fluxNorm)} r={4} fill="#EAB308" />
        )}

        <text
          x={pad.left + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10.5"
        >
          Wavelength (nm) — {titleLabel}
        </text>
      </svg>
    </div>
  );
};

interface LossCurvePlotProps {
  history: Array<{ epoch: number; trainLoss: number; valLoss: number }>;
}

export const LossCurvePlot: React.FC<LossCurvePlotProps> = ({ history }) => {
  const width = 640;
  const height = 210;
  const pad = { top: 18, right: 20, bottom: 32, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  if (history.length < 2) {
    return (
      <div className="flex h-[210px] items-center justify-center border border-[#1C2633] bg-[#070B10] text-sm text-slate-400">
        Train a model to plot training and validation binary cross-entropy loss.
      </div>
    );
  }

  const maxEpoch = history[history.length - 1].epoch;
  const maxLoss = Math.max(...history.flatMap((h) => [h.trainLoss, h.valLoss]), 0.5) * 1.1;

  const mapX = (ep: number) => pad.left + (ep / Math.max(maxEpoch, 1)) * plotW;
  const mapY = (loss: number) => pad.top + (1 - loss / maxLoss) * plotH;

  const trainPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${mapX(h.epoch).toFixed(1)} ${mapY(h.trainLoss).toFixed(1)}`)
    .join(' ');
  const valPath = history
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${mapX(h.epoch).toFixed(1)} ${mapY(h.valLoss).toFixed(1)}`)
    .join(' ');

  return (
    <div className="border border-[#1C2633] bg-[#070B10] p-2">
      <div className="mb-1 flex items-center justify-between px-2 text-xs text-slate-400">
        <span>Binary Cross-Entropy Loss</span>
        <div className="flex items-center gap-4 font-mono">
          <span className="text-emerald-400">— Train Loss</span>
          <span className="text-amber-400">-- Validation Loss</span>
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-[190px] w-full">
        {[0, 0.5, 1].map((f, i) => {
          const val = f * maxLoss;
          const y = mapY(val);
          return (
            <g key={i}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#161E29" strokeWidth={1} />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#64748B"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}
        <path d={trainPath} fill="none" stroke="#10B981" strokeWidth={2} />
        <path d={valPath} fill="none" stroke="#EAB308" strokeDasharray="4 3" strokeWidth={1.8} />
        <text
          x={pad.left + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="10"
        >
          Training Epochs (1 to {maxEpoch})
        </text>
      </svg>
    </div>
  );
};

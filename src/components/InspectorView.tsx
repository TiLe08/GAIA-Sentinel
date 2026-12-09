import React, { useEffect, useRef, useState } from 'react';
import {
  RefreshCw,
  Save,
  Sparkles,
  PlusCircle,
  Bookmark,
  XCircle,
  FileText,
  Image as ImageIcon,
  Film,
  ExternalLink,
  Settings,
  Database,
  Table as TableIcon,
  MessageSquare,
  ChevronLeft,
  ChevronRight,
  ArrowLeft,
  Trash2,
} from 'lucide-react';
import { api, classToneText, fmt, formatClassLabel, formatNoveltyLabel } from '../lib/api.ts';
import {
  exportCandidatePdf,
  exportPublicationFigurePng,
  exportSystemGif,
  exportTargetEcsv,
  exportTargetVotable,
} from '../lib/exportStudio.ts';
import {
  computeAbsoluteMagG,
  computeDistanceTelemetry,
  computeKinematics,
  deriveSpectralType,
  describeSpectralType,
  explainSpectralFeature,
  formatDecDms,
  formatRaHms,
  icrsToGalactic,
} from '../shared/astro.ts';
import type { CandidateDetail, CandidateSummary } from '../shared/types.ts';
import { LightCurvePlot, SpectrumPlot } from './ScientificPlots.tsx';
import { SystemPreview3D, type SystemPreview3DHandle } from './SystemPreview3D.tsx';

interface InspectorViewProps {
  candidateId: number | null;
  discoveryQueueIds?: number[];
  onSelectCandidateId: (id: number) => void;
  onNavigateDiscoveries: () => void;
  onNavigateGuide?: () => void;
  onTalkToStolas?: (candidateId: number) => void;
  onStatsChanged: () => void;
}

export const InspectorView: React.FC<InspectorViewProps> = ({
  candidateId,
  discoveryQueueIds = [],
  onSelectCandidateId,
  onNavigateDiscoveries,
  onNavigateGuide,
  onTalkToStolas,
  onStatsChanged,
}) => {
  const preview3dRef = useRef<SystemPreview3DHandle | null>(null);

  const [recentList, setRecentList] = useState<CandidateSummary[]>([]);
  const [detail, setDetail] = useState<CandidateDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [plotMode, setPlotMode] = useState<'folded' | 'detrended' | 'raw' | 'periodogram'>('folded');
  const [specMode, setSpecMode] = useState<'xp' | 'rvs'>('xp');

  // Interactive re-detrend & BLS override parameters
  const [detrendSigma, setDetrendSigma] = useState(3.5);
  const [detrendWindow, setDetrendWindow] = useState(35);
  const [blsMinP, setBlsMinP] = useState(0.4);
  const [blsMaxP, setBlsMaxP] = useState(20);
  const [reanalyzing, setReanalyzing] = useState(false);

  // Notes, ML labeling, Exports & Gemini AI review
  const [notes, setNotes] = useState('');
  const [savingNotes, setSavingNotes] = useState(false);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [exportingMode, setExportingMode] = useState<'pdf' | 'png' | 'gif' | null>(null);
  const [gifProgress, setGifProgress] = useState(0);
  const [confirmRemove, setConfirmRemove] = useState(false);

  const navOrder = discoveryQueueIds.length > 0 ? discoveryQueueIds : recentList.map((c) => c.id);
  const currentIndex = candidateId !== null ? navOrder.indexOf(candidateId) : -1;
  const prevId = currentIndex > 0 ? navOrder[currentIndex - 1] : null;
  const nextId = currentIndex >= 0 && currentIndex < navOrder.length - 1 ? navOrder[currentIndex + 1] : null;

  useEffect(() => {
    setConfirmRemove(false);
  }, [candidateId]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')) {
        return;
      }
      if (e.key === '[' && prevId !== null) {
        onSelectCandidateId(prevId);
      } else if (e.key === ']' && nextId !== null) {
        onSelectCandidateId(nextId);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [prevId, nextId, onSelectCandidateId]);

  const handleRemoveCurrent = async () => {
    if (!detail) return;
    if (!confirmRemove) {
      setConfirmRemove(true);
      setTimeout(() => setConfirmRemove(false), 4000);
      return;
    }
    try {
      const deletedId = detail.id;
      await api.deleteCandidate(deletedId);
      setRecentList((prev) => prev.filter((c) => c.id !== deletedId));
      onStatsChanged();
      if (nextId !== null) {
        onSelectCandidateId(nextId);
      } else if (prevId !== null) {
        onSelectCandidateId(prevId);
      } else {
        onNavigateDiscoveries();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to remove discovery');
    }
  };

  useEffect(() => {
    void api.listCandidates({ limit: 50 }).then(({ candidates }) => {
      setRecentList(candidates);
      if (!candidateId && candidates.length > 0) {
        onSelectCandidateId(candidates[0].id);
      }
    });
  }, [candidateId, onSelectCandidateId]);

  useEffect(() => {
    if (!candidateId) return;
    setLoading(true);
    setError(null);
    setAiError(null);
    setStatusNotice(null);
    api
      .getCandidate(candidateId)
      .then(({ candidate }) => {
        setDetail(candidate);
        setNotes(candidate.userNotes);
        if (candidate.star.xpSpectrum.length === 0 && candidate.star.rvsSpectrum.length > 0) {
          setSpecMode('rvs');
        } else {
          setSpecMode('xp');
        }
      })
      .catch((err) => setError(err instanceof Error ? err.message : 'Unable to load candidate'))
      .finally(() => setLoading(false));
  }, [candidateId]);

  const handleReanalyze = async () => {
    if (!detail) return;
    setReanalyzing(true);
    setError(null);
    try {
      const { candidate } = await api.reanalyzeCandidate(detail.id, {
        detrendSigma,
        detrendWindow,
        blsMinPeriodDays: blsMinP,
        blsMaxPeriodDays: blsMaxP,
      });
      setDetail(candidate);
      setStatusNotice('Re-computed detrending, BLS periodogram, multiplicity, and binary vetting.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Re-analysis failed');
    } finally {
      setReanalyzing(false);
    }
  };

  const handleAiReview = async () => {
    if (!detail) return;
    setAiLoading(true);
    setAiError(null);
    try {
      const { dossier } = await api.requestAiReview(detail.id);
      setDetail({ ...detail, geminiDossier: dossier, hasGeminiReview: true });
      setStatusNotice('STOLAS astrophysical prognosis saved to SQLite.');
    } catch (err) {
      setAiError(err instanceof Error ? err.message : 'STOLAS prognosis failed');
    } finally {
      setAiLoading(false);
    }
  };

  const handleSaveNotes = async () => {
    if (!detail) return;
    setSavingNotes(true);
    try {
      await api.updateCandidate(detail.id, { userNotes: notes });
      setDetail({ ...detail, userNotes: notes });
      setStatusNotice('Analyst notes saved.');
    } finally {
      setSavingNotes(false);
    }
  };

  const handleTriage = async (status: 'watchlist' | 'dismissed' | 'unreviewed') => {
    if (!detail) return;
    await api.updateCandidate(detail.id, { triageStatus: status });
    setDetail({ ...detail, triageStatus: status });
    onStatsChanged();
  };

  const handleAddToMl = async (label: 'planet_or_exotic' | 'false_positive_or_quiet') => {
    if (!detail) return;
    await api.addMlSample(detail.id, label);
    setStatusNotice(
      `Added Gaia ${detail.sourceId} to neural training dataset as ${
        label === 'planet_or_exotic' ? 'Positive (Planet / Exotic)' : 'Negative (EB / Quiet)'
      }.`
    );
  };

  const handleExportPdf = async () => {
    if (!detail) return;
    setExportingMode('pdf');
    setError(null);
    try {
      await exportCandidatePdf(detail, () => preview3dRef.current?.capturePngDataUrl(960, 460) ?? null);
      setStatusNotice(`Exported Observatory Target Dossier PDF for Gaia ${detail.sourceId}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'PDF export failed');
    } finally {
      setExportingMode(null);
    }
  };

  const handleExportFigurePng = async () => {
    if (!detail) return;
    setExportingMode('png');
    setError(null);
    try {
      await exportPublicationFigurePng(detail, () => preview3dRef.current?.capturePngDataUrl(960, 440) ?? null);
      setStatusNotice(`Exported 1800×1120 publication multi-panel figure PNG for Gaia ${detail.sourceId}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Figure PNG export failed');
    } finally {
      setExportingMode(null);
    }
  };

  const handleExportVotable = () => {
    if (!detail) return;
    try {
      exportTargetVotable(detail);
      setStatusNotice(`Exported IVOA VOTable 1.4 (.vot) for TOPCAT / Aladin / Astropy.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'VOTable export failed');
    }
  };

  const handleExportEcsv = () => {
    if (!detail) return;
    try {
      exportTargetEcsv(detail);
      setStatusNotice(`Exported Astropy ECSV 1.0 data pack (metadata + raw telemetry) for Gaia ${detail.sourceId}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'ECSV export failed');
    }
  };

  const handleExportGif = async () => {
    if (!detail || !preview3dRef.current) return;
    setExportingMode('gif');
    setGifProgress(0);
    setError(null);
    try {
      await exportSystemGif(
        detail,
        (frames, w, h, onProg) => preview3dRef.current!.captureGifFrames(frames, w, h, onProg),
        (pct) => setGifProgress(pct)
      );
      setStatusNotice(`Exported animated 3D orbital GIF for Gaia ${detail.sourceId}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Animated GIF export failed');
    } finally {
      setExportingMode(null);
      setGifProgress(0);
    }
  };

  if (!candidateId && recentList.length === 0) {
    return (
      <div className="border border-[#1C2633] bg-[#0B1016] p-10 text-center">
        <h2 className="font-display text-lg font-semibold text-slate-100">
          Multi-Modal Candidate Inspector & 3D Simulator
        </h2>
        <p className="mt-2 text-sm text-slate-400">
          No scanned Gaia stars are in the database yet. Run a Batch Scan or Benchmark Verification first.
        </p>
        <button
          onClick={onNavigateDiscoveries}
          className="mt-4 bg-emerald-600 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-500"
        >
          Go to Discoveries
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Target Switcher, Prev/Next Discovery Stepper & Export Studio Header */}
      <section className="border border-[#1C2633] bg-[#0B1016] p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#1C2633] pb-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onNavigateDiscoveries}
              className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#070B10] px-2.5 py-1 text-xs font-medium text-slate-300 transition-colors hover:border-emerald-500/60 hover:text-slate-100"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              <span>Back to Discoveries</span>
            </button>
            <div className="inline-flex items-center border border-[#1C2633] bg-[#05070A] font-mono text-[11px]">
              <button
                type="button"
                disabled={prevId === null}
                onClick={() => prevId !== null && onSelectCandidateId(prevId)}
                title="Previous discovery ([)"
                className="inline-flex items-center gap-1 px-2.5 py-1 text-slate-200 hover:bg-[#111822] disabled:opacity-35"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                <span>Prev</span>
              </button>
              <span className="border-x border-[#1C2633] px-2.5 py-1 tabular-nums text-slate-400">
                {currentIndex >= 0 ? `${currentIndex + 1} / ${navOrder.length}` : `${navOrder.length} targets`}
              </span>
              <button
                type="button"
                disabled={nextId === null}
                onClick={() => nextId !== null && onSelectCandidateId(nextId)}
                title="Next discovery (])"
                className="inline-flex items-center gap-1 px-2.5 py-1 text-slate-200 hover:bg-[#111822] disabled:opacity-35"
              >
                <span>Next</span>
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {detail && (
            <div className="flex flex-wrap items-center gap-2">
              <a
                href={`/?view=inspector&candidate=${detail.id}`}
                target="_blank"
                rel="noopener noreferrer"
                title="Open this target in a separate browser tab"
                className="inline-flex items-center gap-1 border border-[#1C2633] bg-[#070B10] px-2.5 py-1 font-mono text-[11px] text-slate-300 hover:border-emerald-500/60 hover:text-emerald-300"
              >
                <ExternalLink className="h-3 w-3" />
                <span>New Tab</span>
              </a>
              <button
                type="button"
                onClick={() => void handleRemoveCurrent()}
                className={`inline-flex items-center gap-1 border px-2.5 py-1 font-mono text-[11px] transition-colors ${
                  confirmRemove
                    ? 'border-rose-500 bg-rose-600 font-semibold text-white'
                    : 'border-[#1C2633] bg-[#070B10] text-slate-400 hover:border-rose-500/60 hover:text-rose-300'
                }`}
              >
                <Trash2 className="h-3 w-3" />
                <span>{confirmRemove ? 'Click again to remove' : 'Remove Target'}</span>
              </button>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-3">
              <h2 className="font-display text-xl font-bold text-slate-100">
                {detail ? `Gaia ${detail.release.toUpperCase()} ${detail.sourceId}` : 'Loading target...'}
              </h2>
              {recentList.length > 0 && (
                <select
                  value={candidateId ?? ''}
                  onChange={(e) => onSelectCandidateId(Number(e.target.value))}
                  className="border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
                >
                  {recentList.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.sourceId} · {formatClassLabel(c.primaryClass)} · {c.multiplicityLabel} ({c.combinedScore.toFixed(0)})
                    </option>
                  ))}
                </select>
              )}
            </div>

            {detail && (() => {
              const mkClass = deriveSpectralType(detail.star.teffK, detail.star.logg, detail.star.bpRp);
              return (
                <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums text-slate-400">
                  <span className={`font-semibold ${classToneText(detail.primaryClass)}`}>
                    {formatClassLabel(detail.primaryClass)}
                  </span>
                  {detail.detectedCategories
                    .filter((cat) => cat !== detail.primaryClass)
                    .map((cat) => (
                      <React.Fragment key={cat}>
                        <span aria-hidden="true">+</span>
                        <span className={classToneText(cat)}>{formatClassLabel(cat)}</span>
                      </React.Fragment>
                    ))}
                  {mkClass && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span className="font-semibold text-amber-300" title={describeSpectralType(mkClass)}>
                        {mkClass} ({describeSpectralType(mkClass)})
                      </span>
                    </>
                  )}
                  <span aria-hidden="true">·</span>
                  <span className={detail.multiplicityOrder >= 3 ? 'font-semibold text-amber-400' : 'text-slate-300'}>
                    {detail.multiplicityLabel} ({detail.multiplicityOrder}★)
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className={detail.noveltyStatus === 'known_planet' ? 'text-emerald-300' : 'text-amber-300'}>
                    {formatNoveltyLabel(detail.noveltyStatus)}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span>
                    ICRS {detail.star.ra.toFixed(5)}°, {detail.star.dec.toFixed(5)}°
                  </span>
                  <span aria-hidden="true">·</span>
                  <span>G = {fmt(detail.star.photGMeanMag, 2)} mag</span>
                  <span aria-hidden="true">·</span>
                  <span>
                    d = {detail.distanceLy ? `${detail.distanceLy.toLocaleString()} ly` : '—'} (
                    {fmt(detail.star.distancePc, 1, ' pc')})
                  </span>
                  {(detail.detectionCount ?? 1) > 1 && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span
                        title={`Found across jobs: ${(detail.detectedJobIds ?? []).join(', ')}`}
                        className="text-cyan-400"
                      >
                        Found {detail.detectionCount}× across jobs
                      </span>
                    </>
                  )}
                </div>
              );
            })()}
          </div>

          {detail && (
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                onClick={handleExportPdf}
                disabled={exportingMode !== null}
                title="Download A4 Observatory Target Dossier PDF with astrometry, ephemeris windows, follow-up feasibility, plots, and ADQL query"
                className="inline-flex items-center gap-1.5 border border-emerald-500/60 bg-emerald-500/10 px-2.5 py-1.5 text-xs font-medium text-emerald-300 transition-colors hover:bg-emerald-500/20 disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                <FileText className="h-3.5 w-3.5" />
                <span>{exportingMode === 'pdf' ? 'Building PDF...' : 'Target Dossier PDF'}</span>
              </button>
              <button
                onClick={handleExportFigurePng}
                disabled={exportingMode !== null}
                title="Download 1800×1120 white-paper publication multi-panel figure sheet (PNG)"
                className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-emerald-500/60 disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                <ImageIcon className="h-3.5 w-3.5 text-slate-300" />
                <span>{exportingMode === 'png' ? 'Rendering PNG...' : 'Figure PNG'}</span>
              </button>
              <button
                onClick={handleExportVotable}
                disabled={exportingMode !== null}
                title="Download IVOA VOTable 1.4 XML (.vot) with standard UCDs for TOPCAT, Aladin, and Astropy"
                className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-cyan-500/60 disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                <Database className="h-3.5 w-3.5 text-cyan-400" />
                <span>VOTable (.vot)</span>
              </button>
              <button
                onClick={handleExportEcsv}
                disabled={exportingMode !== null}
                title="Download Astropy ECSV 1.0 file with full YAML target metadata and raw epoch photometry / spectrum rows"
                className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-amber-500/60 disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                <TableIcon className="h-3.5 w-3.5 text-amber-400" />
                <span>Astropy ECSV</span>
              </button>
              <button
                onClick={handleExportGif}
                disabled={exportingMode !== null}
                title="Export 32-frame 3D orbital animation GIF"
                className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 text-xs font-medium text-slate-300 transition-colors hover:border-slate-500 disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                <Film className="h-3.5 w-3.5 text-slate-400" />
                <span>
                  {exportingMode === 'gif' ? `GIF (${gifProgress}%)...` : 'Orbit GIF'}
                </span>
              </button>
            </div>
          )}
        </div>

        {/* Secondary Triage & Neural Labeling Row */}
        {detail && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#1C2633] pt-3">
            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => handleTriage(detail.triageStatus === 'watchlist' ? 'unreviewed' : 'watchlist')}
                className={`inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  detail.triageStatus === 'watchlist'
                    ? 'border-amber-500 bg-amber-500/15 text-amber-300'
                    : 'border-[#1C2633] bg-[#111822] text-slate-200 hover:border-amber-500/60'
                }`}
              >
                <Bookmark className="h-3.5 w-3.5" />
                <span>{detail.triageStatus === 'watchlist' ? 'Watchlisted' : 'Watchlist'}</span>
              </button>
              <button
                onClick={() => handleTriage(detail.triageStatus === 'dismissed' ? 'unreviewed' : 'dismissed')}
                className={`inline-flex items-center gap-1.5 border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  detail.triageStatus === 'dismissed'
                    ? 'border-rose-500 bg-rose-500/15 text-rose-300'
                    : 'border-[#1C2633] bg-[#111822] text-slate-200 hover:border-rose-500/60'
                }`}
              >
                <XCircle className="h-3.5 w-3.5" />
                <span>{detail.triageStatus === 'dismissed' ? 'Dismissed' : 'Dismiss'}</span>
              </button>
              <button
                onClick={() => handleAddToMl('planet_or_exotic')}
                className="inline-flex items-center gap-1 border border-[#1C2633] bg-[#111822] px-2.5 py-1 text-xs text-emerald-300 hover:border-emerald-500/60 whitespace-nowrap shrink-0"
              >
                <PlusCircle className="h-3.5 w-3.5" />
                <span>Label Positive (ML)</span>
              </button>
              <button
                onClick={() => handleAddToMl('false_positive_or_quiet')}
                className="inline-flex items-center gap-1 border border-[#1C2633] bg-[#111822] px-2.5 py-1 text-xs text-slate-300 hover:border-slate-500 whitespace-nowrap shrink-0"
              >
                <PlusCircle className="h-3.5 w-3.5" />
                <span>Label False Positive (ML)</span>
              </button>
            </div>
            <span className="font-mono text-[11px] tabular-nums text-slate-400">
              Combined Score: <strong className="text-slate-100">{detail.combinedScore.toFixed(1)}</strong> · DSP{' '}
              {detail.dspScore.toFixed(1)} · ML{' '}
              {detail.mlScore !== null ? `${(detail.mlScore * 100).toFixed(1)}%` : '—'}
            </span>
          </div>
        )}

        {statusNotice && (
          <p className="mt-3 border-t border-[#1C2633] pt-2 text-xs text-emerald-400">{statusNotice}</p>
        )}
        {error && <p className="mt-3 text-xs text-rose-400">{error}</p>}
      </section>

      {loading || !detail ? (
        <div className="border border-[#1C2633] bg-[#0B1016] p-12 text-center font-mono text-xs text-slate-400">
          Loading multi-modal Gaia photometry, spectra, companions, and 3D orbital telemetry...
        </div>
      ) : (
        <>
          {/* 4-Card Discovery Certainty, Distance, Habitability & Kinematics Strip */}
          {(() => {
            const dist = computeDistanceTelemetry(
              detail.star.parallaxMas,
              detail.star.parallaxErrorMas,
              detail.star.distancePc
            );
            const gal = icrsToGalactic(detail.star.ra, detail.star.dec);
            const kin = computeKinematics(
              dist.distancePc,
              detail.star.pmRaMasYr,
              detail.star.pmDecMasYr,
              detail.star.radialVelocityKmS
            );
            const specType = detail.spectralType ?? deriveSpectralType(detail.star.teffK, detail.star.logg);
            const pe = detail.dsp.physicalEstimates;
            const simbadUrl = `https://simbad.cds.unistra.fr/simbad/sim-coo?Coord=${detail.star.ra.toFixed(6)}+${detail.star.dec >= 0 ? '%2B' : ''}${detail.star.dec.toFixed(6)}&Radius=15&Radius.unit=arcsec`;
            const aladinUrl = `https://aladin.cds.unistra.fr/AladinLite/?target=${detail.star.ra.toFixed(6)}%20${detail.star.dec.toFixed(6)}&fov=0.05&survey=P%2FDSS2%2Fcolor`;
            const exofopUrl = `https://exofop.ipac.caltech.edu/tess/gototicid.php?target=${encodeURIComponent(`Gaia DR3 ${detail.sourceId}`)}`;

            return (
              <section className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
                {/* 1. Discovery Certainty */}
                <div className="border border-[#1C2633] bg-[#0B1016] p-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">Discovery Certainty</span>
                    <span
                      className={`font-mono font-semibold ${
                        detail.confidencePercent >= 88
                          ? 'text-emerald-400'
                          : detail.confidencePercent >= 68
                            ? 'text-emerald-300'
                            : detail.confidencePercent >= 48
                              ? 'text-amber-400'
                              : 'text-slate-400'
                      }`}
                    >
                      {detail.confidenceTier}
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-baseline gap-2">
                    <span
                      className={`font-mono text-2xl font-bold tabular-nums ${
                        detail.confidencePercent >= 72
                          ? 'text-emerald-400'
                          : detail.confidencePercent >= 48
                            ? 'text-amber-400'
                            : 'text-slate-300'
                      }`}
                    >
                      {detail.confidencePercent}%
                    </span>
                    <span className="font-mono text-[11px] text-slate-500">
                      certainty · {detail.release.toUpperCase()}
                    </span>
                  </div>
                  <div className="mt-2 h-1.5 w-full bg-[#141D28]">
                    <div
                      className={`h-full ${
                        detail.confidencePercent >= 72
                          ? 'bg-emerald-500'
                          : detail.confidencePercent >= 48
                            ? 'bg-amber-500'
                            : 'bg-slate-500'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(4, detail.confidencePercent))}%` }}
                    />
                  </div>
                  <p className="mt-2 truncate font-mono text-[10px] text-slate-400" title={detail.confidenceBasis}>
                    {detail.confidenceBasis}
                  </p>
                </div>

                {/* 2. Distance & Host Star */}
                <div className="border border-[#1C2633] bg-[#0B1016] p-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">Distance &amp; Host Star</span>
                    <span className="font-mono font-semibold text-slate-200">{specType ?? '—'}</span>
                  </div>
                  <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                    <span className="text-2xl font-semibold text-slate-100">
                      {dist.distanceLy !== null ? `${dist.distanceLy.toLocaleString()} ly` : '—'}
                    </span>
                    {dist.distanceErrorLy !== null && (
                      <span className="text-[11px] text-slate-500">±{dist.distanceErrorLy.toFixed(1)}</span>
                    )}
                  </div>
                  <div className="mt-1.5 space-y-0.5 font-mono text-[11px] tabular-nums text-slate-400">
                    <div>
                      {dist.distancePc !== null
                        ? `${dist.distancePc.toLocaleString()} pc${dist.distanceErrorPc ? ` ± ${dist.distanceErrorPc.toFixed(1)}` : ''}`
                        : 'Distance unavailable'}{' '}
                      · ϖ {fmt(detail.star.parallaxMas, 2, ' mas')}
                    </div>
                    <div className="text-[10px] text-slate-500">
                      Galactic l {gal.lDeg.toFixed(1)}°, b {gal.bDeg >= 0 ? '+' : ''}
                      {gal.bDeg.toFixed(1)}° · Teff {fmt(detail.star.teffK, 0, ' K')}
                    </div>
                  </div>
                </div>

                {/* 3. Orbit & Habitability */}
                <div className="border border-[#1C2633] bg-[#0B1016] p-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">Orbit &amp; Irradiation</span>
                    <span
                      className={`font-mono text-[11px] font-semibold ${
                        pe.habitableZoneStatus === 'Habitable Zone'
                          ? 'text-emerald-400'
                          : pe.habitableZoneStatus === 'Hot Interior'
                            ? 'text-amber-400'
                            : 'text-slate-400'
                      }`}
                    >
                      {pe.habitableZoneStatus ?? '—'}
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                    <span className="text-2xl font-semibold text-slate-100">
                      {pe.equilibriumTempK !== null ? `${pe.equilibriumTempK} K` : fmt(pe.orbitalPeriodDays, 2, ' d')}
                    </span>
                    {pe.equilibriumTempC !== null && pe.equilibriumTempC !== undefined && (
                      <span className="text-xs text-slate-400">
                        ({pe.equilibriumTempC >= 0 ? '+' : ''}
                        {pe.equilibriumTempC} °C)
                      </span>
                    )}
                  </div>
                  <div className="mt-1.5 space-y-0.5 font-mono text-[11px] tabular-nums text-slate-400">
                    <div>
                      a = {fmt(pe.semiMajorAxisAu, 4, ' AU')} · S ={' '}
                      {pe.insolationEarth !== null && pe.insolationEarth !== undefined
                        ? `${pe.insolationEarth.toLocaleString()} S⊕`
                        : '—'}
                    </div>
                    <div className="text-[10px] text-slate-500">
                      P = {fmt(pe.orbitalPeriodDays, 4, ' d')} ·{' '}
                      {pe.companionMinMassSolar !== null
                        ? `M2 ${pe.companionMinMassSolar.toFixed(3)} M☉`
                        : `Rp ${fmt(pe.planetRadiusEarth, 2, ' R⊕')}`}
                    </div>
                  </div>
                </div>

                {/* 4. Kinematics & External Catalogs */}
                <div className="border border-[#1C2633] bg-[#0B1016] p-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">3D Kinematics &amp; Coordinates</span>
                    <span className="font-mono text-[10px] text-slate-500">J2000 ICRS</span>
                  </div>
                  <div className="mt-1.5 font-mono text-[11px] tabular-nums text-slate-200">
                    <div>
                      {formatRaHms(detail.star.ra)} · {formatDecDms(detail.star.dec)}
                    </div>
                    <div className="mt-1 text-slate-400">
                      μ {fmt(kin.totalPmMasYr, 1, ' mas/yr')} · v_tan {fmt(kin.vTanKmS, 1, ' km/s')} · RV{' '}
                      {fmt(detail.star.radialVelocityKmS, 1, ' km/s')}
                    </div>
                  </div>
                  <div className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-[#161E29] pt-2 font-mono text-[10px]">
                    <a
                      href={simbadUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-emerald-400 hover:text-emerald-300"
                    >
                      <span>SIMBAD</span>
                      <ExternalLink className="h-2.5 w-2.5" />
                    </a>
                    <span className="text-slate-600">·</span>
                    <a
                      href={aladinUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-emerald-400 hover:text-emerald-300"
                    >
                      <span>Aladin Sky</span>
                      <ExternalLink className="h-2.5 w-2.5" />
                    </a>
                    <span className="text-slate-600">·</span>
                    <a
                      href={exofopUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-amber-400 hover:text-amber-300"
                    >
                      <span>ExoFOP-TESS</span>
                      <ExternalLink className="h-2.5 w-2.5" />
                    </a>
                  </div>
                </div>
              </section>
            );
          })()}

          <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1fr_390px]">
            {/* Left Stage: 3D System Simulator + Interactive Photometry + Spectra + Gemini Dossier */}
            <div className="space-y-6">
              {/* Procedural 3D System Preview */}
              <SystemPreview3D ref={preview3dRef} detail={detail} />

            {/* Photometry & Periodogram Panel */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="font-display text-base font-semibold text-slate-100">
                    Photometric Time-Series & BLS Periodogram
                  </h3>
                  <p className="mt-0.5 font-mono text-xs tabular-nums text-slate-400">
                    {detail.star.epochPhotometry.length} raw epochs · BLS P ={' '}
                    {fmt(detail.dsp.blsPeriodDays, 5, ' d')} · Depth ={' '}
                    {detail.dsp.blsDepthPpm ? `${detail.dsp.blsDepthPpm.toLocaleString()} ppm` : '—'} · SNR ={' '}
                    {detail.dsp.blsSnr.toFixed(2)}
                  </p>
                </div>

                <div className="flex items-center gap-1 border border-[#1C2633] bg-[#05070A] p-1">
                  {(
                    [
                      ['folded', 'Phase-Folded'],
                      ['detrended', 'Detrended'],
                      ['raw', 'Raw G Mag'],
                      ['periodogram', 'BLS Periodogram'],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      onClick={() => setPlotMode(id)}
                      className={`px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                        plotMode === id
                          ? 'bg-emerald-600 text-slate-950 font-semibold'
                          : 'text-slate-400 hover:text-slate-100'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <LightCurvePlot
                mode={plotMode}
                detrended={detail.dsp.detrendedPoints}
                rawPhotometry={detail.star.epochPhotometry}
                periodogram={detail.dsp.periodogram}
                blsPeriodDays={detail.dsp.blsPeriodDays}
                blsDepthPpm={detail.dsp.blsDepthPpm}
                blsDurationHours={detail.dsp.blsDurationHours}
              />

              {/* Interactive Re-Detrending & Period Override Bar */}
              <div className="mt-4 flex flex-wrap items-end gap-3 border-t border-[#1C2633] pt-4">
                <div>
                  <label className="mb-1 block font-mono text-[11px] text-slate-400">Clip Sigma</label>
                  <input
                    type="number"
                    step="0.5"
                    min={1.5}
                    max={8}
                    value={detrendSigma}
                    onChange={(e) => setDetrendSigma(Number(e.target.value))}
                    className="w-20 border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block font-mono text-[11px] text-slate-400">Window (d)</label>
                  <input
                    type="number"
                    min={5}
                    max={120}
                    value={detrendWindow}
                    onChange={(e) => setDetrendWindow(Number(e.target.value))}
                    className="w-20 border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block font-mono text-[11px] text-slate-400">Min P (d)</label>
                  <input
                    type="number"
                    step="0.1"
                    min={0.25}
                    max={20}
                    value={blsMinP}
                    onChange={(e) => setBlsMinP(Number(e.target.value))}
                    className="w-20 border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block font-mono text-[11px] text-slate-400">Max P (d)</label>
                  <input
                    type="number"
                    step="1"
                    min={1}
                    max={60}
                    value={blsMaxP}
                    onChange={(e) => setBlsMaxP(Number(e.target.value))}
                    className="w-20 border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                  />
                </div>
                <button
                  onClick={handleReanalyze}
                  disabled={reanalyzing}
                  className="inline-flex items-center gap-1.5 border border-emerald-500/60 bg-emerald-500/10 px-3.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${reanalyzing ? 'animate-spin' : ''}`} />
                  <span>{reanalyzing ? 'Re-running DSP...' : 'Re-Detrend & Re-Fold'}</span>
                </button>
              </div>
            </section>

            {/* Spectra Analysis Panel */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="font-display text-base font-semibold text-slate-100">
                    Gaia Spectroscopy & Continuum Residuals
                  </h3>
                  <p className="mt-0.5 font-mono text-xs tabular-nums text-slate-400">
                    Max Residual: {detail.dsp.spectralAnalysis.maxDeviationSigma.toFixed(2)}σ · IR Excess:{' '}
                    {detail.dsp.spectralAnalysis.infraredExcessIndex.toFixed(3)} · Spectral Score:{' '}
                    {detail.dsp.spectralAnalysis.spectralAnomalyScore.toFixed(1)}
                  </p>
                </div>

                <div className="flex items-center gap-1 border border-[#1C2633] bg-[#05070A] p-1">
                  <button
                    onClick={() => setSpecMode('xp')}
                    className={`px-2.5 py-1 text-xs font-medium ${
                      specMode === 'xp' ? 'bg-emerald-600 text-slate-950 font-semibold' : 'text-slate-400'
                    }`}
                  >
                    XP Sampled ({detail.star.xpSpectrum.length})
                  </button>
                  <button
                    onClick={() => setSpecMode('rvs')}
                    className={`px-2.5 py-1 text-xs font-medium ${
                      specMode === 'rvs' ? 'bg-emerald-600 text-slate-950 font-semibold' : 'text-slate-400'
                    }`}
                  >
                    RVS ({detail.star.rvsSpectrum.length})
                  </button>
                </div>
              </div>

              <SpectrumPlot
                points={specMode === 'xp' ? detail.star.xpSpectrum : detail.star.rvsSpectrum}
                analysis={detail.dsp.spectralAnalysis}
                titleLabel={specMode === 'xp' ? 'BP/RP XP Sampled' : 'RVS Ca II Triplet'}
              />

              {(detail.dsp.spectralAnalysis.emissionLinesDetected.length > 0 ||
                detail.dsp.spectralAnalysis.absorptionAnomalies.length > 0 ||
                detail.dsp.spectralAnalysis.infraredExcessIndex > 0.2) && (() => {
                const gal = icrsToGalactic(detail.star.ra, detail.star.dec);
                const isXp = specMode === 'xp' || detail.star.rvsSpectrum.length === 0;
                const emissions = detail.dsp.spectralAnalysis.emissionLinesDetected.map((e) =>
                  explainSpectralFeature({
                    wavelengthNm: e.wavelengthNm,
                    sigma: e.sigma,
                    polarity: 'emission',
                    species: e.likelySpecies,
                    teffK: detail.star.teffK,
                    logg: detail.star.logg,
                    galLatDeg: gal.bDeg,
                    isXpSpectrum: isXp,
                  })
                );
                const absorptions = detail.dsp.spectralAnalysis.absorptionAnomalies.map((a) =>
                  explainSpectralFeature({
                    wavelengthNm: a.wavelengthNm,
                    sigma: a.sigma,
                    polarity: 'absorption',
                    species: a.likelySpecies,
                    teffK: detail.star.teffK,
                    logg: detail.star.logg,
                    galLatDeg: gal.bDeg,
                    isXpSpectrum: isXp,
                  })
                );

                const verdictStyle = (verdict: 'expected_photospheric' | 'calibration_caution' | 'genuinely_unusual') => {
                  if (verdict === 'expected_photospheric') {
                    return {
                      label: 'Expected photospheric',
                      text: 'text-slate-400',
                      border: 'border-[#1C2633]',
                    };
                  }
                  if (verdict === 'calibration_caution') {
                    return {
                      label: 'Calibration caution',
                      text: 'text-amber-300',
                      border: 'border-amber-500/35',
                    };
                  }
                  return {
                    label: 'Genuinely unusual',
                    text: 'text-emerald-300',
                    border: 'border-emerald-500/40',
                  };
                };

                return (
                  <div className="mt-4 space-y-4 border-t border-[#1C2633] pt-4 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h4 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                        Spectral Feature Interpretation
                      </h4>
                      <span className="font-mono text-[11px] text-slate-500">
                        Teff {fmt(detail.star.teffK, 0, ' K')} · log g {fmt(detail.star.logg, 2)} · Gal b {gal.bDeg.toFixed(1)}°
                      </span>
                    </div>

                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                      <div>
                        <p className="mb-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-amber-400">
                          Emission Features ({emissions.length})
                        </p>
                        {emissions.length === 0 ? (
                          <p className="font-mono text-[11px] text-slate-500">No emission spikes above +3.6σ.</p>
                        ) : (
                          <div className="space-y-2">
                            {emissions.map((item, i) => {
                              const vs = verdictStyle(item.verdict);
                              return (
                                <div key={i} className={`border ${vs.border} bg-[#05070A] p-2.5`}>
                                  <div className="flex flex-wrap items-center justify-between gap-1 font-mono text-[11px] tabular-nums">
                                    <span className="font-semibold text-amber-300">
                                      {item.wavelengthNm.toFixed(1)} nm · +{item.sigma.toFixed(1)}σ · {item.species}
                                    </span>
                                    <span className={vs.text}>{vs.label}</span>
                                  </div>
                                  <p className="mt-1 font-medium text-slate-200">{item.shortLabel}</p>
                                  <p className="mt-0.5 leading-relaxed text-slate-400">{item.explanation}</p>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>

                      <div>
                        <p className="mb-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-emerald-400">
                          Absorption Features ({absorptions.length})
                        </p>
                        {absorptions.length === 0 ? (
                          <p className="font-mono text-[11px] text-slate-500">No absorption troughs below -3.8σ.</p>
                        ) : (
                          <div className="space-y-2">
                            {absorptions.map((item, i) => {
                              const vs = verdictStyle(item.verdict);
                              return (
                                <div key={i} className={`border ${vs.border} bg-[#05070A] p-2.5`}>
                                  <div className="flex flex-wrap items-center justify-between gap-1 font-mono text-[11px] tabular-nums">
                                    <span className="font-semibold text-slate-200">
                                      {item.wavelengthNm.toFixed(1)} nm · -{item.sigma.toFixed(1)}σ · {item.species}
                                    </span>
                                    <span className={vs.text}>{vs.label}</span>
                                  </div>
                                  <p className="mt-1 font-medium text-slate-200">{item.shortLabel}</p>
                                  <p className="mt-0.5 leading-relaxed text-slate-400">{item.explanation}</p>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </div>

                    {detail.dsp.spectralAnalysis.infraredExcessIndex > 0.2 && (
                      <div className="border border-amber-500/35 bg-[#05070A] p-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-1 font-mono text-[11px] tabular-nums">
                          <span className="font-semibold text-amber-300">
                            Red / Near-IR Continuum Slope · Index {detail.dsp.spectralAnalysis.infraredExcessIndex.toFixed(3)}
                          </span>
                          <span className="text-slate-400">
                            {detail.star.teffK !== null && detail.star.teffK < 3900
                              ? 'Expected cool M-dwarf slope'
                              : 'Possible dust / reddening / red companion'}
                          </span>
                        </div>
                        <p className="mt-1 leading-relaxed text-slate-400">
                          {detail.star.teffK !== null && detail.star.teffK < 3900
                            ? 'Very cool M-type photospheres naturally peak in the near-infrared; this red slope is expected and does not by itself require circumstellar dust.'
                            : 'Rising flux toward 850–1000 nm in a warmer star can indicate warm circumstellar dust, interstellar extinction/reddening, or an unresolved cool K/M companion.'}
                        </p>
                      </div>
                    )}
                  </div>
                );
              })()}
            </section>

            {/* STOLAS Astrophysical Prognosis */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-[#1C2633] pb-3">
                <div>
                  <h3 className="font-display text-base font-semibold text-slate-100">
                    STOLAS Astrophysical Prognosis
                  </h3>
                  <p className="mt-0.5 text-xs text-slate-400">
                    Multi-modal synthesis of light curve, orbit, companion hierarchy, spectral diagnostics, and catalog context.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    onClick={handleAiReview}
                    disabled={aiLoading}
                    className="inline-flex items-center gap-1.5 bg-amber-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition-colors hover:bg-amber-400 disabled:opacity-50 whitespace-nowrap shrink-0"
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    <span>
                      {aiLoading
                        ? 'Consulting STOLAS...'
                        : detail.geminiDossier
                          ? 'Refresh STOLAS Prognosis'
                          : 'Ask STOLAS for Prognosis'}
                    </span>
                  </button>
                  {onTalkToStolas && (
                    <button
                      type="button"
                      onClick={() => onTalkToStolas(detail.id)}
                      className="inline-flex items-center gap-1.5 border border-emerald-500/60 bg-emerald-500/10 px-3.5 py-2 text-xs font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/20 whitespace-nowrap shrink-0"
                    >
                      <MessageSquare className="h-3.5 w-3.5" />
                      <span>Talk to STOLAS</span>
                    </button>
                  )}
                </div>
              </div>

              {aiError && (
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-300">
                  <span>{aiError}</span>
                  {onNavigateGuide && (
                    <button
                      type="button"
                      onClick={onNavigateGuide}
                      className="inline-flex items-center gap-1.5 border border-amber-500/60 bg-amber-500/15 px-2.5 py-1 font-mono text-[11px] text-amber-300 hover:bg-amber-500/25 whitespace-nowrap shrink-0"
                    >
                      <Settings className="h-3 w-3" />
                      <span>Open API Setup Guide</span>
                    </button>
                  )}
                </div>
              )}

              {!detail.geminiDossier ? (
                <p className="py-4 text-sm text-slate-400">
                  Click <strong>Ask STOLAS for Prognosis</strong> for a structured astrophysical assessment, or{' '}
                  <strong>Talk to STOLAS</strong> to open an interactive follow-up conversation saved in your STOLAS archive.
                </p>
              ) : (
                <div className="space-y-4 text-sm">
                  <div>
                    <div className="font-mono text-xs text-slate-400">
                      STOLAS Primary Hypothesis · Confidence:{' '}
                      <span className="text-emerald-400">{detail.geminiDossier.classificationConfidence}</span> ·{' '}
                      <span>{detail.geminiDossier.modelUsed}</span>
                    </div>
                    <p className="mt-1.5 font-medium text-slate-100">
                      {detail.geminiDossier.primaryHypothesis}
                    </p>
                  </div>

                  <div className="grid grid-cols-1 gap-4 border-t border-[#1C2633] pt-4 md:grid-cols-2">
                    <div>
                      <h4 className="text-xs font-semibold text-slate-300">Physical Interpretation</h4>
                      <p className="mt-1 text-xs leading-relaxed text-slate-300">
                        {detail.geminiDossier.physicalInterpretation}
                      </p>
                    </div>
                    <div>
                      <h4 className="text-xs font-semibold text-slate-300">Binary False-Positive Assessment</h4>
                      <p className="mt-1 text-xs leading-relaxed text-slate-300">
                        {detail.geminiDossier.binaryFalsePositiveAssessment}
                      </p>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 border-t border-[#1C2633] pt-4 md:grid-cols-2">
                    <div>
                      <h4 className="text-xs font-semibold text-amber-400">Alternative Explanations</h4>
                      <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-300">
                        {detail.geminiDossier.alternativeExplanations.map((item, idx) => (
                          <li key={idx}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    <div>
                      <h4 className="text-xs font-semibold text-emerald-400">Recommended Follow-Up</h4>
                      <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-300">
                        {detail.geminiDossier.recommendedFollowUp.map((item, idx) => (
                          <li key={idx}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                </div>
              )}
            </section>
          </div>

          {/* Right Column: Multiple-System Hierarchy, Physical Estimates, Binary Vetting, NASA Match & Notes */}
          <aside className="space-y-6">
            {/* Hierarchical Multiple-Star Architecture */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-4">
              <div className="mb-3 flex items-center justify-between border-b border-[#1C2633] pb-2">
                <h3 className="font-display text-sm font-semibold text-slate-100">
                  System Multiplicity & Companions
                </h3>
                <span
                  className={`font-mono text-xs font-semibold ${
                    detail.dsp.multipleSystem.champagneAlert
                      ? 'text-amber-300'
                      : detail.multiplicityOrder >= 3
                        ? 'text-amber-400'
                        : 'text-slate-300'
                  }`}
                >
                  {detail.dsp.multipleSystem.multiplicityLabel} ({detail.dsp.multipleSystem.multiplicityOrder}★)
                </span>
              </div>

              {detail.dsp.multipleSystem.champagneAlert && (
                <div className="mb-3 border border-amber-400/70 bg-amber-500/15 p-2.5 font-mono text-xs font-semibold text-amber-300">
                  HIGH-ORDER HIERARCHY: {detail.dsp.multipleSystem.multiplicityOrder}-component gravitationally bound system candidate
                </div>
              )}

              <p className="text-xs leading-relaxed text-slate-300">
                {detail.dsp.multipleSystem.summary}
              </p>

              {detail.dsp.multipleSystem.resolvedCompanions.length > 0 && (
                <div className="mt-3 max-h-48 divide-y divide-[#161E29] overflow-y-auto border-t border-[#1C2633] pt-2 font-mono text-[11px] tabular-nums">
                  {detail.dsp.multipleSystem.resolvedCompanions.map((comp) => (
                    <div key={comp.sourceId} className="py-1.5">
                      <div className="flex items-center justify-between text-slate-200">
                        <span className="font-semibold">{comp.label}</span>
                        <span className="text-amber-400">{comp.projectedSepAu.toLocaleString()} AU</span>
                      </div>
                      <div className="mt-0.5 text-[10px] text-slate-400">
                        {comp.componentType === 'resolved_comoving'
                          ? `Gaia ${comp.sourceId} · ${comp.separationArcsec}" · Δμ ${comp.pmDiffMasYr} mas/yr · Teff ${fmt(comp.teffK, 0, ' K')}`
                          : `${comp.componentType.replace(/_/g, ' ')} · M ~ ${fmt(comp.massSolar, 2, ' M☉')}`}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>

            {/* Derived Physical Estimates */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-4">
              <h3 className="mb-3 border-b border-[#1C2633] pb-2 font-display text-sm font-semibold text-slate-100">
                Derived Companion & Host Parameters
              </h3>
              <dl className="divide-y divide-[#161E29] font-mono text-xs tabular-nums">
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Orbital Period</dt>
                  <dd className="text-slate-100">{fmt(detail.dsp.physicalEstimates.orbitalPeriodDays, 5, ' d')}</dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Semi-Major Axis</dt>
                  <dd className="text-slate-100">{fmt(detail.dsp.physicalEstimates.semiMajorAxisAu, 4, ' AU')}</dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Est. Planet Radius</dt>
                  <dd className="text-emerald-400">
                    {detail.dsp.physicalEstimates.planetRadiusEarth !== null
                      ? `${detail.dsp.physicalEstimates.planetRadiusEarth.toFixed(2)} R⊕ (${detail.dsp.physicalEstimates.planetRadiusJupiter?.toFixed(2)} RJ)`
                      : '—'}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Plausible Mass Range</dt>
                  <dd className="text-slate-100">
                    {detail.dsp.physicalEstimates.massMinEarth !== null &&
                    detail.dsp.physicalEstimates.massMaxEarth !== null
                      ? `${detail.dsp.physicalEstimates.massMinEarth}–${detail.dsp.physicalEstimates.massMaxEarth} M⊕`
                      : '—'}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Dark Companion M2</dt>
                  <dd className="text-amber-400">
                    {fmt(detail.dsp.physicalEstimates.companionMinMassSolar, 4, ' M☉')}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Binary Mass Function</dt>
                  <dd className="text-slate-200">
                    {detail.dsp.physicalEstimates.massFunctionSolar !== null
                      ? `${detail.dsp.physicalEstimates.massFunctionSolar.toExponential(3)} M☉`
                      : '—'}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Equilibrium Temp</dt>
                  <dd className="text-slate-100">
                    {detail.dsp.physicalEstimates.equilibriumTempK
                      ? `${detail.dsp.physicalEstimates.equilibriumTempK} K (${
                          detail.dsp.physicalEstimates.equilibriumTempC !== null &&
                          detail.dsp.physicalEstimates.equilibriumTempC !== undefined
                            ? `${detail.dsp.physicalEstimates.equilibriumTempC >= 0 ? '+' : ''}${detail.dsp.physicalEstimates.equilibriumTempC} °C`
                            : `${detail.dsp.physicalEstimates.equilibriumTempK - 273} °C`
                        })`
                      : '—'}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Insolation / Zone</dt>
                  <dd className="text-slate-200">
                    {detail.dsp.physicalEstimates.insolationEarth !== null &&
                    detail.dsp.physicalEstimates.insolationEarth !== undefined
                      ? `${detail.dsp.physicalEstimates.insolationEarth.toLocaleString()} S⊕ (${detail.dsp.physicalEstimates.habitableZoneStatus ?? '—'})`
                      : '—'}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Distance / Parallax</dt>
                  <dd className="text-slate-100">
                    {detail.distanceLy ? `${detail.distanceLy.toLocaleString()} ly` : '—'} ·{' '}
                    {fmt(detail.star.parallaxMas, 2, ' mas')}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Host Teff / log g</dt>
                  <dd className="text-slate-200">
                    {fmt(detail.star.teffK, 0, ' K')} / {fmt(detail.star.logg, 2)}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Abs Mag M_G / [Fe/H]</dt>
                  <dd className="text-slate-200">
                    {fmt(computeAbsoluteMagG(detail.star.photGMeanMag, detail.star.distancePc), 2)} /{' '}
                    {fmt(detail.star.feh, 2, ' dex')}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Host R★ / M★ / L★</dt>
                  <dd className="text-slate-200">
                    {fmt(detail.star.radiusSolar, 2, ' R☉')} / {fmt(detail.star.massSolar, 2, ' M☉')} /{' '}
                    {fmt(detail.star.luminositySolar, 2, ' L☉')}
                  </dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-slate-400">Gaia RUWE / RV Amp</dt>
                  <dd className="text-slate-200">
                    {fmt(detail.star.ruwe, 2)} / {fmt(detail.star.rvAmplitudeRobustKmS, 2, ' km/s')}
                  </dd>
                </div>
              </dl>

              {(detail.star.dr4ExoplanetProba !== null && detail.star.dr4ExoplanetProba !== undefined) ||
              (detail.star.dr4Mass2Solar !== null && detail.star.dr4Mass2Solar !== undefined) ||
              (detail.star.dr4MultiplicityPairs !== null && detail.star.dr4MultiplicityPairs !== undefined) ||
              (detail.star.dr4CompactMassRatio !== null && detail.star.dr4CompactMassRatio !== undefined) ||
              detail.star.dr4VariableBestClass ? (
                <div className="mt-3 border-t border-[#1C2633] pt-3">
                  <p className="mb-1.5 font-mono text-[11px] font-semibold text-emerald-400">
                    Gaia DR4 Extended Catalogs
                  </p>
                  <dl className="divide-y divide-[#161E29] font-mono text-[11px] tabular-nums">
                    {detail.star.dr4ExoplanetProba !== null && detail.star.dr4ExoplanetProba !== undefined && (
                      <div className="flex justify-between py-1">
                        <dt className="text-slate-400">DR4 Exoplanet HRD Prob</dt>
                        <dd className="text-emerald-300">{(detail.star.dr4ExoplanetProba * 100).toFixed(1)}%</dd>
                      </div>
                    )}
                    {detail.star.dr4Mass2Solar !== null && detail.star.dr4Mass2Solar !== undefined && (
                      <div className="flex justify-between py-1">
                        <dt className="text-slate-400">DR4 nss_masses (m1 / m2)</dt>
                        <dd className="text-slate-200">
                          {fmt(detail.star.dr4Mass1Solar, 2)} / {detail.star.dr4Mass2Solar.toFixed(4)} M☉
                        </dd>
                      </div>
                    )}
                    {detail.star.dr4MultiplicityPairs !== null &&
                      detail.star.dr4MultiplicityPairs !== undefined && (
                        <div className="flex justify-between py-1">
                          <dt className="text-slate-400">DR4 nss_multiplicity Pairs</dt>
                          <dd className="text-amber-300">{detail.star.dr4MultiplicityPairs} bound pairs</dd>
                        </div>
                      )}
                    {detail.star.dr4CompactMassRatio !== null &&
                      detail.star.dr4CompactMassRatio !== undefined && (
                        <div className="flex justify-between py-1">
                          <dt className="text-slate-400">DR4 Compact Min q (M2/M1)</dt>
                          <dd className="text-amber-300">{detail.star.dr4CompactMassRatio.toFixed(3)}</dd>
                        </div>
                      )}
                    {detail.star.dr4VariableBestClass && (
                      <div className="flex justify-between py-1">
                        <dt className="text-slate-400">DR4 Vari Best Class</dt>
                        <dd className="text-slate-200">{detail.star.dr4VariableBestClass}</dd>
                      </div>
                    )}
                  </dl>
                </div>
              ) : null}
            </section>

            {/* Binary & Compact Object Vetting */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-4">
              <div className="mb-3 flex items-center justify-between border-b border-[#1C2633] pb-2">
                <h3 className="font-display text-sm font-semibold text-slate-100">
                  Binary & Compact Object Vetting
                </h3>
                <span
                  className={`font-mono text-[11px] ${
                    detail.dsp.binaryVetting.verdict === 'compact_binary_elevated'
                      ? 'text-amber-400'
                      : detail.dsp.binaryVetting.verdict === 'ordinary_binary_rejected'
                        ? 'text-rose-400'
                        : 'text-emerald-400'
                  }`}
                >
                  {detail.dsp.binaryVetting.verdict.replace(/_/g, ' ')}
                </span>
              </div>

              <dl className="divide-y divide-[#161E29] font-mono text-xs tabular-nums">
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">V-Shape Ratio</dt>
                  <dd className="text-slate-200">{detail.dsp.binaryVetting.vShapeRatio.toFixed(3)}</dd>
                </div>
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">Odd / Even Depth Diff</dt>
                  <dd className="text-slate-200">{detail.dsp.binaryVetting.oddEvenDepthSigma.toFixed(2)}σ</dd>
                </div>
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">Secondary Eclipse SNR</dt>
                  <dd className="text-slate-200">{detail.dsp.binaryVetting.secondaryEclipseSnr.toFixed(2)}</dd>
                </div>
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">Dipper Asymmetry</dt>
                  <dd className="text-slate-200">{detail.dsp.dipAsymmetryIndex.toFixed(3)}</dd>
                </div>
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">Compact Class</dt>
                  <dd className="text-amber-400">
                    {detail.dsp.binaryVetting.compactObjectClass.replace(/_/g, ' ')}
                  </dd>
                </div>
              </dl>

              {detail.dsp.binaryVetting.notes.length > 0 && (
                <ul className="mt-3 space-y-1.5 border-t border-[#1C2633] pt-3 text-xs text-slate-300">
                  {detail.dsp.binaryVetting.notes.map((n, i) => (
                    <li key={i} className="leading-relaxed">
                      • {n}
                    </li>
                  ))}
                </ul>
              )}
            </section>

            {/* Multi-Catalogue Cross-Match (NASA + TESS TOI + Kepler KOI + SIMBAD) */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-4">
              <h3 className="mb-3 border-b border-[#1C2633] pb-2 font-display text-sm font-semibold text-slate-100">
                Multi-Catalogue Cross-Match
              </h3>
              {detail.nasaMatch.matched ? (
                <dl className="divide-y divide-[#161E29] font-mono text-xs tabular-nums">
                  <div className="flex justify-between py-1.5">
                    <dt className="text-slate-400">Confirmed Planet</dt>
                    <dd className="font-semibold text-emerald-400">{detail.nasaMatch.planetName}</dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-slate-400">Method / Year</dt>
                    <dd className="text-slate-200">
                      {detail.nasaMatch.discoveryMethod} ({detail.nasaMatch.discoveryYear ?? '—'})
                    </dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-slate-400">Published Period</dt>
                    <dd className="text-slate-200">{fmt(detail.nasaMatch.orbitalPeriodDays, 5, ' d')}</dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-slate-400">Published Radius</dt>
                    <dd className="text-slate-200">{fmt(detail.nasaMatch.planetRadiusEarth, 2, ' R⊕')}</dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-slate-400">Published Mass</dt>
                    <dd className="text-slate-200">{fmt(detail.nasaMatch.planetMassEarth, 1, ' M⊕')}</dd>
                  </div>
                </dl>
              ) : (
                <p className="text-xs leading-relaxed text-amber-300">
                  No confirmed planet in NASA Exoplanet Archive (<span className="font-mono">pscomppars</span>) by Gaia
                  ID or 6&quot; cone.
                </p>
              )}

              {(() => {
                const otherHits = (detail.nasaMatch.catalogHits ?? []).filter(
                  (h) => h.catalog !== 'NASA Confirmed'
                );
                if (otherHits.length === 0) {
                  return (
                    <p className="mt-2.5 border-t border-[#1C2633] pt-2.5 text-[11px] text-slate-400">
                      Also checked TESS TOI, Kepler KOI, and SIMBAD feature catalogues — no additional external
                      designation within 8&quot;.
                    </p>
                  );
                }
                return (
                  <div className="mt-3 space-y-2 border-t border-[#1C2633] pt-3">
                    <p className="font-mono text-[11px] font-semibold text-cyan-400">
                      Feature Catalogue Hits (TESS / Kepler / SIMBAD)
                    </p>
                    {otherHits.map((hit, idx) => (
                      <div key={idx} className="border border-[#161E29] bg-[#070B10] px-2.5 py-2 font-mono text-[11px]">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-slate-100">
                            {hit.catalog} · {hit.identifier}
                          </span>
                          {hit.separationArcsec !== null && hit.separationArcsec !== undefined && (
                            <span className="text-[10px] text-slate-500">{hit.separationArcsec}&quot;</span>
                          )}
                        </div>
                        <div className="mt-0.5 text-slate-300">{hit.objectType}</div>
                        {hit.details && <div className="mt-0.5 text-[10px] text-slate-400">{hit.details}</div>}
                      </div>
                    ))}
                  </div>
                );
              })()}
            </section>

            {/* Analyst Notes */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-4">
              <h3 className="mb-2 font-display text-sm font-semibold text-slate-100">Analyst Notes</h3>
              <textarea
                rows={4}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Log follow-up ideas, TESS sector cross-checks, or orbital notes..."
                className="w-full border border-[#1C2633] bg-[#05070A] p-2.5 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
              />
              <button
                onClick={handleSaveNotes}
                disabled={savingNotes}
                className="mt-2 inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-emerald-500/60"
              >
                <Save className="h-3.5 w-3.5 text-emerald-400" />
                <span>{savingNotes ? 'Saving...' : 'Save Notes'}</span>
              </button>
            </section>
          </aside>
        </div>
        </>
      )}
    </div>
  );
};

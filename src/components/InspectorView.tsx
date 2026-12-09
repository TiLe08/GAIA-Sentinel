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
  Satellite,
  Download,
} from 'lucide-react';
import {
  api,
  classToneText,
  detectionMethodToneText,
  fmt,
  formatClassLabel,
  formatDetectionMethodLabel,
  formatNoveltyLabel,
} from '../lib/api.ts';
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
import type {
  BodyDetectionMechanism,
  CandidateDetail,
  CandidateSummary,
  DetectedPlanetaryBody,
  ObservatoryCrossCheckResult,
} from '../shared/types.ts';
import {
  GaiaHrCmdPlot,
  KeplerianRvPlot,
  LightCurvePlot,
  PhotometricSedPlot,
  SpectrumPlot,
} from './ScientificPlots.tsx';
import { SystemPreview3D, type SystemPreview3DHandle } from './SystemPreview3D.tsx';
import { FieldLabel, SettingTip } from './InfoTooltip.tsx';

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

  const [plotMode, setPlotMode] = useState<
    'folded' | 'detrended' | 'raw' | 'periodogram' | 'rv_orbit' | 'hr_cmd' | 'sed'
  >('folded');
  const [selectedFoldBodyKey, setSelectedFoldBodyKey] = useState<string>('primary');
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
  const [refreshingCatalogs, setRefreshingCatalogs] = useState(false);
  const [includeStolasInPdf, setIncludeStolasInPdf] = useState<boolean>(() => {
    try {
      const saved = window.localStorage.getItem('gaia_sentinel_pdf_include_stolas');
      return saved === null ? true : saved === 'true';
    } catch {
      return true;
    }
  });
  const [obsCheck, setObsCheck] = useState<ObservatoryCrossCheckResult | null>(null);
  const [obsChecking, setObsChecking] = useState(false);
  const [enriching, setEnriching] = useState(false);
  const [enrichSummary, setEnrichSummary] = useState<{
    sourcesQueried: string[];
    addedItems: string[];
  } | null>(null);
  const obsPanelRef = useRef<HTMLElement | null>(null);

  const navOrder = discoveryQueueIds.length > 0 ? discoveryQueueIds : recentList.map((c) => c.id);
  const currentIndex = candidateId !== null ? navOrder.indexOf(candidateId) : -1;
  const prevId = currentIndex > 0 ? navOrder[currentIndex - 1] : null;
  const nextId = currentIndex >= 0 && currentIndex < navOrder.length - 1 ? navOrder[currentIndex + 1] : null;

  useEffect(() => {
    setConfirmRemove(false);
    setObsCheck(null);
    setEnrichSummary(null);
    setSelectedFoldBodyKey('primary');
  }, [candidateId]);

  const toggleIncludeStolasInPdf = (next: boolean) => {
    setIncludeStolasInPdf(next);
    try {
      window.localStorage.setItem('gaia_sentinel_pdf_include_stolas', String(next));
    } catch {
      // ignore storage errors
    }
  };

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
        // Auto-tune detrend window & BLS period bounds to this target's actual light-curve baseline
        const epochs = candidate.star.epochPhotometry;
        if (epochs.length >= 6) {
          let tMin = Infinity;
          let tMax = -Infinity;
          for (const ep of epochs) {
            if (ep.time < tMin) tMin = ep.time;
            if (ep.time > tMax) tMax = ep.time;
          }
          const baselineDays = Number.isFinite(tMin) && Number.isFinite(tMax) ? Math.max(2, tMax - tMin) : 30;
          const optWindow = Math.max(8, Math.min(35, Math.round(baselineDays * 0.28)));
          const optMaxP = Math.max(15, Math.min(200, Math.round(baselineDays * 0.75)));
          setDetrendSigma(3.5);
          setDetrendWindow(optWindow);
          setBlsMinP(0.4);
          setBlsMaxP(optMaxP);
        }
        if (candidate.star.xpSpectrum.length === 0 && candidate.star.rvsSpectrum.length > 0) {
          setSpecMode('rvs');
        } else {
          setSpecMode('xp');
        }
        // Automatically select the most scientifically informative telemetry plot for this star
        const hasDet = candidate.dsp.detrendedPoints.length > 0;
        const hasRaw = candidate.star.epochPhotometry.length > 0;
        const hasPeriod =
          (candidate.dsp.physicalEstimates.orbitalPeriodDays ?? candidate.star.nssOrbit?.periodDays ?? 0) > 0;
        const hasRvModel =
          hasPeriod &&
          Boolean(
            candidate.star.nssOrbit?.semiAmplitudeKmS ||
              candidate.dsp.physicalEstimates.companionMinMassSolar ||
              candidate.dsp.physicalEstimates.planetRadiusEarth
          );
        if (hasDet && candidate.dsp.blsPeriodDays) {
          setPlotMode('folded');
        } else if (hasDet) {
          setPlotMode('detrended');
        } else if (hasRaw) {
          setPlotMode('raw');
        } else if (hasRvModel) {
          setPlotMode('rv_orbit');
        } else {
          setPlotMode('hr_cmd');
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

  const handleRefreshCatalogs = async () => {
    if (!detail) return;
    setRefreshingCatalogs(true);
    setError(null);
    try {
      const { candidate } = await api.refreshCandidateCatalogs(detail.id);
      setDetail(candidate);
      onStatsChanged();
      const desigCount = candidate.nasaMatch.designations?.length ?? 0;
      const hitCount = candidate.nasaMatch.catalogHits?.length ?? 0;
      setStatusNotice(
        `Re-checked NASA, Gaia DR4 BH/Compact/Planet, TESS/Kepler & SIMBAD (${hitCount} catalogue hits, ${desigCount} designations).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Catalog cross-match refresh failed');
    } finally {
      setRefreshingCatalogs(false);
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

  const handleObservatoryCrossCheck = async (scrollIntoView = false) => {
    if (!detail) return;
    setObsChecking(true);
    setError(null);
    try {
      const { crossCheck } = await api.crossCheckObservatories(detail.id);
      setObsCheck(crossCheck);
      setStatusNotice(
        `Observatory cross-check complete: ${crossCheck.tessSectors.sectors.length} TESS sector(s), ${
          crossCheck.tic.matched ? `TIC ${crossCheck.tic.ticId}` : 'no TIC match'
        }, ${crossCheck.allWise.matched ? 'AllWISE IR matched' : 'no AllWISE match'}.`
      );
      if (scrollIntoView) {
        setTimeout(() => {
          obsPanelRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }, 80);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Multi-observatory cross-check failed');
    } finally {
      setObsChecking(false);
    }
  };

  const handleFetchMoreData = async () => {
    if (!detail) return;
    setEnriching(true);
    setError(null);
    try {
      const prevPhotCount = detail.star.epochPhotometry.length;
      const { candidate, crossCheck, sourcesQueried, addedItems } = await api.enrichCandidate(detail.id);
      setDetail(candidate);
      setObsCheck(crossCheck);
      setEnrichSummary({ sourcesQueried, addedItems });
      onStatsChanged();

      // Auto-upgrade active plots if new epoch photometry, spectra, or multi-band SED photometry just arrived
      if (prevPhotCount === 0 && candidate.star.epochPhotometry.length > 0) {
        if (candidate.dsp.detrendedPoints.length > 0 && candidate.dsp.blsPeriodDays) {
          setPlotMode('folded');
        } else if (candidate.dsp.detrendedPoints.length > 0) {
          setPlotMode('detrended');
        } else {
          setPlotMode('raw');
        }
      } else if (
        candidate.star.epochPhotometry.length === 0 &&
        (crossCheck.allWise.matched || crossCheck.tic.matched) &&
        plotMode === 'hr_cmd'
      ) {
        setPlotMode('sed');
      }

      if (candidate.star.xpSpectrum.length === 0 && candidate.star.rvsSpectrum.length > 0) {
        setSpecMode('rvs');
      } else if (candidate.star.xpSpectrum.length > 0) {
        setSpecMode('xp');
      }

      setStatusNotice(
        addedItems.length > 0
          ? `Deep multi-archive fetch complete (${sourcesQueried.length} sources queried, ${addedItems.length} updates merged & re-analyzed).`
          : `Queried ${sourcesQueried.length} archives (Gaia DR4/DR3, MAST TIC/TESS, AllWISE, NASA, SIMBAD) — target already holds all available telemetry; DSP & ML re-evaluated.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Deep multi-source data fetch failed');
    } finally {
      setEnriching(false);
    }
  };

  const handleExportPdf = async () => {
    if (!detail) return;
    setExportingMode('pdf');
    setError(null);
    try {
      await exportCandidatePdf(
        detail,
        () => preview3dRef.current?.capturePngDataUrl(960, 460) ?? null,
        { includeStolas: includeStolasInPdf }
      );
      setStatusNotice(
        `Exported Observatory Target Dossier PDF for Gaia ${detail.sourceId}${
          includeStolasInPdf && detail.geminiDossier ? ' (with STOLAS evaluation)' : ''
        }.`
      );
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
              const topDesignations = (detail.nasaMatch.designations ?? detail.designations ?? []).slice(0, 4);
              const gaiaFlags = detail.gaiaFlags ?? [];
              return (
                <div className="mt-1.5 space-y-1">
                  <div className="flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums text-slate-400">
                    {topDesignations.length > 0 && (
                      <>
                        <span
                          className="font-semibold text-cyan-300"
                          title={`Existing designations: ${(detail.nasaMatch.designations ?? []).join(' · ')}`}
                        >
                          {topDesignations.join(' · ')}
                        </span>
                        <span aria-hidden="true">·</span>
                      </>
                    )}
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
                    <span aria-hidden="true">·</span>
                    <span className={`font-semibold ${detectionMethodToneText(detail.detectionMethod)}`}>
                      Detected via {formatDetectionMethodLabel(detail.detectionMethod)}
                    </span>
                    {mkClass && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="font-semibold text-amber-300" title={describeSpectralType(mkClass)}>
                          Host {mkClass}
                        </span>
                      </>
                    )}
                    <span aria-hidden="true">·</span>
                    <span className={detail.multiplicityOrder >= 3 ? 'font-semibold text-amber-400' : 'text-slate-300'}>
                      {detail.multiplicityLabel} ({detail.multiplicityOrder}★)
                    </span>
                    <span aria-hidden="true">·</span>
                    <span
                      className={
                        detail.noveltyStatus === 'known_planet'
                          ? 'text-emerald-300'
                          : detail.noveltyStatus === 'known_compact'
                            ? 'font-semibold text-fuchsia-300'
                            : detail.noveltyStatus === 'known_candidate'
                              ? 'font-semibold text-sky-300'
                              : detail.noveltyStatus === 'known_binary'
                                ? 'text-rose-300'
                                : 'text-amber-300'
                      }
                    >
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
                  {gaiaFlags.length > 0 && (
                    <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-sky-300/90">
                      <span className="text-slate-500">Gaia Catalog Flags:</span>
                      {gaiaFlags.map((flag, i) => (
                        <React.Fragment key={flag}>
                          {i > 0 && <span className="text-slate-600">·</span>}
                          <span>{flag}</span>
                        </React.Fragment>
                      ))}
                    </div>
                  )}
                </div>
              );
            })()}
          </div>

          {detail && (
            <div className="flex flex-wrap items-center gap-1.5">
              <SettingTip
                title="Deep Multi-Archive Data Fetch"
                tip="Queries Gaia DR4 & DR3 TAP/DataLink, co-moving companions, MAST TESS/TIC v8, IRSA AllWISE, NASA Exoplanet Archive, and SIMBAD to pull missing telemetry and re-run DSP + ML analysis."
              >
                <button
                  onClick={() => void handleFetchMoreData()}
                  disabled={enriching}
                  className="inline-flex items-center gap-1.5 border border-amber-500/60 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-300 transition-colors hover:bg-amber-500/20 disabled:opacity-50 whitespace-nowrap shrink-0"
                >
                  <Download className={`h-3.5 w-3.5 ${enriching ? 'animate-bounce' : ''}`} />
                  <span>{enriching ? 'Fetching Multi-Archive Data...' : 'Fetch More Data'}</span>
                </button>
              </SettingTip>
              <SettingTip
                title="External Observatory Cross-Check"
                tip="Checks live TESS observing sectors, TIC v8 crowding contamination, AllWISE mid-infrared dust excess, Kepler/K2 alerts, and SIMBAD X-ray/UV/radio counterparts."
              >
                <button
                  onClick={() => handleObservatoryCrossCheck(true)}
                  disabled={obsChecking}
                  className="inline-flex items-center gap-1.5 border border-cyan-500/60 bg-cyan-500/10 px-2.5 py-1.5 text-xs font-medium text-cyan-300 transition-colors hover:bg-cyan-500/20 disabled:opacity-50 whitespace-nowrap shrink-0"
                >
                  <Satellite className={`h-3.5 w-3.5 ${obsChecking ? 'animate-pulse' : ''}`} />
                  <span>{obsChecking ? 'Querying TESS / MAST...' : 'Cross-Check Observatories'}</span>
                </button>
              </SettingTip>
              <div className="inline-flex items-stretch border border-emerald-500/60 bg-emerald-500/10 shrink-0">
                <SettingTip
                  title="Export Observatory Target Dossier PDF"
                  tip="Generates a print-ready A4 PDF report with a top-down orbital schematic on a white background, astrometry, transit windows, follow-up feasibility, plots, and ADQL query."
                >
                  <button
                    onClick={handleExportPdf}
                    disabled={exportingMode !== null}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-emerald-300 transition-colors hover:bg-emerald-500/20 disabled:opacity-50 whitespace-nowrap"
                  >
                    <FileText className="h-3.5 w-3.5" />
                    <span>{exportingMode === 'pdf' ? 'Building PDF...' : 'Target Dossier PDF'}</span>
                  </button>
                </SettingTip>
                <SettingTip
                  title="Include STOLAS Evaluation in PDF"
                  tip={
                    detail.geminiDossier
                      ? 'Toggle whether to append the saved STOLAS astrophysical evaluation section to the exported PDF dossier.'
                      : 'Toggle to include STOLAS evaluation in the PDF once generated below.'
                  }
                >
                  <label className="inline-flex h-full cursor-pointer items-center gap-1.5 border-l border-emerald-500/40 bg-[#071110] px-2 py-1.5 font-mono text-[10px] text-slate-300 hover:text-emerald-200 whitespace-nowrap select-none">
                    <input
                      type="checkbox"
                      checked={includeStolasInPdf}
                      onChange={(e) => toggleIncludeStolasInPdf(e.target.checked)}
                      className="h-3 w-3 accent-emerald-500"
                    />
                    <span>+ STOLAS</span>
                  </label>
                </SettingTip>
              </div>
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
        {enrichSummary && (
          <div className="mt-2.5 border border-amber-500/35 bg-amber-500/5 px-3 py-2 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-amber-300">
                Multi-Archive Data Acquisition Log ({enrichSummary.sourcesQueried.length} sources queried)
              </span>
              <button
                type="button"
                onClick={() => setEnrichSummary(null)}
                className="font-mono text-[10px] text-slate-400 hover:text-slate-200"
              >
                Dismiss
              </button>
            </div>
            {enrichSummary.addedItems.length > 0 ? (
              <ul className="mt-1.5 space-y-0.5 font-mono text-[11px] text-slate-300">
                {enrichSummary.addedItems.map((item, idx) => (
                  <li key={idx} className="flex items-start gap-1.5">
                    <span className="text-emerald-400">+</span>
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-1 font-mono text-[11px] text-slate-400">
                All queried archives ({enrichSummary.sourcesQueried.join(', ')}) returned no additional missing fields; DSP, vetting, and neural scoring were refreshed.
              </p>
            )}
          </div>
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
                  <div className="mt-2 flex items-center justify-between gap-2 font-mono text-[10px]">
                    <span className={`truncate font-semibold ${detectionMethodToneText(detail.detectionMethod)}`}>
                      Method: {formatDetectionMethodLabel(detail.detectionMethod)}
                    </span>
                  </div>
                  <p className="mt-0.5 truncate font-mono text-[10px] text-slate-400" title={detail.confidenceBasis}>
                    {detail.confidenceBasis}
                  </p>
                </div>

                {/* 2. Host Star & Distance */}
                <div className="border border-[#1C2633] bg-[#0B1016] p-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">Host Star &amp; Distance</span>
                    <span className="font-mono font-semibold text-amber-300">{specType ?? '—'}</span>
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
                      Teff {fmt(detail.star.teffK, 0, ' K')} · M★ {fmt(detail.star.massSolar, 2, ' M☉')} · R★{' '}
                      {fmt(detail.star.radiusSolar, 2, ' R☉')}
                    </div>
                  </div>
                </div>

                {/* 3. Primary Orbiting Body */}
                <div className="border border-[#1C2633] bg-[#0B1016] p-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">
                      {detail.primaryClass === 'brown_dwarf'
                        ? 'Brown Dwarf Orbit'
                        : detail.primaryClass === 'compact_binary'
                          ? 'Compact Remnant Orbit'
                          : detail.primaryClass === 'dust_dipper'
                            ? 'Dust / Debris Zone'
                            : 'Primary Planet Orbit'}
                    </span>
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
                      {pe.companionMinMassSolar !== null &&
                      (detail.primaryClass === 'brown_dwarf' || detail.primaryClass === 'compact_binary')
                        ? detail.primaryClass === 'brown_dwarf'
                          ? `${(pe.companionMinMassSolar * 1047.56).toFixed(1)} M_Jup`
                          : `${pe.companionMinMassSolar.toFixed(2)} M☉`
                        : pe.equilibriumTempK !== null
                          ? `${pe.equilibriumTempK} K`
                          : fmt(pe.orbitalPeriodDays, 2, ' d')}
                    </span>
                    {pe.equilibriumTempK !== null &&
                    (detail.primaryClass === 'brown_dwarf' || detail.primaryClass === 'compact_binary') ? (
                      <span className="text-xs text-slate-400">Teq {pe.equilibriumTempK} K</span>
                    ) : pe.equilibriumTempC !== null && pe.equilibriumTempC !== undefined ? (
                      <span className="text-xs text-slate-400">
                        ({pe.equilibriumTempC >= 0 ? '+' : ''}
                        {pe.equilibriumTempC} °C)
                      </span>
                    ) : null}
                  </div>
                  <div className="mt-1.5 space-y-0.5 font-mono text-[11px] tabular-nums text-slate-400">
                    <div>
                      P = {fmt(pe.orbitalPeriodDays, 3, ' d')} · a = {fmt(pe.semiMajorAxisAu, 4, ' AU')}
                    </div>
                    <div className="text-[10px] text-slate-500">
                      {pe.companionMinMassSolar !== null
                        ? `M2 ≥ ${pe.companionMinMassSolar.toFixed(4)} M☉ (${(pe.companionMinMassSolar * 1047.56).toFixed(1)} M_Jup)`
                        : `Rp ${fmt(pe.planetRadiusEarth, 2, ' R⊕')} · S ${
                            pe.insolationEarth !== null && pe.insolationEarth !== undefined
                              ? `${pe.insolationEarth.toLocaleString()} S⊕`
                              : '—'
                          }`}
                    </div>
                  </div>
                </div>

                {/* 4. Host Kinematics & External Catalogs */}
                <div className="border border-[#1C2633] bg-[#0B1016] p-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-slate-400">Host Kinematics &amp; Sky</span>
                    <span className="font-mono text-[10px] text-slate-500">
                      l {gal.lDeg.toFixed(1)}°, b {gal.bDeg >= 0 ? '+' : ''}
                      {gal.bDeg.toFixed(1)}°
                    </span>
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

              {/* Domain-Separated Orbiting Components: (1) Planets & Brown Dwarfs, (2) Circumstellar Dust & Mid-IR */}
              {(() => {
                const allBodies: DetectedPlanetaryBody[] = detail.dsp.detectedBodies ?? [];
                const substellarBodies = allBodies.filter(
                  (b) => b.bodyType === 'planet' || b.bodyType === 'brown_dwarf'
                );
                const dustBodies = allBodies.filter((b) => b.bodyType === 'dust_clump');
                const ttv = detail.dsp.ttvAnalysis ?? null;
                const knownPlanets = detail.nasaMatch.planets ?? [];
                const hasBrownDwarf =
                  detail.primaryClass === 'brown_dwarf' ||
                  detail.detectedCategories.includes('brown_dwarf') ||
                  substellarBodies.some((b) => b.bodyType === 'brown_dwarf');
                const hasDustClass =
                  detail.primaryClass === 'dust_dipper' ||
                  detail.detectedCategories.includes('dust_dipper') ||
                  dustBodies.length > 0;
                const showDustSection =
                  hasDustClass ||
                  detail.dsp.aperiodicDipCount > 0 ||
                  detail.dsp.spectralAnalysis.infraredExcessIndex > 0.25 ||
                  Boolean(obsCheck?.allWise.matched);

                const mechLabel = (m: BodyDetectionMechanism, pass?: number | null): string => {
                  switch (m) {
                    case 'transit_bls':
                      return 'Transit Photometry (BLS #1)';
                    case 'transit_bls_multipass':
                      return `Transit Photometry (BLS #${pass ?? 2})`;
                    case 'gaia_transit_catalog':
                      return 'Transit Photometry (Gaia Catalog)';
                    case 'rv_nss_orbit':
                      return detail.star.nssOrbit?.nssSolutionType
                        ? `Radial Velocity · Gaia NSS (${detail.star.nssOrbit.nssSolutionType})`
                        : 'Radial Velocity · Gaia NSS';
                    case 'astrometric_nss':
                      return detail.star.nssOrbit?.nssSolutionType
                        ? `Astrometry · Gaia NSS (${detail.star.nssOrbit.nssSolutionType})`
                        : 'Astrometry · Gaia NSS';
                    case 'multi_mechanism':
                      return 'Transit + RV / Astrometry Fusion';
                    case 'ttv_perturber':
                      return 'Transit Timing Variations (TTV O−C)';
                    case 'rv_excess_outer':
                      return 'Radial Velocity Scatter Excess';
                    case 'astrometric_ruwe_outer':
                      return 'Astrometric RUWE Wobble';
                    case 'dust_clump':
                      return 'Aperiodic Dimming / Mid-IR';
                    case 'catalog_external':
                      return 'External Archive Catalog';
                  }
                };

                const hasEpochData = detail.dsp.detrendedPoints.length > 0;

                return (
                  <>
                    {/* SECTION 1: PLANETS & SUBSTELLAR BODIES ONLY */}
                    {(substellarBodies.length > 0 || ttv?.analyzed || knownPlanets.length >= 2) && (
                      <section className="border border-[#1C2633] bg-[#0B1016] p-5">
                        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2 border-b border-[#161E29] pb-2.5">
                          <div>
                            <div className="font-mono text-[10px] uppercase tracking-wider text-emerald-400">
                              Orbiting Substellar Components
                            </div>
                            <h3 className="mt-0.5 font-display text-base font-semibold text-slate-100">
                              Planets &amp; Brown Dwarfs ({substellarBodies.length})
                            </h3>
                            <p className="mt-0.5 font-mono text-xs tabular-nums text-slate-400">
                              Each body lists its exact discovery method, orbital solution, physical scale, and catalog
                              provenance (stellar companions &amp; dust belts are shown separately).
                            </p>
                          </div>
                          {knownPlanets.length >= 2 && (
                            <span className="font-mono text-xs text-emerald-400">
                              Archive lists {knownPlanets.length} known planets
                            </span>
                          )}
                        </div>

                        {substellarBodies.length > 0 && (
                          <div className="overflow-x-auto border border-[#1C2633]">
                            <table className="w-full text-left font-mono text-xs tabular-nums">
                              <thead className="border-b border-[#1C2633] bg-[#070B10] text-[11px] text-slate-400">
                                <tr>
                                  <th className="px-3 py-2 font-medium">Body</th>
                                  <th className="px-3 py-2 font-medium">Discovery Method</th>
                                  <th className="px-3 py-2 text-right font-medium">Period / a</th>
                                  <th className="px-3 py-2 text-right font-medium">Radius / Mass</th>
                                  <th className="px-3 py-2 text-right font-medium">Teq / HZ</th>
                                  <th className="px-3 py-2 text-right font-medium">Signal</th>
                                  <th className="px-3 py-2 font-medium">Catalog / Gaia Flag</th>
                                  <th className="px-3 py-2 text-right font-medium">Inspect</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-[#141D28]">
                                {substellarBodies.map((b, idx) => {
                                  const origIdx = allBodies.indexOf(b);
                                  const bodyKey = `${b.designation}-${origIdx >= 0 ? origIdx : idx}`;
                                  const canFold =
                                    hasEpochData &&
                                    b.periodDays !== null &&
                                    b.periodDays > 0 &&
                                    (b.mechanism === 'transit_bls' ||
                                      b.mechanism === 'transit_bls_multipass' ||
                                      b.mechanism === 'multi_mechanism' ||
                                      b.mechanism === 'gaia_transit_catalog');
                                  const isFoldSelected =
                                    (selectedFoldBodyKey === 'primary' && idx === 0 && canFold) ||
                                    selectedFoldBodyKey === bodyKey;

                                  return (
                                    <tr key={bodyKey} className="hover:bg-[#101720]">
                                      <td className="px-3 py-2.5">
                                        <div className="font-semibold text-slate-100">
                                          {b.bodyType === 'brown_dwarf'
                                            ? `Companion ${b.designation}`
                                            : `Planet ${b.designation}`}
                                        </div>
                                        <div
                                          className={`text-[10px] ${
                                            b.bodyType === 'brown_dwarf' ? 'text-orange-300' : 'text-emerald-300/90'
                                          }`}
                                        >
                                          {b.bodyType === 'brown_dwarf'
                                            ? 'Brown Dwarf'
                                            : b.vettingStatus === 'tentative_perturber'
                                              ? 'Inferred Perturber'
                                              : 'Exoplanet'}
                                        </div>
                                      </td>
                                      <td className="px-3 py-2.5">
                                        <div className={`font-semibold ${detectionMethodToneText(b.mechanism)}`}>
                                          {mechLabel(b.mechanism, b.blsPassIndex)}
                                        </div>
                                        <div
                                          className="max-w-[270px] truncate text-[10px] text-slate-500"
                                          title={b.summary}
                                        >
                                          {b.summary}
                                        </div>
                                      </td>
                                      <td className="px-3 py-2.5 text-right">
                                        <div className="text-slate-100">
                                          {b.periodDays !== null ? `${b.periodDays.toFixed(3)} d` : 'Unconstrained'}
                                        </div>
                                        <div className="text-[10px] text-slate-400">
                                          {b.semiMajorAxisAu !== null ? `${b.semiMajorAxisAu.toFixed(4)} AU` : '—'}
                                        </div>
                                      </td>
                                      <td className="px-3 py-2.5 text-right">
                                        <div className="text-slate-100">
                                          {b.radiusEarth !== null
                                            ? `${b.radiusEarth.toFixed(2)} R⊕`
                                            : b.massJupiter !== null
                                              ? `${b.massJupiter.toFixed(2)} M_Jup`
                                              : b.massSolar !== null
                                                ? `${b.massSolar.toFixed(3)} M☉`
                                                : '—'}
                                        </div>
                                        <div className="text-[10px] text-slate-400">
                                          {b.bulkDensityGCm3
                                            ? `ρ ${b.bulkDensityGCm3} g/cm³ · ${b.massJupiter ?? '—'} M_Jup`
                                            : b.massSolar !== null && b.massJupiter !== null
                                              ? `${b.massSolar.toFixed(4)} M☉`
                                              : b.massMinEarth && b.massMaxEarth
                                                ? `${b.massMinEarth.toLocaleString()}–${b.massMaxEarth.toLocaleString()} M⊕`
                                                : b.transitDepthPpm
                                                  ? `${b.transitDepthPpm.toLocaleString()} ppm`
                                                  : '—'}
                                        </div>
                                      </td>
                                      <td className="px-3 py-2.5 text-right">
                                        <div className="text-slate-100">
                                          {b.equilibriumTempK !== null ? `${b.equilibriumTempK} K` : '—'}
                                        </div>
                                        <div
                                          className={`text-[10px] ${
                                            b.habitableZoneStatus === 'Habitable Zone'
                                              ? 'font-semibold text-emerald-400'
                                              : b.habitableZoneStatus === 'Hot Interior'
                                                ? 'text-amber-400'
                                                : 'text-slate-400'
                                          }`}
                                        >
                                          {b.habitableZoneStatus ?? '—'}
                                        </div>
                                      </td>
                                      <td className="px-3 py-2.5 text-right">
                                        <div className="font-semibold text-slate-100">{b.snrOrSignificance}</div>
                                        <div className="text-[10px] text-slate-400">
                                          {b.significanceUnit.replace(/_/g, ' ')}
                                        </div>
                                      </td>
                                      <td className="px-3 py-2.5">
                                        {b.noveltyTag === 'known_confirmed' ? (
                                          <span className="text-emerald-300">
                                            Known · {b.matchedCatalogName ?? 'Confirmed'}
                                          </span>
                                        ) : b.noveltyTag === 'known_candidate' ? (
                                          <span className="text-sky-300">
                                            Flagged · {b.matchedCatalogName ?? 'Catalog'}
                                          </span>
                                        ) : (
                                          <span className="text-amber-300">Novel / Unmatched</span>
                                        )}
                                      </td>
                                      <td className="px-3 py-2.5 text-right">
                                        {canFold ? (
                                          <button
                                            type="button"
                                            onClick={() => {
                                              setSelectedFoldBodyKey(bodyKey);
                                              setPlotMode('folded');
                                            }}
                                            className={`px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                                              isFoldSelected
                                                ? 'bg-emerald-600 text-slate-950 font-semibold'
                                                : 'border border-[#1C2633] bg-[#070B10] text-slate-300 hover:border-emerald-500/60 hover:text-emerald-300'
                                            }`}
                                          >
                                            {isFoldSelected ? 'Folded' : 'Fold LC'}
                                          </button>
                                        ) : b.mechanism === 'rv_nss_orbit' || b.mechanism === 'astrometric_nss' ? (
                                          <button
                                            type="button"
                                            onClick={() => setPlotMode('rv_orbit')}
                                            className="border border-[#1C2633] bg-[#070B10] px-2 py-1 text-[11px] font-medium text-sky-300 hover:border-sky-500/60 whitespace-nowrap"
                                          >
                                            RV Curve
                                          </button>
                                        ) : (
                                          <span className="text-[10px] text-slate-500">—</span>
                                        )}
                                      </td>
                                    </tr>
                                  );
                                })}
                              </tbody>
                            </table>
                          </div>
                        )}

                        {/* TTV O-C Residual Diagnostic Line */}
                        {ttv && ttv.analyzed && (
                          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#161E29] pt-2.5 font-mono text-[11px] tabular-nums">
                            <span className={ttv.perturberFlagged ? 'font-semibold text-amber-300' : 'text-slate-400'}>
                              TTV O−C Diagnostics: {ttv.note}
                            </span>
                            {ttv.ttvRmsMinutes !== null && (
                              <span className="text-slate-400">
                                {ttv.transitEpochsMeasured} epochs · RMS {ttv.ttvRmsMinutes} min · Max{' '}
                                {ttv.maxOminusCMinutes} min · {ttv.significanceSigma}σ
                              </span>
                            )}
                          </div>
                        )}

                        {/* Known Multi-Planet External Catalog Roster */}
                        {knownPlanets.length >= 2 && (
                          <div className="mt-3 border-t border-[#161E29] pt-2.5 font-mono text-[11px] text-slate-400">
                            <span className="font-semibold text-slate-300">Archived Multi-Planet Roster: </span>
                            {knownPlanets.map((kp, i) => (
                              <React.Fragment key={`${kp.catalog}-${kp.name}-${i}`}>
                                {i > 0 && <span className="mx-1.5 text-slate-600">·</span>}
                                <span className={kp.disposition === 'CONFIRMED' ? 'text-emerald-300' : 'text-cyan-300'}>
                                  {kp.name}
                                  {kp.orbitalPeriodDays ? ` (${kp.orbitalPeriodDays.toFixed(2)} d` : ''}
                                  {kp.radiusEarth ? `, ${kp.radiusEarth.toFixed(1)} R⊕` : ''}
                                  {kp.orbitalPeriodDays ? ')' : ''}
                                </span>
                              </React.Fragment>
                            ))}
                          </div>
                        )}
                      </section>
                    )}

                    {/* SECTION 2: CIRCUMSTELLAR DUST, DEBRIS & MID-IR DIAGNOSTICS (SEPARATED FROM PLANETS/STARS) */}
                    {showDustSection && (
                      <section className="border border-[#1C2633] bg-[#0B1016] p-5">
                        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2 border-b border-[#161E29] pb-2.5">
                          <div>
                            <div className="font-mono text-[10px] uppercase tracking-wider text-amber-400">
                              Circumstellar Material &amp; Infrared Diagnostics
                            </div>
                            <h3 className="mt-0.5 font-display text-base font-semibold text-slate-100">
                              Dust Disks, Exocometary Dips &amp; Mid-IR Excess
                            </h3>
                          </div>
                          <span
                            className={`font-mono text-xs font-semibold ${
                              hasDustClass ? 'text-amber-300' : 'text-slate-400'
                            }`}
                          >
                            {hasDustClass
                              ? 'Active Dust / Dipper Signature'
                              : hasBrownDwarf
                                ? 'No Independent Dust Belt (Companion-Attributed IR)'
                                : 'Mid-IR Diagnostic Baseline'}
                          </span>
                        </div>

                        <div className="grid grid-cols-1 gap-3 font-mono text-xs tabular-nums md:grid-cols-3">
                          <div className="border border-[#161E29] bg-[#070B10] p-3">
                            <div className="text-[10px] uppercase text-slate-500">Photometric Dimming</div>
                            <div className="mt-1 text-slate-100">
                              {detail.dsp.aperiodicDipCount} aperiodic dip
                              {detail.dsp.aperiodicDipCount === 1 ? '' : 's'} · max{' '}
                              {detail.dsp.deepestDipPercent.toFixed(2)}%
                            </div>
                            <div className="mt-0.5 text-[10px] text-slate-400">
                              Asymmetry index: {detail.dsp.dipAsymmetryIndex.toFixed(3)}
                            </div>
                          </div>

                          <div className="border border-[#161E29] bg-[#070B10] p-3">
                            <div className="text-[10px] uppercase text-slate-500">Spectral / Mid-IR Index</div>
                            <div className="mt-1 text-slate-100">
                              IR Excess Index: {detail.dsp.spectralAnalysis.infraredExcessIndex.toFixed(3)}
                            </div>
                            <div className="mt-0.5 text-[10px] text-slate-400">
                              {dustBodies.length > 0
                                ? dustBodies[0].summary
                                : detail.dsp.spectralAnalysis.infraredExcessIndex > 0.35
                                  ? 'Elevated long-wavelength continuum'
                                  : 'Consistent with stellar photosphere'}
                            </div>
                          </div>

                          <div className="border border-[#161E29] bg-[#070B10] p-3">
                            <div className="text-[10px] uppercase text-slate-500">AllWISE Vetted Photometry</div>
                            {obsCheck?.allWise.matched ? (
                              <>
                                <div className="mt-1 text-slate-100">
                                  W1−W2 {fmt(obsCheck.allWise.w1MinusW2, 3)} · W1−W3{' '}
                                  {obsCheck.allWise.w3Reliable ? fmt(obsCheck.allWise.w1MinusW3, 3) : 'n/a'}
                                </div>
                                <div className="mt-0.5 text-[10px] text-slate-400">
                                  W1−W4:{' '}
                                  {obsCheck.allWise.w4UpperLimit ? (
                                    <span className="text-slate-500">
                                      W4 upper limit (SNR {fmt(obsCheck.allWise.w4Snr, 1)}) — excluded
                                    </span>
                                  ) : obsCheck.allWise.w4Reliable ? (
                                    <span className="text-amber-300">
                                      {fmt(obsCheck.allWise.w1MinusW4, 3)} (SNR {fmt(obsCheck.allWise.w4Snr, 1)})
                                    </span>
                                  ) : (
                                    <span className="text-slate-500">Low-SNR / unvetted</span>
                                  )}
                                </div>
                              </>
                            ) : (
                              <div className="mt-1 text-[11px] text-slate-500">
                                Run Cross-Check or Fetch More Data to inspect vetted AllWISE W1–W4 SNR.
                              </div>
                            )}
                          </div>
                        </div>

                        {hasBrownDwarf && !hasDustClass && (
                          <p className="mt-3 border-t border-[#161E29] pt-2.5 text-xs leading-relaxed text-slate-300">
                            <span className="font-mono font-semibold text-orange-300">Thermal Attribution:</span> Any
                            mild near/mid-infrared color excess in this system is naturally explained by thermal
                            emission from the orbiting brown dwarf / cool companion rather than a separate
                            circumstellar dust belt.
                          </p>
                        )}
                      </section>
                    )}
                  </>
                );
              })()}

            {/* Adaptive Photometry, Keplerian Orbit & Gaia HR/SED Panel */}
            {(() => {
              const hasDet = detail.dsp.detrendedPoints.length > 0;
              const hasRaw = detail.star.epochPhotometry.length > 0;
              const hasEpochPhot = hasDet || hasRaw;
              const hasPeriodogram = detail.dsp.periodogram.length > 0;
              const orbitP = detail.dsp.physicalEstimates.orbitalPeriodDays ?? detail.star.nssOrbit?.periodDays ?? null;
              const hasRvOrbit =
                orbitP !== null &&
                orbitP > 0 &&
                Boolean(
                  detail.star.nssOrbit?.semiAmplitudeKmS ||
                    detail.dsp.physicalEstimates.companionMinMassSolar ||
                    detail.dsp.physicalEstimates.planetRadiusEarth
                );

              // Identify all transiting bodies that can be phase-folded in the light curve
              const foldableBodies = (detail.dsp.detectedBodies ?? [])
                .map((b, idx) => ({ body: b, key: `${b.designation}-${idx}` }))
                .filter(
                  ({ body }) =>
                    body.periodDays !== null &&
                    body.periodDays > 0 &&
                    (body.mechanism === 'transit_bls' ||
                      body.mechanism === 'transit_bls_multipass' ||
                      body.mechanism === 'multi_mechanism' ||
                      body.mechanism === 'gaia_transit_catalog')
                );
              const activeFoldTarget =
                selectedFoldBodyKey !== 'primary'
                  ? foldableBodies.find((f) => f.key === selectedFoldBodyKey)?.body ?? null
                  : null;

              const activeFoldPeriod = activeFoldTarget?.periodDays ?? detail.dsp.blsPeriodDays;
              const activeFoldEpoch = activeFoldTarget?.epochBjd ?? detail.dsp.blsEpoch;
              const activeFoldDepth = activeFoldTarget?.transitDepthPpm ?? detail.dsp.blsDepthPpm;
              const activeFoldDur = activeFoldTarget?.transitDurationHours ?? detail.dsp.blsDurationHours;

              const foldedDetrendedPoints =
                activeFoldTarget && activeFoldPeriod && activeFoldPeriod > 0
                  ? detail.dsp.detrendedPoints.map((pt) => {
                      const t0 = activeFoldEpoch ?? detail.dsp.detrendedPoints[0]?.time ?? 0;
                      let ph = ((pt.time - t0) / activeFoldPeriod) % 1;
                      if (ph < 0) ph += 1;
                      if (ph > 0.5) ph -= 1;
                      return { ...pt, phase: Number(ph.toFixed(5)) };
                    })
                  : detail.dsp.detrendedPoints;

              const tabs: Array<{
                id: 'folded' | 'detrended' | 'raw' | 'periodogram' | 'rv_orbit' | 'hr_cmd' | 'sed';
                label: string;
              }> = [];
              if (hasDet) {
                tabs.push({ id: 'folded', label: 'Phase-Folded' });
                tabs.push({ id: 'detrended', label: 'Detrended' });
              }
              if (hasRaw) {
                tabs.push({ id: 'raw', label: 'Raw G Mag' });
              }
              if (hasPeriodogram) {
                tabs.push({ id: 'periodogram', label: 'BLS Periodogram' });
              }
              if (hasRvOrbit) {
                tabs.push({ id: 'rv_orbit', label: 'RV Orbit' });
              }
              tabs.push({ id: 'hr_cmd', label: 'Gaia HR / CMD' });
              tabs.push({ id: 'sed', label: 'Multi-Band SED' });

              const effectiveMode = tabs.some((t) => t.id === plotMode) ? plotMode : tabs[0].id;
              const panelTitle = hasEpochPhot
                ? 'Photometric Time-Series & BLS Periodogram'
                : hasRvOrbit
                  ? 'Keplerian Orbital Dynamics & Gaia HR / SED Diagnostics'
                  : 'Gaia Color-Magnitude (HR) & Multi-Band SED Diagnostics';

              const panelSubtitle = hasEpochPhot
                ? `${detail.star.epochPhotometry.length} raw epochs · ${
                    activeFoldTarget ? `Folding Planet ${activeFoldTarget.designation}: ` : 'BLS '
                  }P = ${fmt(activeFoldPeriod, 5, ' d')} · Depth = ${
                    activeFoldDepth ? `${activeFoldDepth.toLocaleString()} ppm` : '—'
                  } · SNR = ${(activeFoldTarget?.snrOrSignificance ?? detail.dsp.blsSnr).toFixed(2)}`
                : hasRvOrbit
                  ? `No Gaia epoch photometry archived — auto-switched to Keplerian orbit (P = ${fmt(orbitP, 3, ' d')}, e = ${fmt(detail.star.nssOrbit?.eccentricity ?? 0, 3)}) · G = ${fmt(detail.star.photGMeanMag, 2)} mag`
                  : `No Gaia epoch photometry archived — auto-switched to Gaia HR placement & SED · G = ${fmt(detail.star.photGMeanMag, 2)} mag · BP−RP = ${fmt(detail.star.bpRp, 3)} · RUWE = ${fmt(detail.star.ruwe, 2)}`;

              return (
                <section className="border border-[#1C2633] bg-[#0B1016] p-5">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h3 className="font-display text-base font-semibold text-slate-100">{panelTitle}</h3>
                      <p className="mt-0.5 font-mono text-xs tabular-nums text-slate-400">{panelSubtitle}</p>
                    </div>

                    <div className="flex flex-wrap items-center gap-1 border border-[#1C2633] bg-[#05070A] p-1">
                      {tabs.map((tab) => (
                        <button
                          key={tab.id}
                          onClick={() => setPlotMode(tab.id)}
                          className={`px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                            effectiveMode === tab.id
                              ? 'bg-emerald-600 text-slate-950 font-semibold'
                              : 'text-slate-400 hover:text-slate-100'
                          }`}
                        >
                          {tab.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {effectiveMode === 'folded' && foldableBodies.length >= 2 && (
                    <div className="mb-3 flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                      <span className="text-slate-400">Fold Period:</span>
                      {foldableBodies.map(({ body, key }, i) => {
                        const active =
                          selectedFoldBodyKey === key || (selectedFoldBodyKey === 'primary' && i === 0);
                        return (
                          <button
                            key={key}
                            type="button"
                            onClick={() => setSelectedFoldBodyKey(key)}
                            className={`px-2 py-1 transition-colors whitespace-nowrap ${
                              active
                                ? 'bg-cyan-500 text-slate-950 font-semibold'
                                : 'border border-[#1C2633] bg-[#070B10] text-slate-300 hover:border-cyan-500/60'
                            }`}
                          >
                            Planet {body.designation} ({body.periodDays?.toFixed(3)} d)
                          </button>
                        );
                      })}
                    </div>
                  )}

                  {effectiveMode === 'rv_orbit' ? (
                    <KeplerianRvPlot detail={detail} />
                  ) : effectiveMode === 'hr_cmd' ? (
                    <GaiaHrCmdPlot detail={detail} />
                  ) : effectiveMode === 'sed' ? (
                    <PhotometricSedPlot detail={detail} obsCheck={obsCheck} />
                  ) : (
                    <LightCurvePlot
                      mode={effectiveMode}
                      detrended={foldedDetrendedPoints}
                      rawPhotometry={detail.star.epochPhotometry}
                      periodogram={detail.dsp.periodogram}
                      blsPeriodDays={activeFoldPeriod}
                      blsDepthPpm={activeFoldDepth}
                      blsDurationHours={activeFoldDur}
                    />
                  )}

                  {/* Interactive Re-Detrending & Period Override Bar (only when epoch photometry exists) */}
                  {hasEpochPhot && (
                    <div className="mt-4 flex flex-wrap items-end gap-3 border-t border-[#1C2633] pt-4">
                      <div>
                        <div className="mb-1">
                          <FieldLabel
                            compact
                            label="Clip Sigma"
                            title="Outlier Clipping Threshold (σ)"
                            tip="Removes bright flare/cosmic-ray outliers above this many standard deviations from the median baseline before running BLS."
                            hint="Lower = stricter noise rejection; 3.5σ = default."
                          />
                        </div>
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
                        <div className="mb-1">
                          <FieldLabel
                            compact
                            label="Window (d)"
                            title="Sliding Median Detrending Window (Days)"
                            tip="Time window in days used to subtract slow stellar rotation or instrument drift while preserving sharp transit dips."
                          />
                        </div>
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
                        <div className="mb-1">
                          <FieldLabel
                            compact
                            label="Min P (d)"
                            title="Minimum BLS Search Period (Days)"
                            tip="Shortest orbital period in days to test when re-folding this star's light curve."
                          />
                        </div>
                        <input
                          type="number"
                          step="0.1"
                          min={0.25}
                          max={450}
                          value={blsMinP}
                          onChange={(e) => setBlsMinP(Number(e.target.value))}
                          className="w-20 border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                        />
                      </div>
                      <div>
                        <div className="mb-1">
                          <FieldLabel
                            compact
                            label="Max P (d)"
                            title="Maximum BLS Search Period (Days)"
                            tip="Longest orbital period in days to test when re-folding this star's light curve (up to 600 days, auto-bounded to 75% of the light-curve span)."
                          />
                        </div>
                        <input
                          type="number"
                          step="1"
                          min={1}
                          max={600}
                          value={blsMaxP}
                          onChange={(e) => setBlsMaxP(Number(e.target.value))}
                          className="w-20 border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                        />
                      </div>
                      <SettingTip
                        title="Re-Run Local Light-Curve DSP"
                        tip="Recomputes detrending, BLS periodogram, sub-bin mid-transit phase-folding, sinusoidal rotator veto, and binary vetting on the cached photometry."
                      >
                        <button
                          onClick={handleReanalyze}
                          disabled={reanalyzing}
                          className="inline-flex items-center gap-1.5 border border-emerald-500/60 bg-emerald-500/10 px-3.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20 disabled:opacity-50"
                        >
                          <RefreshCw className={`h-3.5 w-3.5 ${reanalyzing ? 'animate-spin' : ''}`} />
                          <span>{reanalyzing ? 'Re-running DSP...' : 'Re-Detrend & Re-Fold'}</span>
                        </button>
                      </SettingTip>
                      <span className="ml-auto font-mono text-[10px] text-slate-500">
                        Auto-tuned to baseline · sub-bin epoch centered at φ = 0.000
                      </span>
                    </div>
                  )}
                </section>
              );
            })()}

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
                  <SettingTip
                    title="Gaia BP/RP XP Spectrum (336–1020 nm)"
                    tip="Broadband optical-to-near-IR low-resolution spectrum from Gaia's Blue and Red Photometers—great for spotting overall temperature slope, molecular bands, and warm dust excess."
                  >
                    <button
                      onClick={() => setSpecMode('xp')}
                      className={`px-2.5 py-1 text-xs font-medium ${
                        specMode === 'xp' ? 'bg-emerald-600 text-slate-950 font-semibold' : 'text-slate-400'
                      }`}
                    >
                      XP Sampled ({detail.star.xpSpectrum.length})
                    </button>
                  </SettingTip>
                  <SettingTip
                    title="Gaia RVS Spectrum (846–870 nm)"
                    tip="High-resolution Radial Velocity Spectrometer window centered on the Calcium II infrared triplet—ideal for measuring Doppler shifts, chromospheric activity, and stellar rotation."
                  >
                    <button
                      onClick={() => setSpecMode('rvs')}
                      className={`px-2.5 py-1 text-xs font-medium ${
                        specMode === 'rvs' ? 'bg-emerald-600 text-slate-950 font-semibold' : 'text-slate-400'
                      }`}
                    >
                      RVS ({detail.star.rvsSpectrum.length})
                    </button>
                  </SettingTip>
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

          {/* Right Column: Cleanly Separated Domain Cards — (1) Host Star, (2) Primary Orbiting Body, (3) Stellar Companions & Compact Remnants */}
          <aside className="space-y-6">
            {/* CARD 1: HOST STAR TELEMETRY & GAIA CATALOG FLAGS */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-4">
              <div className="mb-3 flex items-center justify-between border-b border-[#1C2633] pb-2">
                <div>
                  <div className="font-mono text-[10px] uppercase tracking-wider text-amber-400">Host Star</div>
                  <h3 className="font-display text-sm font-semibold text-slate-100">
                    Primary Star Telemetry
                  </h3>
                </div>
                <span className="font-mono text-xs font-semibold text-amber-300">
                  {deriveSpectralType(detail.star.teffK, detail.star.logg, detail.star.bpRp) ?? 'Unclassified'}
                </span>
              </div>

              <dl className="divide-y divide-[#161E29] font-mono text-xs tabular-nums">
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">Host Teff / log g</dt>
                  <dd className="text-slate-100">
                    {fmt(detail.star.teffK, 0, ' K')} / {fmt(detail.star.logg, 2)}
                  </dd>
                </div>
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">Host R★ / M★ / L★</dt>
                  <dd className="text-slate-200">
                    {fmt(detail.star.radiusSolar, 2, ' R☉')} / {fmt(detail.star.massSolar, 2, ' M☉')} /{' '}
                    {fmt(detail.star.luminositySolar, 2, ' L☉')}
                  </dd>
                </div>
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">Abs Mag M_G / [Fe/H]</dt>
                  <dd className="text-slate-200">
                    {fmt(computeAbsoluteMagG(detail.star.photGMeanMag, detail.star.distancePc), 2)} /{' '}
                    {fmt(detail.star.feh, 2, ' dex')}
                  </dd>
                </div>
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">Distance / Parallax</dt>
                  <dd className="text-slate-100">
                    {detail.distanceLy ? `${detail.distanceLy.toLocaleString()} ly` : '—'} ·{' '}
                    {fmt(detail.star.parallaxMas, 2, ' mas')}
                  </dd>
                </div>
                <div className="flex justify-between py-1.5">
                  <dt className="text-slate-400">Gaia RUWE / RV Amp</dt>
                  <dd className="text-slate-200">
                    {fmt(detail.star.ruwe, 2)} / {fmt(detail.star.rvAmplitudeRobustKmS, 2, ' km/s')}
                  </dd>
                </div>
              </dl>

              {((detail.gaiaFlags && detail.gaiaFlags.length > 0) ||
                (detail.star.dr4ExoplanetProba !== null && detail.star.dr4ExoplanetProba !== undefined) ||
                (detail.star.dr4Mass2Solar !== null && detail.star.dr4Mass2Solar !== undefined) ||
                (detail.star.dr4MultiplicityPairs !== null && detail.star.dr4MultiplicityPairs !== undefined) ||
                (detail.star.dr4CompactMassRatio !== null && detail.star.dr4CompactMassRatio !== undefined) ||
                detail.star.dr4VariableBestClass) && (
                <div className="mt-3 border-t border-[#1C2633] pt-3">
                  <p className="mb-1.5 font-mono text-[11px] font-semibold text-sky-400">
                    Official Gaia {detail.release.toUpperCase()} Catalog Flags
                  </p>
                  {detail.gaiaFlags && detail.gaiaFlags.length > 0 && (
                    <ul className="mb-2 space-y-1 font-mono text-[11px] text-sky-200">
                      {detail.gaiaFlags.map((flag) => (
                        <li key={flag}>• {flag}</li>
                      ))}
                    </ul>
                  )}
                  <dl className="divide-y divide-[#161E29] font-mono text-[11px] tabular-nums">
                    {detail.star.dr4ExoplanetProba !== null && detail.star.dr4ExoplanetProba !== undefined && (
                      <div className="flex justify-between py-1">
                        <dt className="text-slate-400">DR4 Exoplanet HRD Prob</dt>
                        <dd className="text-emerald-300">{(detail.star.dr4ExoplanetProba * 100).toFixed(1)}%</dd>
                      </div>
                    )}
                    {detail.star.dr4LowMassProba !== null && detail.star.dr4LowMassProba !== undefined && (
                      <div className="flex justify-between py-1">
                        <dt className="text-slate-400">DR4 Low-Mass Companion Prob</dt>
                        <dd className="text-orange-300">{(detail.star.dr4LowMassProba * 100).toFixed(1)}%</dd>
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
              )}
            </section>

            {/* CARD 2: PRIMARY PLANET / BROWN DWARF / DARK COMPANION PARAMETERS */}
            {(detail.dsp.physicalEstimates.orbitalPeriodDays !== null ||
              detail.dsp.physicalEstimates.planetRadiusEarth !== null ||
              detail.dsp.physicalEstimates.companionMinMassSolar !== null) && (
              <section className="border border-[#1C2633] bg-[#0B1016] p-4">
                <div className="mb-3 flex items-center justify-between border-b border-[#1C2633] pb-2">
                  <div>
                    <div
                      className={`font-mono text-[10px] uppercase tracking-wider ${classToneText(detail.primaryClass)}`}
                    >
                      {detail.primaryClass === 'brown_dwarf'
                        ? 'Substellar Companion'
                        : detail.primaryClass === 'compact_binary'
                          ? 'Dark Compact Companion'
                          : 'Primary Orbiting Planet'}
                    </div>
                    <h3 className="font-display text-sm font-semibold text-slate-100">
                      Derived Companion Parameters
                    </h3>
                  </div>
                  <span className={`font-mono text-[11px] font-semibold ${detectionMethodToneText(detail.detectionMethod)}`}>
                    {formatDetectionMethodLabel(detail.detectionMethod)}
                  </span>
                </div>

                <dl className="divide-y divide-[#161E29] font-mono text-xs tabular-nums">
                  <div className="flex justify-between py-1.5">
                    <dt className="text-slate-400">Orbital Period</dt>
                    <dd className="text-slate-100">{fmt(detail.dsp.physicalEstimates.orbitalPeriodDays, 5, ' d')}</dd>
                  </div>
                  <div className="flex justify-between py-1.5">
                    <dt className="text-slate-400">Semi-Major Axis</dt>
                    <dd className="text-slate-100">{fmt(detail.dsp.physicalEstimates.semiMajorAxisAu, 4, ' AU')}</dd>
                  </div>
                  {detail.star.nssOrbit && (
                    <div className="flex justify-between py-1.5">
                      <dt className="text-slate-400">NSS Orbit / Eccentricity</dt>
                      <dd className="text-sky-300">
                        {detail.star.nssOrbit.nssSolutionType} · e = {fmt(detail.star.nssOrbit.eccentricity, 3)}
                        {detail.star.nssOrbit.semiAmplitudeKmS !== null
                          ? ` · K1 ${detail.star.nssOrbit.semiAmplitudeKmS.toFixed(2)} km/s`
                          : ''}
                      </dd>
                    </div>
                  )}
                  {detail.dsp.physicalEstimates.planetRadiusEarth !== null && (
                    <div className="flex justify-between py-1.5">
                      <dt className="text-slate-400">Est. Planet Radius</dt>
                      <dd className="text-emerald-400">
                        {detail.dsp.physicalEstimates.planetRadiusEarth.toFixed(2)} R⊕ (
                        {detail.dsp.physicalEstimates.planetRadiusJupiter?.toFixed(2)} RJ)
                      </dd>
                    </div>
                  )}
                  {detail.dsp.physicalEstimates.massMinEarth !== null &&
                    detail.dsp.physicalEstimates.massMaxEarth !== null && (
                      <div className="flex justify-between py-1.5">
                        <dt className="text-slate-400">Plausible Planet Mass</dt>
                        <dd className="text-slate-100">
                          {detail.dsp.physicalEstimates.massMinEarth}–{detail.dsp.physicalEstimates.massMaxEarth} M⊕
                        </dd>
                      </div>
                    )}
                  {detail.dsp.physicalEstimates.companionMinMassSolar !== null && (
                    <div className="flex justify-between py-1.5">
                      <dt className="text-slate-400">Dynamical Mass M2</dt>
                      <dd className="text-amber-400">
                        {detail.dsp.physicalEstimates.companionMinMassSolar.toFixed(4)} M☉ (
                        {(detail.dsp.physicalEstimates.companionMinMassSolar * 1047.56).toFixed(1)} M_Jup)
                      </dd>
                    </div>
                  )}
                  {detail.dsp.physicalEstimates.massFunctionSolar !== null && (
                    <div className="flex justify-between py-1.5">
                      <dt className="text-slate-400">Binary Mass Function</dt>
                      <dd className="text-slate-200">
                        {detail.dsp.physicalEstimates.massFunctionSolar.toExponential(3)} M☉
                      </dd>
                    </div>
                  )}
                  <div className="flex justify-between py-1.5">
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
                  <div className="flex justify-between py-1.5">
                    <dt className="text-slate-400">Insolation / Zone</dt>
                    <dd className="text-slate-200">
                      {detail.dsp.physicalEstimates.insolationEarth !== null &&
                      detail.dsp.physicalEstimates.insolationEarth !== undefined
                        ? `${detail.dsp.physicalEstimates.insolationEarth.toLocaleString()} S⊕ (${detail.dsp.physicalEstimates.habitableZoneStatus ?? '—'})`
                        : '—'}
                    </dd>
                  </div>
                </dl>
              </section>
            )}

            {/* CARD 3: STELLAR COMPANIONS & COMPACT REMNANTS (MULTIPLICITY) */}
            {(() => {
              const compactBodies = (detail.dsp.detectedBodies ?? []).filter((b) => b.bodyType === 'compact_remnant');
              return (
                <section className="border border-[#1C2633] bg-[#0B1016] p-4">
                  <div className="mb-3 flex items-center justify-between border-b border-[#1C2633] pb-2">
                    <div>
                      <div className="font-mono text-[10px] uppercase tracking-wider text-cyan-400">
                        Stellar Multiplicity &amp; Remnants
                      </div>
                      <h3 className="font-display text-sm font-semibold text-slate-100">
                        Stellar Companions &amp; Dark Remnants
                      </h3>
                    </div>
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
                      HIGH-ORDER HIERARCHY: {detail.dsp.multipleSystem.multiplicityOrder}-component gravitationally bound
                      system candidate
                    </div>
                  )}

                  <p className="text-xs leading-relaxed text-slate-300">{detail.dsp.multipleSystem.summary}</p>

                  {compactBodies.length > 0 && (
                    <div className="mt-3 space-y-1.5 border-t border-[#1C2633] pt-2.5 font-mono text-[11px] tabular-nums">
                      <div className="text-[10px] uppercase text-fuchsia-400">Compact Remnant Candidates</div>
                      {compactBodies.map((cb, idx) => (
                        <div key={`${cb.designation}-${idx}`} className="border border-fuchsia-500/35 bg-fuchsia-950/15 p-2">
                          <div className="flex items-center justify-between text-fuchsia-200">
                            <span className="font-semibold">Compact Companion {cb.designation}</span>
                            <span>{cb.massSolar !== null ? `${cb.massSolar.toFixed(2)} M☉` : '—'}</span>
                          </div>
                          <div className="mt-0.5 text-[10px] text-slate-300">
                            {formatDetectionMethodLabel(cb.mechanism)} · P = {fmt(cb.periodDays, 2, ' d')} · a ={' '}
                            {fmt(cb.semiMajorAxisAu, 3, ' AU')}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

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
              );
            })()}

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

            {/* Multi-Catalogue Cross-Match (NASA + Gaia DR4 BH/Compact/Planet + TESS TOI + Kepler KOI + SIMBAD) */}
            <section className="border border-[#1C2633] bg-[#0B1016] p-4">
              <div className="mb-3 flex items-center justify-between gap-2 border-b border-[#1C2633] pb-2">
                <h3 className="font-display text-sm font-semibold text-slate-100">
                  Catalogues &amp; Designations
                </h3>
                <button
                  onClick={handleRefreshCatalogs}
                  disabled={refreshingCatalogs}
                  title="Re-query NASA, Gaia DR4 BH/Compact/Planet, TESS TOI, Kepler KOI, and SIMBAD designations"
                  className="inline-flex items-center gap-1 border border-[#1C2633] bg-[#111822] px-2 py-1 font-mono text-[10px] text-slate-300 hover:border-cyan-500/60 hover:text-cyan-300 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3 w-3 ${refreshingCatalogs ? 'animate-spin text-cyan-400' : 'text-slate-400'}`} />
                  <span>{refreshingCatalogs ? 'Checking...' : 'Re-check'}</span>
                </button>
              </div>

              {/* Existing Cross-Catalogue Star Designations (HD, HIP, HR, GJ, TYC, TIC, 2MASS, etc.) */}
              {(() => {
                const designations = detail.nasaMatch.designations ?? detail.designations ?? [];
                return (
                  <div className="mb-3 border-b border-[#161E29] pb-3">
                    <p className="mb-1.5 font-mono text-[11px] font-semibold text-cyan-400">
                      Existing Designations ({designations.length})
                    </p>
                    {designations.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {designations.map((idStr) => (
                          <span
                            key={idStr}
                            className="border border-[#1E2B3B] bg-[#070B10] px-2 py-0.5 font-mono text-[11px] text-slate-200"
                          >
                            {idStr}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <p className="text-[11px] text-slate-500">
                        No external HD / HIP / HR / Bayer / TYC / TIC designation found in SIMBAD within 8&quot;.
                      </p>
                    )}
                  </div>
                );
              })()}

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
                      Checked Gaia DR4 Dormant BH (<span className="font-mono">bh_two_body_orbit</span>), DR4 Compact
                      Companions, DR4 Exoplanet Candidates, TESS TOI, Kepler KOI &amp; SIMBAD — no prior catalogue
                      match.
                    </p>
                  );
                }
                return (
                  <div className="mt-3 space-y-2 border-t border-[#1C2633] pt-3">
                    <p className="font-mono text-[11px] font-semibold text-cyan-400">
                      Feature &amp; Compact-Object Hits (Gaia DR4 / TESS / Kepler / SIMBAD)
                    </p>
                    {otherHits.map((hit, idx) => {
                      const isKnownBhOrCompact = hit.category === 'compact_remnant';
                      return (
                        <div
                          key={idx}
                          className={`border px-2.5 py-2 font-mono text-[11px] ${
                            isKnownBhOrCompact
                              ? 'border-fuchsia-500/45 bg-fuchsia-950/20'
                              : 'border-[#161E29] bg-[#070B10]'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className={`font-semibold ${isKnownBhOrCompact ? 'text-fuchsia-300' : 'text-slate-100'}`}>
                              {hit.catalog} · {hit.identifier}
                            </span>
                            {hit.separationArcsec !== null && hit.separationArcsec !== undefined && (
                              <span className="text-[10px] text-slate-500">{hit.separationArcsec}&quot;</span>
                            )}
                          </div>
                          <div className="mt-0.5 text-slate-300">{hit.objectType}</div>
                          {hit.details && <div className="mt-0.5 text-[10px] text-slate-400">{hit.details}</div>}
                        </div>
                      );
                    })}
                  </div>
                );
              })()}
            </section>

            {/* External Multi-Observatory Cross-Check (TESS / MAST TIC / AllWISE / Kepler-K2 / SIMBAD X-Ray & UV) */}
            <section ref={obsPanelRef} className="border border-[#1C2633] bg-[#0B1016] p-4">
              <div className="mb-3 flex items-center justify-between gap-2 border-b border-[#1C2633] pb-2">
                <h3 className="font-display text-sm font-semibold text-slate-100">
                  Other Observatories (TESS / WISE / X-Ray)
                </h3>
                <button
                  onClick={() => handleObservatoryCrossCheck(false)}
                  disabled={obsChecking}
                  className="inline-flex items-center gap-1 border border-cyan-500/50 bg-cyan-500/10 px-2 py-1 font-mono text-[10px] font-medium text-cyan-300 hover:bg-cyan-500/20 disabled:opacity-50"
                >
                  <Satellite className={`h-3 w-3 ${obsChecking ? 'animate-pulse' : ''}`} />
                  <span>{obsChecking ? 'Querying...' : obsCheck ? 'Re-run' : 'Cross-Check'}</span>
                </button>
              </div>

              {!obsCheck ? (
                <p className="text-xs leading-relaxed text-slate-400">
                  Query live <span className="font-mono text-slate-300">TESS</span> (MAST TESSCut sectors &amp; TIC v8
                  crowding/photometry), <span className="font-mono text-slate-300">AllWISE</span> mid-IR dust excess,{' '}
                  <span className="font-mono text-slate-300">Kepler/K2</span>, and{' '}
                  <span className="font-mono text-slate-300">SIMBAD</span> X-ray/UV/spectroscopic survey counterparts
                  for this star.
                </p>
              ) : (
                <div className="space-y-3 font-mono text-[11px]">
                  {/* Automated Multi-Observatory Synthesis */}
                  {obsCheck.findings.length > 0 && (
                    <ul className="space-y-1.5 border border-cyan-500/30 bg-cyan-950/15 p-2.5 font-sans text-xs text-slate-200">
                      {obsCheck.findings.map((f, idx) => (
                        <li key={idx} className="leading-relaxed">
                          • {f}
                        </li>
                      ))}
                    </ul>
                  )}

                  {/* TESS Sector Coverage */}
                  <div className="border border-[#161E29] bg-[#070B10] p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-cyan-300">TESS Sectors (MAST TESSCut)</span>
                      <span className="text-[10px] text-slate-400">
                        {obsCheck.tessSectors.checked
                          ? `${obsCheck.tessSectors.sectors.length} sector(s)`
                          : 'Unavailable'}
                      </span>
                    </div>
                    {obsCheck.tessSectors.sectors.length > 0 ? (
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {obsCheck.tessSectors.sectors.map((s) => (
                          <span
                            key={s.sectorName}
                            title={`Camera ${s.camera}, CCD ${s.ccd}`}
                            className="border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 text-[10px] text-cyan-200"
                          >
                            S{s.sector} (C{s.camera}/{s.ccd})
                          </span>
                        ))}
                      </div>
                    ) : (
                      <div className="mt-1 text-[10px] text-slate-500">
                        {obsCheck.tessSectors.error ?? 'No TESS FFI sector coverage found at these coordinates.'}
                      </div>
                    )}
                  </div>

                  {/* MAST TIC v8 */}
                  <div className="border border-[#161E29] bg-[#070B10] p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-emerald-300">
                        TESS Input Catalog {obsCheck.tic.ticId ? `(TIC ${obsCheck.tic.ticId})` : '(TIC v8)'}
                      </span>
                      {obsCheck.tic.separationArcsec !== undefined && (
                        <span className="text-[10px] text-slate-500">{obsCheck.tic.separationArcsec}&quot;</span>
                      )}
                    </div>
                    {obsCheck.tic.matched ? (
                      <div className="mt-1.5 grid grid-cols-2 gap-x-3 gap-y-1 text-[10.5px] text-slate-300">
                        <div>Tmag: {fmt(obsCheck.tic.tmag, 2)}</div>
                        <div>V / B: {fmt(obsCheck.tic.vmag, 2)} / {fmt(obsCheck.tic.bmag, 2)}</div>
                        <div>2MASS J/H/K: {fmt(obsCheck.tic.jmag, 2)}/{fmt(obsCheck.tic.hmag, 2)}/{fmt(obsCheck.tic.kmag, 2)}</div>
                        <div
                          className={
                            obsCheck.tic.contaminationRatio !== null &&
                            obsCheck.tic.contaminationRatio !== undefined &&
                            obsCheck.tic.contaminationRatio > 0.25
                              ? 'text-rose-300'
                              : 'text-emerald-300'
                          }
                        >
                          Contam: {obsCheck.tic.contaminationRatio !== null && obsCheck.tic.contaminationRatio !== undefined ? obsCheck.tic.contaminationRatio.toFixed(4) : '—'}
                        </div>
                        <div>Teff: {fmt(obsCheck.tic.teffK, 0, ' K')}</div>
                        <div>
                          R/M: {fmt(obsCheck.tic.radiusSolar, 2, ' R☉')} / {fmt(obsCheck.tic.massSolar, 2, ' M☉')}
                        </div>
                        {obsCheck.tic.kicId && (
                          <div className="col-span-2 text-amber-300">Kepler Field: KIC {obsCheck.tic.kicId}</div>
                        )}
                      </div>
                    ) : (
                      <div className="mt-1 text-[10px] text-slate-500">
                        {obsCheck.tic.error ?? 'No TIC v8 counterpart within 10".'}
                      </div>
                    )}
                  </div>

                  {/* AllWISE Mid-IR */}
                  <div className="border border-[#161E29] bg-[#070B10] p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-amber-300">NASA AllWISE Mid-Infrared</span>
                      <span className="text-[10px] text-slate-500">
                        {obsCheck.allWise.phQual ? `ph_qual ${obsCheck.allWise.phQual}` : ''}
                        {obsCheck.allWise.separationArcsec !== undefined
                          ? `${obsCheck.allWise.phQual ? ' · ' : ''}${obsCheck.allWise.separationArcsec}"`
                          : ''}
                      </span>
                    </div>
                    {obsCheck.allWise.matched ? (
                      <div className="mt-1 space-y-1 text-[10.5px] text-slate-300">
                        <div>
                          W1={fmt(obsCheck.allWise.w1, 2)} · W2={fmt(obsCheck.allWise.w2, 2)} · W3=
                          {fmt(obsCheck.allWise.w3, 2)} · W4={fmt(obsCheck.allWise.w4, 2)}
                          {obsCheck.allWise.w4UpperLimit ? ' (upper limit)' : ' mag'}
                        </div>
                        <div className="text-slate-400">
                          W1−W2 ={' '}
                          <span
                            className={
                              (obsCheck.allWise.w1MinusW2 ?? 0) > 0.25 ? 'font-semibold text-amber-300' : 'text-slate-200'
                            }
                          >
                            {fmt(obsCheck.allWise.w1MinusW2, 3)}
                          </span>{' '}
                          · W1−W3 ={' '}
                          <span
                            className={
                              obsCheck.allWise.w3Reliable && (obsCheck.allWise.w1MinusW3 ?? 0) > 0.4
                                ? 'font-semibold text-amber-300'
                                : 'text-slate-200'
                            }
                          >
                            {obsCheck.allWise.w3Reliable ? fmt(obsCheck.allWise.w1MinusW3, 3) : 'upper/low-SNR'}
                          </span>{' '}
                          · W1−W4 ={' '}
                          {obsCheck.allWise.w4UpperLimit ? (
                            <span className="text-slate-500">
                              upper limit (SNR {fmt(obsCheck.allWise.w4Snr, 1)}) — excluded
                            </span>
                          ) : (
                            <span
                              className={
                                obsCheck.allWise.w4Reliable && (obsCheck.allWise.w1MinusW4 ?? 0) > 1.0
                                  ? 'font-semibold text-amber-300'
                                  : 'text-slate-200'
                              }
                            >
                              {obsCheck.allWise.w4Reliable ? fmt(obsCheck.allWise.w1MinusW4, 3) : 'unvetted'}
                            </span>
                          )}
                        </div>
                      </div>
                    ) : (
                      <div className="mt-1 text-[10px] text-slate-500">
                        {obsCheck.allWise.error ?? 'No AllWISE mid-IR source within 8.5".'}
                      </div>
                    )}
                  </div>

                  {/* Multi-Wavelength Archive Detections (X-ray / UV / Spectroscopy / Radio) */}
                  <div className="border border-[#161E29] bg-[#070B10] p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-200">Multi-Wavelength &amp; Literature</span>
                      <span className="text-[10px] text-slate-400">
                        {obsCheck.multiWavelength.literatureRefs} SIMBAD refs
                      </span>
                    </div>
                    <div className="mt-1.5 space-y-1 text-[10.5px] text-slate-300">
                      <div>
                        <span className="text-slate-500">X-Ray:</span>{' '}
                        {obsCheck.multiWavelength.xrayCounterparts.length > 0 ? (
                          <span className="text-fuchsia-300">
                            {obsCheck.multiWavelength.xrayCounterparts.join(', ')}
                          </span>
                        ) : (
                          <span className="text-slate-500">None in Chandra/XMM/ROSAT/Swift</span>
                        )}
                      </div>
                      <div>
                        <span className="text-slate-500">UV (GALEX):</span>{' '}
                        {obsCheck.multiWavelength.uvCounterparts.length > 0 ? (
                          <span className="text-sky-300">{obsCheck.multiWavelength.uvCounterparts.join(', ')}</span>
                        ) : (
                          <span className="text-slate-500">None</span>
                        )}
                      </div>
                      <div>
                        <span className="text-slate-500">Spectroscopy:</span>{' '}
                        {obsCheck.multiWavelength.spectroscopicSurveys.length > 0 ? (
                          <span className="text-emerald-300">
                            {obsCheck.multiWavelength.spectroscopicSurveys.join(', ')}
                          </span>
                        ) : (
                          <span className="text-slate-500">None tagged</span>
                        )}
                      </div>
                      {obsCheck.multiWavelength.simbadRadialVelocityKmS !== null && (
                        <div>
                          <span className="text-slate-500">SIMBAD Archival RV:</span>{' '}
                          {obsCheck.multiWavelength.simbadRadialVelocityKmS.toFixed(2)} km/s
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Direct External Observatory Portal Links */}
                  <div className="flex flex-wrap gap-2 pt-1">
                    <a
                      href={obsCheck.links.exofopTess}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 border border-[#1C2633] bg-[#111822] px-2 py-1 text-[10px] text-cyan-300 hover:border-cyan-500/60"
                    >
                      <span>ExoFOP-TESS</span>
                      <ExternalLink className="h-2.5 w-2.5" />
                    </a>
                    <a
                      href={obsCheck.links.mastPortal}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 border border-[#1C2633] bg-[#111822] px-2 py-1 text-[10px] text-emerald-300 hover:border-emerald-500/60"
                    >
                      <span>MAST Portal</span>
                      <ExternalLink className="h-2.5 w-2.5" />
                    </a>
                    <a
                      href={obsCheck.links.irsaFinder}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 border border-[#1C2633] bg-[#111822] px-2 py-1 text-[10px] text-amber-300 hover:border-amber-500/60"
                    >
                      <span>IRSA Finder</span>
                      <ExternalLink className="h-2.5 w-2.5" />
                    </a>
                  </div>
                </div>
              )}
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

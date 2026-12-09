import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Download,
  Eye,
  Search,
  Bookmark,
  XCircle,
  ArrowUp,
  ArrowDown,
  Trash2,
  ExternalLink,
  MessageSquare,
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
import { describeSpectralType, formatDistanceCompact } from '../shared/astro.ts';
import type { CandidateSummary, ExternalCatalogHit, TriageStatus } from '../shared/types.ts';
import { FieldLabel, SettingTip } from './InfoTooltip.tsx';

interface DiscoveriesViewProps {
  lastInspectedId?: number | null;
  viewedCandidateIds?: number[];
  onInspectCandidate: (id: number) => void;
  onTalkToStolas?: (id: number) => void;
  onDiscoveryListChanged?: (ids: number[]) => void;
  onStatsChanged: () => void;
}

const FILTER_STATE_KEY = 'gaia_sentinel_discoveries_filters_v1';

interface SavedFilterState {
  primaryClass: string;
  releaseFilter: string;
  noveltyStatus: string;
  triageStatus: string;
  minMultiplicity: number;
  multiHitOnly: boolean;
  multiPlanetOnly: boolean;
  minScore: number;
  minConfidence: number;
  sortBy: string;
  sortDir: 'asc' | 'desc';
  search: string;
  resultLimit: number;
}

function loadSavedFilters(): Partial<SavedFilterState> {
  try {
    const raw = sessionStorage.getItem(FILTER_STATE_KEY);
    if (!raw) return {};
    return JSON.parse(raw) as Partial<SavedFilterState>;
  } catch {
    return {};
  }
}

const CLASS_FILTERS = [
  { id: 'all', label: 'All Classes' },
  { id: 'planets_all', label: 'Possible Planets' },
  { id: 'brown_dwarf', label: 'Brown Dwarf' },
  { id: 'multiple_system', label: 'Multiple Systems (3+★)' },
  { id: 'transit_planet', label: 'Transit Planet' },
  { id: 'rv_astrometric_planet', label: 'RV / Astrometric' },
  { id: 'compact_binary', label: 'Compact Binary' },
  { id: 'dust_dipper', label: 'Dust Dipper' },
  { id: 'spectral_anomaly', label: 'Spectral' },
  { id: 'eclipsing_binary', label: 'Filtered EB' },
];

const DEFAULT_SORT_DIR: Record<string, 'asc' | 'desc'> = {
  confidence: 'desc',
  score: 'desc',
  distance: 'asc',
  planets_first: 'desc',
  multiplicity: 'desc',
  snr: 'desc',
  period: 'asc',
  radius_mass: 'desc',
  class: 'asc',
  catalog: 'desc',
  newest: 'desc',
};

function confidenceColorText(pct: number): string {
  if (pct >= 88) return 'text-emerald-400';
  if (pct >= 68) return 'text-emerald-300';
  if (pct >= 48) return 'text-amber-400';
  return 'text-slate-400';
}

function confidenceBarColor(pct: number): string {
  if (pct >= 72) return 'bg-emerald-500';
  if (pct >= 48) return 'bg-amber-500';
  return 'bg-slate-500';
}

function catalogHitTone(hit: ExternalCatalogHit): string {
  switch (hit.category) {
    case 'planet_confirmed':
      return 'text-emerald-400';
    case 'planet_candidate':
      return 'text-cyan-400';
    case 'brown_dwarf':
      return 'text-orange-400';
    case 'compact_remnant':
      return 'text-amber-400';
    case 'binary_multiple':
      return 'text-rose-400';
    case 'variable_star':
    case 'spectral_peculiar':
      return 'text-amber-300';
    default:
      return 'text-slate-300';
  }
}

export const DiscoveriesView: React.FC<DiscoveriesViewProps> = ({
  lastInspectedId = null,
  viewedCandidateIds = [],
  onInspectCandidate,
  onTalkToStolas,
  onDiscoveryListChanged,
  onStatsChanged,
}) => {
  const saved = useRef(loadSavedFilters()).current;
  const [candidates, setCandidates] = useState<CandidateSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [primaryClass, setPrimaryClass] = useState(saved.primaryClass ?? 'all');
  const [releaseFilter, setReleaseFilter] = useState(saved.releaseFilter ?? 'all');
  const [noveltyStatus, setNoveltyStatus] = useState(saved.noveltyStatus ?? 'all');
  const [triageStatus, setTriageStatus] = useState(saved.triageStatus ?? 'all');
  const [minMultiplicity, setMinMultiplicity] = useState(saved.minMultiplicity ?? 1);
  const [multiHitOnly, setMultiHitOnly] = useState(saved.multiHitOnly ?? false);
  const [multiPlanetOnly, setMultiPlanetOnly] = useState(saved.multiPlanetOnly ?? false);
  const [minScore, setMinScore] = useState(saved.minScore ?? 0);
  const [minConfidence, setMinConfidence] = useState(saved.minConfidence ?? 0);
  const [sortBy, setSortBy] = useState(saved.sortBy ?? 'confidence');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>(saved.sortDir ?? 'desc');
  const [search, setSearch] = useState(saved.search ?? '');
  const [resultLimit, setResultLimit] = useState<number>(saved.resultLimit ?? 1000);

  // Selection, deletion confirmation & right-click context menu state
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [confirmDeleteId, setConfirmDeleteId] = useState<number | null>(null);
  const [confirmClearDismissed, setConfirmClearDismissed] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [contextMenu, setContextMenu] = useState<{
    x: number;
    y: number;
    candidate: CandidateSummary;
  } | null>(null);
  const hasScrolledToLastRef = useRef(false);

  // Persist active filters across Discoveries <-> Inspector switches
  useEffect(() => {
    try {
      const payload: SavedFilterState = {
        primaryClass,
        releaseFilter,
        noveltyStatus,
        triageStatus,
        minMultiplicity,
        multiHitOnly,
        multiPlanetOnly,
        minScore,
        minConfidence,
        sortBy,
        sortDir,
        search,
        resultLimit,
      };
      sessionStorage.setItem(FILTER_STATE_KEY, JSON.stringify(payload));
    } catch {
      // ignore
    }
  }, [
    primaryClass,
    releaseFilter,
    noveltyStatus,
    triageStatus,
    minMultiplicity,
    multiHitOnly,
    multiPlanetOnly,
    minScore,
    minConfidence,
    sortBy,
    sortDir,
    search,
    resultLimit,
  ]);

  // Dismiss floating context menu on outside click / scroll / Escape
  useEffect(() => {
    if (!contextMenu) return;
    const close = () => setContextMenu(null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close();
    };
    window.addEventListener('click', close);
    window.addEventListener('scroll', close, true);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('click', close);
      window.removeEventListener('scroll', close, true);
      window.removeEventListener('keydown', onKey);
    };
  }, [contextMenu]);

  const handleSortFieldChange = (nextSort: string) => {
    setSortBy(nextSort);
    setSortDir(DEFAULT_SORT_DIR[nextSort] ?? 'desc');
  };

  const handleHeaderSort = (field: string) => {
    if (sortBy === field) {
      setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortBy(field);
      setSortDir(DEFAULT_SORT_DIR[field] ?? 'desc');
    }
  };

  const renderSortIndicator = (field: string) => {
    if (sortBy !== field) return null;
    return sortDir === 'asc' ? (
      <ArrowUp className="inline h-3 w-3 text-emerald-400" />
    ) : (
      <ArrowDown className="inline h-3 w-3 text-emerald-400" />
    );
  };

  const loadCandidates = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const { candidates: rows } = await api.listCandidates({
        primaryClass,
        release: releaseFilter,
        noveltyStatus,
        triageStatus,
        minMultiplicity: minMultiplicity > 1 ? minMultiplicity : undefined,
        multiHitOnly,
        multiPlanetOnly,
        minScore,
        minConfidence: minConfidence > 0 ? minConfidence : undefined,
        sortBy,
        sortDir,
        search,
        limit: resultLimit,
      });
      setCandidates(rows);
      onDiscoveryListChanged?.(rows.map((r) => r.id));
      setSelectedIds((prev) => prev.filter((id) => rows.some((r) => r.id === id)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load candidates');
    } finally {
      setLoading(false);
    }
  }, [
    primaryClass,
    releaseFilter,
    noveltyStatus,
    triageStatus,
    minMultiplicity,
    multiHitOnly,
    multiPlanetOnly,
    minScore,
    minConfidence,
    sortBy,
    sortDir,
    search,
    resultLimit,
    onDiscoveryListChanged,
  ]);

  useEffect(() => {
    const timer = setTimeout(() => {
      void loadCandidates();
    }, 120);
    return () => clearTimeout(timer);
  }, [loadCandidates]);

  // Smoothly scroll back to the last-inspected discovery when returning from Inspector
  useEffect(() => {
    if (loading || !lastInspectedId || hasScrolledToLastRef.current) return;
    const rowEl = document.getElementById(`discovery-row-${lastInspectedId}`);
    if (rowEl) {
      hasScrolledToLastRef.current = true;
      rowEl.scrollIntoView({ block: 'center', behavior: 'smooth' });
    }
  }, [loading, lastInspectedId, candidates]);

  const handleSetTriage = async (id: number, status: TriageStatus) => {
    try {
      await api.updateCandidate(id, { triageStatus: status });
      setCandidates((prev) => prev.map((c) => (c.id === id ? { ...c, triageStatus: status } : c)));
      onStatsChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Update failed');
    }
  };

  const handleDeleteOne = async (id: number) => {
    setDeleting(true);
    setError(null);
    try {
      await api.deleteCandidate(id);
      setCandidates((prev) => {
        const next = prev.filter((c) => c.id !== id);
        onDiscoveryListChanged?.(next.map((r) => r.id));
        return next;
      });
      setSelectedIds((prev) => prev.filter((x) => x !== id));
      setConfirmDeleteId(null);
      setNotice('Removed discovery from catalogue.');
      onStatsChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to remove discovery');
    } finally {
      setDeleting(false);
    }
  };

  const handleDeleteSelected = async () => {
    if (selectedIds.length === 0) return;
    setDeleting(true);
    setError(null);
    try {
      const { deletedCount } = await api.deleteCandidatesBulk(selectedIds);
      const removedSet = new Set(selectedIds);
      setCandidates((prev) => {
        const next = prev.filter((c) => !removedSet.has(c.id));
        onDiscoveryListChanged?.(next.map((r) => r.id));
        return next;
      });
      setSelectedIds([]);
      setNotice(`Removed ${deletedCount} selected discover${deletedCount === 1 ? 'y' : 'ies'}.`);
      onStatsChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Bulk removal failed');
    } finally {
      setDeleting(false);
    }
  };

  const handleClearDismissed = async () => {
    if (!confirmClearDismissed) {
      setConfirmClearDismissed(true);
      setTimeout(() => setConfirmClearDismissed(false), 4500);
      return;
    }
    setDeleting(true);
    setError(null);
    try {
      const { deletedCount } = await api.deleteDismissedCandidates();
      setConfirmClearDismissed(false);
      await loadCandidates();
      setNotice(
        deletedCount > 0
          ? `Removed ${deletedCount} dismissed discover${deletedCount === 1 ? 'y' : 'ies'}.`
          : 'No dismissed discoveries to remove.'
      );
      onStatsChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to clear dismissed discoveries');
    } finally {
      setDeleting(false);
    }
  };

  const toggleRowSelection = (id: number) => {
    setSelectedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const toggleSelectAll = () => {
    if (selectedIds.length === candidates.length && candidates.length > 0) {
      setSelectedIds([]);
    } else {
      setSelectedIds(candidates.map((c) => c.id));
    }
  };

  const inspectorHref = (id: number) => `/?view=inspector&candidate=${id}`;

  const handleOpenRowContextMenu = (e: React.MouseEvent, candidate: CandidateSummary) => {
    e.preventDefault();
    const menuW = 240;
    const menuH = 220;
    const x = Math.min(e.clientX, Math.max(12, window.innerWidth - menuW - 12));
    const y = Math.min(e.clientY, Math.max(12, window.innerHeight - menuH - 12));
    setContextMenu({ x, y, candidate });
  };

  const viewedSet = new Set(viewedCandidateIds);
  const dismissedCountInView = candidates.filter((c) => c.triageStatus === 'dismissed').length;

  const buildExportUrl = (format: 'csv' | 'votable' | 'ecsv' | 'json') => {
    const qs = new URLSearchParams({ format });
    if (primaryClass !== 'all') qs.set('primaryClass', primaryClass);
    if (releaseFilter !== 'all') qs.set('release', releaseFilter);
    if (noveltyStatus !== 'all') qs.set('noveltyStatus', noveltyStatus);
    if (triageStatus !== 'all') qs.set('triageStatus', triageStatus);
    if (minConfidence > 0) qs.set('minConfidence', String(minConfidence));
    if (minMultiplicity > 1) qs.set('minMultiplicity', String(minMultiplicity));
    if (multiHitOnly) qs.set('multiHitOnly', 'true');
    if (multiPlanetOnly) qs.set('multiPlanetOnly', 'true');
    qs.set('sortBy', sortBy);
    qs.set('sortDir', sortDir);
    return `/api/candidates/export?${qs.toString()}`;
  };

  return (
    <div className="space-y-5">
      {/* Filter & Export Bar */}
      <section className="border border-[#1C2633] bg-[#0B1016] p-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1C2633] pb-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              Curated Anomaly, Exoplanet, Brown Dwarf &amp; Multiple-System Discoveries
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Auto-deduplicated across jobs and cross-matched against NASA Confirmed Planets, TESS TOI, Kepler KOI, and SIMBAD feature catalogues.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <a
              href={buildExportUrl('votable')}
              download="gaia-sentinel-targets.vot"
              title="Download IVOA VOTable 1.4 (.vot) with standard UCDs & ICRS J2016.0 metadata for TOPCAT, Aladin, and Astropy"
              className="inline-flex items-center gap-1.5 border border-cyan-500/50 bg-cyan-500/10 px-2.5 py-1.5 text-xs font-medium text-cyan-300 transition-colors hover:bg-cyan-500/20 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" />
              <span>VOTable (.vot)</span>
            </a>
            <a
              href={buildExportUrl('ecsv')}
              download="gaia-sentinel-targets.ecsv"
              title="Download Astropy ECSV 1.0 target table with typed column units (astropy.table.Table.read)"
              className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-amber-500/60 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5 text-amber-400" />
              <span>Astropy ECSV</span>
            </a>
            <a
              href={buildExportUrl('csv')}
              download="gaia-sentinel-targets.csv"
              title="Download Observatory Target List CSV with ICRS sexagesimal, parallax/PM uncertainties, ephemeris, RV K1, and SIMBAD/Aladin URLs"
              className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-emerald-500/60 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5 text-emerald-400" />
              <span>CSV</span>
            </a>
            <a
              href={buildExportUrl('json')}
              download="gaia-sentinel-targets.json"
              title="Download structured JSON target catalogue (schema v2)"
              className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-2.5 py-1.5 text-xs font-medium text-slate-300 transition-colors hover:border-slate-500 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5 text-slate-400" />
              <span>JSON</span>
            </a>
          </div>
        </div>

        {/* Interactive Category Filter Buttons */}
        <div className="mt-4 flex flex-wrap items-center gap-1.5">
          {CLASS_FILTERS.map((f) => (
            <button
              key={f.id}
              onClick={() => setPrimaryClass(f.id)}
              className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                primaryClass === f.id
                  ? 'bg-emerald-600 text-slate-950 font-semibold'
                  : 'border border-[#1C2633] bg-[#070B10] text-slate-300 hover:border-slate-600'
              }`}
            >
              {f.label}
            </button>
          ))}
          <SettingTip
            title="Multi-Channel Detections"
            tip="Shows only targets flagged by 2 or more independent detection channels simultaneously (for example, a star with both a planetary transit signal and a wide co-moving companion)."
          >
            <button
              onClick={() => setMultiHitOnly((v) => !v)}
              className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                multiHitOnly
                  ? 'bg-amber-500 text-slate-950 font-semibold'
                  : 'border border-[#1C2633] bg-[#070B10] text-amber-300 hover:border-amber-500/60'
              }`}
            >
              Multi-Hit Only (2+ Flags)
            </button>
          </SettingTip>
          <SettingTip
            title="Multi-Planet / Multi-Body Systems (2+)"
            tip="Shows only host stars where 2 or more distinct orbiting planetary/substellar bodies (b, c, d...) were detected across iterative BLS passes, Gaia NSS astrometry/RV, TTVs, or outer RV/RUWE excesses."
          >
            <button
              onClick={() => setMultiPlanetOnly((v) => !v)}
              className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                multiPlanetOnly
                  ? 'bg-cyan-500 text-slate-950 font-semibold'
                  : 'border border-[#1C2633] bg-[#070B10] text-cyan-300 hover:border-cyan-500/60'
              }`}
            >
              Multi-Planet (2+ Bodies)
            </button>
          </SettingTip>
        </div>

        {/* Search, Release, Novelty, Multiplicity, Triage & Sort Controls */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-8">
          <div className="relative md:col-span-2">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search Gaia ID, HD/HIP/Gaia-BH designation, or hypothesis..."
              className="w-full border border-[#1C2633] bg-[#05070A] py-2 pl-8 pr-3 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          <SettingTip
            block
            title="Filter by Gaia Data Release"
            tip="Restrict the table to targets scanned from Gaia DR4 (5.5-year baseline) or Gaia DR3 (legacy 34-month baseline)."
          >
            <select
              value={releaseFilter}
              onChange={(e) => setReleaseFilter(e.target.value)}
              className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-2 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
            >
              <option value="all">All Releases</option>
              <option value="gaiadr4">Gaia DR4 Only</option>
              <option value="gaiadr3">Gaia DR3 Only</option>
            </select>
          </SettingTip>

          <SettingTip
            block
            title="Filter by Catalogue Novelty"
            tip="Filter between brand-new uncataloged anomalies vs. already-known exoplanets, Gaia DR4 dormant black holes, TESS/Kepler candidates, or vetted binaries."
          >
            <select
              value={noveltyStatus}
              onChange={(e) => setNoveltyStatus(e.target.value)}
              className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-2 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
            >
              <option value="all">All Novelty States</option>
              <option value="novel">Novel Uncataloged</option>
              <option value="known_planet">Known Confirmed Planets</option>
              <option value="known_compact">Known BH / Compact (DR4/SIMBAD)</option>
              <option value="known_candidate">Known Candidates (DR4/TOI/KOI)</option>
              <option value="known_binary">Vetted Binaries</option>
            </select>
          </SettingTip>

          <SettingTip
            block
            title="Minimum Star Multiplicity (N★)"
            tip="Filters by total gravitationally bound stars in the system: 2+★ finds binaries, 3+★ finds triple systems, up to 8+★ ultra-rare octuple hierarchies."
          >
            <select
              value={minMultiplicity}
              onChange={(e) => setMinMultiplicity(Number(e.target.value))}
              className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-2 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
            >
              <option value={1}>Multiplicity: Any (1+★)</option>
              <option value={2}>Binary+ (2+★)</option>
              <option value={3}>Triple+ (3+★)</option>
              <option value={4}>Quadruple+ (4+★)</option>
              <option value={5}>Quintuple+ (5+★)</option>
              <option value={8}>Octuple+ (8+★)</option>
            </select>
          </SettingTip>

          <SettingTip
            block
            title="Analyst Triage Status"
            tip="Filter by your personal review state: Unreviewed (new targets), Watchlist (saved favorites), or Dismissed (false alarms you chose to hide)."
          >
            <select
              value={triageStatus}
              onChange={(e) => setTriageStatus(e.target.value)}
              className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-2 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
            >
              <option value="all">All Triage States</option>
              <option value="unreviewed">Unreviewed</option>
              <option value="watchlist">Watchlist</option>
              <option value="dismissed">Dismissed</option>
            </select>
          </SettingTip>

          <div className="flex items-stretch md:col-span-2">
            <SettingTip
              block
              className="min-w-0 flex-1"
              title="Sort Column"
              tip="Choose how discoveries are ordered—by astrophysical Certainty (%), Combined DSP+ML Score, Distance in light-years, BLS signal-to-noise ratio (SNR), or Orbital Period."
            >
              <select
                value={sortBy}
                onChange={(e) => handleSortFieldChange(e.target.value)}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-2 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
              >
                <option value="confidence">Sort: Certainty (%)</option>
                <option value="score">Sort: Combined Score</option>
                <option value="distance">Sort: Distance (ly)</option>
                <option value="multiplicity">Sort: Multiplicity (N★)</option>
                <option value="period">Sort: Orbital Period (d)</option>
                <option value="snr">Sort: BLS SNR</option>
                <option value="radius_mass">Sort: Radius / Mass</option>
                <option value="class">Sort: Category (A–Z)</option>
                <option value="planets_first">Sort: Possible Planets</option>
                <option value="catalog">Sort: Catalogue Match</option>
                <option value="newest">Sort: Most Recent</option>
              </select>
            </SettingTip>
            <SettingTip
              title="Sort Direction"
              tip={sortDir === 'asc' ? 'Currently Ascending (lowest to highest). Click to flip to Descending.' : 'Currently Descending (highest to lowest). Click to flip to Ascending.'}
            >
              <button
                type="button"
                onClick={() => setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))}
                className="inline-flex h-full items-center gap-1 border border-l-0 border-[#1C2633] bg-[#111822] px-2.5 py-2 font-mono text-[11px] font-medium text-emerald-400 transition-colors hover:bg-[#172130] whitespace-nowrap shrink-0"
              >
                {sortDir === 'asc' ? <ArrowUp className="h-3.5 w-3.5" /> : <ArrowDown className="h-3.5 w-3.5" />}
                <span>{sortDir === 'asc' ? 'Asc' : 'Desc'}</span>
              </button>
            </SettingTip>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-400">
          <div className="flex flex-wrap items-center gap-6">
            <div className="flex items-center gap-2.5">
              <FieldLabel
                compact
                label={
                  <span>
                    Min Certainty: <strong className="text-emerald-300">{minConfidence}%</strong>
                  </span>
                }
                title="Minimum Astrophysical Certainty (%)"
                tip="Hides low-confidence detections below this threshold. Certainty combines orbital/transit signal-to-noise, binary false-positive vetting, and external catalogue verification."
              />
              <input
                type="range"
                min={0}
                max={95}
                step={5}
                value={minConfidence}
                onChange={(e) => setMinConfidence(Number(e.target.value))}
                className="w-32 accent-emerald-500"
              />
            </div>
            <div className="flex items-center gap-2.5">
              <FieldLabel
                compact
                label={
                  <span>
                    Min Score: <strong className="text-slate-200">{minScore}</strong>
                  </span>
                }
                title="Minimum Combined Anomaly Score (0–100)"
                tip="Filters by the blended DSP + Neural Ensemble anomaly score (0 = completely quiet star, 100 = extreme high-priority anomaly)."
              />
              <input
                type="range"
                min={0}
                max={90}
                step={5}
                value={minScore}
                onChange={(e) => setMinScore(Number(e.target.value))}
                className="w-28 accent-emerald-500"
              />
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            {selectedIds.length > 0 && (
              <div className="flex items-center gap-2 border border-rose-500/40 bg-rose-950/20 px-2.5 py-1">
                <span className="font-mono text-[11px] text-rose-200">{selectedIds.length} selected</span>
                <button
                  type="button"
                  onClick={() => void handleDeleteSelected()}
                  disabled={deleting}
                  className="inline-flex items-center gap-1 bg-rose-600 px-2 py-0.5 text-[11px] font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
                >
                  <Trash2 className="h-3 w-3" />
                  <span>Remove Selected</span>
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedIds([])}
                  className="text-[11px] text-slate-400 hover:text-slate-200"
                >
                  Clear
                </button>
              </div>
            )}
            <button
              type="button"
              onClick={() => void handleClearDismissed()}
              disabled={deleting}
              title="Permanently delete all targets marked as Dismissed"
              className={`inline-flex items-center gap-1 border px-2.5 py-1 font-mono text-[11px] transition-colors disabled:opacity-50 ${
                confirmClearDismissed
                  ? 'border-rose-500 bg-rose-600 font-semibold text-white'
                  : 'border-[#1C2633] bg-[#070B10] text-slate-300 hover:border-rose-500/60 hover:text-rose-300'
              }`}
            >
              <Trash2 className="h-3 w-3" />
              <span>
                {confirmClearDismissed
                  ? 'Click again to delete all Dismissed'
                  : `Remove Dismissed${dismissedCountInView > 0 ? ` (${dismissedCountInView})` : ''}`}
              </span>
            </button>
            <div className="inline-flex items-center gap-1.5 font-mono text-[11px]">
              <span className="text-slate-400">Limit:</span>
              <select
                value={resultLimit}
                onChange={(e) => setResultLimit(Number(e.target.value))}
                aria-label="Maximum targets displayed"
                className="border border-[#1C2633] bg-[#05070A] px-2 py-1 font-mono text-[11px] text-slate-200 focus:border-emerald-500 focus:outline-none"
              >
                <option value={250}>250</option>
                <option value={500}>500</option>
                <option value={1000}>1,000</option>
                <option value={2500}>2,500</option>
                <option value={5000}>5,000</option>
              </select>
            </div>
            <span className="font-mono tabular-nums">
              {candidates.length.toLocaleString()} unique targets · Right-click any row for new tab
            </span>
          </div>
        </div>
      </section>

      {notice && (
        <div className="flex items-center justify-between border border-emerald-500/40 bg-emerald-950/20 px-3 py-2 text-xs text-emerald-300">
          <span>{notice}</span>
          <button type="button" onClick={() => setNotice(null)} className="text-slate-400 hover:text-slate-100">
            ×
          </button>
        </div>
      )}

      {error && (
        <div className="border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-300">{error}</div>
      )}

      {/* High-Density Candidate Data Table */}
      <section className="overflow-x-auto border border-[#1C2633] bg-[#0B1016]">
        {loading ? (
          <div className="p-8 text-center font-mono text-xs text-slate-400">
            Loading SQLite discovery index...
          </div>
        ) : candidates.length === 0 ? (
          <div className="p-10 text-center">
            <p className="text-sm text-slate-300">No candidates match the active filter criteria.</p>
            <p className="mt-1 text-xs text-slate-500">
              Run a Gaia DR4 Multi-Target Sweep or Ground-Truth Benchmark to populate live targets.
            </p>
          </div>
        ) : (
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#1C2633] bg-[#070B10] font-mono text-[11px] text-slate-400">
              <tr>
                <th className="w-9 px-3 py-3 text-center">
                  <input
                    type="checkbox"
                    checked={candidates.length > 0 && selectedIds.length === candidates.length}
                    onChange={toggleSelectAll}
                    aria-label="Select all displayed discoveries"
                    className="h-3.5 w-3.5 accent-emerald-500"
                  />
                </th>
                <th className="px-3 py-3">
                  <button
                    type="button"
                    onClick={() => handleHeaderSort('class')}
                    className="inline-flex items-center gap-1 hover:text-slate-100"
                  >
                    <span>Gaia Source &amp; Classification</span>
                    {renderSortIndicator('class')}
                  </button>
                </th>
                <th className="px-3 py-3 text-right">
                  <button
                    type="button"
                    onClick={() => handleHeaderSort('confidence')}
                    className="inline-flex items-center justify-end gap-1 hover:text-slate-100"
                  >
                    <span>Certainty</span>
                    {renderSortIndicator('confidence')}
                  </button>
                </th>
                <th className="px-3 py-3 text-right">
                  <button
                    type="button"
                    onClick={() => handleHeaderSort('distance')}
                    className="inline-flex items-center justify-end gap-1 hover:text-slate-100"
                  >
                    <span>Distance &amp; Host</span>
                    {renderSortIndicator('distance')}
                  </button>
                </th>
                <th className="px-3 py-3 text-right">
                  <button
                    type="button"
                    onClick={() => handleHeaderSort('multiplicity')}
                    className="inline-flex items-center justify-end gap-1 hover:text-slate-100"
                  >
                    <span>Multiplicity</span>
                    {renderSortIndicator('multiplicity')}
                  </button>
                </th>
                <th className="px-3 py-3 text-right">
                  <button
                    type="button"
                    onClick={() => handleHeaderSort('period')}
                    className="inline-flex items-center justify-end gap-1 hover:text-slate-100"
                  >
                    <span>Period / SNR</span>
                    {renderSortIndicator('period')}
                  </button>
                </th>
                <th className="px-3 py-3 text-right">
                  <button
                    type="button"
                    onClick={() => handleHeaderSort('radius_mass')}
                    className="inline-flex items-center justify-end gap-1 hover:text-slate-100"
                  >
                    <span>Rp (R⊕) / M2 (M☉)</span>
                    {renderSortIndicator('radius_mass')}
                  </button>
                </th>
                <th className="px-3 py-3">
                  <button
                    type="button"
                    onClick={() => handleHeaderSort('catalog')}
                    className="inline-flex items-center gap-1 hover:text-slate-100"
                  >
                    <span>Catalogue Cross-Match</span>
                    {renderSortIndicator('catalog')}
                  </button>
                </th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#161E29]">
              {candidates.map((c) => {
                const extraCats = (c.detectedCategories ?? []).filter((cat) => cat !== c.primaryClass);
                const dist = formatDistanceCompact(c.distancePc);
                const hits = c.catalogHits ?? [];
                const extraHits = hits.filter((h) => h.catalog !== 'NASA Confirmed');
                const detCount = c.detectionCount ?? 1;
                const isLastInspected = lastInspectedId === c.id;
                const isViewed = viewedSet.has(c.id);
                const isSelected = selectedIds.includes(c.id);
                return (
                  <tr
                    key={c.id}
                    id={`discovery-row-${c.id}`}
                    onContextMenu={(e) => handleOpenRowContextMenu(e, c)}
                    className={`transition-colors ${
                      isLastInspected
                        ? 'border-l-2 border-l-emerald-400 bg-emerald-950/20 hover:bg-emerald-950/30'
                        : isSelected
                          ? 'bg-slate-800/40 hover:bg-slate-800/60'
                          : 'hover:bg-[#101720]'
                    }`}
                  >
                    <td className="px-3 py-3 text-center">
                      <input
                        type="checkbox"
                        checked={isSelected}
                        onChange={() => toggleRowSelection(c.id)}
                        aria-label={`Select Gaia ${c.sourceId}`}
                        className="h-3.5 w-3.5 accent-emerald-500"
                      />
                    </td>
                    <td className="max-w-md px-3 py-3">
                      <div className="flex flex-wrap items-center gap-2">
                        <a
                          href={inspectorHref(c.id)}
                          onClick={(e) => {
                            if (e.metaKey || e.ctrlKey || e.shiftKey || e.button === 1) return;
                            e.preventDefault();
                            onInspectCandidate(c.id);
                          }}
                          title="Click to inspect · Ctrl/Middle-click or Right-click to open in new tab"
                          className="font-mono text-xs font-semibold tabular-nums text-slate-100 hover:text-emerald-400"
                        >
                          Gaia {c.release.toUpperCase()} {c.sourceId}
                        </a>
                        {c.designations && c.designations.length > 0 && (
                          <span
                            title={`Known designations: ${c.designations.join(' · ')}`}
                            className="font-mono text-[11px] font-medium text-cyan-300"
                          >
                            {c.designations.slice(0, 2).join(' · ')}
                          </span>
                        )}
                        {isLastInspected ? (
                          <span className="border border-emerald-500/50 bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                            Last viewed
                          </span>
                        ) : isViewed ? (
                          <span className="font-mono text-[10px] text-slate-500">Viewed</span>
                        ) : null}
                        {detCount > 1 && (
                          <span
                            title={`Rediscovered across jobs: ${(c.detectedJobIds ?? []).join(', ')}`}
                            className="font-mono text-[10px] text-cyan-400"
                          >
                            Found {detCount}× across jobs
                          </span>
                        )}
                      </div>
                      <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-[11px]">
                        <span className={`font-medium ${classToneText(c.primaryClass)}`}>
                          {formatClassLabel(c.primaryClass)}
                        </span>
                        {extraCats.map((ec) => (
                          <React.Fragment key={ec}>
                            <span className="text-slate-600" aria-hidden="true">+</span>
                            <span className={classToneText(ec)}>{formatClassLabel(ec)}</span>
                          </React.Fragment>
                        ))}
                        <span className="text-slate-600" aria-hidden="true">·</span>
                        <span
                          className={
                            c.noveltyStatus === 'known_planet'
                              ? 'text-emerald-300'
                              : c.noveltyStatus === 'known_compact'
                                ? 'text-fuchsia-300'
                                : c.noveltyStatus === 'known_candidate'
                                  ? 'text-sky-300'
                                  : c.noveltyStatus === 'known_binary'
                                    ? 'text-rose-300'
                                    : 'text-amber-300'
                          }
                        >
                          {formatNoveltyLabel(c.noveltyStatus)}
                        </span>
                        {c.hasGeminiReview && (
                          <>
                            <span className="text-slate-600" aria-hidden="true">·</span>
                            <span className="text-slate-300">STOLAS Reviewed</span>
                          </>
                        )}
                        {(c.planetCount ?? 0) >= 2 && (
                          <>
                            <span className="text-slate-600" aria-hidden="true">·</span>
                            <span className="font-mono font-semibold text-cyan-300">
                              {c.planetCount} orbiting bodies
                            </span>
                          </>
                        )}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
                        <span className="uppercase tracking-wider text-slate-500">Method:</span>
                        <span className={`font-semibold ${detectionMethodToneText(c.detectionMethod)}`}>
                          {formatDetectionMethodLabel(c.detectionMethod)}
                        </span>
                        {(c.detectionMethods?.length ?? 0) > 1 && (
                          <span className="text-slate-500">
                            (+{(c.detectionMethods?.length ?? 1) - 1} more channel
                            {(c.detectionMethods?.length ?? 1) - 1 === 1 ? '' : 's'})
                          </span>
                        )}
                      </div>
                      <p className="mt-1 line-clamp-1 text-[11px] text-slate-400">{c.summaryHypothesis}</p>
                    </td>

                    {/* Discovery Certainty (%) */}
                    <td className="px-3 py-3 text-right font-mono tabular-nums" title={c.confidenceBasis}>
                      <div className={`text-sm font-semibold ${confidenceColorText(c.confidencePercent)}`}>
                        {c.confidencePercent}%
                      </div>
                      <div className="ml-auto mt-1 h-1 w-16 bg-[#141D28]">
                        <div
                          className={`h-full ${confidenceBarColor(c.confidencePercent)}`}
                          style={{ width: `${Math.min(100, Math.max(4, c.confidencePercent))}%` }}
                        />
                      </div>
                      <div className="mt-1 text-[10px] text-slate-400">
                        {c.confidenceTier}
                        {c.mlScore !== null ? ` · ML ${(c.mlScore * 100).toFixed(0)}%` : ''}
                      </div>
                    </td>

                    {/* Distance (ly / pc) & Host MK Spectral Classification */}
                    <td
                      className="px-3 py-3 text-right font-mono tabular-nums"
                      title={c.spectralType ? `${c.spectralType} — ${describeSpectralType(c.spectralType)}` : undefined}
                    >
                      <div className="text-xs font-semibold text-slate-100">{dist.lyText}</div>
                      <div className="text-[10px] text-slate-300">
                        {dist.pcText}
                        {c.spectralType ? (
                          <span className="ml-1 font-semibold text-amber-300">· {c.spectralType}</span>
                        ) : null}
                      </div>
                      <div className="text-[10px] text-slate-500">
                        {fmt(c.photGMeanMag, 2, ' mag')}
                      </div>
                    </td>

                    <td className="px-3 py-3 text-right font-mono tabular-nums">
                      <div
                        className={
                          c.multiplicityOrder >= 8
                            ? 'font-bold text-amber-300'
                            : c.multiplicityOrder >= 3
                              ? 'font-semibold text-amber-400'
                              : c.multiplicityOrder === 2
                                ? 'text-slate-200'
                                : 'text-slate-500'
                        }
                      >
                        {c.multiplicityLabel}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        {c.multiplicityOrder}★ · Score {c.combinedScore.toFixed(0)}
                      </div>
                    </td>

                    <td className="px-3 py-3 text-right font-mono tabular-nums text-slate-200">
                      <div>{fmt(c.orbitalPeriodDays, 4, ' d')}</div>
                      <div className="text-[11px] text-slate-500">
                        {c.blsSnr > 0
                          ? `BLS SNR ${c.blsSnr.toFixed(1)}`
                          : c.detectionMethod?.startsWith('rv_nss_orbit')
                            ? 'RV Orbit (NSS)'
                            : c.detectionMethod?.startsWith('astrometric_nss')
                              ? 'Astrometric (NSS)'
                              : 'No BLS'}
                      </div>
                    </td>

                    <td className="px-3 py-3 text-right font-mono tabular-nums text-slate-200">
                      {c.companionMinMassSolar !== null ? (
                        <span className={c.primaryClass === 'brown_dwarf' ? 'text-orange-400' : 'text-amber-400'}>
                          {c.companionMinMassSolar < 0.08
                            ? `${(c.companionMinMassSolar * 1047.56).toFixed(1)} M_Jup`
                            : `${c.companionMinMassSolar.toFixed(3)} M☉`}
                        </span>
                      ) : (
                        <span>{fmt(c.planetRadiusEarth, 2, ' R⊕')}</span>
                      )}
                      <div className="text-[11px] text-slate-500">
                        {c.companionMinMassSolar !== null && c.companionMinMassSolar < 0.08
                          ? `${c.companionMinMassSolar.toFixed(4)} M☉`
                          : c.transitDepthPpm
                            ? `${c.transitDepthPpm.toLocaleString()} ppm`
                            : fmt(c.teffK, 0, ' K')}
                      </div>
                    </td>

                    <td className="px-3 py-3">
                      {c.nasaPlanetName ? (
                        <div>
                          <div className="font-medium text-emerald-400">{c.nasaPlanetName}</div>
                          <div className="text-[11px] text-slate-400">
                            NASA · {c.nasaDiscoveryMethod ?? 'Confirmed'}
                          </div>
                          {extraHits.slice(0, 1).map((h, i) => (
                            <div key={i} className={`mt-0.5 text-[10px] ${catalogHitTone(h)}`}>
                              {h.catalog}: {h.identifier} ({h.objectType})
                            </div>
                          ))}
                        </div>
                      ) : extraHits.length > 0 ? (
                        <div className="space-y-0.5">
                          {extraHits.slice(0, 2).map((h, i) => (
                            <div key={i}>
                              <div className={`font-medium ${catalogHitTone(h)}`}>
                                {h.catalog}: {h.identifier}
                              </div>
                              <div className="text-[10px] text-slate-400">
                                {h.objectType}
                                {h.details ? ` · ${h.details}` : ''}
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <span className="text-[11px] text-slate-500">Uncataloged</span>
                      )}
                    </td>

                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <a
                          href={inspectorHref(c.id)}
                          onClick={(e) => {
                            if (e.metaKey || e.ctrlKey || e.shiftKey || e.button === 1) return;
                            e.preventDefault();
                            onInspectCandidate(c.id);
                          }}
                          title="Inspect target (Ctrl/Middle-click for new tab)"
                          className="inline-flex items-center gap-1 border border-emerald-500/50 bg-emerald-500/10 px-2.5 py-1.5 text-[11px] font-medium text-emerald-300 transition-colors hover:bg-emerald-500/20"
                        >
                          <Eye className="h-3 w-3" />
                          <span>Inspect</span>
                        </a>
                        <button
                          onClick={() =>
                            handleSetTriage(c.id, c.triageStatus === 'watchlist' ? 'unreviewed' : 'watchlist')
                          }
                          title="Toggle Watchlist"
                          className={`border p-1.5 transition-colors ${
                            c.triageStatus === 'watchlist'
                              ? 'border-amber-500/70 bg-amber-500/15 text-amber-400'
                              : 'border-[#1C2633] bg-[#070B10] text-slate-400 hover:text-amber-400'
                          }`}
                        >
                          <Bookmark className="h-3.5 w-3.5" />
                        </button>
                        <button
                          onClick={() =>
                            handleSetTriage(c.id, c.triageStatus === 'dismissed' ? 'unreviewed' : 'dismissed')
                          }
                          title="Toggle Dismissed"
                          className={`border p-1.5 transition-colors ${
                            c.triageStatus === 'dismissed'
                              ? 'border-rose-500/70 bg-rose-500/15 text-rose-400'
                              : 'border-[#1C2633] bg-[#070B10] text-slate-400 hover:text-rose-400'
                          }`}
                        >
                          <XCircle className="h-3.5 w-3.5" />
                        </button>
                        {confirmDeleteId === c.id ? (
                          <button
                            type="button"
                            onClick={() => void handleDeleteOne(c.id)}
                            disabled={deleting}
                            className="border border-rose-500 bg-rose-600 px-2 py-1 text-[10px] font-semibold text-white hover:bg-rose-500 whitespace-nowrap"
                          >
                            Remove?
                          </button>
                        ) : (
                          <button
                            type="button"
                            onClick={() => {
                              setConfirmDeleteId(c.id);
                              setTimeout(() => {
                                setConfirmDeleteId((cur) => (cur === c.id ? null : cur));
                              }, 3500);
                            }}
                            title="Remove from Discoveries"
                            className="border border-[#1C2633] bg-[#070B10] p-1.5 text-slate-500 transition-colors hover:border-rose-500/60 hover:text-rose-400"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </section>

      {/* Right-Click Context Menu for Discoveries */}
      {contextMenu && (
        <div
          style={{ left: contextMenu.x, top: contextMenu.y }}
          onClick={(e) => e.stopPropagation()}
          className="fixed z-50 w-60 border border-[#2A394C] bg-[#0B1016] py-1 text-xs shadow-2xl"
        >
          <div className="border-b border-[#1C2633] px-3 py-1.5 font-mono text-[10px] text-slate-400">
            Gaia {contextMenu.candidate.release.toUpperCase()} {contextMenu.candidate.sourceId}
          </div>
          <button
            type="button"
            onClick={() => {
              const id = contextMenu.candidate.id;
              setContextMenu(null);
              onInspectCandidate(id);
            }}
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-slate-200 hover:bg-[#141D28]"
          >
            <Eye className="h-3.5 w-3.5 text-emerald-400" />
            <span>Open Inspector here</span>
          </button>
          <a
            href={inspectorHref(contextMenu.candidate.id)}
            target="_blank"
            rel="noopener noreferrer"
            onClick={() => setContextMenu(null)}
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-emerald-300 hover:bg-[#141D28]"
          >
            <ExternalLink className="h-3.5 w-3.5 text-emerald-400" />
            <span>Open Inspector in new tab</span>
          </a>
          {onTalkToStolas && (
            <button
              type="button"
              onClick={() => {
                const id = contextMenu.candidate.id;
                setContextMenu(null);
                onTalkToStolas(id);
              }}
              className="flex w-full items-center gap-2 px-3 py-2 text-left text-slate-200 hover:bg-[#141D28]"
            >
              <MessageSquare className="h-3.5 w-3.5 text-amber-400" />
              <span>Talk to STOLAS about target</span>
            </button>
          )}
          <div className="my-1 border-t border-[#1C2633]" />
          <button
            type="button"
            onClick={() => {
              const c = contextMenu.candidate;
              setContextMenu(null);
              void handleSetTriage(c.id, c.triageStatus === 'watchlist' ? 'unreviewed' : 'watchlist');
            }}
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-slate-200 hover:bg-[#141D28]"
          >
            <Bookmark className="h-3.5 w-3.5 text-amber-400" />
            <span>
              {contextMenu.candidate.triageStatus === 'watchlist' ? 'Remove from Watchlist' : 'Add to Watchlist'}
            </span>
          </button>
          <button
            type="button"
            onClick={() => {
              const id = contextMenu.candidate.id;
              setContextMenu(null);
              void handleDeleteOne(id);
            }}
            className="flex w-full items-center gap-2 px-3 py-2 text-left text-rose-400 hover:bg-rose-950/40"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>Remove from Discoveries</span>
          </button>
        </div>
      )}
    </div>
  );
};

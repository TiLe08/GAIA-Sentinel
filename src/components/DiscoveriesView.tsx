import React, { useCallback, useEffect, useState } from 'react';
import { Download, Eye, Search, Bookmark, XCircle } from 'lucide-react';
import { api, classToneText, fmt, formatClassLabel, formatNoveltyLabel } from '../lib/api.ts';
import type { CandidateSummary, TriageStatus } from '../shared/types.ts';

interface DiscoveriesViewProps {
  onInspectCandidate: (id: number) => void;
  onStatsChanged: () => void;
}

const CLASS_FILTERS = [
  { id: 'all', label: 'All Classes' },
  { id: 'planets_all', label: 'Possible Planets' },
  { id: 'multiple_system', label: 'Multiple Systems (3+★)' },
  { id: 'transit_planet', label: 'Transit Planet' },
  { id: 'rv_astrometric_planet', label: 'RV / Astrometric' },
  { id: 'compact_binary', label: 'Compact Binary' },
  { id: 'dust_dipper', label: 'Dust Dipper' },
  { id: 'spectral_anomaly', label: 'Spectral' },
  { id: 'eclipsing_binary', label: 'Filtered EB' },
];

export const DiscoveriesView: React.FC<DiscoveriesViewProps> = ({
  onInspectCandidate,
  onStatsChanged,
}) => {
  const [candidates, setCandidates] = useState<CandidateSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [primaryClass, setPrimaryClass] = useState('all');
  const [noveltyStatus, setNoveltyStatus] = useState('all');
  const [triageStatus, setTriageStatus] = useState('all');
  const [minMultiplicity, setMinMultiplicity] = useState(1);
  const [multiHitOnly, setMultiHitOnly] = useState(false);
  const [minScore, setMinScore] = useState(0);
  const [sortBy, setSortBy] = useState('score');
  const [search, setSearch] = useState('');

  const loadCandidates = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const { candidates: rows } = await api.listCandidates({
        primaryClass,
        noveltyStatus,
        triageStatus,
        minMultiplicity: minMultiplicity > 1 ? minMultiplicity : undefined,
        multiHitOnly,
        minScore,
        sortBy,
        search,
      });
      setCandidates(rows);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load candidates');
    } finally {
      setLoading(false);
    }
  }, [primaryClass, noveltyStatus, triageStatus, minMultiplicity, multiHitOnly, minScore, sortBy, search]);

  useEffect(() => {
    const timer = setTimeout(() => {
      void loadCandidates();
    }, 120);
    return () => clearTimeout(timer);
  }, [loadCandidates]);

  const handleSetTriage = async (id: number, status: TriageStatus) => {
    try {
      await api.updateCandidate(id, { triageStatus: status });
      setCandidates((prev) => prev.map((c) => (c.id === id ? { ...c, triageStatus: status } : c)));
      onStatsChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Update failed');
    }
  };

  const buildExportUrl = (format: 'csv' | 'json') => {
    const qs = new URLSearchParams({ format });
    if (primaryClass !== 'all') qs.set('primaryClass', primaryClass);
    if (noveltyStatus !== 'all') qs.set('noveltyStatus', noveltyStatus);
    if (triageStatus !== 'all') qs.set('triageStatus', triageStatus);
    if (minMultiplicity > 1) qs.set('minMultiplicity', String(minMultiplicity));
    if (multiHitOnly) qs.set('multiHitOnly', 'true');
    return `/api/candidates/export?${qs.toString()}`;
  };

  return (
    <div className="space-y-5">
      {/* Filter & Export Bar */}
      <section className="border border-[#1C2633] bg-[#0B1016] p-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1C2633] pb-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              Curated Anomaly, Exoplanet & Multiple-System Discoveries
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Sort and slice multi-category targets across planets, hierarchical N-tuple systems, compact binaries, dust dippers, and spectral anomalies.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <a
              href={buildExportUrl('csv')}
              download="gaia-sentinel-discoveries.csv"
              className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-3 py-2 text-xs font-medium text-slate-200 transition-colors hover:border-emerald-500/60 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5 text-emerald-400" />
              <span>Export CSV</span>
            </a>
            <a
              href={buildExportUrl('json')}
              download="gaia-sentinel-discoveries.json"
              className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-3 py-2 text-xs font-medium text-slate-200 transition-colors hover:border-amber-500/60 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5 text-amber-400" />
              <span>Export JSON</span>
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
        </div>

        {/* Search, Novelty, Multiplicity, Triage & Sort Controls */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-6">
          <div className="relative md:col-span-2">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search Gaia source_id, NASA planet, Triple/Octuple, or hypothesis..."
              className="w-full border border-[#1C2633] bg-[#05070A] py-2 pl-8 pr-3 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
            />
          </div>

          <select
            value={noveltyStatus}
            onChange={(e) => setNoveltyStatus(e.target.value)}
            className="border border-[#1C2633] bg-[#05070A] px-2.5 py-2 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
          >
            <option value="all">All Novelty States</option>
            <option value="novel">Novel Uncataloged</option>
            <option value="known_planet">NASA Confirmed Planets</option>
            <option value="known_binary">Vetted Binaries</option>
          </select>

          <select
            value={minMultiplicity}
            onChange={(e) => setMinMultiplicity(Number(e.target.value))}
            className="border border-[#1C2633] bg-[#05070A] px-2.5 py-2 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
          >
            <option value={1}>Multiplicity: Any (1+★)</option>
            <option value={2}>Binary+ (2+★)</option>
            <option value={3}>Triple+ (3+★)</option>
            <option value={4}>Quadruple+ (4+★)</option>
            <option value={5}>Quintuple+ (5+★)</option>
            <option value={8}>Octuple+ (8+★ Champagne!)</option>
          </select>

          <select
            value={triageStatus}
            onChange={(e) => setTriageStatus(e.target.value)}
            className="border border-[#1C2633] bg-[#05070A] px-2.5 py-2 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
          >
            <option value="all">All Triage States</option>
            <option value="unreviewed">Unreviewed</option>
            <option value="watchlist">Watchlist</option>
            <option value="dismissed">Dismissed</option>
          </select>

          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value)}
            className="border border-[#1C2633] bg-[#05070A] px-2.5 py-2 text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
          >
            <option value="score">Sort: Combined Score</option>
            <option value="planets_first">Sort: Possible Planets First</option>
            <option value="multiplicity">Sort: Highest Multiplicity (N★)</option>
            <option value="snr">Sort: BLS SNR</option>
            <option value="period">Sort: Orbital Period</option>
            <option value="newest">Sort: Most Recent</option>
          </select>
        </div>

        <div className="mt-3 flex items-center justify-between text-xs text-slate-400">
          <div className="flex items-center gap-3">
            <label className="font-mono text-[11px] tabular-nums">
              Min Score: <strong className="text-slate-200">{minScore}</strong>
            </label>
            <input
              type="range"
              min={0}
              max={90}
              step={5}
              value={minScore}
              onChange={(e) => setMinScore(Number(e.target.value))}
              className="w-36 accent-emerald-500"
            />
          </div>
          <span className="font-mono tabular-nums">{candidates.length} targets displayed</span>
        </div>
      </section>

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
              Run an All-in-One Multi-Target Sweep or Ground-Truth Benchmark to populate live ESA Gaia targets.
            </p>
          </div>
        ) : (
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#1C2633] bg-[#070B10] font-mono text-[11px] text-slate-400">
              <tr>
                <th className="px-4 py-3">Gaia Source & Detected Categories</th>
                <th className="px-3 py-3 text-right">Score / ML</th>
                <th className="px-3 py-3 text-right">Multiplicity</th>
                <th className="px-3 py-3 text-right">Period / SNR</th>
                <th className="px-3 py-3 text-right">Rp (R⊕) / M2 (M☉)</th>
                <th className="px-3 py-3">NASA Cross-Match</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#161E29]">
              {candidates.map((c) => {
                const extraCats = (c.detectedCategories ?? []).filter((cat) => cat !== c.primaryClass);
                return (
                  <tr key={c.id} className="transition-colors hover:bg-[#101720]">
                    <td className="max-w-md px-4 py-3">
                      <button
                        onClick={() => onInspectCandidate(c.id)}
                        className="font-mono text-xs font-semibold tabular-nums text-slate-100 hover:text-emerald-400"
                      >
                        Gaia {c.release.toUpperCase()} {c.sourceId}
                      </button>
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
                            <span className="text-slate-300">Gemini Reviewed</span>
                          </>
                        )}
                      </div>
                      <p className="mt-1 line-clamp-1 text-[11px] text-slate-400">{c.summaryHypothesis}</p>
                    </td>

                    <td className="px-3 py-3 text-right font-mono tabular-nums">
                      <div className="text-sm font-semibold text-slate-100">{c.combinedScore.toFixed(1)}</div>
                      <div className="text-[11px] text-slate-500">
                        DSP {c.dspScore.toFixed(0)} · ML {c.mlScore !== null ? `${(c.mlScore * 100).toFixed(0)}%` : '—'}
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
                        {c.multiplicityOrder}★ · {fmt(c.distancePc, 0, ' pc')}
                      </div>
                    </td>

                    <td className="px-3 py-3 text-right font-mono tabular-nums text-slate-200">
                      <div>{fmt(c.orbitalPeriodDays, 4, ' d')}</div>
                      <div className="text-[11px] text-slate-500">SNR {c.blsSnr.toFixed(1)}</div>
                    </td>

                    <td className="px-3 py-3 text-right font-mono tabular-nums text-slate-200">
                      {c.companionMinMassSolar !== null ? (
                        <span className="text-amber-400">{c.companionMinMassSolar.toFixed(3)} M☉</span>
                      ) : (
                        <span>{fmt(c.planetRadiusEarth, 2, ' R⊕')}</span>
                      )}
                      <div className="text-[11px] text-slate-500">
                        {c.transitDepthPpm ? `${c.transitDepthPpm.toLocaleString()} ppm` : fmt(c.photGMeanMag, 2, ' mag')}
                      </div>
                    </td>

                    <td className="px-3 py-3">
                      {c.nasaPlanetName ? (
                        <div>
                          <div className="font-medium text-emerald-400">{c.nasaPlanetName}</div>
                          <div className="text-[11px] text-slate-400">{c.nasaDiscoveryMethod ?? 'Confirmed'}</div>
                        </div>
                      ) : (
                        <span className="text-[11px] text-slate-500">Uncataloged</span>
                      )}
                    </td>

                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          onClick={() => onInspectCandidate(c.id)}
                          className="inline-flex items-center gap-1 border border-emerald-500/50 bg-emerald-500/10 px-2.5 py-1.5 text-[11px] font-medium text-emerald-300 transition-colors hover:bg-emerald-500/20"
                        >
                          <Eye className="h-3 w-3" />
                          <span>Inspect</span>
                        </button>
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
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </section>
    </div>
  );
};

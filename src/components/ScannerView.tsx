import React, { useEffect, useState } from 'react';
import { Play, Pause, RotateCcw, Database, ArrowRight, HardDrive, Trash2 } from 'lucide-react';
import type { DashboardStats, JobCheckpointRow } from '../lib/api.ts';
import { api } from '../lib/api.ts';
import type { GaiaRelease, ScanCohort, ScanConfig, ScanJobRecord, ScanStreamEvent } from '../shared/types.ts';
import { FieldLabel, SettingTip } from './InfoTooltip.tsx';

interface ScannerViewProps {
  stats: DashboardStats | null;
  jobs: ScanJobRecord[];
  activeJob: ScanJobRecord | null;
  checkpoints: JobCheckpointRow[];
  liveEvents: ScanStreamEvent[];
  onSelectJob: (jobId: string) => void;
  onJobCreatedAndStarted: (job: ScanJobRecord) => void;
  onJobDeleted: (deletedJobId?: string) => void;
  onRefresh: () => void;
  onNavigateDiscoveries: () => void;
  onNavigateBenchmark: () => void;
}

const SCAN_CONFIG_STORAGE_KEY = 'gaia_sentinel_scan_config_v2';

const DEFAULT_CONFIG: ScanConfig = {
  name: 'Gaia DR4 All-in-One Multi-Target Sweep',
  release: 'gaiadr4',
  cohort: 'multi_sweep',
  batchSize: 6,
  maxStars: 24,
  raDeg: 290.667,
  decDeg: 44.5,
  radiusDeg: 0.75,
  minMag: 7,
  maxMag: 14.5,
  customSourceIds: [],
  detrendSigma: 3.5,
  detrendWindow: 35,
  blsMinPeriodDays: 0.4,
  blsMaxPeriodDays: 20,
  channels: {
    photometry: true,
    rvAndOrbits: true,
    spectra: true,
    compactBinaries: true,
    multipleSystems: true,
  },
  autoGeminiTopScore: false,
  storeOnlyInteresting: true,
  continueFromLastCursor: true,
  startSourceId: '',
};

function loadSavedScanConfig(): ScanConfig {
  try {
    const raw = window.localStorage.getItem(SCAN_CONFIG_STORAGE_KEY);
    if (!raw) return DEFAULT_CONFIG;
    const parsed = JSON.parse(raw) as Partial<ScanConfig>;
    return {
      ...DEFAULT_CONFIG,
      ...parsed,
      channels: {
        ...DEFAULT_CONFIG.channels,
        ...(parsed.channels ?? {}),
      },
      storeOnlyInteresting: parsed.storeOnlyInteresting !== false,
      continueFromLastCursor: parsed.continueFromLastCursor !== false,
      startSourceId: typeof parsed.startSourceId === 'string' ? parsed.startSourceId : '',
    };
  } catch {
    return DEFAULT_CONFIG;
  }
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 KB';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export const ScannerView: React.FC<ScannerViewProps> = ({
  stats,
  jobs,
  activeJob,
  checkpoints,
  liveEvents,
  onSelectJob,
  onJobCreatedAndStarted,
  onJobDeleted,
  onRefresh,
  onNavigateDiscoveries,
  onNavigateBenchmark,
}) => {
  const [config, setConfig] = useState<ScanConfig>(() => loadSavedScanConfig());
  const [customIdsText, setCustomIdsText] = useState(
    '5411736896952029568\n4373465352415301632\n2098964849867337856'
  );
  const [submitting, setSubmitting] = useState(false);
  const [pruning, setPruning] = useState(false);
  const [pruneNotice, setPruneNotice] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [confirmDeleteJobId, setConfirmDeleteJobId] = useState<string | null>(null);
  const [deletingJobId, setDeletingJobId] = useState<string | null>(null);
  const [confirmClearInactive, setConfirmClearInactive] = useState(false);
  const [clearingInactive, setClearingInactive] = useState(false);
  const [cohortCursor, setCohortCursor] = useState<{
    lastSourceId: string;
    totalJobs: number;
    scannedStars: number;
  }>({ lastSourceId: '0', totalJobs: 0, scannedStars: 0 });

  useEffect(() => {
    try {
      window.localStorage.setItem(SCAN_CONFIG_STORAGE_KEY, JSON.stringify(config));
    } catch {
      // ignore storage quota errors
    }
  }, [config]);

  useEffect(() => {
    if (config.cohort === 'custom_ids') return;
    let cancelled = false;
    void api
      .getScanCursor(config.release, config.cohort)
      .then((res) => {
        if (!cancelled) setCohortCursor(res);
      })
      .catch(() => {
        // non-fatal
      });
    return () => {
      cancelled = true;
    };
  }, [config.release, config.cohort, jobs]);

  const handlePruneStorage = async () => {
    setPruning(true);
    setPruneNotice(null);
    setErrorMsg(null);
    try {
      const res = await api.pruneStorage(true);
      setPruneNotice(
        `Compacted SQLite DB (${formatBytes(res.bytesBefore)} → ${formatBytes(res.bytesAfter)}, reclaimed ${formatBytes(res.bytesReclaimed)}). Removed ${res.quietCandidatesRemoved} quiet entries, ${res.orphanedStarsRemoved} unreferenced raw star caches, and ${res.oldCheckpointsRemoved} old checkpoints.`
      );
      onRefresh();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Database compaction failed');
    } finally {
      setPruning(false);
    }
  };

  const handleCohortChange = (cohort: ScanCohort) => {
    const names: Record<ScanCohort, string> = {
      multi_sweep: 'Gaia All-in-One Multi-Target Sweep',
      planetary_transit: 'Gaia Transit Candidate Stream',
      nss_orbits: 'NSS Orbits & Compact Binary Sweep',
      sky_cone: 'Kepler / Cygnus Sky Cone Sweep',
      spectral_survey: 'XP / RVS Spectral Anomaly Sweep',
      custom_ids: 'Targeted Gaia Source ID Batch',
      benchmark: 'Benchmark Calibration Run',
    };
    setConfig((prev) => ({ ...prev, cohort, name: names[cohort] }));
  };

  const handleLaunchNewJob = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    const cleanedStartId = (config.startSourceId ?? '').trim().replace(/^Gaia\s+DR[234]\s+/i, '');
    if (cleanedStartId && !/^\d{1,20}$/.test(cleanedStartId)) {
      setErrorMsg('Starting Gaia source_id must be a numeric ID (up to 20 digits) or left blank.');
      return;
    }
    setSubmitting(true);
    try {
      const payload: Partial<ScanConfig> = {
        ...config,
        startSourceId: cleanedStartId,
        customSourceIds:
          config.cohort === 'custom_ids'
            ? customIdsText
                .split(/[\s,;]+/)
                .map((s) => s.trim())
                .filter(Boolean)
            : [],
      };
      const { job } = await api.createScan(payload);
      const { job: started } = await api.startScan(job.id);
      onJobCreatedAndStarted(started);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to start batch scan');
    } finally {
      setSubmitting(false);
    }
  };

  const handleTogglePauseResume = async (job: ScanJobRecord) => {
    setErrorMsg(null);
    try {
      if (job.status === 'running') {
        await api.pauseScan(job.id);
      } else {
        await api.startScan(job.id);
      }
      onRefresh();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Action failed');
    }
  };

  const handleResetCursor = async (job: ScanJobRecord) => {
    setErrorMsg(null);
    try {
      await api.resetScan(job.id);
      onRefresh();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Reset failed');
    }
  };

  useEffect(() => {
    if (!confirmDeleteJobId) return;
    const t = window.setTimeout(() => setConfirmDeleteJobId(null), 4000);
    return () => window.clearTimeout(t);
  }, [confirmDeleteJobId]);

  useEffect(() => {
    if (!confirmClearInactive) return;
    const t = window.setTimeout(() => setConfirmClearInactive(false), 4000);
    return () => window.clearTimeout(t);
  }, [confirmClearInactive]);

  const handleDeleteJob = async (job: ScanJobRecord) => {
    if (confirmDeleteJobId !== job.id) {
      setConfirmDeleteJobId(job.id);
      return;
    }
    setErrorMsg(null);
    setDeletingJobId(job.id);
    try {
      await api.deleteScan(job.id);
      setConfirmDeleteJobId(null);
      onJobDeleted(job.id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to delete scan job');
    } finally {
      setDeletingJobId(null);
    }
  };

  const handleClearInactiveJobs = async () => {
    if (!confirmClearInactive) {
      setConfirmClearInactive(true);
      return;
    }
    setErrorMsg(null);
    setClearingInactive(true);
    try {
      await api.deleteInactiveScans();
      setConfirmClearInactive(false);
      onJobDeleted();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to clear inactive scan jobs');
    } finally {
      setClearingInactive(false);
    }
  };

  const inactiveJobCount = jobs.filter((j) => j.status !== 'running').length;

  const progressPct =
    activeJob && activeJob.config.maxStars > 0
      ? Math.min(100, Math.round((activeJob.processedCount / activeJob.config.maxStars) * 100))
      : 0;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[350px_1fr]">
      {/* Left Control & Parameter Rail */}
      <aside className="border border-[#1C2633] bg-[#0B1016] p-5">
        <div className="mb-4 border-b border-[#1C2633] pb-3">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-base font-semibold tracking-wide text-slate-100">
              Batch Scan Configuration
            </h2>
            <span className="font-mono text-xs text-emerald-400">
              {stats?.archiveTransport?.esaTapBypassed || stats?.archiveTransport?.dataLinkBypassed
                ? 'Mirror Pinned'
                : 'Multi-Mirror TAP'}
            </span>
          </div>
          <p className="mt-1 font-mono text-[10px] text-slate-500">
            {stats?.archiveTransport?.esaTapBypassed || stats?.archiveTransport?.dataLinkBypassed
              ? `ESA bypassed (pinned ${Math.max(
                  Math.ceil((stats?.archiveTransport?.esaTapBypassRemainingSec ?? 0) / 60),
                  Math.ceil((stats?.archiveTransport?.dataLinkBypassRemainingSec ?? 0) / 60)
                )}m) · ARI DR4 (${stats?.archiveTransport?.mirrors.ariDr4TapHits ?? 0}) · CDN77 (${stats?.archiveTransport?.mirrors.cdnBulkHits ?? 0})`
              : `Auto-failover: ARI Heidelberg DR4 (${stats?.archiveTransport?.mirrors.ariDr4TapHits ?? 0}) · ESA TAP · NASA IRSA · ESA CDN77`}
          </p>
        </div>

        <form onSubmit={handleLaunchNewJob} className="space-y-4">
          <div>
            <div className="mb-1.5">
              <FieldLabel
                label="Job Name"
                title="Scan Job Identifier"
                tip="A custom label saved with this scan's checkpoints and discoveries so you can tell runs apart later."
              />
            </div>
            <input
              type="text"
              value={config.name}
              onChange={(e) => setConfig({ ...config, name: e.target.value })}
              className="w-full border border-[#1C2633] bg-[#05070A] px-3 py-2 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
              required
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="mb-1.5">
                <FieldLabel
                  label="Gaia Release"
                  title="ESA Gaia Data Release"
                  tip="Choose which ESA Gaia catalogue release to query. DR4 covers 5.5 years of observations (much higher precision for long-period planets and dormant black holes); DR3 is the legacy 34-month release."
                  hint="Recommended: Gaia DR4 for maximum orbital sensitivity."
                />
              </div>
              <select
                value={config.release}
                onChange={(e) => setConfig({ ...config, release: e.target.value as GaiaRelease })}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-2 font-mono text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
              >
                <option value="gaiadr4">Gaia DR4 (Live · 5.5 yr)</option>
                <option value="gaiadr3">Gaia DR3 (Legacy)</option>
              </select>
            </div>
            <div>
              <div className="mb-1.5">
                <FieldLabel
                  label="Batch Size"
                  title="Stars Per Checkpoint Batch (1–25)"
                  tip="How many stars are downloaded and analyzed before saving a resumable SQLite checkpoint. Smaller batches save progress more frequently; larger batches reduce round-trip queries."
                  hint="Typical: 6–12 stars per batch."
                />
              </div>
              <input
                type="number"
                min={1}
                max={25}
                value={config.batchSize}
                onChange={(e) => setConfig({ ...config, batchSize: Number(e.target.value) })}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-2 font-mono text-xs tabular-nums text-slate-100 focus:border-emerald-500 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <div className="mb-1.5">
              <FieldLabel
                label="Target Cohort"
                title="Star Selection Strategy"
                tip="Controls which Gaia catalogue tables are queried: All-in-One blends planets, binaries, spectra, and compact objects; Planetary Transits focuses on dipping stars; NSS Orbits hunts wobbling stars and dormant black holes; Sky Cone searches a specific patch of sky."
              />
            </div>
            <select
              value={config.cohort}
              onChange={(e) => handleCohortChange(e.target.value as ScanCohort)}
              className="w-full border border-[#1C2633] bg-[#05070A] px-3 py-2 text-sm text-slate-100 focus:border-emerald-500 focus:outline-none"
            >
              <option value="multi_sweep">All-in-One Multi-Target Sweep (Planets + Multiples + Spectra + BH)</option>
              <option value="planetary_transit">Planetary Transit Candidates (vari_planetary_transit)</option>
              <option value="nss_orbits">Non-Single-Star Orbits & Compact Binaries (nss_two_body_orbit)</option>
              <option value="sky_cone">Sky Cone Search (ICRS RA / Dec)</option>
              <option value="spectral_survey">XP / RVS Spectral Anomaly Survey</option>
              <option value="custom_ids">Custom Gaia Source IDs</option>
            </select>
          </div>

          {config.cohort === 'sky_cone' && (
            <div className="grid grid-cols-3 gap-2 border border-[#1C2633] bg-[#070B10] p-3">
              <div>
                <div className="mb-1">
                  <FieldLabel
                    compact
                    label="RA (°)"
                    title="Right Ascension (ICRS Degrees)"
                    tip="Celestial longitude on the sky from 0° to 360° (East-West position, like longitude on Earth)."
                  />
                </div>
                <input
                  type="number"
                  step="0.01"
                  value={config.raDeg}
                  onChange={(e) => setConfig({ ...config, raDeg: Number(e.target.value) })}
                  className="w-full border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                />
              </div>
              <div>
                <div className="mb-1">
                  <FieldLabel
                    compact
                    label="Dec (°)"
                    title="Declination (ICRS Degrees)"
                    tip="Celestial latitude on the sky from −90° (South Pole) to +90° (North Pole), with 0° at the celestial equator."
                  />
                </div>
                <input
                  type="number"
                  step="0.01"
                  value={config.decDeg}
                  onChange={(e) => setConfig({ ...config, decDeg: Number(e.target.value) })}
                  className="w-full border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                />
              </div>
              <div>
                <div className="mb-1">
                  <FieldLabel
                    compact
                    label="Rad (°)"
                    title="Cone Search Radius (Degrees)"
                    tip="Angular radius around (RA, Dec) to search for stars. For reference, the Full Moon is ~0.5° wide."
                    hint="Range: 0.05° (tight cluster) to 5° (wide field)."
                  />
                </div>
                <input
                  type="number"
                  step="0.05"
                  min={0.05}
                  max={5}
                  value={config.radiusDeg}
                  onChange={(e) => setConfig({ ...config, radiusDeg: Number(e.target.value) })}
                  className="w-full border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                />
              </div>
            </div>
          )}

          {config.cohort === 'custom_ids' && (
            <div>
              <div className="mb-1.5">
                <FieldLabel
                  label="Gaia Source IDs (one per line)"
                  title="Exact Gaia Catalogue IDs"
                  tip="Paste specific 18–19 digit Gaia numeric source_id values (one per line or comma-separated) to inspect exact targets directly."
                />
              </div>
              <textarea
                rows={4}
                value={customIdsText}
                onChange={(e) => setCustomIdsText(e.target.value)}
                className="w-full border border-[#1C2633] bg-[#05070A] p-2.5 font-mono text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
              />
            </div>
          )}

          <div className="grid grid-cols-3 gap-2">
            <div>
              <div className="mb-1">
                <FieldLabel
                  compact
                  label="Max Stars"
                  title="Maximum Stars to Scan"
                  tip="Total number of stars this scan job will process before automatically completing. You can pause and resume at any time."
                />
              </div>
              <input
                type="number"
                min={1}
                max={50000}
                value={config.maxStars}
                onChange={(e) => setConfig({ ...config, maxStars: Number(e.target.value) })}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
            <div>
              <div className="mb-1">
                <FieldLabel
                  compact
                  label="Min G Mag"
                  title="Brightest Magnitude Limit (Inverted Scale)"
                  tip="Brightest Gaia G-band apparent magnitude included in the scan. In astronomy, LOWER numbers mean BRIGHTER stars (e.g. 5 = naked-eye star, 12 = faint telescope star)."
                  hint="Tip: Keep ≥ 5 to avoid saturated ultra-bright stars."
                />
              </div>
              <input
                type="number"
                step="0.5"
                value={config.minMag}
                onChange={(e) => setConfig({ ...config, minMag: Number(e.target.value) })}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
            <div>
              <div className="mb-1">
                <FieldLabel
                  compact
                  label="Max G Mag"
                  title="Faintest Magnitude Limit (Inverted Scale)"
                  tip="Faintest Gaia G-band apparent magnitude included in the scan. HIGHER numbers include fainter, more distant stars (e.g. 16 = good photometry, 19+ = noisy faint stars)."
                  hint="Tip: 14–16 gives crisp light curves and cleaner follow-up."
                />
              </div>
              <input
                type="number"
                step="0.5"
                value={config.maxMag}
                onChange={(e) => setConfig({ ...config, maxMag: Number(e.target.value) })}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
          </div>

          {config.cohort !== 'custom_ids' && (
            <div className="space-y-2 border border-[#1C2633] bg-[#070B10] p-3">
              <div className="flex items-center justify-between">
                <FieldLabel
                  label="Catalogue Cursor Position"
                  title="Resumable Sky-Order Bookmark"
                  tip="Gaia source_ids are ordered by sky patch (HEALPix). Tracking the cursor lets successive scan jobs march cleanly into brand-new parts of the galaxy without re-scanning old stars."
                />
                <span className="font-mono text-[10px] tabular-nums text-slate-500">
                  {cohortCursor.totalJobs > 0
                    ? `${cohortCursor.scannedStars.toLocaleString()} scanned (${cohortCursor.totalJobs} job${cohortCursor.totalJobs === 1 ? '' : 's'})`
                    : 'Fresh cohort'}
                </span>
              </div>

              <SettingTip
                block
                title="Auto-Advance Across Scans"
                tip="When enabled, new jobs automatically start strictly after the highest Gaia source_id scanned by previous jobs in this cohort so you never waste time scanning duplicates."
              >
                <label className="flex cursor-pointer items-start gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={config.continueFromLastCursor !== false}
                    onChange={(e) => setConfig({ ...config, continueFromLastCursor: e.target.checked })}
                    className="mt-0.5 accent-emerald-500"
                  />
                  <span>
                    Skip previously scanned stars{' '}
                    <span className="text-slate-500">
                      ({cohortCursor.lastSourceId !== '0'
                        ? `resume after ${cohortCursor.lastSourceId}`
                        : 'auto-advance across jobs'})
                    </span>
                  </span>
                </label>
              </SettingTip>

              <div>
                <div className="mb-1 flex items-center justify-between">
                  <FieldLabel
                    compact
                    label="Manual Starting source_id (optional)"
                    title="Jump to a Specific Catalogue Offset"
                    tip="Override the starting Gaia source_id manually to jump to a different region of the catalogue. Leave blank to auto-resume from your latest cursor."
                  />
                  <div className="flex items-center gap-2 font-mono text-[10px]">
                    {cohortCursor.lastSourceId !== '0' && (
                      <button
                        type="button"
                        onClick={() => setConfig({ ...config, startSourceId: cohortCursor.lastSourceId })}
                        className="text-emerald-400 hover:underline"
                      >
                        Use Latest
                      </button>
                    )}
                    {config.startSourceId && (
                      <button
                        type="button"
                        onClick={() => setConfig({ ...config, startSourceId: '' })}
                        className="text-slate-400 hover:text-slate-200 hover:underline"
                      >
                        Clear
                      </button>
                    )}
                  </div>
                </div>
                <input
                  type="text"
                  inputMode="numeric"
                  value={config.startSourceId ?? ''}
                  onChange={(e) => setConfig({ ...config, startSourceId: e.target.value })}
                  placeholder={
                    config.continueFromLastCursor !== false && cohortCursor.lastSourceId !== '0'
                      ? `Auto: > ${cohortCursor.lastSourceId}`
                      : '0 (start from beginning of catalogue)'
                  }
                  className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-100 placeholder:text-slate-600 focus:border-emerald-500 focus:outline-none"
                />
              </div>
            </div>
          )}

          {/* Multi-Modal Channel Matrix */}
          <div className="border-t border-[#1C2633] pt-3">
            <div className="mb-2">
              <FieldLabel
                label="Active Detection Channels"
                title="Multi-Modal Science Pipelines"
                tip="Enable or disable individual astrophysical detectors. Turning off channels you don't need can speed up scans by skipping extra ESA DataLink downloads."
              />
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs text-slate-300">
              <SettingTip
                title="Photometric Transits & Dust Dippers"
                tip="Downloads Gaia epoch light curves and runs Box Least Squares (BLS) to detect periodic planetary transits plus asymmetric dips caused by circumstellar dust clouds or disintegrating bodies."
              >
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={config.channels.photometry}
                    onChange={(e) =>
                      setConfig({ ...config, channels: { ...config.channels, photometry: e.target.checked } })
                    }
                    className="accent-emerald-500"
                  />
                  <span>Transits & Dust Dips</span>
                </label>
              </SettingTip>
              <SettingTip
                title="Radial Velocity & Astrometric Orbits"
                tip="Analyzes Gaia Non-Single-Star (NSS) spectroscopic and astrometric orbital solutions to find giant exoplanets, brown dwarfs, and binary companions from stellar wobble."
              >
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={config.channels.rvAndOrbits}
                    onChange={(e) =>
                      setConfig({ ...config, channels: { ...config.channels, rvAndOrbits: e.target.checked } })
                    }
                    className="accent-emerald-500"
                  />
                  <span>RV & NSS Orbits</span>
                </label>
              </SettingTip>
              <SettingTip
                title="BP/RP XP & RVS Spectral Diagnostics"
                tip="Downloads Gaia low-resolution XP and high-resolution RVS spectra to search for unusual emission/absorption lines, H-alpha activity, and infrared dust excess."
              >
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={config.channels.spectra}
                    onChange={(e) =>
                      setConfig({ ...config, channels: { ...config.channels, spectra: e.target.checked } })
                    }
                    className="accent-emerald-500"
                  />
                  <span>XP / RVS Spectra</span>
                </label>
              </SettingTip>
              <SettingTip
                title="Dormant Black Hole & Neutron Star Vetting"
                tip="Computes Keplerian mass functions from orbital wobble and checks for optical flux excess to flag dark, massive companions (≥ 1.4 M☉) such as dormant black holes or neutron stars."
              >
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={config.channels.compactBinaries}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        channels: { ...config.channels, compactBinaries: e.target.checked },
                      })
                    }
                    className="accent-emerald-500"
                  />
                  <span>Compact Binaries</span>
                </label>
              </SettingTip>
              <SettingTip
                block
                className="col-span-2"
                title="Hierarchical Multiple-Star Finder"
                tip="Searches nearby sky positions in Gaia for stars sharing the same distance (parallax) and 3D space velocity (proper motion) to uncover wide binaries, triples, quadruples, up to octuple+ systems."
              >
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={config.channels.multipleSystems}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        channels: { ...config.channels, multipleSystems: e.target.checked },
                      })
                    }
                    className="accent-amber-500"
                  />
                  <span>Multiple Systems (Triple → Octuple+ Co-Moving Finder)</span>
                </label>
              </SettingTip>
            </div>
          </div>

          {/* DSP Detrending & BLS Bounds */}
          <div className="space-y-2.5 border-t border-[#1C2633] pt-3">
            <FieldLabel
              label="Post-Processing & BLS Bounds"
              title="Light-Curve Detrending & Period Search"
              tip="Controls how raw brightness measurements are cleaned before searching for repeating transit dips via the Box Least Squares (BLS) algorithm."
            />
            <div className="grid grid-cols-2 gap-2">
              <div>
                <div className="mb-1">
                  <FieldLabel
                    compact
                    label={`Clip Sigma (${config.detrendSigma}σ)`}
                    title="Outlier Sigma-Clipping Threshold"
                    tip="Rejects sudden upward brightness spikes (cosmic rays or stellar flares) above this many standard deviations before detrending, while preserving downward transit dips."
                    hint="Lower (2–2.5σ) = aggressive; 3.5σ = balanced default."
                  />
                </div>
                <input
                  type="range"
                  min={2}
                  max={6}
                  step={0.5}
                  value={config.detrendSigma}
                  onChange={(e) => setConfig({ ...config, detrendSigma: Number(e.target.value) })}
                  className="w-full accent-emerald-500"
                />
              </div>
              <div>
                <div className="mb-1">
                  <FieldLabel
                    compact
                    label={`Median Win (${config.detrendWindow} d)`}
                    title="Sliding Median Detrending Window (Days)"
                    tip="Width of the moving-median filter (in days) used to flatten slow starspot cycles or drift out of the light curve without erasing short planetary transits."
                    hint="Use shorter windows for rapidly rotating active stars."
                  />
                </div>
                <input
                  type="range"
                  min={10}
                  max={90}
                  step={5}
                  value={config.detrendWindow}
                  onChange={(e) => setConfig({ ...config, detrendWindow: Number(e.target.value) })}
                  className="w-full accent-emerald-500"
                />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <div className="mb-1">
                  <FieldLabel
                    compact
                    label="BLS Min P (d)"
                    title="Minimum Transit Orbital Period (Days)"
                    tip="Shortest repeating orbital period (in days) that the BLS transit detector will test. Ultra-short-period hot planets orbit in ~0.3–1 day."
                  />
                </div>
                <input
                  type="number"
                  step="0.1"
                  min={0.25}
                  max={450}
                  value={config.blsMinPeriodDays}
                  onChange={(e) => setConfig({ ...config, blsMinPeriodDays: Number(e.target.value) })}
                  className="w-full border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                />
              </div>
              <div>
                <div className="mb-1">
                  <FieldLabel
                    compact
                    label="BLS Max P (d)"
                    title="Maximum Transit Orbital Period (Days)"
                    tip="Longest repeating transit period tested by BLS (up to 600 days, automatically capped at 75% of each star's Gaia observing baseline). Note: Gaia's NSS astrometric & RV orbit channels are NOT limited by this setting and already detect 100–2,000+ day orbits."
                    hint="Default 20 d is optimal for hot/warm transits; set 500 d to test long-period transits."
                  />
                </div>
                <input
                  type="number"
                  step="1"
                  min={2}
                  max={600}
                  value={config.blsMaxPeriodDays}
                  onChange={(e) => setConfig({ ...config, blsMaxPeriodDays: Number(e.target.value) })}
                  className="w-full border border-[#1C2633] bg-[#05070A] px-2 py-1.5 font-mono text-xs tabular-nums text-slate-100"
                />
              </div>
            </div>
            <SettingTip
              block
              title="Automatic STOLAS AI Triage"
              tip="Automatically generates a full Gemini astrophysical prognosis dossier whenever a scanned star reaches a combined anomaly score of 78 or higher. Requires a configured Gemini API key."
            >
              <label className="flex cursor-pointer items-center gap-2 pt-1 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={config.autoGeminiTopScore}
                  onChange={(e) => setConfig({ ...config, autoGeminiTopScore: e.target.checked })}
                  className="accent-amber-500"
                />
                <span>Auto-run Gemini review on high-score anomalies (≥78)</span>
              </label>
            </SettingTip>
            <SettingTip
              block
              title="Zero-Bloat Discovery Filtering"
              tip="Keeps only anomalous stars (planets, binaries, multiples, compact objects, dust/spectral outliers) in SQLite while discarding quiet normal stars in memory so massive scans don't fill your hard drive."
            >
              <label className="flex cursor-pointer items-start gap-2 pt-1 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={config.storeOnlyInteresting !== false}
                  onChange={(e) => setConfig({ ...config, storeOnlyInteresting: e.target.checked })}
                  className="mt-0.5 accent-emerald-500"
                />
                <span>
                  Only store interesting discoveries{' '}
                  <span className="text-slate-500">(discard quiet stars in RAM to prevent drive bloat)</span>
                </span>
              </label>
            </SettingTip>
          </div>

          {errorMsg && (
            <div className="border border-rose-500/40 bg-rose-950/30 p-2.5 text-xs text-rose-300">
              {errorMsg}
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="flex w-full items-center justify-center gap-2 bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-emerald-500 disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            <span>{submitting ? 'Initializing Batch...' : 'Launch New Batch Scan'}</span>
          </button>
        </form>
      </aside>

      {/* Main Telemetry & Checkpointing Viewport */}
      <div className="space-y-6">
        {/* 4-Column Flat Telemetry KPI Strip */}
        <section className="grid grid-cols-2 gap-4 xl:grid-cols-4">
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">Cached Gaia Stars</p>
            <div className="mt-1.5 flex items-baseline">
              <span className="font-mono text-2xl font-semibold tabular-nums text-slate-100">
                {stats?.totalCachedStars ?? 0}
              </span>
              <span className="ml-1.5 font-mono text-xs text-slate-500">SQLite</span>
            </div>
          </div>
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">Novel Anomalies</p>
            <div className="mt-1.5 flex items-baseline">
              <span className="font-mono text-2xl font-semibold tabular-nums text-amber-400">
                {stats?.novelAnomalies ?? 0}
              </span>
              <span className="ml-1.5 font-mono text-xs text-slate-500">uncataloged</span>
            </div>
          </div>
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">NASA Confirmed Hits</p>
            <div className="mt-1.5 flex items-baseline">
              <span className="font-mono text-2xl font-semibold tabular-nums text-emerald-400">
                {stats?.knownPlanetsMatched ?? 0}
              </span>
              <span className="ml-1.5 font-mono text-xs text-slate-500">verified</span>
            </div>
          </div>
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">Multiple Systems (3+★)</p>
            <div className="mt-1.5 flex items-baseline">
              <span className="font-mono text-2xl font-semibold tabular-nums text-amber-400">
                {stats?.multipleSystemsFound ?? 0}
              </span>
              <span className="ml-1.5 font-mono text-xs text-slate-500">
                max {stats?.maxMultiplicityOrder ?? 1}★ · BH/NS {stats?.compactBinaryCandidates ?? 0}
              </span>
            </div>
          </div>
        </section>

        {/* Active Job Checkpointing Console */}
        <section className="border border-[#1C2633] bg-[#0B1016] p-5">
          {!activeJob ? (
            <div className="space-y-4 py-6 text-center">
              <h3 className="font-display text-lg font-semibold text-slate-100">
                Ready for Live ESA Gaia Archive Streaming
              </h3>
              <p className="mx-auto max-w-xl text-sm text-slate-400">
                Configure a cohort on the left to start a checkpointed batch scan, or run the Ground-Truth
                Benchmark first to confirm our pipeline detects real NASA-confirmed exoplanets and Gaia BH1.
              </p>
              <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
                <button
                  onClick={onNavigateBenchmark}
                  className="inline-flex items-center gap-2 border border-emerald-500/60 bg-emerald-500/10 px-4 py-2 text-sm font-medium text-emerald-300 transition-colors hover:bg-emerald-500/20"
                >
                  <span>Open Ground-Truth Benchmark</span>
                  <ArrowRight className="h-4 w-4" />
                </button>
                <button
                  onClick={onNavigateDiscoveries}
                  className="inline-flex items-center gap-2 border border-[#1C2633] bg-[#111822] px-4 py-2 text-sm font-medium text-slate-200 transition-colors hover:border-slate-600"
                >
                  <span>Browse Curated Discoveries</span>
                </button>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#1C2633] pb-4">
                <div>
                  <h3 className="font-display text-lg font-semibold text-slate-100">
                    {activeJob.config.name}
                  </h3>
                  <div className="mt-1 flex flex-wrap items-center gap-2 font-mono text-xs text-slate-400">
                    <span
                      className={
                        activeJob.status === 'running'
                          ? 'text-emerald-400'
                          : activeJob.status === 'error'
                            ? 'text-rose-400'
                            : activeJob.status === 'completed'
                              ? 'text-emerald-300'
                              : 'text-amber-400'
                      }
                    >
                      {activeJob.status === 'running'
                        ? '● Scanning'
                        : activeJob.status === 'paused'
                          ? '■ Paused at Checkpoint'
                          : activeJob.status === 'completed'
                            ? '● Completed'
                            : activeJob.status === 'error'
                              ? '✖ Error'
                              : '● Idle'}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span>{activeJob.config.release.toUpperCase()}</span>
                    <span aria-hidden="true">·</span>
                    <span>Cohort: {activeJob.config.cohort.replace(/_/g, ' ')}</span>
                    <span aria-hidden="true">·</span>
                    <span>Cursor: {activeJob.lastSourceId}</span>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    onClick={() => handleTogglePauseResume(activeJob)}
                    className={`inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                      activeJob.status === 'running'
                        ? 'bg-amber-500 text-slate-950 hover:bg-amber-400'
                        : 'bg-emerald-600 text-slate-950 hover:bg-emerald-500'
                    }`}
                  >
                    {activeJob.status === 'running' ? (
                      <>
                        <Pause className="h-3.5 w-3.5" />
                        <span>Pause & Checkpoint</span>
                      </>
                    ) : (
                      <>
                        <Play className="h-3.5 w-3.5" />
                        <span>
                          {activeJob.processedCount > 0 ? 'Resume Checkpoint' : 'Start Scan'}
                        </span>
                      </>
                    )}
                  </button>
                  <button
                    onClick={() => handleResetCursor(activeJob)}
                    className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-3 py-2 text-xs font-medium text-slate-300 transition-colors hover:border-slate-600 whitespace-nowrap shrink-0"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    <span>Reset Cursor</span>
                  </button>
                  <SettingTip
                    title="Delete Scan Job & Checkpoints"
                    tip="Stops (if running) and deletes this scan job and its SQLite checkpoint history. All discovered candidates remain safely preserved in Discoveries."
                  >
                    <button
                      type="button"
                      onClick={() => void handleDeleteJob(activeJob)}
                      disabled={deletingJobId === activeJob.id}
                      className={`inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap shrink-0 disabled:opacity-50 ${
                        confirmDeleteJobId === activeJob.id
                          ? 'border-rose-500 bg-rose-600 font-semibold text-white'
                          : 'border-[#1C2633] bg-[#111822] text-slate-300 hover:border-rose-500/60 hover:text-rose-300'
                      }`}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      <span>
                        {deletingJobId === activeJob.id
                          ? 'Deleting...'
                          : confirmDeleteJobId === activeJob.id
                            ? 'Confirm Delete?'
                            : 'Delete'}
                      </span>
                    </button>
                  </SettingTip>
                </div>
              </div>

              {/* Progress Bar & Batch Metrics */}
              <div>
                <div className="mb-1.5 flex items-center justify-between font-mono text-xs tabular-nums text-slate-400">
                  <span>
                    Processed {activeJob.processedCount} / {activeJob.config.maxStars} stars (Batch #
                    {activeJob.batchIndex})
                  </span>
                  <span className="text-slate-200">{progressPct}%</span>
                </div>
                <div className="h-2 w-full bg-[#111822]">
                  <div
                    className="h-full bg-emerald-500 transition-all duration-200"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
                <div className="mt-2.5 flex flex-wrap items-center gap-4 font-mono text-xs tabular-nums text-slate-400">
                  <span>
                    Anomalies Flagged:{' '}
                    <strong className="text-amber-400">{activeJob.anomaliesFound}</strong>
                  </span>
                  <span>
                    NASA Matches:{' '}
                    <strong className="text-emerald-400">{activeJob.knownMatches}</strong>
                  </span>
                  <span>
                    Skipped/Failed:{' '}
                    <strong className="text-slate-200">{activeJob.failedCount}</strong>
                  </span>
                </div>
              </div>

              {activeJob.lastError && (
                <div className="border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-300">
                  Last archive error: {activeJob.lastError}
                </div>
              )}

              {/* Live Batch Stream Feed */}
              <div>
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-300">Live Acquisition & DSP Stream</span>
                  <button
                    onClick={onNavigateDiscoveries}
                    className="text-xs font-medium text-emerald-400 hover:text-emerald-300"
                  >
                    View Curated Discoveries →
                  </button>
                </div>
                <div className="h-44 overflow-y-auto border border-[#1C2633] bg-[#05070A] p-3 font-mono text-xs">
                  {liveEvents.length === 0 ? (
                    <p className="text-slate-500">
                      Waiting for live ESA Gaia batch events... Click Start or Resume Checkpoint above.
                    </p>
                  ) : (
                    <div className="space-y-1.5">
                      {liveEvents.map((ev, idx) => (
                        <div key={idx} className="flex items-start gap-2.5 leading-relaxed">
                          <span className="shrink-0 tabular-nums text-slate-600">
                            {ev.timestamp.slice(11, 19)}
                          </span>
                          <span
                            className={
                              ev.type === 'error'
                                ? 'text-rose-400'
                                : ev.type === 'checkpoint_saved'
                                  ? 'text-amber-400'
                                  : ev.type === 'completed'
                                    ? 'text-emerald-300'
                                    : 'text-slate-300'
                            }
                          >
                            {ev.message}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Bottom Split: Saved Checkpointed Jobs + Recent SQLite Checkpoints */}
        <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <div className="mb-3 flex items-center justify-between gap-2 border-b border-[#1C2633] pb-2">
              <div className="flex items-center gap-2">
                <h3 className="font-display text-sm font-semibold text-slate-100">
                  Checkpointed Scan Jobs
                </h3>
                <span className="font-mono text-xs text-slate-500">{jobs.length} saved</span>
              </div>
              {inactiveJobCount > 0 && (
                <SettingTip
                  title="Clear Inactive Checkpointed Jobs"
                  tip="Deletes all completed, paused, idle, or errored scan jobs and their checkpoint rows while preserving all discovered targets in Discoveries."
                >
                  <button
                    type="button"
                    onClick={() => void handleClearInactiveJobs()}
                    disabled={clearingInactive}
                    className={`inline-flex items-center gap-1 border px-2 py-0.5 font-mono text-[10px] transition-colors disabled:opacity-50 ${
                      confirmClearInactive
                        ? 'border-rose-500 bg-rose-600 font-semibold text-white'
                        : 'border-[#1C2633] bg-[#111822] text-slate-400 hover:border-rose-500/60 hover:text-rose-300'
                    }`}
                  >
                    <Trash2 className="h-3 w-3" />
                    <span>
                      {clearingInactive
                        ? 'Clearing...'
                        : confirmClearInactive
                          ? `Confirm Clear (${inactiveJobCount})?`
                          : `Clear Inactive (${inactiveJobCount})`}
                    </span>
                  </button>
                </SettingTip>
              )}
            </div>
            {jobs.length === 0 ? (
              <p className="py-4 text-xs text-slate-500">No batch scan jobs recorded yet.</p>
            ) : (
              <div className="max-h-56 divide-y divide-[#161E29] overflow-y-auto">
                {jobs.map((job) => {
                  const isConfirming = confirmDeleteJobId === job.id;
                  const isDeleting = deletingJobId === job.id;
                  return (
                    <div
                      key={job.id}
                      className={`flex w-full items-center justify-between gap-2 px-2.5 py-2 transition-colors ${
                        activeJob?.id === job.id ? 'bg-[#111822]' : 'hover:bg-[#0F151E]'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => onSelectJob(job.id)}
                        className="min-w-0 flex-1 text-left"
                      >
                        <p className="truncate text-xs font-medium text-slate-100">{job.config.name}</p>
                        <p className="mt-0.5 font-mono text-[11px] tabular-nums text-slate-400">
                          {job.processedCount}/{job.config.maxStars} stars · {job.anomaliesFound} anomalies ·{' '}
                          {job.status}
                        </p>
                      </button>
                      <div className="flex shrink-0 items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onSelectJob(job.id)}
                          className="font-mono text-[11px] text-emerald-400 hover:text-emerald-300"
                        >
                          {activeJob?.id === job.id ? 'Active' : 'Select'}
                        </button>
                        <SettingTip
                          title="Delete Checkpointed Job"
                          tip="Removes this scan job and its checkpoint history from SQLite. Any discovered targets remain in Curated Discoveries."
                        >
                          <button
                            type="button"
                            onClick={() => void handleDeleteJob(job)}
                            disabled={isDeleting}
                            aria-label={`Delete scan job ${job.config.name}`}
                            className={`inline-flex items-center gap-1 border px-1.5 py-1 font-mono text-[10px] transition-colors disabled:opacity-50 ${
                              isConfirming
                                ? 'border-rose-500 bg-rose-600 font-semibold text-white'
                                : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-rose-500/60 hover:text-rose-300'
                            }`}
                          >
                            <Trash2 className="h-3 w-3" />
                            {isConfirming && <span>{isDeleting ? '...' : 'Confirm?'}</span>}
                          </button>
                        </SettingTip>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <div className="mb-3 flex items-center justify-between border-b border-[#1C2633] pb-2">
              <h3 className="font-display text-sm font-semibold text-slate-100">
                SQLite Checkpoint Ledger
              </h3>
              <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
                <Database className="h-3.5 w-3.5 text-emerald-500" />
                <span>WAL Local DB</span>
              </span>
            </div>
            {checkpoints.length === 0 ? (
              <p className="py-4 text-xs text-slate-500">
                Batch checkpoints appear here automatically after each ESA Gaia batch finishes.
              </p>
            ) : (
              <div className="max-h-56 overflow-y-auto">
                <table className="w-full text-left font-mono text-[11px] tabular-nums">
                  <thead className="border-b border-[#1C2633] text-slate-500">
                    <tr>
                      <th className="py-1.5 pr-2">Batch</th>
                      <th className="py-1.5 pr-2">Last source_id</th>
                      <th className="py-1.5 pr-2 text-right">Stars</th>
                      <th className="py-1.5 text-right">Flags</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#161E29] text-slate-300">
                    {checkpoints.map((cp) => (
                      <tr key={cp.id}>
                        <td className="py-1.5 pr-2 text-emerald-400">#{cp.batchIndex}</td>
                        <td className="py-1.5 pr-2">{cp.lastSourceId}</td>
                        <td className="py-1.5 pr-2 text-right">{cp.starsInBatch}</td>
                        <td className="py-1.5 text-right text-amber-400">{cp.anomaliesInBatch}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="mt-3 truncate border-t border-[#1C2633] pt-2 font-mono text-[10px] text-slate-500">
              Portable DB: {stats?.databasePath ?? 'data/gaia-sentinel.db'} (Windows launcher: start-windows.bat)
            </p>
          </div>
        </section>

        {/* Zero-Clutter Local Storage Footprint & Hygiene */}
        <section className="border border-[#1C2633] bg-[#0B1016] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3 border-b border-[#1C2633] pb-2.5">
            <div className="flex items-center gap-2">
              <HardDrive className="h-4 w-4 text-emerald-400" />
              <h3 className="font-display text-sm font-semibold text-slate-100">
                Local Storage Hygiene &amp; Footprint
              </h3>
            </div>
            <SettingTip
              title="Prune & VACUUM SQLite"
              tip="Deletes quiet non-anomalous stars and unreferenced raw light curves, then runs SQLite VACUUM to reclaim disk space while preserving all discoveries, STOLAS chats, and trained ML models."
            >
              <button
                type="button"
                onClick={handlePruneStorage}
                disabled={pruning}
                className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#111822] px-3 py-1.5 font-mono text-xs text-slate-200 transition-colors hover:border-emerald-500/60 hover:text-emerald-300 disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>{pruning ? 'Compacting SQLite (VACUUM)...' : 'Prune Quiet Stars & Compact DB'}</span>
              </button>
            </SettingTip>
          </div>

          <div className="grid grid-cols-2 gap-3 font-mono text-xs tabular-nums sm:grid-cols-4">
            <div className="border border-[#161E29] bg-[#070B10] p-2.5">
              <div className="text-[10px] text-slate-500">Total DB + WAL Size</div>
              <div className="mt-1 text-sm font-semibold text-emerald-400">
                {stats?.storage ? formatBytes(stats.storage.totalSizeBytes) : '—'}
              </div>
            </div>
            <div className="border border-[#161E29] bg-[#070B10] p-2.5">
              <div className="text-[10px] text-slate-500">Stored Raw Stars</div>
              <div className="mt-1 text-sm font-semibold text-slate-100">
                {stats?.storage ? stats.storage.cachedStarsCount.toLocaleString() : stats?.totalCachedStars ?? 0}
                {stats?.storage && stats.storage.unreferencedCachedStars > 0 ? (
                  <span className="ml-1.5 text-[10px] text-amber-400">
                    ({stats.storage.unreferencedCachedStars} prunable)
                  </span>
                ) : null}
              </div>
            </div>
            <div className="border border-[#161E29] bg-[#070B10] p-2.5">
              <div className="text-[10px] text-slate-500">Quiet Candidates</div>
              <div className="mt-1 text-sm font-semibold text-slate-200">
                {stats?.storage ? stats.storage.quietCandidateCount.toLocaleString() : '0'}
              </div>
            </div>
            <div className="border border-[#161E29] bg-[#070B10] p-2.5">
              <div className="text-[10px] text-slate-500">Compact ML Vectors</div>
              <div className="mt-1 text-sm font-semibold text-slate-200">
                {stats?.storage ? stats.storage.mlSampleCount.toLocaleString() : '0'}
              </div>
            </div>
          </div>

          {pruneNotice && (
            <div className="mt-3 border border-emerald-500/40 bg-emerald-950/30 p-2.5 font-mono text-[11px] text-emerald-300">
              {pruneNotice}
            </div>
          )}
        </section>
      </div>
    </div>
  );
};

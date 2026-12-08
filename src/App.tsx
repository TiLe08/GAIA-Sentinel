import { useCallback, useEffect, useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import { BenchmarkView } from './components/BenchmarkView.tsx';
import { DiscoveriesView } from './components/DiscoveriesView.tsx';
import { GuideView } from './components/GuideView.tsx';
import { InspectorView } from './components/InspectorView.tsx';
import { MlTrainerView } from './components/MlTrainerView.tsx';
import { ScannerView } from './components/ScannerView.tsx';
import { api, type DashboardStats, type JobCheckpointRow } from './lib/api.ts';
import type { ScanJobRecord, ScanStreamEvent } from './shared/types.ts';

type WorkspaceTab = 'scanner' | 'discoveries' | 'inspector' | 'calibration' | 'guide';

const NAV_ITEMS: Array<{ id: WorkspaceTab; label: string }> = [
  { id: 'scanner', label: 'Scanner' },
  { id: 'discoveries', label: 'Discoveries' },
  { id: 'inspector', label: 'Inspector' },
  { id: 'calibration', label: 'Calibration' },
  { id: 'guide', label: 'Setup & Guide' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('scanner');
  const [calibrationSubTab, setCalibrationSubTab] = useState<'benchmark' | 'ml'>('benchmark');
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [jobs, setJobs] = useState<ScanJobRecord[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<ScanJobRecord | null>(null);
  const [checkpoints, setCheckpoints] = useState<JobCheckpointRow[]>([]);
  const [liveEvents, setLiveEvents] = useState<ScanStreamEvent[]>([]);
  const [selectedCandidateId, setSelectedCandidateId] = useState<number | null>(null);
  const [exportingReport, setExportingReport] = useState<'download' | 'copy' | null>(null);
  const [reportNotice, setReportNotice] = useState<string | null>(null);
  const [includeLiveProbe, setIncludeLiveProbe] = useState(true);

  const refreshGlobalState = useCallback(async () => {
    try {
      const [statsRes, jobsRes] = await Promise.all([api.getStats(), api.listScans()]);
      setStats(statsRes);
      setJobs(jobsRes.jobs);
      setActiveJobId((prev) => prev ?? jobsRes.jobs[0]?.id ?? null);
    } catch {
      // Transient backend reload
    }
  }, []);

  const refreshActiveJob = useCallback(async (jobId: string) => {
    try {
      const { job, checkpoints: cps } = await api.getScan(jobId);
      setActiveJob(job);
      setCheckpoints(cps);
    } catch {
      // Ignore if missing
    }
  }, []);

  useEffect(() => {
    void refreshGlobalState();
  }, [refreshGlobalState]);

  useEffect(() => {
    if (!activeJobId) {
      setActiveJob(null);
      setCheckpoints([]);
      return;
    }
    void refreshActiveJob(activeJobId);
  }, [activeJobId, refreshActiveJob]);

  // Live SSE subscription for active scan telemetry & checkpoints
  useEffect(() => {
    const stream = new EventSource('/api/scans/all/stream');
    stream.onmessage = (evt) => {
      try {
        const parsed = JSON.parse(evt.data) as ScanStreamEvent;
        setLiveEvents((prev) => [parsed, ...prev].slice(0, 120));
        if (parsed.jobId === activeJobId) {
          void refreshActiveJob(parsed.jobId);
        }
        if (
          parsed.type === 'checkpoint_saved' ||
          parsed.type === 'completed' ||
          parsed.type === 'star_processed'
        ) {
          void refreshGlobalState();
        }
      } catch {
        // Ignore malformed ping
      }
    };
    return () => stream.close();
  }, [activeJobId, refreshActiveJob, refreshGlobalState]);

  const handlePrimaryHeaderAction = async () => {
    if (activeJob) {
      if (activeJob.status === 'running') {
        await api.pauseScan(activeJob.id);
      } else {
        await api.startScan(activeJob.id);
      }
      await refreshActiveJob(activeJob.id);
      await refreshGlobalState();
      setActiveTab('scanner');
      return;
    }

    // No job exists yet: spin up a default live Gaia DR4 All-in-One Multi-Target Sweep
    const { job } = await api.createScan({
      name: 'Gaia DR4 All-in-One Multi-Target Sweep',
      release: 'gaiadr4',
      cohort: 'multi_sweep',
      batchSize: 6,
      maxStars: 24,
      channels: {
        photometry: true,
        rvAndOrbits: true,
        spectra: true,
        compactBinaries: true,
        multipleSystems: true,
      },
    });
    const { job: started } = await api.startScan(job.id);
    setActiveJobId(started.id);
    setActiveJob(started);
    setActiveTab('scanner');
    await refreshGlobalState();
  };

  const handleInspectCandidate = (id: number) => {
    setSelectedCandidateId(id);
    setActiveTab('inspector');
  };

  const handleExportCalibrationReport = async (mode: 'download' | 'copy') => {
    setExportingReport(mode);
    setReportNotice(null);
    try {
      const report = await api.getCalibrationReport(includeLiveProbe);
      const json = JSON.stringify(report, null, 2);
      if (mode === 'copy') {
        await navigator.clipboard.writeText(json);
        setReportNotice('Calibration JSON copied to clipboard');
      } else {
        const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 16);
        const blob = new Blob([json], { type: 'application/json;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `gaia-sentinel-calibration-report-${stamp}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        setReportNotice(`Downloaded calibration report (${(json.length / 1024).toFixed(1)} KB)`);
      }
      setTimeout(() => setReportNotice(null), 5000);
    } catch (err) {
      setReportNotice(err instanceof Error ? `Export failed: ${err.message}` : 'Calibration export failed');
    } finally {
      setExportingReport(null);
    }
  };

  return (
    <div className="min-h-screen bg-[#05070A] text-[#F1F5F9]">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 border-b border-[#1C2633] bg-[#05070A]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-8 px-6 py-3.5">
          {/* Zone 1: Single-line Brand Wordmark */}
          <button
            onClick={() => setActiveTab('scanner')}
            className="font-display text-lg font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0"
          >
            Gaia Sentinel
          </button>

          {/* Zone 2: 5 Concise Single-Line Navigation Links */}
          <nav className="flex items-center gap-6 overflow-x-auto text-sm font-medium">
            {NAV_ITEMS.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`border-b-2 py-1 transition-colors whitespace-nowrap shrink-0 ${
                    isActive
                      ? 'border-emerald-500 text-slate-100'
                      : 'border-transparent text-slate-400 hover:text-slate-100'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Single Primary Action */}
          <div className="shrink-0">
            <button
              onClick={handlePrimaryHeaderAction}
              className={`px-4 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                activeJob?.status === 'running'
                  ? 'bg-amber-500 text-slate-950 hover:bg-amber-400'
                  : 'bg-emerald-600 text-slate-950 hover:bg-emerald-500'
              }`}
            >
              {activeJob?.status === 'running' ? 'Pause Scan' : 'Start Scan'}
            </button>
          </div>
        </div>
      </header>

      {/* Main 1440px Observatory Workspace */}
      <main className="mx-auto max-w-[1440px] px-6 py-6">
        {activeTab === 'scanner' && (
          <ScannerView
            stats={stats}
            jobs={jobs}
            activeJob={activeJob}
            checkpoints={checkpoints}
            liveEvents={liveEvents}
            onSelectJob={(id) => setActiveJobId(id)}
            onJobCreatedAndStarted={(job) => {
              setActiveJobId(job.id);
              setActiveJob(job);
              void refreshGlobalState();
            }}
            onRefresh={() => {
              void refreshGlobalState();
              if (activeJobId) void refreshActiveJob(activeJobId);
            }}
            onNavigateDiscoveries={() => setActiveTab('discoveries')}
            onNavigateBenchmark={() => {
              setCalibrationSubTab('benchmark');
              setActiveTab('calibration');
            }}
          />
        )}

        {activeTab === 'discoveries' && (
          <DiscoveriesView
            onInspectCandidate={handleInspectCandidate}
            onStatsChanged={() => void refreshGlobalState()}
          />
        )}

        {activeTab === 'inspector' && (
          <InspectorView
            candidateId={selectedCandidateId}
            onSelectCandidateId={(id) => setSelectedCandidateId(id)}
            onNavigateDiscoveries={() => setActiveTab('discoveries')}
            onNavigateGuide={() => setActiveTab('guide')}
            onStatsChanged={() => void refreshGlobalState()}
          />
        )}

        {activeTab === 'calibration' && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1C2633] pb-3">
              <div className="inline-flex border border-[#1C2633] bg-[#0B1016] p-1">
                <button
                  onClick={() => setCalibrationSubTab('benchmark')}
                  className={`px-3.5 py-1.5 text-xs font-medium transition-colors ${
                    calibrationSubTab === 'benchmark'
                      ? 'bg-emerald-600 text-slate-950 font-semibold'
                      : 'text-slate-400 hover:text-slate-100'
                  }`}
                >
                  Ground-Truth Benchmark
                </button>
                <button
                  onClick={() => setCalibrationSubTab('ml')}
                  className={`px-3.5 py-1.5 text-xs font-medium transition-colors ${
                    calibrationSubTab === 'ml'
                      ? 'bg-emerald-600 text-slate-950 font-semibold'
                      : 'text-slate-400 hover:text-slate-100'
                  }`}
                >
                  Neural ML Trainer
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <label className="inline-flex cursor-pointer items-center gap-1.5 font-mono text-[11px] text-slate-400">
                  <input
                    type="checkbox"
                    checked={includeLiveProbe}
                    onChange={(e) => setIncludeLiveProbe(e.target.checked)}
                    className="h-3.5 w-3.5 accent-emerald-500"
                  />
                  <span>Include live archive probe</span>
                </label>

                <button
                  onClick={() => void handleExportCalibrationReport('copy')}
                  disabled={exportingReport !== null}
                  className="inline-flex items-center gap-1.5 border border-[#1C2633] bg-[#0B1016] px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-slate-500 hover:text-white disabled:opacity-50"
                >
                  {reportNotice?.includes('copied') ? (
                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                  ) : (
                    <Copy className="h-3.5 w-3.5 text-slate-400" />
                  )}
                  <span>{exportingReport === 'copy' ? 'Probing...' : 'Copy JSON'}</span>
                </button>

                <button
                  onClick={() => void handleExportCalibrationReport('download')}
                  disabled={exportingReport !== null}
                  className="inline-flex items-center gap-1.5 border border-emerald-500/50 bg-emerald-500/10 px-3.5 py-1.5 text-xs font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/20 disabled:opacity-50"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>
                    {exportingReport === 'download' ? 'Building Report...' : 'Export Calibration Report'}
                  </span>
                </button>
              </div>
            </div>

            {reportNotice && (
              <div className="border border-emerald-500/30 bg-emerald-950/20 px-4 py-2 font-mono text-xs text-emerald-300">
                {reportNotice}
              </div>
            )}

            {calibrationSubTab === 'benchmark' ? (
              <BenchmarkView
                onInspectCandidate={handleInspectCandidate}
                onBenchmarkCompleted={() => void refreshGlobalState()}
              />
            ) : (
              <MlTrainerView onModelsUpdated={() => void refreshGlobalState()} />
            )}
          </div>
        )}

        {activeTab === 'guide' && (
          <GuideView
            geminiConfigured={Boolean(stats?.geminiConfigured)}
            databasePath={stats?.databasePath}
            onNavigateScanner={() => setActiveTab('scanner')}
            onNavigateDiscoveries={() => setActiveTab('discoveries')}
            onNavigateCalibration={() => {
              setCalibrationSubTab('benchmark');
              setActiveTab('calibration');
            }}
          />
        )}
      </main>
    </div>
  );
}

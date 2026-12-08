import React, { useEffect, useState } from 'react';
import { CheckCircle2, XCircle, Play, Eye } from 'lucide-react';
import { api, classToneText, fmt, formatClassLabel } from '../lib/api.ts';
import type { BenchmarkRunRecord } from '../shared/types.ts';

interface BenchmarkViewProps {
  onInspectCandidate: (id: number) => void;
  onBenchmarkCompleted: () => void;
}

export const BenchmarkView: React.FC<BenchmarkViewProps> = ({
  onInspectCandidate,
  onBenchmarkCompleted,
}) => {
  const [runs, setRuns] = useState<BenchmarkRunRecord[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api.listBenchmarks().then(({ runs: list }) => setRuns(list));
  }, []);

  const handleRunBenchmark = async () => {
    setRunning(true);
    setError(null);
    try {
      const { run } = await api.runBenchmark();
      setRuns((prev) => [run, ...prev]);
      onBenchmarkCompleted();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Benchmark run failed');
    } finally {
      setRunning(false);
    }
  };

  const latest = runs[0] ?? null;

  return (
    <div className="space-y-6">
      {/* Calibration Protocol Header */}
      <section className="border border-[#1C2633] bg-[#0B1016] p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl">
            <h2 className="font-display text-xl font-bold text-slate-100">
              Ground-Truth Benchmark & Pipeline Calibration
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-300">
              Verify that Gaia Sentinel works end-to-end before launching long sky scans. This live suite pulls real
              ESA Gaia DR3 photometry, spectra, and non-single-star orbits for confirmed hot Jupiters (
              <span className="font-mono text-emerald-300">WASP-19 b</span>,{' '}
              <span className="font-mono text-emerald-300">WASP-18 b</span>,{' '}
              <span className="font-mono text-emerald-300">HD 189733 b</span>), the astrometric/RV planet{' '}
              <span className="font-mono text-emerald-300">HD 81040 b</span>, the dormant stellar-mass black hole
              binary <span className="font-mono text-amber-300">Gaia BH1</span>, plus live Gaia eclipsing-binary
              decoys, then compares recovered parameters against NASA Exoplanet Archive ground truth.
            </p>
          </div>

          <button
            onClick={handleRunBenchmark}
            disabled={running}
            className="inline-flex items-center gap-2 bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-emerald-500 disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <Play className="h-4 w-4" />
            <span>{running ? 'Querying ESA & NASA Archives...' : 'Run Live Benchmark Verification'}</span>
          </button>
        </div>

        {error && (
          <div className="mt-4 border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-300">{error}</div>
        )}
      </section>

      {!latest ? (
        <section className="border border-[#1C2633] bg-[#0B1016] p-10 text-center">
          <p className="text-sm text-slate-300">No calibration run recorded yet.</p>
          <p className="mt-1 text-xs text-slate-500">
            Click <strong>Run Live Benchmark Verification</strong> above to test live ESA Gaia DR3 + NASA
            Exoplanet Archive detection recovery (takes ~15–25 seconds).
          </p>
        </section>
      ) : (
        <>
          {/* Recovery Rate KPI Strip */}
          <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="border border-[#1C2633] bg-[#0B1016] p-4">
              <p className="text-xs text-slate-400">Benchmark Recovery & Rejection Rate</p>
              <div className="mt-1.5 flex items-baseline">
                <span className="font-mono text-3xl font-bold tabular-nums text-emerald-400">
                  {latest.recoveryRatePercent.toFixed(1)}%
                </span>
                <span className="ml-2 font-mono text-xs text-slate-400">
                  ({latest.passedCount} / {latest.totalTargets} passed)
                </span>
              </div>
            </div>
            <div className="border border-[#1C2633] bg-[#0B1016] p-4">
              <p className="text-xs text-slate-400">NASA Archive Cross-Matches</p>
              <div className="mt-1.5 flex items-baseline">
                <span className="font-mono text-3xl font-bold tabular-nums text-slate-100">
                  {latest.results.filter((r) => r.nasaMatched).length}
                </span>
                <span className="ml-2 font-mono text-xs text-slate-400">confirmed exoplanets</span>
              </div>
            </div>
            <div className="border border-[#1C2633] bg-[#0B1016] p-4">
              <p className="text-xs text-slate-400">Latest Calibration Timestamp</p>
              <div className="mt-2 font-mono text-sm tabular-nums text-slate-200">
                {new Date(latest.createdAt).toLocaleString()}
              </div>
            </div>
          </section>

          {/* Truth Comparison Table */}
          <section className="overflow-x-auto border border-[#1C2633] bg-[#0B1016]">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#1C2633] bg-[#070B10] font-mono text-[11px] text-slate-400">
                <tr>
                  <th className="px-4 py-3">Benchmark Target & Gaia ID</th>
                  <th className="px-3 py-3">Recovered Classification</th>
                  <th className="px-3 py-3 text-right">Published vs. Recovered P</th>
                  <th className="px-3 py-3 text-right">Radius / Companion Mass</th>
                  <th className="px-3 py-3">NASA Match</th>
                  <th className="px-3 py-3">Verdict</th>
                  <th className="px-4 py-3 text-right">Inspect</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#161E29]">
                {latest.results.map((r) => (
                  <tr key={r.sourceId} className="hover:bg-[#101720]">
                    <td className="px-4 py-3">
                      <div className="font-medium text-slate-100">{r.labelName}</div>
                      <div className="mt-0.5 font-mono text-[11px] tabular-nums text-slate-400">
                        Gaia DR3 {r.sourceId}
                      </div>
                      <div className="mt-1 text-[11px] text-slate-400">{r.diagnosticNote}</div>
                    </td>

                    <td className="px-3 py-3">
                      <span className={`font-medium ${classToneText(r.recoveredClass)}`}>
                        {formatClassLabel(r.recoveredClass)}
                      </span>
                      <div className="mt-0.5 font-mono text-[11px] tabular-nums text-slate-500">
                        DSP {r.dspScore.toFixed(1)}
                        {r.mlScore !== null ? ` · ML ${(r.mlScore * 100).toFixed(0)}%` : ''}
                      </div>
                    </td>

                    <td className="px-3 py-3 text-right font-mono tabular-nums">
                      <div className="text-slate-300">Pub: {fmt(r.publishedPeriodDays, 4, ' d')}</div>
                      <div className="text-emerald-400">Rec: {fmt(r.recoveredPeriodDays, 4, ' d')}</div>
                      {r.periodErrorPercent !== null && (
                        <div className="text-[10px] text-slate-500">Δ {r.periodErrorPercent.toFixed(2)}%</div>
                      )}
                    </td>

                    <td className="px-3 py-3 text-right font-mono tabular-nums">
                      {r.publishedCompanionMassSolar !== null || r.recoveredCompanionMassSolar !== null ? (
                        <>
                          <div className="text-slate-400">
                            Pub: {fmt(r.publishedCompanionMassSolar, 2, ' M☉')}
                          </div>
                          <div className="text-amber-400">
                            Rec: {fmt(r.recoveredCompanionMassSolar, 2, ' M☉')}
                          </div>
                        </>
                      ) : (
                        <>
                          <div className="text-slate-400">Pub: {fmt(r.publishedRadiusEarth, 1, ' R⊕')}</div>
                          <div className="text-emerald-400">Rec: {fmt(r.recoveredRadiusEarth, 1, ' R⊕')}</div>
                        </>
                      )}
                    </td>

                    <td className="px-3 py-3 font-mono text-[11px]">
                      {r.nasaMatched ? (
                        <span className="text-emerald-400">{r.nasaPlanetName}</span>
                      ) : (
                        <span className="text-slate-500">—</span>
                      )}
                    </td>

                    <td className="px-3 py-3 font-mono text-xs">
                      {r.passed ? (
                        <span className="inline-flex items-center gap-1 text-emerald-400">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          <span>PASS</span>
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-rose-400">
                          <XCircle className="h-3.5 w-3.5" />
                          <span>MISS</span>
                        </span>
                      )}
                    </td>

                    <td className="px-4 py-3 text-right">
                      {r.candidateId ? (
                        <button
                          onClick={() => onInspectCandidate(r.candidateId!)}
                          className="inline-flex items-center gap-1 border border-emerald-500/50 bg-emerald-500/10 px-2.5 py-1.5 text-[11px] font-medium text-emerald-300 hover:bg-emerald-500/20"
                        >
                          <Eye className="h-3 w-3" />
                          <span>Inspect</span>
                        </button>
                      ) : (
                        <span className="text-slate-600">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  );
};

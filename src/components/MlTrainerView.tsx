import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Brain, Database, RefreshCw } from 'lucide-react';
import { api } from '../lib/api.ts';
import type { MlModelRecord, MlTrainingSampleRecord } from '../shared/types.ts';
import { LossCurvePlot } from './ScientificPlots.tsx';

interface MlTrainerViewProps {
  onModelsUpdated: () => void;
}

export const MlTrainerView: React.FC<MlTrainerViewProps> = ({ onModelsUpdated }) => {
  const [samples, setSamples] = useState<MlTrainingSampleRecord[]>([]);
  const [activeModel, setActiveModel] = useState<MlModelRecord | null>(null);
  const [models, setModels] = useState<MlModelRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [seedingMode, setSeedingMode] = useState<'standard' | 'expanded' | null>(null);
  const [training, setTraining] = useState(false);
  const [rescoring, setRescoring] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [modelName, setModelName] = useState('Gaia-Ensemble-MLP-v2');
  const [epochs, setEpochs] = useState(110);
  const [learningRate, setLearningRate] = useState(0.012);
  const [ensembleSize, setEnsembleSize] = useState(5);
  const [dropoutRate, setDropoutRate] = useState(0.25);

  const loadStatus = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getMlStatus();
      setSamples(res.samples);
      setActiveModel(res.activeModel);
      setModels(res.models);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load ML status');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  const handleSeedDataset = async (mode: 'standard' | 'expanded') => {
    setSeedingMode(mode);
    setError(null);
    setNotice(null);
    try {
      const res = await api.seedMlDataset(mode);
      setSamples(res.samples);
      const b = res.summary.breakdown;
      const lc =
        typeof res.summary.withLightCurveCount === 'number'
          ? ` ${res.summary.withLightCurveCount}/${res.summary.addedCount} have a Gaia light curve.`
          : '';
      const skipped = res.summary.skippedNoLightCurveCount
        ? ` Skipped ${res.summary.skippedNoLightCurveCount} stars whose light curve could not be downloaded (try seeding again later).`
        : '';
      setNotice(
        `Seeded ${res.summary.addedCount} live Gaia DR3 + NASA stars (${b.confirmedPlanets} planets/transits · ${b.compactBinaries} BH binaries · ${b.eclipsingBinaries} EBs · ${b.variableDecoys} variable decoys · ${b.quietControls} quiet controls).${lc}${skipped}`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Dataset seeding failed');
    } finally {
      setSeedingMode(null);
    }
  };

  const handleTrain = async (e: React.FormEvent) => {
    e.preventDefault();
    setTraining(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.trainMlModel({
        name: modelName,
        epochs,
        learningRate,
        ensembleSize,
        dropoutRate,
      });
      setActiveModel(res.model);
      setModels(res.models);
      const aucTxt =
        typeof res.model.metrics.rocAuc === 'number'
          ? ` · OOF ROC-AUC ${(res.model.metrics.rocAuc * 100).toFixed(1)}%`
          : '';
      setNotice(
        `Trained ${res.model.name} (OOF F1 ${(res.model.metrics.f1 * 100).toFixed(1)}%${aucTxt}) and rescored ${res.rescoredCount} candidates.`
      );
      onModelsUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Training failed');
    } finally {
      setTraining(false);
    }
  };

  const handleRescore = async () => {
    setRescoring(true);
    setError(null);
    try {
      const { rescoredCount } = await api.rescoreCandidates();
      setNotice(`Applied active ensemble neural weights to ${rescoredCount} curated candidates.`);
      onModelsUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rescoring failed');
    } finally {
      setRescoring(false);
    }
  };

  const poolStats = useMemo(() => {
    let pos = 0;
    let planets = 0;
    let compact = 0;
    let eb = 0;
    let variableDecoys = 0;
    let quiet = 0;

    for (const s of samples) {
      if (s.label === 'planet_or_exotic') {
        pos++;
        if (s.subCategory.includes('compact') || s.subCategory.includes('bh')) compact++;
        else planets++;
      } else if (s.subCategory.includes('eclipsing')) {
        eb++;
      } else if (s.subCategory.includes('variable_decoy')) {
        variableDecoys++;
      } else {
        quiet++;
      }
    }
    return { pos, neg: samples.length - pos, planets, compact, eb, variableDecoys, quiet };
  }, [samples]);

  const seeding = seedingMode !== null;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[360px_1fr]">
      {/* Left Training Controls */}
      <aside className="space-y-5 border border-[#1C2633] bg-[#0B1016] p-5">
        <div className="border-b border-[#1C2633] pb-3">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Neural Ensemble Lab
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-slate-400">
            Bagged ensemble of compact regularized MLPs (24 → 12 → 6 → 1) with AdamW, dropout, class-balanced
            label smoothing, feature noise jitter, and stratified K-fold out-of-fold validation.
          </p>
        </div>

        {/* Step 1: Seed Labeled Gaia + NASA Data */}
        <div className="space-y-2.5 border-b border-[#1C2633] pb-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">1. Real Gaia + NASA Training Pool</span>
            <span className="font-mono tabular-nums text-slate-400">
              {poolStats.pos}+ / {poolStats.neg}−
            </span>
          </div>
          <p className="text-[11px] leading-relaxed text-slate-400">
            Harvests live ESA Gaia DR3 light curves &amp; NSS orbits for NASA confirmed planets, Gaia BH1/BH2,
            eclipsing binaries, pulsating/rotational variable decoys (RR Lyrae, Cepheids, spotted stars), and
            quiet control stars.
          </p>
          <div className="font-mono text-[11px] tabular-nums text-slate-400">
            {poolStats.planets} planets · {poolStats.compact} BH · {poolStats.eb} EB ·{' '}
            {poolStats.variableDecoys} variable decoys · {poolStats.quiet} quiet
          </div>
          <button
            onClick={() => handleSeedDataset('expanded')}
            disabled={seeding}
            className="flex w-full items-center justify-center gap-2 border border-emerald-500/60 bg-emerald-500/10 px-3 py-2 text-xs font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/20 disabled:opacity-50"
          >
            <Database className="h-3.5 w-3.5" />
            <span>
              {seedingMode === 'expanded'
                ? 'Harvesting ~55 ESA Gaia + NASA Stars...'
                : 'Seed Expanded Dataset (~55 Gaia Stars)'}
            </span>
          </button>
          <button
            onClick={() => handleSeedDataset('standard')}
            disabled={seeding}
            className="flex w-full items-center justify-center gap-2 border border-[#1C2633] bg-[#070B10] px-3 py-1.5 text-[11px] font-medium text-slate-300 transition-colors hover:border-slate-500 disabled:opacity-50"
          >
            <span>
              {seedingMode === 'standard' ? 'Harvesting Quick Seed...' : 'Quick Seed (~24 Gaia Stars)'}
            </span>
          </button>
        </div>

        {/* Step 2: Train Regularized Ensemble */}
        <form onSubmit={handleTrain} className="space-y-3.5">
          <p className="text-xs font-medium text-slate-200">2. Train Bagged MLP Ensemble</p>
          <div>
            <label className="mb-1 block text-xs text-slate-400">Model Identifier</label>
            <input
              type="text"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
              required
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block font-mono text-[11px] text-slate-400">
                Ensemble ({ensembleSize} MLPs)
              </label>
              <select
                value={ensembleSize}
                onChange={(e) => setEnsembleSize(Number(e.target.value))}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
              >
                <option value={3}>3 Models (3-Fold CV)</option>
                <option value={5}>5 Models (5-Fold CV)</option>
                <option value={7}>7 Models (7-Fold CV)</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block font-mono text-[11px] text-slate-400">
                Dropout ({Math.round(dropoutRate * 100)}%)
              </label>
              <input
                type="number"
                step="0.05"
                min={0.0}
                max={0.45}
                value={dropoutRate}
                onChange={(e) => setDropoutRate(Number(e.target.value))}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block font-mono text-[11px] text-slate-400">Max Epochs</label>
              <input
                type="number"
                min={20}
                max={300}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block font-mono text-[11px] text-slate-400">AdamW LR</label>
              <input
                type="number"
                step="0.002"
                min={0.002}
                max={0.1}
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={training || samples.length < 6}
            className="flex w-full items-center justify-center gap-2 bg-emerald-600 px-4 py-2.5 text-xs font-semibold text-slate-950 transition-colors hover:bg-emerald-500 disabled:opacity-50"
          >
            <Brain className="h-4 w-4" />
            <span>{training ? 'Running Stratified K-Fold Training...' : 'Train Bagged Ensemble'}</span>
          </button>

          <button
            type="button"
            onClick={handleRescore}
            disabled={rescoring || !activeModel}
            className="flex w-full items-center justify-center gap-2 border border-[#1C2633] bg-[#111822] px-3 py-2 text-xs font-medium text-slate-200 hover:border-slate-500 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${rescoring ? 'animate-spin' : ''}`} />
            <span>Re-Score All Candidates</span>
          </button>
        </form>

        {notice && (
          <div className="border border-emerald-500/40 bg-emerald-950/30 p-2.5 text-xs text-emerald-300">
            {notice}
          </div>
        )}
        {error && (
          <div className="border border-rose-500/40 bg-rose-950/30 p-2.5 text-xs text-rose-300">{error}</div>
        )}
      </aside>

      {/* Right Metrics & Dataset Stage */}
      <div className="space-y-6">
        {/* Out-of-Fold Validation KPI Strip */}
        <section className="grid grid-cols-2 gap-4 xl:grid-cols-5">
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">OOF ROC-AUC</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-emerald-400">
              {activeModel && typeof activeModel.metrics.rocAuc === 'number'
                ? `${(activeModel.metrics.rocAuc * 100).toFixed(1)}%`
                : '—'}
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">OOF Accuracy</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-slate-100">
              {activeModel ? `${(activeModel.metrics.accuracy * 100).toFixed(1)}%` : '—'}
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">Precision</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-slate-100">
              {activeModel ? `${(activeModel.metrics.precision * 100).toFixed(1)}%` : '—'}
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">Recall (Recovery)</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-amber-400">
              {activeModel ? `${(activeModel.metrics.recall * 100).toFixed(1)}%` : '—'}
            </p>
          </div>
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">OOF F1 Score</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-slate-100">
              {activeModel ? `${(activeModel.metrics.f1 * 100).toFixed(1)}%` : '—'}
            </p>
          </div>
        </section>

        {/* Loss Curve + Feature Importance */}
        <section className="grid grid-cols-1 gap-6 xl:grid-cols-[1.35fr_1fr]">
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#1C2633] pb-2">
              <div>
                <h3 className="font-display text-sm font-semibold text-slate-100">
                  Fold-Averaged Convergence
                </h3>
                {activeModel?.metrics.evaluationMethod && (
                  <p className="font-mono text-[10px] text-slate-500">
                    {activeModel.metrics.evaluationMethod} · {activeModel.sampleCount} stars evaluated strictly out-of-fold
                  </p>
                )}
              </div>
              <span className="font-mono text-[11px] text-slate-400">
                {activeModel ? activeModel.architecture : 'No trained weights'}
              </span>
            </div>
            <LossCurvePlot history={activeModel?.metrics.lossHistory ?? []} />

            {activeModel && (
              <div className="mt-3 grid grid-cols-4 gap-2 border-t border-[#1C2633] pt-3 text-center font-mono text-xs tabular-nums">
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">OOF True Pos</div>
                  <div className="text-emerald-400">{activeModel.metrics.truePositives}</div>
                </div>
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">OOF True Neg</div>
                  <div className="text-emerald-400">{activeModel.metrics.trueNegatives}</div>
                </div>
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">OOF False Pos</div>
                  <div className="text-rose-400">{activeModel.metrics.falsePositives}</div>
                </div>
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">OOF False Neg</div>
                  <div className="text-amber-400">{activeModel.metrics.falseNegatives}</div>
                </div>
              </div>
            )}
          </div>

          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <h3 className="mb-3 border-b border-[#1C2633] pb-2 font-display text-sm font-semibold text-slate-100">
              Ensemble Feature Importance (Top 10)
            </h3>
            {!activeModel ? (
              <p className="py-8 text-center text-xs text-slate-500">
                Train the ensemble to inspect learned feature weights across transit, RV/NSS, binary vetting,
                and spectral dimensions.
              </p>
            ) : (
              <div className="space-y-2.5">
                {activeModel.metrics.featureImportance.map((fi) => (
                  <div key={fi.name} className="space-y-1">
                    <div className="flex justify-between font-mono text-[11px] tabular-nums">
                      <span className="text-slate-300">{fi.name}</span>
                      <span className="text-emerald-400">{(fi.weight * 100).toFixed(0)}%</span>
                    </div>
                    <div className="h-1.5 w-full bg-[#111822]">
                      <div
                        className="h-full bg-emerald-500"
                        style={{ width: `${Math.round(fi.weight * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* Labeled Training Samples Table */}
        <section className="border border-[#1C2633] bg-[#0B1016] p-4">
          <div className="mb-3 flex items-center justify-between border-b border-[#1C2633] pb-2">
            <h3 className="font-display text-sm font-semibold text-slate-100">
              SQLite Labeled Training Pool ({samples.length} Gaia stars)
            </h3>
            <span className="font-mono text-xs text-slate-400">{models.length} saved model snapshots</span>
          </div>
          {loading ? (
            <p className="py-4 font-mono text-xs text-slate-500">Loading training samples...</p>
          ) : samples.length === 0 ? (
            <p className="py-4 text-xs text-slate-500">
              No labeled samples yet. Click &quot;Seed Expanded Dataset (~55 Gaia Stars)&quot; on the left or
              label candidates inside the Inspector.
            </p>
          ) : (
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-left font-mono text-xs tabular-nums">
                <thead className="border-b border-[#1C2633] text-[11px] text-slate-500">
                  <tr>
                    <th className="py-2 pr-3">Gaia source_id</th>
                    <th className="py-2 pr-3">Target Class</th>
                    <th className="py-2 pr-3">Sub-Category</th>
                    <th className="py-2">Provenance</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#161E29] text-slate-300">
                  {samples.map((s) => (
                    <tr key={s.id}>
                      <td className="py-2 pr-3 text-slate-100">{s.sourceId}</td>
                      <td
                        className={`py-2 pr-3 ${
                          s.label === 'planet_or_exotic' ? 'text-emerald-400' : 'text-rose-400'
                        }`}
                      >
                        {s.label === 'planet_or_exotic'
                          ? 'Positive (Planet / Exotic)'
                          : 'Negative (EB / Variable / Quiet)'}
                      </td>
                      <td className="py-2 pr-3">{s.subCategory.replace(/_/g, ' ')}</td>
                      <td className="py-2 text-slate-400">{s.provenance}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};

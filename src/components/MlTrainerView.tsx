import React, { useCallback, useEffect, useState } from 'react';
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
  const [seeding, setSeeding] = useState(false);
  const [training, setTraining] = useState(false);
  const [rescoring, setRescoring] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [modelName, setModelName] = useState('Gaia-MultiModal-MLP-v1');
  const [epochs, setEpochs] = useState(90);
  const [learningRate, setLearningRate] = useState(0.025);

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

  const handleSeedDataset = async () => {
    setSeeding(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.seedMlDataset();
      setSamples(res.samples);
      setNotice(
        `Seeded ${res.summary.addedCount} live ESA Gaia training vectors (${res.summary.positiveCount} confirmed planets & Gaia BH1, ${res.summary.negativeCount} eclipsing binaries & quiet controls).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Dataset seeding failed');
    } finally {
      setSeeding(false);
    }
  };

  const handleTrain = async (e: React.FormEvent) => {
    e.preventDefault();
    setTraining(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.trainMlModel({ name: modelName, epochs, learningRate });
      setActiveModel(res.model);
      setModels(res.models);
      setNotice(
        `Trained ${res.model.name} (F1 ${(res.model.metrics.f1 * 100).toFixed(1)}%) and rescored ${res.rescoredCount} candidates.`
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
      setNotice(`Applied active neural model weights to ${rescoredCount} curated candidates.`);
      onModelsUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rescoring failed');
    } finally {
      setRescoring(false);
    }
  };

  const posCount = samples.filter((s) => s.label === 'planet_or_exotic').length;
  const negCount = samples.length - posCount;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[350px_1fr]">
      {/* Left Training Controls */}
      <aside className="space-y-5 border border-[#1C2633] bg-[#0B1016] p-5">
        <div className="border-b border-[#1C2633] pb-3">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Neural Classifier Lab
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            24-feature multi-modal MLP (8-bin folded transit profile + BLS SNR + binary vetting + RV/NSS mass
            function + spectral residuals).
          </p>
        </div>

        {/* Step 1: Seed Labeled Gaia Data */}
        <div className="space-y-2 border-b border-[#1C2633] pb-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">1. Labeled Gaia Dataset</span>
            <span className="font-mono tabular-nums text-slate-400">
              {posCount}+ / {negCount}−
            </span>
          </div>
          <p className="text-[11px] leading-relaxed text-slate-400">
            Downloads real ESA Gaia DR3 light curves & orbits for confirmed NASA planets (WASP-19 b, TrES-1 b,
            HD 189733 b, HD 81040 b), Gaia BH1, eclipsing binaries, and quiet control stars.
          </p>
          <button
            onClick={handleSeedDataset}
            disabled={seeding}
            className="flex w-full items-center justify-center gap-2 border border-emerald-500/60 bg-emerald-500/10 px-3 py-2 text-xs font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/20 disabled:opacity-50"
          >
            <Database className="h-3.5 w-3.5" />
            <span>{seeding ? 'Fetching ESA Gaia Training Stars...' : 'Seed Labeled Dataset from ESA Gaia'}</span>
          </button>
        </div>

        {/* Step 2: Train Backpropagation MLP */}
        <form onSubmit={handleTrain} className="space-y-3.5">
          <p className="text-xs font-medium text-slate-200">2. Train & Persist Neural Weights</p>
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
              <label className="mb-1 block font-mono text-[11px] text-slate-400">Epochs ({epochs})</label>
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
              <label className="mb-1 block font-mono text-[11px] text-slate-400">Learning Rate</label>
              <input
                type="number"
                step="0.005"
                min={0.005}
                max={0.15}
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
            <span>{training ? 'Running Backpropagation...' : 'Train Neural Classifier'}</span>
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
        {/* Validation KPI Strip */}
        <section className="grid grid-cols-2 gap-4 xl:grid-cols-4">
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <p className="text-xs text-slate-400">Validation Accuracy</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-emerald-400">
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
            <p className="text-xs text-slate-400">F1 Score</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-slate-100">
              {activeModel ? `${(activeModel.metrics.f1 * 100).toFixed(1)}%` : '—'}
            </p>
          </div>
        </section>

        {/* Loss Curve + Feature Importance */}
        <section className="grid grid-cols-1 gap-6 xl:grid-cols-[1.35fr_1fr]">
          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <div className="mb-3 flex items-center justify-between border-b border-[#1C2633] pb-2">
              <h3 className="font-display text-sm font-semibold text-slate-100">
                Training & Validation Convergence
              </h3>
              <span className="font-mono text-[11px] text-slate-400">
                {activeModel ? activeModel.architecture : 'No trained weights'}
              </span>
            </div>
            <LossCurvePlot history={activeModel?.metrics.lossHistory ?? []} />

            {activeModel && (
              <div className="mt-3 grid grid-cols-4 gap-2 border-t border-[#1C2633] pt-3 text-center font-mono text-xs tabular-nums">
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">True Pos</div>
                  <div className="text-emerald-400">{activeModel.metrics.truePositives}</div>
                </div>
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">True Neg</div>
                  <div className="text-emerald-400">{activeModel.metrics.trueNegatives}</div>
                </div>
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">False Pos</div>
                  <div className="text-rose-400">{activeModel.metrics.falsePositives}</div>
                </div>
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">False Neg</div>
                  <div className="text-amber-400">{activeModel.metrics.falseNegatives}</div>
                </div>
              </div>
            )}
          </div>

          <div className="border border-[#1C2633] bg-[#0B1016] p-4">
            <h3 className="mb-3 border-b border-[#1C2633] pb-2 font-display text-sm font-semibold text-slate-100">
              Learned Feature Weights (Top 10)
            </h3>
            {!activeModel ? (
              <p className="py-8 text-center text-xs text-slate-500">
                Train the classifier to inspect learned feature importance across transit, RV, binary, and
                spectral dimensions.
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
              No labeled samples yet. Click &quot;Seed Labeled Dataset from ESA Gaia&quot; on the left or label
              candidates inside the Inspector.
            </p>
          ) : (
            <div className="max-h-60 overflow-y-auto">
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
                        {s.label === 'planet_or_exotic' ? 'Positive (Planet / Exotic)' : 'Negative (EB / Quiet)'}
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

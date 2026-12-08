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
  const [seeding, setSeeding] = useState(false);
  const [training, setTraining] = useState(false);
  const [rescoring, setRescoring] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Step 1: Controllable Gaia DR3 dataset harvesting
  const [harvestTarget, setHarvestTarget] = useState(120);
  const [replaceSeeded, setReplaceSeeded] = useState(false);
  const [seedProgress, setSeedProgress] = useState<{
    active: boolean;
    phase: string;
    detail: string;
    completedShards: number;
    totalShards: number;
    matchedStars: number;
    processedStars: number;
    totalTasks: number;
    elapsedSec: number;
  } | null>(null);

  // Step 2: Controllable training subset & warm-start continuation
  const [modelName, setModelName] = useState('Gaia-Ensemble-MLP-v3');
  const [useAllSamples, setUseAllSamples] = useState(true);
  const [customTrainCount, setCustomTrainCount] = useState(80);
  const [continueTraining, setContinueTraining] = useState(false);
  const [epochs, setEpochs] = useState(120);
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
      if (res.samples.length > 0) {
        setCustomTrainCount((prev) => Math.min(Math.max(12, prev), res.samples.length));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load ML status');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  useEffect(() => {
    if (!seeding) {
      setSeedProgress(null);
      return;
    }
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await api.getMlSeedStatus();
        if (!cancelled && res.progress.active) {
          setSeedProgress(res.progress);
        }
      } catch {
        // ignore transient poll error
      }
    };
    void poll();
    const id = setInterval(() => void poll(), 1000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [seeding]);

  const handleToggleContinue = (checked: boolean) => {
    setContinueTraining(checked);
    if (checked && activeModel) {
      const nextGen = (activeModel.metrics.generation ?? 1) + 1;
      const base = activeModel.name.replace(/-gen\d+$/i, '');
      setModelName(`${base}-gen${nextGen}`);
      setEpochs(70);
    } else if (!checked) {
      setEpochs(120);
    }
  };

  const handleSeedDataset = async () => {
    setSeeding(true);
    setError(null);
    setNotice(null);
    try {
      const mode =
        harvestTarget <= 48
          ? 'standard'
          : harvestTarget === 120
            ? 'expanded'
            : harvestTarget >= 180
              ? 'deep'
              : 'custom';
      const res = await api.seedMlDataset({
        mode,
        targetCount: harvestTarget,
        replaceSeeded,
      });
      setSamples(res.samples);
      if (res.samples.length > 0) {
        setCustomTrainCount((prev) => Math.min(Math.max(12, prev), res.samples.length));
      }
      const b = res.summary.breakdown;
      const lc =
        typeof res.summary.withLightCurveCount === 'number'
          ? ` ${res.summary.withLightCurveCount}/${res.summary.addedCount} include epoch light curves.`
          : '';
      const cleared =
        res.summary.clearedCount && res.summary.clearedCount > 0
          ? ` Replaced ${res.summary.clearedCount} previous auto-seeded stars (manual labels preserved).`
          : '';
      const skipped = res.summary.skippedNoLightCurveCount
        ? ` Skipped ${res.summary.skippedNoLightCurveCount} stars without downloadable telemetry.`
        : '';
      setNotice(
        `Harvested ${res.summary.addedCount} live Gaia DR3 + NASA stars (${b.confirmedPlanets} planets · ${b.compactBinaries} BH · ${b.eclipsingBinaries} EB · ${b.variableDecoys} variables/rotators · ${b.ordinaryBinaries ?? 0} SB1 binaries · ${b.quietControls} quiet controls). Pool now holds ${res.samples.length} stars.${lc}${cleared}${skipped}`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Dataset harvest failed');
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
      const effectiveCap =
        useAllSamples || samples.length <= 6
          ? null
          : Math.min(samples.length, Math.max(6, Math.round(customTrainCount)));
      const res = await api.trainMlModel({
        name: modelName,
        epochs,
        learningRate,
        ensembleSize,
        dropoutRate,
        maxTrainingSamples: effectiveCap,
        continueFromActiveModel: continueTraining && Boolean(activeModel),
      });
      setActiveModel(res.model);
      setModels(res.models);
      if (continueTraining) {
        const nextGen = (res.model.metrics.generation ?? 1) + 1;
        const base = res.model.name.replace(/-gen\d+$/i, '');
        setModelName(`${base}-gen${nextGen}`);
      }
      const aucTxt =
        typeof res.model.metrics.rocAuc === 'number'
          ? ` · OOF ROC-AUC ${(res.model.metrics.rocAuc * 100).toFixed(1)}%`
          : '';
      const modeTxt =
        res.model.metrics.trainingMode === 'continued'
          ? `Fine-tuned (Gen #${res.model.metrics.generation ?? 2})`
          : 'Trained fresh';
      setNotice(
        `${modeTxt} ${res.model.name} on ${res.model.sampleCount} stars (OOF Acc ${(res.model.metrics.accuracy * 100).toFixed(1)}% · F1 ${(res.model.metrics.f1 * 100).toFixed(1)}%${aucTxt}) and rescored ${res.rescoredCount} candidates.`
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
    let ordinaryBinaries = 0;
    let quiet = 0;
    let manual = 0;

    for (const s of samples) {
      if (s.provenance === 'Analyst Manual Label') manual++;
      if (s.label === 'planet_or_exotic') {
        pos++;
        if (s.subCategory.includes('compact') || s.subCategory.includes('bh')) compact++;
        else planets++;
      } else if (s.subCategory.includes('eclipsing')) {
        eb++;
      } else if (s.subCategory.includes('ordinary_sb1') || s.subCategory.includes('ordinary_binary')) {
        ordinaryBinaries++;
      } else if (s.subCategory.includes('variable_decoy') || s.subCategory.includes('rotation')) {
        variableDecoys++;
      } else {
        quiet++;
      }
    }
    return {
      pos,
      neg: samples.length - pos,
      planets,
      compact,
      eb,
      variableDecoys,
      ordinaryBinaries,
      quiet,
      manual,
    };
  }, [samples]);

  const effectiveTrainSamples = useAllSamples
    ? samples.length
    : Math.min(samples.length, Math.max(6, customTrainCount));

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[380px_1fr]">
      {/* Left Training Controls */}
      <aside className="space-y-5 border border-[#1C2633] bg-[#0B1016] p-5">
        <div className="border-b border-[#1C2633] pb-3">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Neural Ensemble Lab
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-slate-400">
            Inner-bagged regularized MLP ensemble (24 → 12 → 6 → 1, scaling to 16 → 8 at 220+ stars)
            with calibrated OOF threshold, stratified subset control, and warm-start fine-tuning.
          </p>
        </div>

        {/* Step 1: Controllable Gaia + NASA Data Pool */}
        <div className="space-y-3 border-b border-[#1C2633] pb-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">1. Real Gaia + NASA Training Pool</span>
            <span className="font-mono tabular-nums text-slate-400">
              {poolStats.pos}+ / {poolStats.neg}− ({samples.length})
            </span>
          </div>
          <p className="text-[11px] leading-relaxed text-slate-400">
            Fetches live Gaia DR3 light curves &amp; NSS orbits across confirmed transits, validated NSS
            planets, BH1/BH2, eclipsing binaries, RR Lyrae &amp; spotted rotators, luminous SB1 binaries,
            and GAPS quiet controls.
          </p>
          <div className="font-mono text-[11px] leading-relaxed tabular-nums text-slate-400">
            {poolStats.planets} planets · {poolStats.compact} BH · {poolStats.eb} EB ·{' '}
            {poolStats.variableDecoys} variables · {poolStats.ordinaryBinaries} SB1 · {poolStats.quiet}{' '}
            quiet{poolStats.manual > 0 ? ` · ${poolStats.manual} manual` : ''}
          </div>

          {/* Preset & Custom Harvest Count */}
          <div className="space-y-2 border border-[#1C2633] bg-[#070B10] p-2.5">
            <div className="flex items-center justify-between font-mono text-[11px] text-slate-300">
              <span>Harvest Batch Target</span>
              <span className="tabular-nums text-emerald-400">{harvestTarget} stars</span>
            </div>
            <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px]">
              {[
                { label: '48 Quick', val: 48 },
                { label: '120 Balanced', val: 120 },
                { label: '180 Deep', val: 180 },
              ].map((preset) => (
                <button
                  key={preset.val}
                  type="button"
                  onClick={() => setHarvestTarget(preset.val)}
                  className={`border px-2 py-1 text-center transition-colors ${
                    harvestTarget === preset.val
                      ? 'border-emerald-500/70 bg-emerald-500/15 text-emerald-300'
                      : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2.5 pt-0.5">
              <input
                type="range"
                min={24}
                max={240}
                step={6}
                value={harvestTarget}
                onChange={(e) => setHarvestTarget(Number(e.target.value))}
                className="h-1.5 flex-1 cursor-pointer accent-emerald-500"
              />
              <input
                type="number"
                min={24}
                max={240}
                step={6}
                value={harvestTarget}
                onChange={(e) =>
                  setHarvestTarget(Math.min(240, Math.max(24, Number(e.target.value) || 24)))
                }
                className="w-16 border border-[#1C2633] bg-[#05070A] px-2 py-1 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>

            <div className="grid grid-cols-2 gap-1.5 pt-1 font-mono text-[11px]">
              <button
                type="button"
                onClick={() => setReplaceSeeded(false)}
                className={`border px-2 py-1 text-center transition-colors ${
                  !replaceSeeded
                    ? 'border-emerald-500/70 bg-emerald-500/15 text-emerald-300'
                    : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                }`}
              >
                Append Unseen
              </button>
              <button
                type="button"
                onClick={() => setReplaceSeeded(true)}
                className={`border px-2 py-1 text-center transition-colors ${
                  replaceSeeded
                    ? 'border-amber-500/70 bg-amber-500/15 text-amber-300'
                    : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                }`}
              >
                Fresh Rebuild
              </button>
            </div>
            <p className="text-[10px] text-slate-500">
              {replaceSeeded
                ? 'Clears old auto-seeded stars before harvesting a balanced pool (manual labels stay intact).'
                : 'Adds new unseen Gaia DR3 stars onto your existing SQLite training pool.'}
            </p>
          </div>

          <button
            type="button"
            onClick={handleSeedDataset}
            disabled={seeding}
            className="flex w-full items-center justify-center gap-2 border border-emerald-500/60 bg-emerald-500/10 px-3 py-2 text-xs font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/20 disabled:opacity-50"
          >
            <Database className="h-3.5 w-3.5" />
            <span>
              {seeding
                ? `Harvesting ${harvestTarget} Live Gaia DR3 Stars...`
                : replaceSeeded
                  ? `Rebuild Pool (${harvestTarget} Gaia DR3 Stars)`
                  : `Harvest +${harvestTarget} Gaia DR3 Stars`}
            </span>
          </button>

          {seeding && seedProgress && (
            <div className="space-y-1.5 border border-[#1C2633] bg-[#070B10] p-2.5 font-mono text-[11px]">
              <div className="flex items-center justify-between text-emerald-400">
                <span>{seedProgress.phase.replace(/_/g, ' ')}</span>
                <span className="tabular-nums text-slate-400">{seedProgress.elapsedSec.toFixed(0)}s</span>
              </div>
              <p className="text-[10px] leading-relaxed text-slate-300">{seedProgress.detail}</p>
              {(seedProgress.totalShards > 0 || seedProgress.totalTasks > 0) && (
                <div className="h-1 w-full bg-[#111822]">
                  <div
                    className="h-full bg-emerald-500 transition-all duration-300"
                    style={{
                      width: `${Math.min(
                        100,
                        seedProgress.phase === 'extracting_features' && seedProgress.totalTasks > 0
                          ? Math.round((seedProgress.processedStars / seedProgress.totalTasks) * 100)
                          : seedProgress.totalShards > 0
                            ? Math.round((seedProgress.completedShards / seedProgress.totalShards) * 100)
                            : 10
                      )}%`,
                    }}
                  />
                </div>
              )}
            </div>
          )}
        </div>

        {/* Step 2: Train or Continue-Train Regularized Ensemble */}
        <form onSubmit={handleTrain} className="space-y-3.5">
          <p className="text-xs font-medium text-slate-200">2. Train or Fine-Tune Neural Net</p>

          {/* Continue Training (Warm-Start) Toggle */}
          <div className="space-y-1.5 border border-[#1C2633] bg-[#070B10] p-2.5">
            <label
              className={`flex items-start gap-2.5 text-xs ${
                activeModel ? 'cursor-pointer text-slate-200' : 'cursor-not-allowed text-slate-500'
              }`}
            >
              <input
                type="checkbox"
                checked={continueTraining && Boolean(activeModel)}
                disabled={!activeModel}
                onChange={(e) => handleToggleContinue(e.target.checked)}
                className="mt-0.5 accent-amber-400"
              />
              <div>
                <div className="font-medium">Continue training active model (Warm-Start)</div>
                <p className="mt-0.5 text-[10px] leading-relaxed text-slate-400">
                  {activeModel
                    ? `Starts from "${activeModel.name}" (Gen #${activeModel.metrics.generation ?? 1}), aligns feature scales analytically, and fine-tunes at 0.40× LR.`
                    : 'Train an initial model first to unlock iterative fine-tuning.'}
                </p>
              </div>
            </label>
          </div>

          {/* Controllable Training Subset Fed Into Neural Net */}
          <div className="space-y-2 border border-[#1C2633] bg-[#070B10] p-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-300">Training Data Fed to Network</span>
              <span className="font-mono text-[11px] tabular-nums text-emerald-400">
                {effectiveTrainSamples} / {samples.length} stars
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
              <button
                type="button"
                onClick={() => setUseAllSamples(true)}
                className={`border px-2 py-1 text-center transition-colors ${
                  useAllSamples
                    ? 'border-emerald-500/70 bg-emerald-500/15 text-emerald-300'
                    : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                }`}
              >
                Use All ({samples.length})
              </button>
              <button
                type="button"
                disabled={samples.length < 12}
                onClick={() => {
                  setUseAllSamples(false);
                  setCustomTrainCount((prev) =>
                    Math.min(samples.length, Math.max(12, prev > samples.length ? samples.length : prev))
                  );
                }}
                className={`border px-2 py-1 text-center transition-colors disabled:opacity-40 ${
                  !useAllSamples
                    ? 'border-emerald-500/70 bg-emerald-500/15 text-emerald-300'
                    : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                }`}
              >
                Custom Subset
              </button>
            </div>
            {!useAllSamples && samples.length >= 12 && (
              <div className="flex items-center gap-2.5 pt-0.5">
                <input
                  type="range"
                  min={12}
                  max={samples.length}
                  step={2}
                  value={Math.min(samples.length, Math.max(12, customTrainCount))}
                  onChange={(e) => setCustomTrainCount(Number(e.target.value))}
                  className="h-1.5 flex-1 cursor-pointer accent-emerald-500"
                />
                <input
                  type="number"
                  min={12}
                  max={samples.length}
                  value={Math.min(samples.length, Math.max(12, customTrainCount))}
                  onChange={(e) =>
                    setCustomTrainCount(
                      Math.min(samples.length, Math.max(12, Number(e.target.value) || 12))
                    )
                  }
                  className="w-16 border border-[#1C2633] bg-[#05070A] px-2 py-1 font-mono text-xs tabular-nums text-slate-100"
                />
              </div>
            )}
            {!useAllSamples && (
              <p className="text-[10px] text-slate-500">
                Stratified across all 6 astronomical classes; manual analyst labels are always included first.
              </p>
            )}
          </div>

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
                max={400}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block font-mono text-[11px] text-slate-400">
                {continueTraining && activeModel ? 'Base LR (×0.40)' : 'AdamW LR'}
              </label>
              <input
                type="number"
                step="0.002"
                min={0.001}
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
            className={`flex w-full items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-slate-950 transition-colors disabled:opacity-50 ${
              continueTraining && activeModel
                ? 'bg-amber-400 hover:bg-amber-300'
                : 'bg-emerald-600 hover:bg-emerald-500'
            }`}
          >
            <Brain className="h-4 w-4" />
            <span>
              {training
                ? continueTraining && activeModel
                  ? 'Fine-Tuning Active Neural Net...'
                  : 'Running Stratified K-Fold Training...'
                : continueTraining && activeModel
                  ? `Continue Training on ${effectiveTrainSamples} Stars`
                  : `Train Fresh Ensemble on ${effectiveTrainSamples} Stars`}
            </span>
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
                    {activeModel.metrics.evaluationMethod} · {activeModel.sampleCount} stars
                    {typeof activeModel.metrics.decisionThreshold === 'number'
                      ? ` · Calibrated Threshold ${activeModel.metrics.decisionThreshold.toFixed(2)}`
                      : ''}
                    {activeModel.metrics.trainingMode === 'continued' && activeModel.metrics.parentModelName
                      ? ` · Fine-tuned Gen #${activeModel.metrics.generation ?? 2} from ${activeModel.metrics.parentModelName}`
                      : ''}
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
              No labeled samples yet. Click &quot;Harvest +{harvestTarget} Gaia DR3 Stars&quot; on the left or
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

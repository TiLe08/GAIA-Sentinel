import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Brain, Cpu, Database, RefreshCw, Square, Zap } from 'lucide-react';
import { api } from '../lib/api.ts';
import {
  detectWebGpuHardware,
  webgpuTrainingController,
  type GpuHardwareInfo,
} from '../lib/webgpuTrainer.ts';
import type {
  GaiaRelease,
  MlModelRecord,
  MlPoolSummary,
  MlSeedProgress,
  MlTrainProgress,
  MlTrainingSampleRecord,
} from '../shared/types.ts';
import { LossCurvePlot } from './ScientificPlots.tsx';
import { FieldLabel, SettingTip } from './InfoTooltip.tsx';

interface MlTrainerViewProps {
  onModelsUpdated: () => void;
}

type ComputeBackend = 'webgpu' | 'server_cpu';

interface MlUiPreferences {
  harvestRelease: GaiaRelease;
  harvestTarget: number;
  replaceSeeded: boolean;
  modelName: string;
  useAllSamples: boolean;
  customTrainCount: number;
  continueTraining: boolean;
  epochs: number;
  trainingRounds: number;
  learningRate: number;
  ensembleSize: number;
  dropoutRate: number;
  computeBackend: ComputeBackend | null;
}

const PREFS_STORAGE_KEY = 'gaia_sentinel_ml_prefs_v2';

const DEFAULT_PREFS: MlUiPreferences = {
  harvestRelease: 'gaiadr4',
  harvestTarget: 500,
  replaceSeeded: false,
  modelName: 'Gaia-DR4-Ensemble-MLP',
  useAllSamples: true,
  customTrainCount: 500,
  continueTraining: false,
  epochs: 200,
  trainingRounds: 3,
  learningRate: 0.012,
  ensembleSize: 5,
  dropoutRate: 0.25,
  computeBackend: null,
};

function loadSavedPrefs(): MlUiPreferences {
  try {
    const raw = window.localStorage.getItem(PREFS_STORAGE_KEY);
    if (!raw) return DEFAULT_PREFS;
    const parsed = JSON.parse(raw) as Partial<MlUiPreferences>;
    return {
      harvestRelease: parsed.harvestRelease === 'gaiadr3' ? 'gaiadr3' : 'gaiadr4',
      harvestTarget:
        typeof parsed.harvestTarget === 'number' && Number.isFinite(parsed.harvestTarget)
          ? Math.min(25000, Math.max(24, Math.round(parsed.harvestTarget)))
          : DEFAULT_PREFS.harvestTarget,
      replaceSeeded: typeof parsed.replaceSeeded === 'boolean' ? parsed.replaceSeeded : DEFAULT_PREFS.replaceSeeded,
      modelName:
        typeof parsed.modelName === 'string' && parsed.modelName.trim().length > 0
          ? parsed.modelName
          : DEFAULT_PREFS.modelName,
      useAllSamples: typeof parsed.useAllSamples === 'boolean' ? parsed.useAllSamples : DEFAULT_PREFS.useAllSamples,
      customTrainCount:
        typeof parsed.customTrainCount === 'number' && Number.isFinite(parsed.customTrainCount)
          ? Math.max(12, Math.round(parsed.customTrainCount))
          : DEFAULT_PREFS.customTrainCount,
      continueTraining:
        typeof parsed.continueTraining === 'boolean' ? parsed.continueTraining : DEFAULT_PREFS.continueTraining,
      epochs:
        typeof parsed.epochs === 'number' && Number.isFinite(parsed.epochs)
          ? Math.min(5000, Math.max(20, Math.round(parsed.epochs)))
          : DEFAULT_PREFS.epochs,
      trainingRounds:
        typeof parsed.trainingRounds === 'number' && Number.isFinite(parsed.trainingRounds)
          ? Math.min(100, Math.max(1, Math.round(parsed.trainingRounds)))
          : DEFAULT_PREFS.trainingRounds,
      learningRate:
        typeof parsed.learningRate === 'number' && Number.isFinite(parsed.learningRate)
          ? Math.min(0.1, Math.max(0.0005, parsed.learningRate))
          : DEFAULT_PREFS.learningRate,
      ensembleSize:
        typeof parsed.ensembleSize === 'number' && [3, 5, 7].includes(parsed.ensembleSize)
          ? parsed.ensembleSize
          : DEFAULT_PREFS.ensembleSize,
      dropoutRate:
        typeof parsed.dropoutRate === 'number' && Number.isFinite(parsed.dropoutRate)
          ? Math.min(0.45, Math.max(0, parsed.dropoutRate))
          : DEFAULT_PREFS.dropoutRate,
      computeBackend:
        parsed.computeBackend === 'webgpu' || parsed.computeBackend === 'server_cpu'
          ? parsed.computeBackend
          : null,
    };
  } catch {
    return DEFAULT_PREFS;
  }
}

const EMPTY_POOL_SUMMARY: MlPoolSummary = {
  total: 0,
  positives: 0,
  negatives: 0,
  manualLabels: 0,
  bySubCategory: {},
};

export const MlTrainerView: React.FC<MlTrainerViewProps> = ({ onModelsUpdated }) => {
  const initialPrefs = useMemo(() => loadSavedPrefs(), []);

  const [poolSummary, setPoolSummary] = useState<MlPoolSummary>(EMPTY_POOL_SUMMARY);
  const [samples, setSamples] = useState<MlTrainingSampleRecord[]>([]);
  const [activeModel, setActiveModel] = useState<MlModelRecord | null>(null);
  const [models, setModels] = useState<MlModelRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [rescoring, setRescoring] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Hardware accelerator detection (WebGPU RTX 3080 / DX12 vs Server CPU)
  const [gpuInfo, setGpuInfo] = useState<GpuHardwareInfo | null>(null);
  const [computeBackend, setComputeBackend] = useState<ComputeBackend>(
    initialPrefs.computeBackend ?? 'server_cpu'
  );
  const userPickedBackendRef = useRef<boolean>(initialPrefs.computeBackend !== null);

  // Step 1: Persistent Gaia DR4 / DR3 dataset harvesting controls
  const [harvestRelease, setHarvestRelease] = useState<GaiaRelease>(initialPrefs.harvestRelease);
  const [harvestTarget, setHarvestTarget] = useState<number>(initialPrefs.harvestTarget);
  const [replaceSeeded, setReplaceSeeded] = useState<boolean>(initialPrefs.replaceSeeded);
  const [seedProgress, setSeedProgress] = useState<MlSeedProgress | null>(null);
  const prevSeedActiveRef = useRef<boolean>(false);

  // Step 2: Persistent neural net training controls
  const [modelName, setModelName] = useState<string>(initialPrefs.modelName);
  const [useAllSamples, setUseAllSamples] = useState<boolean>(initialPrefs.useAllSamples);
  const [customTrainCount, setCustomTrainCount] = useState<number>(initialPrefs.customTrainCount);
  const [continueTraining, setContinueTraining] = useState<boolean>(initialPrefs.continueTraining);
  const [epochs, setEpochs] = useState<number>(initialPrefs.epochs);
  const [trainingRounds, setTrainingRounds] = useState<number>(initialPrefs.trainingRounds);
  const [learningRate, setLearningRate] = useState<number>(initialPrefs.learningRate);
  const [ensembleSize, setEnsembleSize] = useState<number>(initialPrefs.ensembleSize);
  const [dropoutRate, setDropoutRate] = useState<number>(initialPrefs.dropoutRate);

  // Live training progress (from both Server CPU and persistent WebGPU singleton)
  const [serverTrainProgress, setServerTrainProgress] = useState<MlTrainProgress | null>(null);
  const [gpuTrainProgress, setGpuTrainProgress] = useState<MlTrainProgress>(() =>
    webgpuTrainingController.getProgress()
  );
  const prevServerTrainActiveRef = useRef<boolean>(false);
  const prevGpuTrainActiveRef = useRef<boolean>(webgpuTrainingController.getProgress().active);

  // Persist user preferences so switching tabs never resets controls
  useEffect(() => {
    try {
      const toSave: MlUiPreferences = {
        harvestRelease,
        harvestTarget,
        replaceSeeded,
        modelName,
        useAllSamples,
        customTrainCount,
        continueTraining,
        epochs,
        trainingRounds,
        learningRate,
        ensembleSize,
        dropoutRate,
        computeBackend: userPickedBackendRef.current ? computeBackend : null,
      };
      window.localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(toSave));
    } catch {
      // ignore quota errors
    }
  }, [
    harvestRelease,
    harvestTarget,
    replaceSeeded,
    modelName,
    useAllSamples,
    customTrainCount,
    continueTraining,
    epochs,
    trainingRounds,
    learningRate,
    ensembleSize,
    dropoutRate,
    computeBackend,
  ]);

  const loadStatus = useCallback(async () => {
    try {
      const res = await api.getMlStatus();
      setPoolSummary(res.poolSummary);
      setSamples(res.samples);
      setActiveModel(res.activeModel);
      setModels(res.models);
      setSeedProgress(res.seedProgress);
      setServerTrainProgress(res.trainProgress);
      prevSeedActiveRef.current = res.seedProgress.active;
      prevServerTrainActiveRef.current = res.trainProgress.active;
      if (res.poolSummary.total > 0) {
        setCustomTrainCount((prev) => Math.min(Math.max(12, prev), res.poolSummary.total));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load ML status');
    } finally {
      setLoading(false);
    }
  }, []);

  // Hydrate server state + detect local GPU on mount
  useEffect(() => {
    void loadStatus();
    let cancelled = false;
    void detectWebGpuHardware().then((info) => {
      if (cancelled) return;
      setGpuInfo(info);
      if (info.available && !userPickedBackendRef.current) {
        setComputeBackend('webgpu');
      } else if (!info.available) {
        setComputeBackend('server_cpu');
      }
    });
    return () => {
      cancelled = true;
    };
  }, [loadStatus]);

  // Subscribe to persistent module-level WebGPU controller (survives all tab switches)
  useEffect(() => {
    const unsubscribe = webgpuTrainingController.subscribe((snap) => {
      setGpuTrainProgress(snap);
      if (prevGpuTrainActiveRef.current && !snap.active) {
        if (snap.lastError) {
          setError(snap.lastError);
        } else if (snap.lastModel) {
          const m = snap.lastModel;
          const aucTxt =
            typeof m.metrics.rocAuc === 'number'
              ? ` · OOF ROC-AUC ${(m.metrics.rocAuc * 100).toFixed(1)}%`
              : '';
          const roundsTxt =
            m.metrics.trainingRounds && m.metrics.trainingRounds > 1
              ? ` · Best Round #${m.metrics.bestRound ?? 1}/${m.metrics.trainingRounds}`
              : '';
          setNotice(
            `WebGPU trained ${m.name} on ${m.sampleCount.toLocaleString()} stars (OOF Acc ${(m.metrics.accuracy * 100).toFixed(1)}% · F1 ${(m.metrics.f1 * 100).toFixed(1)}%${aucTxt}${roundsTxt}) and rescored ${snap.lastRescoredCount} candidates.`
          );
          if (continueTraining) {
            const nextGen = (m.metrics.generation ?? 1) + 1;
            const base = m.name.replace(/-gen\d+$/i, '');
            setModelName(`${base}-gen${nextGen}`);
          }
          void loadStatus();
          onModelsUpdated();
        }
      }
      prevGpuTrainActiveRef.current = snap.active;
    });
    return unsubscribe;
  }, [continueTraining, loadStatus, onModelsUpdated]);

  // Poll server harvest status whenever a server harvest is running (auto re-attaches on mount!)
  const isSeeding = Boolean(seedProgress?.active);
  useEffect(() => {
    if (!isSeeding) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await api.getMlSeedStatus();
        if (cancelled) return;
        setSeedProgress(res.progress);
        setPoolSummary(res.poolSummary);
        if (!res.progress.active) {
          if (res.progress.lastError) {
            setError(res.progress.lastError);
          } else if (res.progress.lastSummary) {
            const s = res.progress.lastSummary;
            const b = s.breakdown;
            const stoppedNote = s.stoppedEarly ? ' (stopped early — saved all harvested stars)' : '';
            const multiNote = b.multiPlanetHosts ? ` incl. ${b.multiPlanetHosts} multi-planet` : '';
            setNotice(
              `Harvested ${s.addedCount.toLocaleString()} live Gaia ${harvestRelease === 'gaiadr4' ? 'DR4' : 'DR3'} + NASA stars${stoppedNote} (${b.confirmedPlanets} planets${multiNote} · ${b.compactBinaries} BH · ${b.eclipsingBinaries} EB · ${b.variableDecoys} variables · ${b.ordinaryBinaries} SB1 · ${b.quietControls} quiet). Pool now holds ${res.poolSummary.total.toLocaleString()} stars.`
            );
          }
          void loadStatus();
        }
      } catch {
        // ignore transient poll hiccup
      }
    };
    const id = setInterval(() => void poll(), 900);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [isSeeding, loadStatus]);

  // Poll server CPU training status whenever server training is running (auto re-attaches on mount!)
  const isServerTraining = Boolean(serverTrainProgress?.active);
  useEffect(() => {
    if (!isServerTraining) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await api.getMlTrainStatus();
        if (cancelled) return;
        setServerTrainProgress(res.progress);
        if (!res.progress.active) {
          if (res.progress.lastError) {
            setError(res.progress.lastError);
          } else if (res.progress.lastModel) {
            const m = res.progress.lastModel;
            const aucTxt =
              typeof m.metrics.rocAuc === 'number'
                ? ` · OOF ROC-AUC ${(m.metrics.rocAuc * 100).toFixed(1)}%`
                : '';
            const roundsTxt =
              m.metrics.trainingRounds && m.metrics.trainingRounds > 1
                ? ` · Best Round #${m.metrics.bestRound ?? 1}/${m.metrics.trainingRounds}`
                : '';
            const modeTxt =
              m.metrics.trainingMode === 'continued'
                ? `Fine-tuned (Gen #${m.metrics.generation ?? 2})`
                : 'Trained fresh';
            setNotice(
              `${modeTxt} ${m.name} on ${m.sampleCount.toLocaleString()} stars (OOF Acc ${(m.metrics.accuracy * 100).toFixed(1)}% · F1 ${(m.metrics.f1 * 100).toFixed(1)}%${aucTxt}${roundsTxt}) and rescored ${res.progress.lastRescoredCount} candidates.`
            );
            if (continueTraining) {
              const nextGen = (m.metrics.generation ?? 1) + 1;
              const base = m.name.replace(/-gen\d+$/i, '');
              setModelName(`${base}-gen${nextGen}`);
            }
            onModelsUpdated();
          }
          void loadStatus();
        }
      } catch {
        // ignore transient poll hiccup
      }
    };
    const id = setInterval(() => void poll(), 900);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [isServerTraining, continueTraining, loadStatus, onModelsUpdated]);

  const isGpuTraining = gpuTrainProgress.active;
  const isAnyTraining = isGpuTraining || isServerTraining;
  const activeTrainProgress: MlTrainProgress | null = isGpuTraining
    ? gpuTrainProgress
    : isServerTraining
      ? serverTrainProgress
      : null;

  const handleToggleContinue = (checked: boolean) => {
    setContinueTraining(checked);
    if (checked && activeModel) {
      const nextGen = (activeModel.metrics.generation ?? 1) + 1;
      const base = activeModel.name.replace(/-gen\d+$/i, '');
      setModelName(`${base}-gen${nextGen}`);
    }
  };

  const handleSelectBackend = (backend: ComputeBackend) => {
    userPickedBackendRef.current = true;
    setComputeBackend(backend);
  };

  const handleSeedDataset = async () => {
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
        release: harvestRelease,
      });
      setSeedProgress(res.progress);
      prevSeedActiveRef.current = res.progress.active;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start dataset harvest');
    }
  };

  const handleStopHarvest = async () => {
    try {
      const res = await api.stopMlSeedHarvest();
      setSeedProgress(res.progress);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to stop harvest');
    }
  };

  const handleTrain = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isAnyTraining) return;
    setError(null);
    setNotice(null);

    const totalPool = poolSummary.total;
    const effectiveCap =
      useAllSamples || totalPool <= 6
        ? null
        : Math.min(totalPool, Math.max(6, Math.round(customTrainCount)));

    if (computeBackend === 'webgpu' && gpuInfo?.available) {
      webgpuTrainingController.start({
        name: modelName,
        epochs,
        trainingRounds,
        learningRate,
        ensembleSize,
        dropoutRate,
        maxTrainingSamples: effectiveCap,
        continueFromActiveModel: continueTraining && Boolean(activeModel),
      });
      return;
    }

    try {
      const res = await api.trainMlModel({
        name: modelName,
        epochs,
        trainingRounds,
        learningRate,
        ensembleSize,
        dropoutRate,
        maxTrainingSamples: effectiveCap,
        continueFromActiveModel: continueTraining && Boolean(activeModel),
      });
      setServerTrainProgress(res.progress);
      prevServerTrainActiveRef.current = res.progress.active;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Training failed to start');
    }
  };

  const handleStopTraining = async () => {
    if (isGpuTraining) {
      webgpuTrainingController.stop();
      return;
    }
    if (isServerTraining) {
      try {
        const res = await api.stopMlTraining();
        setServerTrainProgress(res.progress);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Unable to stop training');
      }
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

  const breakdown = useMemo(() => {
    let planets = 0;
    let compact = 0;
    let eb = 0;
    let variableDecoys = 0;
    let ordinaryBinaries = 0;
    let quiet = 0;
    for (const [sub, cnt] of Object.entries(poolSummary.bySubCategory)) {
      if (sub.includes('compact') || sub.includes('bh')) compact += cnt;
      else if (sub.includes('planet') || sub.includes('transit') || sub.includes('nss_')) planets += cnt;
      else if (sub.includes('eclipsing')) eb += cnt;
      else if (sub.includes('ordinary_sb1') || sub.includes('ordinary_binary')) ordinaryBinaries += cnt;
      else if (sub.includes('variable') || sub.includes('rotation') || sub.includes('rrlyrae')) variableDecoys += cnt;
      else quiet += cnt;
    }
    return { planets, compact, eb, variableDecoys, ordinaryBinaries, quiet };
  }, [poolSummary.bySubCategory]);

  const effectiveTrainSamples = useAllSamples
    ? poolSummary.total
    : Math.min(poolSummary.total, Math.max(6, customTrainCount));

  // Harvest bar percentage across multi-wave progress
  const harvestPct = useMemo(() => {
    if (!seedProgress || !seedProgress.active) return 0;
    if (seedProgress.targetCount > 0) {
      const waveFrac =
        seedProgress.phase === 'extracting_features' && seedProgress.totalTasks > 0
          ? seedProgress.processedStars / seedProgress.totalTasks
          : seedProgress.totalShards > 0
            ? seedProgress.completedShards / seedProgress.totalShards
            : 0;
      const estWaveCount = Math.min(250, Math.max(24, seedProgress.targetCount - seedProgress.totalAdded));
      const combined = seedProgress.totalAdded + waveFrac * estWaveCount * 0.85;
      return Math.min(99, Math.max(2, Math.round((combined / seedProgress.targetCount) * 100)));
    }
    return 10;
  }, [seedProgress]);

  // Training bar percentage across rounds -> folds -> epochs
  const trainPct = useMemo(() => {
    if (!activeTrainProgress || !activeTrainProgress.active) return 0;
    const totalR = Math.max(1, activeTrainProgress.totalRounds);
    const totalF = Math.max(1, activeTrainProgress.totalFolds);
    const maxE = Math.max(1, activeTrainProgress.maxEpochs);
    const doneRounds = Math.max(0, activeTrainProgress.currentRound - 1);
    const doneFolds = Math.max(0, activeTrainProgress.currentFold - 1);
    const foldFrac = Math.min(1, activeTrainProgress.currentEpoch / maxE);
    const overall = (doneRounds + (doneFolds + foldFrac) / totalF) / totalR;
    return Math.min(99, Math.max(2, Math.round(overall * 100)));
  }, [activeTrainProgress]);

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[400px_1fr]">
      {/* Left Training Controls */}
      <aside className="space-y-5 border border-[#1C2633] bg-[#0B1016] p-5">
        <div className="border-b border-[#1C2633] pb-3">
          <h2 className="font-display text-base font-semibold text-slate-100">
            Neural Ensemble Lab
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-slate-400">
            Adaptive MLP ensemble (scales automatically from 32→12→6 up to 32→64→32→1 at 4,000+ stars)
            with SGDR multi-round training, WebGPU local GPU compute, and zero-bloat feature storage.
          </p>
        </div>

        {/* Step 1: Controllable Gaia + NASA Data Pool */}
        <div className="space-y-3 border-b border-[#1C2633] pb-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">1. Real Gaia + NASA Training Pool</span>
            <span className="font-mono tabular-nums text-slate-400">
              {poolSummary.positives.toLocaleString()}+ / {poolSummary.negatives.toLocaleString()}− (
              {poolSummary.total.toLocaleString()})
            </span>
          </div>
          <div className="font-mono text-[11px] leading-relaxed tabular-nums text-slate-400">
            {breakdown.planets.toLocaleString()} planets · {breakdown.compact.toLocaleString()} BH ·{' '}
            {breakdown.eb.toLocaleString()} EB · {breakdown.variableDecoys.toLocaleString()} variables ·{' '}
            {breakdown.ordinaryBinaries.toLocaleString()} SB1 · {breakdown.quiet.toLocaleString()} quiet
            {poolSummary.manualLabels > 0 ? ` · ${poolSummary.manualLabels} manual` : ''}
          </div>

          {/* Release, Preset & Custom Harvest Count up to 25,000 */}
          <div className="space-y-2 border border-[#1C2633] bg-[#070B10] p-2.5">
            <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
              <SettingTip
                block
                title="Train on Gaia DR4 Feature Distributions"
                tip="Measures confirmed NASA planets, Gaia BH1–BH3, and vetted decoys using Gaia DR4 (5.5-yr) data so your neural model matches live DR4 scans without domain shift."
              >
                <button
                  type="button"
                  disabled={isSeeding}
                  onClick={() => setHarvestRelease('gaiadr4')}
                  className={`w-full border px-2 py-1 text-center transition-colors disabled:opacity-50 ${
                    harvestRelease === 'gaiadr4'
                      ? 'border-emerald-500/70 bg-emerald-500/15 text-emerald-300 font-semibold'
                      : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                  }`}
                >
                  Confirmed → DR4
                </button>
              </SettingTip>
              <SettingTip
                block
                title="Train on Gaia DR3 Feature Distributions"
                tip="Measures ground-truth stars using legacy Gaia DR3 (34-month) telemetry. Choose this only if you primarily run Gaia DR3 scans."
              >
                <button
                  type="button"
                  disabled={isSeeding}
                  onClick={() => setHarvestRelease('gaiadr3')}
                  className={`w-full border px-2 py-1 text-center transition-colors disabled:opacity-50 ${
                    harvestRelease === 'gaiadr3'
                      ? 'border-amber-500/70 bg-amber-500/15 text-amber-300 font-semibold'
                      : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                  }`}
                >
                  Confirmed → DR3
                </button>
              </SettingTip>
            </div>
            <p className="text-[11px] leading-snug text-slate-500">
              {harvestRelease === 'gaiadr4'
                ? 'Ground-truth labels from NASA Exoplanet Archive, Gaia BH1–BH3 & vetted DR3 planets, measured in Gaia DR4 (5.5-yr) features to prevent domain shift.'
                : 'Ground-truth labels from NASA Exoplanet Archive & vetted Gaia DR3 catalogs measured in DR3 (34-mo) features.'}
            </p>
            <div className="flex items-center justify-between font-mono text-[11px] text-slate-300">
              <FieldLabel
                compact
                label="Harvest Target (Multi-Wave)"
                title="Training Pool Sample Count"
                tip="How many real labeled stars (planets, black holes, eclipsing binaries, variables, and quiet controls) to download and convert into 24-feature vectors for neural training."
                hint="More stars = higher accuracy and unlocks deeper network layers."
              />
              <span className="tabular-nums text-emerald-400">{harvestTarget.toLocaleString()} stars</span>
            </div>
            <div className="grid grid-cols-4 gap-1.5 font-mono text-[11px]">
              {[
                { label: '120', val: 120 },
                { label: '500', val: 500 },
                { label: '2,000', val: 2000 },
                { label: '10,000', val: 10000 },
              ].map((preset) => (
                <button
                  key={preset.val}
                  type="button"
                  onClick={() => setHarvestTarget(preset.val)}
                  className={`border px-1.5 py-1 text-center transition-colors ${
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
                max={10000}
                step={24}
                value={Math.min(10000, harvestTarget)}
                onChange={(e) => setHarvestTarget(Number(e.target.value))}
                className="h-1.5 flex-1 cursor-pointer accent-emerald-500"
              />
              <input
                type="number"
                min={24}
                max={25000}
                step={24}
                value={harvestTarget}
                onChange={(e) =>
                  setHarvestTarget(Math.min(25000, Math.max(24, Number(e.target.value) || 24)))
                }
                className="w-20 border border-[#1C2633] bg-[#05070A] px-2 py-1 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>

            <div className="grid grid-cols-2 gap-1.5 pt-1 font-mono text-[11px]">
              <SettingTip
                block
                title="Append New Unseen Stars"
                tip="Keeps all stars already in your training pool and adds newly harvested stars on top, skipping duplicates automatically."
              >
                <button
                  type="button"
                  onClick={() => setReplaceSeeded(false)}
                  className={`w-full border px-2 py-1 text-center transition-colors ${
                    !replaceSeeded
                      ? 'border-emerald-500/70 bg-emerald-500/15 text-emerald-300'
                      : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                  }`}
                >
                  Append Unseen
                </button>
              </SettingTip>
              <SettingTip
                block
                title="Wipe & Rebuild Seeded Pool"
                tip="Clears previously auto-harvested stars and downloads a clean balanced dataset from scratch (your manual labels from the Inspector are preserved)."
              >
                <button
                  type="button"
                  onClick={() => setReplaceSeeded(true)}
                  className={`w-full border px-2 py-1 text-center transition-colors ${
                    replaceSeeded
                      ? 'border-amber-500/70 bg-amber-500/15 text-amber-300'
                      : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                  }`}
                >
                  Fresh Rebuild
                </button>
              </SettingTip>
            </div>
            <p className="text-[10px] leading-relaxed text-slate-500">
              Stores only compact 24-feature ML vectors (~2.5 MB per 10,000 stars) — raw light curves are
              discarded in RAM so your drive stays spotless.
            </p>
          </div>

          {!isSeeding ? (
            <button
              type="button"
              onClick={handleSeedDataset}
              className="flex w-full items-center justify-center gap-2 border border-emerald-500/60 bg-emerald-500/10 px-3 py-2 text-xs font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/20"
            >
              <Database className="h-3.5 w-3.5" />
              <span>
                {replaceSeeded
                  ? `Rebuild Pool (${harvestTarget.toLocaleString()} Gaia ${harvestRelease === 'gaiadr4' ? 'DR4' : 'DR3'} Stars)`
                  : `Harvest +${harvestTarget.toLocaleString()} Gaia ${harvestRelease === 'gaiadr4' ? 'DR4' : 'DR3'} Stars`}
              </span>
            </button>
          ) : (
            <button
              type="button"
              onClick={handleStopHarvest}
              disabled={Boolean(seedProgress?.stopRequested)}
              className="flex w-full items-center justify-center gap-2 border border-amber-500/70 bg-amber-500/15 px-3 py-2 text-xs font-semibold text-amber-300 transition-colors hover:bg-amber-500/25 disabled:opacity-50"
            >
              <Square className="h-3.5 w-3.5" />
              <span>
                {seedProgress?.stopRequested
                  ? 'Stopping After Current Wave...'
                  : 'Stop Harvest (Keep All Saved Stars)'}
              </span>
            </button>
          )}

          {isSeeding && seedProgress && (
            <div className="space-y-1.5 border border-emerald-500/40 bg-[#070B10] p-2.5 font-mono text-[11px]">
              <div className="flex items-center justify-between text-emerald-400">
                <span>
                  Wave #{Math.max(1, seedProgress.wave)} · {seedProgress.phase.replace(/_/g, ' ')}
                </span>
                <span className="tabular-nums text-slate-400">{seedProgress.elapsedSec.toFixed(0)}s</span>
              </div>
              <div className="flex items-center justify-between text-[11px] tabular-nums text-slate-200">
                <span>
                  Saved {seedProgress.totalAdded.toLocaleString()} /{' '}
                  {seedProgress.targetCount.toLocaleString()} stars
                </span>
                <span className="text-emerald-400">{harvestPct}%</span>
              </div>
              <div className="h-1.5 w-full bg-[#111822]">
                <div
                  className="h-full bg-emerald-500 transition-all duration-300"
                  style={{ width: `${harvestPct}%` }}
                />
              </div>
              <div className="flex items-center justify-between text-[10px] tabular-nums text-slate-400">
                <span>
                  +{seedProgress.positiveAdded.toLocaleString()} pos / -{seedProgress.negativeAdded.toLocaleString()} neg
                </span>
                <span>
                  {seedProgress.totalShards > 0
                    ? `CDN ${seedProgress.completedShards}/${seedProgress.totalShards}`
                    : `Matched ${seedProgress.matchedStars}`}
                </span>
              </div>
              <p className="text-[10px] leading-relaxed text-slate-400">{seedProgress.detail}</p>
            </div>
          )}
        </div>

        {/* Step 2: Train or Continue-Train Regularized Ensemble */}
        <form onSubmit={handleTrain} className="space-y-3.5">
          <p className="text-xs font-medium text-slate-200">2. Train or Fine-Tune Neural Net</p>

          {/* Compute Accelerator Selector (RTX 3080 WebGPU vs Server CPU) */}
          <div className="space-y-2 border border-[#1C2633] bg-[#070B10] p-2.5">
            <div className="flex items-center justify-between text-[11px]">
              <FieldLabel
                compact
                label="Compute Accelerator"
                title="Where Neural Net Math Runs"
                tip="Local GPU uses your browser's WebGPU graphics card for much faster multi-round training. Server CPU runs asynchronously on the Node.js backend if WebGPU isn't available."
              />
              <span
                className={`font-mono text-[10px] ${
                  computeBackend === 'webgpu' && gpuInfo?.available ? 'text-emerald-400' : 'text-slate-400'
                }`}
              >
                {computeBackend === 'webgpu' && gpuInfo?.available ? 'WGSL GPU Shaders' : 'Node Async CPU'}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
              <button
                type="button"
                disabled={!gpuInfo?.available || isAnyTraining}
                onClick={() => handleSelectBackend('webgpu')}
                className={`flex items-center justify-center gap-1.5 border px-2 py-1.5 transition-colors disabled:opacity-40 ${
                  computeBackend === 'webgpu' && gpuInfo?.available
                    ? 'border-emerald-500/70 bg-emerald-500/15 text-emerald-300'
                    : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                }`}
              >
                <Zap className="h-3 w-3" />
                <span>Local GPU (WebGPU)</span>
              </button>
              <button
                type="button"
                disabled={isAnyTraining}
                onClick={() => handleSelectBackend('server_cpu')}
                className={`flex items-center justify-center gap-1.5 border px-2 py-1.5 transition-colors disabled:opacity-40 ${
                  computeBackend === 'server_cpu' || !gpuInfo?.available
                    ? 'border-amber-500/70 bg-amber-500/15 text-amber-300'
                    : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                }`}
              >
                <Cpu className="h-3 w-3" />
                <span>Server CPU</span>
              </button>
            </div>
            <p className="truncate font-mono text-[10px] text-slate-400" title={gpuInfo?.label ?? ''}>
              {gpuInfo ? gpuInfo.label : 'Detecting local WebGPU hardware...'}
            </p>
          </div>

          {/* Continue Training (Warm-Start) Toggle */}
          <div className="space-y-1.5 border border-[#1C2633] bg-[#070B10] p-2.5">
            <SettingTip
              block
              title="Iterative Fine-Tuning (Warm-Start)"
              tip="Instead of starting with random weights, loads the current active neural network and refines it on new data at a gentler learning rate—ideal after adding fresh stars or manual labels."
            >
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
                      ? `Starts from "${activeModel.name}" (Gen #${activeModel.metrics.generation ?? 1}), aligns feature scales analytically, and fine-tunes.`
                      : 'Train an initial model first to unlock iterative fine-tuning.'}
                  </p>
                </div>
              </label>
            </SettingTip>
          </div>

          {/* Controllable Training Subset Fed Into Neural Net */}
          <div className="space-y-2 border border-[#1C2633] bg-[#070B10] p-2.5">
            <div className="flex items-center justify-between text-xs">
              <FieldLabel
                compact
                label="Training Data Fed to Network"
                title="Dataset Size Used in This Run"
                tip="Choose whether to train on every star in your pool or cap training to a smaller stratified subset for faster experimentation."
              />
              <span className="font-mono text-[11px] tabular-nums text-emerald-400">
                {effectiveTrainSamples.toLocaleString()} / {poolSummary.total.toLocaleString()} stars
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
                Use All ({poolSummary.total.toLocaleString()})
              </button>
              <button
                type="button"
                disabled={poolSummary.total < 12}
                onClick={() => {
                  setUseAllSamples(false);
                  setCustomTrainCount((prev) =>
                    Math.min(
                      poolSummary.total,
                      Math.max(12, prev > poolSummary.total ? poolSummary.total : prev)
                    )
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
            {!useAllSamples && poolSummary.total >= 12 && (
              <div className="flex items-center gap-2.5 pt-0.5">
                <input
                  type="range"
                  min={12}
                  max={poolSummary.total}
                  step={poolSummary.total > 1000 ? 50 : 2}
                  value={Math.min(poolSummary.total, Math.max(12, customTrainCount))}
                  onChange={(e) => setCustomTrainCount(Number(e.target.value))}
                  className="h-1.5 flex-1 cursor-pointer accent-emerald-500"
                />
                <input
                  type="number"
                  min={12}
                  max={poolSummary.total}
                  value={Math.min(poolSummary.total, Math.max(12, customTrainCount))}
                  onChange={(e) =>
                    setCustomTrainCount(
                      Math.min(poolSummary.total, Math.max(12, Number(e.target.value) || 12))
                    )
                  }
                  className="w-20 border border-[#1C2633] bg-[#05070A] px-2 py-1 font-mono text-xs tabular-nums text-slate-100"
                />
              </div>
            )}
          </div>

          <div>
            <div className="mb-1">
              <FieldLabel
                label="Model Identifier"
                title="Saved Neural Checkpoint Name"
                tip="Name stored in SQLite for this trained ensemble so you can compare generations and accuracy history."
              />
            </div>
            <input
              type="text"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
              required
            />
          </div>

          {/* Multi-Round SGDR Selector */}
          <div className="space-y-1.5 border border-[#1C2633] bg-[#070B10] p-2.5">
            <div className="flex items-center justify-between font-mono text-[11px] text-slate-300">
              <FieldLabel
                compact
                label="Training Rounds (SGDR Best-Keep)"
                title="Cosine Warm-Restart Rounds"
                tip="Runs multiple complete training cycles with fresh cosine learning-rate restarts and automatically keeps whichever round achieved the highest out-of-fold validation score."
                hint="More rounds help escape local minima; 3–10 is great for everyday training."
              />
              <span className="tabular-nums text-emerald-400">{trainingRounds} rounds</span>
            </div>
            <div className="grid grid-cols-5 gap-1.5 font-mono text-[11px]">
              {[1, 3, 10, 25, 50].map((r) => (
                <button
                  key={r}
                  type="button"
                  onClick={() => setTrainingRounds(r)}
                  className={`border px-1.5 py-1 text-center transition-colors ${
                    trainingRounds === r
                      ? 'border-emerald-500/70 bg-emerald-500/15 text-emerald-300'
                      : 'border-[#1C2633] bg-[#05070A] text-slate-400 hover:border-slate-500'
                  }`}
                >
                  {r}×
                </button>
              ))}
            </div>
            <div className="flex items-center gap-2 pt-0.5">
              <span className="font-mono text-[10px] text-slate-500">Custom (1–100):</span>
              <input
                type="number"
                min={1}
                max={100}
                value={trainingRounds}
                onChange={(e) =>
                  setTrainingRounds(Math.min(100, Math.max(1, Number(e.target.value) || 1)))
                }
                className="w-20 border border-[#1C2633] bg-[#05070A] px-2 py-1 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="mb-1">
                <FieldLabel
                  compact
                  label={`Ensemble (${ensembleSize} MLPs)`}
                  title="K-Fold Cross-Validation Ensemble Size"
                  tip="Number of independent neural networks trained on different splits of your stars and averaged together. Larger ensembles give steadier predictions and honest out-of-fold accuracy."
                />
              </div>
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
              <div className="mb-1">
                <FieldLabel
                  compact
                  label={`Dropout (${Math.round(dropoutRate * 100)}%)`}
                  title="Neuron Dropout Regularization"
                  tip="Randomly disables this fraction of neurons on each training step to stop the model from memorizing noise (overfitting). 0.15–0.25 (15–25%) works best on real Gaia data."
                />
              </div>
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
              <div className="mb-1">
                <FieldLabel
                  compact
                  label="Epochs / Round"
                  title="Training Passes Per Round"
                  tip="How many full passes through the star dataset each model performs per round. Early stopping automatically saves the best validation checkpoint so extra epochs won't ruin accuracy."
                />
              </div>
              <input
                type="number"
                min={20}
                max={5000}
                value={epochs}
                onChange={(e) => setEpochs(Math.min(5000, Math.max(20, Number(e.target.value) || 20)))}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
            <div>
              <div className="mb-1">
                <FieldLabel
                  compact
                  label={continueTraining && activeModel ? 'Base LR (×0.40)' : 'AdamW LR'}
                  title="Optimizer Learning Rate"
                  tip="Step size used when updating neural weights. Too high causes unstable loss; too low learns slowly. During Warm-Start fine-tuning it automatically scales by ×0.40 to protect learned features."
                  hint="Recommended: 0.008–0.015."
                />
              </div>
              <input
                type="number"
                step="0.002"
                min={0.0005}
                max={0.1}
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full border border-[#1C2633] bg-[#05070A] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-100"
              />
            </div>
          </div>

          {!isAnyTraining ? (
            <button
              type="submit"
              disabled={poolSummary.total < 6}
              className={`flex w-full items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-slate-950 transition-colors disabled:opacity-50 ${
                continueTraining && activeModel
                  ? 'bg-amber-400 hover:bg-amber-300'
                  : 'bg-emerald-600 hover:bg-emerald-500'
              }`}
            >
              {computeBackend === 'webgpu' && gpuInfo?.available ? (
                <Zap className="h-4 w-4" />
              ) : (
                <Brain className="h-4 w-4" />
              )}
              <span>
                {continueTraining && activeModel
                  ? `Fine-Tune (${trainingRounds}×) on ${effectiveTrainSamples.toLocaleString()} Stars`
                  : `Train ${computeBackend === 'webgpu' && gpuInfo?.available ? 'on GPU' : 'on CPU'} (${trainingRounds}×) · ${effectiveTrainSamples.toLocaleString()} Stars`}
              </span>
            </button>
          ) : (
            <button
              type="button"
              onClick={handleStopTraining}
              disabled={Boolean(activeTrainProgress?.stopRequested)}
              className="flex w-full items-center justify-center gap-2 border border-amber-500/70 bg-amber-500/15 px-4 py-2.5 text-xs font-semibold text-amber-300 transition-colors hover:bg-amber-500/25 disabled:opacity-50"
            >
              <Square className="h-3.5 w-3.5" />
              <span>
                {activeTrainProgress?.stopRequested
                  ? 'Finalizing Best Checkpoint...'
                  : 'Stop & Save Best Model'}
              </span>
            </button>
          )}

          {isAnyTraining && activeTrainProgress && (
            <div className="space-y-1.5 border border-emerald-500/40 bg-[#070B10] p-2.5 font-mono text-[11px]">
              <div className="flex items-center justify-between text-emerald-400">
                <span>
                  {isGpuTraining ? 'WebGPU RTX/GPU' : 'Server CPU'} · Round{' '}
                  {activeTrainProgress.currentRound}/{activeTrainProgress.totalRounds}
                </span>
                <span className="tabular-nums text-slate-400">
                  {activeTrainProgress.elapsedSec.toFixed(1)}s
                </span>
              </div>
              <div className="flex items-center justify-between text-[11px] tabular-nums text-slate-200">
                <span>
                  Fold {activeTrainProgress.currentFold}/{activeTrainProgress.totalFolds} · Epoch{' '}
                  {activeTrainProgress.currentEpoch}/{activeTrainProgress.maxEpochs}
                </span>
                <span className="text-emerald-400">{trainPct}%</span>
              </div>
              <div className="h-1.5 w-full bg-[#111822]">
                <div
                  className="h-full bg-emerald-500 transition-all duration-200"
                  style={{ width: `${trainPct}%` }}
                />
              </div>
              {activeTrainProgress.bestAccuracy !== null && (
                <div className="flex items-center justify-between text-[10px] tabular-nums text-amber-300">
                  <span>
                    Peak OOF Acc: {(activeTrainProgress.bestAccuracy * 100).toFixed(2)}%
                  </span>
                  <span>
                    AUC:{' '}
                    {activeTrainProgress.bestRocAuc !== null
                      ? `${(activeTrainProgress.bestRocAuc * 100).toFixed(2)}%`
                      : '—'}
                  </span>
                </div>
              )}
              <p className="text-[10px] leading-relaxed text-slate-400">{activeTrainProgress.detail}</p>
            </div>
          )}

          <button
            type="button"
            onClick={handleRescore}
            disabled={rescoring || !activeModel || isAnyTraining}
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
                    {activeModel.metrics.evaluationMethod} ·{' '}
                    {activeModel.sampleCount.toLocaleString()} stars
                    {typeof activeModel.metrics.decisionThreshold === 'number'
                      ? ` · Threshold ${activeModel.metrics.decisionThreshold.toFixed(2)}`
                      : ''}
                    {activeModel.metrics.trainingRounds && activeModel.metrics.trainingRounds > 1
                      ? ` · Best Round #${activeModel.metrics.bestRound ?? 1}/${activeModel.metrics.trainingRounds}`
                      : ''}
                    {activeModel.metrics.trainingMode === 'continued' && activeModel.metrics.parentModelName
                      ? ` · Gen #${activeModel.metrics.generation ?? 2} from ${activeModel.metrics.parentModelName}`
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
                  <div className="text-emerald-400">{activeModel.metrics.truePositives.toLocaleString()}</div>
                </div>
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">OOF True Neg</div>
                  <div className="text-emerald-400">{activeModel.metrics.trueNegatives.toLocaleString()}</div>
                </div>
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">OOF False Pos</div>
                  <div className="text-rose-400">{activeModel.metrics.falsePositives.toLocaleString()}</div>
                </div>
                <div className="bg-[#070B10] p-2">
                  <div className="text-[10px] text-slate-500">OOF False Neg</div>
                  <div className="text-amber-400">{activeModel.metrics.falseNegatives.toLocaleString()}</div>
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

        {/* Labeled Training Samples Preview Table */}
        <section className="border border-[#1C2633] bg-[#0B1016] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#1C2633] pb-2">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-100">
                SQLite Labeled Training Pool ({poolSummary.total.toLocaleString()} Gaia stars)
              </h3>
              {poolSummary.total > samples.length && (
                <p className="font-mono text-[10px] text-slate-500">
                  Showing latest {samples.length} of {poolSummary.total.toLocaleString()} stored feature vectors
                </p>
              )}
            </div>
            <span className="font-mono text-xs text-slate-400">{models.length} saved model snapshots</span>
          </div>
          {loading ? (
            <p className="py-4 font-mono text-xs text-slate-500">Loading training samples...</p>
          ) : samples.length === 0 ? (
            <p className="py-4 text-xs text-slate-500">
              No labeled samples yet. Click &quot;Harvest +{harvestTarget.toLocaleString()} Gaia DR3 Stars&quot;
              on the left or label candidates inside the Inspector.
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

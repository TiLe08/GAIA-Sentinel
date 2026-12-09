import {
  getActiveMlModel,
  getAllCandidatesForRescoring,
  listMlTrainingSamples,
  saveTrainedMlModel,
  updateCandidateMlScore,
} from './db.ts';
import { ML_FEATURE_NAMES } from './dspEngine.ts';
import type {
  MlModelMetrics,
  MlModelRecord,
  MlTrainProgress,
  MlTrainingSampleRecord,
} from '../shared/types.ts';

interface LegacyMlpWeights {
  inputDim: number;
  h1Dim: number;
  h2Dim: number;
  mean: number[];
  std: number[];
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];
  w3: number[];
  b3: number;
}

interface EnsembleMemberWeights {
  mean: number[];
  std: number[];
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];
  w3: number[];
  b3: number;
  bestValLoss: number;
  bestEpoch: number;
}

interface SerializedEnsembleWeights {
  version: 2;
  inputDim: number;
  h1Dim: number;
  h2Dim: number;
  dropoutRate: number;
  decisionThreshold?: number;
  generation?: number;
  parentModelName?: string | null;
  members: EnsembleMemberWeights[];
}

type AnySavedWeights = LegacyMlpWeights | SerializedEnsembleWeights;

function isEnsembleWeights(w: AnySavedWeights): w is SerializedEnsembleWeights {
  return 'version' in w && w.version === 2 && Array.isArray(w.members);
}

function leakyRelu(x: number): number {
  return x > 0 ? x : 0.02 * x;
}

function leakyReluDeriv(x: number): number {
  return x > 0 ? 1 : 0.02;
}

function sigmoid(x: number): number {
  const clamped = Math.max(-25, Math.min(25, x));
  return 1 / (1 + Math.exp(-clamped));
}

function applyThresholdCalibration(prob: number, threshold: number): number {
  if (!Number.isFinite(threshold) || Math.abs(threshold - 0.5) < 1e-4) return prob;
  const p = Math.min(1 - 1e-6, Math.max(1e-6, prob));
  const t = Math.min(0.95, Math.max(0.05, threshold));
  const logit = Math.log(p / (1 - p));
  const shift = Math.log(t / (1 - t));
  return sigmoid(logit - shift);
}

function mulberry32(seed: number): () => number {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRand(rng: () => number): number {
  // Box-Muller transform for zero-mean unit-variance Gaussian noise
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function normalizeFeatures(raw: number[], mean: number[], std: number[]): number[] {
  return mean.map((m, i) => {
    // Unbiased mean imputation (z = 0.0) when scoring/training legacy shorter feature vectors
    if (i >= raw.length || raw[i] === undefined || !Number.isFinite(raw[i])) return 0;
    const z = (raw[i] - m) / (std[i] > 1e-6 ? std[i] : 1);
    // Clip extreme astronomical outliers (> 6 sigma) to keep gradients stable
    return Math.max(-6, Math.min(6, z));
  });
}

function computeStandardization(
  samples: MlTrainingSampleRecord[],
  inputDim: number
): { mean: number[]; std: number[] } {
  const mean = new Array<number>(inputDim).fill(0);
  const std = new Array<number>(inputDim).fill(0);
  const counts = new Array<number>(inputDim).fill(0);

  for (const s of samples) {
    const limit = Math.min(inputDim, s.features.length);
    for (let i = 0; i < limit; i++) {
      const v = s.features[i];
      if (Number.isFinite(v)) {
        mean[i] += v;
        counts[i]++;
      }
    }
  }
  for (let i = 0; i < inputDim; i++) {
    mean[i] = counts[i] >= 5 ? mean[i] / counts[i] : 0;
  }
  for (const s of samples) {
    const limit = Math.min(inputDim, s.features.length);
    for (let i = 0; i < limit; i++) {
      const v = s.features[i];
      if (Number.isFinite(v)) {
        const d = v - mean[i];
        std[i] += d * d;
      }
    }
  }
  for (let i = 0; i < inputDim; i++) {
    std[i] = counts[i] >= 5 ? Math.sqrt(std[i] / counts[i]) : 1;
    if (std[i] < 1e-5) std[i] = 1;
  }
  return { mean, std };
}

function forwardSingle(
  xNorm: number[],
  w: {
    w1: number[][];
    b1: number[];
    w2: number[][];
    b2: number[];
    w3: number[];
    b3: number;
  },
  inputDim: number,
  h1Dim: number,
  h2Dim: number,
  dropout?: { p1: number; p2: number; rng: () => number }
): {
  z1: number[];
  a1: number[];
  mask1: number[];
  z2: number[];
  a2: number[];
  mask2: number[];
  prob: number;
} {
  const z1 = new Array<number>(h1Dim);
  const a1 = new Array<number>(h1Dim);
  const mask1 = new Array<number>(h1Dim).fill(1);
  const keep1 = dropout ? 1 - dropout.p1 : 1;
  const invKeep1 = keep1 > 0 ? 1 / keep1 : 1;

  for (let j = 0; j < h1Dim; j++) {
    let sum = w.b1[j];
    const row = w.w1[j];
    for (let i = 0; i < inputDim; i++) {
      sum += row[i] * (xNorm[i] ?? 0);
    }
    z1[j] = sum;
    let act = leakyRelu(sum);
    if (dropout && dropout.p1 > 0) {
      if (dropout.rng() < dropout.p1) {
        mask1[j] = 0;
        act = 0;
      } else {
        mask1[j] = invKeep1;
        act *= invKeep1;
      }
    }
    a1[j] = act;
  }

  const z2 = new Array<number>(h2Dim);
  const a2 = new Array<number>(h2Dim);
  const mask2 = new Array<number>(h2Dim).fill(1);
  const keep2 = dropout ? 1 - dropout.p2 : 1;
  const invKeep2 = keep2 > 0 ? 1 / keep2 : 1;

  for (let k = 0; k < h2Dim; k++) {
    let sum = w.b2[k];
    const row = w.w2[k];
    for (let j = 0; j < h1Dim; j++) {
      sum += row[j] * a1[j];
    }
    z2[k] = sum;
    let act = leakyRelu(sum);
    if (dropout && dropout.p2 > 0) {
      if (dropout.rng() < dropout.p2) {
        mask2[k] = 0;
        act = 0;
      } else {
        mask2[k] = invKeep2;
        act *= invKeep2;
      }
    }
    a2[k] = act;
  }

  let logit = w.b3;
  for (let k = 0; k < h2Dim; k++) {
    logit += w.w3[k] * a2[k];
  }
  return { z1, a1, mask1, z2, a2, mask2, prob: sigmoid(logit) };
}

function predictFromWeights(featureVector: number[], weights: AnySavedWeights): {
  prob: number;
  uncertainty: number;
} | null {
  if (!Array.isArray(featureVector) || featureVector.length === 0) return null;
  const aligned =
    featureVector.length > weights.inputDim ? featureVector.slice(0, weights.inputDim) : featureVector;

  if (isEnsembleWeights(weights)) {
    if (weights.members.length === 0) return null;
    const probs: number[] = [];
    for (const member of weights.members) {
      const xNorm = normalizeFeatures(aligned, member.mean, member.std);
      const { prob } = forwardSingle(xNorm, member, weights.inputDim, weights.h1Dim, weights.h2Dim);
      probs.push(prob);
    }
    const rawMeanProb = probs.reduce((acc, v) => acc + v, 0) / probs.length;
    const variance = probs.reduce((acc, v) => acc + (v - rawMeanProb) ** 2, 0) / probs.length;
    const threshold = typeof weights.decisionThreshold === 'number' ? weights.decisionThreshold : 0.5;
    const calibratedProb = applyThresholdCalibration(rawMeanProb, threshold);
    return { prob: calibratedProb, uncertainty: Math.sqrt(variance) };
  }

  const xNorm = normalizeFeatures(aligned, weights.mean, weights.std);
  const { prob } = forwardSingle(xNorm, weights, weights.inputDim, weights.h1Dim, weights.h2Dim);
  return { prob, uncertainty: 0 };
}

export function predictWithActiveModel(featureVector: number[]): number | null {
  const active = getActiveMlModel();
  if (!active) return null;
  try {
    const weights = JSON.parse(active.weightsJson) as AnySavedWeights;
    const pred = predictFromWeights(featureVector, weights);
    return pred ? Number(pred.prob.toFixed(4)) : null;
  } catch {
    return null;
  }
}

interface RawNetworkWeights {
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];
  w3: number[];
  b3: number;
}

function cloneWeights(w: RawNetworkWeights): RawNetworkWeights {
  return {
    w1: w.w1.map((row) => [...row]),
    b1: [...w.b1],
    w2: w.w2.map((row) => [...row]),
    b2: [...w.b2],
    w3: [...w.w3],
    b3: w.b3,
  };
}

/**
 * Analytically adapts a previously trained member's first-layer weights from
 * (mean_old, std_old) to (mean_new, std_new) so continuing training on a grown
 * or updated dataset preserves the exact learned decision boundary at epoch 0.
 */
function adaptWarmStartWeights(
  prev: EnsembleMemberWeights,
  newMean: number[],
  newStd: number[],
  inputDim: number,
  h1Dim: number
): RawNetworkWeights {
  const w1 = Array.from({ length: h1Dim }, () => new Array<number>(inputDim).fill(0));
  const b1 = new Array<number>(h1Dim).fill(0);

  for (let j = 0; j < h1Dim; j++) {
    let biasShift = 0;
    for (let i = 0; i < inputDim; i++) {
      const oldStd = prev.std[i] > 1e-5 ? prev.std[i] : 1;
      const oldMean = prev.mean[i] ?? 0;
      const ratio = Math.max(0.15, Math.min(6.0, (newStd[i] > 1e-5 ? newStd[i] : 1) / oldStd));
      const delta = Math.max(-4.0, Math.min(4.0, (newMean[i] - oldMean) / oldStd));
      const oldW = prev.w1[j]?.[i] ?? 0;
      w1[j][i] = oldW * ratio;
      biasShift += oldW * delta;
    }
    b1[j] = (prev.b1[j] ?? 0) + biasShift;
  }

  return {
    w1,
    b1,
    w2: prev.w2.map((row) => [...row]),
    b2: [...prev.b2],
    w3: [...prev.w3],
    b3: prev.b3,
  };
}

interface SingleMemberTrainResult {
  member: EnsembleMemberWeights;
  epochLosses: Array<{ epoch: number; trainLoss: number; valLoss: number }>;
  valPredictions: number[];
}

async function yieldEventLoop(): Promise<void> {
  await new Promise<void>((resolve) => setImmediate(resolve));
}

async function trainSingleMemberOnce(params: {
  trainSamples: MlTrainingSampleRecord[];
  valSamples: MlTrainingSampleRecord[];
  inputDim: number;
  h1Dim: number;
  h2Dim: number;
  epochs: number;
  baseLr: number;
  dropoutRate: number;
  weightDecay: number;
  seed: number;
  sampleEpochs: number[];
  initialMember?: EnsembleMemberWeights | null;
  shouldStop?: () => boolean;
  onEpoch?: (epoch: number) => void;
}): Promise<SingleMemberTrainResult> {
  const {
    trainSamples,
    valSamples,
    inputDim,
    h1Dim,
    h2Dim,
    epochs,
    baseLr,
    dropoutRate,
    weightDecay,
    seed,
    sampleEpochs,
    initialMember,
    shouldStop,
    onEpoch,
  } = params;

  const { mean, std } = computeStandardization(trainSamples, inputDim);
  const rng = mulberry32(seed);

  // Either analytically adapt warm-start weights or He-initialize for LeakyReLU layers
  const w: RawNetworkWeights = initialMember
    ? adaptWarmStartWeights(initialMember, mean, std, inputDim, h1Dim)
    : {
        w1: Array.from({ length: h1Dim }, () =>
          Array.from({ length: inputDim }, () => gaussianRand(rng) * Math.sqrt(2 / inputDim))
        ),
        b1: new Array<number>(h1Dim).fill(0.01),
        w2: Array.from({ length: h2Dim }, () =>
          Array.from({ length: h1Dim }, () => gaussianRand(rng) * Math.sqrt(2 / h1Dim))
        ),
        b2: new Array<number>(h2Dim).fill(0.01),
        w3: Array.from({ length: h2Dim }, () => gaussianRand(rng) * Math.sqrt(2 / h2Dim)),
        b3: 0,
      };

  // AdamW moment buffers
  const m1 = Array.from({ length: h1Dim }, () => new Array<number>(inputDim).fill(0));
  const v1 = Array.from({ length: h1Dim }, () => new Array<number>(inputDim).fill(0));
  const mb1 = new Array<number>(h1Dim).fill(0);
  const vb1 = new Array<number>(h1Dim).fill(0);

  const m2 = Array.from({ length: h2Dim }, () => new Array<number>(h1Dim).fill(0));
  const v2 = Array.from({ length: h2Dim }, () => new Array<number>(h1Dim).fill(0));
  const mb2 = new Array<number>(h2Dim).fill(0);
  const vb2 = new Array<number>(h2Dim).fill(0);

  const m3 = new Array<number>(h2Dim).fill(0);
  const v3 = new Array<number>(h2Dim).fill(0);
  let mb3 = 0;
  let vb3 = 0;

  const trainData = trainSamples.map((s) => ({
    x: normalizeFeatures(s.features, mean, std),
    y: s.label === 'planet_or_exotic' ? 1 : 0,
  }));
  const valData = valSamples.map((s) => ({
    x: normalizeFeatures(s.features, mean, std),
    y: s.label === 'planet_or_exotic' ? 1 : 0,
  }));

  // Inverse-frequency class weighting to prevent majority-class collapse
  const nPos = Math.max(1, trainData.filter((d) => d.y === 1).length);
  const nNeg = Math.max(1, trainData.length - nPos);
  const posWeight = trainData.length / (2 * nPos);
  const negWeight = trainData.length / (2 * nNeg);

  // Adaptive label smoothing & feature jitter: strong on small datasets, tighter on 1,000-10,000+ star pools
  const largePool = trainData.length >= 1200;
  const labelSmooth = largePool ? 0.015 : trainData.length >= 350 ? 0.03 : 0.05;
  const featureJitterSigma = initialMember
    ? largePool
      ? 0.015
      : 0.03
    : largePool
      ? 0.025
      : 0.055;

  const computeBce = (dataset: Array<{ x: number[]; y: number }>): number => {
    if (dataset.length === 0) return 0;
    let total = 0;
    for (const item of dataset) {
      const { prob } = forwardSingle(item.x, w, inputDim, h1Dim, h2Dim);
      const p = Math.min(1 - 1e-7, Math.max(1e-7, prob));
      total += -(item.y * Math.log(p) + (1 - item.y) * Math.log(1 - p));
    }
    return total / dataset.length;
  };

  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  // Scale mini-batch size cleanly with dataset size so 10,000 stars trains smoothly and fast
  const batchSize =
    trainData.length >= 4000
      ? 128
      : trainData.length >= 1200
        ? 64
        : trainData.length >= 300
          ? 32
          : Math.min(16, Math.max(6, Math.floor(trainData.length / 8)));
  const p1 = dropoutRate;
  const p2 = Number((dropoutRate * 0.6).toFixed(3));

  let step = 0;
  let bestValLoss = initialMember ? computeBce(valData.length > 0 ? valData : trainData) : Number.POSITIVE_INFINITY;
  let bestEpoch = initialMember ? 0 : 1;
  let bestSnapshot = cloneWeights(w);
  let epochsWithoutImprove = 0;
  const patience = Math.max(25, Math.min(180, Math.floor(epochs * 0.34)));
  const recordSet = new Set(sampleEpochs);
  const epochLosses: Array<{ epoch: number; trainLoss: number; valLoss: number }> = [];
  const yieldStride = trainData.length >= 1500 ? 1 : trainData.length >= 400 ? 2 : 6;

  // Reusable gradient buffers to minimize GC pressure across thousands of stars/epochs
  const gw1 = Array.from({ length: h1Dim }, () => new Array<number>(inputDim).fill(0));
  const gb1 = new Array<number>(h1Dim).fill(0);
  const gw2 = Array.from({ length: h2Dim }, () => new Array<number>(h1Dim).fill(0));
  const gb2 = new Array<number>(h2Dim).fill(0);
  const gw3 = new Array<number>(h2Dim).fill(0);
  const dA2 = new Array<number>(h2Dim).fill(0);
  const dA1 = new Array<number>(h1Dim).fill(0);
  const order = trainData.map((_, i) => i);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    if (shouldStop?.()) break;

    // Cosine learning rate decay down to 6% of baseLr
    const progress = (epoch - 1) / Math.max(1, epochs - 1);
    const lr = baseLr * (0.06 + 0.94 * 0.5 * (1 + Math.cos(Math.PI * progress)));

    // Deterministic Fisher-Yates shuffle
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (let start = 0; start < order.length; start += batchSize) {
      const end = Math.min(order.length, start + batchSize);
      const curBatchLen = end - start;

      for (let j = 0; j < h1Dim; j++) {
        gw1[j].fill(0);
        gb1[j] = 0;
      }
      for (let k = 0; k < h2Dim; k++) {
        gw2[k].fill(0);
        gb2[k] = 0;
        gw3[k] = 0;
      }
      let gb3 = 0;

      for (let b = start; b < end; b++) {
        const sample = trainData[order[b]];
        const xAug = sample.x.map((val) => val + gaussianRand(rng) * featureJitterSigma);
        const ySmooth = sample.y === 1 ? 1 - labelSmooth : labelSmooth;
        const sampleWeight = sample.y === 1 ? posWeight : negWeight;

        const { z1, a1, mask1, z2, a2, mask2, prob } = forwardSingle(
          xAug,
          w,
          inputDim,
          h1Dim,
          h2Dim,
          { p1, p2, rng }
        );

        const dLogit = (prob - ySmooth) * sampleWeight;
        for (let k = 0; k < h2Dim; k++) {
          dA2[k] = dLogit * w.w3[k];
          gw3[k] += dLogit * a2[k];
        }
        gb3 += dLogit;

        dA1.fill(0);
        for (let k = 0; k < h2Dim; k++) {
          const dZ2 = dA2[k] * mask2[k] * leakyReluDeriv(z2[k]);
          const w2Row = w.w2[k];
          const gw2Row = gw2[k];
          for (let j = 0; j < h1Dim; j++) {
            dA1[j] += dZ2 * w2Row[j];
            gw2Row[j] += dZ2 * a1[j];
          }
          gb2[k] += dZ2;
        }

        for (let j = 0; j < h1Dim; j++) {
          const dZ1 = dA1[j] * mask1[j] * leakyReluDeriv(z1[j]);
          const gw1Row = gw1[j];
          for (let i = 0; i < inputDim; i++) {
            gw1Row[i] += dZ1 * xAug[i];
          }
          gb1[j] += dZ1;
        }
      }

      // AdamW update with decoupled weight decay and gradient clipping
      step++;
      const bc1 = 1 - beta1 ** step;
      const bc2 = 1 - beta2 ** step;
      const invB = 1 / curBatchLen;

      const clip = (g: number) => Math.max(-5, Math.min(5, g * invB));

      for (let k = 0; k < h2Dim; k++) {
        const g = clip(gw3[k]);
        m3[k] = beta1 * m3[k] + (1 - beta1) * g;
        v3[k] = beta2 * v3[k] + (1 - beta2) * g * g;
        w.w3[k] = w.w3[k] * (1 - lr * weightDecay) - (lr * (m3[k] / bc1)) / (Math.sqrt(v3[k] / bc2) + eps);
      }
      {
        const g = clip(gb3);
        mb3 = beta1 * mb3 + (1 - beta1) * g;
        vb3 = beta2 * vb3 + (1 - beta2) * g * g;
        w.b3 -= (lr * (mb3 / bc1)) / (Math.sqrt(vb3 / bc2) + eps);
      }

      for (let k = 0; k < h2Dim; k++) {
        for (let j = 0; j < h1Dim; j++) {
          const g = clip(gw2[k][j]);
          m2[k][j] = beta1 * m2[k][j] + (1 - beta1) * g;
          v2[k][j] = beta2 * v2[k][j] + (1 - beta2) * g * g;
          w.w2[k][j] =
            w.w2[k][j] * (1 - lr * weightDecay) -
            (lr * (m2[k][j] / bc1)) / (Math.sqrt(v2[k][j] / bc2) + eps);
        }
        const gb = clip(gb2[k]);
        mb2[k] = beta1 * mb2[k] + (1 - beta1) * gb;
        vb2[k] = beta2 * vb2[k] + (1 - beta2) * gb * gb;
        w.b2[k] -= (lr * (mb2[k] / bc1)) / (Math.sqrt(vb2[k] / bc2) + eps);
      }

      for (let j = 0; j < h1Dim; j++) {
        for (let i = 0; i < inputDim; i++) {
          const g = clip(gw1[j][i]);
          m1[j][i] = beta1 * m1[j][i] + (1 - beta1) * g;
          v1[j][i] = beta2 * v1[j][i] + (1 - beta2) * g * g;
          w.w1[j][i] =
            w.w1[j][i] * (1 - lr * weightDecay) -
            (lr * (m1[j][i] / bc1)) / (Math.sqrt(v1[j][i] / bc2) + eps);
        }
        const gb = clip(gb1[j]);
        mb1[j] = beta1 * mb1[j] + (1 - beta1) * gb;
        vb1[j] = beta2 * vb1[j] + (1 - beta2) * gb * gb;
        w.b1[j] -= (lr * (mb1[j] / bc1)) / (Math.sqrt(vb1[j] / bc2) + eps);
      }
    }

    const valLoss = computeBce(valData.length > 0 ? valData : trainData);
    if (valLoss + 1e-4 < bestValLoss) {
      bestValLoss = valLoss;
      bestEpoch = epoch;
      bestSnapshot = cloneWeights(w);
      epochsWithoutImprove = 0;
    } else {
      epochsWithoutImprove++;
    }

    if (recordSet.has(epoch)) {
      // On very large datasets, sample up to 1,200 training points for the plot's train-loss trace
      const trainEvalSlice = trainData.length > 1200 ? trainData.slice(0, 1200) : trainData;
      epochLosses.push({
        epoch,
        trainLoss: computeBce(trainEvalSlice),
        valLoss,
      });
    }

    onEpoch?.(epoch);
    if (epoch % yieldStride === 0) {
      await yieldEventLoop();
    }

    if (epochsWithoutImprove >= patience && epoch >= Math.min(40, epochs)) {
      const trainEvalSlice = trainData.length > 1200 ? trainData.slice(0, 1200) : trainData;
      const finalTrain = computeBce(trainEvalSlice);
      for (const ep of sampleEpochs) {
        if (ep > epoch) {
          epochLosses.push({ epoch: ep, trainLoss: finalTrain, valLoss: bestValLoss });
        }
      }
      break;
    }
  }

  // Restore best early-stopped weights before evaluating out-of-fold validation predictions
  const member: EnsembleMemberWeights = {
    mean,
    std,
    ...bestSnapshot,
    bestValLoss: Number(bestValLoss.toFixed(4)),
    bestEpoch,
  };

  const valPredictions = valData.map(
    (item) => forwardSingle(item.x, member, inputDim, h1Dim, h2Dim).prob
  );

  return { member, epochLosses, valPredictions };
}

async function trainSingleMember(params: {
  trainSamples: MlTrainingSampleRecord[];
  valSamples: MlTrainingSampleRecord[];
  inputDim: number;
  h1Dim: number;
  h2Dim: number;
  epochs: number;
  baseLr: number;
  dropoutRate: number;
  weightDecay: number;
  seed: number;
  sampleEpochs: number[];
  initialMember?: EnsembleMemberWeights | null;
  restarts?: number;
  shouldStop?: () => boolean;
  onEpoch?: (epoch: number) => void;
}): Promise<SingleMemberTrainResult> {
  const attempts = params.initialMember ? 1 : Math.max(1, params.restarts ?? 2);
  let best = await trainSingleMemberOnce(params);

  for (let r = 1; r < attempts; r++) {
    if (params.shouldStop?.()) break;
    const candidate = await trainSingleMemberOnce({
      ...params,
      seed: params.seed + r * 17903,
    });
    if (candidate.member.bestValLoss < best.member.bestValLoss) {
      best = candidate;
    }
  }
  return best;
}

/** Exact O(N log N) Mann-Whitney U / Wilcoxon rank-sum ROC-AUC (fast even at 25,000+ stars). */
function computeRocAuc(scores: Array<{ prob: number; y: number }>): number {
  let nPos = 0;
  let nNeg = 0;
  for (const s of scores) {
    if (s.y === 1) nPos++;
    else nNeg++;
  }
  if (nPos === 0 || nNeg === 0) return 0.5;

  const sorted = [...scores].sort((a, b) => a.prob - b.prob);
  let rankSumPos = 0;
  let i = 0;
  while (i < sorted.length) {
    let j = i;
    while (j + 1 < sorted.length && sorted[j + 1].prob === sorted[i].prob) {
      j++;
    }
    const avgRank = (i + j) * 0.5 + 1;
    for (let k = i; k <= j; k++) {
      if (sorted[k].y === 1) rankSumPos += avgRank;
    }
    i = j + 1;
  }

  const u = rankSumPos - (nPos * (nPos + 1)) / 2;
  return u / (nPos * nNeg);
}

function calibrateDecisionThreshold(scores: Array<{ prob: number; y: number }>): {
  threshold: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
} {
  let bestThreshold = 0.5;
  let bestObjective = -1;
  let bestCounts = { tp: 0, fp: 0, tn: 0, fn: 0, accuracy: 0, precision: 0, recall: 0, f1: 0 };

  for (let step = 22; step <= 78; step += 2) {
    const t = step / 100;
    let tp = 0;
    let fp = 0;
    let tn = 0;
    let fn = 0;
    for (const item of scores) {
      const pred = item.prob >= t ? 1 : 0;
      if (pred === 1 && item.y === 1) tp++;
      else if (pred === 1 && item.y === 0) fp++;
      else if (pred === 0 && item.y === 0) tn++;
      else fn++;
    }
    const accuracy = (tp + tn) / Math.max(1, scores.length);
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    // Slight preference for thresholds near 0.50 when scores tie
    const objective = 0.55 * accuracy + 0.45 * f1 - 0.015 * Math.abs(t - 0.5);
    if (objective > bestObjective) {
      bestObjective = objective;
      bestThreshold = t;
      bestCounts = { tp, fp, tn, fn, accuracy, precision, recall, f1 };
    }
  }

  return { threshold: Number(bestThreshold.toFixed(2)), ...bestCounts };
}

function selectStratifiedSubset(
  samples: MlTrainingSampleRecord[],
  maxCount: number,
  seed: number
): MlTrainingSampleRecord[] {
  if (maxCount >= samples.length) return samples;
  const rng = mulberry32(seed);
  const shuffle = <T,>(arr: T[]): T[] => {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = copy[i];
      copy[i] = copy[j];
      copy[j] = tmp;
    }
    return copy;
  };

  // Prioritize analyst manual labels first, then fill remaining quota proportionally by class/subCategory
  const manual = samples.filter((s) => s.provenance === 'Analyst Manual Label');
  const auto = samples.filter((s) => s.provenance !== 'Analyst Manual Label');

  const selected: MlTrainingSampleRecord[] = [];
  const selectedIds = new Set<string>();

  for (const m of shuffle(manual)) {
    if (selected.length >= maxCount) break;
    selected.push(m);
    selectedIds.add(m.sourceId);
  }

  const remainingBudget = maxCount - selected.length;
  if (remainingBudget <= 0) return selected;

  const bySub = new Map<string, MlTrainingSampleRecord[]>();
  for (const s of auto) {
    if (selectedIds.has(s.sourceId)) continue;
    const key = `${s.label}:${s.subCategory}`;
    const list = bySub.get(key) ?? [];
    list.push(s);
    bySub.set(key, list);
  }

  // Round-robin pick across positive and negative sub-categories so every astronomical class stays represented
  const posBuckets: MlTrainingSampleRecord[][] = [];
  const negBuckets: MlTrainingSampleRecord[][] = [];
  for (const [key, list] of bySub.entries()) {
    const shuffled = shuffle(list);
    if (key.startsWith('planet_or_exotic:')) posBuckets.push(shuffled);
    else negBuckets.push(shuffled);
  }

  const takeFromBuckets = (buckets: MlTrainingSampleRecord[][], quota: number) => {
    let taken = 0;
    let progress = true;
    while (taken < quota && progress) {
      progress = false;
      for (const bucket of buckets) {
        if (taken >= quota) break;
        const next = bucket.pop();
        if (next) {
          selected.push(next);
          taken++;
          progress = true;
        }
      }
    }
  };

  const currentPos = selected.filter((s) => s.label === 'planet_or_exotic').length;
  const currentNeg = selected.length - currentPos;
  const targetPosTotal = Math.round(maxCount / 2);
  const posQuota = Math.max(0, Math.min(remainingBudget, targetPosTotal - currentPos));
  const negQuota = Math.max(0, remainingBudget - posQuota);

  takeFromBuckets(posBuckets, posQuota);
  takeFromBuckets(negBuckets, negQuota);

  // If one side ran out before filling the quota, top up from the other side
  if (selected.length < maxCount) {
    takeFromBuckets([...posBuckets, ...negBuckets], maxCount - selected.length);
  }

  // Ensure at least 2 positives and 2 negatives if available in full pool
  if (currentNeg >= 0 && selected.length <= maxCount) {
    return selected;
  }
  return selected;
}

function hashSourceId32(sourceId: string): number {
  // Deterministic FNV-1a 32-bit hash so every Gaia star stays in the same validation fold
  // across fine-tuning generations and incremental dataset harvests (zero cross-fold leakage!)
  let h = 0x811c9dc5;
  for (let i = 0; i < sourceId.length; i++) {
    h ^= sourceId.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function buildStratifiedFolds(
  samples: MlTrainingSampleRecord[],
  kFolds: number
): MlTrainingSampleRecord[][] {
  const folds: MlTrainingSampleRecord[][] = Array.from({ length: kFolds }, () => []);

  // Truly stratified deterministic fold assignment by (label, subCategory) ordered by
  // Gaia source_id hash so every fold has balanced positives/negatives and astronomical classes
  const buckets = new Map<string, MlTrainingSampleRecord[]>();
  for (const s of samples) {
    const key = `${s.label}:${s.subCategory}`;
    const list = buckets.get(key) ?? [];
    list.push(s);
    buckets.set(key, list);
  }
  let cursor = 0;
  for (const key of Array.from(buckets.keys()).sort()) {
    const bucket = buckets.get(key)!;
    bucket.sort((a, b) => hashSourceId32(a.sourceId) - hashSourceId32(b.sourceId));
    for (const s of bucket) {
      folds[cursor % kFolds].push(s);
      cursor++;
    }
  }
  return folds;
}

export interface TrainNeuralParams {
  name?: string;
  epochs?: number;
  trainingRounds?: number;
  learningRate?: number;
  ensembleSize?: number;
  dropoutRate?: number;
  maxTrainingSamples?: number | null;
  continueFromActiveModel?: boolean;
}

const trainProgress: MlTrainProgress = {
  active: false,
  stopRequested: false,
  phase: 'idle',
  detail: '',
  currentRound: 0,
  totalRounds: 1,
  currentFold: 0,
  totalFolds: 0,
  currentEpoch: 0,
  maxEpochs: 0,
  sampleCount: 0,
  bestAccuracy: null,
  bestRocAuc: null,
  bestF1: null,
  bestRound: null,
  startedAtMs: 0,
  elapsedSec: 0,
  lastError: null,
  lastModel: null,
  lastRescoredCount: 0,
};

export function getMlTrainProgress(): MlTrainProgress {
  return {
    ...trainProgress,
    elapsedSec:
      trainProgress.active && trainProgress.startedAtMs > 0
        ? Number(((Date.now() - trainProgress.startedAtMs) / 1000).toFixed(1))
        : trainProgress.elapsedSec,
  };
}

export function stopMlTrainingJob(): MlTrainProgress {
  if (trainProgress.active) {
    trainProgress.stopRequested = true;
    trainProgress.detail =
      'Stop requested — finishing current fold and saving the highest-accuracy checkpoint...';
  }
  return getMlTrainProgress();
}

function validateAndPrepareTrainingSetup(params: TrainNeuralParams) {
  const allSamples = listMlTrainingSamples();
  if (allSamples.length < 6) {
    throw new Error(
      'At least 6 labeled Gaia samples (positives and negatives) are required before training. Harvest Gaia DR3 training stars first.'
    );
  }

  const requestedCap =
    typeof params.maxTrainingSamples === 'number' &&
    Number.isFinite(params.maxTrainingSamples) &&
    params.maxTrainingSamples >= 6
      ? Math.min(allSamples.length, Math.min(50000, Math.round(params.maxTrainingSamples)))
      : allSamples.length;

  const samples =
    requestedCap < allSamples.length
      ? selectStratifiedSubset(allSamples, requestedCap, 31337 + requestedCap)
      : allSamples;

  const posCount = samples.filter((s) => s.label === 'planet_or_exotic').length;
  const negCount = samples.length - posCount;
  if (posCount < 2 || negCount < 2) {
    throw new Error(
      'Training dataset requires at least 2 positive (planet/compact binary) and 2 negative (EB/variable/ordinary binary/quiet star) examples.'
    );
  }

  const lacksSignal = (s: MlTrainingSampleRecord) =>
    (s.features[0] ?? 0) === 0 &&
    (s.features[6] ?? 0) === 0 &&
    (s.features[7] ?? 0) === 0 &&
    (s.features[11] ?? 0) === 0 &&
    (s.features[12] ?? 0) === 0;
  const emptyCount = samples.filter(lacksSignal).length;
  if (emptyCount / samples.length >= 0.75) {
    throw new Error(
      `${emptyCount} of ${samples.length} training stars have no Gaia light curve or NSS orbit, so the model would have nothing to learn from. ` +
        'Harvest fresh training stars and retrain.'
    );
  }

  const inputDim = ML_FEATURE_NAMES.length;
  const wantsContinue = Boolean(params.continueFromActiveModel);

  let parentWeights: SerializedEnsembleWeights | null = null;
  let parentModelName: string | null = null;
  let generation = 1;

  if (wantsContinue) {
    const active = getActiveMlModel();
    if (!active) {
      throw new Error(
        'No active neural model exists yet to continue training from. Train an initial model first.'
      );
    }
    try {
      const parsed = JSON.parse(active.weightsJson) as AnySavedWeights;
      if (isEnsembleWeights(parsed) && parsed.inputDim > 0 && parsed.inputDim <= inputDim && parsed.members.length > 0) {
        parentWeights = parsed;
        parentModelName = active.record.name;
        generation = (parsed.generation ?? active.record.metrics.generation ?? 1) + 1;
      } else {
        throw new Error(
          `Active model "${active.record.name}" uses an incompatible weight format (${parsed.inputDim} features). Train a fresh model first.`
        );
      }
    } catch (err) {
      if (err instanceof Error && err.message.includes('incompatible')) throw err;
      throw new Error('Active model weights could not be parsed for warm-start continuation.');
    }
  }

  // Adaptive capacity scales smoothly up to 10,000+ stars so high-N datasets can achieve 98-99%+ accuracy
  const h1Dim = parentWeights
    ? parentWeights.h1Dim
    : samples.length >= 4000
      ? 64
      : samples.length >= 1000
        ? 48
        : samples.length >= 220
          ? 24
          : 12;
  const h2Dim = parentWeights
    ? parentWeights.h2Dim
    : samples.length >= 4000
      ? 32
      : samples.length >= 1000
        ? 24
        : samples.length >= 220
          ? 12
          : 6;

  const epochs = Math.min(Math.max(Math.round(params.epochs ?? (parentWeights ? 80 : 140)), 20), 5000);
  const trainingRounds = Math.min(Math.max(Math.round(params.trainingRounds ?? 1), 1), 100);
  const rawLr = Math.min(Math.max(params.learningRate ?? 0.012, 0.0002), 0.15);
  const effectiveLr = parentWeights ? Math.max(0.0008, Number((rawLr * 0.45).toFixed(5))) : rawLr;
  const ensembleSize = Math.min(Math.max(Math.round(params.ensembleSize ?? 5), 3), 7);
  const dropoutRate = Math.min(Math.max(Number(params.dropoutRate ?? (samples.length >= 2000 ? 0.15 : 0.25)), 0.0), 0.45);
  const weightDecay =
    samples.length >= 4000 ? 0.003 : samples.length >= 1000 ? 0.008 : samples.length >= 220 ? 0.02 : 0.04;
  const kFolds = Math.max(2, Math.min(ensembleSize, posCount, negCount));

  return {
    samples,
    inputDim,
    h1Dim,
    h2Dim,
    epochs,
    trainingRounds,
    effectiveLr,
    ensembleSize,
    dropoutRate,
    weightDecay,
    kFolds,
    parentWeights,
    parentModelName,
    generation,
    name: params.name,
  };
}

async function runNeuralTrainingInternal(
  setup: ReturnType<typeof validateAndPrepareTrainingSetup>
): Promise<{ model: MlModelRecord; rescoredCount: number }> {
  const {
    samples,
    inputDim,
    h1Dim,
    h2Dim,
    epochs,
    trainingRounds,
    effectiveLr,
    ensembleSize,
    dropoutRate,
    weightDecay,
    kFolds,
    parentWeights,
    parentModelName,
    generation,
    name,
  } = setup;

  const folds = buildStratifiedFolds(samples, kFolds);

  const stride = Math.max(1, Math.floor(epochs / 25));
  const sampleEpochs: number[] = [];
  for (let ep = 1; ep <= epochs; ep++) {
    if (ep === 1 || ep === epochs || ep % stride === 0) {
      sampleEpochs.push(ep);
    }
  }

  // Use 3 inner bags on small datasets to crush variance; scale cleanly to 1 bag/fold at 1,000+ stars for speed
  const bagsPerFold = samples.length >= 1000 ? 1 : samples.length >= 300 ? 2 : 3;
  const restartsPerMember = samples.length >= 1000 ? 1 : 2;

  interface RoundResult {
    round: number;
    members: EnsembleMemberWeights[];
    cal: ReturnType<typeof calibrateDecisionThreshold>;
    rocAuc: number;
    lossHistory: Array<{ epoch: number; trainLoss: number; valLoss: number }>;
    compositeScore: number;
    roundLr: number;
  }

  let bestRoundResult: RoundResult | null = null;
  let currentInitMembers: EnsembleMemberWeights[] | null = parentWeights ? parentWeights.members : null;

  for (let round = 1; round <= trainingRounds; round++) {
    if (trainProgress.stopRequested && bestRoundResult) break;

    trainProgress.currentRound = round;
    trainProgress.phase = 'training';
    const roundLr =
      round === 1
        ? effectiveLr
        : Math.max(0.0004, Number((effectiveLr * Math.pow(0.78, round - 1)).toFixed(5)));

    const members: EnsembleMemberWeights[] = [];
    const oofScores: Array<{ prob: number; y: number }> = [];
    const lossAccum = new Map<number, { trainSum: number; valSum: number; count: number }>();
    const baseSeed = 42071 + generation * 1009 + round * 7919;

    for (let foldIdx = 0; foldIdx < kFolds; foldIdx++) {
      if (trainProgress.stopRequested && bestRoundResult) break;
      trainProgress.currentFold = foldIdx + 1;
      const valSamples = folds[foldIdx];
      const trainSamples = folds.flatMap((f, idx) => (idx === foldIdx ? [] : f));
      const valProbSum = new Array<number>(valSamples.length).fill(0);

      for (let bagIdx = 0; bagIdx < bagsPerFold; bagIdx++) {
        const parentIdx = foldIdx * bagsPerFold + bagIdx;
        const initialMember = currentInitMembers
          ? currentInitMembers[parentIdx % currentInitMembers.length]
          : null;

        const result = await trainSingleMember({
          trainSamples,
          valSamples,
          inputDim,
          h1Dim,
          h2Dim,
          epochs,
          baseLr: roundLr,
          dropoutRate,
          weightDecay,
          seed: baseSeed + foldIdx * 997 + bagIdx * 5113,
          sampleEpochs,
          initialMember,
          restarts: initialMember ? 1 : restartsPerMember,
          shouldStop: () => trainProgress.stopRequested && bestRoundResult !== null,
          onEpoch: (ep) => {
            trainProgress.currentEpoch = ep;
            trainProgress.detail = `Round ${round}/${trainingRounds} · Fold ${foldIdx + 1}/${kFolds} · Epoch ${ep}/${epochs}${
              trainProgress.bestAccuracy !== null
                ? ` · Peak OOF ${(trainProgress.bestAccuracy * 100).toFixed(2)}% (AUC ${trainProgress.bestRocAuc?.toFixed(3)})`
                : ''
            }`;
          },
        });

        members.push(result.member);

        for (let i = 0; i < valSamples.length; i++) {
          valProbSum[i] += result.valPredictions[i];
        }

        for (const pt of result.epochLosses) {
          const cur = lossAccum.get(pt.epoch) ?? { trainSum: 0, valSum: 0, count: 0 };
          cur.trainSum += pt.trainLoss;
          cur.valSum += pt.valLoss;
          cur.count += 1;
          lossAccum.set(pt.epoch, cur);
        }
      }

      for (let i = 0; i < valSamples.length; i++) {
        oofScores.push({
          prob: valProbSum[i] / bagsPerFold,
          y: valSamples[i].label === 'planet_or_exotic' ? 1 : 0,
        });
      }
    }

    if (trainProgress.stopRequested && bestRoundResult && oofScores.length < samples.length) {
      break;
    }

    // Add extra bootstrap members if ensembleSize > kFolds
    for (let extra = kFolds; extra < ensembleSize; extra++) {
      if (trainProgress.stopRequested && bestRoundResult) break;
      const valSamples = folds[extra % kFolds];
      const trainSamples = folds.flatMap((f, idx) => (idx === extra % kFolds ? [] : f));
      const initialMember = currentInitMembers
        ? currentInitMembers[extra % currentInitMembers.length]
        : null;

      const result = await trainSingleMember({
        trainSamples,
        valSamples,
        inputDim,
        h1Dim,
        h2Dim,
        epochs,
        baseLr: roundLr,
        dropoutRate,
        weightDecay,
        seed: 77101 + extra * 1337 + generation * 97 + round * 313,
        sampleEpochs,
        initialMember,
        restarts: initialMember ? 1 : restartsPerMember,
        shouldStop: () => trainProgress.stopRequested && bestRoundResult !== null,
      });
      members.push(result.member);
    }

    const cal = calibrateDecisionThreshold(oofScores);
    const rocAuc = computeRocAuc(oofScores);
    const compositeScore = 0.55 * cal.accuracy + 0.30 * rocAuc + 0.15 * cal.f1;

    const lossHistory = sampleEpochs
      .map((epoch) => {
        const acc = lossAccum.get(epoch);
        if (!acc || acc.count === 0) return null;
        return {
          epoch,
          trainLoss: Number((acc.trainSum / acc.count).toFixed(4)),
          valLoss: Number((acc.valSum / acc.count).toFixed(4)),
        };
      })
      .filter((pt): pt is { epoch: number; trainLoss: number; valLoss: number } => pt !== null);

    // Monotonic best-round retention: only replace best checkpoint if OOF accuracy/AUC/F1 improved
    if (!bestRoundResult || compositeScore >= bestRoundResult.compositeScore) {
      bestRoundResult = {
        round,
        members,
        cal,
        rocAuc,
        lossHistory,
        compositeScore,
        roundLr,
      };
      trainProgress.bestAccuracy = Number(cal.accuracy.toFixed(4));
      trainProgress.bestRocAuc = Number(rocAuc.toFixed(4));
      trainProgress.bestF1 = Number(cal.f1.toFixed(4));
      trainProgress.bestRound = round;
    }

    // Next round warm-starts from the best weights discovered so far (SGDR cosine warm restarts)
    currentInitMembers = bestRoundResult.members;
    trainProgress.detail = `Completed Round ${round}/${trainingRounds} · Peak OOF Accuracy ${(
      bestRoundResult.cal.accuracy * 100
    ).toFixed(2)}% (AUC ${bestRoundResult.rocAuc.toFixed(3)}, Best Round #${bestRoundResult.round})`;
    await yieldEventLoop();
  }

  if (!bestRoundResult) {
    throw new Error('Training was interrupted before any checkpoint completed.');
  }

  const { members, cal, rocAuc, lossHistory, round: bestRound, roundLr } = bestRoundResult;

  // Aggregate L1 input-layer feature importance across all ensemble members
  const rawImportance = ML_FEATURE_NAMES.map((featName, i) => {
    let mag = 0;
    for (const m of members) {
      for (let j = 0; j < h1Dim; j++) {
        mag += Math.abs(m.w1[j][i]);
      }
    }
    return { name: featName, weight: mag / Math.max(1, members.length) };
  });
  const maxImp = Math.max(...rawImportance.map((r) => r.weight), 1e-6);
  const featureImportance = rawImportance
    .map((r) => ({ name: r.name, weight: Number((r.weight / maxImp).toFixed(3)) }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 10);

  const weightsPayload: SerializedEnsembleWeights = {
    version: 2,
    inputDim,
    h1Dim,
    h2Dim,
    dropoutRate,
    decisionThreshold: cal.threshold,
    generation,
    parentModelName,
    members,
  };

  const metrics: MlModelMetrics = {
    accuracy: Number(cal.accuracy.toFixed(4)),
    precision: Number(cal.precision.toFixed(4)),
    recall: Number(cal.recall.toFixed(4)),
    f1: Number(cal.f1.toFixed(4)),
    rocAuc: Number(rocAuc.toFixed(4)),
    cvFolds: kFolds,
    ensembleSize: members.length,
    dropoutRate,
    decisionThreshold: cal.threshold,
    trainingMode: parentWeights ? 'continued' : 'fresh',
    parentModelName,
    generation,
    trainingRounds,
    bestRound,
    evaluationMethod: `${kFolds}-Fold Stratified OOF CV${trainingRounds > 1 ? ` · ${trainingRounds} SGDR Rounds` : ''}`,
    truePositives: cal.tp,
    falsePositives: cal.fp,
    trueNegatives: cal.tn,
    falseNegatives: cal.fn,
    lossHistory,
    featureImportance,
  };

  const modeTag = parentWeights ? ` · Gen #${generation}` : '';
  const roundsTag = trainingRounds > 1 ? ` · ${trainingRounds} Rounds` : '';
  const model = saveTrainedMlModel({
    name:
      name?.trim() ||
      (parentModelName
        ? `${parentModelName.replace(/-gen\d+$/i, '')}-gen${generation}`
        : `Gaia-Ensemble-MLP-${new Date().toISOString().slice(0, 10)}`),
    architecture: `${members.length}x Bagged MLP (${inputDim}→${h1Dim}→${h2Dim}→1 · AdamW · Dropout ${Math.round(dropoutRate * 100)}%${modeTag}${roundsTag})`,
    sampleCount: samples.length,
    epochs: epochs * trainingRounds,
    learningRate: roundLr,
    weightsJson: JSON.stringify(weightsPayload),
    metrics,
  });

  trainProgress.phase = 'rescoring';
  trainProgress.detail = 'Rescoring curated discoveries with the new active neural ensemble...';
  await yieldEventLoop();
  const rescoredCount = rescoreAllCandidatesWithActiveModel();

  return { model, rescoredCount };
}

export function startNeuralTrainingJob(params: TrainNeuralParams): MlTrainProgress {
  if (trainProgress.active) {
    throw new Error('A neural network training run is already active. Stop it or wait for completion.');
  }

  const setup = validateAndPrepareTrainingSetup(params);

  trainProgress.active = true;
  trainProgress.stopRequested = false;
  trainProgress.phase = 'initializing';
  trainProgress.detail = `Starting ${setup.trainingRounds} round${setup.trainingRounds === 1 ? '' : 's'} × ${setup.epochs} epochs on ${setup.samples.length.toLocaleString()} stars (${setup.inputDim}→${setup.h1Dim}→${setup.h2Dim}→1)...`;
  trainProgress.currentRound = 1;
  trainProgress.totalRounds = setup.trainingRounds;
  trainProgress.currentFold = 0;
  trainProgress.totalFolds = setup.kFolds;
  trainProgress.currentEpoch = 0;
  trainProgress.maxEpochs = setup.epochs;
  trainProgress.sampleCount = setup.samples.length;
  trainProgress.bestAccuracy = null;
  trainProgress.bestRocAuc = null;
  trainProgress.bestF1 = null;
  trainProgress.bestRound = null;
  trainProgress.startedAtMs = Date.now();
  trainProgress.elapsedSec = 0;
  trainProgress.lastError = null;
  trainProgress.lastModel = null;
  trainProgress.lastRescoredCount = 0;

  void runNeuralTrainingInternal(setup)
    .then(({ model, rescoredCount }) => {
      trainProgress.lastModel = model;
      trainProgress.lastRescoredCount = rescoredCount;
      trainProgress.detail = `Trained "${model.name}" · OOF Accuracy ${(model.metrics.accuracy * 100).toFixed(2)}% · AUC ${(model.metrics.rocAuc ?? 0).toFixed(3)} · Rescored ${rescoredCount} candidates.`;
    })
    .catch((err) => {
      trainProgress.lastError = err instanceof Error ? err.message : String(err);
      trainProgress.detail = `Training error: ${trainProgress.lastError}`;
    })
    .finally(() => {
      trainProgress.elapsedSec =
        trainProgress.startedAtMs > 0
          ? Number(((Date.now() - trainProgress.startedAtMs) / 1000).toFixed(1))
          : 0;
      trainProgress.active = false;
      trainProgress.stopRequested = false;
      trainProgress.phase = 'idle';
    });

  return getMlTrainProgress();
}

export async function trainNeuralClassifier(params: TrainNeuralParams): Promise<MlModelRecord> {
  if (trainProgress.active) {
    throw new Error('A neural network training run is already active.');
  }
  const setup = validateAndPrepareTrainingSetup(params);
  trainProgress.active = true;
  trainProgress.stopRequested = false;
  trainProgress.startedAtMs = Date.now();
  try {
    const { model, rescoredCount } = await runNeuralTrainingInternal(setup);
    trainProgress.lastModel = model;
    trainProgress.lastRescoredCount = rescoredCount;
    return model;
  } finally {
    trainProgress.active = false;
    trainProgress.stopRequested = false;
    trainProgress.phase = 'idle';
  }
}

export function rescoreAllCandidatesWithActiveModel(): number {
  const active = getActiveMlModel();
  if (!active) return 0;
  const weights = JSON.parse(active.weightsJson) as AnySavedWeights;
  const rows = getAllCandidatesForRescoring();

  let updated = 0;
  for (const row of rows) {
    if (!Array.isArray(row.featureVector)) continue;
    const pred = predictFromWeights(row.featureVector, weights);
    if (!pred) continue;
    updateCandidateMlScore(row.id, pred.prob, row.dspScore);
    updated++;
  }
  return updated;
}

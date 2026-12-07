import {
  getActiveMlModel,
  getAllCandidatesForRescoring,
  listMlTrainingSamples,
  saveTrainedMlModel,
  updateCandidateMlScore,
} from './db.ts';
import { ML_FEATURE_NAMES } from './dspEngine.ts';
import type { MlModelMetrics, MlModelRecord, MlTrainingSampleRecord } from '../shared/types.ts';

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
    const z = ((raw[i] ?? 0) - m) / (std[i] > 1e-6 ? std[i] : 1);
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
  const n = Math.max(1, samples.length);

  for (const s of samples) {
    for (let i = 0; i < inputDim; i++) {
      mean[i] += s.features[i] ?? 0;
    }
  }
  for (let i = 0; i < inputDim; i++) {
    mean[i] /= n;
  }
  for (const s of samples) {
    for (let i = 0; i < inputDim; i++) {
      const d = (s.features[i] ?? 0) - mean[i];
      std[i] += d * d;
    }
  }
  for (let i = 0; i < inputDim; i++) {
    std[i] = Math.sqrt(std[i] / n);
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
  if (featureVector.length !== weights.inputDim) return null;

  if (isEnsembleWeights(weights)) {
    if (weights.members.length === 0) return null;
    const probs: number[] = [];
    for (const member of weights.members) {
      const xNorm = normalizeFeatures(featureVector, member.mean, member.std);
      const { prob } = forwardSingle(xNorm, member, weights.inputDim, weights.h1Dim, weights.h2Dim);
      probs.push(prob);
    }
    const meanProb = probs.reduce((acc, v) => acc + v, 0) / probs.length;
    const variance = probs.reduce((acc, v) => acc + (v - meanProb) ** 2, 0) / probs.length;
    return { prob: meanProb, uncertainty: Math.sqrt(variance) };
  }

  const xNorm = normalizeFeatures(featureVector, weights.mean, weights.std);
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

function cloneWeights(w: {
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];
  w3: number[];
  b3: number;
}) {
  return {
    w1: w.w1.map((row) => [...row]),
    b1: [...w.b1],
    w2: w.w2.map((row) => [...row]),
    b2: [...w.b2],
    w3: [...w.w3],
    b3: w.b3,
  };
}

interface SingleMemberTrainResult {
  member: EnsembleMemberWeights;
  epochLosses: Array<{ epoch: number; trainLoss: number; valLoss: number }>;
  valPredictions: number[];
}

function trainSingleMember(params: {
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
}): SingleMemberTrainResult {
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
  } = params;

  const { mean, std } = computeStandardization(trainSamples, inputDim);
  const rng = mulberry32(seed);

  // He initialization for LeakyReLU layers
  const w = {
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

  // Label smoothing prevents logit overconfidence on noisy sparse Gaia light curves
  const labelSmooth = 0.04;
  const featureJitterSigma = 0.03;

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
  const batchSize = Math.min(8, Math.max(4, Math.floor(trainData.length / 4)));
  const p1 = dropoutRate;
  const p2 = Number((dropoutRate * 0.6).toFixed(3));

  let step = 0;
  let bestValLoss = Number.POSITIVE_INFINITY;
  let bestEpoch = 1;
  let bestSnapshot = cloneWeights(w);
  let epochsWithoutImprove = 0;
  const patience = Math.max(18, Math.floor(epochs * 0.3));
  const recordSet = new Set(sampleEpochs);
  const epochLosses: Array<{ epoch: number; trainLoss: number; valLoss: number }> = [];

  for (let epoch = 1; epoch <= epochs; epoch++) {
    // Cosine learning rate decay down to 10% of baseLr
    const progress = (epoch - 1) / Math.max(1, epochs - 1);
    const lr = baseLr * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * progress)));

    // Deterministic Fisher-Yates shuffle
    const order = trainData.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (let start = 0; start < order.length; start += batchSize) {
      const end = Math.min(order.length, start + batchSize);
      const curBatchLen = end - start;

      const gw1 = Array.from({ length: h1Dim }, () => new Array<number>(inputDim).fill(0));
      const gb1 = new Array<number>(h1Dim).fill(0);
      const gw2 = Array.from({ length: h2Dim }, () => new Array<number>(h1Dim).fill(0));
      const gb2 = new Array<number>(h2Dim).fill(0);
      const gw3 = new Array<number>(h2Dim).fill(0);
      let gb3 = 0;

      for (let b = start; b < end; b++) {
        const sample = trainData[order[b]];
        // Physics-aware feature noise augmentation simulating Gaia photometric/astrometric uncertainty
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
        const dA2 = new Array<number>(h2Dim);

        for (let k = 0; k < h2Dim; k++) {
          dA2[k] = dLogit * w.w3[k];
          gw3[k] += dLogit * a2[k];
        }
        gb3 += dLogit;

        const dA1 = new Array<number>(h1Dim).fill(0);
        for (let k = 0; k < h2Dim; k++) {
          const dZ2 = dA2[k] * mask2[k] * leakyReluDeriv(z2[k]);
          for (let j = 0; j < h1Dim; j++) {
            dA1[j] += dZ2 * w.w2[k][j];
            gw2[k][j] += dZ2 * a1[j];
          }
          gb2[k] += dZ2;
        }

        for (let j = 0; j < h1Dim; j++) {
          const dZ1 = dA1[j] * mask1[j] * leakyReluDeriv(z1[j]);
          for (let i = 0; i < inputDim; i++) {
            gw1[j][i] += dZ1 * xAug[i];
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
      epochLosses.push({
        epoch,
        trainLoss: computeBce(trainData),
        valLoss,
      });
    }

    if (epochsWithoutImprove >= patience && epoch >= Math.min(35, epochs)) {
      // Pad remaining sampled epochs cleanly with final restored loss for uniform averaging
      const finalTrain = computeBce(trainData);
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

function computeRocAuc(scores: Array<{ prob: number; y: number }>): number {
  const pos = scores.filter((s) => s.y === 1);
  const neg = scores.filter((s) => s.y === 0);
  if (pos.length === 0 || neg.length === 0) return 0.5;

  // Exact Mann-Whitney U / Wilcoxon rank-sum formulation of ROC-AUC
  let wins = 0;
  for (const p of pos) {
    for (const n of neg) {
      if (p.prob > n.prob) wins += 1;
      else if (p.prob === n.prob) wins += 0.5;
    }
  }
  return wins / (pos.length * neg.length);
}

function buildStratifiedFolds(
  samples: MlTrainingSampleRecord[],
  kFolds: number,
  seed: number
): MlTrainingSampleRecord[][] {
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

  // Stratify not only by binary label, but also group by subCategory so eclipsing binaries,
  // variable decoys, compact objects, and transiting planets are evenly spread across every fold!
  const bySub = new Map<string, MlTrainingSampleRecord[]>();
  for (const s of samples) {
    const key = `${s.label}:${s.subCategory}`;
    const bucket = bySub.get(key) ?? [];
    bucket.push(s);
    bySub.set(key, bucket);
  }

  const folds: MlTrainingSampleRecord[][] = Array.from({ length: kFolds }, () => []);
  let cursor = 0;
  for (const bucket of bySub.values()) {
    for (const item of shuffle(bucket)) {
      folds[cursor % kFolds].push(item);
      cursor++;
    }
  }
  return folds;
}

export function trainNeuralClassifier(params: {
  name?: string;
  epochs?: number;
  learningRate?: number;
  ensembleSize?: number;
  dropoutRate?: number;
}): MlModelRecord {
  const samples = listMlTrainingSamples();
  if (samples.length < 6) {
    throw new Error(
      'At least 6 labeled Gaia samples (positives and negatives) are required before training. Click "Seed Expanded Gaia Dataset" first.'
    );
  }

  const posCount = samples.filter((s) => s.label === 'planet_or_exotic').length;
  const negCount = samples.length - posCount;
  if (posCount < 2 || negCount < 2) {
    throw new Error(
      'Training dataset requires at least 2 positive (planet/compact binary) and 2 negative (EB/variable/quiet star) examples.'
    );
  }

  // Guard against training on stars whose light curve never downloaded. When the Gaia
  // DataLink download fails, every photometric feature is exactly zero for every star, so the
  // network can only learn from a handful of astrometric columns and the model is useless.
  // (Feature 0 = BLS SNR, 6 = Lomb-Scargle power, 7 = aperiodic dip score.)
  const lacksLightCurve = (s: MlTrainingSampleRecord) =>
    (s.features[0] ?? 0) === 0 && (s.features[6] ?? 0) === 0 && (s.features[7] ?? 0) === 0;
  const emptyCount = samples.filter(lacksLightCurve).length;
  if (emptyCount / samples.length >= 0.75) {
    throw new Error(
      `${emptyCount} of ${samples.length} training stars have no Gaia light curve, so the model would have nothing to learn from. ` +
        'This usually means the Gaia DataLink download failed (check the server console for "[gaia-datalink]" warnings). ' +
        'Click "Seed Expanded Gaia Dataset" again after updating, then retrain.'
    );
  }

  // Research-tuned compact bottleneck MLP architecture for sparse Gaia DR3 tabular features:
  // Fewer weights per network (24 -> 12 -> 6 -> 1) + Bagged Ensemble + AdamW + Dropout + Early Stopping
  const inputDim = ML_FEATURE_NAMES.length;
  const h1Dim = 12;
  const h2Dim = 6;
  const epochs = Math.min(Math.max(Math.round(params.epochs ?? 110), 20), 400);
  const lr = Math.min(Math.max(params.learningRate ?? 0.012, 0.001), 0.15);
  const ensembleSize = Math.min(Math.max(Math.round(params.ensembleSize ?? 5), 3), 7);
  const dropoutRate = Math.min(Math.max(Number(params.dropoutRate ?? 0.25), 0.0), 0.45);
  const weightDecay = 0.012;

  // Determine honest stratified K-fold count (default 5 folds, matching ensembleSize when possible)
  const kFolds = Math.max(2, Math.min(ensembleSize, posCount, negCount));
  const folds = buildStratifiedFolds(samples, kFolds, 42071);

  // Build shared epoch sampling schedule for averaged loss curve
  const stride = Math.max(1, Math.floor(epochs / 25));
  const sampleEpochs: number[] = [];
  for (let ep = 1; ep <= epochs; ep++) {
    if (ep === 1 || ep === epochs || ep % stride === 0) {
      sampleEpochs.push(ep);
    }
  }

  const members: EnsembleMemberWeights[] = [];
  const oofScores: Array<{ prob: number; y: number }> = [];
  const lossAccum = new Map<number, { trainSum: number; valSum: number; count: number }>();

  // Train K-fold stratified out-of-fold models (each becomes a diverse member of the bagged ensemble!)
  for (let foldIdx = 0; foldIdx < kFolds; foldIdx++) {
    const valSamples = folds[foldIdx];
    const trainSamples = folds.flatMap((f, idx) => (idx === foldIdx ? [] : f));

    const result = trainSingleMember({
      trainSamples,
      valSamples,
      inputDim,
      h1Dim,
      h2Dim,
      epochs,
      baseLr: lr,
      dropoutRate,
      weightDecay,
      seed: 42071 + foldIdx * 997,
      sampleEpochs,
    });

    members.push(result.member);

    for (let i = 0; i < valSamples.length; i++) {
      oofScores.push({
        prob: result.valPredictions[i],
        y: valSamples[i].label === 'planet_or_exotic' ? 1 : 0,
      });
    }

    for (const pt of result.epochLosses) {
      const cur = lossAccum.get(pt.epoch) ?? { trainSum: 0, valSum: 0, count: 0 };
      cur.trainSum += pt.trainLoss;
      cur.valSum += pt.valLoss;
      cur.count += 1;
      lossAccum.set(pt.epoch, cur);
    }
  }

  // If user requested more ensemble members than available folds (e.g. tiny pool with ensembleSize=5),
  // add extra diverse bootstrap-seeded members using stratified 80/20 splits
  for (let extra = kFolds; extra < ensembleSize; extra++) {
    const extraFolds = buildStratifiedFolds(samples, kFolds, 77101 + extra * 1337);
    const valSamples = extraFolds[0];
    const trainSamples = extraFolds.slice(1).flat();
    const result = trainSingleMember({
      trainSamples,
      valSamples,
      inputDim,
      h1Dim,
      h2Dim,
      epochs,
      baseLr: lr,
      dropoutRate,
      weightDecay,
      seed: 77101 + extra * 1337,
      sampleEpochs,
    });
    members.push(result.member);
  }

  // Compute strict Out-of-Fold (OOF) confusion matrix & metrics across EVERY labeled star
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (const item of oofScores) {
    const pred = item.prob >= 0.5 ? 1 : 0;
    if (pred === 1 && item.y === 1) tp++;
    else if (pred === 1 && item.y === 0) fp++;
    else if (pred === 0 && item.y === 0) tn++;
    else fn++;
  }

  const accuracy = (tp + tn) / Math.max(1, oofScores.length);
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const rocAuc = computeRocAuc(oofScores);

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

  // Aggregate L1 input-layer feature importance across all ensemble members
  const rawImportance = ML_FEATURE_NAMES.map((name, i) => {
    let mag = 0;
    for (const m of members) {
      for (let j = 0; j < h1Dim; j++) {
        mag += Math.abs(m.w1[j][i]);
      }
    }
    return { name, weight: mag / Math.max(1, members.length) };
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
    members,
  };

  const metrics: MlModelMetrics = {
    accuracy: Number(accuracy.toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1: Number(f1.toFixed(4)),
    rocAuc: Number(rocAuc.toFixed(4)),
    cvFolds: kFolds,
    ensembleSize: members.length,
    dropoutRate,
    evaluationMethod: `${kFolds}-Fold Stratified Out-of-Fold CV`,
    truePositives: tp,
    falsePositives: fp,
    trueNegatives: tn,
    falseNegatives: fn,
    lossHistory,
    featureImportance,
  };

  return saveTrainedMlModel({
    name: params.name?.trim() || `Gaia-Ensemble-MLP-${new Date().toISOString().slice(0, 10)}`,
    architecture: `${members.length}x Bagged MLP (${inputDim}→${h1Dim}→${h2Dim}→1 · AdamW · Dropout ${Math.round(dropoutRate * 100)}%)`,
    sampleCount: samples.length,
    epochs,
    learningRate: lr,
    weightsJson: JSON.stringify(weightsPayload),
    metrics,
  });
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

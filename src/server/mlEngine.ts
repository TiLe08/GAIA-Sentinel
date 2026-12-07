import {
  getActiveMlModel,
  getAllCandidatesForRescoring,
  listMlTrainingSamples,
  saveTrainedMlModel,
  updateCandidateMlScore,
} from './db.ts';
import { ML_FEATURE_NAMES } from './dspEngine.ts';
import type { MlModelMetrics, MlModelRecord } from '../shared/types.ts';

interface SerializedMlpWeights {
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

function relu(x: number): number {
  return x > 0 ? x : 0.01 * x; // LeakyReLU prevents dead neurons on small astronomy datasets
}

function reluDeriv(x: number): number {
  return x > 0 ? 1 : 0.01;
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

function forwardPass(xNorm: number[], weights: SerializedMlpWeights): {
  z1: number[];
  a1: number[];
  z2: number[];
  a2: number[];
  prob: number;
} {
  const z1 = new Array<number>(weights.h1Dim);
  const a1 = new Array<number>(weights.h1Dim);
  for (let j = 0; j < weights.h1Dim; j++) {
    let sum = weights.b1[j];
    const row = weights.w1[j];
    for (let i = 0; i < weights.inputDim; i++) {
      sum += row[i] * (xNorm[i] ?? 0);
    }
    z1[j] = sum;
    a1[j] = relu(sum);
  }

  const z2 = new Array<number>(weights.h2Dim);
  const a2 = new Array<number>(weights.h2Dim);
  for (let k = 0; k < weights.h2Dim; k++) {
    let sum = weights.b2[k];
    const row = weights.w2[k];
    for (let j = 0; j < weights.h1Dim; j++) {
      sum += row[j] * a1[j];
    }
    z2[k] = sum;
    a2[k] = relu(sum);
  }

  let logit = weights.b3;
  for (let k = 0; k < weights.h2Dim; k++) {
    logit += weights.w3[k] * a2[k];
  }
  return { z1, a1, z2, a2, prob: sigmoid(logit) };
}

function normalizeFeatures(raw: number[], mean: number[], std: number[]): number[] {
  return mean.map((m, i) => ((raw[i] ?? 0) - m) / (std[i] > 1e-6 ? std[i] : 1));
}

export function predictWithActiveModel(featureVector: number[]): number | null {
  const active = getActiveMlModel();
  if (!active) return null;
  try {
    const weights = JSON.parse(active.weightsJson) as SerializedMlpWeights;
    const xNorm = normalizeFeatures(featureVector, weights.mean, weights.std);
    const { prob } = forwardPass(xNorm, weights);
    return Number(prob.toFixed(4));
  } catch {
    return null;
  }
}

export function trainNeuralClassifier(params: {
  name?: string;
  epochs?: number;
  learningRate?: number;
}): MlModelRecord {
  const samples = listMlTrainingSamples();
  if (samples.length < 6) {
    throw new Error(
      'At least 6 labeled Gaia samples (positives and negatives) are required before training. Click "Seed Labeled Dataset" first.'
    );
  }

  const posCount = samples.filter((s) => s.label === 'planet_or_exotic').length;
  const negCount = samples.length - posCount;
  if (posCount < 2 || negCount < 2) {
    throw new Error(
      'Training dataset requires at least 2 positive (planet/compact binary) and 2 negative (EB/quiet star) examples.'
    );
  }

  const inputDim = ML_FEATURE_NAMES.length;
  const h1Dim = 16;
  const h2Dim = 8;
  const epochs = Math.min(Math.max(Math.round(params.epochs ?? 80), 10), 400);
  const lr = Math.min(Math.max(params.learningRate ?? 0.025, 0.001), 0.2);
  const l2 = 0.002;

  // Deterministic stratified 80/20 split
  const positives = samples.filter((s) => s.label === 'planet_or_exotic');
  const negatives = samples.filter((s) => s.label !== 'planet_or_exotic');

  const valPosCount = Math.max(1, Math.floor(positives.length * 0.2));
  const valNegCount = Math.max(1, Math.floor(negatives.length * 0.2));

  const valSet = [...positives.slice(0, valPosCount), ...negatives.slice(0, valNegCount)];
  const trainSet = [...positives.slice(valPosCount), ...negatives.slice(valNegCount)];

  // Compute feature standardization strictly from trainSet
  const mean = new Array<number>(inputDim).fill(0);
  const std = new Array<number>(inputDim).fill(1);
  for (const s of trainSet) {
    for (let i = 0; i < inputDim; i++) {
      mean[i] += s.features[i] ?? 0;
    }
  }
  for (let i = 0; i < inputDim; i++) {
    mean[i] /= trainSet.length;
  }
  for (const s of trainSet) {
    for (let i = 0; i < inputDim; i++) {
      const d = (s.features[i] ?? 0) - mean[i];
      std[i] += d * d;
    }
  }
  for (let i = 0; i < inputDim; i++) {
    std[i] = Math.sqrt(std[i] / Math.max(1, trainSet.length));
    if (std[i] < 1e-5) std[i] = 1;
  }

  const rng = mulberry32(42071);
  const randn = () => (rng() + rng() + rng() - 1.5) * 0.8;

  const weights: SerializedMlpWeights = {
    inputDim,
    h1Dim,
    h2Dim,
    mean,
    std,
    w1: Array.from({ length: h1Dim }, () =>
      Array.from({ length: inputDim }, () => randn() * Math.sqrt(2 / inputDim))
    ),
    b1: new Array<number>(h1Dim).fill(0.01),
    w2: Array.from({ length: h2Dim }, () =>
      Array.from({ length: h1Dim }, () => randn() * Math.sqrt(2 / h1Dim))
    ),
    b2: new Array<number>(h2Dim).fill(0.01),
    w3: Array.from({ length: h2Dim }, () => randn() * Math.sqrt(2 / h2Dim)),
    b3: 0,
  };

  const trainData = trainSet.map((s) => ({
    x: normalizeFeatures(s.features, mean, std),
    y: s.label === 'planet_or_exotic' ? 1 : 0,
  }));
  const valData = valSet.map((s) => ({
    x: normalizeFeatures(s.features, mean, std),
    y: s.label === 'planet_or_exotic' ? 1 : 0,
  }));

  const lossHistory: Array<{ epoch: number; trainLoss: number; valLoss: number }> = [];

  const computeBce = (dataset: Array<{ x: number[]; y: number }>): number => {
    let total = 0;
    for (const item of dataset) {
      const { prob } = forwardPass(item.x, weights);
      const p = Math.min(1 - 1e-7, Math.max(1e-7, prob));
      total += -(item.y * Math.log(p) + (1 - item.y) * Math.log(1 - p));
    }
    return total / Math.max(1, dataset.length);
  };

  for (let epoch = 1; epoch <= epochs; epoch++) {
    // Shuffle train indices deterministically each epoch
    const order = trainData.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (const idx of order) {
      const { x, y } = trainData[idx];
      const { z1, a1, z2, a2, prob } = forwardPass(x, weights);

      const dLogit = prob - y; // BCE + Sigmoid derivative

      const dA2 = new Array<number>(h2Dim);
      for (let k = 0; k < h2Dim; k++) {
        dA2[k] = dLogit * weights.w3[k];
        weights.w3[k] -= lr * (dLogit * a2[k] + l2 * weights.w3[k]);
      }
      weights.b3 -= lr * dLogit;

      const dZ2 = new Array<number>(h2Dim);
      const dA1 = new Array<number>(h1Dim).fill(0);
      for (let k = 0; k < h2Dim; k++) {
        dZ2[k] = dA2[k] * reluDeriv(z2[k]);
        for (let j = 0; j < h1Dim; j++) {
          dA1[j] += dZ2[k] * weights.w2[k][j];
          weights.w2[k][j] -= lr * (dZ2[k] * a1[j] + l2 * weights.w2[k][j]);
        }
        weights.b2[k] -= lr * dZ2[k];
      }

      for (let j = 0; j < h1Dim; j++) {
        const dZ1 = dA1[j] * reluDeriv(z1[j]);
        for (let i = 0; i < inputDim; i++) {
          weights.w1[j][i] -= lr * (dZ1 * x[i] + l2 * weights.w1[j][i]);
        }
        weights.b1[j] -= lr * dZ1;
      }
    }

    if (epoch === 1 || epoch === epochs || epoch % Math.max(1, Math.floor(epochs / 25)) === 0) {
      lossHistory.push({
        epoch,
        trainLoss: Number(computeBce(trainData).toFixed(4)),
        valLoss: Number(computeBce(valData).toFixed(4)),
      });
    }
  }

  // Evaluate metrics on full labeled pool + validation holdout
  const evalSet = valData.length >= 4 ? valData : [...trainData, ...valData];
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (const item of evalSet) {
    const { prob } = forwardPass(item.x, weights);
    const pred = prob >= 0.5 ? 1 : 0;
    if (pred === 1 && item.y === 1) tp++;
    else if (pred === 1 && item.y === 0) fp++;
    else if (pred === 0 && item.y === 0) tn++;
    else fn++;
  }

  const accuracy = (tp + tn) / Math.max(1, evalSet.length);
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  // Feature importance from L1 norm of input-layer weights
  const rawImportance = ML_FEATURE_NAMES.map((name, i) => {
    let mag = 0;
    for (let j = 0; j < h1Dim; j++) {
      mag += Math.abs(weights.w1[j][i]);
    }
    return { name, weight: mag };
  });
  const maxImp = Math.max(...rawImportance.map((r) => r.weight), 1e-6);
  const featureImportance = rawImportance
    .map((r) => ({ name: r.name, weight: Number((r.weight / maxImp).toFixed(3)) }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 10);

  const metrics: MlModelMetrics = {
    accuracy: Number(accuracy.toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1: Number(f1.toFixed(4)),
    truePositives: tp,
    falsePositives: fp,
    trueNegatives: tn,
    falseNegatives: fn,
    lossHistory,
    featureImportance,
  };

  return saveTrainedMlModel({
    name: params.name?.trim() || `Gaia-MLP-${new Date().toISOString().slice(0, 10)}`,
    architecture: `${inputDim} -> ${h1Dim} (LeakyReLU) -> ${h2Dim} (LeakyReLU) -> 1 (Sigmoid)`,
    sampleCount: samples.length,
    epochs,
    learningRate: lr,
    weightsJson: JSON.stringify(weights),
    metrics,
  });
}

export function rescoreAllCandidatesWithActiveModel(): number {
  const active = getActiveMlModel();
  if (!active) return 0;
  const weights = JSON.parse(active.weightsJson) as SerializedMlpWeights;
  const rows = getAllCandidatesForRescoring();

  let updated = 0;
  for (const row of rows) {
    if (!Array.isArray(row.featureVector) || row.featureVector.length !== weights.inputDim) continue;
    const xNorm = normalizeFeatures(row.featureVector, weights.mean, weights.std);
    const { prob } = forwardPass(xNorm, weights);
    updateCandidateMlScore(row.id, prob, row.dspScore);
    updated++;
  }
  return updated;
}

import { api } from './api.ts';
import type { MlModelMetrics, MlModelRecord, MlTrainProgress, MlTrainingSampleRecord } from '../shared/types.ts';

// Minimal self-contained WebGPU ambient interfaces so builds never depend on @webgpu/types
interface WebGpuAdapterInfo {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

interface WebGpuAdapter {
  info?: WebGpuAdapterInfo;
  requestAdapterInfo?: () => Promise<WebGpuAdapterInfo>;
  requestDevice: () => Promise<WebGpuDevice>;
}

interface WebGpuBuffer {
  mapAsync: (mode: number) => Promise<void>;
  getMappedRange: () => ArrayBuffer;
  unmap: () => void;
  destroy: () => void;
}

interface WebGpuCommandEncoder {
  beginComputePass: () => {
    setPipeline: (p: unknown) => void;
    setBindGroup: (idx: number, bg: unknown) => void;
    dispatchWorkgroups: (x: number, y?: number, z?: number) => void;
    end: () => void;
  };
  copyBufferToBuffer: (
    src: WebGpuBuffer,
    srcOffset: number,
    dst: WebGpuBuffer,
    dstOffset: number,
    size: number
  ) => void;
  finish: () => unknown;
}

interface WebGpuDevice {
  createShaderModule: (desc: { code: string }) => unknown;
  createBindGroupLayout: (desc: {
    entries: Array<{
      binding: number;
      visibility: number;
      buffer: { type: 'uniform' | 'storage' | 'read-only-storage' };
    }>;
  }) => unknown;
  createPipelineLayout: (desc: { bindGroupLayouts: unknown[] }) => unknown;
  createComputePipeline: (desc: {
    layout: unknown;
    compute: { module: unknown; entryPoint: string };
  }) => { getBindGroupLayout: (idx: number) => unknown };
  createBuffer: (desc: { size: number; usage: number; mappedAtCreation?: boolean }) => WebGpuBuffer;
  createBindGroup: (desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: WebGpuBuffer } }>;
  }) => unknown;
  createCommandEncoder: () => WebGpuCommandEncoder;
  pushErrorScope?: (filter: 'validation' | 'out-of-memory' | 'internal') => void;
  popErrorScope?: () => Promise<{ message?: string } | null>;
  queue: {
    writeBuffer: (buf: WebGpuBuffer, offset: number, data: ArrayBufferView) => void;
    submit: (cmds: unknown[]) => void;
    onSubmittedWorkDone: () => Promise<void>;
  };
  destroy?: () => void;
}

interface WebGpuNavigator {
  gpu?: {
    requestAdapter: (opts?: { powerPreference?: 'high-performance' | 'low-power' }) => Promise<WebGpuAdapter | null>;
  };
}

const GPUBufferUsage = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};
const GPUMapMode = { READ: 0x0001 };
const GPUShaderStage = { COMPUTE: 0x0004 };

export interface GpuHardwareInfo {
  available: boolean;
  label: string;
  vendor: string;
  architecture: string;
}

let cachedGpuInfo: GpuHardwareInfo | null = null;
let cachedDevice: WebGpuDevice | null = null;

export async function detectWebGpuHardware(): Promise<GpuHardwareInfo> {
  if (cachedGpuInfo) return cachedGpuInfo;
  const nav = navigator as unknown as WebGpuNavigator;
  if (!nav.gpu) {
    cachedGpuInfo = {
      available: false,
      label: 'WebGPU unavailable in this browser (using Server CPU engine)',
      vendor: 'cpu',
      architecture: 'none',
    };
    return cachedGpuInfo;
  }
  try {
    const adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      cachedGpuInfo = {
        available: false,
        label: 'No high-performance WebGPU adapter detected',
        vendor: 'cpu',
        architecture: 'none',
      };
      return cachedGpuInfo;
    }
    const info: WebGpuAdapterInfo =
      adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
    const rawDesc = [info.description, info.device, info.vendor, info.architecture]
      .filter((s) => typeof s === 'string' && s.trim().length > 0)
      .join(' · ');
    cachedGpuInfo = {
      available: true,
      label: rawDesc ? `WebGPU GPU · ${rawDesc}` : 'WebGPU High-Performance GPU Ready',
      vendor: info.vendor ?? 'gpu',
      architecture: info.architecture ?? 'unknown',
    };
    return cachedGpuInfo;
  } catch {
    cachedGpuInfo = {
      available: false,
      label: 'WebGPU initialization blocked (using Server CPU engine)',
      vendor: 'cpu',
      architecture: 'none',
    };
    return cachedGpuInfo;
  }
}

async function getGpuDevice(): Promise<WebGpuDevice> {
  if (cachedDevice) return cachedDevice;
  const nav = navigator as unknown as WebGpuNavigator;
  if (!nav.gpu) throw new Error('WebGPU is not available in this browser.');
  const adapter = await nav.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU high-performance GPU adapter found.');
  cachedDevice = await adapter.requestDevice();
  return cachedDevice;
}

// --- WGSL Compute Shaders (Forward + Backward per sample in parallel, then Reduce + AdamW per weight in parallel) ---

const WGSL_MLP_SHADERS = /* wgsl */ `
struct TrainParams {
  inputDim: u32,
  h1Dim: u32,
  h2Dim: u32,
  batchLen: u32,
  batchOffset: u32,
  step: u32,
  rngSeed: u32,
  totalParams: u32,
  lr: f32,
  weightDecay: f32,
  dropout1: f32,
  dropout2: f32,
  posWeight: f32,
  negWeight: f32,
  labelSmooth: f32,
  jitterSigma: f32,
};

@group(0) @binding(0) var<uniform> P: TrainParams;
@group(0) @binding(1) var<storage, read> X_train: array<f32>;
@group(0) @binding(2) var<storage, read> Y_train: array<f32>;
@group(0) @binding(3) var<storage, read> OrderBuf: array<u32>;
@group(0) @binding(4) var<storage, read_write> W: array<f32>;
@group(0) @binding(5) var<storage, read_write> M_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> V_buf: array<f32>;
@group(0) @binding(7) var<storage, read_write> BatchX: array<f32>;
@group(0) @binding(8) var<storage, read_write> BatchA1: array<f32>;
@group(0) @binding(9) var<storage, read_write> BatchA2: array<f32>;
@group(0) @binding(10) var<storage, read_write> BatchDZ1: array<f32>;
@group(0) @binding(11) var<storage, read_write> BatchDZ2: array<f32>;
@group(0) @binding(12) var<storage, read_write> BatchDLogit: array<f32>;

fn pcg_hash(input: u32) -> u32 {
  var state = input * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand01(seed: u32) -> f32 {
  return f32(pcg_hash(seed)) / 4294967296.0;
}

fn rand_approx_normal(seed: u32) -> f32 {
  // Fast Irwin-Hall sum of 3 uniforms scaled to ~unit variance (zero trig overhead)
  let u = rand01(seed) + rand01(seed ^ 0x9e3779b9u) + rand01(seed ^ 0x85ebca6bu);
  return (u - 1.5) * 2.0;
}

fn sigmoid_safe(x: f32) -> f32 {
  let c = clamp(x, -25.0, 25.0);
  return 1.0 / (1.0 + exp(-c));
}

@compute @workgroup_size(64)
fn forward_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= P.batchLen) { return; }

  let inDim = P.inputDim;
  let h1 = P.h1Dim;
  let h2 = P.h2Dim;

  let offB1 = h1 * inDim;
  let offW2 = offB1 + h1;
  let offB2 = offW2 + h2 * h1;
  let offW3 = offB2 + h2;
  let offB3 = offW3 + h2;

  let sampleIdx = OrderBuf[P.batchOffset + b];
  let xBase = sampleIdx * inDim;
  let bxBase = b * inDim;
  let a1Base = b * h1;
  let a2Base = b * h2;
  let baseSeed = P.rngSeed ^ (b * 2654435761u);

  // Copy augmented features into batch scratch
  for (var i: u32 = 0u; i < inDim; i = i + 1u) {
    let jitter = rand_approx_normal(baseSeed + i * 17u) * P.jitterSigma;
    BatchX[bxBase + i] = X_train[xBase + i] + jitter;
  }

  let keep1 = max(0.05, 1.0 - P.dropout1);
  let invKeep1 = 1.0 / keep1;
  let keep2 = max(0.05, 1.0 - P.dropout2);
  let invKeep2 = 1.0 / keep2;

  // Layer 1 forward (storing mask*deriv in BatchDZ1 temporarily)
  for (var j: u32 = 0u; j < h1; j = j + 1u) {
    var sum = W[offB1 + j];
    let wRow = j * inDim;
    for (var i: u32 = 0u; i < inDim; i = i + 1u) {
      sum = sum + W[wRow + i] * BatchX[bxBase + i];
    }
    var deriv: f32 = 0.02;
    var act: f32 = sum * 0.02;
    if (sum > 0.0) {
      deriv = 1.0;
      act = sum;
    }
    if (P.dropout1 > 0.0) {
      let r = rand01(baseSeed + 1009u + j * 31u);
      if (r < P.dropout1) {
        act = 0.0;
        deriv = 0.0;
      } else {
        act = act * invKeep1;
        deriv = deriv * invKeep1;
      }
    }
    BatchA1[a1Base + j] = act;
    BatchDZ1[a1Base + j] = deriv;
  }

  // Layer 2 forward
  var logit = W[offB3];
  for (var k: u32 = 0u; k < h2; k = k + 1u) {
    var sum = W[offB2 + k];
    let wRow = offW2 + k * h1;
    for (var j: u32 = 0u; j < h1; j = j + 1u) {
      sum = sum + W[wRow + j] * BatchA1[a1Base + j];
    }
    var deriv: f32 = 0.02;
    var act: f32 = sum * 0.02;
    if (sum > 0.0) {
      deriv = 1.0;
      act = sum;
    }
    if (P.dropout2 > 0.0) {
      let r = rand01(baseSeed + 4099u + k * 53u);
      if (r < P.dropout2) {
        act = 0.0;
        deriv = 0.0;
      } else {
        act = act * invKeep2;
        deriv = deriv * invKeep2;
      }
    }
    BatchA2[a2Base + k] = act;
    BatchDZ2[a2Base + k] = deriv;
    logit = logit + W[offW3 + k] * act;
  }

  let prob = sigmoid_safe(logit);
  let y = Y_train[sampleIdx];
  var ySmooth = P.labelSmooth;
  var sWeight = P.negWeight;
  if (y > 0.5) {
    ySmooth = 1.0 - P.labelSmooth;
    sWeight = P.posWeight;
  }
  let dLogit = (prob - ySmooth) * sWeight;
  BatchDLogit[b] = dLogit;

  // Layer 2 backward
  for (var k: u32 = 0u; k < h2; k = k + 1u) {
    let deriv2 = BatchDZ2[a2Base + k];
    BatchDZ2[a2Base + k] = dLogit * W[offW3 + k] * deriv2;
  }

  // Layer 1 backward
  for (var j: u32 = 0u; j < h1; j = j + 1u) {
    var dA1: f32 = 0.0;
    for (var k: u32 = 0u; k < h2; k = k + 1u) {
      dA1 = dA1 + BatchDZ2[a2Base + k] * W[offW2 + k * h1 + j];
    }
    let deriv1 = BatchDZ1[a1Base + j];
    BatchDZ1[a1Base + j] = dA1 * deriv1;
  }
}

@compute @workgroup_size(64)
fn reduce_and_adamw(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= P.totalParams) { return; }

  let inDim = P.inputDim;
  let h1 = P.h1Dim;
  let h2 = P.h2Dim;
  let offB1 = h1 * inDim;
  let offW2 = offB1 + h1;
  let offB2 = offW2 + h2 * h1;
  let offW3 = offB2 + h2;
  let offB3 = offW3 + h2;

  var grad: f32 = 0.0;
  var applyDecay: bool = false;

  if (p < offB1) {
    // W1[j, i]
    let j = p / inDim;
    let i = p - j * inDim;
    for (var b: u32 = 0u; b < P.batchLen; b = b + 1u) {
      grad = grad + BatchDZ1[b * h1 + j] * BatchX[b * inDim + i];
    }
    applyDecay = true;
  } else if (p < offW2) {
    // b1[j]
    let j = p - offB1;
    for (var b: u32 = 0u; b < P.batchLen; b = b + 1u) {
      grad = grad + BatchDZ1[b * h1 + j];
    }
  } else if (p < offB2) {
    // W2[k, j]
    let rel = p - offW2;
    let k = rel / h1;
    let j = rel - k * h1;
    for (var b: u32 = 0u; b < P.batchLen; b = b + 1u) {
      grad = grad + BatchDZ2[b * h2 + k] * BatchA1[b * h1 + j];
    }
    applyDecay = true;
  } else if (p < offW3) {
    // b2[k]
    let k = p - offB2;
    for (var b: u32 = 0u; b < P.batchLen; b = b + 1u) {
      grad = grad + BatchDZ2[b * h2 + k];
    }
  } else if (p < offB3) {
    // W3[k]
    let k = p - offW3;
    for (var b: u32 = 0u; b < P.batchLen; b = b + 1u) {
      grad = grad + BatchDLogit[b] * BatchA2[b * h2 + k];
    }
    applyDecay = true;
  } else {
    // b3
    for (var b: u32 = 0u; b < P.batchLen; b = b + 1u) {
      grad = grad + BatchDLogit[b];
    }
  }

  let g = clamp(grad / f32(max(1u, P.batchLen)), -5.0, 5.0);
  let beta1: f32 = 0.9;
  let beta2: f32 = 0.999;
  let eps: f32 = 1e-8;
  let stepF = f32(max(1u, P.step));
  let bc1 = 1.0 - pow(beta1, stepF);
  let bc2 = 1.0 - pow(beta2, stepF);

  let mNew = beta1 * M_buf[p] + (1.0 - beta1) * g;
  let vNew = beta2 * V_buf[p] + (1.0 - beta2) * g * g;
  M_buf[p] = mNew;
  V_buf[p] = vNew;

  var wCur = W[p];
  if (applyDecay) {
    wCur = wCur * (1.0 - P.lr * P.weightDecay);
  }
  let mHat = mNew / max(1e-6, bc1);
  let vHat = vNew / max(1e-6, bc2);
  W[p] = wCur - (P.lr * mHat) / (sqrt(max(0.0, vHat)) + eps);
}
`;

// --- Shared Math Helpers (exact parity with src/server/mlEngine.ts) ---

interface MemberWeights {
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
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function hashSourceId32(sourceId: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < sourceId.length; i++) {
    h ^= sourceId.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function computeStandardization(samples: MlTrainingSampleRecord[], inputDim: number) {
  const mean = new Array<number>(inputDim).fill(0);
  const std = new Array<number>(inputDim).fill(0);
  const n = Math.max(1, samples.length);
  for (const s of samples) {
    for (let i = 0; i < inputDim; i++) mean[i] += s.features[i] ?? 0;
  }
  for (let i = 0; i < inputDim; i++) mean[i] /= n;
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

function packFlatDataset(
  samples: MlTrainingSampleRecord[],
  mean: number[],
  std: number[],
  inputDim: number
): { X: Float32Array; Y: Float32Array } {
  const X = new Float32Array(samples.length * inputDim);
  const Y = new Float32Array(samples.length);
  for (let s = 0; s < samples.length; s++) {
    const feat = samples[s].features;
    const base = s * inputDim;
    for (let i = 0; i < inputDim; i++) {
      const z = ((feat[i] ?? 0) - mean[i]) / (std[i] > 1e-6 ? std[i] : 1);
      X[base + i] = Math.max(-6, Math.min(6, z));
    }
    Y[s] = samples[s].label === 'planet_or_exotic' ? 1 : 0;
  }
  return { X, Y };
}

function evalDatasetCpu(
  X: Float32Array,
  Y: Float32Array,
  n: number,
  flatW: Float32Array,
  inputDim: number,
  h1: number,
  h2: number
): { loss: number; probs: Float32Array } {
  const offB1 = h1 * inputDim;
  const offW2 = offB1 + h1;
  const offB2 = offW2 + h2 * h1;
  const offW3 = offB2 + h2;
  const offB3 = offW3 + h2;
  const a1 = new Float32Array(h1);
  const probs = new Float32Array(n);
  let lossSum = 0;

  for (let s = 0; s < n; s++) {
    const xb = s * inputDim;
    for (let j = 0; j < h1; j++) {
      let sum = flatW[offB1 + j];
      const wRow = j * inputDim;
      for (let i = 0; i < inputDim; i++) sum += flatW[wRow + i] * X[xb + i];
      a1[j] = sum > 0 ? sum : 0.02 * sum;
    }
    let logit = flatW[offB3];
    for (let k = 0; k < h2; k++) {
      let sum = flatW[offB2 + k];
      const wRow = offW2 + k * h1;
      for (let j = 0; j < h1; j++) sum += flatW[wRow + j] * a1[j];
      const a2 = sum > 0 ? sum : 0.02 * sum;
      logit += flatW[offW3 + k] * a2;
    }
    const c = Math.max(-25, Math.min(25, logit));
    const p = 1 / (1 + Math.exp(-c));
    probs[s] = p;
    const pc = Math.min(1 - 1e-7, Math.max(1e-7, p));
    const y = Y[s];
    lossSum += -(y * Math.log(pc) + (1 - y) * Math.log(1 - pc));
  }
  return { loss: n > 0 ? lossSum / n : 0, probs };
}

function unpackWeightsToMember(
  flat: Float32Array,
  mean: number[],
  std: number[],
  inputDim: number,
  h1: number,
  h2: number,
  bestValLoss: number,
  bestEpoch: number
): MemberWeights {
  const offB1 = h1 * inputDim;
  const offW2 = offB1 + h1;
  const offB2 = offW2 + h2 * h1;
  const offW3 = offB2 + h2;
  const offB3 = offW3 + h2;

  const w1: number[][] = [];
  for (let j = 0; j < h1; j++) {
    const row: number[] = [];
    for (let i = 0; i < inputDim; i++) row.push(Number(flat[j * inputDim + i].toFixed(6)));
    w1.push(row);
  }
  const b1 = Array.from({ length: h1 }, (_, j) => Number(flat[offB1 + j].toFixed(6)));
  const w2: number[][] = [];
  for (let k = 0; k < h2; k++) {
    const row: number[] = [];
    for (let j = 0; j < h1; j++) row.push(Number(flat[offW2 + k * h1 + j].toFixed(6)));
    w2.push(row);
  }
  const b2 = Array.from({ length: h2 }, (_, k) => Number(flat[offB2 + k].toFixed(6)));
  const w3 = Array.from({ length: h2 }, (_, k) => Number(flat[offW3 + k].toFixed(6)));
  const b3 = Number(flat[offB3].toFixed(6));

  return { mean, std, w1, b1, w2, b2, w3, b3, bestValLoss: Number(bestValLoss.toFixed(4)), bestEpoch };
}

function packMemberToFlat(
  m: MemberWeights,
  newMean: number[],
  newStd: number[],
  inputDim: number,
  h1: number,
  h2: number
): Float32Array {
  const totalParams = h1 * inputDim + h1 + h2 * h1 + h2 + h2 + 1;
  const flat = new Float32Array(totalParams);
  const offB1 = h1 * inputDim;
  const offW2 = offB1 + h1;
  const offB2 = offW2 + h2 * h1;
  const offW3 = offB2 + h2;
  const offB3 = offW3 + h2;

  for (let j = 0; j < h1; j++) {
    let biasShift = 0;
    for (let i = 0; i < inputDim; i++) {
      const oldStd = m.std[i] > 1e-5 ? m.std[i] : 1;
      const oldMean = m.mean[i] ?? 0;
      const ratio = Math.max(0.15, Math.min(6.0, (newStd[i] > 1e-5 ? newStd[i] : 1) / oldStd));
      const delta = Math.max(-4.0, Math.min(4.0, (newMean[i] - oldMean) / oldStd));
      const oldW = m.w1[j]?.[i] ?? 0;
      flat[j * inputDim + i] = oldW * ratio;
      biasShift += oldW * delta;
    }
    flat[offB1 + j] = (m.b1[j] ?? 0) + biasShift;
  }
  for (let k = 0; k < h2; k++) {
    for (let j = 0; j < h1; j++) flat[offW2 + k * h1 + j] = m.w2[k]?.[j] ?? 0;
    flat[offB2 + k] = m.b2[k] ?? 0;
    flat[offW3 + k] = m.w3[k] ?? 0;
  }
  flat[offB3] = m.b3 ?? 0;
  return flat;
}

function initHeFlat(inputDim: number, h1: number, h2: number, seed: number): Float32Array {
  const rng = mulberry32(seed);
  const totalParams = h1 * inputDim + h1 + h2 * h1 + h2 + h2 + 1;
  const flat = new Float32Array(totalParams);
  const offB1 = h1 * inputDim;
  const offW2 = offB1 + h1;
  const offB2 = offW2 + h2 * h1;
  const offW3 = offB2 + h2;
  const offB3 = offW3 + h2;
  const s1 = Math.sqrt(2 / inputDim);
  const s2 = Math.sqrt(2 / h1);
  const s3 = Math.sqrt(2 / h2);

  for (let i = 0; i < offB1; i++) flat[i] = gaussianRand(rng) * s1;
  for (let j = 0; j < h1; j++) flat[offB1 + j] = 0.01;
  for (let i = 0; i < h2 * h1; i++) flat[offW2 + i] = gaussianRand(rng) * s2;
  for (let k = 0; k < h2; k++) flat[offB2 + k] = 0.01;
  for (let k = 0; k < h2; k++) flat[offW3 + k] = gaussianRand(rng) * s3;
  flat[offB3] = 0;
  return flat;
}

function computeRocAucFast(scores: Array<{ prob: number; y: number }>): number {
  let nPos = 0;
  let nNeg = 0;
  for (const s of scores) {
    if (s.y === 1) nPos++;
    else nNeg++;
  }
  if (nPos === 0 || nNeg === 0) return 0.5;
  const sorted = [...scores].sort((a, b) => a.prob - b.prob);
  let rankSum = 0;
  let i = 0;
  while (i < sorted.length) {
    let j = i;
    while (j + 1 < sorted.length && sorted[j + 1].prob === sorted[i].prob) j++;
    const avgRank = (i + j) * 0.5 + 1;
    for (let k = i; k <= j; k++) {
      if (sorted[k].y === 1) rankSum += avgRank;
    }
    i = j + 1;
  }
  return (rankSum - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

function calibrateThreshold(scores: Array<{ prob: number; y: number }>) {
  let bestThreshold = 0.5;
  let bestObj = -1;
  let best = { tp: 0, fp: 0, tn: 0, fn: 0, accuracy: 0, precision: 0, recall: 0, f1: 0 };
  for (let step = 22; step <= 78; step += 2) {
    const t = step / 100;
    let tp = 0;
    let fp = 0;
    let tn = 0;
    let fn = 0;
    for (const s of scores) {
      const p = s.prob >= t ? 1 : 0;
      if (p === 1 && s.y === 1) tp++;
      else if (p === 1 && s.y === 0) fp++;
      else if (p === 0 && s.y === 0) tn++;
      else fn++;
    }
    const accuracy = (tp + tn) / Math.max(1, scores.length);
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const obj = 0.55 * accuracy + 0.45 * f1 - 0.015 * Math.abs(t - 0.5);
    if (obj > bestObj) {
      bestObj = obj;
      bestThreshold = t;
      best = { tp, fp, tn, fn, accuracy, precision, recall, f1 };
    }
  }
  return { threshold: Number(bestThreshold.toFixed(2)), ...best };
}

function selectSubset(samples: MlTrainingSampleRecord[], maxCount: number, seed: number): MlTrainingSampleRecord[] {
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
  const pos = shuffle(samples.filter((s) => s.label === 'planet_or_exotic'));
  const neg = shuffle(samples.filter((s) => s.label !== 'planet_or_exotic'));
  const half = Math.round(maxCount / 2);
  const takePos = pos.slice(0, Math.min(pos.length, half));
  const takeNeg = neg.slice(0, Math.min(neg.length, maxCount - takePos.length));
  return [...takePos, ...takeNeg];
}

// --- Persistent Module-Level WebGPU Training Singleton (survives all React tab switches!) ---

export interface GpuTrainRequest {
  name: string;
  epochs: number;
  trainingRounds: number;
  learningRate: number;
  ensembleSize: number;
  dropoutRate: number;
  maxTrainingSamples: number | null;
  continueFromActiveModel: boolean;
}

class WebGpuTrainingController {
  private listeners = new Set<(p: MlTrainProgress) => void>();
  private progress: MlTrainProgress = {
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

  public subscribe(fn: (p: MlTrainProgress) => void): () => void {
    this.listeners.add(fn);
    fn(this.getProgress());
    return () => {
      this.listeners.delete(fn);
    };
  }

  public getProgress(): MlTrainProgress {
    return {
      ...this.progress,
      elapsedSec:
        this.progress.active && this.progress.startedAtMs > 0
          ? Number(((Date.now() - this.progress.startedAtMs) / 1000).toFixed(1))
          : this.progress.elapsedSec,
    };
  }

  private emit(): void {
    const snap = this.getProgress();
    for (const fn of this.listeners) fn(snap);
  }

  public stop(): MlTrainProgress {
    if (this.progress.active) {
      this.progress.stopRequested = true;
      this.progress.detail = 'Stop requested — saving highest-accuracy GPU checkpoint to SQLite...';
      this.emit();
    }
    return this.getProgress();
  }

  public start(req: GpuTrainRequest, onCompleted?: (model: MlModelRecord) => void): void {
    if (this.progress.active) return;

    this.progress = {
      active: true,
      stopRequested: false,
      phase: 'initializing',
      detail: 'Allocating WebGPU compute pipelines on local GPU...',
      currentRound: 1,
      totalRounds: Math.min(100, Math.max(1, Math.round(req.trainingRounds))),
      currentFold: 0,
      totalFolds: Math.min(7, Math.max(3, Math.round(req.ensembleSize))),
      currentEpoch: 0,
      maxEpochs: Math.min(5000, Math.max(20, Math.round(req.epochs))),
      sampleCount: 0,
      bestAccuracy: null,
      bestRocAuc: null,
      bestF1: null,
      bestRound: null,
      startedAtMs: Date.now(),
      elapsedSec: 0,
      lastError: null,
      lastModel: null,
      lastRescoredCount: 0,
    };
    this.emit();

    void this.runGpuJob(req, onCompleted);
  }

  private async runGpuJob(req: GpuTrainRequest, onCompleted?: (model: MlModelRecord) => void): Promise<void> {
    try {
      const hw = await detectWebGpuHardware();
      if (!hw.available) {
        throw new Error(hw.label);
      }
      const device = await getGpuDevice();

      this.progress.detail = `Loading Gaia DR3 feature matrix into GPU VRAM (${hw.label})...`;
      this.emit();

      const datasetRes = await api.getMlDataset();
      const allSamples = datasetRes.samples;
      const featureNames = datasetRes.featureNames;
      if (allSamples.length < 6) {
        throw new Error('At least 6 labeled Gaia samples are required before GPU training.');
      }

      const cap =
        req.maxTrainingSamples && req.maxTrainingSamples >= 6
          ? Math.min(allSamples.length, req.maxTrainingSamples)
          : allSamples.length;
      const samples = cap < allSamples.length ? selectSubset(allSamples, cap, 31337 + cap) : allSamples;
      const posCount = samples.filter((s) => s.label === 'planet_or_exotic').length;
      const negCount = samples.length - posCount;
      if (posCount < 2 || negCount < 2) {
        throw new Error('GPU training requires at least 2 positive and 2 negative Gaia samples.');
      }

      const inputDim = featureNames.length;
      const parentWeights =
        req.continueFromActiveModel &&
        datasetRes.activeWeights?.version === 2 &&
        datasetRes.activeWeights.inputDim === inputDim
          ? datasetRes.activeWeights
          : null;
      const generation = parentWeights ? (parentWeights.generation ?? 1) + 1 : 1;
      const parentModelName = parentWeights ? datasetRes.activeModelName : null;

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

      const epochs = Math.min(5000, Math.max(20, Math.round(req.epochs)));
      const totalRounds = Math.min(100, Math.max(1, Math.round(req.trainingRounds)));
      const ensembleSize = Math.min(7, Math.max(3, Math.round(req.ensembleSize)));
      const kFolds = Math.max(2, Math.min(ensembleSize, posCount, negCount));
      const dropoutRate = Math.min(0.45, Math.max(0, req.dropoutRate));
      const weightDecay =
        samples.length >= 4000 ? 0.003 : samples.length >= 1000 ? 0.008 : samples.length >= 220 ? 0.02 : 0.04;
      const rawLr = Math.min(0.15, Math.max(0.0002, req.learningRate));
      const effectiveLr = parentWeights ? Math.max(0.0008, rawLr * 0.45) : rawLr;

      this.progress.sampleCount = samples.length;
      this.progress.totalFolds = kFolds;
      this.progress.totalRounds = totalRounds;
      this.progress.maxEpochs = epochs;

      // Truly stratified deterministic K-fold split (balanced by label + subCategory)
      const folds: MlTrainingSampleRecord[][] = Array.from({ length: kFolds }, () => []);
      const stratBuckets = new Map<string, MlTrainingSampleRecord[]>();
      for (const s of samples) {
        const key = `${s.label}:${s.subCategory}`;
        const list = stratBuckets.get(key) ?? [];
        list.push(s);
        stratBuckets.set(key, list);
      }
      let rrFold = 0;
      for (const key of Array.from(stratBuckets.keys()).sort()) {
        const bucket = stratBuckets.get(key)!;
        bucket.sort((a, b) => hashSourceId32(a.sourceId) - hashSourceId32(b.sourceId));
        for (const s of bucket) {
          folds[rrFold % kFolds].push(s);
          rrFold++;
        }
      }

      // Explicit shared bind-group layout covering all 13 shader bindings (0..12).
      // Using layout:'auto' would strip unused bindings per entryPoint and invalidate bind groups!
      device.pushErrorScope?.('validation');
      const bindGroupLayout = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 10, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 11, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 12, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });

      const shaderMod = device.createShaderModule({ code: WGSL_MLP_SHADERS });
      const fbPipeline = device.createComputePipeline({
        layout: pipelineLayout,
        compute: { module: shaderMod, entryPoint: 'forward_backward' },
      });
      const optPipeline = device.createComputePipeline({
        layout: pipelineLayout,
        compute: { module: shaderMod, entryPoint: 'reduce_and_adamw' },
      });
      const pipelineErr = await device.popErrorScope?.();
      if (pipelineErr) {
        throw new Error(`WebGPU pipeline validation failed: ${pipelineErr.message ?? 'unknown GPU error'}`);
      }

      const totalParams = h1Dim * inputDim + h1Dim + h2Dim * h1Dim + h2Dim + h2Dim + 1;
      const batchSize =
        samples.length >= 4000 ? 256 : samples.length >= 1200 ? 128 : samples.length >= 300 ? 64 : 24;
      const evalInterval = Math.max(1, Math.min(8, Math.floor(epochs / 24)));
      const largePool = samples.length >= 1200;
      const labelSmooth = largePool ? 0.015 : samples.length >= 350 ? 0.03 : 0.04;
      const jitterSigma = largePool ? 0.02 : 0.04;

      // Allocate persistent GPU scratch & weight buffers reused across folds/rounds
      const paramsBuf = device.createBuffer({
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const wBuf = device.createBuffer({
        size: totalParams * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      const mBuf = device.createBuffer({
        size: totalParams * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const vBuf = device.createBuffer({
        size: totalParams * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const readbackW = device.createBuffer({
        size: totalParams * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const batchXBuf = device.createBuffer({ size: batchSize * inputDim * 4, usage: GPUBufferUsage.STORAGE });
      const batchA1Buf = device.createBuffer({ size: batchSize * h1Dim * 4, usage: GPUBufferUsage.STORAGE });
      const batchA2Buf = device.createBuffer({ size: batchSize * h2Dim * 4, usage: GPUBufferUsage.STORAGE });
      const batchDZ1Buf = device.createBuffer({ size: batchSize * h1Dim * 4, usage: GPUBufferUsage.STORAGE });
      const batchDZ2Buf = device.createBuffer({ size: batchSize * h2Dim * 4, usage: GPUBufferUsage.STORAGE });
      const batchDLogitBuf = device.createBuffer({ size: batchSize * 4, usage: GPUBufferUsage.STORAGE });

      const zerosParams = new Float32Array(totalParams);
      const u32Params = new Uint32Array(16);
      const f32Params = new Float32Array(u32Params.buffer);

      interface GpuRoundSnap {
        round: number;
        members: MemberWeights[];
        cal: ReturnType<typeof calibrateThreshold>;
        rocAuc: number;
        lossHistory: Array<{ epoch: number; trainLoss: number; valLoss: number }>;
        compositeScore: number;
        roundLr: number;
      }

      let bestSnap: GpuRoundSnap | null = null;
      let initMembers: MemberWeights[] | null = parentWeights ? (parentWeights.members as MemberWeights[]) : null;
      let gpuVerifiedWorking = false;

      try {
        for (let round = 1; round <= totalRounds; round++) {
          if (this.progress.stopRequested && bestSnap) break;

          this.progress.currentRound = round;
          this.progress.phase = 'training';
          const roundLr =
            round === 1 ? effectiveLr : Math.max(0.0004, Number((effectiveLr * Math.pow(0.78, round - 1)).toFixed(5)));

          const members: MemberWeights[] = [];
          const oofScores: Array<{ prob: number; y: number }> = [];
          const lossAccum = new Map<number, { trainSum: number; valSum: number; count: number }>();

          for (let foldIdx = 0; foldIdx < kFolds; foldIdx++) {
            if (this.progress.stopRequested && bestSnap) break;
            this.progress.currentFold = foldIdx + 1;

            const valSamples = folds[foldIdx];
            const trainSamples = folds.flatMap((f, idx) => (idx === foldIdx ? [] : f));
            const { mean, std } = computeStandardization(trainSamples, inputDim);
            const trainFlat = packFlatDataset(trainSamples, mean, std, inputDim);
            const valFlat = packFlatDataset(valSamples, mean, std, inputDim);

            const nTrain = trainSamples.length;
            const nVal = valSamples.length;
            let nPos = 0;
            for (let i = 0; i < nTrain; i++) if (trainFlat.Y[i] > 0.5) nPos++;
            nPos = Math.max(1, nPos);
            const nNeg = Math.max(1, nTrain - nPos);
            const posWeight = nTrain / (2 * nPos);
            const negWeight = nTrain / (2 * nNeg);

            // Upload fold tensors to GPU VRAM
            const xTrainBuf = device.createBuffer({
              size: Math.max(4, trainFlat.X.byteLength),
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            const yTrainBuf = device.createBuffer({
              size: Math.max(4, trainFlat.Y.byteLength),
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            const orderBuf = device.createBuffer({
              size: Math.max(4, nTrain * 4),
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            device.queue.writeBuffer(xTrainBuf, 0, trainFlat.X);
            device.queue.writeBuffer(yTrainBuf, 0, trainFlat.Y);

            const prevMember = initMembers ? initMembers[foldIdx % initMembers.length] : null;
            const startFlatW = prevMember
              ? packMemberToFlat(prevMember, mean, std, inputDim, h1Dim, h2Dim)
              : initHeFlat(inputDim, h1Dim, h2Dim, 42071 + generation * 1009 + round * 7919 + foldIdx * 997);

            device.queue.writeBuffer(wBuf, 0, startFlatW);
            device.queue.writeBuffer(mBuf, 0, zerosParams);
            device.queue.writeBuffer(vBuf, 0, zerosParams);

            const sharedBindGroup = device.createBindGroup({
              layout: bindGroupLayout,
              entries: [
                { binding: 0, resource: { buffer: paramsBuf } },
                { binding: 1, resource: { buffer: xTrainBuf } },
                { binding: 2, resource: { buffer: yTrainBuf } },
                { binding: 3, resource: { buffer: orderBuf } },
                { binding: 4, resource: { buffer: wBuf } },
                { binding: 5, resource: { buffer: mBuf } },
                { binding: 6, resource: { buffer: vBuf } },
                { binding: 7, resource: { buffer: batchXBuf } },
                { binding: 8, resource: { buffer: batchA1Buf } },
                { binding: 9, resource: { buffer: batchA2Buf } },
                { binding: 10, resource: { buffer: batchDZ1Buf } },
                { binding: 11, resource: { buffer: batchDZ2Buf } },
                { binding: 12, resource: { buffer: batchDLogitBuf } },
              ],
            });

            const orderArr = new Uint32Array(nTrain);
            for (let i = 0; i < nTrain; i++) orderArr[i] = i;
            const rng = mulberry32(99173 + round * 4099 + foldIdx * 613);

            let bestW = new Float32Array(startFlatW);
            let bestValLoss = prevMember
              ? evalDatasetCpu(valFlat.X, valFlat.Y, nVal, bestW, inputDim, h1Dim, h2Dim).loss
              : Number.POSITIVE_INFINITY;
            let bestEpoch = prevMember ? 0 : 1;
            let noImprove = 0;
            const patience = Math.max(30, Math.min(200, Math.floor(epochs * 0.34)));
            let step = 0;
            const wgParams = Math.ceil(totalParams / 64);

            try {
              for (let epoch = 1; epoch <= epochs; epoch++) {
                if (this.progress.stopRequested && bestSnap) break;

                const progress = (epoch - 1) / Math.max(1, epochs - 1);
                const lr = roundLr * (0.06 + 0.94 * 0.5 * (1 + Math.cos(Math.PI * progress)));

                // Shuffle indices on CPU (tiny u32 array) and upload
                for (let i = nTrain - 1; i > 0; i--) {
                  const j = Math.floor(rng() * (i + 1));
                  const tmp = orderArr[i];
                  orderArr[i] = orderArr[j];
                  orderArr[j] = tmp;
                }
                device.queue.writeBuffer(orderBuf, 0, orderArr);

                const checkScope = !gpuVerifiedWorking && epoch === 1;
                if (checkScope) device.pushErrorScope?.('validation');

                // Dispatch all mini-batches in this epoch on the GPU
                for (let start = 0; start < nTrain; start += batchSize) {
                  const curLen = Math.min(batchSize, nTrain - start);
                  step++;
                  u32Params[0] = inputDim;
                  u32Params[1] = h1Dim;
                  u32Params[2] = h2Dim;
                  u32Params[3] = curLen;
                  u32Params[4] = start;
                  u32Params[5] = step;
                  u32Params[6] = (round * 1000003 + foldIdx * 9199 + step * 37) >>> 0;
                  u32Params[7] = totalParams;
                  f32Params[8] = lr;
                  f32Params[9] = weightDecay;
                  f32Params[10] = dropoutRate;
                  f32Params[11] = dropoutRate * 0.6;
                  f32Params[12] = posWeight;
                  f32Params[13] = negWeight;
                  f32Params[14] = labelSmooth;
                  f32Params[15] = jitterSigma;

                  device.queue.writeBuffer(paramsBuf, 0, u32Params);
                  const enc = device.createCommandEncoder();
                  const pass = enc.beginComputePass();
                  pass.setPipeline(fbPipeline);
                  pass.setBindGroup(0, sharedBindGroup);
                  pass.dispatchWorkgroups(Math.ceil(curLen / 64));
                  pass.setPipeline(optPipeline);
                  pass.setBindGroup(0, sharedBindGroup);
                  pass.dispatchWorkgroups(wgParams);
                  pass.end();
                  device.queue.submit([enc.finish()]);
                }

                if (checkScope) {
                  const dispatchErr = await device.popErrorScope?.();
                  if (dispatchErr) {
                    throw new Error(`WebGPU compute dispatch failed: ${dispatchErr.message ?? 'validation error'}`);
                  }
                }

                // Read back compact weights (~20 KB) at validation checkpoints so GPU stays saturated
                if (epoch === 1 || epoch === epochs || epoch % evalInterval === 0) {
                  const enc = device.createCommandEncoder();
                  enc.copyBufferToBuffer(wBuf, 0, readbackW, 0, totalParams * 4);
                  device.queue.submit([enc.finish()]);
                  await readbackW.mapAsync(GPUMapMode.READ);
                  const curW = new Float32Array(readbackW.getMappedRange().slice(0));
                  readbackW.unmap();

                  if (!gpuVerifiedWorking) {
                    let maxDelta = 0;
                    for (let p = 0; p < curW.length; p++) {
                      const d = Math.abs(curW[p] - startFlatW[p]);
                      if (d > maxDelta) maxDelta = d;
                    }
                    if (!(maxDelta > 1e-7) || !Number.isFinite(maxDelta)) {
                      throw new Error(
                        'WebGPU shader executed without updating weights (driver drop). Switch Compute Backend to Server CPU or update GPU drivers.'
                      );
                    }
                    gpuVerifiedWorking = true;
                  }

                  const valEval = evalDatasetCpu(valFlat.X, valFlat.Y, nVal, curW, inputDim, h1Dim, h2Dim);
                  const trainSliceN = Math.min(nTrain, 1000);
                  const trainEval = evalDatasetCpu(
                    trainFlat.X,
                    trainFlat.Y,
                    trainSliceN,
                    curW,
                    inputDim,
                    h1Dim,
                    h2Dim
                  );

                  const acc = lossAccum.get(epoch) ?? { trainSum: 0, valSum: 0, count: 0 };
                  acc.trainSum += trainEval.loss;
                  acc.valSum += valEval.loss;
                  acc.count++;
                  lossAccum.set(epoch, acc);

                  if (valEval.loss + 1e-4 < bestValLoss) {
                    bestValLoss = valEval.loss;
                    bestEpoch = epoch;
                    bestW = curW;
                    noImprove = 0;
                  } else {
                    noImprove += evalInterval;
                  }

                  this.progress.currentEpoch = epoch;
                  this.progress.detail = `GPU Round ${round}/${totalRounds} · Fold ${foldIdx + 1}/${kFolds} · Epoch ${epoch}/${epochs} · Val Loss ${valEval.loss.toFixed(3)}${
                    this.progress.bestAccuracy !== null
                      ? ` · Peak OOF ${(this.progress.bestAccuracy * 100).toFixed(2)}% (AUC ${this.progress.bestRocAuc?.toFixed(3)})`
                      : ''
                  }`;
                  this.emit();

                  if (noImprove >= patience && epoch >= Math.min(40, epochs)) {
                    break;
                  }
                }
              }
            } finally {
              xTrainBuf.destroy();
              yTrainBuf.destroy();
              orderBuf.destroy();
            }

            const finalVal = evalDatasetCpu(valFlat.X, valFlat.Y, nVal, bestW, inputDim, h1Dim, h2Dim);
            members.push(
              unpackWeightsToMember(bestW, mean, std, inputDim, h1Dim, h2Dim, bestValLoss, bestEpoch)
            );
            for (let i = 0; i < nVal; i++) {
              oofScores.push({ prob: finalVal.probs[i], y: valFlat.Y[i] > 0.5 ? 1 : 0 });
            }
          }

          if (this.progress.stopRequested && bestSnap && oofScores.length < samples.length) break;

          const cal = calibrateThreshold(oofScores);
          const rocAuc = computeRocAucFast(oofScores);
          const compositeScore = 0.55 * cal.accuracy + 0.30 * rocAuc + 0.15 * cal.f1;
          const lossHistory = Array.from(lossAccum.entries())
            .sort((a, b) => a[0] - b[0])
            .map(([epoch, acc]) => ({
              epoch,
              trainLoss: Number((acc.trainSum / Math.max(1, acc.count)).toFixed(4)),
              valLoss: Number((acc.valSum / Math.max(1, acc.count)).toFixed(4)),
            }));

          if (!bestSnap || compositeScore >= bestSnap.compositeScore) {
            bestSnap = { round, members, cal, rocAuc, lossHistory, compositeScore, roundLr };
            this.progress.bestAccuracy = Number(cal.accuracy.toFixed(4));
            this.progress.bestRocAuc = Number(rocAuc.toFixed(4));
            this.progress.bestF1 = Number(cal.f1.toFixed(4));
            this.progress.bestRound = round;
          }

          initMembers = bestSnap.members;
          this.progress.detail = `GPU Round ${round}/${totalRounds} done · Peak OOF ${(
            bestSnap.cal.accuracy * 100
          ).toFixed(2)}% (AUC ${bestSnap.rocAuc.toFixed(3)}, Best Round #${bestSnap.round})`;
          this.emit();
        }
      } finally {
        paramsBuf.destroy();
        wBuf.destroy();
        mBuf.destroy();
        vBuf.destroy();
        readbackW.destroy();
        batchXBuf.destroy();
        batchA1Buf.destroy();
        batchA2Buf.destroy();
        batchDZ1Buf.destroy();
        batchDZ2Buf.destroy();
        batchDLogitBuf.destroy();
      }

      if (!bestSnap) {
        throw new Error('GPU training stopped before any checkpoint completed.');
      }

      // Compute L1 input feature importance across GPU-trained ensemble
      const rawImp = featureNames.map((fn, i) => {
        let mag = 0;
        for (const m of bestSnap!.members) {
          for (let j = 0; j < h1Dim; j++) mag += Math.abs(m.w1[j][i] ?? 0);
        }
        return { name: fn, weight: mag / Math.max(1, bestSnap!.members.length) };
      });
      const maxImp = Math.max(...rawImp.map((r) => r.weight), 1e-6);
      const featureImportance = rawImp
        .map((r) => ({ name: r.name, weight: Number((r.weight / maxImp).toFixed(3)) }))
        .sort((a, b) => b.weight - a.weight)
        .slice(0, 10);

      const metrics: MlModelMetrics = {
        accuracy: Number(bestSnap.cal.accuracy.toFixed(4)),
        precision: Number(bestSnap.cal.precision.toFixed(4)),
        recall: Number(bestSnap.cal.recall.toFixed(4)),
        f1: Number(bestSnap.cal.f1.toFixed(4)),
        rocAuc: Number(bestSnap.rocAuc.toFixed(4)),
        cvFolds: kFolds,
        ensembleSize: bestSnap.members.length,
        dropoutRate,
        decisionThreshold: bestSnap.cal.threshold,
        trainingMode: parentWeights ? 'continued' : 'fresh',
        parentModelName,
        generation,
        trainingRounds: totalRounds,
        bestRound: bestSnap.round,
        evaluationMethod: `WebGPU ${kFolds}-Fold Stratified OOF CV${totalRounds > 1 ? ` · ${totalRounds} SGDR Rounds` : ''}`,
        truePositives: bestSnap.cal.tp,
        falsePositives: bestSnap.cal.fp,
        trueNegatives: bestSnap.cal.tn,
        falseNegatives: bestSnap.cal.fn,
        lossHistory: bestSnap.lossHistory,
        featureImportance,
      };

      this.progress.phase = 'saving';
      this.progress.detail = 'Persisting WebGPU ensemble weights to SQLite and rescoring candidates...';
      this.emit();

      const weightsPayload = {
        version: 2,
        inputDim,
        h1Dim,
        h2Dim,
        dropoutRate,
        decisionThreshold: bestSnap.cal.threshold,
        generation,
        parentModelName,
        members: bestSnap.members,
      };

      const modeTag = parentWeights ? ` · Gen #${generation}` : '';
      const roundsTag = totalRounds > 1 ? ` · ${totalRounds} Rounds` : '';
      const saved = await api.importGpuTrainedModel({
        name: req.name.trim() || `Gaia-WebGPU-MLP-${new Date().toISOString().slice(0, 10)}`,
        architecture: `${bestSnap.members.length}x WebGPU MLP (${inputDim}→${h1Dim}→${h2Dim}→1 · AdamW · Dropout ${Math.round(dropoutRate * 100)}%${modeTag}${roundsTag})`,
        sampleCount: samples.length,
        epochs: epochs * totalRounds,
        learningRate: bestSnap.roundLr,
        weights: weightsPayload,
        metrics,
      });

      this.progress.lastModel = saved.model;
      this.progress.lastRescoredCount = saved.rescoredCount;
      this.progress.detail = `WebGPU trained "${saved.model.name}" · OOF Accuracy ${(saved.model.metrics.accuracy * 100).toFixed(2)}% · AUC ${(saved.model.metrics.rocAuc ?? 0).toFixed(3)} · Rescored ${saved.rescoredCount} candidates.`;
      onCompleted?.(saved.model);
    } catch (err) {
      this.progress.lastError = err instanceof Error ? err.message : String(err);
      this.progress.detail = `GPU training error: ${this.progress.lastError}`;
    } finally {
      this.progress.elapsedSec =
        this.progress.startedAtMs > 0
          ? Number(((Date.now() - this.progress.startedAtMs) / 1000).toFixed(1))
          : 0;
      this.progress.active = false;
      this.progress.stopRequested = false;
      this.progress.phase = 'idle';
      this.emit();
    }
  }
}

export const webgpuTrainingController = new WebGpuTrainingController();

/**
 * 纯 TS 状态价值头：用冻结的 NN 状态特征预测终局分差。
 *
 * T9.21 的 BC 策略只学了“像人”，没有棋力；价值头的用途是给一手搜索提供
 * 回报估计。它独立于 `NnModel.value`，输入是 `model.forward(..., actions: [])`
 * 返回的 128 维池化状态，输出以行动者视角归一化的终局分差（±40 → ±1）。
 *
 * 训练数据来自已有 BC shard + 对局终局 result，不重跑任何对局；标准化参数
 * 和权重全部写进 JSON，推理端只需一个文件。
 */
import { readFileSync } from 'node:fs';

export const VALUE_HEAD_VERSION = 1 as const;

export interface ValueHeadFile {
  readonly version: typeof VALUE_HEAD_VERSION;
  readonly inputDim: number;
  readonly hiddenDim: number;
  readonly mean: readonly number[];
  readonly std: readonly number[];
  readonly w1: readonly (readonly number[])[];
  readonly b1: readonly number[];
  readonly w2: readonly number[];
  readonly b2: number;
}

export interface ValueHeadSample {
  readonly features: readonly number[];
  /** 以该样本行动者为视角的终局分差，已归一化到 [-1, 1]。 */
  readonly target: number;
}

export interface ValueHeadMetrics {
  readonly samples: number;
  readonly mse: number;
  readonly rmse: number;
  readonly corr: number;
}

export interface ValueHeadTrainOptions {
  readonly hiddenDim?: number;
  readonly epochs?: number;
  readonly batchSize?: number;
  readonly learningRate?: number;
  readonly weightDecay?: number;
  readonly seed?: number;
}

export interface ValueHeadTrainHistory {
  readonly epoch: number;
  readonly train: ValueHeadMetrics;
  readonly val: ValueHeadMetrics;
}

export interface ValueHeadFitResult {
  readonly head: ValueHead;
  readonly history: readonly ValueHeadTrainHistory[];
  readonly bestEpoch: number;
  readonly train: ValueHeadMetrics;
  readonly val: ValueHeadMetrics;
}

function finiteNumber(value: unknown, name: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`value head: ${name} 必须是有限数字`);
  }
  return value;
}

function numberVector(value: unknown, name: string, length: number): number[] {
  if (!Array.isArray(value) || value.length !== length) {
    throw new Error(`value head: ${name} 长度应为 ${length}`);
  }
  return value.map((item, index) => finiteNumber(item, `${name}[${index}]`));
}

function matrix(value: unknown, name: string, rows: number, cols: number): number[][] {
  if (!Array.isArray(value) || value.length !== rows) {
    throw new Error(`value head: ${name} 行数应为 ${rows}`);
  }
  return value.map((row, i) => numberVector(row, `${name}[${i}]`, cols));
}

/** 解析并校验 value-head JSON；额外字段（训练元数据）会被忽略。 */
export function parseValueHeadFile(raw: unknown): ValueHeadFile {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new Error('value head: 文件不是对象');
  }
  const record = raw as Record<string, unknown>;
  if (record['version'] !== VALUE_HEAD_VERSION) {
    throw new Error(`value head: 不支持的 version ${String(record['version'])}`);
  }
  const inputDim = finiteNumber(record['inputDim'], 'inputDim');
  const hiddenDim = finiteNumber(record['hiddenDim'], 'hiddenDim');
  if (!Number.isInteger(inputDim) || inputDim < 1) throw new Error('value head: inputDim 必须是正整数');
  if (!Number.isInteger(hiddenDim) || hiddenDim < 1) throw new Error('value head: hiddenDim 必须是正整数');
  return {
    version: VALUE_HEAD_VERSION,
    inputDim,
    hiddenDim,
    mean: numberVector(record['mean'], 'mean', inputDim),
    std: numberVector(record['std'], 'std', inputDim),
    w1: matrix(record['w1'], 'w1', hiddenDim, inputDim),
    b1: numberVector(record['b1'], 'b1', hiddenDim),
    w2: numberVector(record['w2'], 'w2', hiddenDim),
    b2: finiteNumber(record['b2'], 'b2'),
  };
}

export function loadValueHeadFile(path: string): ValueHeadFile {
  return parseValueHeadFile(JSON.parse(readFileSync(path, 'utf8')) as unknown);
}

/** 已标准化的 128→hidden→1 MLP；tanh 隐藏层，线性输出。 */
export class ValueHead {
  private readonly mean: Float64Array;
  private readonly std: Float64Array;
  private readonly w1: Float64Array[];
  private readonly b1: Float64Array;
  private readonly w2: Float64Array;
  private readonly b2: number;

  constructor(private readonly file: ValueHeadFile) {
    const parsed = parseValueHeadFile(file);
    this.mean = Float64Array.from(parsed.mean);
    this.std = Float64Array.from(parsed.std);
    this.w1 = parsed.w1.map((row) => Float64Array.from(row));
    this.b1 = Float64Array.from(parsed.b1);
    this.w2 = Float64Array.from(parsed.w2);
    this.b2 = parsed.b2;
  }

  get inputDim(): number {
    return this.file.inputDim;
  }

  get hiddenDim(): number {
    return this.file.hiddenDim;
  }

  toFile(): ValueHeadFile {
    return this.file;
  }

  predict(features: readonly number[]): number {
    if (features.length !== this.file.inputDim) {
      throw new Error(
        `value head: 输入维度 ${features.length} != ${this.file.inputDim}`,
      );
    }
    const hidden = new Float64Array(this.file.hiddenDim);
    for (let j = 0; j < this.file.hiddenDim; j += 1) {
      let z = this.b1[j] ?? 0;
      const row = this.w1[j]!;
      for (let i = 0; i < this.file.inputDim; i += 1) {
        const value = Number.isFinite(features[i]) ? features[i]! : 0;
        z += row[i]! * ((value - this.mean[i]!) / this.std[i]!);
      }
      hidden[j] = Math.tanh(z);
    }
    let out = this.b2;
    for (let j = 0; j < this.file.hiddenDim; j += 1) out += this.w2[j]! * hidden[j]!;
    return out;
  }
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle<T>(items: T[], random: () => number): void {
  for (let i = items.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    const swap = items[i]!;
    items[i] = items[j]!;
    items[j] = swap;
  }
}

function metrics(predictions: readonly number[], targets: readonly number[]): ValueHeadMetrics {
  if (predictions.length !== targets.length) throw new Error('value head: 指标样本数不一致');
  const n = targets.length;
  if (n === 0) return { samples: 0, mse: 0, rmse: 0, corr: 0 };
  let sumP = 0;
  let sumY = 0;
  let mse = 0;
  for (let i = 0; i < n; i += 1) {
    const p = predictions[i]!;
    const y = targets[i]!;
    sumP += p;
    sumY += y;
    mse += (p - y) ** 2;
  }
  const meanP = sumP / n;
  const meanY = sumY / n;
  let cov = 0;
  let varP = 0;
  let varY = 0;
  for (let i = 0; i < n; i += 1) {
    const dp = predictions[i]! - meanP;
    const dy = targets[i]! - meanY;
    cov += dp * dy;
    varP += dp * dp;
    varY += dy * dy;
  }
  const corr = varP > 0 && varY > 0 ? cov / Math.sqrt(varP * varY) : 0;
  return { samples: n, mse: mse / n, rmse: Math.sqrt(mse / n), corr };
}

function predictAll(head: ValueHead, samples: readonly ValueHeadSample[]): number[] {
  return samples.map((sample) => head.predict(sample.features));
}

/**
 * 在训练集上拟合标准化 MLP，用验证集选最优 epoch。
 * 目标为回归（MSE），不修改任何底层 NN 权重。
 */
export function fitValueHead(
  trainSamples: readonly ValueHeadSample[],
  valSamples: readonly ValueHeadSample[],
  options: ValueHeadTrainOptions = {},
): ValueHeadFitResult {
  if (trainSamples.length === 0) throw new Error('value head: 训练集为空');
  const inputDim = trainSamples[0]!.features.length;
  if (inputDim < 1) throw new Error('value head: 特征维度必须为正');
  for (const sample of trainSamples) {
    if (sample.features.length !== inputDim) throw new Error('value head: 训练样本特征维度不一致');
    if (!Number.isFinite(sample.target)) throw new Error('value head: target 必须是有限数字');
  }
  for (const sample of valSamples) {
    if (sample.features.length !== inputDim) throw new Error('value head: 验证样本特征维度不一致');
    if (!Number.isFinite(sample.target)) throw new Error('value head: target 必须是有限数字');
  }

  const hiddenDim = options.hiddenDim ?? 64;
  const epochs = options.epochs ?? 12;
  const batchSize = options.batchSize ?? 256;
  const learningRate = options.learningRate ?? 0.001;
  const weightDecay = options.weightDecay ?? 0;
  const seed = options.seed ?? 1;
  if (!Number.isInteger(hiddenDim) || hiddenDim < 1) throw new Error('value head: hiddenDim 必须是正整数');
  if (!Number.isInteger(epochs) || epochs < 1) throw new Error('value head: epochs 必须是正整数');
  if (!Number.isInteger(batchSize) || batchSize < 1) throw new Error('value head: batchSize 必须是正整数');
  if (!(learningRate > 0)) throw new Error('value head: learningRate 必须为正');
  if (weightDecay < 0) throw new Error('value head: weightDecay 不能为负');

  const mean = new Float64Array(inputDim);
  const std = new Float64Array(inputDim);
  for (const sample of trainSamples) {
    for (let i = 0; i < inputDim; i += 1) mean[i] = mean[i]! + sample.features[i]!;
  }
  for (let i = 0; i < inputDim; i += 1) mean[i] = mean[i]! / trainSamples.length;
  for (const sample of trainSamples) {
    for (let i = 0; i < inputDim; i += 1) {
      const d = sample.features[i]! - mean[i]!;
      std[i] = std[i]! + d * d;
    }
  }
  for (let i = 0; i < inputDim; i += 1) {
    std[i] = Math.sqrt(std[i]! / trainSamples.length);
    if (!(std[i]! > 1e-8)) std[i] = 1;
  }
  const normalize = (features: readonly number[]): Float64Array => {
    const out = new Float64Array(inputDim);
    for (let i = 0; i < inputDim; i += 1) out[i] = (features[i]! - mean[i]!) / std[i]!;
    return out;
  };
  const trainX = trainSamples.map((sample) => normalize(sample.features));
  const trainY = Float64Array.from(trainSamples.map((sample) => sample.target));
  const valX = valSamples.map((sample) => normalize(sample.features));
  const valY = Float64Array.from(valSamples.map((sample) => sample.target));

  const random = mulberry32(seed);
  const w1 = Array.from({ length: hiddenDim }, () => {
    const row = new Float64Array(inputDim);
    for (let i = 0; i < inputDim; i += 1) row[i] = (random() * 2 - 1) * Math.sqrt(1 / inputDim);
    return row;
  });
  const b1 = new Float64Array(hiddenDim);
  const w2 = new Float64Array(hiddenDim);
  for (let j = 0; j < hiddenDim; j += 1) w2[j] = (random() * 2 - 1) * Math.sqrt(1 / hiddenDim);
  let b2 = 0;

  const mW1 = Array.from({ length: hiddenDim }, () => new Float64Array(inputDim));
  const vW1 = Array.from({ length: hiddenDim }, () => new Float64Array(inputDim));
  const mB1 = new Float64Array(hiddenDim);
  const vB1 = new Float64Array(hiddenDim);
  const mW2 = new Float64Array(hiddenDim);
  const vW2 = new Float64Array(hiddenDim);
  let mB2 = 0;
  let vB2 = 0;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  let step = 0;

  const forward = (x: Float64Array): { hidden: Float64Array; out: number } => {
    const hidden = new Float64Array(hiddenDim);
    for (let j = 0; j < hiddenDim; j += 1) {
      let z = b1[j]!;
      const row = w1[j]!;
      for (let i = 0; i < inputDim; i += 1) z += row[i]! * x[i]!;
      hidden[j] = Math.tanh(z);
    }
    let out = b2;
    for (let j = 0; j < hiddenDim; j += 1) out += w2[j]! * hidden[j]!;
    return { hidden, out };
  };

  const predictRaw = (x: Float64Array): number => forward(x).out;

  const file = (): ValueHeadFile => ({
    version: VALUE_HEAD_VERSION,
    inputDim,
    hiddenDim,
    mean: Array.from(mean),
    std: Array.from(std),
    w1: w1.map((row) => Array.from(row)),
    b1: Array.from(b1),
    w2: Array.from(w2),
    b2,
  });
  const evaluate = (xs: readonly Float64Array[], ys: Float64Array): ValueHeadMetrics => {
    const preds = xs.map(predictRaw);
    return metrics(preds, Array.from(ys));
  };

  const history: ValueHeadTrainHistory[] = [];
  let bestHead: ValueHead | null = null;
  let bestMse = Number.POSITIVE_INFINITY;
  let bestEpoch = 0;
  let bestTrain: ValueHeadMetrics | null = null;
  let bestVal: ValueHeadMetrics | null = null;
  const order = trainX.map((_, index) => index);

  for (let epoch = 1; epoch <= epochs; epoch += 1) {
    shuffle(order, random);
    for (let start = 0; start < order.length; start += batchSize) {
      const end = Math.min(start + batchSize, order.length);
      const n = end - start;
      const gW1 = Array.from({ length: hiddenDim }, () => new Float64Array(inputDim));
      const gB1 = new Float64Array(hiddenDim);
      const gW2 = new Float64Array(hiddenDim);
      let gB2 = 0;
      for (let index = start; index < end; index += 1) {
        const sampleIndex = order[index]!;
        const x = trainX[sampleIndex]!;
        const y = trainY[sampleIndex]!;
        const { hidden, out } = forward(x);
        const error = 2 * (out - y);
        for (let j = 0; j < hiddenDim; j += 1) {
          gW2[j] = gW2[j]! + error * hidden[j]!;
          const delta = error * w2[j]! * (1 - hidden[j]! * hidden[j]!);
          gB1[j] = gB1[j]! + delta;
          const row = gW1[j]!;
          for (let i = 0; i < inputDim; i += 1) row[i] = row[i]! + delta * x[i]!;
        }
        gB2 += error;
      }
      step += 1;
      const biasCorrection1 = 1 - beta1 ** step;
      const biasCorrection2 = 1 - beta2 ** step;
      const update = (
        param: Float64Array,
        grad: Float64Array,
        m: Float64Array,
        v: Float64Array,
        applyDecay: boolean,
      ): void => {
        for (let i = 0; i < param.length; i += 1) {
          const g = grad[i]! / n + (applyDecay ? weightDecay * param[i]! : 0);
          m[i] = beta1 * m[i]! + (1 - beta1) * g;
          v[i] = beta2 * v[i]! + (1 - beta2) * g * g;
          const mh = m[i]! / biasCorrection1;
          const vh = v[i]! / biasCorrection2;
          param[i] = param[i]! - learningRate * mh / (Math.sqrt(vh) + eps);
        }
      };
      for (let j = 0; j < hiddenDim; j += 1) {
        update(w1[j]!, gW1[j]!, mW1[j]!, vW1[j]!, true);
      }
      update(b1, gB1, mB1, vB1, false);
      update(w2, gW2, mW2, vW2, true);
      // 标量 b2 单独 Adam
      {
        const g = gB2 / n;
        mB2 = beta1 * mB2 + (1 - beta1) * g;
        vB2 = beta2 * vB2 + (1 - beta2) * g * g;
        b2 -= learningRate * (mB2 / biasCorrection1) / (Math.sqrt(vB2 / biasCorrection2) + eps);
      }
    }

    const trainMetrics = evaluate(trainX, trainY);
    const valMetrics = evaluate(valX, valY);
    history.push({ epoch, train: trainMetrics, val: valMetrics });
    if (valMetrics.mse < bestMse) {
      bestMse = valMetrics.mse;
      bestEpoch = epoch;
      bestTrain = trainMetrics;
      bestVal = valMetrics;
      // 只有验证集最优时才序列化，避免保留引用后被后续更新污染。
      bestHead = new ValueHead(file());
    }
  }

  if (!bestHead || !bestTrain || !bestVal) throw new Error('value head: 训练未产生任何 epoch');
  return { head: bestHead, history, bestEpoch, train: bestTrain, val: bestVal };
}

/** 从最终分数计算某座位的归一化目标：与对手均分的差 / 40，截到 ±1。 */
export function valueTargetForScores(scores: ReadonlyMap<number, number>, seat: number): number {
  const own = scores.get(seat);
  if (own === undefined) throw new Error(`value head: 终局缺少座位 ${seat} 的分数`);
  const others = [...scores.entries()].filter(([s]) => s !== seat).map(([, score]) => score);
  if (others.length === 0) throw new Error('value head: 至少需要两个座位');
  const meanOther = others.reduce((sum, score) => sum + score, 0) / others.length;
  return Math.max(-1, Math.min(1, (own - meanOther) / 40));
}

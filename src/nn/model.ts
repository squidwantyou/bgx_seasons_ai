import {
  NN_ACTION_TYPES,
  NN_CARD_DYNAMIC_DIMENSIONS,
  NN_CARD_STATIC_DIMENSIONS,
  NN_CARD_TRIGGERS,
  NN_CARD_TYPES,
  nnCardTable,
  vocabularyIndex,
} from './card-table.js';
import type {
  NnCardRegion,
  NnEncodedAction,
  NnEncodedState,
} from './encoder.js';

/**
 * M1 神经网络模型（架构稿 §4–§6 的 TS 推理实现）。
 *
 * - 输入是 `encoder.ts` 产出的 `NnEncodedState + NnEncodedAction[]`，不读引擎内部状态。
 * - 全部权重是 `{shape, data}` 浮点张量（`data` 按行主序展平），键名与
 *   `tools/nn/model.py` 的 PyTorch `state_dict` 一一对应。
 * - 前向语义与 `scripts/nn_model_ref.py` 的纯 stdlib 参考实现逐行相同，
 *   `test/nn-model.test.ts` 做数值对拍。
 * - 热路径在创建模型时把权重复制进 `Float64Array`，并用复用的 scratch 缓冲区完成
 *   整次前向（不再为每个 token/头分配数组）；算术顺序与参考实现保持一致。
 */

export const NN_MODEL_VERSION = 1 as const;

export const NN_MODEL_TOKEN_DIM = 64 as const;
export const NN_MODEL_HEADS = 4 as const;
export const NN_MODEL_HEAD_DIM = NN_MODEL_TOKEN_DIM / NN_MODEL_HEADS;
export const NN_MODEL_FFN_DIM = 128 as const;
export const NN_MODEL_LAYERS = 2 as const;
export const NN_MODEL_STATE_DIM = 128 as const;
export const NN_MODEL_ACTION_DIM = 96 as const;
export const NN_MODEL_BILINEAR_RANK = 32 as const;
export const NN_MODEL_LAYER_NORM_EPS = 1e-5;

/** token 类型顺序（与 `token_type_emb` 的行一致）。 */
export const NN_MODEL_TOKEN_TYPES = [
  'card',
  'player',
  'global',
  'dice',
  'history',
  'choice',
] as const;

/** 卡牌区域顺序（`region_emb` 前 7 行；第 8 行是非卡 token 的 padding 槽）。 */
export const NN_MODEL_CARD_REGIONS: readonly NnCardRegion[] = [
  'hand',
  'self_played',
  'opp_played',
  'draft_pack',
  'drafted',
  'library',
  'otus',
];
export const NN_MODEL_REGION_PADDING = 7;
export const NN_MODEL_REGION_ROWS = NN_MODEL_CARD_REGIONS.length + 1;

export interface NnTensor {
  shape: number[];
  data: number[];
}

export type NnModelWeights = Record<string, NnTensor>;

export interface NnParamSpec {
  name: string;
  shape: number[];
}

function tensorElements(shape: readonly number[]): number {
  return shape.reduce((product, size) => product * size, 1);
}

function linearSpec(name: string, input: number, output: number): NnParamSpec[] {
  return [
    { name: `${name}.weight`, shape: [output, input] },
    { name: `${name}.bias`, shape: [output] },
  ];
}

/** 完整的参数表（名称/形状）。Python 训练侧与 TS 推理侧共用同一份。 */
export function nnModelParamSpec(): NnParamSpec[] {
  const table = nnCardTable();
  const spec: NnParamSpec[] = [];
  const push = (name: string, ...shape: number[]): void => {
    spec.push({ name, shape });
  };

  const cardRows = table.cards.length + 1;
  const typeRows = NN_CARD_TYPES.length + 1;
  const triggerRows = NN_CARD_TRIGGERS.length + 1;
  const effectRows = table.vocab.effectKeys.length + 1;
  const actionRows = NN_ACTION_TYPES.length + 1;
  const filmRows = 16; // 4 seasons × 4 phases

  push('card_id_emb.weight', cardRows, 24);
  push('card_type_emb.weight', typeRows, 8);
  push('card_timing_emb.weight', triggerRows, 8);
  push('card_effect_emb.weight', effectRows, 16);
  spec.push(...linearSpec('card_static_fc1', 20, 32));
  spec.push(...linearSpec('card_static_fc2', 32, 32));
  spec.push(...linearSpec('card_dynamic_fc1', 16, 32));
  spec.push(...linearSpec('card_dynamic_fc2', 32, 32));
  spec.push(...linearSpec('card_merge', 120, 64));

  spec.push(...linearSpec('player_fc1', 16, 64));
  spec.push(...linearSpec('player_fc2', 64, 64));
  spec.push(...linearSpec('global_fc1', 64, 64));
  spec.push(...linearSpec('global_fc2', 64, 64));
  spec.push(...linearSpec('dice_fc1', 12, 32));
  spec.push(...linearSpec('dice_fc2', 32, 64));
  spec.push(...linearSpec('history_fc1', 16, 32));
  spec.push(...linearSpec('history_fc2', 32, 64));
  spec.push(...linearSpec('choice_fc', 16, 64));

  push('token_type_emb.weight', NN_MODEL_TOKEN_TYPES.length, 64);
  push('region_emb.weight', NN_MODEL_REGION_ROWS, 64);

  for (let layer = 0; layer < NN_MODEL_LAYERS; layer += 1) {
    const prefix = `layers.${layer}`;
    push(`${prefix}.ln1.weight`, 64);
    push(`${prefix}.ln1.bias`, 64);
    spec.push(...linearSpec(`${prefix}.attn.q`, 64, 64));
    spec.push(...linearSpec(`${prefix}.attn.k`, 64, 64));
    spec.push(...linearSpec(`${prefix}.attn.v`, 64, 64));
    spec.push(...linearSpec(`${prefix}.attn.o`, 64, 64));
    push(`${prefix}.ln2.weight`, 64);
    push(`${prefix}.ln2.bias`, 64);
    spec.push(...linearSpec(`${prefix}.ffn.fc1`, 64, NN_MODEL_FFN_DIM));
    spec.push(...linearSpec(`${prefix}.ffn.fc2`, NN_MODEL_FFN_DIM, 64));
    push(`${prefix}.film`, filmRows, 128);
  }

  push('pool.query', 64);
  spec.push(...linearSpec('pool.proj', 192, 128));
  spec.push(...linearSpec('value.fc1', 128, 64));
  spec.push(...linearSpec('value.fc2', 64, 1));

  push('action_type_emb.weight', actionRows, 16);
  spec.push(...linearSpec('action_fc1', 184, NN_MODEL_ACTION_DIM));
  spec.push(...linearSpec('action_fc2', NN_MODEL_ACTION_DIM, NN_MODEL_ACTION_DIM));

  push('score_type_bias', actionRows);
  push('score_ws.weight', NN_MODEL_BILINEAR_RANK, 128);
  push('score_wa.weight', NN_MODEL_BILINEAR_RANK, NN_MODEL_ACTION_DIM);
  spec.push(...linearSpec('score_mlp_fc1', 240, 128));
  spec.push(...linearSpec('score_mlp_fc2', 128, 1));

  spec.push(...linearSpec('aux_delta_fc1', 240, 64));
  spec.push(...linearSpec('aux_delta_fc2', 64, 8));
  spec.push(...linearSpec('aux_score_fc1', 128, 64));
  spec.push(...linearSpec('aux_score_fc2', 64, 5));

  return spec;
}

export function nnModelParameterCount(spec: readonly NnParamSpec[] = nnModelParamSpec()): number {
  return spec.reduce((total, entry) => total + tensorElements(entry.shape), 0);
}

function assertWeights(weights: NnModelWeights): void {
  const spec = nnModelParamSpec();
  for (const entry of spec) {
    const tensor = weights[entry.name];
    if (!tensor) throw new Error(`nn model: missing tensor ${entry.name}`);
    if (
      tensor.shape.length !== entry.shape.length ||
      tensor.shape.some((size, index) => size !== entry.shape[index])
    ) {
      throw new Error(
        `nn model: shape mismatch for ${entry.name}: expected [${entry.shape.join(',')}], got [${tensor.shape.join(',')}]`,
      );
    }
    if (tensor.data.length !== tensorElements(entry.shape)) {
      throw new Error(
        `nn model: data length mismatch for ${entry.name}: expected ${tensorElements(entry.shape)}, got ${tensor.data.length}`,
      );
    }
    for (const value of tensor.data) {
      if (!Number.isFinite(value)) {
        throw new Error(`nn model: non-finite weight in ${entry.name}`);
      }
    }
  }
}

interface CardVocabulary {
  type: number;
  timing: number;
  effect: number;
}

let cachedCardVocabulary: Map<number, CardVocabulary> | null = null;

function cardVocabulary(): Map<number, CardVocabulary> {
  if (cachedCardVocabulary) return cachedCardVocabulary;
  const table = nnCardTable();
  const map = new Map<number, CardVocabulary>();
  for (const card of table.cards) {
    map.set(card.cardIndex, {
      type: vocabularyIndex(NN_CARD_TYPES, card.type),
      timing: vocabularyIndex(NN_CARD_TRIGGERS, card.trigger),
      effect: vocabularyIndex(table.vocab.effectKeys, card.effectKey),
    });
  }
  cachedCardVocabulary = map;
  return map;
}

export interface NnModelContext {
  /** 0..3，对应 `view.seasonIdx`。 */
  seasonIndex: number;
  /** 0..3，对应 `NN_PHASES`（draft/organize/play/ended）。 */
  phaseIndex: number;
}

/** 从 encoder 的全局特征反推 FiLM 上下文（seasonIdx/3、phase one-hot）。 */
export function nnModelContextFromState(state: NnEncodedState): NnModelContext {
  const features = state.globalFeatures;
  const seasonIndex = Math.max(
    0,
    Math.min(3, Math.floor((features[2] ?? 0) * 3 + 0.5)),
  );
  let phaseIndex = 0;
  let best = -Infinity;
  for (let i = 0; i < 4; i += 1) {
    const value = features[8 + i] ?? 0;
    if (value > best) {
      best = value;
      phaseIndex = i;
    } else if (value === best && value > 0) {
      // 保持与 Python 参考实现一致：严格大于才替换。
    }
  }
  return { seasonIndex, phaseIndex };
}

export interface NnModelInput {
  state: NnEncodedState;
  actions: readonly NnEncodedAction[];
  context?: NnModelContext;
}

export interface NnModelOutput {
  /** h_s，128 维。 */
  state: number[];
  value: number;
  scores: number[];
  actionEmbeddings: number[][];
  /** 每条候选的即时 delta 辅助头（8 维，训练用）。 */
  deltas: number[][];
  /** 终局分项辅助头（5 维，训练用）。 */
  terminalScoreParts: number[];
}

export interface NnModel {
  readonly cardPoolHash: string;
  readonly parameterCount: number;
  forward(input: NnModelInput): NnModelOutput;
}

type CompiledWeights = Record<string, Float64Array>;

interface NnScratch {
  tokenCapacity: number;
  tokens: Float64Array;
  norm: Float64Array;
  norm2: Float64Array;
  qkv: Float64Array;
  attention: Float64Array;
  attentionOut: Float64Array;
  scores: Float64Array;
  row: Float64Array;
  a: Float64Array;
  b: Float64Array;
  c: Float64Array;
  ffnHidden: Float64Array;
  refMean: Float64Array;
  refMax: Float64Array;
  state: Float64Array;
  stateProjection: Float64Array;
  actionProjection: Float64Array;
  actionHidden: Float64Array;
  actionOut: Float64Array;
  scoreInput: Float64Array;
  scoreHidden: Float64Array;
  deltaHidden: Float64Array;
  valueHidden: Float64Array;
  terminalHidden: Float64Array;
  attended: Float64Array;
  mean: Float64Array;
  max: Float64Array;
  poolInput: Float64Array;
}

function createScratch(tokenCapacity: number): NnScratch {
  const tokenDims = tokenCapacity * NN_MODEL_TOKEN_DIM;
  return {
    tokenCapacity,
    tokens: new Float64Array(tokenDims),
    norm: new Float64Array(tokenDims),
    norm2: new Float64Array(tokenDims),
    qkv: new Float64Array(tokenDims * 3),
    attention: new Float64Array(tokenDims),
    attentionOut: new Float64Array(tokenDims),
    scores: new Float64Array(tokenCapacity),
    row: new Float64Array(256),
    a: new Float64Array(128),
    b: new Float64Array(128),
    c: new Float64Array(128),
    ffnHidden: new Float64Array(NN_MODEL_FFN_DIM),
    refMean: new Float64Array(NN_MODEL_TOKEN_DIM),
    refMax: new Float64Array(NN_MODEL_TOKEN_DIM),
    state: new Float64Array(NN_MODEL_STATE_DIM),
    stateProjection: new Float64Array(NN_MODEL_BILINEAR_RANK),
    actionProjection: new Float64Array(NN_MODEL_BILINEAR_RANK),
    actionHidden: new Float64Array(NN_MODEL_ACTION_DIM),
    actionOut: new Float64Array(NN_MODEL_ACTION_DIM),
    scoreInput: new Float64Array(240),
    scoreHidden: new Float64Array(128),
    deltaHidden: new Float64Array(64),
    valueHidden: new Float64Array(64),
    terminalHidden: new Float64Array(64),
    attended: new Float64Array(NN_MODEL_TOKEN_DIM),
    mean: new Float64Array(NN_MODEL_TOKEN_DIM),
    max: new Float64Array(NN_MODEL_TOKEN_DIM),
    poolInput: new Float64Array(192),
  };
}

function copyInto(
  dst: Float64Array,
  dstOffset: number,
  src: readonly number[],
  length: number,
): void {
  const count = Math.min(src.length, length);
  for (let i = 0; i < count; i += 1) dst[dstOffset + i] = src[i]!;
  for (let i = count; i < length; i += 1) dst[dstOffset + i] = 0;
}


function copyTyped(
  dst: Float64Array,
  dstOffset: number,
  src: Float64Array,
  srcOffset: number,
  length: number,
): void {
  for (let i = 0; i < length; i += 1) dst[dstOffset + i] = src[srcOffset + i]!;
}

function reluInPlace(values: Float64Array, offset: number, length: number): void {
  for (let i = 0; i < length; i += 1) {
    const value = values[offset + i]!;
    values[offset + i] = value > 0 ? value : 0;
  }
}

function blockLinearWeight(
  weight: Float64Array,
  outDim: number,
  inDim: number,
): Float64Array {
  const rows8 = outDim - (outDim % 8);
  const blocked = new Float64Array(weight.length);
  let block = 0;
  for (let row = 0; row < rows8; row += 8) {
    const base = block * inDim * 8;
    for (let i = 0; i < inDim; i += 1) {
      const at = base + i * 8;
      for (let k = 0; k < 8; k += 1) {
        blocked[at + k] = weight[(row + k) * inDim + i]!;
      }
    }
    block += 1;
  }
  for (let row = rows8; row < outDim; row += 1) {
    for (let i = 0; i < inDim; i += 1) {
      blocked[row * inDim + i] = weight[row * inDim + i]!;
    }
  }
  return blocked;
}

function linearInto(
  weight: Float64Array,
  bias: Float64Array | undefined,
  x: Float64Array,
  xOffset: number,
  inDim: number,
  outDim: number,
  out: Float64Array,
  outOffset: number,
): void {
  // 权重按 8 行一块、块内按列转置存放：内层每列读 8 个连续 double。
  const rows8 = outDim - (outDim % 8);
  for (let row = 0; row < rows8; row += 8) {
    let s0 = bias === undefined ? 0 : bias[row]!;
    let s1 = bias === undefined ? 0 : bias[row + 1]!;
    let s2 = bias === undefined ? 0 : bias[row + 2]!;
    let s3 = bias === undefined ? 0 : bias[row + 3]!;
    let s4 = bias === undefined ? 0 : bias[row + 4]!;
    let s5 = bias === undefined ? 0 : bias[row + 5]!;
    let s6 = bias === undefined ? 0 : bias[row + 6]!;
    let s7 = bias === undefined ? 0 : bias[row + 7]!;
    const blockBase = row * inDim;
    for (let i = 0; i < inDim; i += 1) {
      const value = x[xOffset + i]!;
      const at = blockBase + i * 8;
      s0 += weight[at]! * value;
      s1 += weight[at + 1]! * value;
      s2 += weight[at + 2]! * value;
      s3 += weight[at + 3]! * value;
      s4 += weight[at + 4]! * value;
      s5 += weight[at + 5]! * value;
      s6 += weight[at + 6]! * value;
      s7 += weight[at + 7]! * value;
    }
    out[outOffset + row] = s0;
    out[outOffset + row + 1] = s1;
    out[outOffset + row + 2] = s2;
    out[outOffset + row + 3] = s3;
    out[outOffset + row + 4] = s4;
    out[outOffset + row + 5] = s5;
    out[outOffset + row + 6] = s6;
    out[outOffset + row + 7] = s7;
  }
  for (let row = rows8; row < outDim; row += 1) {
    let sum = bias === undefined ? 0 : bias[row]!;
    const weightOffset = row * inDim;
    for (let i = 0; i < inDim; i += 1) {
      sum += weight[weightOffset + i]! * x[xOffset + i]!;
    }
    out[outOffset + row] = sum;
  }
}

function layerNormInto(
  x: Float64Array,
  xOffset: number,
  size: number,
  gamma: Float64Array,
  beta: Float64Array,
  out: Float64Array,
  outOffset: number,
): void {
  let mean = 0;
  for (let i = 0; i < size; i += 1) mean += x[xOffset + i]!;
  mean /= size;
  let variance = 0;
  for (let i = 0; i < size; i += 1) {
    const delta = x[xOffset + i]! - mean;
    variance += delta * delta;
  }
  variance /= size;
  const inverse = 1 / Math.sqrt(variance + NN_MODEL_LAYER_NORM_EPS);
  for (let i = 0; i < size; i += 1) {
    out[outOffset + i] = (x[xOffset + i]! - mean) * inverse * gamma[i]! + beta[i]!;
  }
}

function embeddingOffset(rows: number, columns: number, index: number): number {
  const row = Math.max(0, Math.min(rows - 1, Math.floor(index)));
  return row * columns;
}

function copyEmbedding(
  dst: Float64Array,
  dstOffset: number,
  tensor: Float64Array,
  rows: number,
  columns: number,
  index: number,
): void {
  const src = embeddingOffset(rows, columns, index);
  for (let i = 0; i < columns; i += 1) dst[dstOffset + i] = tensor[src + i]!;
}

function addTypeAndRegion(
  out: Float64Array,
  outOffset: number,
  typeEmb: Float64Array,
  regionEmb: Float64Array,
  typeRows: number,
  regionRows: number,
  typeIndex: number,
  regionIndex: number,
  dim: number,
): void {
  const typeOffset = embeddingOffset(typeRows, dim, typeIndex);
  const regionOffset = embeddingOffset(regionRows, dim, regionIndex);
  for (let d = 0; d < dim; d += 1) {
    out[outOffset + d] =
      out[outOffset + d]! + typeEmb[typeOffset + d]! + regionEmb[regionOffset + d]!;
  }
}

/**
 * 创建前向模型。权重形状与 `nnModelParamSpec()` 不符会立即抛错。
 */
export function createNnModel(weights: NnModelWeights): NnModel {
  assertWeights(weights);
  const spec = nnModelParamSpec();
  const parameterCount = nnModelParameterCount(spec);
  const linearNames = new Set<string>();
  for (const entry of spec) {
    if (entry.shape.length !== 2 || !entry.name.endsWith('.weight')) continue;
    const base = entry.name.slice(0, -'.weight'.length);
    if (
      weights[`${base}.bias`] !== undefined ||
      base === 'score_ws' ||
      base === 'score_wa'
    ) {
      linearNames.add(entry.name);
    }
  }
  const W: CompiledWeights = {};
  for (const entry of spec) {
    const data = Float64Array.from(weights[entry.name]!.data);
    W[entry.name] = linearNames.has(entry.name)
      ? blockLinearWeight(data, entry.shape[0]!, entry.shape[1]!)
      : data;
  }
  const table = nnCardTable();
  const cardIdRows = table.cards.length + 1;
  const cardTypeRows = NN_CARD_TYPES.length + 1;
  const cardTimingRows = NN_CARD_TRIGGERS.length + 1;
  const cardEffectRows = table.vocab.effectKeys.length + 1;
  const actionRows = NN_ACTION_TYPES.length + 1;
  const tokenTypeRows = NN_MODEL_TOKEN_TYPES.length;
  const regionRows = NN_MODEL_REGION_ROWS;
  const vocabulary = cardVocabulary();

  const fusedAttn: Array<{ weight: Float64Array; bias: Float64Array }> = [];
  for (let layer = 0; layer < NN_MODEL_LAYERS; layer += 1) {
    const prefix = `layers.${layer}`;
    const qW = Float64Array.from(weights[`${prefix}.attn.q.weight`]!.data);
    const qB = W[`${prefix}.attn.q.bias`]!;
    const kW = Float64Array.from(weights[`${prefix}.attn.k.weight`]!.data);
    const kB = W[`${prefix}.attn.k.bias`]!;
    const vW = Float64Array.from(weights[`${prefix}.attn.v.weight`]!.data);
    const vB = W[`${prefix}.attn.v.bias`]!;
    const TD = NN_MODEL_TOKEN_DIM;
    const weight = new Float64Array(TD * TD * 3);
    weight.set(qW, 0);
    weight.set(kW, TD * TD);
    weight.set(vW, TD * TD * 2);
    const bias = new Float64Array(TD * 3);
    bias.set(qB, 0);
    bias.set(kB, TD);
    bias.set(vB, TD * 2);
    fusedAttn.push({
      weight: blockLinearWeight(weight, TD * 3, TD),
      bias,
    });
  }

  let scratch: NnScratch | null = null;
  const ensureScratch = (tokenCount: number): NnScratch => {
    if (scratch === null || scratch.tokenCapacity < tokenCount) {
      scratch = createScratch(Math.max(16, tokenCount));
    }
    return scratch;
  };

  return {
    cardPoolHash: table.cardPoolHash,
    parameterCount,
    forward(input: NnModelInput): NnModelOutput {
      const D = NN_MODEL_TOKEN_DIM;
      const HEAD_DIM = NN_MODEL_HEAD_DIM;
      const state = input.state;
      const cardCount = state.cardTokens.length;
      const tokenCount =
        cardCount +
        state.playerTokens.length +
        1 +
        state.diceTokens.length +
        state.historyTokens.length +
        1;
      const sc = ensureScratch(tokenCount);
      const tokens = sc.tokens;

      let slot = 0;
      const cardIdEmb = W['card_id_emb.weight']!;
      const cardTypeEmb = W['card_type_emb.weight']!;
      const cardTimingEmb = W['card_timing_emb.weight']!;
      const cardEffectEmb = W['card_effect_emb.weight']!;
      const cardStatic1W = W['card_static_fc1.weight']!;
      const cardStatic1B = W['card_static_fc1.bias']!;
      const cardStatic2W = W['card_static_fc2.weight']!;
      const cardStatic2B = W['card_static_fc2.bias']!;
      const cardDynamic1W = W['card_dynamic_fc1.weight']!;
      const cardDynamic1B = W['card_dynamic_fc1.bias']!;
      const cardDynamic2W = W['card_dynamic_fc2.weight']!;
      const cardDynamic2B = W['card_dynamic_fc2.bias']!;
      const cardMergeW = W['card_merge.weight']!;
      const cardMergeB = W['card_merge.bias']!;
      const tokenTypeEmb = W['token_type_emb.weight']!;
      const regionEmb = W['region_emb.weight']!;

      for (const card of state.cardTokens) {
        const vocab = vocabulary.get(card.cardIndex) ?? { type: 0, timing: 0, effect: 0 };
        copyInto(sc.row, 0, card.static, NN_CARD_STATIC_DIMENSIONS);
        linearInto(cardStatic1W, cardStatic1B, sc.row, 0, 20, 32, sc.a, 0);
        reluInPlace(sc.a, 0, 32);
        linearInto(cardStatic2W, cardStatic2B, sc.a, 0, 32, 32, sc.b, 0);
        copyInto(sc.row, 0, card.dynamic, NN_CARD_DYNAMIC_DIMENSIONS);
        linearInto(cardDynamic1W, cardDynamic1B, sc.row, 0, 16, 32, sc.a, 0);
        reluInPlace(sc.a, 0, 32);
        linearInto(cardDynamic2W, cardDynamic2B, sc.a, 0, 32, 32, sc.c, 0);
        copyEmbedding(sc.row, 0, cardIdEmb, cardIdRows, 24, card.cardIndex);
        copyEmbedding(sc.row, 24, cardTypeEmb, cardTypeRows, 8, vocab.type);
        copyEmbedding(sc.row, 32, cardTimingEmb, cardTimingRows, 8, vocab.timing);
        copyEmbedding(sc.row, 40, cardEffectEmb, cardEffectRows, 16, vocab.effect);
        for (let i = 0; i < 32; i += 1) {
          sc.row[56 + i] = sc.b[i]!;
          sc.row[88 + i] = sc.c[i]!;
        }
        linearInto(cardMergeW, cardMergeB, sc.row, 0, 120, D, sc.c, 0);
        const regionIndex = NN_MODEL_CARD_REGIONS.indexOf(card.region);
        addTypeAndRegion(
          sc.c,
          0,
          tokenTypeEmb,
          regionEmb,
          tokenTypeRows,
          regionRows,
          0,
          regionIndex >= 0 ? regionIndex : NN_MODEL_REGION_PADDING,
          D,
        );
        copyTyped(tokens, slot * D, sc.c, 0, D);
        slot += 1;
      }

      const player1W = W['player_fc1.weight']!;
      const player1B = W['player_fc1.bias']!;
      const player2W = W['player_fc2.weight']!;
      const player2B = W['player_fc2.bias']!;
      for (const player of state.playerTokens) {
        copyInto(sc.row, 0, player.features, 16);
        linearInto(player1W, player1B, sc.row, 0, 16, D, sc.a, 0);
        reluInPlace(sc.a, 0, D);
        linearInto(player2W, player2B, sc.a, 0, D, D, sc.b, 0);
        addTypeAndRegion(
          sc.b,
          0,
          tokenTypeEmb,
          regionEmb,
          tokenTypeRows,
          regionRows,
          1,
          NN_MODEL_REGION_PADDING,
          D,
        );
        copyTyped(tokens, slot * D, sc.b, 0, D);
        slot += 1;
      }

      {
        copyInto(sc.row, 0, state.globalFeatures, D);
        linearInto(W['global_fc1.weight']!, W['global_fc1.bias']!, sc.row, 0, D, D, sc.a, 0);
        reluInPlace(sc.a, 0, D);
        linearInto(W['global_fc2.weight']!, W['global_fc2.bias']!, sc.a, 0, D, D, sc.b, 0);
        addTypeAndRegion(
          sc.b,
          0,
          tokenTypeEmb,
          regionEmb,
          tokenTypeRows,
          regionRows,
          2,
          NN_MODEL_REGION_PADDING,
          D,
        );
        copyTyped(tokens, slot * D, sc.b, 0, D);
        slot += 1;
      }

      const dice1W = W['dice_fc1.weight']!;
      const dice1B = W['dice_fc1.bias']!;
      const dice2W = W['dice_fc2.weight']!;
      const dice2B = W['dice_fc2.bias']!;
      for (const die of state.diceTokens) {
        copyInto(sc.row, 0, die.features, 12);
        linearInto(dice1W, dice1B, sc.row, 0, 12, 32, sc.a, 0);
        reluInPlace(sc.a, 0, 32);
        linearInto(dice2W, dice2B, sc.a, 0, 32, D, sc.b, 0);
        addTypeAndRegion(
          sc.b,
          0,
          tokenTypeEmb,
          regionEmb,
          tokenTypeRows,
          regionRows,
          3,
          NN_MODEL_REGION_PADDING,
          D,
        );
        copyTyped(tokens, slot * D, sc.b, 0, D);
        slot += 1;
      }

      const history1W = W['history_fc1.weight']!;
      const history1B = W['history_fc1.bias']!;
      const history2W = W['history_fc2.weight']!;
      const history2B = W['history_fc2.bias']!;
      for (const history of state.historyTokens) {
        copyInto(sc.row, 0, history.features, 16);
        linearInto(history1W, history1B, sc.row, 0, 16, 32, sc.a, 0);
        reluInPlace(sc.a, 0, 32);
        linearInto(history2W, history2B, sc.a, 0, 32, D, sc.b, 0);
        addTypeAndRegion(
          sc.b,
          0,
          tokenTypeEmb,
          regionEmb,
          tokenTypeRows,
          regionRows,
          4,
          NN_MODEL_REGION_PADDING,
          D,
        );
        copyTyped(tokens, slot * D, sc.b, 0, D);
        slot += 1;
      }

      {
        copyInto(sc.row, 0, state.choiceContext, 16);
        linearInto(W['choice_fc.weight']!, W['choice_fc.bias']!, sc.row, 0, 16, D, sc.b, 0);
        addTypeAndRegion(
          sc.b,
          0,
          tokenTypeEmb,
          regionEmb,
          tokenTypeRows,
          regionRows,
          5,
          NN_MODEL_REGION_PADDING,
          D,
        );
        copyTyped(tokens, slot * D, sc.b, 0, D);
        slot += 1;
      }

      const context = input.context ?? nnModelContextFromState(state);
      const scale = 1 / Math.sqrt(HEAD_DIM);
      const combo =
        Math.max(0, Math.min(3, Math.floor(context.seasonIndex))) * 4 +
        Math.max(0, Math.min(3, Math.floor(context.phaseIndex)));

      for (let layer = 0; layer < NN_MODEL_LAYERS; layer += 1) {
        const prefix = `layers.${layer}`;
        const ln1W = W[`${prefix}.ln1.weight`]!;
        const ln1B = W[`${prefix}.ln1.bias`]!;
        const ln2W = W[`${prefix}.ln2.weight`]!;
        const ln2B = W[`${prefix}.ln2.bias`]!;
        for (let t = 0; t < tokenCount; t += 1) {
          layerNormInto(tokens, t * D, D, ln1W, ln1B, sc.norm, t * D);
        }
        const fused = fusedAttn[layer]!;
        for (let t = 0; t < tokenCount; t += 1) {
          linearInto(fused.weight, fused.bias, sc.norm, t * D, D, D * 3, sc.qkv, t * D * 3);
        }
        for (let query = 0; query < tokenCount; query += 1) {
          const queryBase = query * D * 3;
          const rowOffset = query * D;
          for (let head = 0; head < NN_MODEL_HEADS; head += 1) {
            const headOffset = head * HEAD_DIM;
            const queryOffset = queryBase + headOffset;
            let max = -Infinity;
            for (let other = 0; other < tokenCount; other += 1) {
              const keyOffset = other * D * 3 + D + headOffset;
              let sum = 0;
              for (let d = 0; d < HEAD_DIM; d += 1) {
                sum += sc.qkv[queryOffset + d]! * sc.qkv[keyOffset + d]!;
              }
              const score = sum * scale;
              sc.scores[other] = score;
              if (score > max) max = score;
            }
            let total = 0;
            for (let other = 0; other < tokenCount; other += 1) {
              const value = Math.exp(sc.scores[other]! - max);
              sc.scores[other] = value;
              total += value;
            }
            for (let other = 0; other < tokenCount; other += 1) {
              sc.scores[other] = sc.scores[other]! / total;
            }
            for (let d = 0; d < HEAD_DIM; d += 1) {
              let sum = 0;
              for (let other = 0; other < tokenCount; other += 1) {
                const valueOffset = other * D * 3 + 2 * D + headOffset;
                sum += sc.scores[other]! * sc.qkv[valueOffset + d]!;
              }
              sc.attention[rowOffset + headOffset + d] = sum;
            }
          }
        }
        const oW = W[`${prefix}.attn.o.weight`]!;
        const oB = W[`${prefix}.attn.o.bias`]!;
        for (let t = 0; t < tokenCount; t += 1) {
          linearInto(oW, oB, sc.attention, t * D, D, D, sc.attentionOut, t * D);
        }
        for (let i = 0; i < tokenCount * D; i += 1) {
          tokens[i] = tokens[i]! + sc.attentionOut[i]!;
        }
        for (let t = 0; t < tokenCount; t += 1) {
          layerNormInto(tokens, t * D, D, ln2W, ln2B, sc.norm2, t * D);
        }
        const f1W = W[`${prefix}.ffn.fc1.weight`]!;
        const f1B = W[`${prefix}.ffn.fc1.bias`]!;
        const f2W = W[`${prefix}.ffn.fc2.weight`]!;
        const f2B = W[`${prefix}.ffn.fc2.bias`]!;
        for (let t = 0; t < tokenCount; t += 1) {
          linearInto(f1W, f1B, sc.norm2, t * D, D, NN_MODEL_FFN_DIM, sc.ffnHidden, 0);
          reluInPlace(sc.ffnHidden, 0, NN_MODEL_FFN_DIM);
          linearInto(f2W, f2B, sc.ffnHidden, 0, NN_MODEL_FFN_DIM, D, sc.b, 0);
          const rowOffset = t * D;
          for (let d = 0; d < D; d += 1) {
            tokens[rowOffset + d] = tokens[rowOffset + d]! + sc.b[d]!;
          }
        }
        const film = W[`${prefix}.film`]!;
        const filmOffset = combo * 128;
        for (let t = 0; t < tokenCount; t += 1) {
          const rowOffset = t * D;
          for (let d = 0; d < D; d += 1) {
            tokens[rowOffset + d] =
              tokens[rowOffset + d]! * (1 + film[filmOffset + d]!) + film[filmOffset + D + d]!;
          }
        }
      }

      const queryW = W['pool.query']!;
      const poolScale = 1 / Math.sqrt(D);
      for (let t = 0; t < tokenCount; t += 1) {
        const rowOffset = t * D;
        let sum = 0;
        for (let d = 0; d < D; d += 1) sum += tokens[rowOffset + d]! * queryW[d]!;
        sc.scores[t] = sum * poolScale;
      }
      let poolMax = -Infinity;
      for (let t = 0; t < tokenCount; t += 1) {
        if (sc.scores[t]! > poolMax) poolMax = sc.scores[t]!;
      }
      let poolTotal = 0;
      for (let t = 0; t < tokenCount; t += 1) {
        const value = Math.exp(sc.scores[t]! - poolMax);
        sc.scores[t] = value;
        poolTotal += value;
      }
      sc.attended.fill(0);
      for (let t = 0; t < tokenCount; t += 1) {
        const weight = sc.scores[t]! / poolTotal;
        const rowOffset = t * D;
        for (let d = 0; d < D; d += 1) {
          sc.attended[d] = sc.attended[d]! + weight * tokens[rowOffset + d]!;
        }
      }
      sc.mean.fill(0);
      sc.max.fill(-Infinity);
      if (cardCount > 0) {
        for (let t = 0; t < cardCount; t += 1) {
          const rowOffset = t * D;
          for (let d = 0; d < D; d += 1) {
            const value = tokens[rowOffset + d]!;
            sc.mean[d] = sc.mean[d]! + value;
            if (value > sc.max[d]!) sc.max[d] = value;
          }
        }
        for (let d = 0; d < D; d += 1) sc.mean[d] = sc.mean[d]! / cardCount;
      } else {
        sc.max.fill(0);
      }
      sc.poolInput.set(sc.attended, 0);
      sc.poolInput.set(sc.mean, 64);
      sc.poolInput.set(sc.max, 128);
      linearInto(W['pool.proj.weight']!, W['pool.proj.bias']!, sc.poolInput, 0, 192, 128, sc.state, 0);

      linearInto(W['value.fc1.weight']!, W['value.fc1.bias']!, sc.state, 0, 128, 64, sc.valueHidden, 0);
      reluInPlace(sc.valueHidden, 0, 64);
      linearInto(W['value.fc2.weight']!, W['value.fc2.bias']!, sc.valueHidden, 0, 64, 1, sc.b, 0);
      const value = sc.b[0]!;

      linearInto(
        W['aux_score_fc1.weight']!,
        W['aux_score_fc1.bias']!,
        sc.state,
        0,
        128,
        64,
        sc.terminalHidden,
        0,
      );
      reluInPlace(sc.terminalHidden, 0, 64);
      linearInto(
        W['aux_score_fc2.weight']!,
        W['aux_score_fc2.bias']!,
        sc.terminalHidden,
        0,
        64,
        5,
        sc.b,
        0,
      );
      const terminalScoreParts = [sc.b[0]!, sc.b[1]!, sc.b[2]!, sc.b[3]!, sc.b[4]!];

      const actionFc1W = W['action_fc1.weight']!;
      const actionFc1B = W['action_fc1.bias']!;
      const actionFc2W = W['action_fc2.weight']!;
      const actionFc2B = W['action_fc2.bias']!;
      const scoreWsW = W['score_ws.weight']!;
      const scoreWaW = W['score_wa.weight']!;
      const scoreMlp1W = W['score_mlp_fc1.weight']!;
      const scoreMlp1B = W['score_mlp_fc1.bias']!;
      const scoreMlp2W = W['score_mlp_fc2.weight']!;
      const scoreMlp2B = W['score_mlp_fc2.bias']!;
      const delta1W = W['aux_delta_fc1.weight']!;
      const delta1B = W['aux_delta_fc1.bias']!;
      const delta2W = W['aux_delta_fc2.weight']!;
      const delta2B = W['aux_delta_fc2.bias']!;
      const actionTypeEmb = W['action_type_emb.weight']!;
      const typeBias = W['score_type_bias']!;
      const interactionScale = 1 / Math.sqrt(NN_MODEL_BILINEAR_RANK);
      linearInto(
        scoreWsW,
        undefined,
        sc.state,
        0,
        128,
        NN_MODEL_BILINEAR_RANK,
        sc.stateProjection,
        0,
      );

      const actionEmbeddings: number[][] = [];
      const scores: number[] = [];
      const deltas: number[][] = [];

      for (const action of input.actions) {
        copyEmbedding(sc.row, 0, actionTypeEmb, actionRows, 16, action.typeIndex);
        sc.refMean.fill(0);
        sc.refMax.fill(-Infinity);
        let referenceCount = 0;
        for (const ref of action.cardRefs) {
          if (!Number.isInteger(ref) || ref < 0 || ref >= cardCount) continue;
          referenceCount += 1;
          const rowOffset = ref * D;
          for (let d = 0; d < D; d += 1) {
            const value = tokens[rowOffset + d]!;
            sc.refMean[d] = sc.refMean[d]! + value;
            if (value > sc.refMax[d]!) sc.refMax[d] = value;
          }
        }
        if (referenceCount === 0) {
          sc.refMax.fill(0);
        } else {
          for (let d = 0; d < D; d += 1) sc.refMean[d] = sc.refMean[d]! / referenceCount;
        }
        sc.row.set(sc.refMean, 16);
        sc.row.set(sc.refMax, 80);
        for (let i = 0; i < 24; i += 1) sc.row[144 + i] = action.params[i] ?? 0;
        for (let i = 0; i < 16; i += 1) sc.row[168 + i] = action.phi[i] ?? 0;
        linearInto(actionFc1W, actionFc1B, sc.row, 0, 184, NN_MODEL_ACTION_DIM, sc.actionHidden, 0);
        reluInPlace(sc.actionHidden, 0, NN_MODEL_ACTION_DIM);
        linearInto(
          actionFc2W,
          actionFc2B,
          sc.actionHidden,
          0,
          NN_MODEL_ACTION_DIM,
          NN_MODEL_ACTION_DIM,
          sc.actionOut,
          0,
        );
        actionEmbeddings.push(Array.from(sc.actionOut));
        linearInto(
          scoreWaW,
          undefined,
          sc.actionOut,
          0,
          NN_MODEL_ACTION_DIM,
          NN_MODEL_BILINEAR_RANK,
          sc.actionProjection,
          0,
        );
        let interaction = 0;
        for (let rank = 0; rank < NN_MODEL_BILINEAR_RANK; rank += 1) {
          interaction += sc.stateProjection[rank]! * sc.actionProjection[rank]!;
        }
        interaction *= interactionScale;
        sc.scoreInput.set(sc.state, 0);
        sc.scoreInput.set(sc.actionOut, 128);
        for (let i = 0; i < 16; i += 1) sc.scoreInput[224 + i] = action.phi[i] ?? 0;
        linearInto(scoreMlp1W, scoreMlp1B, sc.scoreInput, 0, 240, 128, sc.scoreHidden, 0);
        reluInPlace(sc.scoreHidden, 0, 128);
        linearInto(scoreMlp2W, scoreMlp2B, sc.scoreHidden, 0, 128, 1, sc.b, 0);
        const mlpScore = sc.b[0]!;
        const typeIndex = Math.max(0, Math.min(typeBias.length - 1, Math.floor(action.typeIndex)));
        scores.push(typeBias[typeIndex]! + interaction + mlpScore);
        linearInto(delta1W, delta1B, sc.scoreInput, 0, 240, 64, sc.deltaHidden, 0);
        reluInPlace(sc.deltaHidden, 0, 64);
        linearInto(delta2W, delta2B, sc.deltaHidden, 0, 64, 8, sc.b, 0);
        deltas.push(Array.from(sc.b.subarray(0, 8)));
      }

      return {
        state: Array.from(sc.state),
        value,
        scores,
        actionEmbeddings,
        deltas,
        terminalScoreParts,
      };
    },
  };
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

function seedFromString(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/** 生成确定性随机权重（仅用于对拍/测试；训练侧会写入自己的权重）。 */
export function createRandomNnModelWeights(
  seed: string | number = 'seasons-nn',
): NnModelWeights {
  const random = mulberry32(
    typeof seed === 'number' ? seed : seedFromString(seed),
  );
  const weights: NnModelWeights = {};
  for (const entry of nnModelParamSpec()) {
    const data = new Array<number>(tensorElements(entry.shape));
    for (let index = 0; index < data.length; index += 1) {
      data[index] = (random() * 2 - 1) * 0.1;
    }
    weights[entry.name] = { shape: [...entry.shape], data };
  }
  return weights;
}

export interface NnModelFile {
  version: typeof NN_MODEL_VERSION;
  cardPoolHash: string;
  config: {
    tokenDim: number;
    heads: number;
    ffnDim: number;
    layers: number;
    stateDim: number;
    actionDim: number;
    bilinearRank: number;
    parameterCount: number;
  };
  metadata: Record<string, unknown>;
  parameters: NnModelWeights;
}

/** 打包为权重文件（`parameters` 是唯一的数值载荷）。 */
export function buildNnModelFile(
  weights: NnModelWeights,
  metadata: Record<string, unknown> = {},
): NnModelFile {
  assertWeights(weights);
  return {
    version: NN_MODEL_VERSION,
    cardPoolHash: nnCardTable().cardPoolHash,
    config: {
      tokenDim: NN_MODEL_TOKEN_DIM,
      heads: NN_MODEL_HEADS,
      ffnDim: NN_MODEL_FFN_DIM,
      layers: NN_MODEL_LAYERS,
      stateDim: NN_MODEL_STATE_DIM,
      actionDim: NN_MODEL_ACTION_DIM,
      bilinearRank: NN_MODEL_BILINEAR_RANK,
      parameterCount: nnModelParameterCount(),
    },
    metadata,
    parameters: weights,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** 解析并校验权重文件；cardPoolHash 与当前卡表不一致时拒绝加载。 */
export function parseNnModelFile(value: unknown): NnModelFile {
  if (!isRecord(value)) throw new Error('nn model: weight file must be an object');
  if (value['version'] !== NN_MODEL_VERSION) {
    throw new Error(`nn model: unsupported version ${String(value['version'])}`);
  }
  const cardPoolHash = value['cardPoolHash'];
  const table = nnCardTable();
  if (typeof cardPoolHash !== 'string' || cardPoolHash.length === 0) {
    throw new Error('nn model: weight file missing cardPoolHash');
  }
  if (cardPoolHash !== table.cardPoolHash) {
    throw new Error(
      `nn model: cardPoolHash mismatch (file ${cardPoolHash}, current ${table.cardPoolHash})`,
    );
  }
  const rawParameters = value['parameters'];
  if (!isRecord(rawParameters)) {
    throw new Error('nn model: weight file missing parameters');
  }
  const parameters: NnModelWeights = {};
  for (const entry of nnModelParamSpec()) {
    const raw = rawParameters[entry.name];
    if (!isRecord(raw)) {
      throw new Error(`nn model: weight file missing tensor ${entry.name}`);
    }
    const shape = raw['shape'];
    const data = raw['data'];
    if (!Array.isArray(shape) || !shape.every((size) => typeof size === 'number')) {
      throw new Error(`nn model: invalid shape for ${entry.name}`);
    }
    if (!Array.isArray(data) || !data.every((item) => typeof item === 'number')) {
      throw new Error(`nn model: invalid data for ${entry.name}`);
    }
    parameters[entry.name] = {
      shape: shape as number[],
      data: data as number[],
    };
  }
  assertWeights(parameters);
  const config = value['config'];
  if (!isRecord(config)) {
    throw new Error('nn model: weight file missing config');
  }
  const metadata = isRecord(value['metadata']) ? value['metadata'] : {};
  return {
    version: NN_MODEL_VERSION,
    cardPoolHash,
    config: {
      tokenDim: NN_MODEL_TOKEN_DIM,
      heads: NN_MODEL_HEADS,
      ffnDim: NN_MODEL_FFN_DIM,
      layers: NN_MODEL_LAYERS,
      stateDim: NN_MODEL_STATE_DIM,
      actionDim: NN_MODEL_ACTION_DIM,
      bilinearRank: NN_MODEL_BILINEAR_RANK,
      parameterCount: nnModelParameterCount(),
    },
    metadata,
    parameters,
  };
}

import {
  NN_ACTION_TYPES,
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
  }
}

function get(weights: NnModelWeights, name: string): NnTensor {
  const tensor = weights[name];
  if (!tensor) throw new Error(`nn model: missing tensor ${name}`);
  return tensor;
}

function linear(
  weights: NnModelWeights,
  name: string,
  x: readonly number[],
): number[] {
  const weight = get(weights, `${name}.weight`);
  const bias = weights[`${name}.bias`];
  const outDim = weight.shape[0]!;
  const inDim = weight.shape[1]!;
  const out = new Array<number>(outDim).fill(0);
  for (let row = 0; row < outDim; row += 1) {
    let sum = bias?.data[row] ?? 0;
    const offset = row * inDim;
    for (let i = 0; i < inDim; i += 1) {
      sum += weight.data[offset + i]! * (x[i] ?? 0);
    }
    out[row] = sum;
  }
  return out;
}

function relu(values: readonly number[]): number[] {
  return values.map((value) => (value > 0 ? value : 0));
}

function add(a: readonly number[], b: readonly number[]): number[] {
  return a.map((value, index) => value + (b[index] ?? 0));
}

function layerNorm(
  x: readonly number[],
  gamma: NnTensor,
  beta: NnTensor,
): number[] {
  const size = x.length;
  let mean = 0;
  for (const value of x) mean += value;
  mean /= size;
  let variance = 0;
  for (const value of x) {
    const delta = value - mean;
    variance += delta * delta;
  }
  variance /= size;
  const inverse = 1 / Math.sqrt(variance + NN_MODEL_LAYER_NORM_EPS);
  return x.map(
    (value, index) =>
      (value - mean) * inverse * (gamma.data[index] ?? 1) + (beta.data[index] ?? 0),
  );
}

function softmax(values: readonly number[]): number[] {
  let max = -Infinity;
  for (const value of values) if (value > max) max = value;
  const exps = values.map((value) => Math.exp(value - max));
  let sum = 0;
  for (const value of exps) sum += value;
  return exps.map((value) => value / sum);
}

function dot(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  const size = Math.min(a.length, b.length);
  for (let i = 0; i < size; i += 1) sum += a[i]! * b[i]!;
  return sum;
}

function embeddingRow(
  weights: NnModelWeights,
  name: string,
  index: number,
): number[] {
  const tensor = get(weights, name);
  const rows = tensor.shape[0]!;
  const dim = tensor.shape[1]!;
  const row = Math.max(0, Math.min(rows - 1, Math.floor(index)));
  const offset = row * dim;
  return tensor.data.slice(offset, offset + dim);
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

interface AssembledTokens {
  tokens: number[][];
  cardCount: number;
}

function cardTokenVector(
  weights: NnModelWeights,
  token: NnEncodedState['cardTokens'][number],
): number[] {
  const vocab = cardVocabulary().get(token.cardIndex) ?? { type: 0, timing: 0, effect: 0 };
  const staticHidden = relu(
    linear(weights, 'card_static_fc1', token.static),
  );
  const staticOut = linear(weights, 'card_static_fc2', staticHidden);
  const dynamicHidden = relu(
    linear(weights, 'card_dynamic_fc1', token.dynamic),
  );
  const dynamicOut = linear(weights, 'card_dynamic_fc2', dynamicHidden);
  const input = [
    ...embeddingRow(weights, 'card_id_emb.weight', token.cardIndex),
    ...embeddingRow(weights, 'card_type_emb.weight', vocab.type),
    ...embeddingRow(weights, 'card_timing_emb.weight', vocab.timing),
    ...embeddingRow(weights, 'card_effect_emb.weight', vocab.effect),
    ...staticOut,
    ...dynamicOut,
  ];
  return linear(weights, 'card_merge', input);
}

function addTypeAndRegion(
  weights: NnModelWeights,
  vector: readonly number[],
  typeIndex: number,
  regionIndex: number,
): number[] {
  const typeEmbedding = embeddingRow(weights, 'token_type_emb.weight', typeIndex);
  const regionEmbedding = embeddingRow(weights, 'region_emb.weight', regionIndex);
  return vector.map(
    (value, index) => value + (typeEmbedding[index] ?? 0) + (regionEmbedding[index] ?? 0),
  );
}

function assembleTokens(
  weights: NnModelWeights,
  state: NnEncodedState,
): AssembledTokens {
  const tokens: number[][] = [];
  for (const card of state.cardTokens) {
    const regionIndex = NN_MODEL_CARD_REGIONS.indexOf(card.region);
    tokens.push(
      addTypeAndRegion(
        weights,
        cardTokenVector(weights, card),
        0,
        regionIndex >= 0 ? regionIndex : NN_MODEL_REGION_PADDING,
      ),
    );
  }
  const cardCount = tokens.length;

  for (const player of state.playerTokens) {
    const hidden = relu(linear(weights, 'player_fc1', player.features));
    const vector = linear(weights, 'player_fc2', hidden);
    tokens.push(addTypeAndRegion(weights, vector, 1, NN_MODEL_REGION_PADDING));
  }

  {
    const hidden = relu(linear(weights, 'global_fc1', state.globalFeatures));
    const vector = linear(weights, 'global_fc2', hidden);
    tokens.push(addTypeAndRegion(weights, vector, 2, NN_MODEL_REGION_PADDING));
  }

  for (const die of state.diceTokens) {
    const hidden = relu(linear(weights, 'dice_fc1', die.features));
    const vector = linear(weights, 'dice_fc2', hidden);
    tokens.push(addTypeAndRegion(weights, vector, 3, NN_MODEL_REGION_PADDING));
  }

  for (const history of state.historyTokens) {
    const hidden = relu(linear(weights, 'history_fc1', history.features));
    const vector = linear(weights, 'history_fc2', hidden);
    tokens.push(addTypeAndRegion(weights, vector, 4, NN_MODEL_REGION_PADDING));
  }

  {
    const vector = linear(weights, 'choice_fc', state.choiceContext);
    tokens.push(addTypeAndRegion(weights, vector, 5, NN_MODEL_REGION_PADDING));
  }

  return { tokens, cardCount };
}

function attentionBlock(
  weights: NnModelWeights,
  prefix: string,
  normalized: readonly number[][],
): number[][] {
  const q = normalized.map((vector) => linear(weights, `${prefix}.attn.q`, vector));
  const k = normalized.map((vector) => linear(weights, `${prefix}.attn.k`, vector));
  const v = normalized.map((vector) => linear(weights, `${prefix}.attn.v`, vector));
  const count = normalized.length;
  const headOutputs: number[][] = [];
  const scale = 1 / Math.sqrt(NN_MODEL_HEAD_DIM);

  for (let index = 0; index < count; index += 1) {
    const query = q[index]!;
    const concatenated = new Array<number>(NN_MODEL_TOKEN_DIM).fill(0);
    for (let head = 0; head < NN_MODEL_HEADS; head += 1) {
      const offset = head * NN_MODEL_HEAD_DIM;
      const scores = new Array<number>(count).fill(0);
      for (let other = 0; other < count; other += 1) {
        const key = k[other]!;
        let sum = 0;
        for (let d = 0; d < NN_MODEL_HEAD_DIM; d += 1) {
          sum += (query[offset + d] ?? 0) * (key[offset + d] ?? 0);
        }
        scores[other] = sum * scale;
      }
      const weightsSoftmax = softmax(scores);
      for (let other = 0; other < count; other += 1) {
        const weight = weightsSoftmax[other]!;
        const value = v[other]!;
        for (let d = 0; d < NN_MODEL_HEAD_DIM; d += 1) {
          concatenated[offset + d] =
            (concatenated[offset + d] ?? 0) + weight * (value[offset + d] ?? 0);
        }
      }
    }
    headOutputs.push(concatenated);
  }

  const projected = headOutputs.map((vector) =>
    linear(weights, `${prefix}.attn.o`, vector),
  );
  return projected;
}

function transformerForward(
  weights: NnModelWeights,
  inputTokens: readonly number[][],
  context: NnModelContext,
): number[][] {
  let tokens = inputTokens.map((vector) => [...vector]);
  const combo =
    Math.max(0, Math.min(3, Math.floor(context.seasonIndex))) * 4 +
    Math.max(0, Math.min(3, Math.floor(context.phaseIndex)));

  for (let layer = 0; layer < NN_MODEL_LAYERS; layer += 1) {
    const prefix = `layers.${layer}`;
    const ln1Weight = get(weights, `${prefix}.ln1.weight`);
    const ln1Bias = get(weights, `${prefix}.ln1.bias`);
    const ln2Weight = get(weights, `${prefix}.ln2.weight`);
    const ln2Bias = get(weights, `${prefix}.ln2.bias`);

    const normalized1 = tokens.map((vector) =>
      layerNorm(vector, ln1Weight, ln1Bias),
    );
    const attended = attentionBlock(weights, prefix, normalized1);
    tokens = tokens.map((vector, index) => add(vector, attended[index] ?? []));

    const normalized2 = tokens.map((vector) =>
      layerNorm(vector, ln2Weight, ln2Bias),
    );
    tokens = tokens.map((vector, index) => {
      const normalized = normalized2[index]!;
      const hidden = relu(linear(weights, `${prefix}.ffn.fc1`, normalized));
      const output = linear(weights, `${prefix}.ffn.fc2`, hidden);
      return add(vector, output);
    });

    const film = get(weights, `${prefix}.film`);
    const offset = combo * 128;
    tokens = tokens.map((vector) =>
      vector.map((value, dim) => {
        const gamma = film.data[offset + dim] ?? 0;
        const beta = film.data[offset + 64 + dim] ?? 0;
        return value * (1 + gamma) + beta;
      }),
    );
  }

  return tokens;
}

function poolState(
  weights: NnModelWeights,
  tokens: readonly number[][],
  cardCount: number,
): number[] {
  const query = get(weights, 'pool.query').data;
  const scale = 1 / Math.sqrt(NN_MODEL_TOKEN_DIM);
  const scores = tokens.map((vector) => dot(vector, query) * scale);
  const attention = softmax(scores);
  const attended = new Array<number>(NN_MODEL_TOKEN_DIM).fill(0);
  for (let index = 0; index < tokens.length; index += 1) {
    const weight = attention[index]!;
    const vector = tokens[index]!;
    for (let dim = 0; dim < NN_MODEL_TOKEN_DIM; dim += 1) {
      attended[dim] = (attended[dim] ?? 0) + weight * (vector[dim] ?? 0);
    }
  }

  const mean = new Array<number>(NN_MODEL_TOKEN_DIM).fill(0);
  const max = new Array<number>(NN_MODEL_TOKEN_DIM).fill(-Infinity);
  if (cardCount > 0) {
    for (let index = 0; index < cardCount; index += 1) {
      const vector = tokens[index]!;
      for (let dim = 0; dim < NN_MODEL_TOKEN_DIM; dim += 1) {
        const value = vector[dim] ?? 0;
        mean[dim] = (mean[dim] ?? 0) + value;
        if (value > (max[dim] ?? -Infinity)) max[dim] = value;
      }
    }
    for (let dim = 0; dim < NN_MODEL_TOKEN_DIM; dim += 1) {
      mean[dim] = (mean[dim] ?? 0) / cardCount;
    }
  } else {
    max.fill(0);
  }

  const input = [...attended, ...mean, ...max];
  return linear(weights, 'pool.proj', input);
}

function cardReferenceFeatures(
  tokens: readonly number[][],
  cardCount: number,
  cardRefs: readonly number[],
): number[] {
  const references: number[][] = [];
  for (const ref of cardRefs) {
    if (!Number.isInteger(ref) || ref < 0 || ref >= cardCount) continue;
    references.push(tokens[ref]!);
  }
  const mean = new Array<number>(NN_MODEL_TOKEN_DIM).fill(0);
  const max = new Array<number>(NN_MODEL_TOKEN_DIM).fill(-Infinity);
  if (references.length === 0) {
    max.fill(0);
  } else {
    for (const vector of references) {
      for (let dim = 0; dim < NN_MODEL_TOKEN_DIM; dim += 1) {
        const value = vector[dim] ?? 0;
        mean[dim] = (mean[dim] ?? 0) + value;
        if (value > (max[dim] ?? -Infinity)) max[dim] = value;
      }
    }
    for (let dim = 0; dim < NN_MODEL_TOKEN_DIM; dim += 1) {
      mean[dim] = (mean[dim] ?? 0) / references.length;
    }
  }
  return [...mean, ...max];
}

function actionEmbedding(
  weights: NnModelWeights,
  action: NnEncodedAction,
  stateTokens: readonly number[][],
  cardCount: number,
): number[] {
  const typeEmbedding = embeddingRow(
    weights,
    'action_type_emb.weight',
    action.typeIndex,
  );
  const referenceFeatures = cardReferenceFeatures(
    stateTokens,
    cardCount,
    action.cardRefs,
  );
  const params = new Array<number>(24)
    .fill(0)
    .map((_, index) => action.params[index] ?? 0);
  const phi = new Array<number>(16)
    .fill(0)
    .map((_, index) => action.phi[index] ?? 0);
  const input = [
    ...typeEmbedding,
    ...referenceFeatures,
    ...params,
    ...phi,
  ];
  const hidden = relu(linear(weights, 'action_fc1', input));
  return linear(weights, 'action_fc2', hidden);
}

/**
 * 创建前向模型。权重形状与 `nnModelParamSpec()` 不符会立即抛错。
 */
export function createNnModel(weights: NnModelWeights): NnModel {
  assertWeights(weights);
  const spec = nnModelParamSpec();
  const parameterCount = nnModelParameterCount(spec);

  return {
    cardPoolHash: nnCardTable().cardPoolHash,
    parameterCount,
    forward(input: NnModelInput): NnModelOutput {
      const context = input.context ?? nnModelContextFromState(input.state);
      const assembled = assembleTokens(weights, input.state);
      const stateTokens = transformerForward(weights, assembled.tokens, context);
      const state = poolState(weights, stateTokens, assembled.cardCount);

      const valueHidden = relu(linear(weights, 'value.fc1', state));
      const value = linear(weights, 'value.fc2', valueHidden)[0] ?? 0;

      const terminalHidden = relu(linear(weights, 'aux_score_fc1', state));
      const terminalScoreParts = linear(weights, 'aux_score_fc2', terminalHidden);

      const actionEmbeddings: number[][] = [];
      const scores: number[] = [];
      const deltas: number[][] = [];
      const typeBias = get(weights, 'score_type_bias').data;

      for (const action of input.actions) {
        const hAction = actionEmbedding(
          weights,
          action,
          stateTokens,
          assembled.cardCount,
        );
        actionEmbeddings.push(hAction);

        const stateProjection = linear(weights, 'score_ws', state);
        const actionProjection = linear(weights, 'score_wa', hAction);
        let interaction = 0;
        for (let rank = 0; rank < NN_MODEL_BILINEAR_RANK; rank += 1) {
          interaction +=
            (stateProjection[rank] ?? 0) * (actionProjection[rank] ?? 0);
        }
        interaction /= Math.sqrt(NN_MODEL_BILINEAR_RANK);

        const scoringInput = [
          ...state,
          ...hAction,
          ...new Array<number>(16)
            .fill(0)
            .map((_, index) => action.phi[index] ?? 0),
        ];
        const scoreHidden = relu(linear(weights, 'score_mlp_fc1', scoringInput));
        const mlpScore = linear(weights, 'score_mlp_fc2', scoreHidden)[0] ?? 0;
        const typeIndex = Math.max(
          0,
          Math.min((typeBias.length ?? 1) - 1, Math.floor(action.typeIndex)),
        );
        scores.push((typeBias[typeIndex] ?? 0) + interaction + mlpScore);

        const deltaHidden = relu(linear(weights, 'aux_delta_fc1', scoringInput));
        deltas.push(linear(weights, 'aux_delta_fc2', deltaHidden));
      }

      return {
        state,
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

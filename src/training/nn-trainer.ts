/**
 * M2 in-process TypeScript trainer for the Seasons NN policy.
 *
 * The game server has no PyTorch; this module re-implements the forward pass
 * of `src/nn/model.ts` plus hand-written backpropagation and AdamW so batch
 * behavior cloning can run on the plain Node toolchain. It mirrors
 * `tools/nn/model.py` / `tools/nn/train_bc.py`:
 *
 * - same architecture and parameter names (natural row-major layout);
 * - masked cross-entropy over candidate action scores;
 * - AdamW(lr, wd) + global gradient-norm clipping (1.0);
 * - only policy-path parameters train (`value.*` / `aux_*` are skipped).
 *
 * `forward()` is numerically identical to `createNnModel(...).forward()` for
 * the same weights; `test/nn-trainer.test.ts` checks that and the analytic
 * gradient against finite differences.
 */
import {
  NN_ACTION_TYPES,
  NN_CARD_DYNAMIC_DIMENSIONS,
  NN_CARD_STATIC_DIMENSIONS,
  NN_CARD_TRIGGERS,
  NN_CARD_TYPES,
  nnCardTable,
  vocabularyIndex,
} from '../nn/card-table.js';
import type { NnEncodedAction, NnEncodedState } from '../nn/encoder.js';
import {
  NN_MODEL_ACTION_DIM,
  NN_MODEL_BILINEAR_RANK,
  NN_MODEL_CARD_REGIONS,
  NN_MODEL_FFN_DIM,
  NN_MODEL_HEAD_DIM,
  NN_MODEL_HEADS,
  NN_MODEL_LAYERS,
  NN_MODEL_LAYER_NORM_EPS,
  NN_MODEL_REGION_PADDING,
  NN_MODEL_REGION_ROWS,
  NN_MODEL_STATE_DIM,
  NN_MODEL_TOKEN_DIM,
  NN_MODEL_TOKEN_TYPES,
  nnModelContextFromState,
  nnModelParamSpec,
  type NnModelWeights,
} from '../nn/model.js';

const D = NN_MODEL_TOKEN_DIM;
const HEADS = NN_MODEL_HEADS;
const HEAD_DIM = NN_MODEL_HEAD_DIM;
const SCALE = 1 / Math.sqrt(HEAD_DIM);
const FFN_DIM = NN_MODEL_FFN_DIM;
const STATE_DIM = NN_MODEL_STATE_DIM;
const ACTION_DIM = NN_MODEL_ACTION_DIM;
const RANK = NN_MODEL_BILINEAR_RANK;
const INTERACTION_SCALE = 1 / Math.sqrt(RANK);

const EMBEDDING_NAMES = new Set([
  'card_id_emb.weight',
  'card_type_emb.weight',
  'card_timing_emb.weight',
  'card_effect_emb.weight',
  'token_type_emb.weight',
  'region_emb.weight',
  'action_type_emb.weight',
]);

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

function clampRow(rows: number, index: number): number {
  return Math.max(0, Math.min(rows - 1, Math.floor(index)));
}

function copyPadded(
  dst: Float64Array,
  dstOffset: number,
  src: readonly number[],
  length: number,
): void {
  const count = Math.min(src.length, length);
  for (let i = 0; i < count; i += 1) dst[dstOffset + i] = src[i]!;
  for (let i = count; i < length; i += 1) dst[dstOffset + i] = 0;
}

function reluCopy(src: Float64Array, offset: number, length: number): Float64Array {
  const out = new Float64Array(length);
  for (let i = 0; i < length; i += 1) {
    const value = src[offset + i]!;
    out[i] = value > 0 ? value : 0;
  }
  return out;
}

interface TrainParam {
  readonly name: string;
  readonly shape: number[];
  readonly data: Float64Array;
  readonly grad: Float64Array;
  readonly m: Float64Array;
  readonly v: Float64Array;
  readonly trainable: boolean;
}

interface BaseTokenSource {
  readonly typeIndex: number;
  readonly regionIndex: number;
}

interface CardSource extends BaseTokenSource {
  readonly kind: 'card';
  readonly embedCardIndex: number;
  readonly embedTypeIndex: number;
  readonly embedTimingIndex: number;
  readonly embedEffectIndex: number;
  readonly staticIn: Float64Array;
  readonly staticPre: Float64Array;
  readonly staticPost: Float64Array;
  readonly staticOut: Float64Array;
  readonly dynamicIn: Float64Array;
  readonly dynamicPre: Float64Array;
  readonly dynamicPost: Float64Array;
  readonly dynamicOut: Float64Array;
  readonly concat: Float64Array;
}

interface PlayerLikeSource extends BaseTokenSource {
  readonly kind: 'player' | 'global' | 'dice' | 'history';
  readonly input: Float64Array;
  readonly fc1Pre: Float64Array;
  readonly fc1Post: Float64Array;
}

interface ChoiceSource extends BaseTokenSource {
  readonly kind: 'choice';
  readonly input: Float64Array;
}

type TokenSource = CardSource | PlayerLikeSource | ChoiceSource;

interface LayerCache {
  readonly norm1: Float64Array;
  readonly xhat1: Float64Array;
  readonly inv1: Float64Array;
  readonly q: Float64Array;
  readonly k: Float64Array;
  readonly v: Float64Array;
  readonly attnW: Float64Array;
  readonly context: Float64Array;
  readonly x2: Float64Array;
  readonly norm2: Float64Array;
  readonly xhat2: Float64Array;
  readonly inv2: Float64Array;
  readonly ffnPre: Float64Array;
  readonly ffnPost: Float64Array;
  readonly x4: Float64Array;
  readonly x5: Float64Array;
}

interface ActionCache {
  readonly embedTypeIndex: number;
  readonly biasTypeIndex: number;
  readonly refs: number[];
  readonly row: Float64Array;
  readonly fc1Pre: Float64Array;
  readonly fc1Post: Float64Array;
  readonly out: Float64Array;
  readonly actionProj: Float64Array;
  readonly scoreInput: Float64Array;
  readonly scorePre: Float64Array;
  readonly scorePost: Float64Array;
}

export interface NnTrainerCache {
  readonly tokenCount: number;
  readonly cardCount: number;
  readonly combo: number;
  readonly tokenSources: TokenSource[];
  readonly layerCaches: LayerCache[];
  readonly tokens: Float64Array;
  readonly poolWeights: Float64Array;
  readonly attended: Float64Array;
  readonly poolInput: Float64Array;
  readonly cardArgmax: Int32Array;
  readonly state: Float64Array;
  readonly stateProjection: Float64Array;
  readonly actionCaches: ActionCache[];
  readonly scores: Float64Array;
}

export interface NnTrainerRecord {
  readonly state: NnEncodedState;
  readonly actions: readonly NnEncodedAction[];
}

/**
 * Hand-written forward + backward for the Seasons NN policy. One instance
 * owns mutable parameters and AdamW moments.
 */
export class NnTrainer {
  readonly params: Map<string, TrainParam> = new Map();
  readonly paramList: TrainParam[] = [];

  private readonly actionRows: number;
  private readonly cardIdRows: number;
  private readonly cardTypeRows: number;
  private readonly cardTimingRows: number;
  private readonly cardEffectRows: number;
  private readonly tokenTypeRows: number;
  private readonly regionRows: number;
  private readonly vocabulary: Map<number, { type: number; timing: number; effect: number }>;
  private readonly random: () => number;
  private adamStep = 0;

  constructor(seed: number | string = 1) {
    const table = nnCardTable();
    this.cardIdRows = table.cards.length + 1;
    this.cardTypeRows = NN_CARD_TYPES.length + 1;
    this.cardTimingRows = NN_CARD_TRIGGERS.length + 1;
    this.cardEffectRows = table.vocab.effectKeys.length + 1;
    this.actionRows = NN_ACTION_TYPES.length + 1;
    this.tokenTypeRows = NN_MODEL_TOKEN_TYPES.length;
    this.regionRows = NN_MODEL_REGION_ROWS;
    this.vocabulary = new Map();
    for (const card of table.cards) {
      this.vocabulary.set(card.cardIndex, {
        type: vocabularyIndex(NN_CARD_TYPES, card.type),
        timing: vocabularyIndex(NN_CARD_TRIGGERS, card.trigger),
        effect: vocabularyIndex(table.vocab.effectKeys, card.effectKey),
      });
    }
    const numericSeed = typeof seed === 'number' ? seed : seedFromString(seed);
    const uniform = mulberry32(numericSeed);
    this.random = () => {
      // Box-Muller normal for embedding init (PyTorch nn.Embedding default).
      const u1 = Math.max(1e-12, 1 - uniform());
      const u2 = uniform();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };

    const spec = nnModelParamSpec();
    const shapes = new Map(spec.map((entry) => [entry.name, entry.shape]));
    for (const entry of spec) {
      const count = entry.shape.reduce((product, size) => product * size, 1);
      const data = new Float64Array(count);
      const base = entry.name.endsWith('.weight')
        ? entry.name.slice(0, -'.weight'.length)
        : entry.name.endsWith('.bias')
          ? entry.name.slice(0, -'.bias'.length)
          : '';
      const layerNorm = /^layers\.\d+\.ln[12]\.(weight|bias)$/.test(entry.name);
      const zeroInit =
        /^layers\.\d+\.film$/.test(entry.name) ||
        entry.name === 'pool.query' ||
        entry.name === 'score_type_bias';
      if (EMBEDDING_NAMES.has(entry.name)) {
        for (let i = 0; i < count; i += 1) data[i] = this.random();
      } else if (layerNorm) {
        const fill = entry.name.endsWith('.weight') ? 1 : 0;
        data.fill(fill);
      } else if (zeroInit) {
        data.fill(0);
      } else if (entry.name.endsWith('.weight') && entry.shape.length === 2) {
        const bound = 1 / Math.sqrt(entry.shape[1]!);
        for (let i = 0; i < count; i += 1) data[i] = (uniform() * 2 - 1) * bound;
      } else if (entry.name.endsWith('.bias')) {
        const weightShape = shapes.get(`${base}.weight`);
        if (!weightShape) throw new Error(`nn trainer: bias without weight: ${entry.name}`);
        const bound = 1 / Math.sqrt(weightShape[1]!);
        for (let i = 0; i < count; i += 1) data[i] = (uniform() * 2 - 1) * bound;
      } else {
        throw new Error(`nn trainer: unsupported parameter init: ${entry.name}`);
      }
      const param: TrainParam = {
        name: entry.name,
        shape: [...entry.shape],
        data,
        grad: new Float64Array(count),
        m: new Float64Array(count),
        v: new Float64Array(count),
        trainable: !(entry.name.startsWith('value.') || entry.name.startsWith('aux_')),
      };
      this.params.set(entry.name, param);
      this.paramList.push(param);
    }
  }

  /** Load parameters from an existing NN weight set (resume / fine-tune). */
  loadWeights(weights: NnModelWeights): void {
    for (const param of this.paramList) {
      const tensor = weights[param.name];
      if (!tensor) throw new Error(`nn trainer: missing parameter ${param.name}`);
      if (
        tensor.shape.length !== param.shape.length ||
        tensor.shape.some((size, index) => size !== param.shape[index])
      ) {
        throw new Error(`nn trainer: shape mismatch for ${param.name}`);
      }
      if (tensor.data.length !== param.data.length) {
        throw new Error(`nn trainer: length mismatch for ${param.name}`);
      }
      for (let i = 0; i < param.data.length; i += 1) param.data[i] = tensor.data[i]!;
      param.grad.fill(0);
      param.m.fill(0);
      param.v.fill(0);
    }
    this.adamStep = 0;
  }

  /** Current parameters in the serializable `NnModelWeights` format. */
  weights(): NnModelWeights {
    const weights: NnModelWeights = {};
    for (const param of this.paramList) {
      weights[param.name] = {
        shape: [...param.shape],
        data: Array.from(param.data),
      };
    }
    return weights;
  }

  private param(name: string): TrainParam {
    const value = this.params.get(name);
    if (!value) throw new Error(`nn trainer: unknown parameter ${name}`);
    return value;
  }

  private w(name: string): Float64Array {
    return this.param(name).data;
  }

  private gw(name: string): Float64Array {
    return this.param(name).grad;
  }

  private embedInto(
    dst: Float64Array,
    dstOffset: number,
    name: string,
    rows: number,
    cols: number,
    index: number,
  ): void {
    const data = this.w(name);
    const base = clampRow(rows, index) * cols;
    for (let i = 0; i < cols; i += 1) dst[dstOffset + i] = data[base + i]!;
  }

  private addTypeAndRegion(
    dst: Float64Array,
    dstOffset: number,
    typeIndex: number,
    regionIndex: number,
  ): void {
    const typeData = this.w('token_type_emb.weight');
    const regionData = this.w('region_emb.weight');
    const typeBase = clampRow(this.tokenTypeRows, typeIndex) * D;
    const regionBase = clampRow(this.regionRows, regionIndex) * D;
    for (let d = 0; d < D; d += 1) {
      dst[dstOffset + d] = dst[dstOffset + d]! + typeData[typeBase + d]! + regionData[regionBase + d]!;
    }
  }

  private embedGrad(
    name: string,
    rows: number,
    cols: number,
    index: number,
    gradient: Float64Array,
    offset: number,
  ): void {
    const grad = this.gw(name);
    const base = clampRow(rows, index) * cols;
    for (let i = 0; i < cols; i += 1) grad[base + i] = grad[base + i]! + gradient[offset + i]!;
  }

  /** `y = W x + b` (no bias when name `hasBias` is false), natural row-major W. */
  private linearForward(
    name: string,
    x: Float64Array,
    xOffset: number,
    inDim: number,
    outDim: number,
    y: Float64Array,
    yOffset: number,
    hasBias = true,
  ): void {
    const weight = this.w(`${name}.weight`);
    const bias = hasBias ? this.w(`${name}.bias`) : null;
    for (let row = 0; row < outDim; row += 1) {
      let sum = bias === null ? 0 : bias[row]!;
      const base = row * inDim;
      for (let c = 0; c < inDim; c += 1) sum += weight[base + c]! * x[xOffset + c]!;
      y[yOffset + row] = sum;
    }
  }

  /** Accumulate gradients of `y = W x + b`; `dx` may be omitted. */
  private linearBackward(
    name: string,
    x: Float64Array,
    xOffset: number,
    inDim: number,
    outDim: number,
    dy: Float64Array,
    dyOffset: number,
    dx: Float64Array | null,
    dxOffset: number,
    hasBias = true,
  ): void {
    const weight = this.w(`${name}.weight`);
    const gradWeight = this.gw(`${name}.weight`);
    const gradBias = hasBias ? this.gw(`${name}.bias`) : null;
    for (let row = 0; row < outDim; row += 1) {
      const g = dy[dyOffset + row]!;
      if (g === 0) continue;
      if (gradBias !== null) gradBias[row] = gradBias[row]! + g;
      const base = row * inDim;
      for (let c = 0; c < inDim; c += 1) {
        gradWeight[base + c] = gradWeight[base + c]! + g * x[xOffset + c]!;
      }
      if (dx !== null) {
        for (let c = 0; c < inDim; c += 1) {
          dx[dxOffset + c] = dx[dxOffset + c]! + weight[base + c]! * g;
        }
      }
    }
  }

  private layerNormForward(
    x: Float64Array,
    xOffset: number,
    gamma: Float64Array,
    beta: Float64Array,
    out: Float64Array,
    outOffset: number,
    xhatOut: Float64Array,
    xhatOffset: number,
    invOut: Float64Array,
    invIndex: number,
  ): void {
    let mean = 0;
    for (let i = 0; i < D; i += 1) mean += x[xOffset + i]!;
    mean /= D;
    let variance = 0;
    for (let i = 0; i < D; i += 1) {
      const delta = x[xOffset + i]! - mean;
      variance += delta * delta;
    }
    variance /= D;
    const inverse = 1 / Math.sqrt(variance + NN_MODEL_LAYER_NORM_EPS);
    invOut[invIndex] = inverse;
    for (let i = 0; i < D; i += 1) {
      const xhat = (x[xOffset + i]! - mean) * inverse;
      xhatOut[xhatOffset + i] = xhat;
      out[outOffset + i] = xhat * gamma[i]! + beta[i]!;
    }
  }

  private layerNormBackward(
    xhat: Float64Array,
    xhatOffset: number,
    inverse: number,
    gamma: Float64Array,
    dy: Float64Array,
    dyOffset: number,
    dx: Float64Array,
    dxOffset: number,
    gradGamma: Float64Array,
    gradBeta: Float64Array,
  ): void {
    let mean1 = 0;
    let mean2 = 0;
    for (let i = 0; i < D; i += 1) {
      const g = dy[dyOffset + i]!;
      const xh = xhat[xhatOffset + i]!;
      gradGamma[i] = gradGamma[i]! + g * xh;
      gradBeta[i] = gradBeta[i]! + g;
      const gx = g * gamma[i]!;
      mean1 += gx;
      mean2 += gx * xh;
    }
    mean1 /= D;
    mean2 /= D;
    for (let i = 0; i < D; i += 1) {
      const g = dy[dyOffset + i]!;
      const xh = xhat[xhatOffset + i]!;
      dx[dxOffset + i] =
        dx[dxOffset + i]! + inverse * (g * gamma[i]! - mean1 - xh * mean2);
    }
  }

  /** Forward pass; returns scores and the cache needed for backward. */
  forward(
    state: NnEncodedState,
    actions: readonly NnEncodedAction[],
  ): { scores: Float64Array; cache: NnTrainerCache } {
    const cardCount = state.cardTokens.length;
    const tokenCount =
      cardCount +
      state.playerTokens.length +
      1 +
      state.diceTokens.length +
      state.historyTokens.length +
      1;
    const tokens = new Float64Array(tokenCount * D);
    const tokenSources: TokenSource[] = [];
    let slot = 0;

    for (const card of state.cardTokens) {
      const vocab = this.vocabulary.get(card.cardIndex) ?? { type: 0, timing: 0, effect: 0 };
      const staticIn = new Float64Array(20);
      copyPadded(staticIn, 0, card.static, 20);
      const staticPre = new Float64Array(32);
      this.linearForward('card_static_fc1', staticIn, 0, 20, 32, staticPre, 0);
      const staticPost = reluCopy(staticPre, 0, 32);
      const staticOut = new Float64Array(32);
      this.linearForward('card_static_fc2', staticPost, 0, 32, 32, staticOut, 0);

      const dynamicIn = new Float64Array(16);
      copyPadded(dynamicIn, 0, card.dynamic, 16);
      const dynamicPre = new Float64Array(32);
      this.linearForward('card_dynamic_fc1', dynamicIn, 0, 16, 32, dynamicPre, 0);
      const dynamicPost = reluCopy(dynamicPre, 0, 32);
      const dynamicOut = new Float64Array(32);
      this.linearForward('card_dynamic_fc2', dynamicPost, 0, 32, 32, dynamicOut, 0);

      const concat = new Float64Array(120);
      this.embedInto(concat, 0, 'card_id_emb.weight', this.cardIdRows, 24, card.cardIndex);
      this.embedInto(concat, 24, 'card_type_emb.weight', this.cardTypeRows, 8, vocab.type);
      this.embedInto(concat, 32, 'card_timing_emb.weight', this.cardTimingRows, 8, vocab.timing);
      this.embedInto(concat, 40, 'card_effect_emb.weight', this.cardEffectRows, 16, vocab.effect);
      concat.set(staticOut, 56);
      concat.set(dynamicOut, 88);
      const core = new Float64Array(D);
      this.linearForward('card_merge', concat, 0, 120, D, core, 0);
      const regionIndex = NN_MODEL_CARD_REGIONS.indexOf(card.region);
      const region = regionIndex >= 0 ? regionIndex : NN_MODEL_REGION_PADDING;
      tokens.set(core, slot * D);
      this.addTypeAndRegion(tokens, slot * D, 0, region);
      tokenSources.push({
        kind: 'card',
        typeIndex: 0,
        regionIndex: region,
        embedCardIndex: card.cardIndex,
        embedTypeIndex: vocab.type,
        embedTimingIndex: vocab.timing,
        embedEffectIndex: vocab.effect,
        staticIn,
        staticPre,
        staticPost,
        staticOut,
        dynamicIn,
        dynamicPre,
        dynamicPost,
        dynamicOut,
        concat,
      });
      slot += 1;
    }

    for (const player of state.playerTokens) {
      const input = new Float64Array(16);
      copyPadded(input, 0, player.features, 16);
      const fc1Pre = new Float64Array(64);
      this.linearForward('player_fc1', input, 0, 16, 64, fc1Pre, 0);
      const fc1Post = reluCopy(fc1Pre, 0, 64);
      const core = new Float64Array(64);
      this.linearForward('player_fc2', fc1Post, 0, 64, 64, core, 0);
      tokens.set(core, slot * D);
      this.addTypeAndRegion(tokens, slot * D, 1, NN_MODEL_REGION_PADDING);
      tokenSources.push({
        kind: 'player',
        typeIndex: 1,
        regionIndex: NN_MODEL_REGION_PADDING,
        input,
        fc1Pre,
        fc1Post,
      });
      slot += 1;
    }

    {
      const input = new Float64Array(D);
      copyPadded(input, 0, state.globalFeatures, D);
      const fc1Pre = new Float64Array(64);
      this.linearForward('global_fc1', input, 0, D, 64, fc1Pre, 0);
      const fc1Post = reluCopy(fc1Pre, 0, 64);
      const core = new Float64Array(64);
      this.linearForward('global_fc2', fc1Post, 0, 64, 64, core, 0);
      tokens.set(core, slot * D);
      this.addTypeAndRegion(tokens, slot * D, 2, NN_MODEL_REGION_PADDING);
      tokenSources.push({
        kind: 'global',
        typeIndex: 2,
        regionIndex: NN_MODEL_REGION_PADDING,
        input,
        fc1Pre,
        fc1Post,
      });
      slot += 1;
    }

    for (const die of state.diceTokens) {
      const input = new Float64Array(12);
      copyPadded(input, 0, die.features, 12);
      const fc1Pre = new Float64Array(32);
      this.linearForward('dice_fc1', input, 0, 12, 32, fc1Pre, 0);
      const fc1Post = reluCopy(fc1Pre, 0, 32);
      const core = new Float64Array(64);
      this.linearForward('dice_fc2', fc1Post, 0, 32, 64, core, 0);
      tokens.set(core, slot * D);
      this.addTypeAndRegion(tokens, slot * D, 3, NN_MODEL_REGION_PADDING);
      tokenSources.push({
        kind: 'dice',
        typeIndex: 3,
        regionIndex: NN_MODEL_REGION_PADDING,
        input,
        fc1Pre,
        fc1Post,
      });
      slot += 1;
    }

    for (const history of state.historyTokens) {
      const input = new Float64Array(16);
      copyPadded(input, 0, history.features, 16);
      const fc1Pre = new Float64Array(32);
      this.linearForward('history_fc1', input, 0, 16, 32, fc1Pre, 0);
      const fc1Post = reluCopy(fc1Pre, 0, 32);
      const core = new Float64Array(64);
      this.linearForward('history_fc2', fc1Post, 0, 32, 64, core, 0);
      tokens.set(core, slot * D);
      this.addTypeAndRegion(tokens, slot * D, 4, NN_MODEL_REGION_PADDING);
      tokenSources.push({
        kind: 'history',
        typeIndex: 4,
        regionIndex: NN_MODEL_REGION_PADDING,
        input,
        fc1Pre,
        fc1Post,
      });
      slot += 1;
    }

    {
      const input = new Float64Array(16);
      copyPadded(input, 0, state.choiceContext, 16);
      const core = new Float64Array(64);
      this.linearForward('choice_fc', input, 0, 16, 64, core, 0);
      tokens.set(core, slot * D);
      this.addTypeAndRegion(tokens, slot * D, 5, NN_MODEL_REGION_PADDING);
      tokenSources.push({
        kind: 'choice',
        typeIndex: 5,
        regionIndex: NN_MODEL_REGION_PADDING,
        input,
      });
      slot += 1;
    }

    const context = nnModelContextFromState(state);
    const combo =
      Math.max(0, Math.min(3, Math.floor(context.seasonIndex))) * 4 +
      Math.max(0, Math.min(3, Math.floor(context.phaseIndex)));

    const layerCaches: LayerCache[] = [];
    let current = tokens;
    for (let layer = 0; layer < NN_MODEL_LAYERS; layer += 1) {
      const prefix = `layers.${layer}`;
      const ln1W = this.w(`${prefix}.ln1.weight`);
      const ln1B = this.w(`${prefix}.ln1.bias`);
      const ln1 = new Float64Array(tokenCount * D);
      const xhat1 = new Float64Array(tokenCount * D);
      const inv1 = new Float64Array(tokenCount);
      for (let t = 0; t < tokenCount; t += 1) {
        this.layerNormForward(current, t * D, ln1W, ln1B, ln1, t * D, xhat1, t * D, inv1, t);
      }
      const q = new Float64Array(tokenCount * D);
      const k = new Float64Array(tokenCount * D);
      const v = new Float64Array(tokenCount * D);
      for (let t = 0; t < tokenCount; t += 1) {
        this.linearForward(`${prefix}.attn.q`, ln1, t * D, D, D, q, t * D);
        this.linearForward(`${prefix}.attn.k`, ln1, t * D, D, D, k, t * D);
        this.linearForward(`${prefix}.attn.v`, ln1, t * D, D, D, v, t * D);
      }
      const attnW = new Float64Array(tokenCount * HEADS * tokenCount);
      const probs = new Float64Array(tokenCount);
      const contextOut = new Float64Array(tokenCount * D);
      for (let t = 0; t < tokenCount; t += 1) {
        for (let h = 0; h < HEADS; h += 1) {
          const qBase = t * D + h * HEAD_DIM;
          let max = -Infinity;
          for (let s = 0; s < tokenCount; s += 1) {
            const kBase = s * D + h * HEAD_DIM;
            let sum = 0;
            for (let d = 0; d < HEAD_DIM; d += 1) sum += q[qBase + d]! * k[kBase + d]!;
            const score = sum * SCALE;
            probs[s] = score;
            if (score > max) max = score;
          }
          let total = 0;
          for (let s = 0; s < tokenCount; s += 1) {
            const value = Math.exp(probs[s]! - max);
            probs[s] = value;
            total += value;
          }
          for (let s = 0; s < tokenCount; s += 1) {
            probs[s] = probs[s]! / total;
            attnW[(t * HEADS + h) * tokenCount + s] = probs[s]!;
          }
          for (let d = 0; d < HEAD_DIM; d += 1) {
            let sum = 0;
            for (let s = 0; s < tokenCount; s += 1) {
              sum += probs[s]! * v[s * D + h * HEAD_DIM + d]!;
            }
            contextOut[t * D + h * HEAD_DIM + d] = sum;
          }
        }
      }
      const oOut = new Float64Array(tokenCount * D);
      for (let t = 0; t < tokenCount; t += 1) {
        this.linearForward(`${prefix}.attn.o`, contextOut, t * D, D, D, oOut, t * D);
      }
      const x2 = new Float64Array(tokenCount * D);
      for (let i = 0; i < tokenCount * D; i += 1) x2[i] = current[i]! + oOut[i]!;

      const ln2W = this.w(`${prefix}.ln2.weight`);
      const ln2B = this.w(`${prefix}.ln2.bias`);
      const ln2 = new Float64Array(tokenCount * D);
      const xhat2 = new Float64Array(tokenCount * D);
      const inv2 = new Float64Array(tokenCount);
      for (let t = 0; t < tokenCount; t += 1) {
        this.layerNormForward(x2, t * D, ln2W, ln2B, ln2, t * D, xhat2, t * D, inv2, t);
      }
      const ffnPre = new Float64Array(tokenCount * FFN_DIM);
      const ffnPost = new Float64Array(tokenCount * FFN_DIM);
      const ffnOut = new Float64Array(tokenCount * D);
      for (let t = 0; t < tokenCount; t += 1) {
        this.linearForward(`${prefix}.ffn.fc1`, ln2, t * D, D, FFN_DIM, ffnPre, t * FFN_DIM);
        const post = reluCopy(ffnPre, t * FFN_DIM, FFN_DIM);
        ffnPost.set(post, t * FFN_DIM);
        this.linearForward(`${prefix}.ffn.fc2`, ffnPost, t * FFN_DIM, FFN_DIM, D, ffnOut, t * D);
      }
      const x4 = new Float64Array(tokenCount * D);
      for (let i = 0; i < tokenCount * D; i += 1) x4[i] = x2[i]! + ffnOut[i]!;
      const film = this.w(`${prefix}.film`);
      const filmBase = combo * 128;
      const x5 = new Float64Array(tokenCount * D);
      for (let t = 0; t < tokenCount; t += 1) {
        for (let d = 0; d < D; d += 1) {
          x5[t * D + d] = x4[t * D + d]! * (1 + film[filmBase + d]!) + film[filmBase + D + d]!;
        }
      }
      layerCaches.push({
        norm1: ln1,
        xhat1,
        inv1,
        q,
        k,
        v,
        attnW,
        context: contextOut,
        x2,
        norm2: ln2,
        xhat2,
        inv2,
        ffnPre,
        ffnPost,
        x4,
        x5,
      });
      current = x5;
    }

    // Pool over the post-transformer tokens.
    const queryW = this.w('pool.query');
    const poolScale = 1 / Math.sqrt(D);
    const poolLogits = new Float64Array(tokenCount);
    for (let t = 0; t < tokenCount; t += 1) {
      let sum = 0;
      for (let d = 0; d < D; d += 1) sum += current[t * D + d]! * queryW[d]!;
      poolLogits[t] = sum * poolScale;
    }
    let max = -Infinity;
    for (let t = 0; t < tokenCount; t += 1) if (poolLogits[t]! > max) max = poolLogits[t]!;
    let total = 0;
    for (let t = 0; t < tokenCount; t += 1) {
      const value = Math.exp(poolLogits[t]! - max);
      poolLogits[t] = value;
      total += value;
    }
    const poolWeights = new Float64Array(tokenCount);
    const attended = new Float64Array(D);
    for (let t = 0; t < tokenCount; t += 1) {
      const weight = poolLogits[t]! / total;
      poolWeights[t] = weight;
      for (let d = 0; d < D; d += 1) attended[d] = attended[d]! + weight * current[t * D + d]!;
    }
    const mean = new Float64Array(D);
    const maxPool = new Float64Array(D);
    maxPool.fill(-Infinity);
    const cardArgmax = new Int32Array(D);
    if (cardCount > 0) {
      for (let t = 0; t < cardCount; t += 1) {
        for (let d = 0; d < D; d += 1) {
          const value = current[t * D + d]!;
          mean[d] = mean[d]! + value;
          if (value > maxPool[d]!) {
            maxPool[d] = value;
            cardArgmax[d] = t;
          }
        }
      }
      for (let d = 0; d < D; d += 1) mean[d] = mean[d]! / cardCount;
    } else {
      maxPool.fill(0);
    }
    const poolInput = new Float64Array(192);
    poolInput.set(attended, 0);
    poolInput.set(mean, 64);
    poolInput.set(maxPool, 128);
    const stateVec = new Float64Array(STATE_DIM);
    this.linearForward('pool.proj', poolInput, 0, 192, STATE_DIM, stateVec, 0);

    const stateProjection = new Float64Array(RANK);
    this.linearForward('score_ws', stateVec, 0, STATE_DIM, RANK, stateProjection, 0, false);

    const actionCaches: ActionCache[] = [];
    const scores = new Float64Array(actions.length);
    const typeBias = this.w('score_type_bias');
    const actionTypeEmb = this.w('action_type_emb.weight');
    for (let a = 0; a < actions.length; a += 1) {
      const action = actions[a]!;
      const row = new Float64Array(184);
      const embedTypeIndex = clampRow(this.actionRows, action.typeIndex);
      const biasTypeIndex = Math.max(
        0,
        Math.min(typeBias.length - 1, Math.floor(action.typeIndex)),
      );
      for (let i = 0; i < 16; i += 1) row[i] = actionTypeEmb[embedTypeIndex * 16 + i]!;
      const refs: number[] = [];
      const refMean = new Float64Array(D);
      const refMax = new Float64Array(D);
      refMax.fill(-Infinity);
      for (const ref of action.cardRefs) {
        if (!Number.isInteger(ref) || ref < 0 || ref >= cardCount) continue;
        refs.push(ref);
        for (let d = 0; d < D; d += 1) {
          const value = current[ref * D + d]!;
          refMean[d] = refMean[d]! + value;
          if (value > refMax[d]!) refMax[d] = value;
        }
      }
      if (refs.length === 0) {
        refMax.fill(0);
      } else {
        for (let d = 0; d < D; d += 1) refMean[d] = refMean[d]! / refs.length;
      }
      row.set(refMean, 16);
      row.set(refMax, 80);
      for (let i = 0; i < 24; i += 1) row[144 + i] = action.params[i] ?? 0;
      for (let i = 0; i < 16; i += 1) row[168 + i] = action.phi[i] ?? 0;

      const fc1Pre = new Float64Array(ACTION_DIM);
      this.linearForward('action_fc1', row, 0, 184, ACTION_DIM, fc1Pre, 0);
      const fc1Post = reluCopy(fc1Pre, 0, ACTION_DIM);
      const out = new Float64Array(ACTION_DIM);
      this.linearForward('action_fc2', fc1Post, 0, ACTION_DIM, ACTION_DIM, out, 0);
      const actionProj = new Float64Array(RANK);
      this.linearForward('score_wa', out, 0, ACTION_DIM, RANK, actionProj, 0, false);
      let interaction = 0;
      for (let r = 0; r < RANK; r += 1) interaction += stateProjection[r]! * actionProj[r]!;
      interaction *= INTERACTION_SCALE;
      const scoreInput = new Float64Array(240);
      scoreInput.set(stateVec, 0);
      scoreInput.set(out, 128);
      for (let i = 0; i < 16; i += 1) scoreInput[224 + i] = action.phi[i] ?? 0;
      const scorePre = new Float64Array(128);
      this.linearForward('score_mlp_fc1', scoreInput, 0, 240, 128, scorePre, 0);
      const scorePost = reluCopy(scorePre, 0, 128);
      const scoreOut = new Float64Array(1);
      this.linearForward('score_mlp_fc2', scorePost, 0, 128, 1, scoreOut, 0);
      scores[a] = typeBias[biasTypeIndex]! + interaction + scoreOut[0]!;
      actionCaches.push({
        embedTypeIndex,
        biasTypeIndex,
        refs,
        row,
        fc1Pre,
        fc1Post,
        out,
        actionProj,
        scoreInput,
        scorePre,
        scorePost,
      });
    }

    return {
      scores,
      cache: {
        tokenCount,
        cardCount,
        combo,
        tokenSources,
        layerCaches,
        tokens: current,
        poolWeights,
        attended,
        poolInput,
        cardArgmax,
        state: stateVec,
        stateProjection,
        actionCaches,
        scores,
      },
    };
  }

  /** Backpropagate candidate-score gradients accumulated by the caller. */
  backward(cache: NnTrainerCache, dScores: Float64Array): void {
    const T = cache.tokenCount;
    const dTokens = new Float64Array(T * D);
    const dState = new Float64Array(STATE_DIM);
    const dStateProj = new Float64Array(RANK);
    const stateVec = cache.state;
    const stateProjection = cache.stateProjection;

    // ---- score head + action encoders ----
    for (let a = 0; a < cache.actionCaches.length; a += 1) {
      const ds = dScores[a]!;
      if (ds === 0) continue;
      const ac = cache.actionCaches[a]!;
      const typeBiasGrad = this.gw('score_type_bias');
      typeBiasGrad[ac.biasTypeIndex] = typeBiasGrad[ac.biasTypeIndex]! + ds;
      const dInteraction = ds * INTERACTION_SCALE;
      const dActionProj = new Float64Array(RANK);
      for (let r = 0; r < RANK; r += 1) {
        dStateProj[r] = dStateProj[r]! + dInteraction * ac.actionProj[r]!;
        dActionProj[r] = dInteraction * stateProjection[r]!;
      }

      // score MLP fc2 (128 -> 1)
      const score2W = this.w('score_mlp_fc2.weight');
      const gScore2W = this.gw('score_mlp_fc2.weight');
      const gScore2B = this.gw('score_mlp_fc2.bias');
      gScore2B[0] = gScore2B[0]! + ds;
      const dScorePost = new Float64Array(128);
      for (let j = 0; j < 128; j += 1) {
        gScore2W[j] = gScore2W[j]! + ds * ac.scorePost[j]!;
        dScorePost[j] = score2W[j]! * ds;
      }
      const dScorePre = new Float64Array(128);
      for (let j = 0; j < 128; j += 1) {
        dScorePre[j] = ac.scorePre[j]! > 0 ? dScorePost[j]! : 0;
      }
      const score1W = this.w('score_mlp_fc1.weight');
      const gScore1W = this.gw('score_mlp_fc1.weight');
      const gScore1B = this.gw('score_mlp_fc1.bias');
      const dScoreInput = new Float64Array(240);
      for (let r = 0; r < 128; r += 1) {
        const dyr = dScorePre[r]!;
        gScore1B[r] = gScore1B[r]! + dyr;
        if (dyr === 0) continue;
        const base = r * 240;
        for (let c = 0; c < 240; c += 1) {
          gScore1W[base + c] = gScore1W[base + c]! + dyr * ac.scoreInput[c]!;
          dScoreInput[c] = dScoreInput[c]! + score1W[base + c]! * dyr;
        }
      }
      for (let c = 0; c < 128; c += 1) dState[c] = dState[c]! + dScoreInput[c]!;
      const dActionOut = new Float64Array(ACTION_DIM);
      for (let c = 0; c < ACTION_DIM; c += 1) {
        dActionOut[c] = dActionOut[c]! + dScoreInput[128 + c]!;
      }

      // action projection [RANK, ACTION_DIM]
      const waW = this.w('score_wa.weight');
      const gWa = this.gw('score_wa.weight');
      for (let r = 0; r < RANK; r += 1) {
        const dyr = dActionProj[r]!;
        if (dyr === 0) continue;
        const base = r * ACTION_DIM;
        for (let c = 0; c < ACTION_DIM; c += 1) {
          gWa[base + c] = gWa[base + c]! + dyr * ac.out[c]!;
          dActionOut[c] = dActionOut[c]! + waW[base + c]! * dyr;
        }
      }

      // action MLP fc2 (96 -> 96)
      const a2W = this.w('action_fc2.weight');
      const gA2W = this.gw('action_fc2.weight');
      const gA2B = this.gw('action_fc2.bias');
      const dActPost = new Float64Array(ACTION_DIM);
      for (let r = 0; r < ACTION_DIM; r += 1) {
        const dyr = dActionOut[r]!;
        gA2B[r] = gA2B[r]! + dyr;
        if (dyr === 0) continue;
        const base = r * ACTION_DIM;
        for (let c = 0; c < ACTION_DIM; c += 1) {
          gA2W[base + c] = gA2W[base + c]! + dyr * ac.fc1Post[c]!;
          dActPost[c] = dActPost[c]! + a2W[base + c]! * dyr;
        }
      }
      const dActPre = new Float64Array(ACTION_DIM);
      for (let j = 0; j < ACTION_DIM; j += 1) {
        dActPre[j] = ac.fc1Pre[j]! > 0 ? dActPost[j]! : 0;
      }
      const a1W = this.w('action_fc1.weight');
      const gA1W = this.gw('action_fc1.weight');
      const gA1B = this.gw('action_fc1.bias');
      const dRow = new Float64Array(184);
      for (let r = 0; r < ACTION_DIM; r += 1) {
        const dyr = dActPre[r]!;
        gA1B[r] = gA1B[r]! + dyr;
        if (dyr === 0) continue;
        const base = r * 184;
        for (let c = 0; c < 184; c += 1) {
          gA1W[base + c] = gA1W[base + c]! + dyr * ac.row[c]!;
          dRow[c] = dRow[c]! + a1W[base + c]! * dyr;
        }
      }
      this.embedGrad('action_type_emb.weight', this.actionRows, 16, ac.embedTypeIndex, dRow, 0);
      if (ac.refs.length > 0) {
        const invCount = 1 / ac.refs.length;
        for (const ref of ac.refs) {
          for (let d = 0; d < D; d += 1) {
            dTokens[ref * D + d] = dTokens[ref * D + d]! + dRow[16 + d]! * invCount;
          }
        }
        for (let d = 0; d < D; d += 1) {
          let bestRef = ac.refs[0]!;
          let bestValue = cache.tokens[bestRef * D + d]!;
          for (let i = 1; i < ac.refs.length; i += 1) {
            const ref = ac.refs[i]!;
            const value = cache.tokens[ref * D + d]!;
            if (value > bestValue) {
              bestValue = value;
              bestRef = ref;
            }
          }
          dTokens[bestRef * D + d] = dTokens[bestRef * D + d]! + dRow[80 + d]!;
        }
      }
    }

    // score_ws: [RANK, STATE_DIM]
    const wsW = this.w('score_ws.weight');
    const gWs = this.gw('score_ws.weight');
    for (let r = 0; r < RANK; r += 1) {
      const dyr = dStateProj[r]!;
      if (dyr === 0) continue;
      const base = r * STATE_DIM;
      for (let c = 0; c < STATE_DIM; c += 1) {
        gWs[base + c] = gWs[base + c]! + dyr * stateVec[c]!;
        dState[c] = dState[c]! + wsW[base + c]! * dyr;
      }
    }

    // pool.proj: [STATE_DIM, 192]
    const poolW = this.w('pool.proj.weight');
    const gPoolW = this.gw('pool.proj.weight');
    const gPoolB = this.gw('pool.proj.bias');
    const dPoolInput = new Float64Array(192);
    for (let r = 0; r < STATE_DIM; r += 1) {
      const dyr = dState[r]!;
      gPoolB[r] = gPoolB[r]! + dyr;
      if (dyr === 0) continue;
      const base = r * 192;
      for (let c = 0; c < 192; c += 1) {
        gPoolW[base + c] = gPoolW[base + c]! + dyr * cache.poolInput[c]!;
        dPoolInput[c] = dPoolInput[c]! + poolW[base + c]! * dyr;
      }
    }

    // pool attention and card mean/max
    const dAttended = dPoolInput.subarray(0, D);
    const dMean = dPoolInput.subarray(D, 2 * D);
    const dMax = dPoolInput.subarray(2 * D, 3 * D);
    const queryW = this.w('pool.query');
    const gQuery = this.gw('pool.query');
    const poolScale = 1 / Math.sqrt(D);
    let dotAttended = 0;
    for (let d = 0; d < D; d += 1) dotAttended += dAttended[d]! * cache.attended[d]!;
    for (let t = 0; t < T; t += 1) {
      const tBase = t * D;
      const weight = cache.poolWeights[t]!;
      let dotToken = 0;
      for (let d = 0; d < D; d += 1) {
        dTokens[tBase + d] = dTokens[tBase + d]! + weight * dAttended[d]!;
        dotToken += dAttended[d]! * cache.tokens[tBase + d]!;
      }
      const gradLogit = weight * (dotToken - dotAttended);
      const gradRaw = gradLogit * poolScale;
      for (let d = 0; d < D; d += 1) {
        dTokens[tBase + d] = dTokens[tBase + d]! + gradRaw * queryW[d]!;
        gQuery[d] = gQuery[d]! + gradRaw * cache.tokens[tBase + d]!;
      }
    }
    if (cache.cardCount > 0) {
      const invCardCount = 1 / cache.cardCount;
      for (let t = 0; t < cache.cardCount; t += 1) {
        for (let d = 0; d < D; d += 1) {
          dTokens[t * D + d] = dTokens[t * D + d]! + dMean[d]! * invCardCount;
        }
      }
      for (let d = 0; d < D; d += 1) {
        const t = cache.cardArgmax[d]!;
        dTokens[t * D + d] = dTokens[t * D + d]! + dMax[d]!;
      }
    }

    // ---- transformer layers ----
    let dCurrent = dTokens;
    for (let layer = NN_MODEL_LAYERS - 1; layer >= 0; layer -= 1) {
      const lc = cache.layerCaches[layer]!;
      const prefix = `layers.${layer}`;
      const film = this.w(`${prefix}.film`);
      const gFilm = this.gw(`${prefix}.film`);
      const filmBase = cache.combo * 128;
      const dX4 = new Float64Array(T * D);
      for (let t = 0; t < T; t += 1) {
        for (let d = 0; d < D; d += 1) {
          const g = dCurrent[t * D + d]!;
          const gamma = film[filmBase + d]!;
          dX4[t * D + d] = g * (1 + gamma);
          gFilm[filmBase + d] = gFilm[filmBase + d]! + g * lc.x4[t * D + d]!;
          gFilm[filmBase + D + d] = gFilm[filmBase + D + d]! + g;
        }
      }
      const dX2 = new Float64Array(dX4);
      // FFN fc2: y[t] (64) = W2(64x128) ffnPost[t] + b2
      const f2W = this.w(`${prefix}.ffn.fc2.weight`);
      const gF2W = this.gw(`${prefix}.ffn.fc2.weight`);
      const gF2B = this.gw(`${prefix}.ffn.fc2.bias`);
      const dFfnPost = new Float64Array(T * FFN_DIM);
      for (let t = 0; t < T; t += 1) {
        for (let r = 0; r < D; r += 1) {
          const dyr = dX4[t * D + r]!;
          gF2B[r] = gF2B[r]! + dyr;
          if (dyr === 0) continue;
          const base = r * FFN_DIM;
          for (let j = 0; j < FFN_DIM; j += 1) {
            gF2W[base + j] = gF2W[base + j]! + dyr * lc.ffnPost[t * FFN_DIM + j]!;
            dFfnPost[t * FFN_DIM + j] = dFfnPost[t * FFN_DIM + j]! + f2W[base + j]! * dyr;
          }
        }
      }
      // FFN fc1: y[t] (128) = W1(128x64) norm2[t] + b1
      const f1W = this.w(`${prefix}.ffn.fc1.weight`);
      const gF1W = this.gw(`${prefix}.ffn.fc1.weight`);
      const gF1B = this.gw(`${prefix}.ffn.fc1.bias`);
      const dNorm2 = new Float64Array(T * D);
      for (let t = 0; t < T; t += 1) {
        for (let j = 0; j < FFN_DIM; j += 1) {
          const dpost = lc.ffnPre[t * FFN_DIM + j]! > 0 ? dFfnPost[t * FFN_DIM + j]! : 0;
          gF1B[j] = gF1B[j]! + dpost;
          if (dpost === 0) continue;
          const base = j * D;
          for (let c = 0; c < D; c += 1) {
            gF1W[base + c] = gF1W[base + c]! + dpost * lc.norm2[t * D + c]!;
            dNorm2[t * D + c] = dNorm2[t * D + c]! + f1W[base + c]! * dpost;
          }
        }
      }
      // LN2 backward into x2
      const ln2W = this.w(`${prefix}.ln2.weight`);
      const gLn2W = this.gw(`${prefix}.ln2.weight`);
      const gLn2B = this.gw(`${prefix}.ln2.bias`);
      for (let t = 0; t < T; t += 1) {
        this.layerNormBackward(
          lc.xhat2,
          t * D,
          lc.inv2[t]!,
          ln2W,
          dNorm2,
          t * D,
          dX2,
          t * D,
          gLn2W,
          gLn2B,
        );
      }

      // x2 = x0 + attentionOut: residual to x0, and gradient through attention.
      let dX0 = new Float64Array(dX2);
      const oW = this.w(`${prefix}.attn.o.weight`);
      const gOW = this.gw(`${prefix}.attn.o.weight`);
      const gOB = this.gw(`${prefix}.attn.o.bias`);
      const dContext = new Float64Array(T * D);
      for (let t = 0; t < T; t += 1) {
        for (let r = 0; r < D; r += 1) {
          const dyr = dX2[t * D + r]!;
          gOB[r] = gOB[r]! + dyr;
          if (dyr === 0) continue;
          const base = r * D;
          for (let c = 0; c < D; c += 1) {
            gOW[base + c] = gOW[base + c]! + dyr * lc.context[t * D + c]!;
            dContext[t * D + c] = dContext[t * D + c]! + oW[base + c]! * dyr;
          }
        }
      }

      // attention backward to q/k/v
      const dQ = new Float64Array(T * D);
      const dK = new Float64Array(T * D);
      const dV = new Float64Array(T * D);
      const dProb = new Float64Array(T);
      for (let t = 0; t < T; t += 1) {
        for (let h = 0; h < HEADS; h += 1) {
          const headBase = h * HEAD_DIM;
          for (let s = 0; s < T; s += 1) {
            let sum = 0;
            for (let d = 0; d < HEAD_DIM; d += 1) {
              sum += dContext[t * D + headBase + d]! * lc.v[s * D + headBase + d]!;
            }
            dProb[s] = sum;
          }
          let dot = 0;
          for (let s = 0; s < T; s += 1) {
            dot += lc.attnW[(t * HEADS + h) * T + s]! * dProb[s]!;
          }
          for (let s = 0; s < T; s += 1) {
            const p = lc.attnW[(t * HEADS + h) * T + s]!;
            const dScore = p * (dProb[s]! - dot);
            for (let d = 0; d < HEAD_DIM; d += 1) {
              dQ[t * D + headBase + d] =
                dQ[t * D + headBase + d]! + dScore * SCALE * lc.k[s * D + headBase + d]!;
              dK[s * D + headBase + d] =
                dK[s * D + headBase + d]! + dScore * SCALE * lc.q[t * D + headBase + d]!;
            }
          }
          for (let s = 0; s < T; s += 1) {
            const p = lc.attnW[(t * HEADS + h) * T + s]!;
            for (let d = 0; d < HEAD_DIM; d += 1) {
              dV[s * D + headBase + d] =
                dV[s * D + headBase + d]! + p * dContext[t * D + headBase + d]!;
            }
          }
        }
      }
      const dNorm1 = new Float64Array(T * D);
      const qW = this.w(`${prefix}.attn.q.weight`);
      const gQW = this.gw(`${prefix}.attn.q.weight`);
      const gQB = this.gw(`${prefix}.attn.q.bias`);
      const kW = this.w(`${prefix}.attn.k.weight`);
      const gKW = this.gw(`${prefix}.attn.k.weight`);
      const gKB = this.gw(`${prefix}.attn.k.bias`);
      const vW = this.w(`${prefix}.attn.v.weight`);
      const gVW = this.gw(`${prefix}.attn.v.weight`);
      const gVB = this.gw(`${prefix}.attn.v.bias`);
      for (let t = 0; t < T; t += 1) {
        for (let r = 0; r < D; r += 1) {
          {
            const dyr = dQ[t * D + r]!;
            gQB[r] = gQB[r]! + dyr;
            const base = r * D;
            for (let c = 0; c < D; c += 1) {
              gQW[base + c] = gQW[base + c]! + dyr * lc.norm1[t * D + c]!;
              dNorm1[t * D + c] = dNorm1[t * D + c]! + qW[base + c]! * dyr;
            }
          }
          {
            const dyr = dK[t * D + r]!;
            gKB[r] = gKB[r]! + dyr;
            const base = r * D;
            for (let c = 0; c < D; c += 1) {
              gKW[base + c] = gKW[base + c]! + dyr * lc.norm1[t * D + c]!;
              dNorm1[t * D + c] = dNorm1[t * D + c]! + kW[base + c]! * dyr;
            }
          }
          {
            const dyr = dV[t * D + r]!;
            gVB[r] = gVB[r]! + dyr;
            const base = r * D;
            for (let c = 0; c < D; c += 1) {
              gVW[base + c] = gVW[base + c]! + dyr * lc.norm1[t * D + c]!;
              dNorm1[t * D + c] = dNorm1[t * D + c]! + vW[base + c]! * dyr;
            }
          }
        }
      }
      const ln1W = this.w(`${prefix}.ln1.weight`);
      const gLn1W = this.gw(`${prefix}.ln1.weight`);
      const gLn1B = this.gw(`${prefix}.ln1.bias`);
      for (let t = 0; t < T; t += 1) {
        this.layerNormBackward(
          lc.xhat1,
          t * D,
          lc.inv1[t]!,
          ln1W,
          dNorm1,
          t * D,
          dX0,
          t * D,
          gLn1W,
          gLn1B,
        );
      }
      dCurrent = dX0;
    }

    // ---- token embeddings + encoders ----
    for (let t = 0; t < T; t += 1) {
      const source = cache.tokenSources[t]!;
      this.embedGrad('token_type_emb.weight', this.tokenTypeRows, D, source.typeIndex, dCurrent, t * D);
      this.embedGrad('region_emb.weight', this.regionRows, D, source.regionIndex, dCurrent, t * D);
      if (source.kind === 'card') {
        const g = new Float64Array(D);
        for (let d = 0; d < D; d += 1) g[d] = dCurrent[t * D + d]!;
        const dConcat = new Float64Array(120);
        this.linearBackward('card_merge', source.concat, 0, 120, D, g, 0, dConcat, 0);
        // dynamic fc2: 32 -> 32
        const dDynOut = dConcat.subarray(88, 120);
        const dDynPost = new Float64Array(32);
        this.linearBackward(
          'card_dynamic_fc2',
          source.dynamicPost,
          0,
          32,
          32,
          dDynOut,
          0,
          dDynPost,
          0,
        );
        const dDynPre = new Float64Array(32);
        for (let j = 0; j < 32; j += 1) {
          dDynPre[j] = source.dynamicPre[j]! > 0 ? dDynPost[j]! : 0;
        }
        this.linearBackward(
          'card_dynamic_fc1',
          source.dynamicIn,
          0,
          16,
          32,
          dDynPre,
          0,
          null,
          0,
        );
        // static fc2: 32 -> 32
        const dStaticOut = dConcat.subarray(56, 88);
        const dStaticPost = new Float64Array(32);
        this.linearBackward(
          'card_static_fc2',
          source.staticPost,
          0,
          32,
          32,
          dStaticOut,
          0,
          dStaticPost,
          0,
        );
        const dStaticPre = new Float64Array(32);
        for (let j = 0; j < 32; j += 1) {
          dStaticPre[j] = source.staticPre[j]! > 0 ? dStaticPost[j]! : 0;
        }
        this.linearBackward(
          'card_static_fc1',
          source.staticIn,
          0,
          20,
          32,
          dStaticPre,
          0,
          null,
          0,
        );
        this.embedGrad('card_id_emb.weight', this.cardIdRows, 24, source.embedCardIndex, dConcat, 0);
        this.embedGrad('card_type_emb.weight', this.cardTypeRows, 8, source.embedTypeIndex, dConcat, 24);
        this.embedGrad('card_timing_emb.weight', this.cardTimingRows, 8, source.embedTimingIndex, dConcat, 32);
        this.embedGrad(
          'card_effect_emb.weight',
          this.cardEffectRows,
          16,
          source.embedEffectIndex,
          dConcat,
          40,
        );
      } else if (source.kind === 'player' || source.kind === 'global') {
        const prefix = source.kind === 'player' ? 'player' : 'global';
        const g = new Float64Array(D);
        for (let d = 0; d < D; d += 1) g[d] = dCurrent[t * D + d]!;
        const dPost = new Float64Array(D);
        this.linearBackward(`${prefix}_fc2`, source.fc1Post, 0, D, D, g, 0, dPost, 0);
        const dPre = new Float64Array(D);
        for (let j = 0; j < D; j += 1) {
          dPre[j] = source.fc1Pre[j]! > 0 ? dPost[j]! : 0;
        }
        this.linearBackward(
          `${prefix}_fc1`,
          source.input,
          0,
          prefix === 'player' ? 16 : D,
          D,
          dPre,
          0,
          null,
          0,
        );
      } else if (source.kind === 'dice') {
        const g = new Float64Array(D);
        for (let d = 0; d < D; d += 1) g[d] = dCurrent[t * D + d]!;
        const dPost = new Float64Array(32);
        this.linearBackward('dice_fc2', source.fc1Post, 0, 32, D, g, 0, dPost, 0);
        const dPre = new Float64Array(32);
        for (let j = 0; j < 32; j += 1) {
          dPre[j] = source.fc1Pre[j]! > 0 ? dPost[j]! : 0;
        }
        this.linearBackward('dice_fc1', source.input, 0, 12, 32, dPre, 0, null, 0);
      } else if (source.kind === 'history') {
        const g = new Float64Array(D);
        for (let d = 0; d < D; d += 1) g[d] = dCurrent[t * D + d]!;
        const dPost = new Float64Array(32);
        this.linearBackward('history_fc2', source.fc1Post, 0, 32, D, g, 0, dPost, 0);
        const dPre = new Float64Array(32);
        for (let j = 0; j < 32; j += 1) {
          dPre[j] = source.fc1Pre[j]! > 0 ? dPost[j]! : 0;
        }
        this.linearBackward('history_fc1', source.input, 0, 16, 32, dPre, 0, null, 0);
      } else {
        const g = new Float64Array(D);
        for (let d = 0; d < D; d += 1) g[d] = dCurrent[t * D + d]!;
        this.linearBackward('choice_fc', source.input, 0, 16, D, g, 0, null, 0);
      }
    }
  }

  /** Cross-entropy loss and gradients for one record (mean over `weight`). */
  lossAndGrad(record: NnTrainerRecord, label: number, weight = 1): number {
    const { scores, cache } = this.forward(record.state, record.actions);
    if (!Number.isInteger(label) || label < 0 || label >= scores.length) {
      throw new Error(`nn trainer: invalid label ${label} (scores ${scores.length})`);
    }
    let max = -Infinity;
    for (let i = 0; i < scores.length; i += 1) if (scores[i]! > max) max = scores[i]!;
    let total = 0;
    const probs = new Float64Array(scores.length);
    for (let i = 0; i < scores.length; i += 1) {
      const value = Math.exp(scores[i]! - max);
      probs[i] = value;
      total += value;
    }
    for (let i = 0; i < scores.length; i += 1) probs[i] = probs[i]! / total;
    const loss = -Math.log(Math.max(1e-300, probs[label]!));
    const dScores = new Float64Array(scores.length);
    for (let i = 0; i < scores.length; i += 1) dScores[i] = probs[i]! * weight;
    dScores[label] = dScores[label]! - weight;
    this.backward(cache, dScores);
    return loss;
  }

  zeroGrad(): void {
    for (const param of this.paramList) param.grad.fill(0);
  }

  /** Clip global grad norm to `maxNorm`, then one AdamW step. Returns grad norm. */
  optimize(lr: number, weightDecay: number, maxNorm = 1.0): number {
    this.adamStep += 1;
    let normSq = 0;
    for (const param of this.paramList) {
      if (!param.trainable) continue;
      const grad = param.grad;
      for (let i = 0; i < grad.length; i += 1) normSq += grad[i]! * grad[i]!;
    }
    const norm = Math.sqrt(normSq);
    const clipScale = norm > maxNorm ? maxNorm / (norm + 1e-6) : 1;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const biasCorrection1 = 1 - beta1 ** this.adamStep;
    const biasCorrection2 = 1 - beta2 ** this.adamStep;
    const stepSize = lr / biasCorrection1;
    const denomScale = 1 / Math.sqrt(biasCorrection2);
    for (const param of this.paramList) {
      if (!param.trainable) {
        param.grad.fill(0);
        continue;
      }
      const { data, grad, m, v } = param;
      for (let i = 0; i < data.length; i += 1) {
        const g = grad[i]! * clipScale;
        m[i] = beta1 * m[i]! + (1 - beta1) * g;
        v[i] = beta2 * v[i]! + (1 - beta2) * g * g;
        data[i] = data[i]! * (1 - lr * weightDecay) - stepSize * m[i]! / (Math.sqrt(v[i]!) * denomScale + eps);
        grad[i] = 0;
      }
    }
    return norm;
  }
}

/**
 * Genome v5：精简后的先验（heuristic-v5）。
 *
 * 相对 v3：
 * - EV(c) 只保留 `cards[id].value + CTX(c)`；删掉所有由卡面静态度量组成的项，
 *   以及随之失效的 `weights.cardPoints`、`weights.risk`、
 *   `actions.activationPresenceValue` / `gaugeCardValue` / `reserveSlotValue`。
 * - 轮抽固定使用内置 BGA 赢家先验，删掉从不生效的 `cards[].draft` 与 legacy 开关。
 * - 只保留标准池 50 张基础牌；id 51–94、222 的牌基因在标准池对局里永远用不上。
 * - 骰子奖励从硬编码改为基因：`base.dice.summon / summonHandBonus / crystals /
 *   card / transmute / element`。
 * - 默认提高抽牌与唤能的权重（见 `DEFAULT_DICE`）。
 *
 * 基因总数 1435：
 *   weights 6 + actions 13 + dice 6 + cards.value 50 + cards.activation 50
 *   + elements 4 + thresholds 4 + timeBias 12 + cardTime 50×12
 *   + macro 9×2×5 + pairSynergy 50×4 + pairCounter 50×4×2
 *
 * 宏观/季节/配合的结构沿用 v3，因此直接复用 v3 的常量与类型。
 */
import { createHash } from 'node:crypto';
import { BASE_CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import { z } from 'zod';
import { AppError } from '../errors.js';
import {
  ELEMENTS,
  MACRO_FEATURES,
  MACRO_GROUPS,
  MACRO_SIDES,
  SEASON_COUNT,
  type MacroFeature,
  type MacroParams,
  type MacroSide,
  type PairCounter,
  type SeasonElement,
} from './schema3.js';

export const GENOME_V5_SCHEMA = 5 as const;
export const GENOME_V5_POLICY = 'heuristic-v5' as const;

/** 标准池 50 张基础牌（online chushou 与 A2 都用这个池）。 */
export const CARD_IDS: readonly number[] = Object.freeze(
  [...BASE_CARD_BY_ID.keys()].sort((left, right) => left - right),
);
const CARD_ID_SET = new Set(CARD_IDS);

export interface V5Weights {
  readonly crystal: number;
  readonly energy: number;
  readonly gauge: number;
  readonly hand: number;
  readonly tempo: number;
  readonly badge: number;
}

export interface V5Actions {
  readonly draftCostPenalty: number;
  readonly summonBase: number;
  readonly summonHandBonus: number;
  readonly summonCostPenalty: number;
  readonly summonGaugePenalty: number;
  readonly activationAmountValue: number;
  readonly activationTempoValue: number;
  readonly activationCostPenalty: number;
  readonly badgePenalty: number;
  readonly badge3Base: number;
  readonly badge3UsefulBonus: number;
  readonly endTurnBase: number;
  readonly crystalToEnergyValue: number;
}

export interface V5Dice {
  /** 唤能（骰面星标）基础值；没有手牌时也拿这个值。 */
  readonly summon: number;
  /** 有手牌时在 `summon` 上追加的值。 */
  readonly summonHandBonus: number;
  readonly crystals: number;
  /** 抽牌。 */
  readonly card: number;
  readonly transmute: number;
  /** 每个元素能量。 */
  readonly element: number;
}

export interface V5Thresholds {
  readonly minSummonScore: number;
  readonly endTurnBias: number;
  readonly saveEnergyMonth: number;
  readonly saveEnergyReserve: number;
}

export interface CardValue {
  readonly value: number;
  readonly activation: number;
}

export interface BaseGenomeV5 {
  readonly weights: V5Weights;
  readonly actions: V5Actions;
  readonly dice: V5Dice;
  readonly elements: Readonly<Record<SeasonElement, number>>;
  readonly thresholds: V5Thresholds;
  readonly cards: Readonly<Record<number, CardValue>>;
}

export interface GenomeV5Params {
  readonly schema: typeof GENOME_V5_SCHEMA;
  readonly game: 'seasons';
  readonly players: 2;
  readonly policy: typeof GENOME_V5_POLICY;
  readonly cardPoolHash: string;
  readonly base: BaseGenomeV5;
  readonly timeBias: readonly number[];
  readonly cardTime: Readonly<Record<number, readonly number[]>>;
  readonly macro: MacroParams;
  readonly pairSynergy: Readonly<Record<number, readonly number[]>>;
  readonly pairCounter: Readonly<Record<number, PairCounter>>;
}

export interface GenomeV5 {
  readonly id: string;
  readonly params: GenomeV5Params;
}

export const DEFAULT_WEIGHTS: V5Weights = Object.freeze({
  crystal: 0.8,
  energy: 0.6,
  gauge: 0.5,
  hand: 0.4,
  tempo: 0.7,
  badge: 0.3,
});

export const DEFAULT_ACTIONS: V5Actions = Object.freeze({
  draftCostPenalty: 5.0,
  summonBase: 4.5,
  summonHandBonus: 1.0,
  summonCostPenalty: 0.45,
  summonGaugePenalty: 0.6,
  activationAmountValue: 0.5,
  activationTempoValue: 0.2,
  activationCostPenalty: 0.4,
  badgePenalty: 2.2,
  badge3Base: 1.2,
  badge3UsefulBonus: 1.6,
  endTurnBase: 0.1,
  crystalToEnergyValue: 3.0,
});

/**
 * 骰子默认值。相对旧硬编码（抽牌 0.8、唤能 0.8/2.2、水晶取 weights.crystal）
 * 提高了抽牌与唤能；其余保持旧值。
 *
 * 2026-12-31 公平对照（r5 热启动、对 r5 600 局）：提高抽牌中性（50%），
 * 提高唤能会掉分（45.17%）。默认值仍按主设计保留，供进化/后续裁定。
 */
export const DEFAULT_DICE: V5Dice = Object.freeze({
  summon: 1.2,
  summonHandBonus: 1.8,
  crystals: 1.0,
  card: 1.6,
  transmute: 1.4,
  element: 1.2,
});

export const DEFAULT_THRESHOLDS: V5Thresholds = Object.freeze({
  minSummonScore: 0,
  endTurnBias: 0,
  saveEnergyMonth: 30,
  saveEnergyReserve: 6,
});

const WEIGHT_BOUNDS: Readonly<Record<keyof V5Weights, { min: number; max: number }>> = {
  crystal: { min: 0.1, max: 2.0 },
  energy: { min: 0.1, max: 2.0 },
  gauge: { min: 0, max: 2.0 },
  hand: { min: 0, max: 2.0 },
  tempo: { min: 0, max: 2.0 },
  badge: { min: 0, max: 2.0 },
};
const ACTION_BOUNDS = { min: 0, max: 10 } as const;
const DICE_BOUNDS = { min: 0, max: 10 } as const;
export const CARD_BOUNDS = {
  value: { min: -20, max: 20 },
  activation: { min: -6, max: 6 },
} as const;
const ELEMENT_BOUNDS = { min: -3, max: 3 } as const;
const THRESHOLD_BOUNDS: Readonly<Record<keyof V5Thresholds, { min: number; max: number }>> = {
  minSummonScore: { min: -10, max: 10 },
  endTurnBias: { min: -3, max: 3 },
  saveEnergyMonth: { min: 18, max: 36 },
  saveEnergyReserve: { min: 0, max: 12 },
};
const TIME_BIAS_BOUNDS = { min: -5, max: 5 } as const;
const CARD_TIME_BOUNDS = { min: -8, max: 8 } as const;
const MACRO_BOUNDS = { min: -8, max: 8 } as const;
const PAIR_BOUNDS = { min: -4, max: 4 } as const;

export type GeneGroup =
  | 'weights'
  | 'actions'
  | 'dice'
  | 'cards.value'
  | 'cards.activation'
  | 'elements'
  | 'thresholds'
  | 'timeBias'
  | 'cardTime'
  | 'macro'
  | 'pairSynergy'
  | 'pairCounter';

export interface GeneGroupSpec {
  readonly id: GeneGroup;
  readonly label: string;
  readonly count: number;
  readonly mutationProbability: number;
  readonly mutationSigma: number;
}

export const GENE_GROUP_SPECS: readonly GeneGroupSpec[] = Object.freeze([
  { id: 'weights', label: '全局权重', count: 6, mutationProbability: 0.7, mutationSigma: 0.25 },
  { id: 'actions', label: '动作常数', count: 13, mutationProbability: 0.35, mutationSigma: 0.15 },
  { id: 'dice', label: '骰子权重', count: 6, mutationProbability: 0.35, mutationSigma: 0.15 },
  { id: 'cards.value', label: '牌值', count: CARD_IDS.length, mutationProbability: 0.05, mutationSigma: 0.15 },
  {
    id: 'cards.activation',
    label: '激活残差',
    count: CARD_IDS.length,
    mutationProbability: 0.03,
    mutationSigma: 0.1,
  },
  { id: 'elements', label: '元素偏好', count: 4, mutationProbability: 0.3, mutationSigma: 0.2 },
  { id: 'thresholds', label: '阈值', count: 4, mutationProbability: 0.5, mutationSigma: 0.2 },
  { id: 'timeBias', label: '季节偏置', count: SEASON_COUNT, mutationProbability: 0.2, mutationSigma: 0.1 },
  {
    id: 'cardTime',
    label: '牌 × 季节',
    count: CARD_IDS.length * SEASON_COUNT,
    mutationProbability: 0.03,
    mutationSigma: 0.02,
  },
  {
    id: 'macro',
    label: '宏观状态',
    count: MACRO_GROUPS.length * MACRO_SIDES.length * MACRO_FEATURES.length,
    mutationProbability: 0.2,
    mutationSigma: 0.1,
  },
  {
    id: 'pairSynergy',
    label: '牌牌协同',
    count: CARD_IDS.length * 4,
    mutationProbability: 0.02,
    mutationSigma: 0.02,
  },
  {
    id: 'pairCounter',
    label: '牌牌克制',
    count: CARD_IDS.length * 4 * 2,
    mutationProbability: 0.02,
    mutationSigma: 0.02,
  },
]);

export interface GeneSpec {
  readonly key: string;
  readonly group: GeneGroup;
  readonly min: number;
  readonly max: number;
  readonly defaultValue: number;
  readonly mutationProbability: number;
  readonly mutationSigma: number;
}

function buildGeneSpecs(): GeneSpec[] {
  const specs: GeneSpec[] = [];
  const push = (spec: GeneSpec): void => {
    specs.push(spec);
  };
  for (const key of Object.keys(DEFAULT_WEIGHTS) as (keyof V5Weights)[]) {
    push({
      key: `weights.${key}`,
      group: 'weights',
      ...WEIGHT_BOUNDS[key],
      defaultValue: DEFAULT_WEIGHTS[key],
      mutationProbability: 0.7,
      mutationSigma: 0.25,
    });
  }
  for (const key of Object.keys(DEFAULT_ACTIONS) as (keyof V5Actions)[]) {
    push({
      key: `actions.${key}`,
      group: 'actions',
      ...ACTION_BOUNDS,
      defaultValue: DEFAULT_ACTIONS[key],
      mutationProbability: 0.35,
      mutationSigma: 0.15,
    });
  }
  for (const key of Object.keys(DEFAULT_DICE) as (keyof V5Dice)[]) {
    push({
      key: `dice.${key}`,
      group: 'dice',
      ...DICE_BOUNDS,
      defaultValue: DEFAULT_DICE[key],
      mutationProbability: 0.35,
      mutationSigma: 0.15,
    });
  }
  for (const id of CARD_IDS) {
    push({
      key: `cards.${id}.value`,
      group: 'cards.value',
      ...CARD_BOUNDS.value,
      defaultValue: 0,
      mutationProbability: 0.05,
      mutationSigma: 0.15,
    });
    push({
      key: `cards.${id}.activation`,
      group: 'cards.activation',
      ...CARD_BOUNDS.activation,
      defaultValue: 0,
      mutationProbability: 0.03,
      mutationSigma: 0.1,
    });
  }
  for (const element of ELEMENTS) {
    push({
      key: `elements.${element}`,
      group: 'elements',
      ...ELEMENT_BOUNDS,
      defaultValue: 0,
      mutationProbability: 0.3,
      mutationSigma: 0.2,
    });
  }
  for (const key of Object.keys(DEFAULT_THRESHOLDS) as (keyof V5Thresholds)[]) {
    push({
      key: `thresholds.${key}`,
      group: 'thresholds',
      ...THRESHOLD_BOUNDS[key],
      defaultValue: DEFAULT_THRESHOLDS[key],
      mutationProbability: 0.5,
      mutationSigma: 0.2,
    });
  }
  for (let season = 0; season < SEASON_COUNT; season += 1) {
    push({
      key: `timeBias.${season}`,
      group: 'timeBias',
      ...TIME_BIAS_BOUNDS,
      defaultValue: 0,
      mutationProbability: 0.2,
      mutationSigma: 0.1,
    });
  }
  for (const id of CARD_IDS) {
    for (let season = 0; season < SEASON_COUNT; season += 1) {
      push({
        key: `cardTime.${id}.${season}`,
        group: 'cardTime',
        ...CARD_TIME_BOUNDS,
        defaultValue: 0,
        mutationProbability: 0.03,
        mutationSigma: 0.02,
      });
    }
  }
  for (const group of MACRO_GROUPS) {
    for (const side of MACRO_SIDES) {
      for (const feature of MACRO_FEATURES) {
        push({
          key: `macro.${group}.${side}.${feature}`,
          group: 'macro',
          ...MACRO_BOUNDS,
          defaultValue: 0,
          mutationProbability: 0.2,
          mutationSigma: 0.1,
        });
      }
    }
  }
  for (const id of CARD_IDS) {
    for (let index = 0; index < 4; index += 1) {
      push({
        key: `pairSynergy.${id}.${index}`,
        group: 'pairSynergy',
        ...PAIR_BOUNDS,
        defaultValue: 0,
        mutationProbability: 0.02,
        mutationSigma: 0.02,
      });
    }
  }
  for (const id of CARD_IDS) {
    for (const direction of ['out', 'in'] as const) {
      for (let index = 0; index < 4; index += 1) {
        push({
          key: `pairCounter.${id}.${direction}.${index}`,
          group: 'pairCounter',
          ...PAIR_BOUNDS,
          defaultValue: 0,
          mutationProbability: 0.02,
          mutationSigma: 0.02,
        });
      }
    }
  }
  return specs;
}

export const GENE_SPECS: readonly GeneSpec[] = Object.freeze(buildGeneSpecs());
export const GENE_COUNT = GENE_SPECS.length;
export const EXPECTED_GENE_COUNT = 1435;

if (GENE_COUNT !== EXPECTED_GENE_COUNT) {
  throw new Error(`Genome v5 基因数错误：期望 ${EXPECTED_GENE_COUNT}，实际 ${GENE_COUNT}`);
}

const CARD_POOL_HASH = `sha256:${createHash('sha256')
  .update(
    JSON.stringify(
      CARD_IDS.map((id) => {
        const def = BASE_CARD_BY_ID.get(id);
        if (!def) throw new Error(`BASE_CARD_BY_ID 缺少 ${id}`);
        return {
          id,
          type: def.type,
          points: def.points,
          cost: {
            water: def.cost.water ?? 0,
            air: def.cost.air ?? 0,
            fire: def.cost.fire ?? 0,
            earth: def.cost.earth ?? 0,
          },
          costFlexible: def.costFlexible
            ? {
                min: def.costFlexible.min,
                max: def.costFlexible.max,
                maxPerType: def.costFlexible.maxPerType ?? null,
              }
            : null,
        };
      }),
    ),
  )
  .digest('hex')}`;

export { CARD_POOL_HASH };

function zeros(count: number): number[] {
  return Array.from({ length: count }, () => 0);
}

function defaultElements(): Record<SeasonElement, number> {
  return { water: 0, air: 0, fire: 0, earth: 0 };
}

function defaultCards(): Record<number, CardValue> {
  const cards: Record<number, CardValue> = {};
  for (const id of CARD_IDS) cards[id] = { value: 0, activation: 0 };
  return cards;
}

function defaultMacroVector(): Record<MacroFeature, number> {
  return { magicItems: 0, familiars: 0, crystals: 0, gauge: 0, hand: 0 };
}

function defaultMacro(): MacroParams {
  const macro = {} as Record<string, { self: Record<MacroFeature, number>; opp: Record<MacroFeature, number> }>;
  for (const group of MACRO_GROUPS) macro[group] = { self: defaultMacroVector(), opp: defaultMacroVector() };
  return macro as MacroParams;
}

function defaultCardTime(): Record<number, readonly number[]> {
  const table: Record<number, readonly number[]> = {};
  for (const id of CARD_IDS) table[id] = zeros(SEASON_COUNT);
  return table;
}

function defaultPairSynergy(): Record<number, readonly number[]> {
  const table: Record<number, readonly number[]> = {};
  for (const id of CARD_IDS) table[id] = zeros(4);
  return table;
}

function defaultPairCounter(): Record<number, PairCounter> {
  const table: Record<number, PairCounter> = {};
  for (const id of CARD_IDS) table[id] = { out: zeros(4), in: zeros(4) };
  return table;
}

export function defaultGenomeV5Params(): GenomeV5Params {
  return {
    schema: GENOME_V5_SCHEMA,
    game: 'seasons',
    players: 2,
    policy: GENOME_V5_POLICY,
    cardPoolHash: CARD_POOL_HASH,
    base: {
      weights: DEFAULT_WEIGHTS,
      actions: DEFAULT_ACTIONS,
      dice: DEFAULT_DICE,
      elements: defaultElements(),
      thresholds: DEFAULT_THRESHOLDS,
      cards: defaultCards(),
    },
    timeBias: zeros(SEASON_COUNT),
    cardTime: defaultCardTime(),
    macro: defaultMacro(),
    pairSynergy: defaultPairSynergy(),
    pairCounter: defaultPairCounter(),
  };
}

const num = z.number().finite();

const weightsSchema = z
  .object({
    crystal: num,
    energy: num,
    gauge: num,
    hand: num,
    tempo: num,
    badge: num,
  })
  .strict();

const actionsSchema = z
  .object({
    draftCostPenalty: num,
    summonBase: num,
    summonHandBonus: num,
    summonCostPenalty: num,
    summonGaugePenalty: num,
    activationAmountValue: num,
    activationTempoValue: num,
    activationCostPenalty: num,
    badgePenalty: num,
    badge3Base: num,
    badge3UsefulBonus: num,
    endTurnBase: num,
    crystalToEnergyValue: num,
  })
  .strict();

const diceSchema = z
  .object({
    summon: num,
    summonHandBonus: num,
    crystals: num,
    card: num,
    transmute: num,
    element: num,
  })
  .strict();

const elementsSchema = z.object({ water: num, air: num, fire: num, earth: num }).strict();

const thresholdsSchema = z
  .object({
    minSummonScore: num,
    endTurnBias: num,
    saveEnergyMonth: num,
    saveEnergyReserve: num,
  })
  .strict();

const residualSchema = z.object({ value: num, activation: num }).strict();

const baseSchema = z
  .object({
    weights: weightsSchema.partial().optional(),
    actions: actionsSchema.partial().optional(),
    dice: diceSchema.partial().optional(),
    elements: elementsSchema.partial().optional(),
    thresholds: thresholdsSchema.partial().optional(),
    cards: z.record(z.string(), residualSchema.partial()).optional(),
  })
  .strict()
  .optional();

const macroVectorSchema = z
  .object({ magicItems: num, familiars: num, crystals: num, gauge: num, hand: num })
  .strict();

const macroSideSchema = z
  .object({ self: macroVectorSchema.partial().optional(), opp: macroVectorSchema.partial().optional() })
  .strict();

const macroSchema = z
  .object({
    draft_magic: macroSideSchema.optional(),
    draft_familiar: macroSideSchema.optional(),
    summon_magic: macroSideSchema.optional(),
    summon_familiar: macroSideSchema.optional(),
    activate: macroSideSchema.optional(),
    transmute: macroSideSchema.optional(),
    badge: macroSideSchema.optional(),
    endTurn: macroSideSchema.optional(),
    choice: macroSideSchema.optional(),
  })
  .strict()
  .optional();

const rawGenomeV5Schema = z
  .object({
    schema: z.literal(GENOME_V5_SCHEMA),
    game: z.literal('seasons'),
    players: z.literal(2),
    policy: z.literal(GENOME_V5_POLICY),
    cardPoolHash: z.string().regex(/^sha256:[0-9a-f]{64}$/),
    base: baseSchema,
    timeBias: z.array(num).length(SEASON_COUNT).optional(),
    cardTime: z.record(z.string(), z.array(num).length(SEASON_COUNT)).optional(),
    macro: macroSchema,
    pairSynergy: z.record(z.string(), z.array(num).length(4)).optional(),
    pairCounter: z
      .record(z.string(), z.object({ out: z.array(num).length(4), in: z.array(num).length(4) }).strict())
      .optional(),
  })
  .strict();

type RawGenomeV5 = z.infer<typeof rawGenomeV5Schema>;

function fail(path: string, message: string): never {
  throw new AppError('ERR_CONFIG', `${path}: ${message}`);
}

function rawParams(input: unknown): Record<string, unknown> {
  if (typeof input !== 'object' || input === null || Array.isArray(input)) fail('genome', '必须是对象');
  const record = input as Record<string, unknown>;
  if (
    'params' in record &&
    typeof record.params === 'object' &&
    record.params !== null &&
    !('base' in record)
  ) {
    return record.params as Record<string, unknown>;
  }
  return record;
}

function bounded(path: string, value: number, bounds: { min: number; max: number }): number {
  if (value < bounds.min || value > bounds.max) {
    fail(path, `值 ${value} 超出范围 [${bounds.min}, ${bounds.max}]`);
  }
  return value;
}

function assertCardKeys(record: Record<string, unknown> | undefined, path: string): void {
  if (!record) return;
  for (const key of Object.keys(record)) {
    if (!/^\d+$/.test(key) || !CARD_ID_SET.has(Number(key))) {
      fail(`${path}.${key}`, '不是标准池卡牌 id');
    }
  }
}

function normalizeWeights(raw: RawGenomeV5['base']): V5Weights {
  const source = raw?.weights ?? {};
  const weights = {} as Record<keyof V5Weights, number>;
  for (const key of Object.keys(DEFAULT_WEIGHTS) as (keyof V5Weights)[]) {
    weights[key] = bounded(`base.weights.${key}`, source[key] ?? DEFAULT_WEIGHTS[key], WEIGHT_BOUNDS[key]);
  }
  return weights;
}

function normalizeActions(raw: RawGenomeV5['base']): V5Actions {
  const source = raw?.actions ?? {};
  const actions = {} as Record<keyof V5Actions, number>;
  for (const key of Object.keys(DEFAULT_ACTIONS) as (keyof V5Actions)[]) {
    actions[key] = bounded(`base.actions.${key}`, source[key] ?? DEFAULT_ACTIONS[key], ACTION_BOUNDS);
  }
  return actions;
}

function normalizeDice(raw: RawGenomeV5['base']): V5Dice {
  const source = raw?.dice ?? {};
  const dice = {} as Record<keyof V5Dice, number>;
  for (const key of Object.keys(DEFAULT_DICE) as (keyof V5Dice)[]) {
    dice[key] = bounded(`base.dice.${key}`, source[key] ?? DEFAULT_DICE[key], DICE_BOUNDS);
  }
  return dice;
}

function normalizeElements(raw: RawGenomeV5['base']): Record<SeasonElement, number> {
  const source = raw?.elements ?? {};
  const elements = {} as Record<SeasonElement, number>;
  for (const element of ELEMENTS) {
    elements[element] = bounded(`base.elements.${element}`, source[element] ?? 0, ELEMENT_BOUNDS);
  }
  return elements;
}

function normalizeThresholds(raw: RawGenomeV5['base']): V5Thresholds {
  const source = raw?.thresholds ?? {};
  const thresholds = {} as Record<keyof V5Thresholds, number>;
  for (const key of Object.keys(DEFAULT_THRESHOLDS) as (keyof V5Thresholds)[]) {
    const value = source[key] ?? DEFAULT_THRESHOLDS[key];
    thresholds[key] = bounded(`base.thresholds.${key}`, value, THRESHOLD_BOUNDS[key]);
  }
  return thresholds;
}

function normalizeCards(raw: RawGenomeV5['base']): Record<number, CardValue> {
  assertCardKeys(raw?.cards, 'base.cards');
  const cards: Record<number, CardValue> = {};
  for (const id of CARD_IDS) {
    const source = raw?.cards?.[String(id)] ?? {};
    cards[id] = {
      value: bounded(`base.cards.${id}.value`, source.value ?? 0, CARD_BOUNDS.value),
      activation: bounded(`base.cards.${id}.activation`, source.activation ?? 0, CARD_BOUNDS.activation),
    };
  }
  return cards;
}

function normalizeMacroVector(
  source: { readonly [K in MacroFeature]?: number | undefined } | undefined,
  path: string,
): Record<MacroFeature, number> {
  const vector = {} as Record<MacroFeature, number>;
  for (const feature of MACRO_FEATURES) {
    vector[feature] = bounded(`${path}.${feature}`, source?.[feature] ?? 0, MACRO_BOUNDS);
  }
  return vector;
}

function normalizeMacro(raw: RawGenomeV5['macro']): MacroParams {
  const macro = {} as Record<string, { self: Record<MacroFeature, number>; opp: Record<MacroFeature, number> }>;
  for (const group of MACRO_GROUPS) {
    const source = raw?.[group];
    macro[group] = {
      self: normalizeMacroVector(source?.self, `macro.${group}.self`),
      opp: normalizeMacroVector(source?.opp, `macro.${group}.opp`),
    };
  }
  return macro as MacroParams;
}

function normalizeVector(
  path: string,
  source: readonly number[] | undefined,
  length: number,
  bounds: { min: number; max: number },
): number[] {
  const values = source ?? zeros(length);
  if (values.length !== length) fail(path, `长度应为 ${length}，实际 ${values.length}`);
  return values.map((value, index) => bounded(`${path}.${index}`, value, bounds));
}

export function normalizeGenomeV5(input: unknown): GenomeV5Params {
  const raw = rawGenomeV5Schema.parse(rawParams(input));
  if (raw.cardPoolHash !== CARD_POOL_HASH) {
    fail('cardPoolHash', `卡池指纹不匹配：参数 ${raw.cardPoolHash}，当前 ${CARD_POOL_HASH}`);
  }
  assertCardKeys(raw.cardTime, 'cardTime');
  assertCardKeys(raw.pairSynergy, 'pairSynergy');
  assertCardKeys(raw.pairCounter, 'pairCounter');

  const cardTime: Record<number, readonly number[]> = {};
  const pairSynergy: Record<number, readonly number[]> = {};
  const pairCounter: Record<number, PairCounter> = {};
  for (const id of CARD_IDS) {
    cardTime[id] = normalizeVector(`cardTime.${id}`, raw.cardTime?.[String(id)], SEASON_COUNT, CARD_TIME_BOUNDS);
    pairSynergy[id] = normalizeVector(`pairSynergy.${id}`, raw.pairSynergy?.[String(id)], 4, PAIR_BOUNDS);
    const source = raw.pairCounter?.[String(id)];
    pairCounter[id] = {
      out: normalizeVector(`pairCounter.${id}.out`, source?.out, 4, PAIR_BOUNDS),
      in: normalizeVector(`pairCounter.${id}.in`, source?.in, 4, PAIR_BOUNDS),
    };
  }

  return {
    schema: GENOME_V5_SCHEMA,
    game: 'seasons',
    players: 2,
    policy: GENOME_V5_POLICY,
    cardPoolHash: CARD_POOL_HASH,
    base: {
      weights: normalizeWeights(raw.base),
      actions: normalizeActions(raw.base),
      dice: normalizeDice(raw.base),
      elements: normalizeElements(raw.base),
      thresholds: normalizeThresholds(raw.base),
      cards: normalizeCards(raw.base),
    },
    timeBias: normalizeVector('timeBias', raw.timeBias, SEASON_COUNT, TIME_BIAS_BOUNDS),
    cardTime,
    macro: normalizeMacro(raw.macro),
    pairSynergy,
    pairCounter,
  };
}

function orderedWeights(weights: V5Weights): Record<string, number> {
  return {
    crystal: weights.crystal,
    energy: weights.energy,
    gauge: weights.gauge,
    hand: weights.hand,
    tempo: weights.tempo,
    badge: weights.badge,
  };
}

function orderedActions(actions: V5Actions): Record<string, number> {
  return {
    draftCostPenalty: actions.draftCostPenalty,
    summonBase: actions.summonBase,
    summonHandBonus: actions.summonHandBonus,
    summonCostPenalty: actions.summonCostPenalty,
    summonGaugePenalty: actions.summonGaugePenalty,
    activationAmountValue: actions.activationAmountValue,
    activationTempoValue: actions.activationTempoValue,
    activationCostPenalty: actions.activationCostPenalty,
    badgePenalty: actions.badgePenalty,
    badge3Base: actions.badge3Base,
    badge3UsefulBonus: actions.badge3UsefulBonus,
    endTurnBase: actions.endTurnBase,
    crystalToEnergyValue: actions.crystalToEnergyValue,
  };
}

function orderedDice(dice: V5Dice): Record<string, number> {
  return {
    summon: dice.summon,
    summonHandBonus: dice.summonHandBonus,
    crystals: dice.crystals,
    card: dice.card,
    transmute: dice.transmute,
    element: dice.element,
  };
}

function orderedCards(cards: Readonly<Record<number, CardValue>>): Record<string, unknown> {
  const ordered: Record<string, unknown> = {};
  for (const id of CARD_IDS) {
    const card = cards[id];
    if (!card) throw new Error(`缺少卡牌数值 ${id}`);
    ordered[String(id)] = { value: card.value, activation: card.activation };
  }
  return ordered;
}

function orderedMacroVector(vector: Record<MacroFeature, number>): Record<string, number> {
  return {
    magicItems: vector.magicItems,
    familiars: vector.familiars,
    crystals: vector.crystals,
    gauge: vector.gauge,
    hand: vector.hand,
  };
}

/** 固定键顺序的 JSON 对象；id 哈希与序列化都基于它。 */
export function canonicalGenomeV5Object(params: GenomeV5Params): Record<string, unknown> {
  const cardTime: Record<string, unknown> = {};
  const pairSynergy: Record<string, unknown> = {};
  const pairCounter: Record<string, unknown> = {};
  for (const id of CARD_IDS) {
    const time = params.cardTime[id];
    const synergy = params.pairSynergy[id];
    const counter = params.pairCounter[id];
    if (!time || !synergy || !counter) throw new Error(`缺少卡牌向量 ${id}`);
    cardTime[String(id)] = [...time];
    pairSynergy[String(id)] = [...synergy];
    pairCounter[String(id)] = { out: [...counter.out], in: [...counter.in] };
  }
  const macro: Record<string, unknown> = {};
  for (const group of MACRO_GROUPS) {
    const entry = params.macro[group];
    macro[group] = {
      self: orderedMacroVector(entry.self),
      opp: orderedMacroVector(entry.opp),
    };
  }
  return {
    schema: params.schema,
    game: params.game,
    players: params.players,
    policy: params.policy,
    cardPoolHash: params.cardPoolHash,
    base: {
      weights: orderedWeights(params.base.weights),
      actions: orderedActions(params.base.actions),
      dice: orderedDice(params.base.dice),
      elements: {
        water: params.base.elements.water,
        air: params.base.elements.air,
        fire: params.base.elements.fire,
        earth: params.base.elements.earth,
      },
      thresholds: {
        minSummonScore: params.base.thresholds.minSummonScore,
        endTurnBias: params.base.thresholds.endTurnBias,
        saveEnergyMonth: params.base.thresholds.saveEnergyMonth,
        saveEnergyReserve: params.base.thresholds.saveEnergyReserve,
      },
      cards: orderedCards(params.base.cards),
    },
    timeBias: [...params.timeBias],
    cardTime,
    macro,
    pairSynergy,
    pairCounter,
  };
}

export function canonicalGenomeV5(params: GenomeV5Params): string {
  return JSON.stringify(canonicalGenomeV5Object(params));
}

export function genomeV5Id(params: GenomeV5Params): string {
  return createHash('sha256').update(canonicalGenomeV5(params)).digest('hex').slice(0, 16);
}

export function makeGenomeV5(input: unknown): GenomeV5 {
  const params = normalizeGenomeV5(input);
  return { id: genomeV5Id(params), params };
}

export function parseGenomeV5(input: unknown): GenomeV5Params {
  return normalizeGenomeV5(input);
}

export function geneSpecMap(): ReadonlyMap<string, GeneSpec> {
  return new Map(GENE_SPECS.map((spec) => [spec.key, spec]));
}

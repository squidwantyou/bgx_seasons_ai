/**
 * Genome v3 的注册表与 schema。
 *
 * 这里只定义“基因长什么样、默认值/边界是什么、如何规范化与哈希”，
 * 不参与打分。这样注册表可以先独立验收，再逐步接到 features。
 *
 * 规模（2699）：
 *   base 317 + cardTime 95×12 + timeBias 12 + macro 90
 *   + pairSynergy 95×4 + pairCounter 95×4×2
 */
import { createHash } from 'node:crypto';
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import type { Element } from '@bgx/seasons/protocol/seasons';
import { z } from 'zod';
import { AppError } from '../errors.js';
import { DEFAULT_WEIGHTS, type PolicyWeights } from './params.js';

export const GENOME_V3_SCHEMA = 3 as const;
export const GENOME_V3_POLICY = 'heuristic-v3' as const;
export const SEASON_COUNT = 12 as const;
export const MACRO_GROUPS = [
  'draft_magic',
  'draft_familiar',
  'summon_magic',
  'summon_familiar',
  'activate',
  'transmute',
  'badge',
  'endTurn',
  'choice',
] as const;
export type MacroGroup = (typeof MACRO_GROUPS)[number];

export const MACRO_FEATURES = ['magicItems', 'familiars', 'crystals', 'gauge', 'hand'] as const;
export type MacroFeature = (typeof MACRO_FEATURES)[number];

export const MACRO_SIDES = ['self', 'opp'] as const;
export type MacroSide = (typeof MACRO_SIDES)[number];

export const ELEMENTS = ['water', 'air', 'fire', 'earth'] as const;
export type SeasonElement = (typeof ELEMENTS)[number];

/** 95 张牌，按 printed id 数值升序；id 222 是 promo。 */
export const CARD_IDS: readonly number[] = Object.freeze(
  [...CARD_BY_ID.keys()].sort((left, right) => left - right),
);
const CARD_ID_SET = new Set(CARD_IDS);

export interface ActionParams {
  readonly activationPresenceValue: number;
  readonly gaugeCardValue: number;
  readonly draftCostPenalty: number;
  readonly summonBase: number;
  readonly summonHandBonus: number;
  readonly summonCostPenalty: number;
  readonly summonGaugePenalty: number;
  readonly activationAmountValue: number;
  readonly activationTempoValue: number;
  readonly activationCostPenalty: number;
  readonly reserveSlotValue: number;
  readonly badgePenalty: number;
  readonly badge3Base: number;
  readonly badge3UsefulBonus: number;
  readonly endTurnBase: number;
  readonly crystalToEnergyValue: number;
}

export interface V3Thresholds {
  readonly minSummonScore: number;
  readonly endTurnBias: number;
  readonly saveEnergyMonth: number;
  readonly saveEnergyReserve: number;
}

export interface CardResidual {
  readonly value: number;
  readonly draft: number;
  readonly activation: number;
}

export interface BaseGenome {
  readonly weights: PolicyWeights;
  readonly actions: ActionParams;
  readonly elements: Readonly<Record<SeasonElement, number>>;
  readonly thresholds: V3Thresholds;
  readonly cards: Readonly<Record<number, CardResidual>>;
}

export interface MacroVector {
  readonly magicItems: number;
  readonly familiars: number;
  readonly crystals: number;
  readonly gauge: number;
  readonly hand: number;
}

export interface MacroSideTable {
  readonly self: MacroVector;
  readonly opp: MacroVector;
}

export type MacroParams = Readonly<Record<MacroGroup, MacroSideTable>>;

export interface PairCounter {
  readonly out: readonly number[];
  readonly in: readonly number[];
}

export interface GenomeV3Params {
  readonly schema: typeof GENOME_V3_SCHEMA;
  readonly game: 'seasons';
  readonly players: 2;
  readonly policy: typeof GENOME_V3_POLICY;
  readonly cardPoolHash: string;
  readonly base: BaseGenome;
  readonly timeBias: readonly number[];
  readonly cardTime: Readonly<Record<number, readonly number[]>>;
  readonly macro: MacroParams;
  readonly pairSynergy: Readonly<Record<number, readonly number[]>>;
  readonly pairCounter: Readonly<Record<number, PairCounter>>;
}

export interface GenomeV3 {
  readonly id: string;
  readonly params: GenomeV3Params;
}

export const DEFAULT_ACTIONS: ActionParams = Object.freeze({
  activationPresenceValue: 0.8,
  gaugeCardValue: 4.5,
  draftCostPenalty: 5.0,
  summonBase: 4.5,
  summonHandBonus: 1.0,
  summonCostPenalty: 0.45,
  summonGaugePenalty: 0.6,
  activationAmountValue: 0.5,
  activationTempoValue: 0.2,
  activationCostPenalty: 0.4,
  reserveSlotValue: 1.0,
  badgePenalty: 2.2,
  badge3Base: 1.2,
  badge3UsefulBonus: 1.6,
  endTurnBase: 0.1,
  crystalToEnergyValue: 3.0,
});

export const DEFAULT_THRESHOLDS: V3Thresholds = Object.freeze({
  minSummonScore: 0,
  endTurnBias: 0,
  saveEnergyMonth: 30,
  saveEnergyReserve: 6,
});

const WEIGHT_BOUNDS: Readonly<Record<keyof PolicyWeights, { min: number; max: number }>> = {
  cardPoints: { min: 0.2, max: 2.5 },
  crystal: { min: 0.1, max: 2.0 },
  energy: { min: 0.1, max: 2.0 },
  gauge: { min: 0, max: 2.0 },
  hand: { min: 0, max: 2.0 },
  tempo: { min: 0, max: 2.0 },
  badge: { min: 0, max: 2.0 },
  risk: { min: -2.0, max: 0 },
};

const ACTION_BOUNDS = { min: 0, max: 10 } as const;
const CARD_BOUNDS = {
  value: { min: -10, max: 10 },
  draft: { min: -8, max: 8 },
  activation: { min: -6, max: 6 },
} as const;
const ELEMENT_BOUNDS = { min: -3, max: 3 } as const;
const THRESHOLD_BOUNDS: Readonly<Record<keyof V3Thresholds, { min: number; max: number }>> = {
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
  | 'cards.value'
  | 'cards.draft'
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
  { id: 'weights', label: '全局权重', count: 8, mutationProbability: 0.7, mutationSigma: 0.25 },
  { id: 'actions', label: '动作常数', count: 16, mutationProbability: 0.35, mutationSigma: 0.15 },
  { id: 'cards.value', label: '牌值残差', count: CARD_IDS.length, mutationProbability: 0.05, mutationSigma: 0.15 },
  { id: 'cards.draft', label: '轮抽残差', count: CARD_IDS.length, mutationProbability: 0.05, mutationSigma: 0.15 },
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

  for (const key of Object.keys(DEFAULT_WEIGHTS) as (keyof PolicyWeights)[]) {
    const bounds = WEIGHT_BOUNDS[key];
    push({
      key: `weights.${key}`,
      group: 'weights',
      min: bounds.min,
      max: bounds.max,
      defaultValue: DEFAULT_WEIGHTS[key],
      mutationProbability: 0.7,
      mutationSigma: 0.25,
    });
  }
  for (const key of Object.keys(DEFAULT_ACTIONS) as (keyof ActionParams)[]) {
    push({
      key: `actions.${key}`,
      group: 'actions',
      min: ACTION_BOUNDS.min,
      max: ACTION_BOUNDS.max,
      defaultValue: DEFAULT_ACTIONS[key],
      mutationProbability: 0.35,
      mutationSigma: 0.15,
    });
  }
  for (const id of CARD_IDS) {
    push({
      key: `cards.${id}.value`,
      group: 'cards.value',
      min: CARD_BOUNDS.value.min,
      max: CARD_BOUNDS.value.max,
      defaultValue: 0,
      mutationProbability: 0.05,
      mutationSigma: 0.15,
    });
    push({
      key: `cards.${id}.draft`,
      group: 'cards.draft',
      min: CARD_BOUNDS.draft.min,
      max: CARD_BOUNDS.draft.max,
      defaultValue: 0,
      mutationProbability: 0.05,
      mutationSigma: 0.15,
    });
    push({
      key: `cards.${id}.activation`,
      group: 'cards.activation',
      min: CARD_BOUNDS.activation.min,
      max: CARD_BOUNDS.activation.max,
      defaultValue: 0,
      mutationProbability: 0.03,
      mutationSigma: 0.1,
    });
  }
  for (const element of ELEMENTS) {
    push({
      key: `elements.${element}`,
      group: 'elements',
      min: ELEMENT_BOUNDS.min,
      max: ELEMENT_BOUNDS.max,
      defaultValue: 0,
      mutationProbability: 0.3,
      mutationSigma: 0.2,
    });
  }
  for (const key of Object.keys(DEFAULT_THRESHOLDS) as (keyof V3Thresholds)[]) {
    const bounds = THRESHOLD_BOUNDS[key];
    push({
      key: `thresholds.${key}`,
      group: 'thresholds',
      min: bounds.min,
      max: bounds.max,
      defaultValue: DEFAULT_THRESHOLDS[key],
      mutationProbability: 0.5,
      mutationSigma: 0.2,
    });
  }
  for (let season = 0; season < SEASON_COUNT; season += 1) {
    push({
      key: `timeBias.${season}`,
      group: 'timeBias',
      min: TIME_BIAS_BOUNDS.min,
      max: TIME_BIAS_BOUNDS.max,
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
        min: CARD_TIME_BOUNDS.min,
        max: CARD_TIME_BOUNDS.max,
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
          min: MACRO_BOUNDS.min,
          max: MACRO_BOUNDS.max,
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
        min: PAIR_BOUNDS.min,
        max: PAIR_BOUNDS.max,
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
          min: PAIR_BOUNDS.min,
          max: PAIR_BOUNDS.max,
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
export const EXPECTED_GENE_COUNT = 2699;

if (GENE_COUNT !== EXPECTED_GENE_COUNT) {
  throw new Error(`Genome v3 基因数错误：期望 ${EXPECTED_GENE_COUNT}，实际 ${GENE_COUNT}`);
}

const cardPoolHash = ((): string => {
  const rows = CARD_IDS.map((id) => {
    const def = CARD_BY_ID.get(id);
    if (!def) throw new Error(`CARD_BY_ID 缺少 ${id}`);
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
  });
  return `sha256:${createHash('sha256').update(JSON.stringify(rows)).digest('hex')}`;
})();

export const CARD_POOL_HASH = cardPoolHash;

function zeros(count: number): number[] {
  return Array.from({ length: count }, () => 0);
}

function defaultElements(): Record<SeasonElement, number> {
  return { water: 0, air: 0, fire: 0, earth: 0 };
}

function defaultCards(): Record<number, CardResidual> {
  const cards: Record<number, CardResidual> = {};
  for (const id of CARD_IDS) {
    cards[id] = { value: 0, draft: 0, activation: 0 };
  }
  return cards;
}

function defaultMacroVector(): MacroVector {
  return { magicItems: 0, familiars: 0, crystals: 0, gauge: 0, hand: 0 };
}

function defaultMacro(): Record<MacroGroup, MacroSideTable> {
  const macro = {} as Record<MacroGroup, MacroSideTable>;
  for (const group of MACRO_GROUPS) {
    macro[group] = { self: defaultMacroVector(), opp: defaultMacroVector() };
  }
  return macro;
}

function defaultCardTime(): Record<number, readonly number[]> {
  const table: Record<number, readonly number[]> = {};
  for (const id of CARD_IDS) {
    table[id] = zeros(SEASON_COUNT);
  }
  return table;
}

function defaultPairSynergy(): Record<number, readonly number[]> {
  const table: Record<number, readonly number[]> = {};
  for (const id of CARD_IDS) {
    table[id] = zeros(4);
  }
  return table;
}

function defaultPairCounter(): Record<number, PairCounter> {
  const table: Record<number, PairCounter> = {};
  for (const id of CARD_IDS) {
    table[id] = { out: zeros(4), in: zeros(4) };
  }
  return table;
}

export function defaultGenomeV3Params(): GenomeV3Params {
  return {
    schema: GENOME_V3_SCHEMA,
    game: 'seasons',
    players: 2,
    policy: GENOME_V3_POLICY,
    cardPoolHash: CARD_POOL_HASH,
    base: {
      weights: DEFAULT_WEIGHTS,
      actions: DEFAULT_ACTIONS,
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
    cardPoints: num,
    crystal: num,
    energy: num,
    gauge: num,
    hand: num,
    tempo: num,
    badge: num,
    risk: num,
  })
  .strict();

const actionsSchema = z
  .object({
    activationPresenceValue: num,
    gaugeCardValue: num,
    draftCostPenalty: num,
    summonBase: num,
    summonHandBonus: num,
    summonCostPenalty: num,
    summonGaugePenalty: num,
    activationAmountValue: num,
    activationTempoValue: num,
    activationCostPenalty: num,
    reserveSlotValue: num,
    badgePenalty: num,
    badge3Base: num,
    badge3UsefulBonus: num,
    endTurnBase: num,
    crystalToEnergyValue: num,
  })
  .strict();

const elementsSchema = z
  .object({ water: num, air: num, fire: num, earth: num })
  .strict();

const thresholdsSchema = z
  .object({
    minSummonScore: num,
    endTurnBias: num,
    saveEnergyMonth: num,
    saveEnergyReserve: num,
  })
  .strict();

const residualSchema = z.object({ value: num, draft: num, activation: num }).strict();

const baseSchema = z
  .object({
    weights: weightsSchema.partial().optional(),
    actions: actionsSchema.partial().optional(),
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

const rawGenomeV3Schema = z
  .object({
    schema: z.literal(3),
    game: z.literal('seasons'),
    players: z.literal(2),
    policy: z.literal(GENOME_V3_POLICY),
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

type RawGenomeV3 = z.infer<typeof rawGenomeV3Schema>;

function fail(path: string, message: string): never {
  throw new AppError('ERR_CONFIG', `${path}: ${message}`);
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
      fail(`${path}.${key}`, '不是卡池内的卡牌 id');
    }
  }
}

function normalizeWeights(raw: RawGenomeV3['base']): PolicyWeights {
  const source = raw?.weights ?? {};
  const weights = {} as Record<keyof PolicyWeights, number>;
  for (const key of Object.keys(DEFAULT_WEIGHTS) as (keyof PolicyWeights)[]) {
    const value = source[key] ?? DEFAULT_WEIGHTS[key];
    weights[key] = bounded(`base.weights.${key}`, value, WEIGHT_BOUNDS[key]);
  }
  return weights;
}

function normalizeActions(raw: RawGenomeV3['base']): ActionParams {
  const source = raw?.actions ?? {};
  const actions = {} as Record<keyof ActionParams, number>;
  for (const key of Object.keys(DEFAULT_ACTIONS) as (keyof ActionParams)[]) {
    const value = source[key] ?? DEFAULT_ACTIONS[key];
    actions[key] = bounded(`base.actions.${key}`, value, ACTION_BOUNDS);
  }
  return actions;
}

function normalizeElements(raw: RawGenomeV3['base']): Record<SeasonElement, number> {
  const source = raw?.elements ?? {};
  const elements = {} as Record<SeasonElement, number>;
  for (const element of ELEMENTS) {
    elements[element] = bounded(`base.elements.${element}`, source[element] ?? 0, ELEMENT_BOUNDS);
  }
  return elements;
}

function normalizeThresholds(raw: RawGenomeV3['base']): V3Thresholds {
  const source = raw?.thresholds ?? {};
  const thresholds = {} as Record<keyof V3Thresholds, number>;
  for (const key of Object.keys(DEFAULT_THRESHOLDS) as (keyof V3Thresholds)[]) {
    const value = source[key] ?? DEFAULT_THRESHOLDS[key];
    thresholds[key] = bounded(`base.thresholds.${key}`, value, THRESHOLD_BOUNDS[key]);
  }
  return thresholds;
}

function normalizeCards(raw: RawGenomeV3['base']): Record<number, CardResidual> {
  assertCardKeys(raw?.cards, 'base.cards');
  const cards: Record<number, CardResidual> = {};
  for (const id of CARD_IDS) {
    const source = raw?.cards?.[String(id)] ?? {};
    cards[id] = {
      value: bounded(`base.cards.${id}.value`, source.value ?? 0, CARD_BOUNDS.value),
      draft: bounded(`base.cards.${id}.draft`, source.draft ?? 0, CARD_BOUNDS.draft),
      activation: bounded(`base.cards.${id}.activation`, source.activation ?? 0, CARD_BOUNDS.activation),
    };
  }
  return cards;
}

function normalizeMacroVector(
  source: { readonly [K in MacroFeature]?: number | undefined } | undefined,
  path: string,
): MacroVector {
  const vector = {} as Record<MacroFeature, number>;
  for (const feature of MACRO_FEATURES) {
    vector[feature] = bounded(`${path}.${feature}`, source?.[feature] ?? 0, MACRO_BOUNDS);
  }
  return vector;
}

function normalizeMacro(raw: RawGenomeV3['macro']): MacroParams {
  const macro = {} as Record<MacroGroup, MacroSideTable>;
  for (const group of MACRO_GROUPS) {
    const source = raw?.[group];
    macro[group] = {
      self: normalizeMacroVector(source?.self, `macro.${group}.self`),
      opp: normalizeMacroVector(source?.opp, `macro.${group}.opp`),
    };
  }
  return macro;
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

export function normalizeGenomeV3(input: unknown): GenomeV3Params {
  const raw = rawGenomeV3Schema.parse(input);
  if (raw.cardPoolHash !== CARD_POOL_HASH) {
    fail(
      'cardPoolHash',
      `卡池指纹不匹配：参数 ${raw.cardPoolHash}，当前 ${CARD_POOL_HASH}`,
    );
  }
  assertCardKeys(raw.cardTime, 'cardTime');
  assertCardKeys(raw.pairSynergy, 'pairSynergy');
  assertCardKeys(raw.pairCounter, 'pairCounter');

  const cardTime: Record<number, readonly number[]> = {};
  for (const id of CARD_IDS) {
    cardTime[id] = normalizeVector(
      `cardTime.${id}`,
      raw.cardTime?.[String(id)],
      SEASON_COUNT,
      CARD_TIME_BOUNDS,
    );
  }
  const pairSynergy: Record<number, readonly number[]> = {};
  const pairCounter: Record<number, PairCounter> = {};
  for (const id of CARD_IDS) {
    pairSynergy[id] = normalizeVector(`pairSynergy.${id}`, raw.pairSynergy?.[String(id)], 4, PAIR_BOUNDS);
    const source = raw.pairCounter?.[String(id)];
    pairCounter[id] = {
      out: normalizeVector(`pairCounter.${id}.out`, source?.out, 4, PAIR_BOUNDS),
      in: normalizeVector(`pairCounter.${id}.in`, source?.in, 4, PAIR_BOUNDS),
    };
  }

  return {
    schema: GENOME_V3_SCHEMA,
    game: 'seasons',
    players: 2,
    policy: GENOME_V3_POLICY,
    cardPoolHash: CARD_POOL_HASH,
    base: {
      weights: normalizeWeights(raw.base),
      actions: normalizeActions(raw.base),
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

function orderedWeights(weights: PolicyWeights): Record<string, number> {
  return {
    cardPoints: weights.cardPoints,
    crystal: weights.crystal,
    energy: weights.energy,
    gauge: weights.gauge,
    hand: weights.hand,
    tempo: weights.tempo,
    badge: weights.badge,
    risk: weights.risk,
  };
}

function orderedActions(actions: ActionParams): Record<string, number> {
  return {
    activationPresenceValue: actions.activationPresenceValue,
    gaugeCardValue: actions.gaugeCardValue,
    draftCostPenalty: actions.draftCostPenalty,
    summonBase: actions.summonBase,
    summonHandBonus: actions.summonHandBonus,
    summonCostPenalty: actions.summonCostPenalty,
    summonGaugePenalty: actions.summonGaugePenalty,
    activationAmountValue: actions.activationAmountValue,
    activationTempoValue: actions.activationTempoValue,
    activationCostPenalty: actions.activationCostPenalty,
    reserveSlotValue: actions.reserveSlotValue,
    badgePenalty: actions.badgePenalty,
    badge3Base: actions.badge3Base,
    badge3UsefulBonus: actions.badge3UsefulBonus,
    endTurnBase: actions.endTurnBase,
    crystalToEnergyValue: actions.crystalToEnergyValue,
  };
}

function orderedCards(cards: Readonly<Record<number, CardResidual>>): Record<string, unknown> {
  const ordered: Record<string, unknown> = {};
  for (const id of CARD_IDS) {
    const card = cards[id];
    if (!card) throw new Error(`缺少卡牌残差 ${id}`);
    ordered[String(id)] = { value: card.value, draft: card.draft, activation: card.activation };
  }
  return ordered;
}

function orderedMacroVector(vector: MacroVector): Record<string, number> {
  return {
    magicItems: vector.magicItems,
    familiars: vector.familiars,
    crystals: vector.crystals,
    gauge: vector.gauge,
    hand: vector.hand,
  };
}

/** 固定键顺序的 JSON 对象；id 哈希与序列化都基于它。 */
export function canonicalGenomeV3Object(params: GenomeV3Params): Record<string, unknown> {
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

export function canonicalGenomeV3(params: GenomeV3Params): string {
  return JSON.stringify(canonicalGenomeV3Object(params));
}

export function genomeV3Id(params: GenomeV3Params): string {
  return createHash('sha256').update(canonicalGenomeV3(params)).digest('hex').slice(0, 16);
}

export function makeGenomeV3(input: unknown): GenomeV3 {
  const params = normalizeGenomeV3(input);
  return { id: genomeV3Id(params), params };
}

export function parseGenomeV3(input: unknown): GenomeV3Params {
  return normalizeGenomeV3(input);
}

export function geneSpecMap(): ReadonlyMap<string, GeneSpec> {
  return new Map(GENE_SPECS.map((spec) => [spec.key, spec]));
}

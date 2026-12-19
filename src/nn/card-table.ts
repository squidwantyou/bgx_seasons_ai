import { createHash } from 'node:crypto';
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import type { SeasonsCardDef } from '@bgx/seasons/protocol/seasons';
import { BADGE_PENALTY, BASE_MAX_ENERGY, HAND_PENALTY } from '@bgx/seasons/server/rules/const';

/**
 * 神经网络卡表与词表（TS 推理侧 / Python 训练侧共享契约）。
 *
 * 卡表来自 `@bgx/seasons` 的 `CARD_BY_ID`；`tools/nn/card_table.json` 是本模块的
 * 序列化快照，由 `pnpm nn:card-table` 生成，测试会断言两边一致。Python 侧只读
 * 这个 JSON，不导入引擎，避免两套卡表漂移。
 */

export const NN_CARD_TABLE_VERSION = 1 as const;

export const NN_CARD_TYPES = ['magic_item', 'familiar'] as const;
export const NN_CARD_TRIGGERS = [
  'on_summon',
  'activation',
  'permanent',
  'score',
  'dice_change',
] as const;
export const NN_PHASES = ['draft', 'organize', 'play', 'ended'] as const;
export const NN_ACTION_TYPES = [
  'draft-pick',
  'organize',
  'organize-all',
  'organize-reset',
  'use-badge',
  'draft-dice',
  'summon',
  'summon-otus',
  'activate',
  'transmute',
  'transmute-batch',
  'end-turn',
  'undo',
  'console-crystals',
  'console-energy',
  'console-gauge',
  'console-badges',
  'console-hand',
  'resolve-choice',
  'resign',
] as const;
export const NN_PENDING_KINDS = [
  'branch',
  'card_list',
  'card_multi',
  'card_pick',
  'complete_month_move',
  'element_alloc',
  'element_multi',
  'element_pick',
  'energy_discard',
  'energy_swap',
  'finish_game',
  'finish_round',
  'finish_turn',
  'month_advance',
  'month_step',
  'multi_player_pick',
  'potion_effect',
  'round_end_player',
  'sacrifice_cards',
  'season_change_seat',
  'start_month',
  'steadfast_next',
  'summon_entry',
] as const;
export const NN_LOG_TYPES = [
  'draft',
  'organize',
  'month',
  'summon',
  'activate',
  'transmute',
  'effect',
  'badge',
  'season',
  'choice',
  'score',
] as const;
export const NN_DICE_LETTERS = ['w', 's', 'u', 'f'] as const;
export const NN_TIMINGS = [
  'entry',
  'activation',
  'dice',
  'choice',
  'round_end',
  'season',
  'action',
] as const;

/** 卡牌静态属性 20 维（顺序是契约，两端必须一致）。 */
export const NN_CARD_STATIC_DIMENSIONS = 20 as const;
/** 卡牌动态属性 16 维。 */
export const NN_CARD_DYNAMIC_DIMENSIONS = 16 as const;

const ABILITY_KINDS = [
  'reserve_slot',
  'sealed_energy',
  'cost_reduction',
  'activation_ability',
  'activation_cost',
  'on_summon_crystal',
  'on_summon_energy',
  'transmute_bonus',
  'draft_twist',
  'max_energy_plus',
  'crystal_titan',
  'dice_reroll',
  'eog_score',
  'iguramel',
  'no_free_summon',
  'ragfields_orb',
  'speedwall',
] as const;

export interface NnCardTableEntry {
  readonly id: number;
  /** 1..95；0 保留给 padding / 未知牌。 */
  readonly cardIndex: number;
  readonly type: string;
  readonly trigger: string;
  readonly effectKey: string;
  readonly points: number;
  readonly static: readonly number[];
  readonly abilityKeys: readonly string[];
}

export interface NnCardTablePayload {
  readonly version: typeof NN_CARD_TABLE_VERSION;
  readonly cardPoolHash: string;
  readonly cards: readonly NnCardTableEntry[];
  readonly vocab: {
    readonly cardTypes: readonly string[];
    readonly triggers: readonly string[];
    readonly effectKeys: readonly string[];
    readonly actionTypes: readonly string[];
    readonly pendingKinds: readonly string[];
    readonly logTypes: readonly string[];
    readonly phases: readonly string[];
    readonly diceLetters: readonly string[];
    readonly timings: readonly string[];
  };
  readonly constants: {
    readonly handPenalty: number;
    readonly badgePenalty: readonly number[];
    readonly baseMaxEnergy: number;
  };
}

function hasAbility(kinds: readonly string[], kind: string): number {
  return kinds.includes(kind) ? 1 : 0;
}

/** `effect.typeKey ?? effect.type`，与 φ_rule 的 effect key 口径一致。 */
export function cardEffectKey(def: SeasonsCardDef): string {
  const effect = def.effect;
  if (!effect) return '';
  return effect.typeKey ?? effect.type ?? '';
}

export function cardAbilityKeys(def: SeasonsCardDef): string[] {
  return (def.effect?.abilities ?? []).map((ability) => ability.key ?? ability.kind);
}

/** 卡牌静态 20 维，见 `docs/NN_TRAINING.md` §编码契约。 */
export function cardStaticFeatures(def: SeasonsCardDef): number[] {
  const effect = def.effect ?? null;
  const abilities = effect?.abilities ?? [];
  const kinds = abilities.map((ability) => ability.kind);
  const triggers = effect?.triggers ?? [];
  return [
    def.cost.water / 10,
    def.cost.air / 10,
    def.cost.fire / 10,
    def.cost.earth / 10,
    def.cost.crystal / 10,
    def.points / 10,
    abilities.length / 8,
    triggers.length / 8,
    hasAbility(kinds, 'reserve_slot'),
    hasAbility(kinds, 'sealed_energy'),
    cardEffectKey(def) === 'replica' ? 1 : 0,
    hasAbility(kinds, 'cost_reduction'),
    hasAbility(kinds, 'activation_ability'),
    hasAbility(kinds, 'activation_cost'),
    hasAbility(kinds, 'on_summon_crystal'),
    hasAbility(kinds, 'on_summon_energy'),
    hasAbility(kinds, 'transmute_bonus'),
    hasAbility(kinds, 'draft_twist'),
    hasAbility(kinds, 'max_energy_plus'),
    def.costFlexible ? 1 : 0,
  ];
}

let cachedTable: NnCardTablePayload | null = null;

export function nnCardTable(): NnCardTablePayload {
  if (cachedTable) return cachedTable;
  const defs = [...CARD_BY_ID.values()].sort((a, b) => a.id - b.id);
  const effectKeys = [...new Set(defs.map(cardEffectKey).filter((key) => key.length > 0))].sort();
  const cards: NnCardTableEntry[] = defs.map((def, index) => ({
    id: def.id,
    cardIndex: index + 1,
    type: def.type,
    trigger: def.effect?.trigger ?? '',
    effectKey: cardEffectKey(def),
    points: def.points,
    static: cardStaticFeatures(def),
    abilityKeys: cardAbilityKeys(def),
  }));
  const payload = {
    version: NN_CARD_TABLE_VERSION,
    cardPoolHash: '',
    cards,
    vocab: {
      cardTypes: [...NN_CARD_TYPES],
      triggers: [...NN_CARD_TRIGGERS],
      effectKeys,
      actionTypes: [...NN_ACTION_TYPES],
      pendingKinds: [...NN_PENDING_KINDS],
      logTypes: [...NN_LOG_TYPES],
      phases: [...NN_PHASES],
      diceLetters: [...NN_DICE_LETTERS],
      timings: [...NN_TIMINGS],
    },
    constants: {
      handPenalty: HAND_PENALTY,
      badgePenalty: [...BADGE_PENALTY],
      baseMaxEnergy: BASE_MAX_ENERGY,
    },
  } satisfies NnCardTablePayload;
  const hash = createHash('sha256')
    .update(JSON.stringify({ ...payload, cardPoolHash: '' }))
    .digest('hex')
    .slice(0, 16);
  cachedTable = { ...payload, cardPoolHash: hash };
  return cachedTable;
}

export function nnCardTableHash(): string {
  return nnCardTable().cardPoolHash;
}

export function cardIndexForId(id: number): number {
  const table = nnCardTable();
  const entry = table.cards.find((card) => card.id === id);
  return entry?.cardIndex ?? 0;
}

export function cardTableEntryForId(id: number): NnCardTableEntry | null {
  return nnCardTable().cards.find((card) => card.id === id) ?? null;
}

export function vocabularyIndex(
  list: readonly string[],
  value: string | null | undefined,
): number {
  if (!value) return 0;
  const index = list.indexOf(value);
  return index >= 0 ? index + 1 : 0;
}

/** 供测试/导出使用的已知能力类型（仅文档与断言）。 */
export const NN_ABILITY_KINDS = ABILITY_KINDS;

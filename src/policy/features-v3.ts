/**
 * Genome v3 的打分适配层。
 *
 * 与 `features.ts`（heuristic-v1）分开，避免在零交互测试通过前改动旧行为。
 * 默认 genome 的 `cardTime/timeBias/macro/pair*` 全为 0，且 base 的
 * weights/actions/cards/elements/thresholds 取 v1/v2 默认值时，
 * 这里的分数应与 `scoreAction` 逐动作一致。
 */
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import type {
  Element,
  SeasonsAction,
  SeasonsCardView,
  SeasonsGameView,
  SeasonsPlayerView,
} from '@bgx/seasons/protocol/seasons';
import { cardDefOf, estimateCard } from './features.js';
import { DEFAULT_DRAFT_MODEL } from '../draft/default-model.js';
import { draftCardScore } from '../draft/model.js';
import type { GenomeV3Params, MacroFeature, MacroGroup } from './schema3.js';

const ELEMENT_LIST: readonly Element[] = ['water', 'air', 'fire', 'earth'];

/** 稳定卡牌 key：复制牌用原始牌面，普通牌用 i。 */
export function cardKeyOf(card: SeasonsCardView): number {
  return card.printedId ?? card.i;
}

export function seasonOfMonth(month: number): number {
  const season = Math.floor(month / 3);
  return Math.min(11, Math.max(0, season));
}

export interface ScoreContextV3 {
  readonly season: number;
  readonly pairByCard: ReadonlyMap<number, number>;
  readonly macroByGroup: ReadonlyMap<MacroGroup, number>;
  /** Use the causal BGA winner prior for draft-pick (default: true). */
  readonly draftPrior: boolean;
}

function playerOf(view: SeasonsGameView, seat: number): SeasonsPlayerView | undefined {
  return view.players[seat];
}

function cardTypeOf(card: SeasonsCardView): string | undefined {
  return CARD_BY_ID.get(cardKeyOf(card))?.type ?? cardDefOf(card)?.type;
}

function countPlayedType(player: SeasonsPlayerView | undefined, type: string): number {
  if (!player) return 0;
  let count = 0;
  for (const card of player.played) if (cardTypeOf(card) === type) count += 1;
  return count;
}

function macroFeatures(player: SeasonsPlayerView | undefined): Record<MacroFeature, number> {
  const magicItems = countPlayedType(player, 'magic_item');
  const familiars = countPlayedType(player, 'familiar');
  return {
    magicItems: Math.min(magicItems, 5) / 5,
    familiars: Math.min(familiars, 5) / 5,
    crystals: Math.min(player?.crystals ?? 0, 50) / 50,
    gauge: Math.min(player?.gauge ?? 0, 15) / 15,
    hand: Math.min(player?.handCount ?? 0, 9) / 9,
  };
}

function dot(left: readonly number[], right: readonly number[]): number {
  let total = 0;
  for (let index = 0; index < 4; index += 1) {
    total += (left[index] ?? 0) * (right[index] ?? 0);
  }
  return total;
}

function ownCardIds(view: SeasonsGameView, seat: number): number[] {
  const player = playerOf(view, seat);
  if (!player) return [];
  const ids = new Set<number>();
  for (const card of player.hand ?? []) ids.add(cardKeyOf(card));
  for (const card of player.played) ids.add(cardKeyOf(card));
  for (const card of player.draftHand ?? []) ids.add(cardKeyOf(card));
  for (const card of player.drafted ?? []) ids.add(cardKeyOf(card));
  return [...ids];
}

function oppCardIds(view: SeasonsGameView, seat: number): number[] {
  const player = view.players[1 - seat];
  if (!player) return [];
  return [...new Set(player.played.map(cardKeyOf))];
}

function pairScores(
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
): Map<number, number> {
  const own = ownCardIds(view, seat);
  const opp = oppCardIds(view, seat);
  const scores = new Map<number, number>();
  for (const id of params.pairSynergy ? Object.keys(params.pairSynergy).map(Number) : []) {
    const synergy = params.pairSynergy[id];
    const counter = params.pairCounter[id];
    let score = 0;
    if (synergy) {
      for (const other of own) {
        if (other === id) continue;
        const otherVector = params.pairSynergy[other];
        if (otherVector) score += dot(synergy, otherVector);
      }
    }
    if (counter) {
      for (const other of opp) {
        const otherCounter = params.pairCounter[other];
        if (otherCounter) score += dot(counter.out, otherCounter.in);
      }
    }
    scores.set(id, score);
  }
  return scores;
}

function macroScore(
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  group: MacroGroup,
): number {
  const self = macroFeatures(playerOf(view, seat));
  const opp = macroFeatures(view.players[1 - seat]);
  const table = params.macro[group];
  let score = 0;
  for (const feature of Object.keys(table.self) as MacroFeature[]) {
    score += table.self[feature] * self[feature] + table.opp[feature] * opp[feature];
  }
  return score;
}

export function createScoreContextV3(
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  options: { readonly draftPrior?: boolean } = {},
): ScoreContextV3 {
  const pairByCard = pairScores(view, seat, params);
  const macroByGroup = new Map<MacroGroup, number>();
  for (const group of Object.keys(params.macro) as MacroGroup[]) {
    macroByGroup.set(group, macroScore(view, seat, params, group));
  }
  return {
    season: seasonOfMonth(view.month),
    pairByCard,
    macroByGroup,
    draftPrior: options.draftPrior ?? true,
  };
}

function contextValue(
  params: GenomeV3Params,
  card: SeasonsCardView,
  context: ScoreContextV3,
): number {
  const id = cardKeyOf(card);
  return (
    (params.cardTime[id]?.[context.season] ?? 0) +
    (params.timeBias[context.season] ?? 0) +
    (context.pairByCard.get(id) ?? 0)
  );
}

function macroOf(context: ScoreContextV3, group: MacroGroup): number {
  return context.macroByGroup.get(group) ?? 0;
}

function cardGroup(card: SeasonsCardView, prefix: 'draft' | 'summon'): MacroGroup {
  return cardTypeOf(card) === 'magic_item' ? `${prefix}_magic` : `${prefix}_familiar`;
}

export function energyValueV3(
  card: SeasonsCardView,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const estimate = estimateCard(card);
  const weights = params.base.weights;
  const actions = params.base.actions;
  const id = cardKeyOf(card);
  return (
    estimate.points * weights.cardPoints +
    estimate.crystals * weights.crystal +
    estimate.energy * weights.energy +
    estimate.draw * weights.hand +
    estimate.activations * actions.activationPresenceValue +
    estimate.reserveSlots * weights.energy * actions.reserveSlotValue +
    estimate.gauge * actions.gaugeCardValue +
    (params.base.cards[id]?.value ?? 0) +
    contextValue(params, card, context)
  );
}

function draftValueV3(
  card: SeasonsCardView,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const estimate = estimateCard(card);
  const id = cardKeyOf(card);
  return (
    energyValueV3(card, params, context) -
    estimate.cost * params.base.actions.draftCostPenalty +
    (context.draftPrior
      ? draftCardScore(DEFAULT_DRAFT_MODEL, id)
      : (params.base.cards[id]?.draft ?? 0))
  );
}

function gaugePressure(view: SeasonsGameView, seat: number): number {
  const player = playerOf(view, seat);
  if (!player) return 0;
  return player.played.length + 1 >= player.gauge ? 1 : 0;
}

function summonScoreV3(
  action: Extract<SeasonsAction, { type: 'summon' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const player = playerOf(view, seat);
  const card = player?.hand?.find((item) => item.u === action.cardUid);
  if (!card) return Number.NEGATIVE_INFINITY;
  const estimate = estimateCard(card);
  const weights = params.base.weights;
  const actions = params.base.actions;
  return (
    energyValueV3(card, params, context) -
    estimate.cost * weights.energy * actions.summonCostPenalty +
    weights.hand * actions.summonHandBonus +
    actions.summonBase +
    weights.gauge * (gaugePressure(view, seat) ? -actions.summonGaugePenalty : 0) +
    weights.risk * 0 +
    macroOf(context, cardGroup(card, 'summon'))
  );
}

function activationScoreV3(
  action: Extract<SeasonsAction, { type: 'activate' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const player = playerOf(view, seat);
  const card = player?.played.find((item) => item.u === action.cardUid);
  if (!card) return Number.NEGATIVE_INFINITY;
  const def = cardDefOf(card);
  const ability = action.abilityKey
    ? def?.effect?.abilities?.find((item) => item.key === action.abilityKey)
    : undefined;
  const amount = ability?.amount ?? def?.effect?.amount ?? 1;
  const crystals = ability?.crystals ?? def?.effect?.crystals ?? 0;
  const cost = def?.effect?.cost ?? 0;
  const weights = params.base.weights;
  const actions = params.base.actions;
  const residual = params.base.cards[cardKeyOf(card)]?.activation ?? 0;
  let base: number;
  if (action.abilityKey === 'crystal_to_energy') {
    base = weights.energy - actions.crystalToEnergyValue * weights.crystal;
  } else if (action.abilityKey === 'energy_to_crystal') {
    base = weights.crystal;
  } else {
    base =
      amount * weights.energy * actions.activationAmountValue +
      crystals * weights.crystal +
      weights.tempo * actions.activationTempoValue -
      cost * weights.energy * actions.activationCostPenalty;
  }
  return base + residual + contextValue(params, card, context) + macroOf(context, 'activate');
}

function seatOfAction(action: SeasonsAction, view: SeasonsGameView): number {
  return view.pendingChoice?.choosingSeat ?? view.turnOwner ?? 0;
}

function transmuteScoreV3(
  action: Extract<SeasonsAction, { type: 'transmute' }>,
  view: SeasonsGameView,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const entry = view.transmuteValues.find((item) => item.element === action.element);
  const value = entry?.value ?? 1;
  const player = playerOf(view, seatOfAction(action, view));
  const reserve = player
    ? ELEMENT_LIST.reduce((total, element) => total + (player.energies[element] ?? 0), 0)
    : 0;
  const weights = params.base.weights;
  const thresholds = params.base.thresholds;
  let score: number;
  if (value >= 2) {
    score = value * weights.crystal;
  } else if (
    view.month < thresholds.saveEnergyMonth &&
    (player?.handCount ?? 0) > 0 &&
    reserve <= thresholds.saveEnergyReserve
  ) {
    score = -0.5;
  } else {
    score = value * weights.crystal;
  }
  return score + (params.base.elements[action.element] ?? 0) + macroOf(context, 'transmute');
}

function badgeScoreV3(
  action: Extract<SeasonsAction, { type: 'use-badge' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const player = playerOf(view, seat);
  const weights = params.base.weights;
  const actions = params.base.actions;
  const penalty = view.players.length > 0 ? actions.badgePenalty : 0;
  let score: number;
  switch (action.badgeType) {
    case 1:
      score = weights.badge * 0.5 - penalty;
      break;
    case 2:
      score = weights.crystal * 1.5 - penalty;
      break;
    case 3: {
      const spare = player ? player.gauge - player.played.length : 0;
      const hand = player?.handCount ?? 0;
      const useful = hand > 0 && spare < hand ? 1 : 0;
      score = weights.gauge + actions.badge3Base + useful * actions.badge3UsefulBonus - penalty;
      break;
    }
    case 4:
      score = weights.crystal * 2 - penalty;
      break;
    default:
      score = 0;
  }
  return score + macroOf(context, 'badge');
}

function uidScoreV3(
  uids: readonly number[],
  view: SeasonsGameView,
  player: SeasonsPlayerView | undefined,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  if (!player || uids.length === 0) return 0;
  let score = 0;
  for (const uid of uids) {
    const inPlay = player.played.find((card) => card.u === uid);
    const inHand = player.hand?.find((card) => card.u === uid);
    const card = inPlay ?? inHand;
    if (!card) continue;
    const value = energyValueV3(card, params, context);
    score += view.pendingChoice?.kind === 'sacrifice_cards' ? -value : value;
    if (inPlay && view.pendingChoice?.kind === 'sacrifice_cards') score -= 0.5;
  }
  return score;
}

function choiceScoreV3(
  action: Extract<SeasonsAction, { type: 'resolve-choice' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const player = playerOf(view, seat);
  const choice = action.choice;
  let score = 0;
  if (choice === null || choice === undefined) {
    score = 0;
  } else if (typeof choice === 'object' && !Array.isArray(choice)) {
    const record = choice as Record<string, unknown>;
    if (typeof record['id'] === 'string') {
      switch (record['id']) {
        case 'gauge':
          score = params.base.weights.gauge + 0.6;
          break;
        case 'energy':
          score = params.base.weights.energy;
          break;
        case 'transmute':
        case 'transmute_all':
          score = params.base.weights.crystal * 1.5;
          break;
        case 'draw':
          score = params.base.weights.hand * 1.2;
          break;
        default:
          score = 0.1;
      }
    } else {
      const uids = [
        ...(typeof record['uid'] === 'number' ? [record['uid']] : []),
        ...(Array.isArray(record['uids'])
          ? record['uids'].filter((item): item is number => typeof item === 'number')
          : []),
      ];
      score = uidScoreV3(uids, view, player, params, context);
    }
  } else if (Array.isArray(choice)) {
    const uids = choice.filter((item): item is number => typeof item === 'number');
    score = uidScoreV3(uids, view, player, params, context);
  }
  return score + macroOf(context, 'choice');
}

function dieScoreV3(
  action: Extract<SeasonsAction, { type: 'draft-dice' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const die = view.dice[action.dieIndex];
  if (!die) return Number.NEGATIVE_INFINITY;
  const player = view.players[seat];
  const rewards = die.rewards;
  const hand = player?.handCount ?? 0;
  const crystal = params.base.weights.crystal;
  let score = 0;
  if (rewards.summon) score += hand > 0 ? 2.2 : 0.8;
  if (rewards.crystals) score += rewards.crystals * crystal;
  if (rewards.card) score += 0.8;
  if (rewards.transmute) score += 1.4;
  for (const element of ELEMENT_LIST) {
    const amount = rewards[element];
    if (amount) score += amount * 1.2;
  }
  return score + macroOf(context, 'choice');
}

function draftPickScoreV3(
  action: Extract<SeasonsAction, { type: 'draft-pick' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const player = playerOf(view, seat);
  const card = player?.draftHand?.find((item) => item.u === action.cardUid);
  if (!card) return 0;
  return draftValueV3(card, params, context) + macroOf(context, cardGroup(card, 'draft'));
}

function organizeScoreV3(
  action: Extract<SeasonsAction, { type: 'organize' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  context: ScoreContextV3,
): number {
  const player = playerOf(view, seat);
  const pool = player?.drafted ?? [];
  let total = 0;
  for (const uid of action.cardUids) {
    const card = pool.find((item) => item.u === uid);
    if (card) total += draftValueV3(card, params, context) + macroOf(context, cardGroup(card, 'draft'));
  }
  return total;
}

export function scoreActionV3(
  action: SeasonsAction,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV3Params,
  context: ScoreContextV3 = createScoreContextV3(view, seat, params),
): number {
  switch (action.type) {
    case 'summon':
      return summonScoreV3(action, view, seat, params, context);
    case 'activate':
      return activationScoreV3(action, view, seat, params, context);
    case 'transmute':
      return transmuteScoreV3(action, view, params, context);
    case 'use-badge':
      return badgeScoreV3(action, view, seat, params, context);
    case 'resolve-choice':
      return choiceScoreV3(action, view, seat, params, context);
    case 'draft-pick':
      return draftPickScoreV3(action, view, seat, params, context);
    case 'draft-dice':
      return dieScoreV3(action, view, seat, params, context);
    case 'organize':
      return organizeScoreV3(action, view, seat, params, context);
    case 'end-turn':
      // endTurnBias 由策略层统一加一次，这里只返回动作常数 + 宏观项。
      return params.base.actions.endTurnBase + macroOf(context, 'endTurn');
    default:
      return 0;
  }
}

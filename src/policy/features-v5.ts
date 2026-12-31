/**
 * Genome v5 的打分。
 *
 * EV(c) 只由 `cards[id].value + CTX(c)` 组成；卡面静态度量不再直接进分。
 * 骰子奖励全部走 `base.dice` 基因；轮抽固定叠加 BGA 赢家先验。
 * 宏观/季节/配合上下文与 v3 相同（见 scoring-common.ts）。
 */
import type {
  SeasonsAction,
  SeasonsCardView,
  SeasonsGameView,
} from '@bgx/seasons/protocol/seasons';
import { DEFAULT_DRAFT_MODEL } from '../draft/default-model.js';
import { draftCardScore } from '../draft/model.js';
import { cardDefOf } from './features.js';
import type { GenomeV5Params } from './schema5.js';
import {
  ELEMENT_LIST,
  cardGroup,
  cardKeyOf,
  choiceUidScore,
  contextValue,
  createScoreContextBase,
  macroOf,
  playerOf,
  type ScoreContextBase,
} from './scoring-common.js';

export type ScoreContextV5 = ScoreContextBase;

export function createScoreContextV5(
  view: SeasonsGameView,
  seat: number,
  params: GenomeV5Params,
): ScoreContextV5 {
  return createScoreContextBase(view, seat, params);
}

/** EV(c) = cards[id].value + CTX(c)。 */
export function energyValueV5(
  card: SeasonsCardView,
  params: GenomeV5Params,
  context: ScoreContextV5,
): number {
  const id = cardKeyOf(card);
  return (params.base.cards[id]?.value ?? 0) + contextValue(params, card, context);
}

function cardCost(card: SeasonsCardView): number {
  const def = cardDefOf(card);
  if (!def) return 0;
  if (def.costFlexible) return def.costFlexible.min;
  return ELEMENT_LIST.reduce((total, element) => total + (def.cost[element] ?? 0), 0);
}

function draftValueV5(
  card: SeasonsCardView,
  params: GenomeV5Params,
  context: ScoreContextV5,
): number {
  const id = cardKeyOf(card);
  return (
    energyValueV5(card, params, context) -
    cardCost(card) * params.base.actions.draftCostPenalty +
    draftCardScore(DEFAULT_DRAFT_MODEL, id)
  );
}

function gaugePressure(view: SeasonsGameView, seat: number): number {
  const player = playerOf(view, seat);
  if (!player) return 0;
  return player.played.length + 1 >= player.gauge ? 1 : 0;
}

function summonScoreV5(
  action: Extract<SeasonsAction, { type: 'summon' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV5Params,
  context: ScoreContextV5,
): number {
  const player = playerOf(view, seat);
  const card = player?.hand?.find((item) => item.u === action.cardUid);
  if (!card) return Number.NEGATIVE_INFINITY;
  const cost = cardCost(card);
  const weights = params.base.weights;
  const actions = params.base.actions;
  return (
    energyValueV5(card, params, context) -
    cost * weights.energy * actions.summonCostPenalty +
    weights.hand * actions.summonHandBonus +
    actions.summonBase +
    weights.gauge * (gaugePressure(view, seat) ? -actions.summonGaugePenalty : 0) +
    macroOf(context, cardGroup(card, 'summon'))
  );
}

function activationScoreV5(
  action: Extract<SeasonsAction, { type: 'activate' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV5Params,
  context: ScoreContextV5,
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

function transmuteScoreV5(
  action: Extract<SeasonsAction, { type: 'transmute' }>,
  view: SeasonsGameView,
  params: GenomeV5Params,
  context: ScoreContextV5,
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

function badgeScoreV5(
  action: Extract<SeasonsAction, { type: 'use-badge' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV5Params,
  context: ScoreContextV5,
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

function choiceScoreV5(
  action: Extract<SeasonsAction, { type: 'resolve-choice' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV5Params,
  context: ScoreContextV5,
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
      score = choiceUidScore(uids, player, view.pendingChoice?.kind, (card) =>
        energyValueV5(card, params, context),
      );
    }
  } else if (Array.isArray(choice)) {
    const uids = choice.filter((item): item is number => typeof item === 'number');
    score = choiceUidScore(uids, player, view.pendingChoice?.kind, (card) =>
      energyValueV5(card, params, context),
    );
  }
  return score + macroOf(context, 'choice');
}

function dieScoreV5(
  action: Extract<SeasonsAction, { type: 'draft-dice' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV5Params,
  context: ScoreContextV5,
): number {
  const die = view.dice[action.dieIndex];
  if (!die) return Number.NEGATIVE_INFINITY;
  const player = view.players[seat];
  const rewards = die.rewards;
  const hand = player?.handCount ?? 0;
  const dice = params.base.dice;
  let score = 0;
  if (rewards.summon) score += dice.summon + (hand > 0 ? dice.summonHandBonus : 0);
  if (rewards.crystals) score += rewards.crystals * dice.crystals;
  if (rewards.card) score += dice.card;
  if (rewards.transmute) score += dice.transmute;
  for (const element of ELEMENT_LIST) {
    const amount = rewards[element];
    if (amount) score += amount * dice.element;
  }
  return score + macroOf(context, 'choice');
}

function draftPickScoreV5(
  action: Extract<SeasonsAction, { type: 'draft-pick' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV5Params,
  context: ScoreContextV5,
): number {
  const player = playerOf(view, seat);
  const card = player?.draftHand?.find((item) => item.u === action.cardUid);
  if (!card) return 0;
  return draftValueV5(card, params, context) + macroOf(context, cardGroup(card, 'draft'));
}

function organizeScoreV5(
  action: Extract<SeasonsAction, { type: 'organize' }>,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV5Params,
  context: ScoreContextV5,
): number {
  const player = playerOf(view, seat);
  const pool = player?.drafted ?? [];
  let total = 0;
  for (const uid of action.cardUids) {
    const card = pool.find((item) => item.u === uid);
    if (card) total += draftValueV5(card, params, context) + macroOf(context, cardGroup(card, 'draft'));
  }
  return total;
}

export function scoreActionV5(
  action: SeasonsAction,
  view: SeasonsGameView,
  seat: number,
  params: GenomeV5Params,
  context: ScoreContextV5 = createScoreContextV5(view, seat, params),
): number {
  switch (action.type) {
    case 'summon':
      return summonScoreV5(action, view, seat, params, context);
    case 'activate':
      return activationScoreV5(action, view, seat, params, context);
    case 'transmute':
      return transmuteScoreV5(action, view, params, context);
    case 'use-badge':
      return badgeScoreV5(action, view, seat, params, context);
    case 'resolve-choice':
      return choiceScoreV5(action, view, seat, params, context);
    case 'draft-pick':
      return draftPickScoreV5(action, view, seat, params, context);
    case 'draft-dice':
      return dieScoreV5(action, view, seat, params, context);
    case 'organize':
      return organizeScoreV5(action, view, seat, params, context);
    case 'end-turn':
      return params.base.actions.endTurnBase + macroOf(context, 'endTurn');
    default:
      return 0;
  }
}

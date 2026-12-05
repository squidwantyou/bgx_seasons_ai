/**
 * heuristic-v1 的特征：只读 view + 公开卡牌数据，不做模拟。
 *
 * 所有特征都以“终局得分点”为共同单位，权重才有可比性：
 * 1 张牌面分 = 1，1 水晶 = 1，1 能量 ≈ 0.6，1 召唤位 ≈ 0.5。
 */
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import type {
  Element,
  SeasonsAction,
  SeasonsCardDef,
  SeasonsCardView,
  SeasonsGameView,
  SeasonsPlayerView,
} from '@bgx/seasons/protocol/seasons';
import type { PolicyWeights } from './params.js';

const ELEMENT_LIST: readonly Element[] = ['water', 'air', 'fire', 'earth'];

export interface CardEstimate {
  readonly points: number;
  readonly crystals: number;
  readonly energy: number;
  readonly draw: number;
  readonly activations: number;
  readonly reserveSlots: number;
  readonly gauge: number;
  readonly cost: number;
}

export function cardDefOf(card: SeasonsCardView): SeasonsCardDef | undefined {
  return CARD_BY_ID.get(card.i);
}

export function estimateCard(card: SeasonsCardView): CardEstimate {
  const def = cardDefOf(card);
  const effect = def?.effect;
  let crystals = 0;
  let energy = 0;
  let draw = 0;
  let activations = 0;
  let reserveSlots = 0;
  let gauge = 0;
  if (effect) {
    if (effect.type === 'summon_gauge') gauge += effect.amount ?? 0;
    crystals += effect.crystals ?? 0;
    energy += effect.energy ?? 0;
    draw += effect.draw ?? 0;
    for (const ability of effect.abilities ?? []) {
      if (ability.kind === 'activation_ability') activations += 1;
      if (ability.kind === 'reserve_slot') reserveSlots += 1;
      crystals += ability.crystals ?? 0;
      energy += ability.amount !== undefined && ability.kind === 'energy' ? ability.amount : 0;
    }
  }
  const cost = ELEMENT_LIST.reduce((total, element) => total + (def?.cost[element] ?? 0), 0);
  return {
    points: def?.points ?? 0,
    crystals,
    energy,
    draw,
    activations,
    reserveSlots,
    gauge,
    cost: def?.costFlexible ? def.costFlexible.min : cost,
  };
}

function energyValue(card: SeasonsCardView, weights: PolicyWeights): number {
  const estimate = estimateCard(card);
  return (
    estimate.points * weights.cardPoints +
    estimate.crystals * weights.crystal +
    estimate.energy * weights.energy +
    estimate.draw * weights.hand +
    estimate.activations * 0.8 +
    estimate.reserveSlots * weights.energy +
    estimate.gauge * 4.5
  );
}

export function draftValue(card: SeasonsCardView, weights: PolicyWeights): number {
  const estimate = estimateCard(card);
  // 低费牌更容易在第 1 年打出，给一点前期倾斜。
  return energyValue(card, weights) - estimate.cost * 5.0;
}

function playerOf(view: SeasonsGameView, seat: number): SeasonsPlayerView | undefined {
  return view.players[seat];
}

function gaugePressure(view: SeasonsGameView, seat: number): number {
  const player = playerOf(view, seat);
  if (!player) return 0;
  return player.played.length + 1 >= player.gauge ? 1 : 0;
}

function summonScore(
  action: Extract<SeasonsAction, { type: 'summon' }>,
  view: SeasonsGameView,
  seat: number,
  weights: PolicyWeights,
): number {
  const player = playerOf(view, seat);
  const card = player?.hand?.find((item) => item.u === action.cardUid);
  if (!card) return Number.NEGATIVE_INFINITY;
  const estimate = estimateCard(card);
  return (
    energyValue(card, weights) -
    estimate.cost * weights.energy * 0.45 +
    weights.hand +
    4.5 +
    weights.gauge * (gaugePressure(view, seat) ? -0.6 : 0) +
    weights.risk * 0
  );
}

function activationScore(
  action: Extract<SeasonsAction, { type: 'activate' }>,
  view: SeasonsGameView,
  seat: number,
  weights: PolicyWeights,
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
  if (action.abilityKey === 'crystal_to_energy') return weights.energy - 3 * weights.crystal;
  if (action.abilityKey === 'energy_to_crystal') return weights.crystal;
  return (
    amount * weights.energy * 0.5 +
    crystals * weights.crystal +
    weights.tempo * 0.2 -
    cost * weights.energy * 0.4
  );
}

function seatOfAction(action: SeasonsAction, view: SeasonsGameView): number {
  if (action.type === 'transmute' || action.type === 'activate' || action.type === 'summon') {
    return view.pendingChoice?.choosingSeat ?? view.turnOwner ?? 0;
  }
  return view.pendingChoice?.choosingSeat ?? view.turnOwner ?? 0;
}

function transmuteScore(
  action: Extract<SeasonsAction, { type: 'transmute' }>,
  view: SeasonsGameView,
  weights: PolicyWeights,
): number {
  const entry = view.transmuteValues.find((item) => item.element === action.element);
  const value = entry?.value ?? 1;
  const player = playerOf(view, seatOfAction(action, view));
  const reserve = player
    ? ELEMENT_LIST.reduce((total, element) => total + (player.energies[element] ?? 0), 0)
    : 0;
  // 水晶是稳定得分；高价值元素优先，低价值也至少 1 分。
  if (value >= 2) return value * weights.crystal;
  if (view.month < 30 && (player?.handCount ?? 0) > 0 && reserve <= 6) return -0.5;
  return value * weights.crystal;
}

function badgeScore(
  action: Extract<SeasonsAction, { type: 'use-badge' }>,
  view: SeasonsGameView,
  weights: PolicyWeights,
  seat: number,
): number {
  const player = playerOf(view, seat);
  const badgePenalty = view.players.length > 0 ? 2.2 : 0;
  switch (action.badgeType) {
    case 1:
      return weights.badge * 0.5 - badgePenalty;
    case 2:
      return weights.crystal * 1.5 - badgePenalty;
    case 3: {
      const spare = player ? player.gauge - player.played.length : 0;
      const hand = player?.handCount ?? 0;
      // 一个召唤位最终能多打一张牌（牌面分 + 免手牌罚分），值 5 分以上；
      // 徽章累计罚分 5/7/8，所以只要还有牌没打，前几枚徽章基本都划算。
      const useful = hand > 0 && spare < hand ? 1 : 0;
      return weights.gauge + 1.2 + useful * 1.6 - badgePenalty;
    }
    case 4:
      return weights.crystal * 2 - badgePenalty;
    default:
      return 0;
  }
}

function choiceScore(action: Extract<SeasonsAction, { type: 'resolve-choice' }>, view: SeasonsGameView, seat: number, weights: PolicyWeights): number {
  const player = playerOf(view, seat);
  const choice = action.choice;
  if (choice === null || choice === undefined) return 0;
  if (typeof choice === 'object' && !Array.isArray(choice)) {
    const record = choice as Record<string, unknown>;
    if (typeof record['id'] === 'string') {
      switch (record['id']) {
        case 'gauge':
          return weights.gauge + 0.6;
        case 'energy':
          return weights.energy;
        case 'transmute':
        case 'transmute_all':
          return weights.crystal * 1.5;
        case 'draw':
          return weights.hand * 1.2;
        default:
          return 0.1;
      }
    }
    const uids = [
      ...(typeof record['uid'] === 'number' ? [record['uid']] : []),
      ...(Array.isArray(record['uids']) ? record['uids'].filter((item): item is number => typeof item === 'number') : []),
    ];
    return uidScore(uids, view, player, weights);
  }
  if (Array.isArray(choice)) {
    const uids = choice.filter((item): item is number => typeof item === 'number');
    return uidScore(uids, view, player, weights);
  }
  return 0;
}

function uidScore(
  uids: readonly number[],
  view: SeasonsGameView,
  player: SeasonsPlayerView | undefined,
  weights: PolicyWeights,
): number {
  if (!player || uids.length === 0) return 0;
  let score = 0;
  for (const uid of uids) {
    const inPlay = player.played.find((card) => card.u === uid);
    const inHand = player.hand?.find((card) => card.u === uid);
    const card = inPlay ?? inHand;
    if (!card) continue;
    const value = energyValue(card, weights);
    // 选择牌多半是“保留/抽取”；牺牲则是负收益。两者都按牌面价值近似。
    score += view.pendingChoice?.kind === 'sacrifice_cards' ? -value : value;
    if (inPlay && view.pendingChoice?.kind === 'sacrifice_cards') score -= 0.5;
  }
  return score;
}

function dieScore(action: Extract<SeasonsAction, { type: 'draft-dice' }>, view: SeasonsGameView, seat: number, weights: PolicyWeights): number {
  const die = view.dice[action.dieIndex];
  if (!die) return Number.NEGATIVE_INFINITY;
  const player = view.players[seat];
  const rewards = die.rewards;
  const hand = player?.handCount ?? 0;
  let score = 0;
  if (rewards.summon) score += hand > 0 ? 2.2 : 0.8;
  if (rewards.crystals) score += rewards.crystals * weights.crystal;
  if (rewards.card) score += 0.8;
  if (rewards.transmute) score += 1.4;
  for (const element of ELEMENT_LIST) {
    const amount = rewards[element];
    if (amount) score += amount * 1.2;
  }
  return score;
}

function draftPickScore(action: Extract<SeasonsAction, { type: 'draft-pick' }>, view: SeasonsGameView, seat: number, weights: PolicyWeights): number {
  const player = playerOf(view, seat);
  const card = player?.draftHand?.find((item) => item.u === action.cardUid);
  return card ? draftValue(card, weights) : 0;
}

function organizeScore(action: Extract<SeasonsAction, { type: 'organize' }>, view: SeasonsGameView, seat: number, weights: PolicyWeights): number {
  const player = playerOf(view, seat);
  const pool = player?.drafted ?? [];
  let total = 0;
  for (const uid of action.cardUids) {
    const card = pool.find((item) => item.u === uid);
    if (card) total += draftValue(card, weights);
  }
  return total;
}

export function scoreAction(
  action: SeasonsAction,
  view: SeasonsGameView,
  seat: number,
  weights: PolicyWeights,
): number {
  switch (action.type) {
    case 'summon':
      return summonScore(action, view, seat, weights);
    case 'activate':
      return activationScore(action, view, seat, weights);
    case 'transmute':
      return transmuteScore(action, view, weights);
    case 'use-badge':
      return badgeScore(action, view, weights, seat);
    case 'resolve-choice':
      return choiceScore(action, view, seat, weights);
    case 'draft-pick':
      return draftPickScore(action, view, seat, weights);
    case 'draft-dice':
      return dieScore(action, view, seat, weights);
    case 'organize':
      return organizeScore(action, view, seat, weights);
    case 'end-turn':
      return 0.1;
    default:
      return 0;
  }
}

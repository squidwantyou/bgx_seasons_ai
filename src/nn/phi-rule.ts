/**
 * φ_rule：候选动作的 16 维「后果算术摘要」（AI 架构稿 §5.2）。
 *
 * 纯函数，只读 `SeasonsGameView`（可见信息）+ `SeasonsAction`，不触碰权威 state、
 * 不读 RNG。每个维度同时给出 `exact`：该维是否只由可精确计算的公共规则决定。
 * 复杂卡效/减费/结算只给基础估计并把受影响维度标 false，辅助标签由引擎
 * dry-run 提供（`scripts` 训练导出时生成），不让网络背规则。
 *
 * 维度顺序（0..15）：
 * 0-3  四元素能量变化（水/气/火/土）/5
 * 4    水晶变化 /10
 * 5    gauge 变化 /10
 * 6    手牌数变化 /10
 * 7    场上牌数变化 /10
 * 8    牌面分变化 /10
 * 9    手牌罚分变化 /10
 * 10   徽章罚分变化 /10
 * 11   本季该元素转化收益 /3
 * 12   是否最后 3 月
 * 13   支付后最小元素余量 /5
 * 14   召唤位余量 /3
 * 15   与己方场上同 effect type 的卡数 /3
 */
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import { BADGE_PENALTY, HAND_PENALTY, TOTAL_MONTHS } from '@bgx/seasons/server/rules/const';
import {
  ELEMENTS,
  type Element,
  type SeasonsAction,
  type SeasonsCardDef,
  type SeasonsCardView,
  type SeasonsElementSource,
  type SeasonsGameView,
  type SeasonsPlayerView,
} from '@bgx/seasons/protocol/seasons';

export const PHI_RULE_DIMENSIONS = 16;

export interface PhiRuleResult {
  phi: number[];
  /** 同长度布尔数组：true 表示该维可由公开规则精确算出（已与引擎对拍）。 */
  exact: boolean[];
}

type ElementCounts = Record<Element, number>;

interface SeasonEntry {
  element: Element;
  count: number;
}

function emptyElements(): ElementCounts {
  return { water: 0, air: 0, fire: 0, earth: 0 };
}

function countElements(elements: readonly Element[]): ElementCounts {
  const counts = emptyElements();
  for (const element of elements) counts[element] += 1;
  return counts;
}

function addElements(target: ElementCounts, source: Partial<ElementCounts>, sign: 1 | -1): void {
  for (const element of ELEMENTS) {
    const amount = source[element] ?? 0;
    if (amount !== 0) target[element] += sign * amount;
  }
}

function defOf(card: SeasonsCardView): SeasonsCardDef | undefined {
  return CARD_BY_ID.get(card.i);
}

function effectTypeOf(def: SeasonsCardDef | undefined): string | null {
  const effect = def?.effect;
  if (!effect) return null;
  return effect.typeKey ?? effect.type ?? null;
}

function cardPointsOf(card: SeasonsCardView): number {
  return CARD_BY_ID.get(card.printedId ?? card.i)?.points ?? 0;
}

function badgePenaltyOf(used: number): number {
  const index = Math.max(0, Math.min(used, BADGE_PENALTY.length - 1));
  return BADGE_PENALTY[index] ?? 0;
}

function isLocked(card: SeasonsCardView): boolean {
  return card.lockedBy !== undefined;
}

function abilitiesOf(card: SeasonsCardView): { kind: string; amount?: number }[] {
  return defOf(card)?.effect?.abilities ?? [];
}

/**
 * 可用能量 = 储备区 + 允许作为储备槽的卡上能量（排除被锁与封印）。
 * 与引擎的 `spendableEnergyCount` 同口径；同 candidates-v2 的 effectiveReserve。
 */
export function effectiveReserve(view: SeasonsGameView, seat: number): ElementCounts {
  const player = view.players[seat];
  const counts = emptyElements();
  if (!player) return counts;
  for (const element of ELEMENTS) counts[element] = player.energies[element] ?? 0;
  for (const card of player.played) {
    if (!card.stored || isLocked(card)) continue;
    const abilities = abilitiesOf(card);
    if (!abilities.some((ability) => ability.kind === 'reserve_slot')) continue;
    if (abilities.some((ability) => ability.kind === 'sealed_energy')) continue;
    for (const element of ELEMENTS) counts[element] += card.stored[element] ?? 0;
  }
  return counts;
}

/** 常驻晶化加成（来自场上 `transmute_bonus` 能力，非锁定）。 */
function permanentTransmuteBonus(player: SeasonsPlayerView): number {
  let sum = 0;
  for (const card of player.played) {
    if (isLocked(card)) continue;
    for (const ability of abilitiesOf(card)) {
      if (ability.kind === 'transmute_bonus') sum += ability.amount ?? 0;
    }
  }
  return sum;
}

/** 每枚晶化元素额外水晶 = 常驻加成 + 本行动轮徽章 2 的临时加成。 */
function crystalBonusOf(player: SeasonsPlayerView): number {
  return permanentTransmuteBonus(player) + (player.transmuteBonus ?? 0);
}

/** 己方场上「伊欧的爪牙」阻止正数水晶收入。 */
function crystalGainBlocked(player: SeasonsPlayerView): boolean {
  return player.played.some((card) => {
    if (isLocked(card)) return false;
    const effect = defOf(card)?.effect;
    return (effect?.typeKey ?? effect?.type) === 'ios_minion';
  });
}

function costReductionOf(player: SeasonsPlayerView): number {
  return player.played.reduce((sum, card) => {
    if (isLocked(card)) return sum;
    return sum + abilitiesOf(card).reduce(
      (inner, ability) => inner + (ability.kind === 'cost_reduction' ? ability.amount ?? 0 : 0),
      0,
    );
  }, 0);
}

function anyOnSummonInPlay(view: SeasonsGameView): boolean {
  for (const player of view.players) {
    for (const card of player.played) {
      if (isLocked(card)) continue;
      const def = defOf(card);
      if (def && hasSummonTrigger(def)) return true;
    }
  }
  return false;
}

function hasSummonTrigger(def: SeasonsCardDef): boolean {
  const effect = def.effect;
  if (!effect) return false;
  const key = effect.typeKey ?? effect.type;
  return effect.trigger === 'on_summon' ||
    (effect.triggers ?? []).some((trigger) =>
      trigger === 'on_summon' || trigger === 'summon' || trigger === 'opponent_summon') ||
    key === 'urmian_psychic_cage';
}

function winterStaffActive(view: SeasonsGameView, player: SeasonsPlayerView): boolean {
  return Math.floor(view.month / 3) % 4 === 0 &&
    player.played.some((card) => card.i === 78 && !isLocked(card));
}

function leechCount(view: SeasonsGameView, seat: number): number {
  let count = 0;
  for (const player of view.players) {
    if (player.seat === seat) continue;
    for (const card of player.played) {
      if (isLocked(card)) continue;
      if (effectTypeOf(defOf(card)) === 'arcano_leech') count += 1;
    }
  }
  return count;
}

function findOtusCard(view: SeasonsGameView, seat: number, uid: number): SeasonsCardView | undefined {
  const player = view.players[seat];
  const offer = player?.otusOffer ?? player?.otusPool ?? [];
  const inOffer = offer.find((card) => card.u === uid);
  if (inOffer) return inOffer;
  for (const pool of view.otusPools ?? []) {
    const found = pool.cards.find((card) => card.u === uid);
    if (found) return found;
  }
  return view.otusPool?.find((card) => card.u === uid);
}

function ownCardPools(player: SeasonsPlayerView | undefined): (SeasonsCardView[] | null)[] {
  if (!player) return [];
  return [
    player.hand,
    player.draftHand,
    player.drafted,
    player.organizeRemaining,
    player.organizeCards1,
    player.organizeCards2,
  ];
}

function findOwnCard(view: SeasonsGameView, seat: number, uid: number): SeasonsCardView | undefined {
  const player = view.players[seat];
  for (const pool of ownCardPools(player)) {
    const found = pool?.find((card) => card.u === uid);
    if (found) return found;
  }
  return undefined;
}

function actionCard(
  view: SeasonsGameView,
  seat: number,
  action: SeasonsAction,
): SeasonsCardView | undefined {
  switch (action.type) {
    case 'summon':
      return view.players[seat]?.hand?.find((card) => card.u === action.cardUid);
    case 'summon-otus':
      return findOtusCard(view, seat, action.cardUid);
    case 'activate':
      return view.players[seat]?.played.find((card) => card.u === action.cardUid);
    case 'draft-pick':
      return findOwnCard(view, seat, action.cardUid);
    case 'organize':
      return findOwnCard(view, seat, action.cardUids[0]);
    case 'organize-all':
      return findOwnCard(view, seat, action.years[0][0]);
    default:
      return undefined;
  }
}

function synergyCount(
  view: SeasonsGameView,
  seat: number,
  card: SeasonsCardView | undefined,
  excludeUid?: number,
): number {
  if (!card) return 0;
  const type = effectTypeOf(defOf(card));
  if (!type) return 0;
  const played = view.players[seat]?.played ?? [];
  return played.filter((item) => item.u !== excludeUid && effectTypeOf(defOf(item)) === type).length;
}

/**
 * 本季某元素的转化收益（含常驻/徽章晶化加成）。没指定元素时取四元素最大值；
 * 多个元素按 count 加权平均。用于季节特征。
 */
function seasonScalar(
  view: SeasonsGameView,
  seat: number,
  entries: SeasonEntry[] | null,
): number {
  const player = view.players[seat];
  const bonus = player ? crystalBonusOf(player) : 0;
  const base = new Map<Element, number>();
  for (const item of view.transmuteValues) base.set(item.element, item.value);
  if (!entries || entries.length === 0) {
    return Math.max(...ELEMENTS.map((element) => (base.get(element) ?? 0) + bonus));
  }
  let total = 0;
  let weight = 0;
  for (const entry of entries) {
    total += ((base.get(entry.element) ?? 0) + bonus) * entry.count;
    weight += entry.count;
  }
  if (weight <= 0) {
    return Math.max(...ELEMENTS.map((element) => (base.get(element) ?? 0) + bonus));
  }
  return total / weight;
}

function sourceCounts(sources: readonly SeasonsElementSource[] | undefined): ElementCounts {
  const counts = emptyElements();
  if (!sources) return counts;
  for (const source of sources) counts[source.element] += 1;
  return counts;
}

interface Plan {
  energyDelta: ElementCounts;
  crystalsDelta: number;
  gaugeDelta: number;
  handDelta: number;
  playedDelta: number;
  cardPointsDelta: number;
  badgeDelta: number;
  seasonEntries: SeasonEntry[] | null;
  synergy: number;
  exact: boolean[];
}

function basePlan(): Plan {
  return {
    energyDelta: emptyElements(),
    crystalsDelta: 0,
    gaugeDelta: 0,
    handDelta: 0,
    playedDelta: 0,
    cardPointsDelta: 0,
    badgeDelta: 0,
    seasonEntries: null,
    synergy: 0,
    exact: Array<boolean>(PHI_RULE_DIMENSIONS).fill(true),
  };
}

function markUnexact(plan: Plan, indices: readonly number[]): void {
  for (const index of indices) plan.exact[index] = false;
}

const UNCERTAIN_RESOURCE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14] as const;
const UNCERTAIN_STATE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14] as const;

function planSummon(
  view: SeasonsGameView,
  seat: number,
  action: Extract<SeasonsAction, { type: 'summon' | 'summon-otus' }>,
  plan: Plan,
): void {
  const player = view.players[seat];
  const card = actionCard(view, seat, action);
  const def = card ? defOf(card) : undefined;
  if (!player || !card || !def) {
    markUnexact(plan, UNCERTAIN_STATE);
    plan.exact[10] = true;
    plan.exact[11] = true;
    plan.exact[12] = true;
    plan.exact[15] = true;
    return;
  }
  const summonEffect = hasSummonTrigger(def) || anyOnSummonInPlay(view);
  const fromOtus = action.type === 'summon-otus';
  plan.playedDelta = 1;
  plan.handDelta = fromOtus ? 0 : -1;
  plan.cardPointsDelta = cardPointsOf(card);
  plan.synergy = synergyCount(view, seat, card);

  const orb = player.played.some((item) => item.i === 93 && !isLocked(item)) && def.points < 12;
  const winterStaff = winterStaffActive(view, player);
  const ownOnSummonEnergy = player.played.some((item) =>
    !isLocked(item) && abilitiesOf(item).some((ability) =>
      ability.kind === 'on_summon_energy' && (ability.amount ?? 0) > 0));
  const ownOnSummonCrystal = player.played.some((item) =>
    !isLocked(item) && abilitiesOf(item).some((ability) =>
      ability.kind === 'on_summon_crystal' && (ability.amount ?? 0) > 0));

  const baseCost = orb
    ? { water: 0, air: 0, fire: 0, earth: 0, crystal: 5 }
    : card.i === 94
      ? { water: 0, air: 0, fire: 0, earth: 0, crystal: player.gauge }
      : resolveCostSafe(def, view.playerCount);
  const leeches = leechCount(view, seat);
  const energyCost = countElements([]);
  for (const element of ELEMENTS) energyCost[element] = baseCost[element] ?? 0;

  const reduction = costReductionOf(player);
  const flexible = def.costFlexible !== undefined && !orb;
  const declaredSources = action.paidSources !== undefined || action.paidElements !== undefined;
  const flexibleUnknown = flexible && action.paidSources === undefined && action.paidElements === undefined;
  const costUncertain = reduction > 0 || orb || card.i === 94 ||
    action.discountedElements !== undefined || flexibleUnknown;

  let energyPaid = energyCost;
  if (action.paidSources !== undefined) {
    energyPaid = sourceCounts(action.paidSources);
  } else if (flexible && action.paidElements !== undefined) {
    energyPaid = countElements(action.paidElements);
  } else if (flexible && action.paidSources === undefined) {
    energyPaid = emptyElements();
  }
  addElements(plan.energyDelta, energyPaid, -1);
  plan.crystalsDelta = -Math.max(0, baseCost.crystal ?? 0) - leeches;

  const energyExact = !summonEffect && !costUncertain && !ownOnSummonEnergy &&
    !(winterStaff && !declaredSources);
  const crystalsExact = !summonEffect && !costUncertain && !ownOnSummonCrystal;
  const gaugeExact = !summonEffect;
  const handExact = !summonEffect;
  const playedExact = !summonEffect;
  const pointsExact = !summonEffect;

  plan.exact[0] = energyExact;
  plan.exact[1] = energyExact;
  plan.exact[2] = energyExact;
  plan.exact[3] = energyExact;
  plan.exact[4] = crystalsExact;
  plan.exact[5] = gaugeExact;
  plan.exact[6] = handExact;
  plan.exact[7] = playedExact;
  plan.exact[8] = pointsExact;
  plan.exact[9] = handExact;
  plan.exact[10] = true;
  plan.exact[13] = energyExact;
  plan.exact[14] = gaugeExact && playedExact;
}

function resolveCostSafe(
  def: SeasonsCardDef,
  playerCount: number,
): { water: number; air: number; fire: number; earth: number; crystal: number } {
  // 本地复制 resolveCost 的数值合并，避免依赖服务端内部导出变化。
  const base = def.cost;
  const scaled = def.costByPlayers?.[String(playerCount) as '2' | '3' | '4'];
  if (!scaled) {
    return {
      water: base.water ?? 0,
      air: base.air ?? 0,
      fire: base.fire ?? 0,
      earth: base.earth ?? 0,
      crystal: base.crystal ?? 0,
    };
  }
  return {
    water: scaled.water ?? base.water ?? 0,
    air: scaled.air ?? base.air ?? 0,
    fire: scaled.fire ?? base.fire ?? 0,
    earth: scaled.earth ?? base.earth ?? 0,
    crystal: scaled.crystal ?? base.crystal ?? 0,
  };
}

function planUseBadge(
  view: SeasonsGameView,
  seat: number,
  action: Extract<SeasonsAction, { type: 'use-badge' }>,
  plan: Plan,
): void {
  const player = view.players[seat];
  if (!player) {
    markUnexact(plan, UNCERTAIN_STATE);
    return;
  }
  plan.badgeDelta = 1;
  if (action.badgeType === 1) {
    const fromCounts = countElements(action.fromElements);
    const paid = action.paidSources !== undefined
      ? sourceCounts(action.paidSources)
      : fromCounts;
    const reservePaid = emptyElements();
    if (action.paidSources !== undefined) {
      for (const source of action.paidSources) {
        if (source.source === 'reserve') reservePaid[source.element] += 1;
      }
    } else {
      for (const element of ELEMENTS) {
        reservePaid[element] = Math.min(fromCounts[element], player.energies[element] ?? 0);
      }
    }
    const reserveAfter = emptyElements();
    for (const element of ELEMENTS) {
      reserveAfter[element] = Math.max(0, (player.energies[element] ?? 0) - reservePaid[element]);
    }
    const incoming = countElements(action.toElements);
    const added = emptyElements();
    let reserveTotal = ELEMENTS.reduce((sum, element) => sum + reserveAfter[element], 0);
    for (const element of ELEMENTS) {
      const amount = incoming[element];
      if (amount <= 0) continue;
      const room = Math.max(0, player.maxEnergy - reserveTotal);
      const take = Math.min(amount, room);
      added[element] = take;
      reserveTotal += take;
    }
    const delta = emptyElements();
    for (const element of ELEMENTS) delta[element] = -paid[element] + added[element];
    plan.energyDelta = delta;
    plan.seasonEntries = action.toElements.map((element) => ({ element, count: 1 }));
  } else if (action.badgeType === 2) {
    plan.seasonEntries = action.element ? [{ element: action.element, count: 1 }] : null;
  } else if (action.badgeType === 3) {
    plan.gaugeDelta = Math.min(15, player.gauge + 1) - player.gauge;
  }
}

function planTransmute(
  view: SeasonsGameView,
  seat: number,
  action: Extract<SeasonsAction, { type: 'transmute' | 'transmute-batch' }>,
  plan: Plan,
): void {
  const player = view.players[seat];
  if (!player) {
    markUnexact(plan, UNCERTAIN_STATE);
    return;
  }
  const blocked = crystalGainBlocked(player);
  const bonus = crystalBonusOf(player);
  const base = new Map<Element, number>();
  for (const item of view.transmuteValues) base.set(item.element, item.value);
  if (action.type === 'transmute') {
    const paid = action.paidSources !== undefined
      ? sourceCounts(action.paidSources)
      : countElements([action.element]);
    addElements(plan.energyDelta, paid, -1);
    const value = (base.get(action.element) ?? 0) + bonus;
    plan.crystalsDelta = blocked ? 0 : value;
    plan.seasonEntries = [{ element: action.element, count: 1 }];
  } else {
    const entries = action.elements;
    const paid = action.paidSources !== undefined
      ? sourceCounts(action.paidSources)
      : countElements(entries.flatMap((entry) => Array<Element>(entry.count).fill(entry.element)));
    addElements(plan.energyDelta, paid, -1);
    let gain = 0;
    for (const entry of entries) {
      gain += ((base.get(entry.element) ?? 0) + bonus) * entry.count;
    }
    plan.crystalsDelta = blocked ? 0 : gain;
    plan.seasonEntries = entries.map((entry) => ({ element: entry.element, count: entry.count }));
  }
}

/**
 * 计算候选动作的 φ_rule 与逐维精确性掩码。
 */
export function computePhiRule(
  view: SeasonsGameView,
  seat: number,
  action: SeasonsAction,
): PhiRuleResult {
  const plan = basePlan();
  const player = view.players[seat];

  switch (action.type) {
    case 'draft-pick': {
      const card = actionCard(view, seat, action);
      plan.synergy = synergyCount(view, seat, card);
      break;
    }
    case 'organize':
    case 'organize-all': {
      const card = actionCard(view, seat, action);
      plan.synergy = synergyCount(view, seat, card);
      break;
    }
    case 'organize-reset':
      break;
    case 'use-badge':
      planUseBadge(view, seat, action, plan);
      break;
    case 'draft-dice': {
      const picked = view.dice.filter((die) => die.pickedBy !== null).length;
      const active = view.players.filter((item) => !item.resigned).length;
      const lastPicker = picked + 1 >= Math.max(1, active);
      if (lastPicker) {
        // 最后选骰会立刻 beginTurn(first)：首位玩家骰面奖励可能触发效果。
        markUnexact(plan, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14]);
      }
      break;
    }
    case 'summon':
    case 'summon-otus':
      planSummon(view, seat, action, plan);
      break;
    case 'activate': {
      const card = actionCard(view, seat, action);
      if (action.paidSources !== undefined) plan.energyDelta = sourceCounts(action.paidSources);
      for (const element of ELEMENTS) plan.energyDelta[element] = -plan.energyDelta[element];
      plan.synergy = synergyCount(view, seat, card, card?.u);
      markUnexact(plan, UNCERTAIN_RESOURCE);
      plan.exact[10] = true;
      plan.exact[11] = true;
      plan.exact[12] = true;
      plan.exact[15] = true;
      break;
    }
    case 'transmute':
    case 'transmute-batch':
      planTransmute(view, seat, action, plan);
      break;
    case 'end-turn':
    case 'resolve-choice':
      markUnexact(plan, Array.from({ length: PHI_RULE_DIMENSIONS }, (_, index) => index));
      break;
    case 'undo':
    case 'console-crystals':
    case 'console-energy':
    case 'console-gauge':
    case 'console-badges':
    case 'console-hand':
    case 'resign':
      markUnexact(plan, Array.from({ length: PHI_RULE_DIMENSIONS }, (_, index) => index));
      break;
    default:
      break;
  }

  const effectiveBefore = effectiveReserve(view, seat);
  const effectiveAfter = emptyElements();
  for (const element of ELEMENTS) {
    effectiveAfter[element] = effectiveBefore[element] + plan.energyDelta[element];
  }
  const minAfter = Math.max(0, Math.min(...ELEMENTS.map((element) => effectiveAfter[element])));
  const gaugeAfter = Math.max(0, Math.min(15, (player?.gauge ?? 0) + plan.gaugeDelta));
  const playedAfter = Math.max(0, (player?.played.length ?? 0) + plan.playedDelta);
  const slotsAfter = Math.max(0, gaugeAfter - playedAfter);
  const handDelta = plan.handDelta;
  const handPenaltyDelta = handDelta * HAND_PENALTY;
  const badgePenaltyDelta = badgePenaltyOf((player?.badgesUsed ?? 0) + plan.badgeDelta) -
    badgePenaltyOf(player?.badgesUsed ?? 0);

  const phi = [
    plan.energyDelta.water / 5,
    plan.energyDelta.air / 5,
    plan.energyDelta.fire / 5,
    plan.energyDelta.earth / 5,
    plan.crystalsDelta / 10,
    plan.gaugeDelta / 10,
    plan.handDelta / 10,
    plan.playedDelta / 10,
    plan.cardPointsDelta / 10,
    handPenaltyDelta / 10,
    badgePenaltyDelta / 10,
    seasonScalar(view, seat, plan.seasonEntries) / 3,
    view.month >= TOTAL_MONTHS - 3 ? 1 : 0,
    minAfter / 5,
    slotsAfter / 3,
    plan.synergy / 3,
  ];

  return { phi, exact: plan.exact };
}

/** 只要 16 维数值的便捷入口。 */
export function phiRule(view: SeasonsGameView, seat: number, action: SeasonsAction): number[] {
  return computePhiRule(view, seat, action).phi;
}

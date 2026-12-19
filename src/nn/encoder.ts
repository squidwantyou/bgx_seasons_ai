import {
  ELEMENTS,
  type Element,
  type SeasonsAction,
  type SeasonsCardView,
  type SeasonsGameView,
  type SeasonsLogEntry,
  type SeasonsPlayerView,
} from '@bgx/seasons/protocol/seasons';
import type { FairDraftInfo } from '../policy/draft-info.js';
import { computePhiRule } from './phi-rule.js';
import {
  NN_ACTION_TYPES,
  NN_CARD_DYNAMIC_DIMENSIONS,
  NN_CARD_STATIC_DIMENSIONS,
  NN_DICE_LETTERS,
  NN_LOG_TYPES,
  NN_PENDING_KINDS,
  NN_PHASES,
  NN_TIMINGS,
  cardTableEntryForId,
  nnCardTable,
  vocabularyIndex,
} from './card-table.js';

/**
 * 状态/动作 token 编码器（架构稿 §4/§5 的 M1 契约）。
 *
 * TS 推理侧与 Python 训练侧必须输出同一份结构；`tools/nn/encoder.py` 是本文件的
 * 镜像，`test/nn-encoder.test.ts` 用随机 A2 局面做逐字段对拍。所有特征都是
 * view + draftInfo 可见信息的纯函数，不含视角外隐藏字段、rng 或牌堆顺序。
 */

export const NN_ENCODER_VERSION = 1 as const;

export const NN_GLOBAL_DIMENSIONS = 64 as const;
export const NN_PLAYER_DIMENSIONS = 16 as const;
export const NN_DICE_DIMENSIONS = 12 as const;
export const NN_HISTORY_DIMENSIONS = 16 as const;
export const NN_CHOICE_CONTEXT_DIMENSIONS = 16 as const;
export const NN_ACTION_PARAM_DIMENSIONS = 24 as const;
export const NN_PHI_DIMENSIONS = 16 as const;

export type NnCardRegion =
  | 'hand'
  | 'self_played'
  | 'opp_played'
  | 'draft_pack'
  | 'drafted'
  | 'library'
  | 'otus';

export interface NnCardToken {
  region: NnCardRegion;
  /** 相对归属：0 己方、1 对手、2 中立（Otus 池）。 */
  owner: number;
  /** 1..95，0 表示未知/padding。 */
  cardIndex: number;
  known: boolean;
  uid: number;
  static: number[];
  dynamic: number[];
}

export interface NnPlayerToken {
  seat: number;
  features: number[];
}

export interface NnDiceToken {
  dieId: number;
  features: number[];
}

export interface NnHistoryToken {
  features: number[];
}

export interface NnEncodedState {
  cardTokens: NnCardToken[];
  playerTokens: NnPlayerToken[];
  globalFeatures: number[];
  diceTokens: NnDiceToken[];
  historyTokens: NnHistoryToken[];
  choiceContext: number[];
}

export interface NnEncodedAction {
  type: string;
  typeIndex: number;
  cardRefs: number[];
  params: number[];
  phi: number[];
}

export interface NnEncodedSample {
  state: NnEncodedState;
  actions: NnEncodedAction[];
}

export interface NnEncodeCandidate {
  action: SeasonsAction;
  /** 若省略则用 computePhiRule 现算。 */
  phi?: readonly number[];
}

export interface NnEncodeInput {
  view: SeasonsGameView;
  seat: number;
  candidates: readonly NnEncodeCandidate[];
  draftInfo?: FairDraftInfo;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function elementCountsFrom(value: unknown): number[] {
  const counts = [0, 0, 0, 0];
  if (typeof value === 'string') {
    const index = (ELEMENTS as readonly string[]).indexOf(value);
    if (index >= 0) counts[index] = (counts[index] ?? 0) + 1;
    return counts;
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      if (typeof item === 'string') {
        const index = (ELEMENTS as readonly string[]).indexOf(item);
        if (index >= 0) counts[index] = (counts[index] ?? 0) + 1;
      } else if (isRecord(item) && typeof item['element'] === 'string') {
        const index = (ELEMENTS as readonly string[]).indexOf(item['element']);
        const amount = typeof item['count'] === 'number' ? item['count'] : 1;
        if (index >= 0) counts[index] = (counts[index] ?? 0) + amount;
      }
    }
    return counts;
  }
  if (isRecord(value)) {
    for (let i = 0; i < ELEMENTS.length; i += 1) {
      const raw = value[ELEMENTS[i]!];
      if (typeof raw === 'number') counts[i] = raw;
    }
  }
  return counts;
}

function actionElementCounts(action: SeasonsAction): number[] {
  const record = action as unknown as Record<string, unknown>;
  switch (action.type) {
    case 'summon':
    case 'summon-otus':
      return elementCountsFrom(record['paidElements']);
    case 'use-badge': {
      if (action.badgeType === 1) return elementCountsFrom(record['fromElements']);
      if (action.badgeType === 2 && action.element) return elementCountsFrom(action.element);
      return [0, 0, 0, 0];
    }
    case 'transmute':
      return elementCountsFrom(action.element);
    case 'transmute-batch':
      return elementCountsFrom(action.elements);
    case 'resolve-choice':
      return elementCountsFrom(record['choice']);
    default:
      return [0, 0, 0, 0];
  }
}

/** 动作里引用到的卡 uid（按出现顺序，未去重）。 */
export function collectActionCardUids(action: SeasonsAction): number[] {
  const uids: number[] = [];
  const push = (value: unknown): void => {
    if (typeof value === 'number' && Number.isFinite(value)) uids.push(value);
  };
  const walk = (value: unknown): void => {
    if (typeof value === 'number') {
      push(value);
    } else if (Array.isArray(value)) {
      for (const item of value) walk(item);
    } else if (isRecord(value)) {
      if (typeof value['uid'] === 'number') push(value['uid']);
      if (typeof value['cardUid'] === 'number') push(value['cardUid']);
      if (Array.isArray(value['cardUids'])) for (const item of value['cardUids']) walk(item);
    }
  };
  const record = action as unknown as Record<string, unknown>;
  if (typeof record['cardUid'] === 'number') push(record['cardUid']);
  if (Array.isArray(record['cardUids'])) for (const uid of record['cardUids']) walk(uid);
  if (Array.isArray(record['years'])) {
    for (const year of record['years']) if (Array.isArray(year)) for (const uid of year) walk(uid);
  }
  if (Array.isArray(record['paidSources'])) {
    for (const source of record['paidSources']) {
      if (isRecord(source) && typeof source['cardUid'] === 'number') push(source['cardUid']);
    }
  }
  walk(record['choice']);
  return uids;
}

function cardDynamicFeatures(card: SeasonsCardView): number[] {
  const stored = card.stored;
  const storedTotal = ELEMENTS.reduce((sum, element) => sum + (stored?.[element] ?? 0), 0);
  const lockSources = card.lockSources?.length ?? 0;
  const lockPending = card.lockedBy !== undefined && card.lockedBy !== null;
  const paid = card.paid?.length ?? 0;
  const usedAbilityKeys = card.usedAbilityKeys?.length ?? 0;
  const activationErrors = card.activationErrors ? Object.keys(card.activationErrors).length : 0;
  return [
    storedTotal / 10,
    (stored?.water ?? 0) / 5,
    (stored?.air ?? 0) / 5,
    (stored?.fire ?? 0) / 5,
    (stored?.earth ?? 0) / 5,
    card.used ? 1 : 0,
    lockSources > 0 || lockPending ? 1 : 0,
    lockSources / 4,
    (card.ravenTokens ?? 0) / 4,
    card.trapArmed ? 1 : 0,
    card.copyOf !== undefined ? 1 : 0,
    paid / 5,
    usedAbilityKeys / 4,
    card.summonError ? 1 : 0,
    activationErrors / 4,
    (card.jewels ?? 0) / 5,
  ].slice(0, NN_CARD_DYNAMIC_DIMENSIONS);
}

function playedPoints(player: SeasonsPlayerView): number {
  return player.played.reduce((sum, card) => {
    const entry = cardTableEntryForId(card.printedId ?? card.i);
    return sum + (entry?.points ?? 0);
  }, 0);
}

function badgePenalty(badgesUsed: number): number {
  const penalties = nnCardTable().constants.badgePenalty;
  const index = Math.max(0, Math.min(badgesUsed, penalties.length - 1));
  return penalties[index] ?? 0;
}

function playerFeatures(
  view: SeasonsGameView,
  player: SeasonsPlayerView,
  seat: number,
): number[] {
  const actorSeat = view.turnOwner ?? view.currentPicker;
  return [
    player.crystals / 100,
    player.gauge / 15,
    player.maxEnergy / 10,
    player.energies.water / 10,
    player.energies.air / 10,
    player.energies.fire / 10,
    player.energies.earth / 10,
    Math.max(0, 4 - (player.badgesUsed ?? 0)) / 4,
    player.handCount / 9,
    player.played.length / 15,
    player.libraryCount / 15,
    ((player.seat - seat + view.playerCount) % view.playerCount) / 4,
    actorSeat === player.seat ? 1 : 0,
    view.startPlayer === player.seat ? 1 : 0,
    (player.transmuteBonus ?? 0) / 4,
    (player.draftedCount ?? 0) / 9,
  ];
}

function sumElementEnergies(player: SeasonsPlayerView, element: Element): number {
  return player.energies[element];
}

function globalFeatures(
  view: SeasonsGameView,
  seat: number,
  players: readonly SeasonsPlayerView[],
): number[] {
  const features = new Array<number>(NN_GLOBAL_DIMENSIONS).fill(0);
  const self = players.find((player) => player.seat === seat);
  const opponents = players.filter((player) => player.seat !== seat);
  features[0] = view.month / 36;
  features[1] = view.year / 3;
  features[2] = view.seasonIdx / 3;
  features[3] = (view.month % 3) / 3;
  features[4] = view.month >= 33 ? 1 : 0;
  features[5] = (35 - view.month) / 36;
  features[6] = view.startPlayer / 4;
  features[7] = view.playerCount / 4;
  for (let i = 0; i < NN_PHASES.length; i += 1) {
    features[8 + i] = view.phase === NN_PHASES[i] ? 1 : 0;
  }
  for (let i = 0; i < 4; i += 1) {
    features[12 + i] = view.turnOwner === i ? 1 : 0;
  }
  features[16] = view.turnOwner === null ? 1 : 0;
  if (self) {
    features[17] = self.crystals / 100;
    features[18] = self.gauge / 15;
    features[19] = self.maxEnergy / 10;
    features[20] = self.energies.water / 10;
    features[21] = self.energies.air / 10;
    features[22] = self.energies.fire / 10;
    features[23] = self.energies.earth / 10;
    features[24] = Math.max(0, 4 - (self.badgesUsed ?? 0)) / 4;
    features[25] = self.handCount / 9;
    features[26] = self.played.length / 15;
  }
  features[27] = opponents.reduce((sum, player) => sum + player.crystals, 0) / 100;
  features[28] = opponents.reduce((sum, player) => sum + player.gauge, 0) / 30;
  features[29] = opponents.reduce((sum, player) => sum + player.maxEnergy, 0) / 30;
  for (let i = 0; i < ELEMENTS.length; i += 1) {
    const element = ELEMENTS[i]!;
    features[30 + i] =
      opponents.reduce((sum, player) => sum + sumElementEnergies(player, element), 0) / 20;
  }
  features[34] =
    opponents.reduce((sum, player) => sum + Math.max(0, 4 - (player.badgesUsed ?? 0)), 0) / 8;
  features[35] = opponents.reduce((sum, player) => sum + player.handCount, 0) / 27;
  features[36] = opponents.reduce((sum, player) => sum + player.played.length, 0) / 45;
  features[37] = opponents.reduce((sum, player) => sum + player.libraryCount, 0) / 45;
  features[38] = opponents.reduce((sum, player) => sum + (player.transmuteBonus ?? 0), 0) / 8;
  features[39] = opponents.reduce((sum, player) => sum + (player.draftedCount ?? 0), 0) / 27;
  features[40] = opponents.length / 3;
  features[41] = view.teams ? 1 : 0;
  for (let i = 0; i < ELEMENTS.length; i += 1) {
    const element = ELEMENTS[i]!;
    const item = view.transmuteValues.find((entry) => entry.element === element);
    features[42 + i] = (item?.value ?? 0) / 3;
  }
  const pickedDice = view.dice.filter((die) => die.picked || die.pickedBy !== null).length;
  features[46] = (view.dice.length - pickedDice) / 5;
  features[47] = pickedDice / 5;
  features[48] = self ? self.crystals / 100 : 0;
  features[49] = self ? playedPoints(self) / 50 : 0;
  features[50] = self ? (self.handCount * nnCardTable().constants.handPenalty) / 20 : 0;
  features[51] = self ? badgePenalty(self.badgesUsed ?? 0) / 20 : 0;
  features[52] = view.deckCount / 60;
  features[53] = view.discardCount / 60;
  features[54] = self ? self.libraryCount / 15 : 0;
  const otusCount = view.otusPools
    ? view.otusPools.reduce((sum, pool) => sum + pool.cards.length, 0)
    : (view.otusPool?.length ?? 0);
  features[55] = otusCount / 9;
  features[56] = view.pendingChoice ? 1 : 0;
  features[57] = view.pendingChoice
    ? vocabularyIndex(NN_PENDING_KINDS, view.pendingChoice.kind) / NN_PENDING_KINDS.length
    : 0;
  features[58] = view.pendingQueueCount / 8;
  features[59] = view.myTurn ? 1 : 0;
  features[60] = view.canUndo ? 1 : 0;
  features[61] = view.canUseConsole ? 1 : 0;
  features[62] = view.pendingChoice
    ? view.pendingChoice.choosingSeat === seat
      ? 1
      : 0
    : 0;
  features[63] = view.draftRound / 9;
  return features;
}

function diceFeatures(view: SeasonsGameView, die: SeasonsGameView['dice'][number]): number[] {
  const features = new Array<number>(NN_DICE_DIMENSIONS).fill(0);
  const letterIndex = (NN_DICE_LETTERS as readonly string[]).indexOf(die.letter);
  if (letterIndex >= 0 && letterIndex < 4) features[letterIndex] = 1;
  const face = Math.max(1, Math.min(6, Math.floor(die.face)));
  features[3 + face] = 1; // 4..9 为 face 1..6 的 one-hot
  features[10] = die.pip / 3;
  features[11] = die.picked || die.pickedBy !== null ? 1 : 0;
  return features;
}

function historyFeatures(view: SeasonsGameView, seat: number, entry: SeasonsLogEntry): number[] {
  const features = new Array<number>(NN_HISTORY_DIMENSIONS).fill(0);
  const resolution = entry.resolution;
  features[0] = vocabularyIndex(NN_LOG_TYPES, entry.t) / NN_LOG_TYPES.length;
  const actor = resolution?.actor;
  features[1] = actor === undefined ? 2 / 2 : actor === seat ? 0 : 1 / 2;
  features[2] = resolution?.source?.cardId !== undefined
    ? (cardTableEntryForId(resolution.source.cardId)?.cardIndex ?? 0) / 96
    : 0;
  features[3] = resolution?.timing
    ? vocabularyIndex(NN_TIMINGS, resolution.timing) / NN_TIMINGS.length
    : 0;
  const changes = resolution?.changes ?? [];
  const energyDelta = [0, 0, 0, 0];
  let crystals = 0;
  let gauge = 0;
  let totalEnergy = 0;
  let badge = 0;
  let transmute = 0;
  let capacity = 0;
  let mark = 0;
  for (const change of changes) {
    switch (change.resource) {
      case 'energy': {
        const index = change.element ? (ELEMENTS as readonly string[]).indexOf(change.element) : -1;
        if (index >= 0) energyDelta[index] = (energyDelta[index] ?? 0) + change.delta;
        totalEnergy += change.delta;
        break;
      }
      case 'crystals':
        crystals += change.delta;
        break;
      case 'gauge':
        gauge += change.delta;
        break;
      case 'badge':
        badge += change.delta;
        break;
      case 'transmute':
        transmute += change.delta;
        break;
      case 'capacity':
        capacity += change.delta;
        break;
      case 'mark':
        mark += 1;
        break;
      default:
        break;
    }
  }
  for (let i = 0; i < 4; i += 1) features[4 + i] = (energyDelta[i] ?? 0) / 5;
  features[8] = crystals / 10;
  features[9] = gauge / 10;
  features[10] = totalEnergy / 10;
  features[11] = badge / 5;
  features[12] = transmute / 5;
  features[13] = capacity / 5;
  features[14] = mark / 4;
  features[15] = resolution !== undefined ? 1 : 0;
  return features;
}

function choiceContextFeatures(
  view: SeasonsGameView,
  seat: number,
  draftInfo: FairDraftInfo | undefined,
): number[] {
  const pending = view.pendingChoice;
  const options = pending?.options ?? {};
  const pendingCards = options['cards'];
  return [
    pending ? 1 : 0,
    pending ? vocabularyIndex(NN_PENDING_KINDS, pending.kind) / NN_PENDING_KINDS.length : 0,
    view.pendingQueueCount / 8,
    view.myTurn ? 1 : 0,
    view.canUndo ? 1 : 0,
    view.canUseConsole ? 1 : 0,
    pending ? (pending.choosingSeat === seat ? 1 : 0) : 0,
    typeof options['amount'] === 'number' ? options['amount'] / 10 : 0,
    typeof options['keep'] === 'number' ? options['keep'] / 9 : 0,
    Array.isArray(pendingCards) ? pendingCards.length / 9 : 0,
    view.draftRound / 9,
    draftInfo ? draftInfo.knownOpponentPicks.length / 8 : 0,
    draftInfo ? draftInfo.knownDraftRemovals.length / 15 : 0,
    draftInfo ? draftInfo.unknownFirstPicks / 3 : 0,
    draftInfo ? 1 : 0,
    view.phase === 'draft' ? 1 : 0,
  ];
}

/** 可见区域里的卡牌（顺序与 token 输出一致，用于 uid→定义映射）。 */
function visibleCards(view: SeasonsGameView, seat: number): SeasonsCardView[] {
  const cards: SeasonsCardView[] = [];
  const players = [...view.players].sort((a, b) => a.seat - b.seat);
  for (const player of players) {
    if (player.seat === seat) {
      if (player.hand) cards.push(...player.hand);
      cards.push(...player.played);
      if (player.library2) cards.push(...player.library2);
      if (player.library3) cards.push(...player.library3);
      if (player.draftHand) cards.push(...player.draftHand);
      if ((view.phase === 'draft' || view.phase === 'organize') && player.drafted) {
        cards.push(...player.drafted);
      }
    } else {
      cards.push(...player.played);
    }
  }
  if (view.otusPools && view.otusPools.length > 0) {
    for (const pool of view.otusPools) cards.push(...pool.cards);
  } else if (view.otusPool) {
    cards.push(...view.otusPool);
  }
  return cards;
}

export function encodeState(view: SeasonsGameView, seat: number, draftInfo?: FairDraftInfo): NnEncodedState {
  const players = [...view.players].sort((a, b) => a.seat - b.seat);
  const cardTokens: NnCardToken[] = [];
  const seenUids = new Set<number>();
  const addCards = (
    cards: readonly SeasonsCardView[] | null | undefined,
    region: NnCardRegion,
    owner: number,
  ): void => {
    if (!cards) return;
    for (const card of cards) {
      if (seenUids.has(card.u)) continue;
      seenUids.add(card.u);
      const entry = cardTableEntryForId(card.printedId ?? card.i);
      cardTokens.push({
        region,
        owner,
        cardIndex: entry?.cardIndex ?? 0,
        known: true,
        uid: card.u,
        static: entry
          ? [...entry.static]
          : new Array<number>(NN_CARD_STATIC_DIMENSIONS).fill(0),
        dynamic: cardDynamicFeatures(card),
      });
    }
  };
  for (const player of players) {
    if (player.seat === seat) {
      addCards(player.hand, 'hand', 0);
      addCards(player.played, 'self_played', 0);
      addCards(player.library2, 'library', 0);
      addCards(player.library3, 'library', 0);
      addCards(player.draftHand, 'draft_pack', 0);
      if (view.phase === 'draft' || view.phase === 'organize') {
        addCards(player.drafted, 'drafted', 0);
      }
    } else {
      addCards(player.played, 'opp_played', 1);
    }
  }
  if (view.otusPools && view.otusPools.length > 0) {
    for (const pool of view.otusPools) addCards(pool.cards, 'otus', 2);
  } else {
    addCards(view.otusPool, 'otus', 2);
  }
  const playerTokens: NnPlayerToken[] = players.map((player) => ({
    seat: player.seat,
    features: playerFeatures(view, player, seat),
  }));
  const diceTokens: NnDiceToken[] = view.dice.slice(0, 5).map((die) => ({
    dieId: die.id,
    features: diceFeatures(view, die),
  }));
  const historyTokens: NnHistoryToken[] = view.log.slice(-8).map((entry) => ({
    features: historyFeatures(view, seat, entry),
  }));
  return {
    cardTokens,
    playerTokens,
    globalFeatures: globalFeatures(view, seat, players),
    diceTokens,
    historyTokens,
    choiceContext: choiceContextFeatures(view, seat, draftInfo),
  };
}

function uniqueNumberList(values: readonly number[]): number[] {
  const seen = new Set<number>();
  const out: number[] = [];
  for (const value of values) {
    if (seen.has(value)) continue;
    seen.add(value);
    out.push(value);
  }
  return out;
}

export function encodeAction(
  view: SeasonsGameView,
  seat: number,
  action: SeasonsAction,
  phi: readonly number[],
  state?: NnEncodedState,
): NnEncodedAction {
  const encodedState = state ?? encodeState(view, seat);
  const uidToToken = new Map<number, number>();
  const tokenCardIndex = new Map<number, number>();
  encodedState.cardTokens.forEach((token, index) => {
    if (token.uid > 0) uidToToken.set(token.uid, index);
    tokenCardIndex.set(index, token.cardIndex);
  });
  const uniqueUids = uniqueNumberList(collectActionCardUids(action));
  const cardRefs: number[] = [];
  for (const uid of uniqueUids) {
    const index = uidToToken.get(uid);
    if (index !== undefined) cardRefs.push(index);
  }
  const params = new Array<number>(NN_ACTION_PARAM_DIMENSIONS).fill(0);
  const elementCounts = actionElementCounts(action);
  for (let i = 0; i < 4; i += 1) params[i] = (elementCounts[i] ?? 0) / 5;
  const record = action as unknown as Record<string, unknown>;
  const paidSources = Array.isArray(record['paidSources'])
    ? (record['paidSources'] as unknown[])
    : [];
  if (paidSources.length > 0) {
    let reserve = 0;
    let card = 0;
    for (const source of paidSources) {
      if (!isRecord(source)) continue;
      if (source['source'] === 'reserve') reserve += 1;
      if (source['source'] === 'card') card += 1;
    }
    const total = paidSources.length;
    params[5] = reserve / total;
    params[6] = card / total;
    params[7] = total / 8;
  }
  const choiceRecord =
    action.type === 'resolve-choice' && isRecord(record['choice']) ? record['choice'] : null;
  let targetSeat: number | null = null;
  if (typeof record['seat'] === 'number') targetSeat = record['seat'];
  else if (choiceRecord && typeof choiceRecord['seat'] === 'number') targetSeat = choiceRecord['seat'];
  else if (view.pendingChoice) targetSeat = view.pendingChoice.choosingSeat;
  if (targetSeat !== null && targetSeat >= 0 && targetSeat < 4) {
    params[8 + targetSeat] = 1;
  }
  let dieIndex = 0;
  if (action.type === 'draft-dice') dieIndex = action.dieIndex;
  else if (action.type === 'use-badge' && action.badgeType === 4) dieIndex = action.dieId;
  params[12] = dieIndex / 8;
  if (action.type === 'activate') {
    const tokenIndex = uidToToken.get(action.cardUid);
    const cardIndex = tokenIndex !== undefined ? tokenCardIndex.get(tokenIndex) : undefined;
    const entry = cardIndex !== undefined
      ? nnCardTable().cards.find((card) => card.cardIndex === cardIndex)
      : undefined;
    const abilityKeys = entry?.abilityKeys ?? [];
    const abilityKey = action.abilityKey;
    const index = abilityKey ? abilityKeys.indexOf(abilityKey) : 0;
    params[13] = (index >= 0 ? index : 0) / 4;
  }
  if (action.type === 'resolve-choice' && choiceRecord) {
    const direction = choiceRecord['direction'];
    params[14] = direction === 'forward' ? 1 : direction === 'backward' ? -1 : 0;
    if (typeof choiceRecord['steps'] === 'number') params[15] = choiceRecord['steps'] / 8;
  }
  if (action.type === 'use-badge') params[16] = action.badgeType / 4;
  if (view.pendingChoice && typeof view.pendingChoice.options['keep'] === 'number') {
    params[17] = (view.pendingChoice.options['keep'] as number) / 9;
  }
  if (action.type === 'transmute-batch') params[18] = action.elements.length / 4;
  params[19] = paidSources.length > 0 ? 1 : 0;
  params[20] = view.pendingChoice
    ? vocabularyIndex(NN_PENDING_KINDS, view.pendingChoice.kind) / NN_PENDING_KINDS.length
    : 0;
  params[21] = uniqueUids.length / 9;
  params[22] = Array.isArray(record['choice']) ? (record['choice'] as unknown[]).length / 9 : 0;
  params[23] = action.type === 'resolve-choice' ? 1 : 0;
  return {
    type: action.type,
    typeIndex: vocabularyIndex(NN_ACTION_TYPES, action.type),
    cardRefs,
    params,
    phi: phi.slice(0, NN_PHI_DIMENSIONS),
  };
}

export function encodeSample(input: NnEncodeInput): NnEncodedSample {
  const { view, seat, candidates, draftInfo } = input;
  const state = encodeState(view, seat, draftInfo);
  const actions = candidates.map((candidate) => {
    const phi =
      candidate.phi !== undefined
        ? candidate.phi
        : computePhiRule(view, seat, candidate.action).phi;
    return encodeAction(view, seat, candidate.action, phi, state);
  });
  return { state, actions };
}

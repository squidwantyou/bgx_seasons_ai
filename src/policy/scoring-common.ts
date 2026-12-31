/**
 * v3 / v5 共用的 view 特征与宏观/牌牌上下文。
 *
 * 这里只算「局面上下文」（季节、宏观特征、牌牌协同/克制），不决定 EV。
 * 两个 genome 的 EV 不同，但上下文结构相同，所以放一份。
 */
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import type {
  Element,
  SeasonsCardView,
  SeasonsGameView,
  SeasonsPlayerView,
} from '@bgx/seasons/protocol/seasons';
import { cardDefOf } from './features.js';
import type { MacroFeature, MacroGroup, MacroParams, PairCounter } from './schema3.js';

export const ELEMENT_LIST: readonly Element[] = ['water', 'air', 'fire', 'earth'];

/** 稳定卡牌 key：复制牌用原始牌面，普通牌用 i。 */
export function cardKeyOf(card: SeasonsCardView): number {
  return card.printedId ?? card.i;
}

export function seasonOfMonth(month: number): number {
  const season = Math.floor(month / 3);
  return Math.min(11, Math.max(0, season));
}

export interface PairTables {
  readonly pairSynergy: Readonly<Record<number, readonly number[]>>;
  readonly pairCounter: Readonly<Record<number, PairCounter>>;
}

export interface MacroTable {
  readonly macro: MacroParams;
}

export interface ContextTables {
  readonly cardTime: Readonly<Record<number, readonly number[]>>;
  readonly timeBias: readonly number[];
}

export interface ScoreContextBase {
  readonly season: number;
  readonly pairByCard: ReadonlyMap<number, number>;
  readonly macroByGroup: ReadonlyMap<MacroGroup, number>;
}

export function playerOf(view: SeasonsGameView, seat: number): SeasonsPlayerView | undefined {
  return view.players[seat];
}

export function cardTypeOf(card: SeasonsCardView): string | undefined {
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

export function pairScores(
  view: SeasonsGameView,
  seat: number,
  params: PairTables,
): Map<number, number> {
  const own = ownCardIds(view, seat);
  const opp = oppCardIds(view, seat);
  const scores = new Map<number, number>();
  for (const id of Object.keys(params.pairSynergy).map(Number)) {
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

export function macroScore(
  view: SeasonsGameView,
  seat: number,
  params: MacroTable,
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

export function createScoreContextBase(
  view: SeasonsGameView,
  seat: number,
  params: PairTables & MacroTable,
): ScoreContextBase {
  const pairByCard = pairScores(view, seat, params);
  const macroByGroup = new Map<MacroGroup, number>();
  for (const group of Object.keys(params.macro) as MacroGroup[]) {
    macroByGroup.set(group, macroScore(view, seat, params, group));
  }
  return {
    season: seasonOfMonth(view.month),
    pairByCard,
    macroByGroup,
  };
}

export function contextValue(
  params: ContextTables,
  card: SeasonsCardView,
  context: ScoreContextBase,
): number {
  const id = cardKeyOf(card);
  return (
    (params.cardTime[id]?.[context.season] ?? 0) +
    (params.timeBias[context.season] ?? 0) +
    (context.pairByCard.get(id) ?? 0)
  );
}

export function macroOf(context: ScoreContextBase, group: MacroGroup): number {
  return context.macroByGroup.get(group) ?? 0;
}

export function cardGroup(card: SeasonsCardView, prefix: 'draft' | 'summon'): MacroGroup {
  return cardTypeOf(card) === 'magic_item' ? `${prefix}_magic` : `${prefix}_familiar`;
}

/** 选择 uid 的得分（可正可负）；牺牲已打出牌时额外 -0.5。 */
export function choiceUidScore(
  uids: readonly number[],
  player: SeasonsPlayerView | undefined,
  pendingKind: string | undefined,
  energyValue: (card: SeasonsCardView) => number,
): number {
  if (!player || uids.length === 0) return 0;
  let score = 0;
  for (const uid of uids) {
    const inPlay = player.played.find((card) => card.u === uid);
    const inHand = player.hand?.find((card) => card.u === uid);
    const card = inPlay ?? inHand;
    if (!card) continue;
    const value = energyValue(card);
    score += pendingKind === 'sacrifice_cards' ? -value : value;
    if (inPlay && pendingKind === 'sacrifice_cards') score -= 0.5;
  }
  return score;
}

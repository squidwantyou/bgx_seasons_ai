/**
 * Rebuild a deterministic SeasonsState from a player-trimmed SeasonsGameView.
 *
 * The chushou client only receives view snapshots, but genome v4's planner
 * needs the engine state to reduce actions and roll playouts. Everything the
 * viewer can see is restored exactly; the cards hidden from this viewer
 * (opponent hand/libraries, deck, discard) are sampled from the remaining
 * base-card pool using a caller-supplied seed. If the counts do not balance
 * the reconstruction is refused (null) and the caller falls back to the
 * view-only prior policy.
 *
 * Only 2-player base-pool play phase, with no pending choice, unsupported
 * resignations, or visible replica cards is handled.
 */
import { BASE_CARDS } from '@bgx/seasons/server/cards/base';
import { COPIES_PER_CARD } from '@bgx/seasons/server/rules/const';
import type {
  CardInstance,
  SeasonsCardMarks,
  SeasonsDieState,
  SeasonsPlayerState,
  SeasonsState,
} from '@bgx/seasons/server/engine';
import type {
  SeasonsCardView,
  SeasonsGameView,
  SeasonsPlayerView,
} from '@bgx/seasons/protocol/seasons';
import { createRng, hashSeed } from '../rng.js';

const BASE_IDS = BASE_CARDS.map((def) => def.id).sort((a, b) => a - b);

function markFromView(card: SeasonsCardView): SeasonsCardMarks | null {
  const marks: SeasonsCardMarks = {};
  if (card.jewels !== undefined) marks.jewels = card.jewels;
  if (card.jewelElements && card.jewelElements.length > 0) {
    marks.jewelElements = [...card.jewelElements];
    const counts = { earth: 0, water: 0, air: 0, fire: 0 };
    for (const element of card.jewelElements) counts[element] += 1;
    if (counts.earth > 0) marks.storedEarth = counts.earth;
    if (counts.water > 0) marks.storedWater = counts.water;
    if (counts.air > 0) marks.storedAir = counts.air;
    if (counts.fire > 0) marks.storedFire = counts.fire;
  }
  if (card.trapArmed) marks.trapArmed = true;
  if (card.lockedBy !== undefined) marks.lockSource = card.lockedBy;
  if (card.lockSources && card.lockSources.length > 0) marks.lockSources = [...card.lockSources];
  if (card.printedId !== undefined) marks.ravenOriginalId = card.printedId;
  if (card.copySourceUid !== undefined) marks.ravenTarget = card.copySourceUid;
  return Object.keys(marks).length > 0 ? marks : null;
}

function restorePlayer(
  source: SeasonsPlayerView,
  hidden: { hand: SeasonsCardView[]; library2: SeasonsCardView[]; library3: SeasonsCardView[] } | null,
): SeasonsPlayerState {
  const activatedThisTurn: string[] = [];
  const cardMarks: Record<string, SeasonsCardMarks> = {};
  const played: CardInstance[] = source.played.map((card) => {
    for (const key of card.usedAbilityKeys ?? []) activatedThisTurn.push(key);
    const marks = markFromView(card);
    if (marks) cardMarks[String(card.u)] = marks;
    const instance: CardInstance = { i: card.i, u: card.u };
    if (card.stored) instance.stored = { ...card.stored };
    if (card.paid) instance.paid = [...card.paid];
    return instance;
  });

  const toRefs = (cards: SeasonsCardView[] | null | undefined): CardInstance[] =>
    (cards ?? []).map((card) => ({ i: card.i, u: card.u }));

  const player: SeasonsPlayerState = {
    seat: source.seat,
    hand: toRefs(source.hand ?? hidden?.hand ?? null),
    library2: toRefs(source.library2 ?? hidden?.library2 ?? null),
    library3: toRefs(source.library3 ?? hidden?.library3 ?? null),
    played,
    energies: { ...source.energies },
    crystals: source.crystals,
    gauge: source.gauge,
    maxEnergy: source.maxEnergy,
    badgesUsed: source.badgesUsed,
    badgeDrawDieId: source.badgeDrawDieId,
    badgeDraw: source.badgeDraw ? toRefs(source.badgeDraw) : null,
    draftHand: [],
    drafted: [],
    organizeYear1: [],
    organizeYear2: [],
    organizeDone: true,
    canTransmute: source.canTransmute,
    transmuteBonus: source.transmuteBonus,
    transmutedThisTurn: false,
    activatedThisTurn,
  };
  if (Object.keys(cardMarks).length > 0) player.cardMarks = cardMarks;
  return player;
}

/**
 * @param view   player-trimmed view (view.players[seat].isYou must be true)
 * @param seat   viewer / player to act
 * @param seed   determinization seed for hidden cards
 */
export function reconstructStateFromView(
  view: SeasonsGameView,
  seat: number,
  seed: string | number,
): SeasonsState | null {
  if (view.phase !== 'play') return null;
  if (view.turnOwner === null || view.currentPicker !== view.turnOwner) return null;
  if (view.pendingChoice !== null || view.pendingQueueCount !== 0) return null;
  if (view.playerCount !== 2 || view.players.length !== 2) return null;
  if (view.result !== null) return null;
  if ((view.resignedSeats?.length ?? 0) > 0) return null;
  if (view.teams && view.teams.length > 0) return null;
  if (!view.season) return null;
  if (!view.players[seat]?.isYou || view.players[seat]?.hand === null) return null;
  if (view.players[seat]?.library2 === null || view.players[seat]?.library3 === null) return null;

  const other = view.players[1 - seat];
  if (!other) return null;

  const self = view.players[seat]!;
  const known: SeasonsCardView[] = [];
  for (const viewer of view.players) for (const card of viewer.played) known.push(card);
  for (const card of self.hand ?? []) known.push(card);
  for (const card of self.library2 ?? []) known.push(card);
  for (const card of self.library3 ?? []) known.push(card);
  if (self.badgeDraw) for (const card of self.badgeDraw) known.push(card);
  const otusGroups = view.otusPools ?? (view.otusPool ? [{ sourceUid: 0, cards: view.otusPool, usedBy: [] }] : []);
  for (const group of otusGroups) for (const card of group.cards) known.push(card);

  // Visible replica/oracle-copy cards are not physical base cards: refuse.
  if (known.some((card) => card.copyOf !== undefined || card.printedId !== undefined || card.copySourceUid !== undefined)) {
    return null;
  }

  const knownCount = new Map<number, number>();
  let maxUid = 0;
  for (const card of known) {
    knownCount.set(card.i, (knownCount.get(card.i) ?? 0) + 1);
    if (card.u > maxUid) maxUid = card.u;
  }
  const unknownIds: number[] = [];
  for (const id of BASE_IDS) {
    const used = knownCount.get(id) ?? 0;
    if (used > COPIES_PER_CARD) return null;
    for (let i = used; i < COPIES_PER_CARD; i += 1) unknownIds.push(id);
  }
  if ([...knownCount.keys()].some((id) => !BASE_IDS.includes(id))) return null;

  const target =
    view.deckCount +
    view.discardCount +
    other.handCount +
    other.library2Count +
    other.library3Count;
  if (unknownIds.length !== target) return null;

  const rng = createRng(seed);
  const shuffled = rng.shuffle(unknownIds);
  let cursor = 0;
  const take = (count: number): SeasonsCardView[] => {
    const out: SeasonsCardView[] = [];
    for (let i = 0; i < count; i += 1) {
      const id = shuffled[cursor++];
      if (id === undefined) throw new Error('view-state: hidden card pool exhausted');
      out.push({ i: id, u: maxUid + cursor });
    }
    return out;
  };

  const oppHand = take(other.handCount);
  const oppLibrary2 = take(other.library2Count);
  const oppLibrary3 = take(other.library3Count);
  const discard = take(view.discardCount);
  const deck = take(shuffled.length - cursor);

  const players: SeasonsPlayerState[] = [0, 1].map((index) => {
    const source = view.players[index]!;
    return index === seat
      ? restorePlayer(source, null)
      : restorePlayer(source, { hand: oppHand, library2: oppLibrary2, library3: oppLibrary3 });
  });

  const dice: SeasonsDieState[] = view.dice.map((die) => ({
    id: die.id,
    letter: die.letter,
    face: die.face,
    pip: die.pip,
    rewards: { ...die.rewards },
    pickedBy: die.pickedBy,
  }));

  // In the action phase both players have picked dice. `dicePicked` is the
  // action order: everyone who already acted, then the current actor, then
  // the remaining seats (only 2 players are supported).
  const dicePicked = [...view.pickedThisSeason];
  if (!dicePicked.includes(view.turnOwner)) dicePicked.push(view.turnOwner);
  for (let s = 0; s < view.playerCount; s += 1) {
    if (!dicePicked.includes(s)) dicePicked.push(s);
  }

  const otusPool = otusGroups.flatMap((group) =>
    group.cards.map((card) => ({
      i: card.i,
      u: card.u,
      ...(group.sourceUid > 0 ? { sourceUid: group.sourceUid } : {}),
    })),
  );
  const otusUsedBySource: Record<string, number[]> = {};
  for (const group of otusGroups) otusUsedBySource[String(group.sourceUid)] = [...group.usedBy];

  const state: SeasonsState = {
    version: 1,
    ...(view.rulesVersion === 'seasons-90-v2' ? { rulesVersion: 'seasons-90-v2' as const } : {}),
    ...(view.consoleEnabled ? { consoleEnabled: true } : {}),
    ...(view.noCrystalBadgeStack ? { noCrystalBadgeStack: true } : {}),
    actionSeq: 0,
    rngSeed: hashSeed(String(seed)),
    rngCursor: 0,
    phase: 'play',
    draftRound: view.draftRound,
    players,
    deck: deck.map((card) => ({ i: card.i, u: card.u })),
    discard: discard.map((card) => ({ i: card.i, u: card.u })),
    month: view.month,
    year: view.year,
    seasonIdx: view.seasonIdx,
    season: { index: view.season.index, dice },
    startPlayer: view.startPlayer,
    currentPicker: view.turnOwner,
    turnOwner: view.turnOwner,
    pickedThisSeason: [...view.pickedThisSeason],
    dicePicked,
    pendingChoice: null,
    pendingQueue: [],
    pendingCards: null,
    result: null,
    resignedSeat: null,
    resignedSeats: [],
    log: [],
    otusPool,
    otusUsed: [],
    otusUsedThisRound: [...(view.otusUsedThisRound ?? view.players.map(() => 0))],
    otusUsedBySource,
    replicaDeck: 10,
    replicaSupply: 10,
  };
  return state;
}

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
  const usedUids = new Set<number>();
  for (const card of known) {
    knownCount.set(card.i, (knownCount.get(card.i) ?? 0) + 1);
    usedUids.add(card.u);
    if (card.u > maxUid) maxUid = card.u;
  }

  // Opponent picks known from the viewer's draft intel (2-player only). For
  // rounds 2-9 the opponent's pick is attributable, so every opponent card
  // that is not already visible must still sit in their hidden zones or the
  // discard pile (or, rarely, back in the deck). Sampling those concrete
  // cards first is far more faithful than a uniform draw from the whole
  // remainder, because it pins down most of the hidden hand/decks.
  let knownHidden: { i: number; u: number }[] = [];
  if (view.playerCount === 2 && view.draftInfo && view.draftInfo.seat === seat) {
    const seen = new Set<number>();
    for (const group of view.draftInfo.groups) {
      for (let index = 0; index < group.cards.length; index += 1) {
        const card = group.cards[index]!;
        const takenBy = group.seats[index];
        if (takenBy === undefined || takenBy === seat) continue;
        if (usedUids.has(card.u) || seen.has(card.u)) continue;
        if (!BASE_IDS.includes(card.i)) continue;
        seen.add(card.u);
        knownHidden.push({ i: card.i, u: card.u });
      }
    }
  }

  const buildPool = (
    hidden: readonly { i: number; u: number }[],
  ): { unknownIds: number[]; maxUid: number } | null => {
    const counts = new Map<number, number>(knownCount);
    let uid = maxUid;
    for (const card of hidden) {
      counts.set(card.i, (counts.get(card.i) ?? 0) + 1);
      if (card.u > uid) uid = card.u;
    }
    const ids: number[] = [];
    for (const id of BASE_IDS) {
      const used = counts.get(id) ?? 0;
      if (used > COPIES_PER_CARD) return null;
      for (let i = used; i < COPIES_PER_CARD; i += 1) ids.push(id);
    }
    for (const id of counts.keys()) if (!BASE_IDS.includes(id)) return null;
    return { unknownIds: ids, maxUid: uid };
  };

  const target =
    view.deckCount +
    view.discardCount +
    other.handCount +
    other.library2Count +
    other.library3Count;

  let pool = buildPool(knownHidden);
  if (pool === null || pool.unknownIds.length + knownHidden.length !== target) {
    // Draft intel doesn't line up with the visible counts (edge cases such as
    // cards removed from the game); ignore it rather than refuse the state.
    knownHidden = [];
    pool = buildPool(knownHidden);
  }
  if (pool === null || pool.unknownIds.length + knownHidden.length !== target) return null;
  maxUid = pool.maxUid;
  const unknownIds = pool.unknownIds;

  const rng = createRng(seed);
  const shuffled = rng.shuffle(unknownIds);
  const hidden = rng.shuffle([...knownHidden]);
  let hiddenCursor = 0;
  let cursor = 0;
  const take = (count: number): SeasonsCardView[] => {
    const out: SeasonsCardView[] = [];
    while (out.length < count && hiddenCursor < hidden.length) {
      const card = hidden[hiddenCursor++]!;
      out.push({ i: card.i, u: card.u });
    }
    while (out.length < count) {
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
  const deck = take(view.deckCount);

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

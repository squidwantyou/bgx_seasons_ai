import type { SeasonsGameView, SeasonsPlayerView } from '@bgx/seasons/protocol/seasons';

/** One opponent pick that can be attributed from the observer's own pack history. */
export interface KnownOpponentPick {
  readonly seat: number;
  readonly uid: number;
  /** 1-based draft round of that opponent pick. Round 1 is never attributable. */
  readonly round: number;
}

/** A card known to have left one of the observer's packs, without per-seat attribution. */
export interface KnownDraftRemoval {
  readonly uid: number;
  /** 1-based round in which the observer saw this pack return and detected the removal. */
  readonly inferredAtRound: number;
  /** 3/4p picks are not publicly attributed; 2p uses knownOpponentPicks instead. */
  readonly attributed: false;
}

/**
 * Draft knowledge derivable from a player's own observation sequence.
 *
 * `fairDraftInfo(state, seat)` in the design doc cannot be implemented from a
 * single state snapshot: the state keeps current packs but not the packs the
 * observer saw on previous rounds, and those earlier packs are exactly what a
 * player compares against. This tracker consumes views in order, so it works
 * both for a live client (which only receives views) and for offline replay.
 */
export interface FairDraftInfo {
  readonly seat: number;
  readonly playerCount: number;
  readonly knownOpponentPicks: readonly KnownOpponentPick[];
  readonly knownDraftRemovals: readonly KnownDraftRemoval[];
  /** Number of opponents whose round-1 pick can never be derived. */
  readonly unknownFirstPicks: number;
}

const DRAFT_ROUNDS = 9;

function sortedUids(ids: Iterable<number>): number[] {
  return [...ids].sort((a, b) => a - b);
}

export class DraftKnowledgeTracker {
  /** round (1-based) -> the observer's full pack before that round's own pick. */
  private readonly packs = new Map<number, ReadonlySet<number>>();
  private readonly knownPicks = new Map<string, KnownOpponentPick>();
  private readonly removals = new Map<number, KnownDraftRemoval>();
  private seat: number | null;
  private playerCount = 0;
  private observedDraft = false;

  constructor(seat?: number) {
    this.seat = seat ?? null;
  }

  /** Feed one view. Repeated views for the same state are harmless and idempotent. */
  observe(view: SeasonsGameView): FairDraftInfo {
    const me = this.viewer(view);
    if (!me) return this.snapshot();
    this.playerCount = view.playerCount;
    if (this.seat === null) this.seat = me.seat;

    // Only the draft phase carries packs; organize keeps the last state but no
    // new pack appears, so no further inference is possible.
    if (view.phase === 'draft') {
      const round = view.draftRound + 1;
      if (round <= DRAFT_ROUNDS && !this.packs.has(round)) {
        this.observedDraft = true;
        const pack = new Set((me.draftHand ?? []).map((card) => card.u));
        // A view can arrive after this seat has picked but before the round
        // advances. Put the already-picked card back to recover the full pack.
        if ((me.drafted?.length ?? 0) >= round) {
          const picked = me.drafted?.[round - 1];
          if (!picked) return this.snapshot();
          pack.add(picked.u);
        }
        this.packs.set(round, pack);
      }
      this.infer(round, view, me);
    }
    return this.snapshot();
  }

  snapshot(): FairDraftInfo {
    const seat = this.seat ?? 0;
    return {
      seat,
      playerCount: this.playerCount,
      knownOpponentPicks: [...this.knownPicks.values()].sort(
        (a, b) => a.round - b.round || a.seat - b.seat || a.uid - b.uid,
      ),
      knownDraftRemovals: [...this.removals.values()].sort(
        (a, b) => a.inferredAtRound - b.inferredAtRound || a.uid - b.uid,
      ),
      unknownFirstPicks: this.observedDraft ? Math.max(0, this.playerCount - 1) : 0,
    };
  }

  private viewer(view: SeasonsGameView): SeasonsPlayerView | undefined {
    if (this.seat !== null) {
      const bySeat = view.players.find((player) => player.seat === this.seat);
      if (bySeat) return bySeat;
    }
    return view.players.find((player) => player.isYou);
  }

  private infer(round: number, view: SeasonsGameView, me: SeasonsPlayerView): void {
    const players = view.playerCount;
    if (players < 2) return;
    // 2p swaps packs every round: round t's pack last belonged to us at t-2,
    // so one opponent pick happened in between. 3/4p packs return after n
    // rounds and n-1 opponent picks; those cannot be attributed per seat
    // because BGX does not reveal which card another seat picked.
    const priorRound = players === 2 ? round - 2 : round - players;
    if (priorRound < 1) return;
    const prior = this.packs.get(priorRound);
    const current = this.packs.get(round);
    if (!prior || !current) return;
    const ownPick = me.drafted?.[priorRound - 1];
    if (!ownPick) return;

    const remaining = new Set(prior);
    remaining.delete(ownPick.u);
    const removed = sortedUids([...remaining].filter((uid) => !current.has(uid)));
    if (removed.length !== players - 1) return;

    if (players === 2) {
      const opponent = view.players.find((player) => player.seat !== this.seat);
      if (!opponent) return;
      const uid = removed[0];
      if (uid === undefined) return;
      const pickRound = round - 1;
      const key = `${opponent.seat}:${pickRound}`;
      if (!this.knownPicks.has(key)) {
        this.knownPicks.set(key, { seat: opponent.seat, uid, round: pickRound });
      }
      return;
    }

    for (const uid of removed) {
      if (!this.removals.has(uid)) {
        this.removals.set(uid, { uid, inferredAtRound: round, attributed: false });
      }
    }
  }
}

/** Convenience for offline callers holding a player's view sequence in order. */
export function fairDraftInfo(
  seat: number,
  views: readonly SeasonsGameView[],
): FairDraftInfo {
  const tracker = new DraftKnowledgeTracker(seat);
  for (const view of views) tracker.observe(view);
  return tracker.snapshot();
}

/**
 * One tracker per seat for a live client that only ever receives that seat's
 * own views. Keeps the observer's visible knowledge isolated from other seats
 * in the same process (A1 rooms host two bots side by side).
 */
export class DraftKnowledgeBook {
  private readonly trackers = new Map<number, DraftKnowledgeTracker>();

  observe(seat: number, view: SeasonsGameView): FairDraftInfo {
    let tracker = this.trackers.get(seat);
    if (!tracker) {
      tracker = new DraftKnowledgeTracker(seat);
      this.trackers.set(seat, tracker);
    }
    return tracker.observe(view);
  }

  info(seat: number): FairDraftInfo | undefined {
    return this.trackers.get(seat)?.snapshot();
  }

  reset(): void {
    this.trackers.clear();
  }
}

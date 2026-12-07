import { draftCardScore, type DraftModel } from './model.js';

/**
 * Offline reconstruction context.  `opponentNextPack` is the pack the opponent
 * received immediately after this pick, and `finalDeck` is this player's nine
 * drafted cards.  Both come from a finished game log; a live client does not
 * have them.  The flow engine is therefore a benchmark/replay tool, not a
 * policy that can be used on a real turn.
 */
export interface DraftFlowContext {
  readonly pack: readonly number[];
  readonly opponentNextPack: readonly number[];
  readonly finalDeck: readonly number[];
  readonly alreadyPicked: readonly number[];
}

export interface DraftFlowDecision {
  readonly card: number;
  readonly removed: readonly number[];
  readonly candidates: readonly number[];
}

function counts(cards: readonly number[]): Map<number, number> {
  const out = new Map<number, number>();
  for (const card of cards) out.set(card, (out.get(card) ?? 0) + 1);
  return out;
}

export class DraftFlowEngine {
  constructor(private readonly model: DraftModel) {}

  decide(context: DraftFlowContext): DraftFlowDecision {
    const pack = counts(context.pack);
    const next = counts(context.opponentNextPack);
    const removed: number[] = [];
    for (const [card, count] of pack) {
      const left = count - (next.get(card) ?? 0);
      for (let i = 0; i < left; i += 1) removed.push(card);
    }
    if (removed.length === 0) throw new Error('flow constraint removed no cards');
    const final = counts(context.finalDeck);
    const got = counts(context.alreadyPicked);
    const preferred = removed.filter((card) => (final.get(card) ?? 0) - (got.get(card) ?? 0) > 0);
    const candidates = preferred.length > 0 ? preferred : removed;
    let best = candidates[0];
    if (best === undefined) throw new Error('flow constraint has no candidate');
    for (const card of candidates) {
      if (draftCardScore(this.model, card) > draftCardScore(this.model, best) ||
          (draftCardScore(this.model, card) === draftCardScore(this.model, best) && card > best)) {
        best = card;
      }
    }
    return { card: best, removed, candidates };
  }
}

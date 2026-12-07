import { draftCardScore, type DraftModel } from './model.js';

export interface DraftContext {
  /** Cards visible in the current pack. */
  readonly pack: readonly number[];
  /** Cards this player has already picked, oldest first. */
  readonly own: readonly number[];
  readonly seat: 0 | 1;
  /** 1-based pick number (BGA uses 1..9). */
  readonly pickIndex: number;
}

export interface DraftRankedCard {
  readonly card: number;
  readonly score: number;
}

export interface DraftDecision {
  readonly card: number;
  readonly score: number;
  readonly ranked: readonly DraftRankedCard[];
}

/**
 * Draft-only decision machine.  It deliberately knows nothing about play,
 * activate, transmute or the rest of the Seasons engine: the input is the
 * visible pack plus this player's own previous picks, the output is one card.
 */
export class DraftDecisionEngine {
  constructor(private readonly model: DraftModel) {}

  decide(context: DraftContext): DraftDecision {
    if (context.pack.length === 0) {
      throw new Error('draft pack is empty');
    }
    const seen = new Set<number>();
    const ranked: DraftRankedCard[] = [];
    for (const card of context.pack) {
      if (seen.has(card)) continue;
      seen.add(card);
      ranked.push({ card, score: draftCardScore(this.model, card) });
    }
    if (ranked.length === 0) throw new Error('draft pack has no cards');
    ranked.sort((a, b) => b.score - a.score || b.card - a.card);
    const best = ranked[0];
    if (best === undefined) throw new Error('draft pack has no cards');
    return { card: best.card, score: best.score, ranked };
  }
}

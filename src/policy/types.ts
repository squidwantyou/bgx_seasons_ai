import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import type { Rng } from '../rng.js';
import type { SeasonsParams } from './params.js';

export interface DecisionContext {
  readonly seat: number;
  readonly rng: Rng;
  readonly params: SeasonsParams;
  readonly policyId: string;
}

export interface PolicyDecision {
  readonly action: SeasonsAction;
  readonly candidateIndex: number;
  readonly score: number;
  readonly reason?: string;
}

export interface SeasonsPolicy {
  readonly id: string;
  decide(
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision;
}

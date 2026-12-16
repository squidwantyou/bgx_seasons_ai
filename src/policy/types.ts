import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import type { Rng } from '../rng.js';
import type { FairDraftInfo } from './draft-info.js';
import type { SeasonsParams } from './params.js';

export interface DecisionContext {
  readonly seat: number;
  readonly rng: Rng;
  readonly params: SeasonsParams;
  readonly policyId: string;
  /** Visible draft knowledge for `seat` (optional so old callers stay valid). */
  readonly draftInfo?: FairDraftInfo;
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

/**
 * M2 NN policy wrapper: a `SeasonsPolicy` that encodes the decision view with
 * the M1 encoder and ranks candidates with the M1 model forward.
 *
 * Only `view + draftInfo + candidates` are used (same visibility contract as
 * `bc:eval`); ties go to the first candidate in input order. The same class is
 * used for offline BC top-1 evaluation (`pnpm bc:eval --policy nn --weights`)
 * and for future A1/A2 wiring.
 */
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import type { SeasonsPolicy, DecisionContext, PolicyDecision } from '../policy/types.js';
import { encodeAction, encodeState, type NnEncodedState } from './encoder.js';
import { computePhiRule } from './phi-rule.js';
import type { NnModel, NnModelFile } from './model.js';
import { createNnModel } from './model.js';

export const NN_POLICY_ID = 'nn' as const;

export interface NnCandidateScores {
  readonly state: NnEncodedState;
  readonly scores: readonly number[];
  readonly bestIndex: number;
}

export interface NnPolicyOptions {
  /** Defaults to `nn:<cardPoolHash 前 8 位>`. */
  readonly id?: string;
}

export class NnPolicy implements SeasonsPolicy {
  readonly id: string;

  constructor(private readonly model: NnModel, options: NnPolicyOptions = {}) {
    this.id = options.id ?? `${NN_POLICY_ID}:${model.cardPoolHash.slice(0, 8)}`;
  }

  /** Encode one decision and return every candidate's NN score (also used by search). */
  scoreCandidates(
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): NnCandidateScores {
    if (candidates.length === 0) throw new Error('NnPolicy 收到空候选');
    const state = encodeState(view, ctx.seat, ctx.draftInfo);
    const actions = candidates.map((action) => {
      const phi = computePhiRule(view, ctx.seat, action).phi;
      return encodeAction(view, ctx.seat, action, phi, state);
    });
    const output = this.model.forward({ state, actions });
    if (output.scores.length !== candidates.length) {
      throw new Error(
        `NnPolicy: forward returned ${output.scores.length} scores for ${candidates.length} candidates`,
      );
    }
    let bestIndex = 0;
    let bestScore = Number.NEGATIVE_INFINITY;
    for (let index = 0; index < output.scores.length; index += 1) {
      const score = output.scores[index]!;
      if (Number.isFinite(score) && score > bestScore) {
        bestScore = score;
        bestIndex = index;
      }
    }
    if (bestScore === Number.NEGATIVE_INFINITY) {
      // All scores are NaN/inf: keep a legal decision instead of throwing.
      bestIndex = 0;
      bestScore = output.scores[0]!;
    }
    return { state, scores: output.scores, bestIndex };
  }

  decide(
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision {
    const scored = this.scoreCandidates(view, candidates, ctx);
    const bestIndex = scored.bestIndex;
    const bestScore = scored.scores[bestIndex]!;
    return {
      action: candidates[bestIndex]!,
      candidateIndex: bestIndex,
      score: bestScore,
      reason: `nn score=${bestScore.toFixed(4)}`,
    };
  }
}

/** Build an `NnPolicy` from a parsed model weight file. */
export function createNnPolicyFromFile(
  file: NnModelFile,
  options: NnPolicyOptions = {},
): NnPolicy {
  return new NnPolicy(createNnModel(file.parameters), options);
}

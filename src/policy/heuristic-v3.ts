/**
 * heuristic-v3：与 v1 相同的 argmax/tie-break，只把打分换成 v3 参数。
 */
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { createScoreContextV3, scoreActionV3 } from './features-v3.js';
import type { GenomeV3Params } from './schema3.js';
import type { DecisionContext, PolicyDecision, SeasonsPolicy } from './types.js';

const EPSILON = 1e-9;

export class HeuristicPolicyV3 implements SeasonsPolicy {
  readonly id = 'heuristic-v3';

  constructor(
    private readonly params: GenomeV3Params,
    private readonly options: { readonly draftPrior?: boolean } = {},
  ) {}

  decide(view: SeasonsGameView, candidates: readonly SeasonsAction[], ctx: DecisionContext): PolicyDecision {
    if (candidates.length === 0) throw new Error('HeuristicPolicyV3 收到空候选');
    const context = createScoreContextV3(view, ctx.seat, this.params, this.options);
    const thresholds = this.params.base.thresholds;
    const scored = candidates.map((action, candidateIndex) => {
      let score = scoreActionV3(action, view, ctx.seat, this.params, context);
      if (action.type === 'summon' && score < thresholds.minSummonScore) score -= 1000;
      if (action.type === 'end-turn') score += thresholds.endTurnBias;
      return { action, candidateIndex, score };
    });
    let best = Number.NEGATIVE_INFINITY;
    for (const entry of scored) if (entry.score > best) best = entry.score;
    const ties = scored.filter((entry) => Math.abs(entry.score - best) <= EPSILON);
    const chosen = ties[ctx.rng.int(ties.length)];
    if (!chosen) throw new Error('HeuristicPolicyV3 没有可选项');
    return {
      action: chosen.action,
      candidateIndex: chosen.candidateIndex,
      score: chosen.score,
      reason: `heuristic-v3 score=${chosen.score.toFixed(3)} ties=${ties.length}`,
    };
  }
}

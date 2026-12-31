/**
 * heuristic-v5：精简基因组 + argmax / tie-break。
 */
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { createScoreContextV5, scoreActionV5 } from './features-v5.js';
import type { GenomeV5Params } from './schema5.js';
import type { DecisionContext, PolicyDecision, SeasonsPolicy } from './types.js';

const EPSILON = 1e-9;

export class HeuristicPolicyV5 implements SeasonsPolicy {
  readonly id = 'heuristic-v5';

  constructor(private readonly params: GenomeV5Params) {}

  decide(view: SeasonsGameView, candidates: readonly SeasonsAction[], ctx: DecisionContext): PolicyDecision {
    if (candidates.length === 0) throw new Error('HeuristicPolicyV5 收到空候选');
    const context = createScoreContextV5(view, ctx.seat, this.params);
    const thresholds = this.params.base.thresholds;
    const scored = candidates.map((action, candidateIndex) => {
      let score = scoreActionV5(action, view, ctx.seat, this.params, context);
      if (action.type === 'summon' && score < thresholds.minSummonScore) score -= 1000;
      if (action.type === 'end-turn') score += thresholds.endTurnBias;
      return { action, candidateIndex, score };
    });
    let best = Number.NEGATIVE_INFINITY;
    for (const entry of scored) if (entry.score > best) best = entry.score;
    const ties = scored.filter((entry) => Math.abs(entry.score - best) <= EPSILON);
    const chosen = ties[ctx.rng.int(ties.length)];
    if (!chosen) throw new Error('HeuristicPolicyV5 没有可选项');
    return {
      action: chosen.action,
      candidateIndex: chosen.candidateIndex,
      score: chosen.score,
      reason: `heuristic-v5 score=${chosen.score.toFixed(3)} ties=${ties.length}`,
    };
  }
}

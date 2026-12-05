/**
 * heuristic-v1：加权特征打分，不做模拟（SPEC §7.5）。
 *
 * 打分只依赖 view 与候选本身；同分用 ctx.rng 做确定性 tie-break。
 */
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import type { DecisionContext, PolicyDecision, SeasonsPolicy } from './types.js';
import { scoreAction } from './features.js';

const EPSILON = 1e-9;

export class HeuristicPolicy implements SeasonsPolicy {
  readonly id = 'heuristic-v1';

  decide(
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision {
    if (candidates.length === 0) throw new Error('HeuristicPolicy 收到空候选');
    const weights = ctx.params.weights;
    const thresholds = ctx.params.thresholds;
    const scored = candidates.map((action, candidateIndex) => {
      let score = scoreAction(action, view, ctx.seat, weights);
      if (action.type === 'summon' && score < thresholds.minSummonScore) score -= 1000;
      if (action.type === 'end-turn') score += thresholds.endTurnBias;
      return { action, candidateIndex, score };
    });
    let best = Number.NEGATIVE_INFINITY;
    for (const entry of scored) if (entry.score > best) best = entry.score;
    const ties = scored.filter((entry) => Math.abs(entry.score - best) <= EPSILON);
    const chosen = ties[ctx.rng.int(ties.length)];
    if (!chosen) throw new Error('HeuristicPolicy 没有可选项');
    return {
      action: chosen.action,
      candidateIndex: chosen.candidateIndex,
      score: chosen.score,
      reason: `heuristic score=${chosen.score.toFixed(3)} ties=${ties.length}`,
    };
  }
}

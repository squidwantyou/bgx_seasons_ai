/**
 * Genome v4 planner policy: prior scorer + bounded full-game playout lookahead.
 *
 * At play decisions, candidates are first scored by the nested v3 prior. The
 * top `candidateLimit` candidates (0 = all) are then played to the end of the
 * game with the prior policy, using common random numbers, and the candidate
 * with the best final score margin wins. Draft and other phases use the prior
 * directly; when the prior's top-2 gap exceeds `marginThreshold` the search is
 * skipped as well.
 */
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { actorOf } from '../engine/actor.js';
import { createRng } from '../rng.js';
import { generateCandidates } from './candidates.js';
import { createScoreContextV3, scoreActionV3 } from './features-v3.js';
import { HeuristicPolicyV3 } from './heuristic-v3.js';
import { defaultParams } from './params.js';
import type { GenomeV4Params } from './schema4.js';
import type { DecisionContext, PolicyDecision, StateAwarePolicy } from './types.js';

const MAX_ROLLOUT_STEPS = 5000;

interface BaseCandidate {
  readonly action: SeasonsAction;
  readonly candidateIndex: number;
  readonly score: number;
}

function finalMargin(state: SeasonsState, seat: number): number | null {
  const result = state.result;
  if (!result) return null;
  const scores = new Map(result.players.map((player) => [player.seat, player.score]));
  if (!scores.has(seat) || !scores.has(1 - seat)) return null;
  return (scores.get(seat) ?? 0) - (scores.get(1 - seat) ?? 0);
}

export class PlannerPolicyV4 implements StateAwarePolicy {
  readonly id = 'planner-v4';
  private readonly priorPolicy: HeuristicPolicyV3;

  constructor(private readonly params: GenomeV4Params) {
    this.priorPolicy = new HeuristicPolicyV3(params.prior);
  }

  decide(view: SeasonsGameView, candidates: readonly SeasonsAction[], ctx: DecisionContext): PolicyDecision {
    return this.priorPolicy.decide(view, candidates, ctx);
  }

  decideWithState(
    state: SeasonsState,
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision {
    const planner = this.params.planner;
    if (
      view.phase !== 'play' ||
      candidates.length <= 1 ||
      view.month < planner.minMonth ||
      view.month > planner.maxMonth
    ) {
      return this.priorPolicy.decide(view, candidates, ctx);
    }

    const base = this.baseScores(view, candidates, ctx);
    const sorted = [...base].sort(
      (left, right) => right.score - left.score || left.candidateIndex - right.candidateIndex,
    );
    if (sorted.length > 1 && sorted[0]!.score - sorted[1]!.score > planner.marginThreshold) {
      return this.priorPolicy.decide(view, candidates, ctx);
    }
    const pool =
      planner.candidateLimit > 0 ? sorted.slice(0, planner.candidateLimit) : sorted;
    if (pool.length <= 1) return this.priorPolicy.decide(view, candidates, ctx);

    const seedBase = ctx.rngSeed ?? `planner:${ctx.seat}`;
    const values = new Map<number, number>();
    for (const entry of pool) values.set(entry.candidateIndex, 0);
    const counts = new Map<number, number>();

    for (let playout = 0; playout < planner.playouts; playout += 1) {
      const roundSeed = planner.playouts === 1 ? seedBase : `${seedBase}:p${playout}`;
      for (const entry of pool) {
        // Fresh rng with the same seed for every candidate = common random numbers.
        const reduced = seasons.reduce(state, ctx.seat, entry.action, {
          now: 0,
          rng: createRng(roundSeed),
        });
        if (!reduced.ok) continue;
        let value: number | null;
        if (seasons.finished(reduced.state)) {
          value = finalMargin(reduced.state, ctx.seat);
        } else {
          value = this.rollout(reduced.state, ctx.seat, `${roundSeed}:${entry.candidateIndex}`);
        }
        if (value === null) continue;
        values.set(entry.candidateIndex, (values.get(entry.candidateIndex) ?? 0) + value);
        counts.set(entry.candidateIndex, (counts.get(entry.candidateIndex) ?? 0) + 1);
      }
    }

    let best: BaseCandidate | null = null;
    let bestValue = -Infinity;
    let searched = 0;
    for (const entry of pool) {
      const count = counts.get(entry.candidateIndex) ?? 0;
      if (count === 0) continue;
      searched += 1;
      const value = (values.get(entry.candidateIndex) ?? 0) / count;
      if (value > bestValue + 1e-9 || (Math.abs(value - bestValue) <= 1e-9 && best !== null && entry.score > best.score)) {
        bestValue = value;
        best = entry;
      }
    }
    if (best === null) return this.priorPolicy.decide(view, candidates, ctx);
    return {
      action: best.action,
      candidateIndex: best.candidateIndex,
      score: bestValue,
      reason: `planner pool=${pool.length}/${candidates.length} searched=${searched} plays=${planner.playouts}`,
    };
  }

  private baseScores(
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): BaseCandidate[] {
    const prior = this.params.prior;
    const context = createScoreContextV3(view, ctx.seat, prior);
    const thresholds = prior.base.thresholds;
    return candidates.map((action, candidateIndex) => {
      let score = scoreActionV3(action, view, ctx.seat, prior, context);
      if (action.type === 'summon' && score < thresholds.minSummonScore) score -= 1000;
      if (action.type === 'end-turn') score += thresholds.endTurnBias;
      return { action, candidateIndex, score };
    });
  }

  private rollout(start: SeasonsState, seat: number, seedBase: string): number | null {
    let state = start;
    let step = 0;
    while (!seasons.finished(state)) {
      if (step >= MAX_ROLLOUT_STEPS) return null;
      const actor = actorOf(state);
      if (actor === null) return null;
      const view = seasons.view(state, actor, true);
      const candidates = generateCandidates(view, actor);
      if (candidates.length === 0) return null;
      const decisionSeed = `${seedBase}:d${step}`;
      const ctx: DecisionContext = {
        seat: actor,
        rng: createRng(decisionSeed),
        params: defaultParams(),
        policyId: 'planner-v4-rollout',
        rngSeed: decisionSeed,
      };
      const decision = this.priorPolicy.decide(view, candidates, ctx);
      const reduced = seasons.reduce(state, actor, decision.action, {
        now: 0,
        rng: createRng(`${seedBase}:r${step}`),
      });
      if (!reduced.ok) return null;
      state = reduced.state;
      step += 1;
    }
    return finalMargin(state, seat);
  }
}

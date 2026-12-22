/**
 * One-ply value search over NN policy candidates.
 *
 * For each of the top-K NN-ranked candidates, simulate the action with the
 * real engine, encode the successor from the next actor's point of view, and
 * score it with a standalone value head (final margin). The value is negated
 * when the next actor is the opponent. No tree expansion, no training of the
 * shared NN weights: this is a cheap, inspectable first step beyond imitation.
 */
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { actorOf } from '../engine/actor.js';
import { createRng } from '../rng.js';
import { encodeState } from '../nn/encoder.js';
import type { NnModel } from '../nn/model.js';
import type { NnPolicy } from '../nn/policy.js';
import { ValueHead, parseValueHeadFile, valueTargetForScores } from '../training/value-head.js';
import type {
  DecisionContext,
  PolicyDecision,
  StateAwarePolicy,
} from './types.js';

export interface ValueSearchPolicyOptions {
  /** 只看 NN 分最高的前 K 个候选，默认 4。 */
  readonly topK?: number;
  /** 搜索总分里价值项的权重，默认 1。 */
  readonly valueWeight?: number;
  /** 搜索总分里 NN 原始分数的权重（仅作极小的同分偏置），默认 0。 */
  readonly policyWeight?: number;
}

export class ValueSearchPolicy implements StateAwarePolicy {
  readonly id: string;
  private readonly topK: number;
  private readonly valueWeight: number;
  private readonly policyWeight: number;

  constructor(
    private readonly base: NnPolicy,
    private readonly model: NnModel,
    private readonly valueHead: ValueHead,
    options: ValueSearchPolicyOptions = {},
  ) {
    this.topK = options.topK ?? 4;
    this.valueWeight = options.valueWeight ?? 1;
    this.policyWeight = options.policyWeight ?? 0;
    if (!Number.isInteger(this.topK) || this.topK < 1) {
      throw new Error(`ValueSearchPolicy: topK 必须是正整数，收到 ${this.topK}`);
    }
    if (!Number.isFinite(this.valueWeight) || !Number.isFinite(this.policyWeight)) {
      throw new Error('ValueSearchPolicy: 权重必须是有限数字');
    }
    this.id = `${base.id}+value-search:top${this.topK}`;
  }

  /** 没有完整状态时退回普通 NN 决策（例如旧调用方）。 */
  decide(
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision {
    return this.base.decide(view, candidates, ctx);
  }

  decideWithState(
    state: SeasonsState,
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision {
    if (candidates.length === 0) throw new Error('ValueSearchPolicy 收到空候选');
    const scored = this.base.scoreCandidates(view, candidates, ctx);
    if (candidates.length === 1) {
      return {
        action: candidates[0]!,
        candidateIndex: 0,
        score: scored.scores[0]!,
        reason: 'value-search: single candidate',
      };
    }

    const ranked = candidates
      .map((_, index) => index)
      .sort((a, b) => {
        const sa = scored.scores[a]!;
        const sb = scored.scores[b]!;
        if (sa === sb) return a - b;
        if (!Number.isFinite(sa)) return 1;
        if (!Number.isFinite(sb)) return -1;
        return sb - sa;
      });
    const top = ranked.slice(0, Math.min(this.topK, ranked.length));

    let bestIndex = scored.bestIndex;
    let bestValue = Number.NEGATIVE_INFINITY;
    let bestBaseScore = scored.scores[scored.bestIndex]!;
    let evaluated = 0;
    const searchSeed = `${ctx.rngSeed ?? `${this.id}:${ctx.seat}`}:search`;

    for (const index of top) {
      const action = candidates[index]!;
      const reduced = seasons.reduce(state, ctx.seat, action, {
        now: 0,
        // 同一个决策内所有候选共用种子，避免随机效果因候选顺序不同而偏置。
        rng: createRng(searchSeed),
      });
      if (!reduced.ok) continue;

      let value: number | null = null;
      if (seasons.finished(reduced.state)) {
        const result = reduced.state.result;
        if (result) {
          const scores = new Map(result.players.map((player) => [player.seat, player.score]));
          value = valueTargetForScores(scores, ctx.seat);
        }
      } else {
        const nextActor = actorOf(reduced.state);
        if (nextActor !== null) {
          const nextView = seasons.view(reduced.state, nextActor, true);
          const encoded = encodeState(
            nextView,
            nextActor,
            nextActor === ctx.seat ? ctx.draftInfo : undefined,
          );
          const features = this.model.forward({ state: encoded, actions: [] }).state;
          const predicted = this.valueHead.predict(features);
          value = nextActor === ctx.seat ? predicted : -predicted;
        }
      }
      if (value === null || !Number.isFinite(value)) continue;

      evaluated += 1;
      const combined =
        value * this.valueWeight + scored.scores[index]! * this.policyWeight;
      if (combined > bestValue) {
        bestValue = combined;
        bestIndex = index;
        bestBaseScore = scored.scores[index]!;
      }
    }

    if (evaluated === 0) {
      return {
        action: candidates[bestIndex]!,
        candidateIndex: bestIndex,
        score: bestBaseScore,
        reason: 'value-search: no successor value, NN fallback',
      };
    }
    return {
      action: candidates[bestIndex]!,
      candidateIndex: bestIndex,
      score: bestValue,
      reason: `value-search top${top.length}/${candidates.length} value=${bestValue.toFixed(4)}`,
    };
  }
}

/** Build a value-search policy from a BC model file and a saved value head. */
export function createValueSearchPolicy(
  base: NnPolicy,
  model: NnModel,
  valueHeadFile: unknown,
  options: ValueSearchPolicyOptions = {},
): ValueSearchPolicy {
  return new ValueSearchPolicy(base, model, new ValueHead(parseValueHeadFile(valueHeadFile)), options);
}

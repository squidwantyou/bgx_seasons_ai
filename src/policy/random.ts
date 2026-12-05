/**
 * P1 基线策略：在“已证明合法”的候选里均匀随机。
 *
 * 它不读 view（除签名要求），因此天然没有隐藏信息泄露；也用作
 * 候选生成器的合法率探针：只要随机选择都能跑完 1000 局，候选就是合法的。
 */
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import type { DecisionContext, PolicyDecision, SeasonsPolicy } from './types.js';

export class RandomLegalPolicy implements SeasonsPolicy {
  readonly id = 'random-legal-v1';

  decide(
    _view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision {
    if (candidates.length === 0) throw new Error('RandomLegalPolicy 收到空候选');
    const candidateIndex = ctx.rng.int(candidates.length);
    const action = candidates[candidateIndex];
    if (action === undefined) throw new Error('候选下标越界');
    return { action, candidateIndex, score: 0, reason: 'uniform-random' };
  }
}

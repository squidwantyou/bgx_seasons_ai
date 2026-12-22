import type { SeasonsState } from '@bgx/seasons/server/engine';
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
  /** 决策序号种子；搜索类策略用它复现随机分支（可选）。 */
  readonly rngSeed?: string;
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


/**
 * 可读取完整状态（当前行动者视角）的策略。
 *
 * 只有搜索类策略需要它；普通策略继续实现 `SeasonsPolicy` 即可，A2 会按
 * 类型守卫选择入口，不改变旧策略的行为。
 */
export interface StateAwarePolicy extends SeasonsPolicy {
  decideWithState(
    state: SeasonsState,
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision;
}

export function isStateAwarePolicy(policy: SeasonsPolicy): policy is StateAwarePolicy {
  return typeof (policy as Partial<StateAwarePolicy>).decideWithState === 'function';
}

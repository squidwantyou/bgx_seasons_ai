/**
 * 统一的“从 view 到动作”入口。
 *
 * A1（真实 socket）和 parity 脚本共用这里；A2 仍直接调用 policy.decide，
 * 但 parity 会把 A2 的决策上下文按同样的 rngSeed 重放一遍做对照。
 */
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { AppError } from '../errors.js';
import { createRng } from '../rng.js';
import { generateCandidates, stableStringify } from './candidates.js';
import type { FairDraftInfo } from './draft-info.js';
import type { SeasonsParams } from './params.js';
import type { PolicyDecision, SeasonsPolicy } from './types.js';

export interface DecideActionOptions {
  readonly policy: SeasonsPolicy;
  readonly params: SeasonsParams;
  readonly rngSeed: string;
  /** 已知非法、需要从候选中剔除的动作（A1 错误重试） */
  readonly excluded?: ReadonlySet<string>;
  /** 该座位从自己收到的 view 序列推导出的可见轮抽知识。 */
  readonly draftInfo?: FairDraftInfo;
}

export interface DecidedAction {
  readonly candidates: readonly SeasonsAction[];
  readonly decision: PolicyDecision;
  readonly rngSeed: string;
}

export interface DecisionTrace {
  readonly seed: string;
  readonly seq: number;
  readonly actor: number;
  readonly view: SeasonsGameView;
  readonly candidates: readonly SeasonsAction[];
  readonly decision: PolicyDecision;
  readonly rngSeed: string;
}

export function decideAction(game: SeasonsGameView, seat: number, options: DecideActionOptions): DecidedAction {
  let candidates = generateCandidates(game, seat);
  if (options.excluded && options.excluded.size > 0) {
    candidates = candidates.filter((action) => !options.excluded?.has(stableStringify(action)));
  }
  if (candidates.length === 0) {
    throw new AppError('ERR_NO_CANDIDATES', '当前视图没有合法候选', {
      seat,
      phase: game.phase,
      pending: game.pendingChoice?.kind ?? null,
    });
  }
  const decision = options.policy.decide(game, candidates, {
    seat,
    rng: createRng(options.rngSeed),
    params: options.params,
    policyId: options.policy.id,
    ...(options.draftInfo === undefined ? {} : { draftInfo: options.draftInfo }),
  });
  const expected = candidates[decision.candidateIndex];
  if (!expected || stableStringify(expected) !== stableStringify(decision.action)) {
    throw new AppError('ERR_RULES', '策略返回的动作不在候选中', {
      seat,
      candidateIndex: decision.candidateIndex,
      candidates: candidates.length,
    });
  }
  return { candidates, decision, rngSeed: options.rngSeed };
}

/**
 * A2：进程内跑一局完整四季。
 *
 * 决策只拿 view；每步动作都必须是候选之一，reduce 失败立即抛错（不静默重试）。
 * 随机源与生产 matches.ts 对齐：setup 用 seed，第 n 个 reduce 用 `seed:n`。
 */
import { createHash } from 'node:crypto';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { AppError } from '../errors.js';
import { createRng } from '../rng.js';
import { actorOf } from './actor.js';
import { generateCandidates, stableStringify } from '../policy/candidates.js';
import { defaultParams, type SeasonsParams } from '../policy/params.js';
import { isStateAwarePolicy, type SeasonsPolicy } from '../policy/types.js';
import type { DecisionTrace } from '../policy/decide.js';

export interface A2RunOptions {
  readonly seed: string;
  readonly policy: SeasonsPolicy;
  readonly params?: SeasonsParams;
  readonly maxSteps?: number;
  /** 覆盖候选生成（测试/实验用）；默认 view-only 生成器 */
  readonly candidateGenerator?: (view: SeasonsGameView, seat: number) => SeasonsAction[];
  /** 保留逐步动作，便于复现问题（默认不保留） */
  readonly keepTrace?: boolean;
  /** 对手策略；不传则两侧都用 policy（自对弈） */
  readonly opponent?: SeasonsPolicy;
  /** 对手参数（仅 opponent 生效）；默认 defaultParams() */
  readonly opponentParams?: SeasonsParams;
  /** 主策略执座位（默认 0）；另一座位用 opponent */
  readonly focusSeat?: 0 | 1;
  /** 每步决策回调（parity 采样用）；不改变对局 */
  readonly onDecision?: (trace: DecisionTrace) => void;
  /** 是否计算终局/轨迹哈希；批量训练可关掉省 CPU（默认 true） */
  readonly computeHashes?: boolean;
}

export interface A2GameResult {
  readonly seed: string;
  readonly steps: number;
  readonly winner: number | null;
  readonly draw: boolean;
  /** 按座位号排列的终局比分 */
  readonly scores: readonly number[];
  readonly rankings: ReturnType<NonNullable<typeof seasons.rankings>>;
  readonly finalStateHash: string;
  readonly traceHash: string;
  readonly durationMs: number;
  readonly trace?: readonly { seat: number; action: SeasonsAction }[];
}

function scoresBySeat(result: NonNullable<SeasonsState['result']>): number[] {
  const scores = [0, 0];
  for (const player of result.players) scores[player.seat] = player.score;
  return scores;
}

function stateHash(state: SeasonsState): string {
  return createHash('sha256').update(JSON.stringify(state)).digest('hex');
}

function traceHashOf(trace: readonly { seat: number; action: SeasonsAction }[]): string {
  return createHash('sha256')
    .update(trace.map((entry) => stableStringify(entry)).join('\n'))
    .digest('hex');
}

export function runA2Game(options: A2RunOptions): A2GameResult {
  const startedAt = performance.now();
  const params = options.params ?? defaultParams();
  const opponentParams = options.opponentParams ?? defaultParams();
  const focusSeat = options.focusSeat ?? 0;
  const maxSteps = options.maxSteps ?? 20_000;
  const candidatesOf = options.candidateGenerator ?? generateCandidates;
  const computeHashes = options.computeHashes !== false;
  const trace: { seat: number; action: SeasonsAction }[] = [];

  let state = seasons.setup(2, { pool: 'standard' }, createRng(options.seed));
  let seq = 0;

  while (!seasons.finished(state)) {
    if (seq >= maxSteps) {
      throw new AppError('ERR_STEP_LIMIT', `单局步数超过 guard（${maxSteps}）`, {
        seed: options.seed,
        steps: seq,
        phase: state.phase,
      });
    }
    const actor = actorOf(state);
    if (actor === null) {
      throw new AppError('ERR_RULES', '对局未结束但 actorOf 返回 null', {
        seed: options.seed,
        steps: seq,
        phase: state.phase,
      });
    }

    const view = seasons.view(state, actor, true);
    if (view.players[actor]?.isYou !== true) {
      throw new AppError('ERR_RULES', 'view 未把 actor 标记为本人', { seed: options.seed, actor });
    }
    if (view.pendingChoice && view.pendingChoice.choosingSeat !== actor) {
      throw new AppError('ERR_RULES', 'pendingChoice 的 choosingSeat 与 actor 不一致', {
        seed: options.seed,
        actor,
        choosingSeat: view.pendingChoice.choosingSeat,
      });
    }

    const candidates = candidatesOf(view, actor);
    if (candidates.length === 0) {
      throw new AppError('ERR_NO_CANDIDATES', '当前视图没有合法候选', {
        seed: options.seed,
        steps: seq,
        actor,
        phase: state.phase,
        pending: view.pendingChoice?.kind ?? null,
      });
    }

    const isFocus = options.opponent === undefined || actor === focusSeat;
    const decisionPolicy = isFocus ? options.policy : options.opponent;
    if (!decisionPolicy) throw new AppError('ERR_RULES', '缺少对手策略', { seed: options.seed });
    const decisionRngSeed = `${options.seed}:policy:${seq}`;
    const decisionContext = {
      seat: actor,
      rng: createRng(decisionRngSeed),
      params: isFocus ? params : opponentParams,
      policyId: decisionPolicy.id,
      rngSeed: decisionRngSeed,
    };
    const decision = isStateAwarePolicy(decisionPolicy)
      ? decisionPolicy.decideWithState(state, view, candidates, decisionContext)
      : decisionPolicy.decide(view, candidates, decisionContext);
    if (decision.candidateIndex < 0 || decision.candidateIndex >= candidates.length) {
      throw new AppError('ERR_RULES', '策略返回的 candidateIndex 越界', {
        seed: options.seed,
        index: decision.candidateIndex,
        candidates: candidates.length,
      });
    }
    const expected = candidates[decision.candidateIndex];
    if (expected === undefined || stableStringify(expected) !== stableStringify(decision.action)) {
      throw new AppError('ERR_RULES', '策略返回的动作不在候选中', {
        seed: options.seed,
        steps: seq,
        action: decision.action,
      });
    }
    options.onDecision?.({
      seed: options.seed,
      seq,
      actor,
      view,
      candidates,
      decision,
      rngSeed: decisionRngSeed,
    });

    const reduced = seasons.reduce(state, actor, decision.action, {
      now: 0,
      rng: createRng(`${options.seed}:${seq + 1}`),
    });
    if (!reduced.ok) {
      throw new AppError('ERR_RULES', `非法动作：${reduced.code} ${reduced.message}`, {
        seed: options.seed,
        steps: seq,
        actor,
        action: decision.action,
        phase: state.phase,
        pending: view.pendingChoice ?? null,
        hand: view.players[actor]?.hand ?? null,
      });
    }
    if (computeHashes || options.keepTrace === true) trace.push({ seat: actor, action: decision.action });
    state = reduced.state;
    seq += 1;
  }

  const result = state.result;
  if (!result) {
    throw new AppError('ERR_RULES', '对局结束但 state.result 为空', { seed: options.seed, steps: seq });
  }
  const rankingsOf = seasons.rankings;
  if (!rankingsOf) {
    throw new AppError('ERR_ENGINE_MISSING', '引擎未提供 rankings', { seed: options.seed });
  }

  return {
    seed: options.seed,
    steps: seq,
    winner: result.winner,
    draw: result.draw,
    scores: scoresBySeat(result),
    rankings: rankingsOf(state),
    finalStateHash: computeHashes ? stateHash(state) : '',
    traceHash: computeHashes ? traceHashOf(trace) : '',
    durationMs: performance.now() - startedAt,
    ...(options.keepTrace ? { trace } : {}),
  };
}

/**
 * 棋力评估（`docs/NN_TRAINING.md` §2.2，M2/M3 用）：进程内 A2 对局。
 *
 * - 候选策略与对手奇偶换座（第 i 局候选坐 i % 2）；
 * - 胜率 = (胜 + 0.5 平) / 总局数，并给 Wilson 95% 置信区间；
 * - 记录候选策略单次决策耗时（mean/p50/p95/p99/max）；
 * - 可选 `draftInfo`：给候选策略接 `DraftKnowledgeBook`，只喂它自己座位的视图，
 *   与 A1 线上客户端收到的可见知识一致（对手策略的 ctx 不变）。
 */
import type { SeasonsState } from '@bgx/seasons/server/engine';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { runA2Game } from '../engine/a2.js';
import { DraftKnowledgeBook } from '../policy/draft-info.js';
import {
  isStateAwarePolicy,
  type DecisionContext,
  type PolicyDecision,
  type SeasonsPolicy,
  type StateAwarePolicy,
} from '../policy/types.js';

export interface StrengthEvalOptions {
  readonly games: number;
  readonly seed: string;
  readonly maxSteps?: number;
  /** 默认 `generateCandidates`（v1）；传 `generateActionsV2` 可评估 v2 候选。 */
  readonly candidateGenerator?: (view: SeasonsGameView, seat: number) => SeasonsAction[];
  /** 默认 false；true 时给候选策略的决策注入可见的 fairDraftInfo。 */
  readonly draftInfo?: boolean;
  /** 每局结束回调（进度条/测试用），failure 时 detail 为错误信息。 */
  readonly onGame?: (
    index: number,
    outcome: 'win' | 'loss' | 'draw' | 'failure',
    detail: string,
  ) => void;
}

export interface WilsonInterval {
  readonly low: number;
  readonly high: number;
}

/** Wilson score interval for a proportion `p` over `n` trials (proportions 0..1). */
export function wilsonInterval(p: number, n: number, z = 1.959963984540054): WilsonInterval {
  if (!Number.isFinite(p) || n <= 0) return { low: 0, high: 1 };
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / denom;
  return {
    low: Math.max(0, Math.min(1, center - half)),
    high: Math.max(0, Math.min(1, center + half)),
  };
}

export interface LatencySummary {
  readonly mean: number;
  readonly p50: number;
  readonly p95: number;
  readonly p99: number;
  readonly max: number;
}

export interface StrengthSummary {
  readonly games: number;
  readonly seed: string;
  readonly candidate: string;
  readonly opponent: string;
  readonly wins: number;
  readonly losses: number;
  readonly draws: number;
  readonly failures: number;
  /** Percent: (wins + 0.5 * draws) / games * 100. */
  readonly winRate: number;
  /** Wilson 95% CI of the win rate, in percent. */
  readonly wilson95: WilsonInterval;
  readonly decisions: number;
  readonly decisionMs: LatencySummary;
  readonly durationMs: number;
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const index = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[index] ?? 0;
}

function latencySummary(durations: readonly number[]): LatencySummary {
  const sorted = [...durations].sort((a, b) => a - b);
  const mean = sorted.reduce((total, value) => total + value, 0) / Math.max(1, sorted.length);
  const round = (value: number): number => Number(value.toFixed(3));
  return {
    mean: round(mean),
    p50: round(percentile(sorted, 50)),
    p95: round(percentile(sorted, 95)),
    p99: round(percentile(sorted, 99)),
    max: round(sorted[sorted.length - 1] ?? 0),
  };
}

/** Gives the inner policy only the draft knowledge visible from its own seat. */
class DraftAwarePolicy implements StateAwarePolicy {
  readonly id: string;
  private readonly book = new DraftKnowledgeBook();

  constructor(private readonly inner: SeasonsPolicy) {
    this.id = inner.id;
  }

  decide(
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision {
    const draftInfo = this.book.observe(ctx.seat, view);
    return this.inner.decide(view, candidates, { ...ctx, draftInfo });
  }

  decideWithState(
    state: SeasonsState,
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision {
    const draftInfo = this.book.observe(ctx.seat, view);
    const nextCtx = { ...ctx, draftInfo };
    return isStateAwarePolicy(this.inner)
      ? this.inner.decideWithState(state, view, candidates, nextCtx)
      : this.inner.decide(view, candidates, nextCtx);
  }
}

export function evaluateStrength(
  candidate: SeasonsPolicy,
  opponent: SeasonsPolicy,
  options: StrengthEvalOptions,
): StrengthSummary {
  if (!Number.isInteger(options.games) || options.games < 1) {
    throw new Error('games 必须是正整数');
  }
  const candidatePolicy: SeasonsPolicy = options.draftInfo === true
    ? new DraftAwarePolicy(candidate)
    : candidate;

  const durations: number[] = [];
  const timedCandidate: StateAwarePolicy = {
    id: candidatePolicy.id,
    decide(view, candidates, ctx) {
      const startedAt = performance.now();
      try {
        return candidatePolicy.decide(view, candidates, ctx);
      } finally {
        durations.push(performance.now() - startedAt);
      }
    },
    decideWithState(state, view, candidates, ctx) {
      const startedAt = performance.now();
      try {
        return isStateAwarePolicy(candidatePolicy)
          ? candidatePolicy.decideWithState(state, view, candidates, ctx)
          : candidatePolicy.decide(view, candidates, ctx);
      } finally {
        durations.push(performance.now() - startedAt);
      }
    },
  };

  let wins = 0;
  let losses = 0;
  let draws = 0;
  let failures = 0;
  const startedAt = performance.now();

  for (let i = 0; i < options.games; i += 1) {
    const candidateSeat = i % 2;
    const duel: StateAwarePolicy = {
      id: `${candidatePolicy.id}-vs-${opponent.id}`,
      decide(view, candidates, ctx) {
        return (ctx.seat === candidateSeat ? timedCandidate : opponent).decide(
          view,
          candidates,
          ctx,
        );
      },
      decideWithState(state, view, candidates, ctx) {
        if (ctx.seat === candidateSeat) {
          return timedCandidate.decideWithState(state, view, candidates, ctx);
        }
        return isStateAwarePolicy(opponent)
          ? opponent.decideWithState(state, view, candidates, ctx)
          : opponent.decide(view, candidates, ctx);
      },
    };
    try {
      const result = runA2Game({
        seed: `${options.seed}:${i}`,
        policy: duel,
        maxSteps: options.maxSteps ?? 2000,
        computeHashes: false,
        ...(options.candidateGenerator === undefined
          ? {}
          : { candidateGenerator: options.candidateGenerator }),
      });
      if (result.winner === null) {
        draws += 1;
        options.onGame?.(i, 'draw', `scores=${result.scores.join(':')} steps=${result.steps}`);
      } else if (result.winner === candidateSeat) {
        wins += 1;
        options.onGame?.(i, 'win', `scores=${result.scores.join(':')} steps=${result.steps}`);
      } else {
        losses += 1;
        options.onGame?.(i, 'loss', `scores=${result.scores.join(':')} steps=${result.steps}`);
      }
    } catch (error) {
      failures += 1;
      const message = error instanceof Error ? error.message : String(error);
      options.onGame?.(i, 'failure', message);
    }
  }

  const round = (value: number, digits = 2): number => Number(value.toFixed(digits));
  const rate = (wins + draws * 0.5) / options.games;
  const interval = wilsonInterval(rate, options.games);
  return {
    games: options.games,
    seed: options.seed,
    candidate: candidatePolicy.id,
    opponent: opponent.id,
    wins,
    losses,
    draws,
    failures,
    winRate: round(rate * 100),
    wilson95: { low: round(interval.low * 100), high: round(interval.high * 100) },
    decisions: durations.length,
    decisionMs: latencySummary(durations),
    durationMs: Math.round(performance.now() - startedAt),
  };
}

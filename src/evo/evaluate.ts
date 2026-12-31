/**
 * genome 评估：固定 seed 集合、座位交替、对手轮换。
 *
 * 训练与验证使用不同 seedBase（SPEC：训练 1..100000，验证 200000..299999），
 * 调用方负责保证两个集合不重叠。
 */
import { AppError } from '../errors.js';
import { runA2Game } from '../engine/a2.js';
import { GreedyPolicy } from '../policy/greedy.js';
import { HeuristicPolicy } from '../policy/heuristic.js';
import { HeuristicPolicyV3 } from '../policy/heuristic-v3.js';
import { HeuristicPolicyV5 } from '../policy/heuristic-v5.js';
import { PlannerPolicyV4 } from '../policy/planner-v4.js';
import { defaultParams, type SeasonsParams } from '../policy/params.js';
import { RandomLegalPolicy } from '../policy/random.js';
import type { SeasonsPolicy } from '../policy/types.js';
import type { Genome } from './genome.js';
import type { GenomeV3 } from '../policy/schema3.js';
import type { GenomeV4 } from '../policy/schema4.js';
import type { GenomeV5 } from '../policy/schema5.js';

export type OpponentName = string;

export interface OpponentSpec {
  readonly name: OpponentName;
  readonly policy: SeasonsPolicy;
  /** 传给对手策略决策上下文的 v1 参数；v3 等自带参数的策略可省略 */
  readonly params?: SeasonsParams;
}

export interface OpponentScore {
  readonly games: number;
  readonly wins: number;
  readonly losses: number;
  readonly draws: number;
  readonly failures: number;
  readonly winRate: number;
}

export interface GenomeScore {
  readonly games: number;
  readonly wins: number;
  readonly losses: number;
  readonly draws: number;
  readonly failures: number;
  readonly winRate: number;
  readonly avgMargin: number;
  readonly byOpponent: Readonly<Record<OpponentName, OpponentScore>>;
  /** 适应度：胜率为主，分差只做微小 tie-break */
  readonly fitness: number;
}

export function defaultOpponents(): readonly OpponentSpec[] {
  return [
    { name: 'random', policy: new RandomLegalPolicy() },
    { name: 'greedy', policy: new GreedyPolicy() },
  ];
}

function emptyScore(): { games: number; wins: number; losses: number; draws: number; failures: number } {
  return { games: 0, wins: 0, losses: 0, draws: 0, failures: 0 };
}

function withRate(score: { games: number; wins: number; losses: number; draws: number; failures: number }): OpponentScore {
  return { ...score, winRate: score.games === 0 ? 0 : score.wins / score.games };
}

export interface EvaluateOptions {
  /** 总对局数（会向上取整到 2 × 对手数 的倍数） */
  readonly games: number;
  readonly seedBase: number;
  readonly opponents?: readonly OpponentSpec[];
  readonly maxSteps?: number;
  /** 批量评估可关掉哈希；默认 true */
  readonly computeHashes?: boolean;
}

function evaluatePolicy(
  policy: SeasonsPolicy,
  params: SeasonsParams,
  options: EvaluateOptions,
): GenomeScore {
  const opponents = options.opponents ?? defaultOpponents();
  const pairs = Math.ceil(options.games / (2 * opponents.length));
  const totals = emptyScore();
  const byOpponent: Record<string, { games: number; wins: number; losses: number; draws: number; failures: number }> = {};
  for (const opponent of opponents) byOpponent[opponent.name] = emptyScore();
  let marginSum = 0;
  let failures = 0;

  for (let pair = 0; pair < pairs; pair += 1) {
    for (const opponent of opponents) {
      for (const focusSeat of [0, 1] as const) {
        const seed = String(options.seedBase + pair);
        const bucket = byOpponent[opponent.name];
        if (!bucket) throw new AppError('ERR_CONFIG', `未知对手：${opponent.name}`);
        bucket.games += 1;
        totals.games += 1;
        let result;
        try {
          result = runA2Game({
            seed,
            policy,
            params,
            opponent: opponent.policy,
            opponentParams: opponent.params ?? defaultParams(),
            focusSeat,
            maxSteps: options.maxSteps ?? 5000,
            computeHashes: options.computeHashes ?? true,
          });
        } catch (error) {
          if (error instanceof AppError && error.code === 'ERR_STEP_LIMIT') {
            failures += 1;
            bucket.failures += 1;
            bucket.losses += 1;
            totals.failures += 1;
            totals.losses += 1;
            marginSum -= 200;
            continue;
          }
          throw error;
        }
        if (result.draw) {
          bucket.draws += 1;
          totals.draws += 1;
        } else if (result.winner === focusSeat) {
          bucket.wins += 1;
          totals.wins += 1;
        } else {
          bucket.losses += 1;
          totals.losses += 1;
        }
        const myScore = result.scores[focusSeat] ?? 0;
        const theirScore = result.scores[1 - focusSeat] ?? 0;
        marginSum += myScore - theirScore;
      }
    }
  }

  const winRate = totals.games === 0 ? 0 : totals.wins / totals.games;
  const avgMargin = totals.games === 0 ? 0 : marginSum / totals.games;
  return {
    ...totals,
    failures,
    winRate,
    avgMargin,
    byOpponent: Object.fromEntries(
      Object.entries(byOpponent).map(([name, score]) => [name, withRate(score)]),
    ),
    fitness: winRate + avgMargin * 0.005,
  };
}

export function evaluateGenome(genome: Genome, options: EvaluateOptions): GenomeScore {
  return evaluatePolicy(new HeuristicPolicy(), genome.params, options);
}

export function evaluateGenomeV3(genome: GenomeV3, options: EvaluateOptions): GenomeScore {
  return evaluatePolicy(new HeuristicPolicyV3(genome.params), defaultParams(), options);
}

export function evaluateGenomeV4(genome: GenomeV4, options: EvaluateOptions): GenomeScore {
  return evaluatePolicy(new PlannerPolicyV4(genome.params), defaultParams(), options);
}

export function evaluateGenomeV5(genome: GenomeV5, options: EvaluateOptions): GenomeScore {
  return evaluatePolicy(new HeuristicPolicyV5(genome.params), defaultParams(), options);
}

export function paramsOf(genome: Genome): SeasonsParams {
  return genome.params;
}

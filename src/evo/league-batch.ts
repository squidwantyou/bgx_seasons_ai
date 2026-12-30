/**
 * Genome v3 联赛评估批次：把一批待评估 genome 对一组 v3 对手逐个跑完。
 *
 * 父进程（单进程模式）和 worker CLI 共用同一份逻辑，避免两套评估口径。
 */
import { HeuristicPolicyV3 } from '../policy/heuristic-v3.js';
import { makeGenomeV3, type GenomeV3, type GenomeV3Params } from '../policy/schema3.js';
import { evaluateGenomeV3, type GenomeScore, type OpponentSpec } from './evaluate.js';

export interface LeagueOpponentInput {
  readonly name: string;
  readonly params: GenomeV3Params;
}

export interface LeagueBatchJob {
  readonly genomes: readonly GenomeV3[];
  readonly opponents: readonly LeagueOpponentInput[];
  readonly games: number;
  readonly seedBase: number;
  readonly maxSteps: number;
}

export function evaluateLeagueBatch(job: LeagueBatchJob): Record<string, GenomeScore> {
  const opponents: OpponentSpec[] = job.opponents.map((opponent) => ({
    name: opponent.name,
    policy: new HeuristicPolicyV3(opponent.params),
  }));
  const scores: Record<string, GenomeScore> = {};
  for (const genome of job.genomes) {
    const normalized = makeGenomeV3(genome.params);
    scores[normalized.id] = evaluateGenomeV3(normalized, {
      games: job.games,
      seedBase: job.seedBase,
      opponents,
      maxSteps: job.maxSteps,
      computeHashes: false,
    });
  }
  return scores;
}

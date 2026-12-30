/**
 * P5：进化自对弈。
 *
 * - 固定训练/验证 seed 集合；验证集只用于报告，不参与选择（无泄漏）。
 * - 精英保留 + 锦标赛选择 + 交叉 + 变异；champion 按训练适应度选。
 * - 每代写 checkpoint（可 resume）与 metrics JSONL。
 */
import { readFileSync, renameSync, writeFileSync, mkdirSync, appendFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { AppError } from '../errors.js';
import { defaultParams, parseParams, type SeasonsParams } from '../policy/params.js';
import type { PolicyThresholds, PolicyWeights } from '../policy/params.js';
import { createRng, type Rng } from '../rng.js';
import {
  canonicalParams,
  crossoverParams,
  makeGenome,
  mutateParams,
  randomGenome,
  type Genome,
} from './genome.js';
import { evaluateGenome, type GenomeScore, type OpponentName } from './evaluate.js';

export interface EngineInfo {
  readonly package: string;
  readonly version: string;
  readonly commit: string | null;
  readonly engineSha256: string;
}

export interface EvolutionOptions {
  readonly seed: string;
  readonly generations: number;
  readonly populationSize: number;
  /** 每个 genome 每代训练对局数（会取整到 2×对手数 的倍数） */
  readonly gamesPerGenome: number;
  /** 每代 champion 的验证对局数 */
  readonly validationGames: number;
  readonly trainSeedBase: number;
  readonly validationSeedBase: number;
  readonly checkpointPath: string;
  readonly metricsPath: string;
  readonly summaryPath: string;
  readonly championPath: string;
  readonly hallOfFamePath: string;
  readonly resume: boolean;
  readonly eliteCount: number;
  readonly tournamentSize: number;
  readonly mutationSigma: number;
  readonly engine: EngineInfo;
  readonly onProgress?: (message: string) => void;
}

export interface PopulationEntry {
  readonly id: string;
  readonly params: SeasonsParams;
  readonly score: GenomeScore;
}

export interface GenerationSummary {
  readonly generation: number;
  readonly bestFitness: number;
  readonly meanFitness: number;
  readonly championId: string;
  readonly validation: {
    readonly winRate: number;
    readonly byOpponent: Readonly<Record<OpponentName, number>>;
  };
}

interface Checkpoint {
  readonly version: 1;
  readonly seed: string;
  readonly generation: number;
  readonly population: readonly { id: string; params: SeasonsParams; fitness: number; winRate: number }[];
  readonly history: readonly GenerationSummary[];
  readonly hallOfFame: readonly { id: string; params: SeasonsParams; fitness: number }[];
  readonly createdAt: string;
}

function writeJsonAtomic(path: string, value: unknown): void {
  mkdirSync(dirname(path), { recursive: true });
  const temp = `${path}.tmp`;
  writeFileSync(temp, `${JSON.stringify(value, null, 2)}\n`, 'utf8');
  renameSync(temp, path);
}

function assertNoLeakage(options: EvolutionOptions): void {
  const pairs = Math.ceil(options.gamesPerGenome / 4);
  const maxTrain = options.trainSeedBase + pairs - 1;
  const minValidation = options.validationSeedBase;
  if (maxTrain >= minValidation) {
    throw new AppError('ERR_CONFIG', '训练 seed 与验证 seed 重叠', { maxTrain, minValidation });
  }
}

function checkpointToPopulation(checkpoint: Checkpoint): PopulationEntry[] {
  validateCheckpoint(checkpoint);
  return checkpoint.population.map((entry) => ({
    id: entry.id,
    params: parseParams(entry.params),
    score: {
      games: 0,
      wins: 0,
      losses: 0,
      draws: 0,
      failures: 0,
      winRate: entry.winRate,
      avgMargin: 0,
      byOpponent: {
        random: { games: 0, wins: 0, losses: 0, draws: 0, failures: 0, winRate: 0 },
        greedy: { games: 0, wins: 0, losses: 0, draws: 0, failures: 0, winRate: 0 },
      },
      fitness: entry.fitness,
    },
  }));
}

function validateCheckpoint(value: unknown): Checkpoint {
  const checkpoint = value as Partial<Checkpoint>;
  if (checkpoint.version !== 1 || typeof checkpoint.seed !== 'string') {
    throw new AppError('ERR_CONFIG', 'checkpoint 版本或 seed 不合法');
  }
  if (!Array.isArray(checkpoint.population) || !Array.isArray(checkpoint.history)) {
    throw new AppError('ERR_CONFIG', 'checkpoint 缺少 population/history');
  }
  return checkpoint as Checkpoint;
}

function makeChampionFile(
  genome: Genome,
  engine: EngineInfo,
  metrics: { trainWinRate: number; validationWinRate: number },
): unknown {
  return {
    schema: 1,
    game: 'seasons',
    players: 2,
    policy: 'heuristic-v1',
    engine,
    params: {
      weights: genome.params.weights,
      thresholds: genome.params.thresholds,
    },
    createdAt: new Date().toISOString(),
    metrics,
  };
}

function mutateUntilNew(
  params: SeasonsParams,
  rng: Rng,
  sigma: number,
  seen: ReadonlySet<string>,
  attempts = 20,
): SeasonsParams {
  let current = params;
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    current = mutateParams(current, rng, sigma);
    const key = canonicalParams(current);
    if (!seen.has(key)) return current;
  }
  return current;
}

export interface EvolutionResult {
  readonly champion: Genome;
  readonly championScore: GenomeScore;
  readonly validation: GenerationSummary['validation'];
  readonly history: readonly GenerationSummary[];
}

export function runEvolution(options: EvolutionOptions): EvolutionResult {
  assertNoLeakage(options);
  const startedAt = new Date().toISOString();
  mkdirSync(dirname(options.metricsPath), { recursive: true });
  const rng = createRng(`evolution:${options.seed}`);
  const log = options.onProgress ?? (() => {});
  let generation = 0;
  let population: PopulationEntry[] = [];
  let history: GenerationSummary[] = [];
  let hallOfFame: { id: string; params: SeasonsParams; fitness: number }[] = [];

  if (options.resume) {
    let raw: string;
    try {
      raw = readFileSync(options.checkpointPath, 'utf8');
    } catch {
      throw new AppError('ERR_IO', `找不到 checkpoint：${options.checkpointPath}`);
    }
    const checkpoint = validateCheckpoint(JSON.parse(raw) as unknown);
    if (checkpoint.seed !== options.seed) {
      throw new AppError('ERR_CONFIG', 'checkpoint 的 seed 与本次不一致', {
        checkpoint: checkpoint.seed,
        current: options.seed,
      });
    }
    generation = checkpoint.generation;
    population = checkpointToPopulation(checkpoint);
    history = [...checkpoint.history];
    hallOfFame = [...checkpoint.hallOfFame];
    log(`resume generation ${generation}，population ${population.length}`);
  } else {
    const base = makeGenome(defaultParams());
    population.push({ id: base.id, params: base.params, score: scorePlaceholder() });
    while (population.length < options.populationSize) {
      const genome = randomGenome(rng);
      if (!population.some((entry) => entry.id === genome.id)) {
        population.push({ id: genome.id, params: genome.params, score: scorePlaceholder() });
      }
    }
  }

  const evaluate = (genome: { id: string; params: SeasonsParams }): GenomeScore =>
    evaluateGenome(genome, {
      games: options.gamesPerGenome,
      seedBase: options.trainSeedBase,
    });

  for (let generationIndex = generation; generationIndex < options.generations; generationIndex += 1) {
    const entries: PopulationEntry[] = population.map((entry) => ({
      ...entry,
      score: evaluate(entry),
    }));
    entries.sort((a, b) => b.score.fitness - a.score.fitness || a.id.localeCompare(b.id));
    const champion = entries[0];
    if (!champion) throw new AppError('ERR_RULES', '种群为空');
    const validation = validationOf(champion, options);
    const summary: GenerationSummary = {
      generation: generationIndex + 1,
      bestFitness: champion.score.fitness,
      meanFitness: entries.reduce((total, entry) => total + entry.score.fitness, 0) / entries.length,
      championId: champion.id,
      validation,
    };
    history.push(summary);
    log(
      `gen ${summary.generation} best=${summary.bestFitness.toFixed(4)} mean=${summary.meanFitness.toFixed(4)} ` +
        `val=${(validation.winRate * 100).toFixed(1)}%`,
    );

    for (const entry of entries) {
      appendFileSync(
        options.metricsPath,
        `${JSON.stringify({
          type: 'genome',
          generation: summary.generation,
          id: entry.id,
          fitness: entry.score.fitness,
          winRate: entry.score.winRate,
          byOpponent: {
            random: entry.score.byOpponent.random?.winRate ?? 0,
            greedy: entry.score.byOpponent.greedy?.winRate ?? 0,
          },
        })}\n`,
        'utf8',
      );
    }
    appendFileSync(options.metricsPath, `${JSON.stringify({ type: 'generation', ...summary })}\n`, 'utf8');

    const bestEver = hallOfFame[0];
    if (!bestEver || champion.score.fitness > bestEver.fitness) {
      hallOfFame = [{ id: champion.id, params: champion.params, fitness: champion.score.fitness }, ...hallOfFame].slice(0, 20);
    }

    generation = summary.generation;
    writeJsonAtomic(options.checkpointPath, {
      version: 1,
      seed: options.seed,
      generation,
      population: entries.map((entry) => ({
        id: entry.id,
        params: entry.params,
        fitness: entry.score.fitness,
        winRate: entry.score.winRate,
      })),
      history,
      hallOfFame,
      createdAt: startedAt,
    } satisfies Checkpoint);

    if (generationIndex + 1 < options.generations) {
      population = nextGeneration(entries, options, rng);
    } else {
      population = entries;
    }
  }

  const finalChampion = population[0];
  if (!finalChampion) throw new AppError('ERR_RULES', '进化结束但没有 champion');
  const finalValidation = history.at(-1)?.validation ?? validationOf(finalChampion, options);
  const championFile = makeChampionFile(finalChampion, options.engine, {
    trainWinRate: finalChampion.score.winRate,
    validationWinRate: finalValidation.winRate,
  });
  writeJsonAtomic(options.championPath, championFile);
  writeJsonAtomic(options.hallOfFamePath, hallOfFame);
  writeJsonAtomic(options.summaryPath, {
    seed: options.seed,
    generations: options.generations,
    championId: finalChampion.id,
    championFitness: finalChampion.score.fitness,
    championWinRate: finalChampion.score.winRate,
    validation: finalValidation,
    history,
    createdAt: startedAt,
  });
  log(`done champion=${finalChampion.id} fitness=${finalChampion.score.fitness.toFixed(4)}`);
  return {
    champion: { id: finalChampion.id, params: finalChampion.params },
    championScore: finalChampion.score,
    validation: finalValidation,
    history,
  };
}

function scorePlaceholder(): GenomeScore {
  return {
    games: 0,
    wins: 0,
    losses: 0,
    draws: 0,
    failures: 0,
    winRate: 0,
    avgMargin: 0,
    byOpponent: {
      random: { games: 0, wins: 0, losses: 0, draws: 0, failures: 0, winRate: 0 },
      greedy: { games: 0, wins: 0, losses: 0, draws: 0, failures: 0, winRate: 0 },
    },
    fitness: Number.NEGATIVE_INFINITY,
  };
}

function validationOf(entry: PopulationEntry, options: EvolutionOptions): GenerationSummary['validation'] {
  const score = evaluateGenome(entry, {
    games: options.validationGames,
    seedBase: options.validationSeedBase,
  });
  return {
    winRate: score.winRate,
    byOpponent: {
      random: score.byOpponent.random?.winRate ?? 0,
      greedy: score.byOpponent.greedy?.winRate ?? 0,
    },
  };
}

function tournament(entries: readonly PopulationEntry[], rng: Rng, size: number): PopulationEntry {
  let best = entries[rng.int(entries.length)] as PopulationEntry;
  for (let index = 1; index < size; index += 1) {
    const candidate = entries[rng.int(entries.length)] as PopulationEntry;
    if (candidate.score.fitness > best.score.fitness) best = candidate;
  }
  return best;
}

function nextGeneration(
  entries: readonly PopulationEntry[],
  options: EvolutionOptions,
  rng: Rng,
): PopulationEntry[] {
  const sorted = [...entries].sort((a, b) => b.score.fitness - a.score.fitness);
  const elites = sorted.slice(0, Math.max(1, options.eliteCount));
  const next: PopulationEntry[] = elites.map((entry) => ({ ...entry }));
  const seen = new Set(next.map((entry) => canonicalParams(entry.params)));
  while (next.length < options.populationSize) {
    const parentA = tournament(sorted, rng, options.tournamentSize);
    const parentB = tournament(sorted, rng, options.tournamentSize);
    const crossed = crossoverParams(parentA.params, parentB.params, rng);
    const mutated = mutateUntilNew(crossed, rng, options.mutationSigma, seen);
    seen.add(canonicalParams(mutated));
    next.push({ id: makeGenome(mutated).id, params: mutated, score: scorePlaceholder() });
  }
  return next;
}

export function loadEngineInfo(lockPath = 'engine.lock.json'): EngineInfo {
  const lock = JSON.parse(readFileSync(resolve(lockPath), 'utf8')) as {
    packageVersion?: unknown;
    commit?: unknown;
    engineSha256?: unknown;
  };
  if (typeof lock.packageVersion !== 'string' || typeof lock.engineSha256 !== 'string') {
    throw new AppError('ERR_CONFIG', 'engine.lock.json 缺少版本或指纹');
  }
  return {
    package: '@bgx/seasons',
    version: lock.packageVersion,
    commit: typeof lock.commit === 'string' ? lock.commit : null,
    engineSha256: lock.engineSha256,
  };
}

export type { PolicyThresholds, PolicyWeights };

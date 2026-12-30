/**
 * Genome v3 联赛（head-to-head）进化。
 *
 * 与 evolve-v3.ts 的区别：适应度对手不是 random/greedy，而是一组 v3 genome
 * （典型用法：上一代 champion）。其余沿用同一套精英保留 / 锦标赛 / 均匀交叉 /
 * 分组变异 / 正则化 / 独立 seed 验证，便于沿用 GENOME_V3_DESIGN 的协议。
 *
 * 评估支持多进程：把每代种群切成若干块，用同一份 worker bundle 并行评估。
 * worker 只负责“拿一批 genome 对联赛跑完并写分”，选择/交叉/变异全部在父进程，
 * 因此随机性与并行度无关。
 */
import { spawn } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { AppError } from '../errors.js';
import { createRng } from '../rng.js';
import { HeuristicPolicyV3 } from '../policy/heuristic-v3.js';
import { GENE_GROUP_SPECS, makeGenomeV3, type GeneGroup, type GenomeV3, type GenomeV3Params } from '../policy/schema3.js';
import { evaluateGenomeV3, type GenomeScore, type OpponentScore } from './evaluate.js';
import { loadEngineInfo } from './evolve.js';
import {
  DEFAULT_REGULARIZATION,
  fitnessOf,
  initialPopulation,
  loadStartGenome,
  nextPopulation,
  regularizationPenalty,
  type V3Regularization,
  type V3ScoredGenome,
} from './evolve-v3.js';
import type { LeagueBatchJob, LeagueOpponentInput } from './league-batch.js';
import { seriesChecksOf, type SeriesCheck } from './series.js';

export { wilsonLowerBound, type SeriesCheck } from './series.js';

/**
 * 联赛选择适应度口径。
 * - average：沿用「整体胜率 + 0.005×平均分差」。
 * - series-min：取各对手胜率的最小值 + 分差项，直接对齐系列验收的逐对手门槛，
 *   避免进化为了拉高强项而牺牲最弱的一条腿。
 */
export type LeagueFitnessMode = 'average' | 'series-min';

export function leagueFitnessOf(
  score: GenomeScore,
  params: GenomeV3Params,
  reg: V3Regularization,
  mode: LeagueFitnessMode = 'average',
): number {
  if (mode === 'average') return fitnessOf(score, params, reg);
  const rates = Object.values(score.byOpponent).map((entry) => entry.winRate);
  const worst = rates.length > 0 ? Math.min(...rates) : score.winRate;
  return worst + score.avgMargin * 0.005 - regularizationPenalty(params, reg);
}

/** 跨代累计评估：同一 genome 在不同 seed 集合上的成绩累加，压低单代选择噪声。 */
interface EvalTotals {
  readonly games: number;
  readonly wins: number;
  readonly losses: number;
  readonly draws: number;
  readonly failures: number;
  readonly marginSum: number;
  readonly byOpponent: Readonly<Record<string, Omit<OpponentScore, 'winRate'>>>;
}

function evalTotalsOf(score: GenomeScore): EvalTotals {
  const byOpponent: Record<string, Omit<OpponentScore, 'winRate'>> = {};
  for (const [name, entry] of Object.entries(score.byOpponent)) {
    byOpponent[name] = {
      games: entry.games,
      wins: entry.wins,
      losses: entry.losses,
      draws: entry.draws,
      failures: entry.failures,
    };
  }
  return {
    games: score.games,
    wins: score.wins,
    losses: score.losses,
    draws: score.draws,
    failures: score.failures,
    marginSum: score.avgMargin * score.games,
    byOpponent,
  };
}

function mergeEvalTotals(left: EvalTotals, right: EvalTotals): EvalTotals {
  const byOpponent: Record<string, Omit<OpponentScore, 'winRate'>> = {};
  for (const [name, entry] of Object.entries(left.byOpponent)) byOpponent[name] = { ...entry };
  for (const [name, entry] of Object.entries(right.byOpponent)) {
    const previous = byOpponent[name];
    byOpponent[name] = previous
      ? {
          games: previous.games + entry.games,
          wins: previous.wins + entry.wins,
          losses: previous.losses + entry.losses,
          draws: previous.draws + entry.draws,
          failures: previous.failures + entry.failures,
        }
      : { ...entry };
  }
  return {
    games: left.games + right.games,
    wins: left.wins + right.wins,
    losses: left.losses + right.losses,
    draws: left.draws + right.draws,
    failures: left.failures + right.failures,
    marginSum: left.marginSum + right.marginSum,
    byOpponent,
  };
}

function scoreOfEvalTotals(totals: EvalTotals): GenomeScore {
  const winRate = totals.games === 0 ? 0 : totals.wins / totals.games;
  const avgMargin = totals.games === 0 ? 0 : totals.marginSum / totals.games;
  const byOpponent: Record<string, OpponentScore> = {};
  for (const [name, entry] of Object.entries(totals.byOpponent)) {
    byOpponent[name] = {
      ...entry,
      winRate: entry.games === 0 ? 0 : entry.wins / entry.games,
    };
  }
  return {
    games: totals.games,
    wins: totals.wins,
    losses: totals.losses,
    draws: totals.draws,
    failures: totals.failures,
    winRate,
    avgMargin,
    byOpponent,
    fitness: winRate + avgMargin * 0.005,
  };
}

export interface LeagueProgress {
  readonly generation: number;
  readonly totalGenerations: number;
  readonly bestFitness: number;
  readonly meanFitness: number;
  readonly championWinRate: number;
  readonly championAvgMargin: number;
  readonly elapsedSec: number;
  readonly rssMb: number;
}

export interface LeagueRoundRecord {
  readonly candidateId: string;
  readonly candidateValidation: GenomeScore;
  readonly baselineValidation: GenomeScore;
  readonly accepted: boolean;
  readonly acceptedId: string;
  readonly acceptedValidation: GenomeScore;
  readonly seriesChecks: readonly SeriesCheck[];
  readonly elapsedSec: number;
}

export interface LeagueEvolutionOptions {
  readonly outDir: string;
  readonly startGenome: GenomeV3;
  /** v3 genome 文件路径（champion 外层或裸 params 均可）；用于训练和选择 */
  readonly opponents: readonly string[];
  /** 验证/验收用的系列对手（全部历史已接受版本）；缺省等于 opponents */
  readonly seriesOpponents?: readonly string[];
  readonly population?: number;
  readonly gamesPerGenome?: number;
  readonly generations?: number;
  readonly trainSeedBase?: number;
  /** 每代训练 seed 的步长；缺省为 max(100, gamesPerGenome/2)，避免相邻代种子重叠 */
  readonly seedStride?: number;
  readonly validationSeedBase?: number;
  readonly validationGames?: number;
  readonly eliteCount?: number;
  readonly tournamentSize?: number;
  readonly regularization?: V3Regularization;
  readonly sigmaScale?: number;
  readonly groups?: readonly GeneGroup[];
  readonly maxSteps?: number;
  /** 并行 worker 数；<=1 时在本进程顺序评估 */
  readonly workers?: number;
  /** worker 入口（bundle 后的 .mjs）；workers>1 时必填 */
  readonly workerPath?: string;
  readonly resume?: boolean;
  /** 仅测试/冒烟：截短代数 */
  readonly generationsLimit?: number;
  /** 选择适应度口径；缺省 average（向后兼容）。 */
  readonly fitnessMode?: LeagueFitnessMode;
  /** 验收门槛：验证胜率需达到该值才算「远胜」，默认 0.55。 */
  readonly minWinRate?: number;
  readonly onProgress?: (progress: LeagueProgress) => void;
}

export interface LeagueEvolutionResult {
  readonly champion: GenomeV3;
  readonly validation: GenomeScore;
  readonly accepted: boolean;
  readonly record: LeagueRoundRecord;
  readonly checkpointPath: string;
  readonly championPath: string;
}

interface LeagueOpponentRef {
  readonly name: string;
  readonly id: string;
}

interface LeagueConfig {
  readonly population: number;
  readonly gamesPerGenome: number;
  readonly generations: number;
  readonly trainSeedBase: number;
  readonly seedStride: number;
  readonly validationSeedBase: number;
  readonly validationGames: number;
  readonly maxSteps: number;
  readonly groups: readonly GeneGroup[];
  readonly sigmaScale: number;
  readonly eliteCount: number;
  readonly tournamentSize: number;
  readonly fitnessMode: LeagueFitnessMode;
  readonly opponents: readonly LeagueOpponentRef[];
  readonly series: readonly LeagueOpponentRef[];
}

interface LeagueCheckpoint {
  readonly schema: 1;
  readonly config: LeagueConfig;
  readonly generation: number;
  readonly population: readonly GenomeV3[];
  readonly baseGenome: GenomeV3;
  readonly baseValidation: GenomeScore;
  readonly lastChampion: V3ScoredGenome | null;
  /** 跨代累计评估（genome id → 累计成绩）；旧 checkpoint 缺失时按空表处理。 */
  readonly evalHistory: Readonly<Record<string, EvalTotals>>;
  readonly startedAt: number;
  readonly updatedAt: string;
}

export const ALL_GROUPS: readonly GeneGroup[] = Object.freeze(GENE_GROUP_SPECS.map((group) => group.id));

interface LoadedOpponents {
  readonly refs: readonly LeagueOpponentRef[];
  readonly inputs: readonly LeagueOpponentInput[];
}

function loadOpponents(paths: readonly string[]): LoadedOpponents {
  if (paths.length === 0) throw new AppError('ERR_CONFIG', '至少需要一个对手 genome');
  const refs: LeagueOpponentRef[] = [];
  const inputs: LeagueOpponentInput[] = [];
  for (const path of paths) {
    if (!existsSync(path)) throw new AppError('ERR_CONFIG', `对手 genome 不存在：${path}`);
    const genome = loadStartGenome(path);
    if (refs.some((ref) => ref.id === genome.id)) {
      throw new AppError('ERR_CONFIG', `对手 genome 重复：${genome.id}`);
    }
    refs.push({ name: genome.id, id: genome.id });
    inputs.push({ name: genome.id, params: genome.params });
  }
  return { refs, inputs };
}

function writeJsonAtomic(path: string, value: unknown): void {
  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.tmp-${process.pid}`;
  writeFileSync(tmp, `${JSON.stringify(value, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 });
  renameSync(tmp, path);
}

function appendJsonl(path: string, value: unknown): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(value)}\n`, { encoding: 'utf8', mode: 0o600, flag: 'a' });
}

function rssMb(): number {
  return Math.round(process.memoryUsage().rss / 1024 / 1024);
}

function validate(
  genome: GenomeV3,
  inputs: readonly LeagueOpponentInput[],
  games: number,
  seedBase: number,
  maxSteps: number,
): GenomeScore {
  const opponents = inputs.map((opponent) => ({
    name: opponent.name,
    policy: new HeuristicPolicyV3(opponent.params),
  }));
  return evaluateGenomeV3(genome, {
    games,
    seedBase,
    maxSteps,
    computeHashes: false,
    opponents,
  });
}

function sameConfig(left: LeagueConfig, right: LeagueConfig): boolean {
  return JSON.stringify(left) === JSON.stringify(right);
}

function checkpointConfigOf(
  options: Required<
    Pick<
      LeagueEvolutionOptions,
      | 'population'
      | 'gamesPerGenome'
      | 'generations'
      | 'trainSeedBase'
      | 'seedStride'
      | 'validationSeedBase'
      | 'validationGames'
      | 'maxSteps'
      | 'sigmaScale'
      | 'eliteCount'
      | 'tournamentSize'
      | 'fitnessMode'
    >
  > & {
    readonly groups: readonly GeneGroup[];
    readonly refs: readonly LeagueOpponentRef[];
    readonly seriesRefs: readonly LeagueOpponentRef[];
  },
): LeagueConfig {
  return {
    population: options.population,
    gamesPerGenome: options.gamesPerGenome,
    generations: options.generations,
    trainSeedBase: options.trainSeedBase,
    seedStride: options.seedStride,
    validationSeedBase: options.validationSeedBase,
    validationGames: options.validationGames,
    maxSteps: options.maxSteps,
    groups: options.groups,
    sigmaScale: options.sigmaScale,
    eliteCount: options.eliteCount,
    tournamentSize: options.tournamentSize,
    fitnessMode: options.fitnessMode,
    opponents: options.refs,
    series: options.seriesRefs,
  };
}

function loadCheckpoint(path: string): LeagueCheckpoint {
  const raw = JSON.parse(readFileSync(path, 'utf8')) as Partial<LeagueCheckpoint>;
  if (raw.schema !== 1 || !raw.config || typeof raw.generation !== 'number' || !raw.population || !raw.baseGenome || !raw.baseValidation) {
    throw new AppError('ERR_CONFIG', `checkpoint 格式非法：${path}`);
  }
  return {
    schema: 1,
    config: raw.config,
    generation: raw.generation,
    population: raw.population.map((genome) => makeGenomeV3(genome.params)),
    baseGenome: makeGenomeV3(raw.baseGenome.params),
    baseValidation: raw.baseValidation,
    lastChampion: raw.lastChampion
      ? { ...raw.lastChampion, genome: makeGenomeV3(raw.lastChampion.genome.params) }
      : null,
    evalHistory: raw.evalHistory ?? {},
    startedAt: raw.startedAt ?? Date.now(),
    updatedAt: raw.updatedAt ?? new Date().toISOString(),
  };
}

function spawnWorker(workerPath: string, jobPath: string, outPath: string): Promise<void> {
  return new Promise((resolvePromise, reject) => {
    const child = spawn(
      process.execPath,
      ['--max-old-space-size=1024', workerPath, '--job', jobPath, '--out', outPath],
      { stdio: ['ignore', 'inherit', 'inherit'] },
    );
    child.on('error', reject);
    child.on('exit', (code, signal) => {
      if (code === 0) resolvePromise();
      else reject(new AppError('ERR_CONFIG', `联赛 worker 退出：code=${code} signal=${signal}`));
    });
  });
}

async function evaluatePopulationParallel(
  population: readonly GenomeV3[],
  inputs: readonly LeagueOpponentInput[],
  games: number,
  seedBase: number,
  maxSteps: number,
  workers: number,
  workerPath: string,
  outDir: string,
  generation: number,
): Promise<Map<string, GenomeScore>> {
  const chunks: GenomeV3[][] = Array.from({ length: Math.min(workers, population.length) }, () => []);
  population.forEach((genome, index) => {
    const chunk = chunks[index % chunks.length];
    if (chunk) chunk.push(genome);
  });
  const jobsDir = resolve(outDir, '.jobs');
  mkdirSync(jobsDir, { recursive: true });
  const results = new Map<string, GenomeScore>();
  await Promise.all(
    chunks.map(async (chunk, index) => {
      if (chunk.length === 0) return;
      const jobPath = resolve(jobsDir, `g${generation}-w${index}.json`);
      const outPath = resolve(jobsDir, `g${generation}-w${index}.out.json`);
      const job: LeagueBatchJob = { genomes: chunk, opponents: inputs, games, seedBase, maxSteps };
      writeFileSync(jobPath, JSON.stringify(job), { encoding: 'utf8' });
      await spawnWorker(workerPath, jobPath, outPath);
      const raw = JSON.parse(readFileSync(outPath, 'utf8')) as Record<string, GenomeScore>;
      for (const [id, score] of Object.entries(raw)) results.set(id, score);
      try {
        unlinkSync(jobPath);
        unlinkSync(outPath);
      } catch {
        // 清理失败不影响结果
      }
    }),
  );
  return results;
}

function evaluatePopulationLocal(
  population: readonly GenomeV3[],
  inputs: readonly LeagueOpponentInput[],
  games: number,
  seedBase: number,
  maxSteps: number,
): Map<string, GenomeScore> {
  const opponents = inputs.map((opponent) => ({
    name: opponent.name,
    policy: new HeuristicPolicyV3(opponent.params),
  }));
  const results = new Map<string, GenomeScore>();
  for (const genome of population) {
    results.set(
      genome.id,
      evaluateGenomeV3(genome, { games, seedBase, maxSteps, computeHashes: false, opponents }),
    );
  }
  return results;
}

export async function runLeagueEvolution(options: LeagueEvolutionOptions): Promise<LeagueEvolutionResult> {
  const outDir = resolve(options.outDir);
  const loaded = loadOpponents(options.opponents);
  // 验证必须覆盖全部历史已接受版本；缺省沿用训练对手，保持旧行为。
  const loadedSeries =
    options.seriesOpponents && options.seriesOpponents.length > 0
      ? loadOpponents(options.seriesOpponents)
      : loaded;
  const population = options.population ?? 64;
  const gamesPerGenome = options.gamesPerGenome ?? 96;
  const generations = options.generations ?? 30;
  const trainSeedBase = options.trainSeedBase ?? 1;
  const seedStride = options.seedStride ?? Math.max(100, Math.ceil(gamesPerGenome / 2));
  const validationSeedBase = options.validationSeedBase ?? 200_000;
  const validationGames = options.validationGames ?? 1000;
  const maxSteps = options.maxSteps ?? 1000;
  const groups = options.groups ?? ALL_GROUPS;
  const sigmaScale = options.sigmaScale ?? 1;
  const eliteCount = options.eliteCount ?? 4;
  const tournamentSize = options.tournamentSize ?? 3;
  const reg = options.regularization ?? DEFAULT_REGULARIZATION;
  const fitnessMode = options.fitnessMode ?? 'average';
  const workers = Math.max(1, Math.floor(options.workers ?? 1));
  const checkpointPath = resolve(outDir, 'checkpoint.json');

  if (trainSeedBase + generations * seedStride >= validationSeedBase) {
    throw new AppError('ERR_CONFIG', `训练 seed 上界与验证 seedBase ${validationSeedBase} 重叠`);
  }

  const config = checkpointConfigOf({
    population,
    gamesPerGenome,
    generations,
    trainSeedBase,
    seedStride,
    validationSeedBase,
    validationGames,
    maxSteps,
    groups,
    sigmaScale,
    eliteCount,
    tournamentSize,
    fitnessMode,
    refs: loaded.refs,
    seriesRefs: loadedSeries.refs,
  });

  const startedAt = performance.now();
  let state: LeagueCheckpoint;
  if (existsSync(checkpointPath)) {
    if (options.resume !== true) {
      throw new AppError('ERR_CONFIG', `checkpoint 已存在，续跑请加 --resume：${checkpointPath}`);
    }
    state = loadCheckpoint(checkpointPath);
    if (!sameConfig(state.config, config)) {
      throw new AppError('ERR_CONFIG', 'checkpoint 的配置与本次参数不一致');
    }
  } else {
    const baseValidation = validate(options.startGenome, loadedSeries.inputs, validationGames, validationSeedBase, maxSteps);
    state = {
      schema: 1,
      config,
      generation: 0,
      population: initialPopulation(
        options.startGenome,
        groups,
        population,
        createRng(`evolve-league:init:${options.startGenome.id}`),
        sigmaScale,
      ),
      baseGenome: options.startGenome,
      baseValidation,
      lastChampion: null,
      evalHistory: {},
      startedAt: Date.now(),
      updatedAt: new Date().toISOString(),
    };
    writeJsonAtomic(checkpointPath, { ...state, updatedAt: new Date().toISOString() });
  }

  const totalGenerations = generateTotals(generations, options.generationsLimit);
  while (state.generation < totalGenerations) {
    if (workers > 1 && !options.workerPath) {
      throw new AppError('ERR_CONFIG', 'workers > 1 时必须提供 --worker-path');
    }
    const seedBase = trainSeedBase + state.generation * config.seedStride;
    const scoreMap =
      workers > 1
        ? await evaluatePopulationParallel(
            state.population,
            loaded.inputs,
            gamesPerGenome,
            seedBase,
            maxSteps,
            workers,
            options.workerPath ?? '',
            outDir,
            state.generation,
          )
        : evaluatePopulationLocal(state.population, loaded.inputs, gamesPerGenome, seedBase, maxSteps);

    // 同一 genome 跨代累计各自 seed 集合上的成绩，压低单代选择噪声（winner's curse）。
    const accumulated: Record<string, EvalTotals> = {};
    const scored: V3ScoredGenome[] = state.population.map((genome) => {
      const score = scoreMap.get(genome.id);
      if (!score) throw new AppError('ERR_CONFIG', `评估结果缺少 genome ${genome.id}`);
      const previous = state.evalHistory[genome.id];
      const totals = previous ? mergeEvalTotals(previous, evalTotalsOf(score)) : evalTotalsOf(score);
      accumulated[genome.id] = totals;
      const effective = scoreOfEvalTotals(totals);
      return {
        genome,
        score: effective,
        fitness: leagueFitnessOf(effective, genome.params, reg, fitnessMode),
      };
    });
    scored.sort((left, right) => right.fitness - left.fitness);
    const champion = scored[0];
    if (!champion) throw new AppError('ERR_CONFIG', '种群为空');

    const nextGeneration = state.generation + 1;
    const keepForNext = nextGeneration < totalGenerations;
    const nextPop = keepForNext
      ? nextPopulation(
          scored,
          population,
          groups,
          createRng(`evolve-league:${state.generation}`),
          eliteCount,
          tournamentSize,
          sigmaScale,
        )
      : scored.map((entry) => entry.genome);
    const keptIds = new Set(nextPop.map((genome) => genome.id));
    const evalHistory = Object.fromEntries(
      Object.entries(accumulated).filter(([id]) => keptIds.has(id)),
    );
    state = {
      ...state,
      generation: nextGeneration,
      population: nextPop,
      lastChampion: champion,
      evalHistory,
      updatedAt: new Date().toISOString(),
    };
    writeJsonAtomic(checkpointPath, state);

    const meanFitness = scored.reduce((sum, entry) => sum + entry.fitness, 0) / scored.length;
    const elapsedSec = Math.round((performance.now() - startedAt) / 1000);
    appendJsonl(resolve(outDir, 'metrics.jsonl'), {
      event: 'generation',
      generation: nextGeneration,
      seedBase,
      bestFitness: champion.fitness,
      meanFitness,
      championWinRate: champion.score.winRate,
      championAvgMargin: champion.score.avgMargin,
      elapsedSec,
      rssMb: rssMb(),
    });
    options.onProgress?.({
      generation: nextGeneration,
      totalGenerations,
      bestFitness: champion.fitness,
      meanFitness,
      championWinRate: champion.score.winRate,
      championAvgMargin: champion.score.avgMargin,
      elapsedSec,
      rssMb: rssMb(),
    });
  }

  const candidate = state.lastChampion;
  if (!candidate) throw new AppError('ERR_CONFIG', '没有可验证的候选 champion');
  const candidateValidation = validate(
    candidate.genome,
    loadedSeries.inputs,
    validationGames,
    validationSeedBase,
    maxSteps,
  );
  const minWinRate = options.minWinRate ?? 0.55;
  const seriesChecks: SeriesCheck[] = seriesChecksOf(
    candidateValidation,
    loadedSeries.refs.map((ref) => ref.id),
    minWinRate,
  );
  const allSeriesPassed = seriesChecks.every((check) => check.passed);
  const accepted =
    allSeriesPassed &&
    candidateValidation.winRate >= minWinRate &&
    candidateValidation.winRate > state.baseValidation.winRate;
  const acceptedGenome = accepted ? candidate.genome : state.baseGenome;
  const acceptedValidation = accepted ? candidateValidation : state.baseValidation;
  const record: LeagueRoundRecord = {
    candidateId: candidate.genome.id,
    candidateValidation,
    baselineValidation: state.baseValidation,
    accepted,
    acceptedId: acceptedGenome.id,
    acceptedValidation,
    seriesChecks,
    elapsedSec: Math.round((Date.now() - state.startedAt) / 1000),
  };

  const engine = loadEngineInfo();
  const championPath = resolve(outDir, 'champion.json');
  writeJsonAtomic(championPath, {
    schema: 3,
    game: 'seasons',
    players: 2,
    policy: 'heuristic-v3',
    id: acceptedGenome.id,
    params: acceptedGenome.params,
    engine,
    createdAt: new Date().toISOString(),
    validation: acceptedValidation,
    history: [record],
  });
  writeJsonAtomic(resolve(outDir, 'summary.json'), {
    schema: 1,
    championId: acceptedGenome.id,
    championValidation: acceptedValidation,
    record,
    totalGenerations,
    completedAt: new Date().toISOString(),
    elapsedSec: Math.round((performance.now() - startedAt) / 1000),
    config,
  });
  writeJsonAtomic(resolve(outDir, 'round.json'), record);
  return {
    champion: acceptedGenome,
    validation: acceptedValidation,
    accepted,
    record,
    checkpointPath,
    championPath,
  };
}

function generateTotals(generations: number, generationsLimit: number | undefined): number {
  return Math.max(1, Math.min(generations, generationsLimit ?? generations));
}

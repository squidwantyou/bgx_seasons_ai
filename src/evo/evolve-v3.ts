/**
 * Genome v3 分阶段进化。
 *
 * Stage A–E 逐段解冻基因组，每段从上一段验证通过的 champion 继续；每代只评估
 * 当前种群、保留精英、锦标赛选择 + 均匀交叉 + 分组变异。训练 seed 与验证 seed
 * 严格分段；checkpoint 每代原子落盘，kill 后可 --resume 继续。
 *
 * 这里刻意保持单进程：v3 基因组很小、A2 每局内存有限，单进程比多 worker 更
 * 容易控制 RSS；需要更快时再在外层起多个互不重叠的 stage 任务（有依赖，暂不做）。
 */
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { AppError } from '../errors.js';
import { createRng, type Rng } from '../rng.js';
import {
  CARD_IDS,
  GENE_GROUP_SPECS,
  GENE_SPECS,
  MACRO_FEATURES,
  MACRO_GROUPS,
  MACRO_SIDES,
  canonicalGenomeV3Object,
  defaultGenomeV3Params,
  makeGenomeV3,
  type GeneGroup,
  type GenomeV3,
  type GenomeV3Params,
} from '../policy/schema3.js';
import { evaluateGenomeV3, type GenomeScore } from './evaluate.js';
import { loadEngineInfo } from './evolve.js';

export type StageId = 'A' | 'B' | 'C' | 'D' | 'E';

export interface V3StageSpec {
  readonly id: StageId;
  readonly label: string;
  readonly groups: readonly GeneGroup[];
  readonly generations: number;
}

const BASE_GROUPS: readonly GeneGroup[] = [
  'weights',
  'actions',
  'cards.value',
  'cards.draft',
  'cards.activation',
  'elements',
  'thresholds',
];

export const V3_STAGES: readonly V3StageSpec[] = Object.freeze([
  { id: 'A', label: 'base', groups: BASE_GROUPS, generations: 40 },
  {
    id: 'B',
    label: '牌主残差 + timeBias',
    groups: ['cards.value', 'cards.draft', 'cards.activation', 'timeBias'],
    generations: 30,
  },
  { id: 'C', label: 'cardTime', groups: ['cardTime'], generations: 40 },
  { id: 'D', label: 'macro', groups: ['macro'], generations: 30 },
  { id: 'E', label: 'pairSynergy + pairCounter', groups: ['pairSynergy', 'pairCounter'], generations: 40 },
]);

export interface V3Regularization {
  readonly lambdaTime: number;
  readonly lambdaSmooth: number;
  readonly lambdaMacro: number;
  readonly lambdaPair: number;
}

export const DEFAULT_REGULARIZATION: V3Regularization = Object.freeze({
  lambdaTime: 0.002,
  lambdaSmooth: 0.001,
  lambdaMacro: 0.001,
  lambdaPair: 0.001,
});

export interface V3ScoredGenome {
  readonly genome: GenomeV3;
  readonly score: GenomeScore;
  readonly fitness: number;
}

export interface V3StageHistory {
  readonly stage: StageId;
  readonly generations: number;
  readonly candidateId: string;
  readonly candidateValidation: GenomeScore;
  readonly baselineValidation: GenomeScore;
  readonly accepted: boolean;
  readonly acceptedId: string;
  readonly acceptedValidation: GenomeScore;
  readonly elapsedSec: number;
}

export interface V3Progress {
  readonly stage: StageId;
  readonly generation: number;
  readonly totalGenerations: number;
  readonly bestFitness: number;
  readonly meanFitness: number;
  readonly championWinRate: number;
  readonly elapsedSec: number;
  readonly rssMb: number;
}

export interface V3EvolutionOptions {
  readonly outDir: string;
  readonly startGenome: GenomeV3;
  readonly stages?: readonly V3StageSpec[];
  readonly population?: number;
  readonly gamesPerGenome?: number;
  readonly trainSeedBase?: number;
  readonly validationSeedBase?: number;
  readonly validationGames?: number;
  readonly eliteCount?: number;
  readonly tournamentSize?: number;
  readonly regularization?: V3Regularization;
  readonly resume?: boolean;
  /** 仅测试/冒烟：把每段代数截短 */
  readonly generationsLimit?: number;
  readonly onProgress?: (progress: V3Progress) => void;
}

export interface V3EvolutionResult {
  readonly champion: GenomeV3;
  readonly validation: GenomeScore;
  readonly history: readonly V3StageHistory[];
  readonly checkpointPath: string;
  readonly championPath: string;
}

interface CheckpointConfig {
  readonly population: number;
  readonly gamesPerGenome: number;
  readonly trainSeedBase: number;
  readonly validationSeedBase: number;
  readonly validationGames: number;
  readonly stages: readonly { id: StageId; generations: number; groups: readonly GeneGroup[] }[];
}

interface Checkpoint {
  readonly schema: 1;
  readonly config: CheckpointConfig;
  readonly stageIndex: number;
  readonly generation: number;
  readonly population: readonly GenomeV3[];
  readonly scores: Readonly<Record<string, GenomeScore>>;
  readonly baseGenome: GenomeV3;
  readonly baseValidation: GenomeScore;
  readonly history: readonly V3StageHistory[];
  readonly lastChampion: V3ScoredGenome | null;
  readonly stageStartedAt: number;
  readonly updatedAt: string;
  readonly rssMb: number;
}

function stageConfig(stages: readonly V3StageSpec[]): CheckpointConfig['stages'] {
  return stages.map((stage) => ({ id: stage.id, generations: stage.generations, groups: stage.groups }));
}

function sameConfig(left: CheckpointConfig, right: CheckpointConfig): boolean {
  return JSON.stringify(left) === JSON.stringify(right);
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

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function pathOf(specKey: string, group: GeneGroup): string {
  const baseGroups: ReadonlySet<GeneGroup> = new Set<GeneGroup>([
    'weights',
    'actions',
    'cards.value',
    'cards.draft',
    'cards.activation',
    'elements',
    'thresholds',
  ]);
  return baseGroups.has(group) ? `base.${specKey}` : specKey;
}

function getAt(root: Record<string, unknown>, path: string): number {
  let current: unknown = root;
  for (const key of path.split('.')) {
    if (typeof current !== 'object' || current === null) throw new AppError('ERR_CONFIG', `基因路径不存在：${path}`);
    current = (current as Record<string, unknown>)[key];
  }
  if (typeof current !== 'number' || !Number.isFinite(current)) throw new AppError('ERR_CONFIG', `基因不是数字：${path}`);
  return current;
}

function setAt(root: Record<string, unknown>, path: string, value: number): void {
  const keys = path.split('.');
  let current: Record<string, unknown> = root;
  for (let index = 0; index < keys.length - 1; index += 1) {
    const key = keys[index];
    if (key === undefined) throw new AppError('ERR_CONFIG', `基因路径非法：${path}`);
    const next = current[key];
    if (typeof next !== 'object' || next === null) throw new AppError('ERR_CONFIG', `基因路径不存在：${path}`);
    current = next as Record<string, unknown>;
  }
  const last = keys[keys.length - 1];
  if (last === undefined) throw new AppError('ERR_CONFIG', `基因路径非法：${path}`);
  current[last] = value;
}

function isIntegerGene(key: string): boolean {
  return key === 'thresholds.saveEnergyMonth' || key === 'thresholds.saveEnergyReserve';
}

/** 只变异 active groups；其余基因保持输入值。 */
export function mutateGenomeV3(
  input: GenomeV3,
  groups: readonly GeneGroup[],
  rng: Rng,
  sigmaScale = 1,
): GenomeV3 {
  const root = canonicalGenomeV3Object(input.params);
  const active = new Set(groups);
  for (const spec of GENE_SPECS) {
    if (!active.has(spec.group)) continue;
    if (rng.next() >= spec.mutationProbability) continue;
    const path = pathOf(spec.key, spec.group);
    const current = getAt(root, path);
    const delta = (rng.next() + rng.next() - 1) * spec.mutationSigma * sigmaScale;
    const next = clamp(current + delta, spec.min, spec.max);
    setAt(root, path, isIntegerGene(spec.key) ? Math.round(next) : Math.round(next * 10_000) / 10_000);
  }
  return makeGenomeV3(root);
}

/** 均匀交叉：45% 父本、45% 母本、10% 平均；只处理 active groups。 */
export function crossoverGenomeV3(
  left: GenomeV3,
  right: GenomeV3,
  groups: readonly GeneGroup[],
  rng: Rng,
): GenomeV3 {
  const root = canonicalGenomeV3Object(left.params);
  const other = canonicalGenomeV3Object(right.params);
  const active = new Set(groups);
  for (const spec of GENE_SPECS) {
    if (!active.has(spec.group)) continue;
    const path = pathOf(spec.key, spec.group);
    const roll = rng.next();
    if (roll < 0.45) continue;
    if (roll < 0.9) {
      setAt(root, path, getAt(other, path));
    } else {
      setAt(root, path, (getAt(root, path) + getAt(other, path)) / 2);
    }
  }
  return makeGenomeV3(root);
}

function countOfGroups(groups: readonly GeneGroup[]): number {
  const set = new Set(groups);
  return GENE_GROUP_SPECS.reduce((sum, group) => sum + (set.has(group.id) ? group.count : 0), 0);
}

export function stageGeneCount(stage: V3StageSpec): number {
  return countOfGroups(stage.groups);
}

function meanSquare(values: Iterable<number>): number {
  let sum = 0;
  let count = 0;
  for (const value of values) {
    sum += value * value;
    count += 1;
  }
  return count === 0 ? 0 : sum / count;
}

function smoothness(params: GenomeV3Params): number {
  let sum = 0;
  let count = 0;
  for (const id of CARD_IDS) {
    const vector = params.cardTime[id];
    if (!vector) continue;
    for (let season = 1; season < vector.length; season += 1) {
      const previous = vector[season - 1] ?? 0;
      const current = vector[season] ?? 0;
      const diff = current - previous;
      sum += diff * diff;
      count += 1;
    }
  }
  return count === 0 ? 0 : sum / count;
}

export function regularizationPenalty(params: GenomeV3Params, reg: V3Regularization): number {
  const timeValues: number[] = [];
  for (const id of CARD_IDS) {
    for (const value of params.cardTime[id] ?? []) timeValues.push(value);
  }
  const pairValues: number[] = [];
  for (const id of CARD_IDS) {
    for (const value of params.pairSynergy[id] ?? []) pairValues.push(value);
    const counter = params.pairCounter[id];
    if (counter) {
      for (const value of counter.out) pairValues.push(value);
      for (const value of counter.in) pairValues.push(value);
    }
  }
  const macroValues: number[] = [];
  for (const group of MACRO_GROUPS) {
    const entry = params.macro[group];
    if (!entry) continue;
    for (const side of MACRO_SIDES) {
      for (const feature of MACRO_FEATURES) {
        macroValues.push(entry[side][feature]);
      }
    }
  }
  return (
    reg.lambdaTime * meanSquare(timeValues) +
    reg.lambdaSmooth * smoothness(params) +
    reg.lambdaMacro * meanSquare(macroValues) +
    reg.lambdaPair * meanSquare(pairValues)
  );
}

export function fitnessOf(score: GenomeScore, params: GenomeV3Params, reg: V3Regularization): number {
  return score.fitness - regularizationPenalty(params, reg);
}

export function initialPopulation(
  base: GenomeV3,
  groups: readonly GeneGroup[],
  size: number,
  rng: Rng,
  sigmaScale = 1,
): GenomeV3[] {
  const population = [base];
  const seen = new Set([base.id]);
  let guard = 0;
  while (population.length < size && guard < size * 20) {
    const child = mutateGenomeV3(base, groups, rng, sigmaScale);
    if (!seen.has(child.id)) {
      seen.add(child.id);
      population.push(child);
    }
    guard += 1;
  }
  while (population.length < size) {
    population.push(mutateGenomeV3(base, groups, rng, 2 * sigmaScale));
  }
  return population;
}

function tournament(sorted: readonly V3ScoredGenome[], rng: Rng, size: number): V3ScoredGenome {
  let best = sorted[rng.int(sorted.length)];
  if (!best) throw new AppError('ERR_CONFIG', '锦标赛没有候选');
  for (let index = 1; index < size; index += 1) {
    const contender = sorted[rng.int(sorted.length)];
    if (contender && contender.fitness > best.fitness) best = contender;
  }
  return best;
}

export function nextPopulation(
  sorted: readonly V3ScoredGenome[],
  size: number,
  groups: readonly GeneGroup[],
  rng: Rng,
  eliteCount: number,
  tournamentSize: number,
  sigmaScale = 1,
): GenomeV3[] {
  const elites = sorted.slice(0, Math.min(eliteCount, size)).map((entry) => entry.genome);
  const population = [...elites];
  const seen = new Set(population.map((genome) => genome.id));
  let guard = 0;
  while (population.length < size && guard < size * 30) {
    const left = tournament(sorted, rng, tournamentSize).genome;
    const right = tournament(sorted, rng, tournamentSize).genome;
    const child = mutateGenomeV3(crossoverGenomeV3(left, right, groups, rng), groups, rng, sigmaScale);
    if (!seen.has(child.id)) {
      seen.add(child.id);
      population.push(child);
    }
    guard += 1;
  }
  while (population.length < size) {
    // 兜底个体也走「两个父本交叉 + 变异」，保证突变与杂交始终同时在场。
    const left = tournament(sorted, rng, tournamentSize).genome;
    const right = tournament(sorted, rng, tournamentSize).genome;
    population.push(
      mutateGenomeV3(crossoverGenomeV3(left, right, groups, rng), groups, rng, 2 * sigmaScale),
    );
  }
  return population;
}

function rssMb(): number {
  return Math.round(process.memoryUsage().rss / 1024 / 1024);
}

function maybeGc(): void {
  const gc = (globalThis as { gc?: () => void }).gc;
  if (typeof gc === 'function') gc();
}

function evaluatePopulation(
  population: readonly GenomeV3[],
  games: number,
  seedBase: number,
  reg: V3Regularization,
): V3ScoredGenome[] {
  const scored: V3ScoredGenome[] = [];
  for (const genome of population) {
    const score = evaluateGenomeV3(genome, { games, seedBase, computeHashes: false, maxSteps: 1000 });
    scored.push({ genome, score, fitness: fitnessOf(score, genome.params, reg) });
    maybeGc();
  }
  scored.sort((left, right) => right.fitness - left.fitness);
  return scored;
}

function validate(genome: GenomeV3, options: V3EvolutionOptions, games: number, seedBase: number): GenomeScore {
  const score = evaluateGenomeV3(genome, { games, seedBase, computeHashes: false, maxSteps: 1000 });
  maybeGc();
  return score;
}

function checkpointPathOf(outDir: string): string {
  return resolve(outDir, 'checkpoint.json');
}

function checkpointConfigOf(options: Required<Pick<V3EvolutionOptions, 'population' | 'gamesPerGenome' | 'trainSeedBase' | 'validationSeedBase' | 'validationGames'>>, stages: readonly V3StageSpec[]): CheckpointConfig {
  return {
    population: options.population,
    gamesPerGenome: options.gamesPerGenome,
    trainSeedBase: options.trainSeedBase,
    validationSeedBase: options.validationSeedBase,
    validationGames: options.validationGames,
    stages: stageConfig(stages),
  };
}

function loadCheckpoint(path: string): Checkpoint {
  if (!existsSync(path)) throw new AppError('ERR_CONFIG', `checkpoint 不存在：${path}`);
  const raw = JSON.parse(readFileSync(path, 'utf8')) as Partial<Checkpoint>;
  if (raw.schema !== 1 || !raw.config || typeof raw.stageIndex !== 'number' || typeof raw.generation !== 'number') {
    throw new AppError('ERR_CONFIG', `checkpoint 格式非法：${path}`);
  }
  if (!raw.population || !raw.baseGenome || !raw.baseValidation) {
    throw new AppError('ERR_CONFIG', `checkpoint 缺少必要字段：${path}`);
  }
  return {
    schema: 1,
    config: raw.config,
    stageIndex: raw.stageIndex,
    generation: raw.generation,
    population: raw.population.map((genome) => makeGenomeV3(genome.params)),
    scores: raw.scores ?? {},
    baseGenome: makeGenomeV3(raw.baseGenome.params),
    baseValidation: raw.baseValidation,
    history: raw.history ?? [],
    lastChampion: raw.lastChampion
      ? { ...raw.lastChampion, genome: makeGenomeV3(raw.lastChampion.genome.params) }
      : null,
    stageStartedAt: raw.stageStartedAt ?? Date.now(),
    updatedAt: raw.updatedAt ?? new Date().toISOString(),
    rssMb: raw.rssMb ?? rssMb(),
  };
}

function saveCheckpoint(outDir: string, state: Checkpoint): void {
  writeJsonAtomic(checkpointPathOf(outDir), { ...state, updatedAt: new Date().toISOString(), rssMb: rssMb() });
}

function stageFileName(outDir: string, stage: StageId): string {
  return resolve(outDir, 'stages', `${stage}.json`);
}

function writeStage(outDir: string, stage: V3StageSpec, entry: V3StageHistory, candidate: GenomeV3, accepted: GenomeV3): void {
  writeJsonAtomic(stageFileName(outDir, stage.id), {
    schema: 1,
    stage: stage.id,
    label: stage.label,
    groups: stage.groups,
    generations: entry.generations,
    candidate,
    candidateValidation: entry.candidateValidation,
    baselineValidation: entry.baselineValidation,
    accepted: entry.accepted,
    acceptedGenome: accepted,
    acceptedValidation: entry.acceptedValidation,
    elapsedSec: entry.elapsedSec,
  });
}

function writeSummary(outDir: string, state: Checkpoint, stages: readonly V3StageSpec[], startedAt: number): void {
  writeJsonAtomic(resolve(outDir, 'summary.json'), {
    schema: 1,
    championId: state.baseGenome.id,
    championValidation: state.baseValidation,
    stages: state.history,
    completedAt: new Date().toISOString(),
    elapsedSec: Math.round((performance.now() - startedAt) / 1000),
    config: state.config,
  });
}

export function runEvolutionV3(options: V3EvolutionOptions): V3EvolutionResult {
  const stages = options.stages ?? V3_STAGES;
  if (stages.length === 0) throw new AppError('ERR_CONFIG', '至少需要一个 stage');
  const populationSize = options.population ?? 32;
  const gamesPerGenome = options.gamesPerGenome ?? 64;
  const trainSeedBase = options.trainSeedBase ?? 1;
  const validationSeedBase = options.validationSeedBase ?? 200_000;
  const validationGames = options.validationGames ?? 1000;
  const eliteCount = options.eliteCount ?? 4;
  const tournamentSize = options.tournamentSize ?? 3;
  const reg = options.regularization ?? DEFAULT_REGULARIZATION;
  const outDir = resolve(options.outDir);
  const checkpointPath = checkpointPathOf(outDir);
  const config = checkpointConfigOf(
    { population: populationSize, gamesPerGenome, trainSeedBase, validationSeedBase, validationGames },
    stages,
  );

  const maxGeneration = Math.max(...stages.map((stage) => options.generationsLimit ?? stage.generations));
  const maxTrainSeed = trainSeedBase + stages.length * 10_000 + maxGeneration * 100;
  if (maxTrainSeed >= validationSeedBase) {
    throw new AppError('ERR_CONFIG', `训练 seed 上界 ${maxTrainSeed} 与验证 seedBase ${validationSeedBase} 重叠`);
  }

  const startedAt = performance.now();
  let state: Checkpoint;
  if (existsSync(checkpointPath)) {
    if (options.resume !== true) {
      throw new AppError('ERR_CONFIG', `checkpoint 已存在，续跑请加 --resume：${checkpointPath}`);
    }
    state = loadCheckpoint(checkpointPath);
    if (!sameConfig(state.config, config)) {
      throw new AppError('ERR_CONFIG', 'checkpoint 的配置与本次参数不一致');
    }
  } else {
    const baseValidation = validate(options.startGenome, options, validationGames, validationSeedBase);
    state = {
      schema: 1,
      config,
      stageIndex: 0,
      generation: 0,
      population: initialPopulation(options.startGenome, stages[0]?.groups ?? [], populationSize, createRng('evolve-v3:init')),
      scores: {},
      baseGenome: options.startGenome,
      baseValidation,
      history: [],
      lastChampion: null,
      stageStartedAt: Date.now(),
      updatedAt: new Date().toISOString(),
      rssMb: rssMb(),
    };
    saveCheckpoint(outDir, state);
  }

  while (state.stageIndex < stages.length) {
    const stage = stages[state.stageIndex];
    if (!stage) break;
    const allowedGenerations = Math.min(stage.generations, options.generationsLimit ?? stage.generations);
    if (state.generation < allowedGenerations) {
      const seedBase = trainSeedBase + state.stageIndex * 10_000 + state.generation * 100;
      const scored = evaluatePopulation(state.population, gamesPerGenome, seedBase, reg);
      const champion = scored[0];
      if (!champion) throw new AppError('ERR_CONFIG', '种群为空');
      state = {
        ...state,
        scores: Object.fromEntries(scored.map((entry) => [entry.genome.id, entry.score])),
        lastChampion: champion,
        generation: state.generation + 1,
        population:
          state.generation + 1 < allowedGenerations
            ? nextPopulation(scored, populationSize, stage.groups, createRng(`evolve-v3:${stage.id}:${state.generation}`), eliteCount, tournamentSize)
            : scored.map((entry) => entry.genome),
      };
      const meanFitness = scored.reduce((sum, entry) => sum + entry.fitness, 0) / scored.length;
      appendJsonl(resolve(outDir, 'metrics.jsonl'), {
        event: 'generation',
        stage: stage.id,
        generation: state.generation,
        seedBase,
        bestFitness: champion.fitness,
        meanFitness,
        championWinRate: champion.score.winRate,
        championAvgMargin: champion.score.avgMargin,
        elapsedSec: Math.round((performance.now() - startedAt) / 1000),
        rssMb: rssMb(),
      });
      saveCheckpoint(outDir, state);
      options.onProgress?.({
        stage: stage.id,
        generation: state.generation,
        totalGenerations: allowedGenerations,
        bestFitness: champion.fitness,
        meanFitness,
        championWinRate: champion.score.winRate,
        elapsedSec: Math.round((performance.now() - startedAt) / 1000),
        rssMb: rssMb(),
      });
      continue;
    }

    const candidate = state.lastChampion;
    if (!candidate) throw new AppError('ERR_CONFIG', `Stage ${stage.id} 结束但没有 champion`);
    const candidateValidation = validate(candidate.genome, options, validationGames, validationSeedBase);
    const accepted = candidateValidation.winRate >= state.baseValidation.winRate - 0.005;
    const acceptedGenome = accepted ? candidate.genome : state.baseGenome;
    const acceptedValidation = accepted ? candidateValidation : state.baseValidation;
    const entry: V3StageHistory = {
      stage: stage.id,
      generations: state.generation,
      candidateId: candidate.genome.id,
      candidateValidation,
      baselineValidation: state.baseValidation,
      accepted,
      acceptedId: acceptedGenome.id,
      acceptedValidation,
      elapsedSec: Math.round((Date.now() - state.stageStartedAt) / 1000),
    };
    writeStage(outDir, stage, entry, candidate.genome, acceptedGenome);
    const nextStage = stages[state.stageIndex + 1];
    state = {
      ...state,
      stageIndex: state.stageIndex + 1,
      generation: 0,
      population: nextStage
        ? initialPopulation(acceptedGenome, nextStage.groups, populationSize, createRng(`evolve-v3:${nextStage.id}:init`))
        : [acceptedGenome],
      scores: {},
      baseGenome: acceptedGenome,
      baseValidation: acceptedValidation,
      history: [...state.history, entry],
      lastChampion: null,
      stageStartedAt: Date.now(),
    };
    saveCheckpoint(outDir, state);
    writeSummary(outDir, state, stages, startedAt);
    appendJsonl(resolve(outDir, 'metrics.jsonl'), {
      event: 'stage_end',
      stage: stage.id,
      accepted,
      candidateId: candidate.genome.id,
      acceptedId: acceptedGenome.id,
      candidateWinRate: candidateValidation.winRate,
      acceptedWinRate: acceptedValidation.winRate,
      baselineWinRate: entry.baselineValidation.winRate,
      elapsedSec: entry.elapsedSec,
    });
    options.onProgress?.({
      stage: stage.id,
      generation: state.generation,
      totalGenerations: allowedGenerations,
      bestFitness: candidate.fitness,
      meanFitness: candidate.fitness,
      championWinRate: acceptedValidation.winRate,
      elapsedSec: Math.round((performance.now() - startedAt) / 1000),
      rssMb: rssMb(),
    });
  }

  const champion = state.baseGenome;
  const validation = state.baseValidation;
  const engine = loadEngineInfo();
  const championPath = resolve(outDir, 'champion.json');
  writeJsonAtomic(championPath, {
    schema: 3,
    game: 'seasons',
    players: 2,
    policy: 'heuristic-v3',
    id: champion.id,
    params: champion.params,
    engine,
    createdAt: new Date().toISOString(),
    validation,
    history: state.history,
  });
  writeSummary(outDir, state, stages, startedAt);
  return { champion, validation, history: state.history, checkpointPath, championPath };
}

/** 从 warm start 的 params 文件（或已有 champion 外层）读初始 genome；缺失时用默认值。 */
export function loadStartGenome(path: string): GenomeV3 {
  if (!existsSync(path)) return makeGenomeV3(defaultGenomeV3Params());
  const raw = JSON.parse(readFileSync(path, 'utf8')) as { params?: unknown };
  return makeGenomeV3(raw.params ?? raw);
}

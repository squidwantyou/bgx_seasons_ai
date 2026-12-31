/**
 * Genome v5 联赛 GA。
 *
 * 与 v3 league 的相同点：精英保留 / 锦标赛选择 / series-min 适应度 /
 * 跨代累计评估 / 正则化。
 *
 * v5 的差异：
 * - 两个起点（current dice / old dice）一起进初始种群（主人指定的起点 B）。
 * - 每一代结束后，从当前 champion 的当轮训练败局里挑几个代表对局
 *   （优先当轮其他 genome 已经赢过的，再按对方排名/分差）；下一代每个槽位
 *   只做 mutation、不做 crossover；一个子代只改一个基因：子代在代表对局上的
 *   **自己终局得分之和**必须高于突变前的父本，才允许进入种群（不要求赢局）。
 *   选哪个基因按 GENE_SPECS 的 per-gene mutationProbability 加权。
 * - 整数阈值（saveEnergyMonth/saveEnergyReserve）按 ±1 步长变异，修掉 v3 的
 *   delta < 0.5 永远被四舍五入回原值的问题。
 * - 本地单进程执行；worker/checkpoint-resume 后续需要时再加。
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { runA2Game } from '../engine/a2.js';
import { AppError } from '../errors.js';
import { createRng, type Rng } from '../rng.js';
import { HeuristicPolicyV3 } from '../policy/heuristic-v3.js';
import { HeuristicPolicyV5 } from '../policy/heuristic-v5.js';
import {
  CARD_IDS,
  GENE_SPECS,
  GENE_GROUP_SPECS,
  canonicalGenomeV5Object,
  makeGenomeV5,
  type GeneGroup,
  type GenomeV5,
  type GenomeV5Params,
} from '../policy/schema5.js';
import {
  MACRO_FEATURES,
  MACRO_GROUPS,
  MACRO_SIDES,
  makeGenomeV3,
  type GenomeV3,
  type GenomeV3Params,
} from '../policy/schema3.js';
import { evaluateGenomeV5, type GenomeScore, type OpponentSpec } from './evaluate.js';
import { DEFAULT_REGULARIZATION, type V3Regularization } from './evolve-v3.js';
import { seriesChecksOf, type SeriesCheck } from './series.js';

export type V5FitnessMode = 'average' | 'series-min';

export interface V5ScoredGenome {
  readonly genome: GenomeV5;
  readonly score: GenomeScore;
  readonly fitness: number;
}

export interface V5LeagueProgress {
  readonly generation: number;
  readonly totalGenerations: number;
  readonly bestFitness: number;
  readonly meanFitness: number;
  readonly championWinRate: number;
  readonly championAvgMargin: number;
  readonly hardSeedCount: number;
  readonly screenAttempts: number;
  readonly screenPassed: number;
  readonly screenFallbacks: number;
  readonly elapsedSec: number;
  readonly rssMb: number;
}

export interface V5LeagueOptions {
  readonly outDir: string;
  readonly startGenomes: readonly GenomeV5[];
  /** v3 genome 路径（champion 或裸 params）；用于训练/选择。 */
  readonly opponents: readonly string[];
  /** 验收对手；缺省等于训练对手。 */
  readonly validationOpponents?: readonly string[];
  readonly population?: number;
  readonly gamesPerGenome?: number;
  readonly generations?: number;
  readonly trainSeedBase?: number;
  readonly seedStride?: number;
  readonly validationSeedBase?: number;
  readonly validationGames?: number;
  readonly eliteCount?: number;
  readonly tournamentSize?: number;
  readonly sigmaScale?: number;
  readonly groups?: readonly GeneGroup[];
  readonly maxSteps?: number;
  readonly minWinRate?: number;
  readonly fitnessMode?: V5FitnessMode;
  /** 0 = 关闭代表对局预筛。 */
  readonly hardSeedCount?: number;
  /** 每个槽位最多尝试多少个突变，超过后取终局得分提升最大的候选兜底。 */
  readonly hardSeedAttempts?: number;
  readonly onProgress?: (progress: V5LeagueProgress) => void;
}

export interface V5LeagueResult {
  readonly champion: GenomeV5;
  readonly baseline: GenomeV5;
  readonly validation: GenomeScore;
  readonly baselineValidation: GenomeScore;
  readonly seriesChecks: readonly SeriesCheck[];
  readonly accepted: boolean;
  readonly outDir: string;
  readonly generation: number;
  readonly hardSeedBank: readonly HardSeed[];
}

export interface V5GameResult {
  readonly seed: string;
  readonly opponent: string;
  readonly focusSeat: 0 | 1;
  readonly won: boolean;
  readonly draw: boolean;
  readonly margin: number;
  readonly failed: boolean;
}

export interface HardSeed {
  readonly seed: string;
  readonly opponent: string;
  readonly focusSeat: 0 | 1;
  readonly margin: number;
  readonly kind: 'loss' | 'draw' | 'win';
  /** 当轮种群中已经赢下这局的另一个 genome（如果有）。 */
  readonly winnableBy?: string;
}

interface ScreenResult {
  readonly ok: boolean;
  readonly wins: number;
  readonly total: number;
  /** 代表对局上的终局得分差（子代 - 突变前）。 */
  readonly delta?: number;
}

interface EvalTotals {
  readonly games: number;
  readonly wins: number;
  readonly losses: number;
  readonly draws: number;
  readonly failures: number;
  readonly marginSum: number;
  readonly byOpponent: Readonly<Record<string, { games: number; wins: number; losses: number; draws: number; failures: number }>>;
}

interface ScreenStats {
  attempts: number;
  passed: number;
  failed: number;
  fallbacks: number;
}

export const ALL_V5_GROUPS: readonly GeneGroup[] = Object.freeze(
  GENE_GROUP_SPECS.map((group) => group.id),
);

function fail(message: string): never {
  throw new AppError('ERR_CONFIG', message);
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function pathOf(specKey: string, group: GeneGroup): string {
  const baseGroups: ReadonlySet<GeneGroup> = new Set<GeneGroup>([
    'weights',
    'actions',
    'dice',
    'cards.value',
    'cards.activation',
    'elements',
    'thresholds',
  ]);
  return baseGroups.has(group) ? `base.${specKey}` : specKey;
}

function isIntegerGene(key: string): boolean {
  return key === 'thresholds.saveEnergyMonth' || key === 'thresholds.saveEnergyReserve';
}

function getAt(root: Record<string, unknown>, path: string): number {
  let current: unknown = root;
  for (const key of path.split('.')) {
    if (typeof current !== 'object' || current === null) fail(`基因路径不存在：${path}`);
    current = (current as Record<string, unknown>)[key];
  }
  if (typeof current !== 'number' || !Number.isFinite(current)) fail(`基因不是数字：${path}`);
  return current;
}

function setAt(root: Record<string, unknown>, path: string, value: number): void {
  const keys = path.split('.');
  let current: Record<string, unknown> = root;
  for (let index = 0; index < keys.length - 1; index += 1) {
    const key = keys[index];
    if (key === undefined) fail(`基因路径非法：${path}`);
    const next = current[key];
    if (typeof next !== 'object' || next === null) fail(`基因路径不存在：${path}`);
    current = next as Record<string, unknown>;
  }
  const last = keys[keys.length - 1];
  if (last === undefined) fail(`基因路径非法：${path}`);
  current[last] = value;
}

export function mutateGenomeV5(
  input: GenomeV5,
  groups: readonly GeneGroup[],
  rng: Rng,
  sigmaScale = 1,
): GenomeV5 {
  const root = canonicalGenomeV5Object(input.params);
  const active = new Set(groups);
  for (const spec of GENE_SPECS) {
    if (!active.has(spec.group)) continue;
    if (rng.next() >= spec.mutationProbability) continue;
    const path = pathOf(spec.key, spec.group);
    const current = getAt(root, path);
    if (isIntegerGene(spec.key)) {
      // 整数阈值：±1 步长；旧 v3 的三角 delta < 0.5 会被四舍五入回原值。
      const next = clamp(current + (rng.next() < 0.5 ? -1 : 1), spec.min, spec.max);
      setAt(root, path, Math.round(next));
      continue;
    }
    const delta = (rng.next() + rng.next() - 1) * spec.mutationSigma * sigmaScale;
    const next = clamp(current + delta, spec.min, spec.max);
    setAt(root, path, Math.round(next * 10_000) / 10_000);
  }
  return makeGenomeV5(root);
}

/**
 * 只改一个基因。按 GENE_SPECS 的 mutationProbability 加权选择基因，
 * 使用该基因自己的 sigma / 边界；整数阈值用 ±1。
 * 若一次改动被取整/边界夹回原值，则换一个基因/重试，保证实际发生一次改变。
 */
export function mutateOneGeneV5(
  input: GenomeV5,
  groups: readonly GeneGroup[],
  rng: Rng,
  sigmaScale = 1,
): GenomeV5 {
  const root = canonicalGenomeV5Object(input.params);
  const active = new Set(groups);
  const eligible = GENE_SPECS.filter((spec) => active.has(spec.group));
  if (eligible.length === 0) return input;
  const totalWeight = eligible.reduce((sum, spec) => sum + spec.mutationProbability, 0);
  if (totalWeight <= 0) return input;
  for (let attempt = 0; attempt < 40; attempt += 1) {
    let roll = rng.next() * totalWeight;
    let chosen = eligible[eligible.length - 1]!;
    for (const spec of eligible) {
      roll -= spec.mutationProbability;
      if (roll <= 0) {
        chosen = spec;
        break;
      }
    }
    const path = pathOf(chosen.key, chosen.group);
    const current = getAt(root, path);
    let next: number;
    if (isIntegerGene(chosen.key)) {
      next = Math.round(clamp(current + (rng.next() < 0.5 ? -1 : 1), chosen.min, chosen.max));
    } else {
      const delta = (rng.next() + rng.next() - 1) * chosen.mutationSigma * sigmaScale;
      next = Math.round(clamp(current + delta, chosen.min, chosen.max) * 10_000) / 10_000;
    }
    if (next === current) continue;
    setAt(root, path, next);
    return makeGenomeV5(root);
  }
  return input;
}

export function crossoverGenomeV5(
  left: GenomeV5,
  right: GenomeV5,
  groups: readonly GeneGroup[],
  rng: Rng,
): GenomeV5 {
  const root = canonicalGenomeV5Object(left.params);
  const other = canonicalGenomeV5Object(right.params);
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
  return makeGenomeV5(root);
}

export function initialPopulationV5(
  seeds: readonly GenomeV5[],
  size: number,
  groups: readonly GeneGroup[],
  rng: Rng,
  sigmaScale = 1,
): GenomeV5[] {
  const unique = [...new Map(seeds.map((genome) => [genome.id, genome])).values()];
  if (unique.length === 0) fail('v5 初始种群至少需要一个 seed');
  if (size < 1) fail('population 必须 >= 1');
  const seen = new Set(unique.map((genome) => genome.id));
  const population = [...unique].slice(0, size);
  let guard = 0;
  let index = 0;
  while (population.length < size && guard < size * 40) {
    const base = unique[index % unique.length]!;
    index += 1;
    guard += 1;
    const child = mutateOneGeneV5(base, groups, rng, sigmaScale);
    if (seen.has(child.id)) continue;
    seen.add(child.id);
    population.push(child);
  }
  while (population.length < size) {
    const base = unique[index % unique.length]!;
    index += 1;
    population.push(mutateOneGeneV5(base, groups, rng, sigmaScale * 2));
  }
  return population;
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

function smoothness(params: GenomeV5Params): number {
  let sum = 0;
  let count = 0;
  for (const id of CARD_IDS) {
    const vector = params.cardTime[id];
    if (!vector) continue;
    for (let season = 1; season < vector.length; season += 1) {
      const diff = (vector[season] ?? 0) - (vector[season - 1] ?? 0);
      sum += diff * diff;
      count += 1;
    }
  }
  return count === 0 ? 0 : sum / count;
}

export function regularizationPenaltyV5(params: GenomeV5Params, reg: V3Regularization): number {
  const timeValues: number[] = [];
  for (const id of CARD_IDS) for (const value of params.cardTime[id] ?? []) timeValues.push(value);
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
    for (const side of MACRO_SIDES) {
      for (const feature of MACRO_FEATURES) macroValues.push(entry[side][feature]);
    }
  }
  return (
    reg.lambdaTime * meanSquare(timeValues) +
    reg.lambdaSmooth * smoothness(params) +
    reg.lambdaMacro * meanSquare(macroValues) +
    reg.lambdaPair * meanSquare(pairValues)
  );
}

export function fitnessOfV5(
  score: GenomeScore,
  params: GenomeV5Params,
  reg: V3Regularization,
  mode: V5FitnessMode = 'average',
): number {
  const penalty = regularizationPenaltyV5(params, reg);
  if (mode === 'average') return score.winRate + score.avgMargin * 0.005 - penalty;
  const rates = Object.values(score.byOpponent).map((entry) => entry.winRate);
  const worst = rates.length > 0 ? Math.min(...rates) : score.winRate;
  return worst + score.avgMargin * 0.005 - penalty;
}

function evalTotalsOf(score: GenomeScore): EvalTotals {
  const byOpponent: Record<string, { games: number; wins: number; losses: number; draws: number; failures: number }> = {};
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
  const byOpponent: Record<string, { games: number; wins: number; losses: number; draws: number; failures: number }> = {};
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
  const byOpponent: Record<string, GenomeScore['byOpponent'][string]> = {};
  for (const [name, entry] of Object.entries(totals.byOpponent)) {
    byOpponent[name] = { ...entry, winRate: entry.games === 0 ? 0 : entry.wins / entry.games };
  }
  const winRate = totals.games === 0 ? 0 : totals.wins / totals.games;
  const avgMargin = totals.games === 0 ? 0 : totals.marginSum / totals.games;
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

function loadV3Genome(path: string): GenomeV3 {
  if (!existsSync(path)) fail(`对手 genome 不存在：${path}`);
  const raw = JSON.parse(readFileSync(path, 'utf8')) as { params?: unknown };
  return makeGenomeV3(raw.params ?? raw);
}

export function loadV5Genome(path: string): GenomeV5 {
  if (!existsSync(path)) fail(`v5 genome 不存在：${path}`);
  const raw = JSON.parse(readFileSync(path, 'utf8')) as { params?: unknown };
  return makeGenomeV5(raw.params ?? raw);
}

function uniqueOpponents(paths: readonly string[]): { spec: OpponentSpec; id: string }[] {
  if (paths.length === 0) fail('至少需要一个对手 genome');
  const seen = new Set<string>();
  return paths.map((path) => {
    const genome = loadV3Genome(path);
    if (seen.has(genome.id)) fail(`对手 genome 重复：${genome.id}`);
    seen.add(genome.id);
    return { id: genome.id, spec: { name: genome.id, policy: new HeuristicPolicyV3(genome.params) } };
  });
}

function writeJsonAtomic(path: string, value: unknown): void {
  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.tmp-${process.pid}`;
  writeFileSync(tmp, `${JSON.stringify(value, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 });
  renameSync(tmp, path);
}

function appendJsonl(path: string, value: unknown): void {
  mkdirSync(dirname(path), { recursive: true });
  appendFileSync(path, `${JSON.stringify(value)}\n`, { encoding: 'utf8' });
}

function rssMb(): number {
  return Math.round(process.memoryUsage().rss / 1024 / 1024);
}

export function playGamesV5(
  genome: GenomeV5,
  opponents: readonly OpponentSpec[],
  games: number,
  seedBase: number,
  maxSteps: number,
): V5GameResult[] {
  const pairs = Math.ceil(games / (2 * opponents.length));
  const policy = new HeuristicPolicyV5(genome.params);
  const results: V5GameResult[] = [];
  for (let pair = 0; pair < pairs; pair += 1) {
    for (const opponent of opponents) {
      for (const focusSeat of [0, 1] as const) {
        const seed = String(seedBase + pair);
        try {
          const result = runA2Game({
            seed,
            policy,
            opponent: opponent.policy,
            focusSeat,
            maxSteps,
            computeHashes: false,
          });
          const myScore = result.scores[focusSeat] ?? 0;
          const theirScore = result.scores[1 - focusSeat] ?? 0;
          results.push({
            seed,
            opponent: opponent.name,
            focusSeat,
            won: result.winner === focusSeat,
            draw: result.draw,
            margin: myScore - theirScore,
            failed: false,
          });
        } catch (error) {
          if (error instanceof AppError && error.code === 'ERR_STEP_LIMIT') {
            results.push({
              seed,
              opponent: opponent.name,
              focusSeat,
              won: false,
              draw: false,
              margin: -200,
              failed: true,
            });
          } else {
            throw error;
          }
        }
      }
    }
  }
  return results;
}

export function selectHardSeeds(results: readonly V5GameResult[], count: number): HardSeed[] {
  if (count <= 0) return [];
  const usable = results.filter((result) => !result.failed);
  const losses = usable
    .filter((result) => !result.won && !result.draw)
    .map((result) => ({
      seed: result.seed,
      opponent: result.opponent,
      focusSeat: result.focusSeat,
      margin: result.margin,
      kind: 'loss' as const,
    }));
  const draws = usable
    .filter((result) => !result.won && result.draw)
    .map((result) => ({
      seed: result.seed,
      opponent: result.opponent,
      focusSeat: result.focusSeat,
      margin: result.margin,
      kind: 'draw' as const,
    }));
  const wins = usable
    .filter((result) => result.won)
    .map((result) => ({
      seed: result.seed,
      opponent: result.opponent,
      focusSeat: result.focusSeat,
      margin: result.margin,
      kind: 'win' as const,
    }));

  const selected: HardSeed[] = [];
  const addStratified = (pool: readonly HardSeed[], closestFirst: boolean): void => {
    if (selected.length >= count) return;
    const byGroup = new Map<string, HardSeed[]>();
    for (const entry of pool) {
      const key = `${entry.opponent}:${entry.focusSeat}`;
      const list = byGroup.get(key) ?? [];
      list.push(entry);
      byGroup.set(key, list);
    }
    for (const list of byGroup.values()) {
      list.sort((left, right) => (closestFirst ? right.margin - left.margin : left.margin - right.margin));
    }
    const groupKeys = [...byGroup.keys()].sort((left, right) => {
      const a = byGroup.get(left)![0]!.margin;
      const b = byGroup.get(right)![0]!.margin;
      return closestFirst ? b - a : a - b;
    });
    let index = 0;
    while (selected.length < count) {
      let added = false;
      for (const key of groupKeys) {
        const entry = byGroup.get(key)?.[index];
        if (entry) {
          selected.push(entry);
          added = true;
          if (selected.length >= count) break;
        }
      }
      if (!added) break;
      index += 1;
    }
  };
  // 先真正的败局（优先分差最小的），不够再放宽到和局、再到最接近的胜局。
  addStratified(losses, true);
  addStratified(draws, false);
  addStratified(wins, false);
  return selected;
}

function gameKey(result: Pick<V5GameResult, 'seed' | 'opponent' | 'focusSeat'>): string {
  return `${result.seed}|${result.opponent}|${result.focusSeat}`;
}

export function scoreFromGames(results: readonly V5GameResult[]): GenomeScore {
  const byOpponent: Record<string, { games: number; wins: number; losses: number; draws: number; failures: number }> = {};
  let wins = 0;
  let losses = 0;
  let draws = 0;
  let failures = 0;
  let marginSum = 0;
  for (const result of results) {
    const bucket = byOpponent[result.opponent] ?? { games: 0, wins: 0, losses: 0, draws: 0, failures: 0 };
    byOpponent[result.opponent] = bucket;
    bucket.games += 1;
    if (result.won) {
      bucket.wins += 1;
      wins += 1;
    } else if (result.failed) {
      bucket.failures += 1;
      bucket.losses += 1;
      failures += 1;
      losses += 1;
    } else if (result.draw) {
      bucket.draws += 1;
      draws += 1;
    } else {
      bucket.losses += 1;
      losses += 1;
    }
    marginSum += result.margin;
  }
  const games = results.length;
  const winRate = games === 0 ? 0 : wins / games;
  const avgMargin = games === 0 ? 0 : marginSum / games;
  const byOpponentWithRate: Record<string, GenomeScore['byOpponent'][string]> = {};
  for (const [name, entry] of Object.entries(byOpponent)) {
    byOpponentWithRate[name] = {
      ...entry,
      winRate: entry.games === 0 ? 0 : entry.wins / entry.games,
    };
  }
  return {
    games,
    wins,
    losses,
    draws,
    failures,
    winRate,
    avgMargin,
    byOpponent: byOpponentWithRate,
    fitness: winRate + avgMargin * 0.005,
  };
}

export interface OtherGenomeResults {
  readonly id: string;
  readonly rank: number;
  readonly results: readonly V5GameResult[];
}

/**
 * 每轮的代表对局：
 * 1. 必须是当前 champion 当轮的真正败局；
 * 2. 优先挑当轮其他 genome 已经赢过的那些（按对方排名从高到低、再按分差从小到大）；
 * 3. 不够再用 champion 的其他败局/和局/最接近胜局补齐。
 *
 * 第 2 条是必要的可行性条件：若要求“任何突变都必须赢下 champion 的全部随机败局”，
 * 实测通过率接近 0；只保留“当前种群已证明可赢”的败局，才能让严格预筛有非零通过率。
 */
export function selectRepresentativeSeeds(
  championResults: readonly V5GameResult[],
  others: readonly OtherGenomeResults[],
  count: number,
): HardSeed[] {
  if (count <= 0) return [];
  const winnerByKey = new Map<string, { rank: number; id: string }>();
  for (const other of others) {
    for (const result of other.results) {
      if (!result.won || result.failed) continue;
      const key = gameKey(result);
      const previous = winnerByKey.get(key);
      if (!previous || other.rank < previous.rank) {
        winnerByKey.set(key, { rank: other.rank, id: other.id });
      }
    }
  }
  const winnable = championResults
    .filter((result) => !result.failed && !result.won && !result.draw)
    .map((result) => ({ result, winner: winnerByKey.get(gameKey(result)) }))
    .filter((entry): entry is { result: V5GameResult; winner: { rank: number; id: string } } => entry.winner !== undefined)
    .sort((left, right) => {
      if (left.winner.rank !== right.winner.rank) return left.winner.rank - right.winner.rank;
      return right.result.margin - left.result.margin;
    });

  const selected: HardSeed[] = winnable.slice(0, count).map((entry) => ({
    seed: entry.result.seed,
    opponent: entry.result.opponent,
    focusSeat: entry.result.focusSeat,
    margin: entry.result.margin,
    kind: 'loss' as const,
    winnableBy: entry.winner.id,
  }));
  if (selected.length < count) {
    const fallback = selectHardSeeds(championResults, count);
    for (const entry of fallback) {
      if (selected.length >= count) break;
      if (selected.some((item) => item.seed === entry.seed && item.opponent === entry.opponent && item.focusSeat === entry.focusSeat)) {
        continue;
      }
      selected.push(entry);
    }
  }
  return selected;
}

/** 旧的“代表对局全部赢下”筛选；保留作对照，当前 runV5League 使用得分提升门。 */
export function screenAgainstSeeds(
  genome: GenomeV5,
  bank: readonly HardSeed[],
  opponentByName: ReadonlyMap<string, OpponentSpec>,
  maxSteps: number,
): ScreenResult {
  if (bank.length === 0) return { ok: true, wins: 0, total: 0 };
  const policy = new HeuristicPolicyV5(genome.params);
  let wins = 0;
  for (const entry of bank) {
    const opponent = opponentByName.get(entry.opponent);
    if (!opponent) fail(`代表对局对手缺失：${entry.opponent}`);
    try {
      const result = runA2Game({
        seed: entry.seed,
        policy,
        opponent: opponent.policy,
        focusSeat: entry.focusSeat,
        maxSteps,
        computeHashes: false,
      });
      if (result.winner === entry.focusSeat) wins += 1;
    } catch (error) {
      if (!(error instanceof AppError && error.code === 'ERR_STEP_LIMIT')) throw error;
    }
  }
  return { ok: wins === bank.length, wins, total: bank.length };
}

export interface BankScore {
  readonly score: number;
  readonly wins: number;
  readonly total: number;
  readonly failures: number;
}

/** 在一组代表对局上跑 genome，返回“自己的终局得分之和”与胜局数。 */
export function scoreOnBank(
  genome: GenomeV5,
  bank: readonly HardSeed[],
  opponentByName: ReadonlyMap<string, OpponentSpec>,
  maxSteps: number,
): BankScore {
  if (bank.length === 0) return { score: 0, wins: 0, total: 0, failures: 0 };
  const policy = new HeuristicPolicyV5(genome.params);
  let score = 0;
  let wins = 0;
  let failures = 0;
  for (const entry of bank) {
    const opponent = opponentByName.get(entry.opponent);
    if (!opponent) fail(`代表对局对手缺失：${entry.opponent}`);
    try {
      const result = runA2Game({
        seed: entry.seed,
        policy,
        opponent: opponent.policy,
        focusSeat: entry.focusSeat,
        maxSteps,
        computeHashes: false,
      });
      score += result.scores[entry.focusSeat] ?? 0;
      if (result.winner === entry.focusSeat) wins += 1;
    } catch (error) {
      if (error instanceof AppError && error.code === 'ERR_STEP_LIMIT') {
        failures += 1;
      } else {
        throw error;
      }
    }
  }
  return { score, wins, total: bank.length, failures };
}

function tournament(
  sorted: readonly V5ScoredGenome[],
  rng: Rng,
  size: number,
): V5ScoredGenome {
  let best = sorted[rng.int(sorted.length)]!;
  for (let index = 1; index < size; index += 1) {
    const contender = sorted[rng.int(sorted.length)]!;
    if (contender.fitness > best.fitness) best = contender;
  }
  return best;
}

function withScreen(
  scored: readonly V5ScoredGenome[],
  size: number,
  groups: readonly GeneGroup[],
  rng: Rng,
  eliteCount: number,
  tournamentSize: number,
  sigmaScale: number,
  screen: ((preMutation: GenomeV5) => (candidate: GenomeV5) => ScreenResult) | undefined,
  attempts: number,
): { population: GenomeV5[]; stats: ScreenStats } {
  const elites = scored.slice(0, Math.min(eliteCount, size)).map((entry) => entry.genome);
  const population = [...elites];
  const seen = new Set(population.map((genome) => genome.id));
  const stats: ScreenStats = { attempts: 0, passed: 0, failed: 0, fallbacks: 0 };
  let guard = 0;
  while (population.length < size && guard < size * 20) {
    guard += 1;
    const parent = tournament(scored, rng, tournamentSize).genome;
    if (!screen) {
      const child = mutateOneGeneV5(parent, groups, rng, sigmaScale);
      if (child.id === parent.id || seen.has(child.id)) continue;
      seen.add(child.id);
      population.push(child);
      continue;
    }
    // “突变前”就是被选中的父本；没有 crossover。
    const check = screen(parent);
    let bestFailed: { genome: GenomeV5; metric: number } | null = null;
    let accepted = false;
    for (let attempt = 0; attempt < attempts; attempt += 1) {
      const candidate = mutateOneGeneV5(parent, groups, rng, sigmaScale);
      if (candidate.id === parent.id || seen.has(candidate.id)) continue;
      stats.attempts += 1;
      const result = check(candidate);
      if (result.ok) {
        stats.passed += 1;
        seen.add(candidate.id);
        population.push(candidate);
        accepted = true;
        break;
      }
      stats.failed += 1;
      const metric = result.delta ?? result.wins;
      if (bestFailed === null || metric > bestFailed.metric) bestFailed = { genome: candidate, metric };
    }
    if (accepted) continue;
    if (bestFailed) {
      stats.fallbacks += 1;
      seen.add(bestFailed.genome.id);
      population.push(bestFailed.genome);
    }
  }
  let fallbackGuard = 0;
  while (population.length < size && fallbackGuard < size * 100) {
    fallbackGuard += 1;
    const base = elites.length > 0 ? elites[population.length % elites.length]! : scored[0]!.genome;
    const child = mutateOneGeneV5(base, groups, rng, sigmaScale * 2);
    if (seen.has(child.id)) continue;
    seen.add(child.id);
    population.push(child);
  }
  return { population, stats };
}

function emptyEvalTotals(): EvalTotals {
  return { games: 0, wins: 0, losses: 0, draws: 0, failures: 0, marginSum: 0, byOpponent: {} };
}

function validated(
  genome: GenomeV5,
  opponents: readonly OpponentSpec[],
  games: number,
  seedBase: number,
  maxSteps: number,
): GenomeScore {
  return evaluateGenomeV5(genome, {
    games,
    seedBase,
    maxSteps,
    opponents,
    computeHashes: false,
  });
}

export function runV5League(options: V5LeagueOptions): V5LeagueResult {
  const outDir = resolve(options.outDir);
  const populationSize = options.population ?? 16;
  const gamesPerGenome = options.gamesPerGenome ?? 240;
  const generations = options.generations ?? 5;
  const trainSeedBase = options.trainSeedBase ?? 11_000_000;
  const seedStride = options.seedStride ?? Math.max(100, Math.ceil(gamesPerGenome / 2));
  const validationSeedBase = options.validationSeedBase ?? 12_000_000;
  const validationGames = options.validationGames ?? 600;
  const maxSteps = options.maxSteps ?? 1000;
  const eliteCount = options.eliteCount ?? 4;
  const tournamentSize = options.tournamentSize ?? 3;
  const sigmaScale = options.sigmaScale ?? 1;
  const groups = options.groups ?? ALL_V5_GROUPS;
  const minWinRate = options.minWinRate ?? 0.53;
  const fitnessMode = options.fitnessMode ?? 'series-min';
  const hardSeedCount = options.hardSeedCount ?? 3;
  const hardSeedAttempts = options.hardSeedAttempts ?? 80;
  const reg = DEFAULT_REGULARIZATION;
  if (options.startGenomes.length === 0) fail('至少需要一个 start genome');
  if (populationSize < options.startGenomes.length) fail('population 不能小于 start genome 数量');
  if (trainSeedBase + generations * seedStride >= validationSeedBase) fail('训练 seed 与验证 seedBase 重叠');

  const opponents = uniqueOpponents(options.opponents);
  const validationOpponents = uniqueOpponents(options.validationOpponents ?? options.opponents);
  const opponentSpecs = opponents.map((entry) => entry.spec);
  const validationSpecs = validationOpponents.map((entry) => entry.spec);
  const opponentByName = new Map(opponentSpecs.map((spec) => [spec.name, spec]));
  mkdirSync(outDir, { recursive: true });

  const startedAt = performance.now();
  // 起点 B：两个 dice 起点都进初始种群；其余拷贝全部按当前 schema5 参数。
  const starts = options.startGenomes;
  const baselineScores = starts.map((genome) =>
    validated(genome, validationSpecs, validationGames, validationSeedBase, maxSteps),
  );
  let baselineIndex = 0;
  for (let index = 1; index < baselineScores.length; index += 1) {
    if ((baselineScores[index]?.winRate ?? 0) > (baselineScores[baselineIndex]?.winRate ?? 0)) baselineIndex = index;
  }
  const baseline = starts[baselineIndex]!;
  const baselineValidation = baselineScores[baselineIndex]!;

  let population = initialPopulationV5(
    starts,
    populationSize,
    groups,
    createRng(`evolve-v5:init:${trainSeedBase}:${starts.map((genome) => genome.id).join(':')}`),
    sigmaScale,
  );
  let evalHistory: Record<string, EvalTotals> = {};
  let hardSeedBank: HardSeed[] = [];
  let lastScored: V5ScoredGenome[] = [];
  let lastGeneration = 0;

  for (let generation = 0; generation < generations; generation += 1) {
    const seedBase = trainSeedBase + generation * seedStride;
    const freshScores = new Map<string, GenomeScore>();
    const resultsByGenome = new Map<string, V5GameResult[]>();
    const scored: V5ScoredGenome[] = [];
    for (const genome of population) {
      const gameResults = playGamesV5(genome, opponentSpecs, gamesPerGenome, seedBase, maxSteps);
      resultsByGenome.set(genome.id, gameResults);
      const score = scoreFromGames(gameResults);
      freshScores.set(genome.id, score);
      const previous = evalHistory[genome.id];
      const totals = previous ? mergeEvalTotals(previous, evalTotalsOf(score)) : evalTotalsOf(score);
      evalHistory[genome.id] = totals;
      const effective = scoreOfEvalTotals(totals);
      scored.push({
        genome,
        score: effective,
        fitness: fitnessOfV5(effective, genome.params, reg, fitnessMode),
      });
    }
    scored.sort((left, right) => right.fitness - left.fitness);
    const champion = scored[0]!;
    lastScored = scored;
    lastGeneration = generation;
    const freshChampion = freshScores.get(champion.genome.id)!;
    writeJsonAtomic(resolve(outDir, 'champions', `generation-${generation}.json`), {
      generation,
      seedBase,
      id: champion.genome.id,
      params: champion.genome.params,
      freshScore: freshChampion,
      effectiveScore: champion.score,
      fitness: champion.fitness,
    });

    const championGames = resultsByGenome.get(champion.genome.id)!;
    const otherResults: OtherGenomeResults[] = scored.slice(1).map((entry, index) => ({
      id: entry.genome.id,
      rank: index + 1,
      results: resultsByGenome.get(entry.genome.id)!,
    }));
    const nextBank = selectRepresentativeSeeds(championGames, otherResults, hardSeedCount);
    appendJsonl(resolve(outDir, 'hard-seeds.jsonl'), {
      event: 'bank',
      generation,
      seedBase,
      champion: champion.genome.id,
      seeds: nextBank,
    });

    let stats: ScreenStats = { attempts: 0, passed: 0, failed: 0, fallbacks: 0 };
    if (generation + 1 < generations) {
      const screen = hardSeedCount > 0 && nextBank.length > 0
        ? (preMutation: GenomeV5) => {
            const baseline = scoreOnBank(preMutation, nextBank, opponentByName, maxSteps);
            return (candidate: GenomeV5): ScreenResult => {
              const result = scoreOnBank(candidate, nextBank, opponentByName, maxSteps);
              const delta = result.score - baseline.score;
              return {
                ok: result.failures === 0 && delta > 0,
                wins: result.wins,
                total: nextBank.length,
                delta,
              };
            };
          }
        : undefined;
      const next = withScreen(
        scored,
        populationSize,
        groups,
        createRng(`evolve-v5:${trainSeedBase}:${generation}`),
        eliteCount,
        tournamentSize,
        sigmaScale,
        screen,
        hardSeedAttempts,
      );
      population = next.population;
      stats = next.stats;
      const kept = new Set(population.map((genome) => genome.id));
      evalHistory = Object.fromEntries(Object.entries(evalHistory).filter(([id]) => kept.has(id)));
    }
    hardSeedBank = nextBank;
    const meanFitness = scored.reduce((sum, entry) => sum + entry.fitness, 0) / scored.length;
    const progress: V5LeagueProgress = {
      generation: generation + 1,
      totalGenerations: generations,
      bestFitness: champion.fitness,
      meanFitness,
      championWinRate: freshChampion.winRate,
      championAvgMargin: freshChampion.avgMargin,
      hardSeedCount: nextBank.length,
      screenAttempts: stats.attempts,
      screenPassed: stats.passed,
      screenFallbacks: stats.fallbacks,
      elapsedSec: Math.round((performance.now() - startedAt) / 1000),
      rssMb: rssMb(),
    };
    appendJsonl(resolve(outDir, 'metrics.jsonl'), {
      event: 'generation',
      seedBase,
      champion: champion.genome.id,
      freshScore: freshChampion,
      screenFailed: stats.failed,
      ...progress,
    });
    options.onProgress?.(progress);
  }

  const champion = lastScored[0]!.genome;
  const validation = validated(champion, validationSpecs, validationGames, validationSeedBase, maxSteps);
  const validationIds = validationOpponents.map((entry) => entry.id);
  const seriesChecks = seriesChecksOf(validation, validationIds, minWinRate);
  const accepted =
    seriesChecks.every((check) => check.passed) &&
    validation.winRate >= minWinRate &&
    validation.winRate > baselineValidation.winRate;

  writeJsonAtomic(resolve(outDir, 'best.json'), {
    id: champion.id,
    note: 'final generation best (candidate, not necessarily accepted)',
    params: champion.params,
    validation,
  });
  writeJsonAtomic(resolve(outDir, 'summary.json'), {
    schema: 1,
    generation: lastGeneration + 1,
    accepted,
    baselineId: baseline.id,
    baselineValidation,
    candidateId: champion.id,
    candidateValidation: validation,
    seriesChecks,
    hardSeedBank,
    config: {
      population: populationSize,
      gamesPerGenome,
      generations,
      trainSeedBase,
      seedStride,
      validationSeedBase,
      validationGames,
      eliteCount,
      tournamentSize,
      sigmaScale,
      groups,
      minWinRate,
      fitnessMode,
      hardSeedCount,
      hardSeedAttempts,
      opponents: opponents.map((entry) => entry.id),
      validationOpponents: validationIds,
    },
    elapsedSec: Math.round((performance.now() - startedAt) / 1000),
  });
  writeJsonAtomic(resolve(outDir, 'champion.json'), {
    id: accepted ? champion.id : baseline.id,
    accepted,
    params: accepted ? champion.params : baseline.params,
    validation: accepted ? validation : baselineValidation,
  });
  return {
    champion,
    baseline,
    validation,
    baselineValidation,
    seriesChecks,
    accepted,
    outDir,
    generation: lastGeneration + 1,
    hardSeedBank,
  };
}

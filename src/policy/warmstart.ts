/**
 * Genome v3 Stage 0 warm start。
 *
 * 用 heuristic-v1 对 random/greedy 跑训练 seed，统计“牌 × 季节”的最终分差，
 * 用 shrink 估计 cardTime / timeBias。macro/pair 保持 0（设计文档的可选 SVD
 * 初始化留到后续），base 牌残差也不动，避免在 Stage A 前引入未经验证的偏差。
 *
 * 统计单位是“一局 × 一个玩家 × 一张牌 × 一个季节”；同一局同一季节重复看到
 * 同一张牌只计一次，避免长回合/反复查看把计数放大。
 */
import { CARD_IDS, SEASON_COUNT, canonicalGenomeV3Object, defaultGenomeV3Params, makeGenomeV3, type GenomeV3 } from './schema3.js';
import { runA2Game } from '../engine/a2.js';
import { AppError } from '../errors.js';
import { cardKeyOf, seasonOfMonth } from './features-v3.js';
import { GreedyPolicy } from './greedy.js';
import { HeuristicPolicy } from './heuristic.js';
import { defaultParams } from './params.js';
import { RandomLegalPolicy } from './random.js';
import type { SeasonsCardView } from '@bgx/seasons/protocol/seasons';
import type { SeasonsPolicy } from './types.js';

const TRAIN_SEED_END = 100_000;
const CARD_TIME_SHRINK = 50;
const TIME_BIAS_SHRINK = 200;
const WARM_SCALE = 0.5;

export interface MarginObservation {
  readonly cardId: number;
  readonly season: number;
}

interface Cell {
  count: number;
  sum: number;
}

export interface WarmStartStats {
  readonly baseline: number;
  readonly totalObservations: number;
  readonly cardSeason: ReadonlyMap<string, Readonly<Cell>>;
  readonly card: ReadonlyMap<number, Readonly<Cell>>;
  readonly season: ReadonlyMap<number, Readonly<Cell>>;
}

export type WarmStartOpponentMode = 'mixed' | 'random' | 'greedy';

export interface WarmStartProgress {
  readonly games: number;
  readonly totalGames: number;
  readonly elapsedMs: number;
  readonly rssMb: number;
  readonly totalObservations: number;
}

export interface WarmStartOptions {
  readonly games: number;
  readonly seedBase: number;
  readonly opponentMode?: WarmStartOpponentMode;
  readonly maxSteps?: number;
  readonly progressEvery?: number;
  readonly onProgress?: (progress: WarmStartProgress) => void;
}

export interface WarmStartReport {
  readonly schema: 1;
  readonly id: string;
  readonly games: number;
  readonly seedBase: number;
  readonly opponentMode: WarmStartOpponentMode;
  readonly totalObservations: number;
  readonly baseline: number;
  readonly cardTimeNonzero: number;
  readonly cardTimeAbsMean: number;
  readonly timeBias: readonly number[];
  readonly seasonCounts: readonly number[];
}

export interface WarmStartResult {
  readonly genome: GenomeV3;
  readonly stats: WarmStartStats;
  readonly report: WarmStartReport;
}

function bump<K>(map: Map<K, Cell>, key: K, margin: number): void {
  const cell = map.get(key) ?? { count: 0, sum: 0 };
  cell.count += 1;
  cell.sum += margin;
  map.set(key, cell);
}

function mean(cell: Readonly<Cell> | undefined, fallback: number): number {
  return cell && cell.count > 0 ? cell.sum / cell.count : fallback;
}

function round4(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

/** shrink(x,n,k) = x * n / (n+k)，n=0 时返回 0。 */
export function shrink(value: number, count: number, k: number): number {
  if (count <= 0) return 0;
  return (value * count) / (count + k);
}

/** 只允许训练段 1..100000，且对局数必须为偶数（每个 seed 跑两个座位）。 */
export function assertTrainingSeedRange(seedBase: number, games: number): void {
  if (!Number.isInteger(seedBase) || seedBase < 1) {
    throw new AppError('ERR_CONFIG', `warm start seedBase 非法：${seedBase}`);
  }
  if (!Number.isInteger(games) || games < 2 || games % 2 !== 0) {
    throw new AppError('ERR_CONFIG', `warm start games 必须是 >=2 的偶数：${games}`);
  }
  const last = seedBase + games / 2 - 1;
  if (last > TRAIN_SEED_END) {
    throw new AppError('ERR_CONFIG', `warm start 只能使用训练 seed 1..${TRAIN_SEED_END}，请求到 ${last}`);
  }
}

export class WarmStartAccumulator {
  private readonly cardSeason = new Map<string, Cell>();
  private readonly card = new Map<number, Cell>();
  private readonly season = new Map<number, Cell>();
  private totalCount = 0;
  private totalSum = 0;

  addGame(observations: readonly MarginObservation[], margin: number): void {
    const seen = new Set<string>();
    for (const observation of observations) {
      const key = `${observation.cardId}:${observation.season}`;
      if (seen.has(key)) continue;
      seen.add(key);
      bump(this.cardSeason, key, margin);
      bump(this.card, observation.cardId, margin);
      bump(this.season, observation.season, margin);
      this.totalCount += 1;
      this.totalSum += margin;
    }
  }

  stats(): WarmStartStats {
    return {
      baseline: this.totalCount > 0 ? this.totalSum / this.totalCount : 0,
      totalObservations: this.totalCount,
      cardSeason: new Map(this.cardSeason),
      card: new Map(this.card),
      season: new Map(this.season),
    };
  }
}

/** 把统计量变成 cardTime / timeBias；macro/pair 和 base 牌残差保持 0。 */
export function buildWarmStartGenome(stats: WarmStartStats): GenomeV3 {
  const raw = canonicalGenomeV3Object(defaultGenomeV3Params());
  const cardTime = raw['cardTime'] as Record<string, number[]>;
  const timeBias = raw['timeBias'] as number[];
  const baseline = stats.baseline;

  for (const id of CARD_IDS) {
    const cardCell = stats.card.get(id);
    const cardMean = mean(cardCell, baseline);
    const vector = cardTime[String(id)];
    if (!vector) throw new Error(`warm start 缺少 cardTime ${id}`);
    for (let season = 0; season < SEASON_COUNT; season += 1) {
      const cell = stats.cardSeason.get(`${id}:${season}`);
      if (!cell || cell.count === 0) {
        vector[season] = 0;
        continue;
      }
      const seasonMean = mean(stats.season.get(season), baseline);
      const value = mean(cell, baseline) - cardMean - seasonMean + baseline;
      vector[season] = round4(shrink(value, cell.count, CARD_TIME_SHRINK) * WARM_SCALE);
    }
  }

  for (let season = 0; season < SEASON_COUNT; season += 1) {
    const cell = stats.season.get(season);
    const count = cell?.count ?? 0;
    timeBias[season] = round4(shrink(mean(cell, baseline) - baseline, count, TIME_BIAS_SHRINK) * WARM_SCALE);
  }

  return makeGenomeV3(raw);
}

function reportOf(genome: GenomeV3, stats: WarmStartStats, options: Required<Pick<WarmStartOptions, 'games' | 'seedBase'>> & {
  opponentMode: WarmStartOpponentMode;
}): WarmStartReport {
  let nonzero = 0;
  let absSum = 0;
  for (const id of CARD_IDS) {
    const vector = genome.params.cardTime[id];
    if (!vector) continue;
    for (const value of vector) {
      if (value !== 0) {
        nonzero += 1;
        absSum += Math.abs(value);
      }
    }
  }
  return {
    schema: 1,
    id: genome.id,
    games: options.games,
    seedBase: options.seedBase,
    opponentMode: options.opponentMode,
    totalObservations: stats.totalObservations,
    baseline: round4(stats.baseline),
    cardTimeNonzero: nonzero,
    cardTimeAbsMean: nonzero > 0 ? round4(absSum / nonzero) : 0,
    timeBias: genome.params.timeBias.map(round4),
    seasonCounts: Array.from({ length: SEASON_COUNT }, (_, season) => stats.season.get(season)?.count ?? 0),
  };
}

function opponentFor(mode: WarmStartOpponentMode, pair: number): SeasonsPolicy {
  if (mode === 'random') return new RandomLegalPolicy();
  if (mode === 'greedy') return new GreedyPolicy();
  return pair % 2 === 0 ? new RandomLegalPolicy() : new GreedyPolicy();
}

function collectCards(cards: readonly SeasonsCardView[] | null | undefined, season: number, add: (observation: MarginObservation) => void): void {
  for (const card of cards ?? []) add({ cardId: cardKeyOf(card), season });
}

export function runWarmStart(options: WarmStartOptions): WarmStartResult {
  const mode = options.opponentMode ?? 'mixed';
  assertTrainingSeedRange(options.seedBase, options.games);
  const pairs = options.games / 2;
  const accumulator = new WarmStartAccumulator();
  const heuristic = new HeuristicPolicy();
  const maxSteps = options.maxSteps ?? 5000;
  const progressEvery = Math.max(1, options.progressEvery ?? Math.ceil(options.games / 20));
  const startedAt = performance.now();
  let completed = 0;

  for (let pair = 0; pair < pairs; pair += 1) {
    const seed = String(options.seedBase + pair);
    const opponent = opponentFor(mode, pair);
    for (const focusSeat of [0, 1] as const) {
      const observations: MarginObservation[] = [];
      const seen = new Set<string>();
      const add = (observation: MarginObservation): void => {
        const key = `${observation.cardId}:${observation.season}`;
        if (seen.has(key)) return;
        seen.add(key);
        observations.push(observation);
      };
      const result = runA2Game({
        seed,
        policy: heuristic,
        params: defaultParams(),
        opponent,
        opponentParams: defaultParams(),
        focusSeat,
        maxSteps,
        onDecision: (trace) => {
          if (trace.actor !== focusSeat) return;
          const player = trace.view.players[focusSeat];
          if (!player) return;
          const season = seasonOfMonth(trace.view.month);
          collectCards(player.hand, season, add);
          collectCards(player.played, season, add);
        },
      });
      const margin = (result.scores[focusSeat] ?? 0) - (result.scores[1 - focusSeat] ?? 0);
      accumulator.addGame(observations, margin);
      completed += 1;
      if (options.onProgress && completed % progressEvery === 0) {
        options.onProgress({
          games: completed,
          totalGames: options.games,
          elapsedMs: performance.now() - startedAt,
          rssMb: Math.round(process.memoryUsage().rss / 1024 / 1024),
          totalObservations: accumulator.stats().totalObservations,
        });
      }
    }
  }

  const stats = accumulator.stats();
  const genome = buildWarmStartGenome(stats);
  return {
    genome,
    stats,
    report: reportOf(genome, stats, { games: options.games, seedBase: options.seedBase, opponentMode: mode }),
  };
}

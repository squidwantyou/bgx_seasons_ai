/**
 * Genome v4: planner genome.
 *
 * v4 is a new structure rather than a wider v3:
 *
 *   v4 params = { prior: GenomeV3Params, planner: PlannerParams }
 *
 * `prior` is the complete v3 action/value genome (the rollout policy and the
 * base scorer). `planner` controls the playout lookahead used at play
 * decisions. Keeping the prior nested means a v4 genome can be warm-started
 * from any v3 champion (`genomeV4FromV3`) and the prior genes stay in the v3
 * gene ledger / mutation bounds.
 */
import { createHash } from 'node:crypto';
import { AppError } from '../errors.js';
import {
  canonicalGenomeV3Object,
  defaultGenomeV3Params,
  normalizeGenomeV3,
  type GenomeV3,
  type GenomeV3Params,
} from './schema3.js';

export const GENOME_V4_SCHEMA = 4 as const;
export const GENOME_V4_POLICY = 'planner-v4' as const;

export interface PlannerParams {
  /** Max prior-top candidates to roll out; 0 = all candidates. */
  readonly candidateLimit: number;
  /** Skip search when the prior's top-2 score gap is greater than this. */
  readonly marginThreshold: number;
  /** Independent playouts per candidate, averaged before comparison. */
  readonly playouts: number;
  /** Only search at play decisions from this month (0 = from start). */
  readonly minMonth: number;
  /** Only search at play decisions up to this month (35 = to end). */
  readonly maxMonth: number;
}

export interface GenomeV4Params {
  readonly schema: typeof GENOME_V4_SCHEMA;
  readonly game: 'seasons';
  readonly players: 2;
  readonly policy: typeof GENOME_V4_POLICY;
  readonly cardPoolHash: string;
  readonly prior: GenomeV3Params;
  readonly planner: PlannerParams;
}

export interface GenomeV4 {
  readonly id: string;
  readonly params: GenomeV4Params;
}

export const DEFAULT_PLANNER: PlannerParams = Object.freeze({
  candidateLimit: 2,
  marginThreshold: 1000,
  playouts: 1,
  minMonth: 0,
  maxMonth: 35,
});

export const PLANNER_BOUNDS = {
  candidateLimit: { min: 0, max: 16 },
  marginThreshold: { min: 0, max: 1000 },
  playouts: { min: 1, max: 4 },
  minMonth: { min: 0, max: 35 },
  maxMonth: { min: 0, max: 35 },
} as const;

function fail(path: string, message: string): never {
  throw new AppError('ERR_CONFIG', `${path}: ${message}`);
}

function bounded(path: string, value: number, bounds: { min: number; max: number }): number {
  if (!Number.isFinite(value) || value < bounds.min || value > bounds.max) {
    fail(path, `值 ${value} 超出范围 [${bounds.min}, ${bounds.max}]`);
  }
  return value;
}

function integerIn(path: string, value: number, bounds: { min: number; max: number }): number {
  if (!Number.isInteger(value)) fail(path, `必须是整数（收到 ${value}）`);
  return bounded(path, value, bounds);
}

export function normalizePlanner(raw: unknown): PlannerParams {
  if (raw === undefined) return { ...DEFAULT_PLANNER };
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) fail('planner', '必须是对象');
  const record = raw as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    if (
      key !== 'candidateLimit' &&
      key !== 'marginThreshold' &&
      key !== 'playouts' &&
      key !== 'minMonth' &&
      key !== 'maxMonth'
    ) {
      fail(`planner.${key}`, '未知字段');
    }
  }
  return {
    candidateLimit: integerIn(
      'planner.candidateLimit',
      record.candidateLimit === undefined ? DEFAULT_PLANNER.candidateLimit : Number(record.candidateLimit),
      PLANNER_BOUNDS.candidateLimit,
    ),
    marginThreshold: bounded(
      'planner.marginThreshold',
      record.marginThreshold === undefined ? DEFAULT_PLANNER.marginThreshold : Number(record.marginThreshold),
      PLANNER_BOUNDS.marginThreshold,
    ),
    playouts: integerIn(
      'planner.playouts',
      record.playouts === undefined ? DEFAULT_PLANNER.playouts : Number(record.playouts),
      PLANNER_BOUNDS.playouts,
    ),
    minMonth: integerIn(
      'planner.minMonth',
      record.minMonth === undefined ? DEFAULT_PLANNER.minMonth : Number(record.minMonth),
      PLANNER_BOUNDS.minMonth,
    ),
    maxMonth: integerIn(
      'planner.maxMonth',
      record.maxMonth === undefined ? DEFAULT_PLANNER.maxMonth : Number(record.maxMonth),
      PLANNER_BOUNDS.maxMonth,
    ),
  };
}

export function defaultGenomeV4Params(): GenomeV4Params {
  const prior = defaultGenomeV3Params();
  return {
    schema: GENOME_V4_SCHEMA,
    game: 'seasons',
    players: 2,
    policy: GENOME_V4_POLICY,
    cardPoolHash: prior.cardPoolHash,
    prior,
    planner: { ...DEFAULT_PLANNER },
  };
}

function rawParams(input: unknown): Record<string, unknown> {
  if (typeof input !== 'object' || input === null || Array.isArray(input)) {
    fail('genome', '必须是对象');
  }
  const record = input as Record<string, unknown>;
  if ('params' in record && typeof record.params === 'object' && record.params !== null && !('prior' in record)) {
    return record.params as Record<string, unknown>;
  }
  return record;
}

export function normalizeGenomeV4(input: unknown): GenomeV4Params {
  const record = rawParams(input);
  if (record.schema !== undefined && record.schema !== GENOME_V4_SCHEMA) {
    fail('schema', `必须为 ${GENOME_V4_SCHEMA}`);
  }
  if (record.game !== undefined && record.game !== 'seasons') fail('game', '必须为 seasons');
  if (record.players !== undefined && record.players !== 2) fail('players', '必须为 2');
  if (record.policy !== undefined && record.policy !== GENOME_V4_POLICY) {
    fail('policy', `必须为 ${GENOME_V4_POLICY}`);
  }
  if (record.prior === undefined) fail('prior', '缺少 v3 prior genome');
  const prior = normalizeGenomeV3(record.prior);
  return {
    schema: GENOME_V4_SCHEMA,
    game: 'seasons',
    players: 2,
    policy: GENOME_V4_POLICY,
    cardPoolHash: prior.cardPoolHash,
    prior,
    planner: normalizePlanner(record.planner),
  };
}

export function canonicalPlanner(planner: PlannerParams): Record<string, number> {
  return {
    candidateLimit: planner.candidateLimit,
    marginThreshold: planner.marginThreshold,
    playouts: planner.playouts,
    minMonth: planner.minMonth,
    maxMonth: planner.maxMonth,
  };
}

export function canonicalGenomeV4Object(params: GenomeV4Params): Record<string, unknown> {
  return {
    schema: GENOME_V4_SCHEMA,
    game: 'seasons',
    players: 2,
    policy: GENOME_V4_POLICY,
    cardPoolHash: params.cardPoolHash,
    prior: canonicalGenomeV3Object(params.prior),
    planner: canonicalPlanner(params.planner),
  };
}

export function canonicalGenomeV4(params: GenomeV4Params): string {
  return JSON.stringify(canonicalGenomeV4Object(params));
}

export function genomeV4Id(params: GenomeV4Params): string {
  return createHash('sha256').update(canonicalGenomeV4(params)).digest('hex').slice(0, 16);
}

export function makeGenomeV4(input: unknown): GenomeV4 {
  const params = normalizeGenomeV4(input);
  return { id: genomeV4Id(params), params };
}

export function parseGenomeV4(input: unknown): GenomeV4Params {
  return normalizeGenomeV4(input);
}

export interface GenomeV4FromV3Options {
  readonly planner?: Partial<PlannerParams>;
}

export function genomeV4FromV3(
  genome: GenomeV3 | GenomeV3Params,
  options: GenomeV4FromV3Options = {},
): GenomeV4 {
  const priorInput = 'params' in genome ? genome.params : genome;
  const prior = normalizeGenomeV3(priorInput);
  return makeGenomeV4({
    schema: GENOME_V4_SCHEMA,
    game: 'seasons',
    players: 2,
    policy: GENOME_V4_POLICY,
    cardPoolHash: prior.cardPoolHash,
    prior,
    planner: { ...DEFAULT_PLANNER, ...(options.planner ?? {}) },
  });
}

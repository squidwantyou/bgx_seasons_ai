/**
 * P5 的 genome = 一份不可变策略参数。
 *
 * 只变异 `weights` 与 `thresholds`（SPEC §7.6）；id 是参数内容的哈希，
 * 因此同参数必然同 id，checkpoint / hall of fame 可以按 id 去重。
 */
import { createHash } from 'node:crypto';
import type { PolicyThresholds, PolicyWeights, SeasonsParams } from '../policy/params.js';
import { defaultParams, parseParams } from '../policy/params.js';
import type { Rng } from '../rng.js';

export interface Genome {
  readonly id: string;
  readonly params: SeasonsParams;
}

const WEIGHT_BOUNDS: Readonly<Record<keyof PolicyWeights, { min: number; max: number }>> = {
  cardPoints: { min: 0.2, max: 2.5 },
  crystal: { min: 0.1, max: 2.0 },
  energy: { min: 0.1, max: 2.0 },
  gauge: { min: 0, max: 2.0 },
  hand: { min: 0, max: 2.0 },
  tempo: { min: 0, max: 2.0 },
  badge: { min: 0, max: 2.0 },
  risk: { min: -2.0, max: 0 },
};

const THRESHOLD_BOUNDS: Readonly<Record<keyof PolicyThresholds, { min: number; max: number }>> = {
  minSummonScore: { min: -10, max: 10 },
  endTurnBias: { min: -3, max: 3 },
};

function round(value: number): number {
  return Math.round(value * 10_000) / 10_000;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function jitter(rng: Rng, sigma: number, range: number): number {
  // 三角分布：比均匀分布更集中在 0，避免一步跳太远。
  return (rng.next() - rng.next()) * sigma * range;
}

export function canonicalParams(params: SeasonsParams): string {
  const weights = params.weights;
  const thresholds = params.thresholds;
  return JSON.stringify({
    weights: {
      badge: weights.badge,
      cardPoints: weights.cardPoints,
      crystal: weights.crystal,
      energy: weights.energy,
      gauge: weights.gauge,
      hand: weights.hand,
      risk: weights.risk,
      tempo: weights.tempo,
    },
    thresholds: {
      endTurnBias: thresholds.endTurnBias,
      minSummonScore: thresholds.minSummonScore,
    },
  });
}

export function genomeId(params: SeasonsParams): string {
  return createHash('sha256').update(canonicalParams(params)).digest('hex').slice(0, 16);
}

export function makeGenome(params: SeasonsParams): Genome {
  const validated = parseParams(params);
  return { id: genomeId(validated), params: validated };
}

export function mutateParams(params: SeasonsParams, rng: Rng, sigma = 0.25): SeasonsParams {
  const weights = { ...params.weights };
  for (const key of Object.keys(weights) as (keyof PolicyWeights)[]) {
    const bounds = WEIGHT_BOUNDS[key];
    if (rng.next() < 0.7) {
      weights[key] = round(clamp(weights[key] + jitter(rng, sigma, bounds.max - bounds.min), bounds.min, bounds.max));
    }
  }
  const thresholds = { ...params.thresholds };
  for (const key of Object.keys(thresholds) as (keyof PolicyThresholds)[]) {
    const bounds = THRESHOLD_BOUNDS[key];
    if (rng.next() < 0.5) {
      thresholds[key] = round(
        clamp(thresholds[key] + jitter(rng, sigma, bounds.max - bounds.min), bounds.min, bounds.max),
      );
    }
  }
  return parseParams({ ...params, weights, thresholds });
}

export function randomGenome(rng: Rng): Genome {
  return makeGenome(mutateParams(defaultParams(), rng, 0.5));
}

export function crossoverParams(a: SeasonsParams, b: SeasonsParams, rng: Rng): SeasonsParams {
  const weights = { ...a.weights };
  for (const key of Object.keys(weights) as (keyof PolicyWeights)[]) {
    const left = a.weights[key];
    const right = b.weights[key];
    const roll = rng.next();
    weights[key] = round(roll < 0.45 ? left : roll < 0.9 ? right : (left + right) / 2);
  }
  const thresholds = { ...a.thresholds };
  for (const key of Object.keys(thresholds) as (keyof PolicyThresholds)[]) {
    const left = a.thresholds[key];
    const right = b.thresholds[key];
    thresholds[key] = round(rng.next() < 0.5 ? left : right);
  }
  return parseParams({ ...a, weights, thresholds });
}
